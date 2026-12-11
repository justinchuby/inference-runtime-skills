# KV cache codecs, rotation and tail quality

Separate key quality, value quality, memory residency, and attention-kernel throughput.
Increasing maximum context or batch capacity is valuable even if latency grows, but label those outcomes separately.

## Precision asymmetry and sign ties

For key error `e_j`, query `q` changes logit by `dot(q,e_j)/sqrt(d)` for head width `d`.
Softmax exponentiates that error before weighting values. A logit error of `0.3` changes its unnormalized odds by about `1.35x`.
For value error `v_err_j`, output changes by `sum_j p_j*v_err_j`, linear in the value errors for fixed probabilities `p`.
Large key-channel outliers can dominate a block scale. If an INT4 quantization step is 2.0, real weights 0.4 and 0.8 both round to zero even though a single lane looks well represented.
Start with INT8 keys and INT4 rotated values (`K8V4`); relative to INT8 for both, raw payload is 25% smaller.
Strata measured ~23% with metadata (3.125 MiB vs 4.125 MiB per two-thousand-position page).
If a group sign sets the scale (e.g. `mval/-8`), all lanes must choose the same signed maximum:

```text
if abs(v) > amax or (abs(v) == amax and v > mval):
    amax, mval = abs(v), v
```

Use the same comparison tree across lanes and define NaN and signed-zero canonicalization. Test `+5` versus `-5` in different lanes.
For FP4 (four-bit floating point) store, vLLM independently evaluates the representable scale obtained by dividing max magnitude by 6 or 4.
Evaluate squared error after storing the scale as E4M3 (four exponent bits, three fraction bits), then select the smaller sum with a stable tie rule.
Store payload and scale in pre-swizzled tiles when the destination kernel would otherwise transpose them every read.

## Orthogonal transforms and layer layout

Walsh–Hadamard transform (WHT) is a matrix of plus/minus signs evaluated by a sum/difference butterfly.
Normalize a length-`D` transform by `1/sqrt(D)` to make it orthogonal, and optionally multiply by a fixed sign diagonal.
For row vectors `q`,`k`, `(qR)(kR)^T=qk^T`; values can independently use basis `S`, with one inverse transform `S^T` on the merged output.
Example: `[8,0]` becomes `[5.657,5.657]`; its squared length stays 64 before rounding.
Rotate **after** rotary positioning (RoPE). Arbitrary transforms may not commute with positional rotations.
Use stable layer/code-plane seeds; a prefix page with a different seed or packing format is a different object.
For 256 channels across a 32-lane warp, use five lane shuffles and three per-lane butterflies over eight registers; normalize by 1/16.
No shared staging is needed for this transform on the tested Basalt path.
For mixed exact and rotated sources, merge only in a common basis. Either quantize/rotate after staging exact values, or finish each numerator in its native basis and transform once before summing.

### SealKV: exact sinks, hot ring, sealed blocks

| Region | Logical position | Format and lease |
|---|---|---|
| Permanent sink | `[0,128)` for applicable models | Exact 16-bit float, never sealed |
| Recent | `[sealed_until,end)` | Exact 256-slot ring, index `position & 255` |
| Sealed | `[128,sealed_until)` | 16-position aligned blocks; immutable after publication |

Keep `lag=32` strictly above maximum speculative verify depth `W_verify` (16 in the studied design).
Seal only committed blocks whose end is older than `end-lag`; monotone head publication must follow both payload and metadata writes.
For a partially accepted draft, advance the committed cursor only through accepted tokens. Rewind the temporary ring before publishing new positions.
Fence old readers before reusing a modulo slot. Reject a configuration where active verify and sealing backpressure can overrun physical capacity.
Align sealing at boundaries; for committed end 400 and lag 32, the last sealed exclusive end can be 368 if this matches the 16-token group origin.
Model the “sink count” layout separately from a learned virtual attention sink logit.

SealKV fits a mean and per-token spread within each 16-row block, then quantizes residuals in a normalized Hadamard basis.
Use `mean_q4[64]` and one `mean_scale_f16` for 128 channels and reconstruct `mu_hat` from the exact stored scale before encoding residuals.
Store `tok_std_f16[16]`; quantize normalized residuals with Lloyd–Max centroids trained for Gaussian-like residuals.
Branchless search locates the nearest 2- or 4-bit centroid; defined tie policy matches the scalar encoder.
Reported footprints are 1,136 B per 16 rows for one four-bit half and 624 B for two-bit, excluding ring overhead.
Strata reports 5.00 GiB FP16, 2.58 GiB FP8, 1.39 GiB sealed4 and 0.76 GiB sealed2 in a 256K Qwen4 case.
Treat top-1 parity in a reported receipt as workload evidence, not the long-context quality gate.

## uzu RHT INT8, unsigned PV and lazy rescaling

Randomized Hadamard transform (RHT) uses deterministic sign flips plus a normalized butterfly. Quantize Q and K to signed byte codes in `[-127,127]` with scales; V codes are biased unsigned by 128.
For query scale `sq`, key scale `sk_j`, score dot `d_j` and model factor `a`, base-two logits are `s_j = d_j*sq*sk_j*a*log2(e)`, where `e` is the natural exponential base.
Let `sv_j` be the stored V scale. A block chooses `bm=max_j(s_j+log2(sv_j))` for finite nonzero scales.
Compute unrounded `p_scaled=exp2(s_j+log2(sv_j)-bm)`; it bounds each probability code in `[0,255]` after rounding.
Recover the unshifted normalization with `p_scaled/sv_j` or direct `exp2(s_j-bm)` in the same exponent frame. Do not estimate denominator from rounded byte probabilities.
For zero value scale, contribute zero numerator and still add the token's true denominator; never divide by zero.

```text
p_code[j] = clamp(round_even(255*p_scaled[j]), 0, 255)
v_code[j,c] = signed_value_code[j,c] + 128
integer_num[c] = dot_u8_u8(p_code, v_code[:,c]) - 128*sum(p_code)
partial_num[c] = integer_num[c] / 255
partial_den = sum(exp2(s[j] - bm) for valid j)
```

The algebraic absorption is exact before byte rounding. The implementation is bounded-error quantized attention, not bit-identical floating PV.
Example: with `p_code=[10,20]`, `v_code=[129,126]`, dot is 3,810 and correction is 3,840, yielding −30.
For one block, scale both partials to running frame `m` with `exp2(bm-m)`. For all masked rows use the empty-state path.
Raise `m` and rescale existing numerator and denominator only if the step maximum exceeds `m+8`; carry value bias in the same frame.
This lets increments up to `2^8=256` use a local factor rather than a whole-vector rescale. Analyze worst-case FP32 dynamic range and denominator underflow when `sv` is extreme.
uzu observed about 85–95% fewer accumulator rescales.
Its NAX layout uses 16-key panels ordered by matrix instruction lane/column, not row-major KV.
Load 16 contiguous bytes per lane; double-buffer shared probability tiles with one synchronization per depth-sliced step.
Earlier Apple GPUs without integer matrix support used row-major codes, pre-scaled query fragments, shared-memory stride `D+8` and prefetched V before QK.

## Magnitude affine absorption

If `K=qk*sk+b_k` with static per-head/channel factors, transform query weights once to incorporate `sk`.
For scalar additive key bias, compute `qsum[h]=sum(q)` for each head and account for `b_k[h]*qsum[h]`.
A common bias on every valid position cancels after softmax, but not when formats, bias or masks differ across positions in ways that vary by key.
Similarly, factor static V scale/rotation into output projection weights and carry scalar `bias[h]` with the correct probability mass.
Fold only model/load-time constants, not per-token variable scales. The latter require a numerator trick such as the uzu path.
Magnitude used zero FP16 unpack on its K8V4 path; batching beyond four rows on an audited M4 layout spilled.

## TurboQuant and heterogeneous latent caches

TurboQuant uses WHT-128 with sign diagonals on either side (`D2*H*D1`), seeded by layer and key/value role.
For RustingStrata `turbo3`, 2-bit magnitude centroids `[0.3036,0.9678,1.7241,2.7161]`, one sign bit per lane, and a 16-bit norm total 50 B per 128 values.
Reconstruction-corrected scale is `original_L2 / sqrt(sum(centroid^2))`; store it using the format's required rounding and handle a zero norm.
Quantized Johnson–Lindenstrauss (QJL) adds a sign sketch of the residual `r`, using fixed random projections shared by readers.
For Gaussian row projections, a typical estimator uses `sqrt(pi/2)*||r||/m * dot(S*q, sign(S*r))`, where `m` is projection count. Use real projected query magnitudes unless the chosen estimator explicitly requires quantized query sketches.
One known-vector test: if projected query magnitudes are unequal, counting equal signs alone cannot preserve their weighted sum.
ExecuTorch TQ4 uses a four-bit codebook and explicit vector norm; it enabled 64K while costing 30.4% at 8K in one measured configuration. Different platform/context receipts need separate comparison.

Basalt mixed layouts preserve rotary channels in BF16 where specified and pack compressed latent channels into FP8 or FP4 blocks with their own scale policy.
Basalt `K8V5` is an integer codec, not a five-bit float: normalized Hadamard-256, 34 B per 32 `q8_0` key elements, and 24 B per 32 `q5_1` value elements.
Each value group has 16 bytes of low nibbles, four bytes of high bits and two FP16 scalars `d,m`, decoded as `d*code+m`.
The 16-byte-aligned pooled session cell can store different layer formats at `base + layer_offset + position*session_stride`; a tagged descriptor distinguishes external scales from inlined ones.
In its DeepSeek-V4.1 case, a 128-token E4M3/E8M0 sliding ring, E2M1/E4M3 shared latent rows and E2M1/E8M0 indexer state summed to a reported ~920 bytes/position across the model.
At 1,048,576 positions, 920 bytes/position is ~0.90 GiB payload; the source reports ~0.97 GiB footprint. Keep metadata and resident overhead separate.
On Gemma 4 shared key/value layers, retain **unrotated V only**, access the key view with the required position semantics, and do not double-store rotated and raw copies.
The storage cut on the shared portion is 2x lossless, not a 2x reduction of every layer.

## Backend admission gate and long-tail tests

### Layout descriptor and publication procedure

```text
PageHeader = {
  model_epoch, layer_id, format_version, rotation_seed,
  position_base, position_count, dtype_k, dtype_v, group_width,
  payload_offset_k, scale_offset_k, payload_offset_v, scale_offset_v,
  basis_k, basis_v, capacity, generation, ready_fence
}
```

Use independent byte bounds for payload and scales; the final physical tile may contain padding that must never enter softmax.
Keep an epoch on hot-ring slots in addition to the logical offset, particularly across prefix forks and spill/reload.
If pages are shared by descendants, use copy-on-write updates only for mutable tails; publish completed immutable pages by swapping the descriptor, not by poking individual scale bytes.
Do not silently re-encode when moving between devices with different format preferences; either select a compatible reader or classify the transcode as a quality-affecting mutation.
Compute payload size from actual heads, dimensions and formats. One group-32 four-bit value has 16 bytes plus (for one FP16 scale) 2 bytes metadata, equivalent to 4.5 bits/element.
With 8 layers and 8 heads, 32K tokens at head width 128 require 256 MiB for one 8-bit payload half and 128 MiB for the four-bit half, before metadata.
Provision capacity against high-water device bytes including pages waiting for readers, active speculative tail and all scratch, not payload alone.

### Scalar reference for K/V quality

```text
for layer, head, block in test_matrix:
    exact_scores = scaled_dot(q_after_rope, keys_exact)
    mixed_scores = scaled_dot(q_after_rope, decode(keys_quant))
    isolate_key_error = attend(mixed_scores, values_exact)
    isolate_val_error = attend(exact_scores, decode(values_quant))
    combined = full_kernel_reading_real_metadata()
    compare_each_against_exact(near_ties, sink_mix, pad_mask, long_history)
```

Separating the two inputs explains whether the fix needs more key bits, a rotated value codebook, or simply corrected offsets.
Probe near-tie keys before and after rotary positioning at widely separated positions; absolute shape and chunk offset are not adequate substitutes.
Include a scale of zero, maximum finite representable scales, positive/negative equal magnitude, and areas close to a Lloyd–Max decision threshold.
Use stored scale roundtrip in both reference and candidate; otherwise a test may blame rounding that both format and kernel intended.

### Go/no-go evidence

| Evidence | Accept | Otherwise |
|---|---|---|
| Reference codec | Exact metadata layout and code reconstruction | Fix parser/packing before model metrics |
| State safety | Zero stale ring/rollback/generation access | Fail even if sampled text matches |
| Task quality | Gate G3 on long multi-hop, tool JSON and code | Keep wider keys/values or retrain codec |
| Latency | Measurable improvement on target path | Admit only as an explicit capacity tier |
| Capacity | Workload now fits including live overhead | Avoid adding serving complexity without a separate speed win |

Do not replace long-doc tests with perplexity alone; retain full distribution tails and publish the worst examples with workload provenance.

FP8 pays when `T_unpack < delta_bytes / bandwidth`; charge format conversion, gathers and loss of matrix instruction eligibility.
Strata measured 33 to 83 tokens/s on RTX A4000 at 32K, 72 to 60 on RDNA4 at 32K and approximately 145 to 130 on a tested M5 Max case.
Use measured capabilities rather than a vendor-wide rule; a different packed integer path or occupancy regime shifts the crossover.
For G3, teacher-force at least 32K tokens, report KL p99 against declared baseline (cap 0.005 in quantized tier), multi-hop RULER quality, structured tool calls and code first-attempt success.
One retrieval needle with a 10-logit margin survives small noise even when near ties in real tasks do not.
Test wrap and mix of exact/rotated tiles, zero scans and fully masked rows, lost tenure, and stale scales after swapping.
Run cold/warm A/B/B/A at 4K, 32K and 128K, plus the capacity limit and sustained concurrent load.
