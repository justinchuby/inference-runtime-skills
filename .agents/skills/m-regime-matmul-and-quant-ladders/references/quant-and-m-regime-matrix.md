# Matrix and quantization engineering playbook

A linear projection maps `M` token rows of `K` inputs to `N` outputs. Count `2*M*K*N` operations, one multiply and one add per product.
Dense general matrix multiplication (GEMM) reuses the weights; single-row matrix-vector multiplication (GEMV) is typically memory-bound.
Store formats and arithmetic formats are separate: `W4A16` stores four-bit weights and consumes 16-bit activations.
Interpret all crossover numbers as starting points tied to the documented workload.

## Dispatch matrix

| Regime | Work | CUDA | Apple | AMD / Vulkan / Intel | CPU / accelerator |
|---|---|---|---|---|---|
| I | `M=1` (sometimes 2) | `MMVQ`, packed byte dot `dp4a`, register unpack | `qmv_fast`, smaller row group for wide NVFP4 | `v_dot2_f32_bf16`, 32-column `uvec4` | Packed vector dot, Arm SVE `svusdot` |
| II | `M=2..24`, typically `N*K >= 2^18` | 16-row `MMQ-few`, A16 narrow tiles | 8x8 `qmv_mma`, 16x16 `qmv_nax` | Narrow MMQ, Intel systolic `DPAS` | Multi-row KleidiAI packed right-hand side, static verify signature |
| III | `M=17..256`, underfilled grid | `16x128`, Split-K or Stream-K | `32x32` Steel, one-barrier NAX Split-K | Occupancy-aware Stream-K, SIMD8 `16x16` cooperative matrices | Panel only where enough rows amortize unpack |
| IV | Large compute-bound prefill | `tcgen05`/tensor memory on SM100/110; `mma.sync.block_scale` on SM120/121 | NAX asynchronous matrix pipeline | 16x16x16 integer and mixed-format tiles | 256x256 last-level panel loop; static 128–1,024 chunks |

`G = ceil(M/BM)*ceil(N/BN)` counts 2-D blocks for output tile `BM x BN`.
For `M=24, N=4096, BM=BN=128`, `G=32`; on 80 units this is below half a wave.
For `BM=16`, the same shape has `G=64`. If reduction length is large, try `S<=4` K splits with `K/S>=256`.
Charge workspace and merge traffic to any Split-K contender. TensorFold #4951 measured 4.11x for the narrow tile in one starved shape.
MLX #4787 measured 2.89x at eight rows; #4781 measured 1.3–2.6x in a medium-row family.
Different chips and formats give radically different cutoffs: MLX varied roughly 6–33 rows; llama.cpp Metal observed 2–6.

For quantized activations, distinguish `M_act*` (payback of conversion) from matrix occupancy.
At small `M`, keep W4A16 or calibrated W4A8, sharing exactly the same weight buffer.
Ban W4A4 on decode and small verify. Only consider W4A4 in compute-bound prefill with `M>=1024`, a profitable measurement and a passing quality gate.
Basalt reports about +50% decode Kullback–Leibler divergence (KLD) in the studied case. Earlier shallow edge switches are not a safe cross-model policy.
Fit row candidates using full cold-weight multilayer serving. TensorFold #1741 reverted an `M=64` choice that looked 2.6x faster warm but was 6.7% slower than the `M=128` choice in 16-stream serving.
On the CPU, only repack transient instruction-friendly panels when enough rows reuse them; warming a panel is not free for GEMV.
Align transfers with the actual copy engine; 2–4 KiB coalesced tensor-memory accelerator (TMA) boxes were effective on Thor, not a universal minimum.

## Affine groups and companion activation layout

Given `w_i=s_w*q_wi+b_w`, `x_i=s_x*q_xi`, the group output is:

```text
d = sum_i(q_wi * q_xi)
B = sum_i(q_xi)
group_out = s_x * (s_w * d + b_w * B)
```

For asymmetric activation codes also expand their bias and the constant term; do not silently reuse a symmetric activation epilogue.
`q8_K` groups 256 activation codes and stores `int16_t bsums[16]` (sum of each 16-lane segment) next to an activation scale.
With a 16-lane group, the largest signed-byte magnitude sum is at most 2,048, safe in 16 bits.
Computing the sums once replaces 256 per-weight bias terms with 16 corrections, saving 240 per output row before the shared preparation cost.
`q8_1` uses a different companion layout; don't reinterpret index or scale metadata across formats.
Example: with `d=54`, `B=14`, `s_x=0.25`, `s_w=0.5`, `b_w=-1`, the group contribution is `0.25*(27-14)=3.25`.

Pack adjacent low-bit lanes together, interleave panels in the order the microkernel loads, and align each plane independently (see the [hardware caching and alignment playbook](../../../../docs/checklists/hardware-caching-and-alignment.md) and [profiling and timing pitfalls playbook](../../../../docs/checklists/profiling-and-timing-pitfalls.md)).
Layouts such as 18-byte `Q4_0`, 66-byte `IQ2_XXS` or 17-byte microscale cells suit serialized storage but can misalign bulk loads.
For `IQ2_XXS`, build aligned payload, sign/index and scale planes. Gather codebook vectors, multiply and accumulate unscaled terms, then apply common super-block scales in FP32.
TensorRT-Edge-LLM `471d34d6` found BF16 scaling before the inner dot caused double rounding. Never move a scale across a reduction that spans unequal scales.
For `NVFP4`, use 16-element E2M1 payload groups with E4M3 scales and one FP32 outer scale; `MXFP4` often uses group 32 and a power-of-two scale.
E2M1 denotes two exponent bits and one fraction bit; E4M3 denotes four and three. E8M0 is an exponent-only scale encoding.
On Hopper, FlashInfer #3738 uses exponent folding to feed compatible FP8 matrix operands rather than materializing an FP16 weight array.

## Sixteen-bit palette indices

1. Encode scale and bias in their intended physical format; compare raw serialized pairs for exact deduplication.
2. Count unique pairs per projection. Index with `uint16_t` only when all values, including reserved tags, fit.
3. Store the palette separately and load actively used segments into standby shared SRAM (static RAM) or cache where it pays.
4. Audit occupancy: a 65,536-entry palette of half-pairs is 256 KiB and cannot generally be held per thread block.
5. Dispatch mixed raw/palette tensors using explicit headers. Do not lose NaN payload or negative zero if a bitwise contract is in place.

Example: 4,096 groups with 64 different four-byte pairs use `4096*2+64*4 = 8448 B` versus `16384 B` for raw metadata.
TensorFold #2760 reports 7.19 GiB reduced resident memory, about 33% lower cold load, and 3.2% decode improvement in its model bundle.

## NVFP4 policies and representable values

E2M1 magnitudes are `{0,0.5,1,1.5,2,3,4,6}`. A large value can force coarse resolution for 15 ordinary lanes.
The `4-over-6` policy evaluates `vecMax/6` and `vecMax/4`, where `vecMax` is the maximum absolute value in a 16-code group.
Round-trip each scale through the actual stored E4M3 bytes before assessing mean squared error (MSE).
Quantize each code using the device's tie rule, reconstruct each lane and reduce squared errors; vLLM uses two threads and a lane-exchange reduction.
For `[6, 1.5, ...]`, the `/6` candidate has scale 1, exactly represents 6 and 1.5; `/4` yields 1.5 and should not be preferred if it increases reconstruction error.
Handle zero scale and non-finite rows explicitly. Pre-swizzled `[K_data|K_scale|V_data|V_scale]` pages let the KV consumer load directly.
`NVFP4_NZ5` (TensorFold) repurposes the negative-zero code as `+5.0`; its reader is nonstandard and must reject conventional readers or transcode.
`csf0_v1` compresses scale metadata with an 8-bit base and 4-bit offset; its decode is independent of the NZ5 codebook.
MLX #5066 defers `global_scale/(448*6)` to the FP32 epilogue. Example: a stored outer scale of 2,688 produces an epilogue multiplier of one.
Treat `448` as the maximum finite magnitude of the selected E4M3 flavor, not every eight-bit float.
STQ `PAIR1` uses a different paired trellis: up-scale raw half values with `4096.0h` (`0x6c00`) and compensate by `2^-12` in FP32.
Basalt saw roughly 25% raw subnormals in this codebook, making flush-to-zero and denormal work important. Verify the input domain and normality after scaling.

## Lossless BF16 embedding hinge

Brain floating-point 16 (BF16) has sign, eight exponent bits and seven fraction bits.
ByteHinge preserves sign plus fraction as one byte and stores a separate three-bit exponent plane with base 115 or four-bit plane with base 108.
On any exponent outside the window, append a `(column, raw_bf16)` record rather than clipping.

```text
side = (raw & 127) | ((raw >> 8) & 128)
exp = (raw >> 7) & 255
if base <= exp < base + (1 << exponent_bits):
    lane.index = exp - base
else:
    patches.append((column << 16) | raw)
decoded = ((side & 128) << 8) | ((base + lane.index) << 7) | (side & 127)
apply_raw_patches(decoded_rows, patches)
```

Align rows to 16 B; range-check tail columns, and select raw encoding if patch growth erases the savings.
TensorFold reports ~27–31% less embedding memory/bandwidth; short lookups can spread one row across five thread blocks.
Use raw-word equality, including zero, subnormal and NaN bit patterns. Keep lossy embeddings a separate experiment.

## Rotation, sensitivity and distillation

SpinQuant uses learned orthogonal matrices `R1,R2` (a Cayley parameterization, for skew matrix `A`, is `(I-A)*(I+A)^-1`) folded into compatible weight branches.
Use the fast Hadamard transform (FHT) on the paired online paths, with the intended integer range and calibrated scales, not an arbitrary additional rotation.
At transform length `2^p`, scale by `2^-floor(p/2)` and additionally approximate `1/sqrt(2)` by `408/577` for odd `p`.
Example: length 128 gives `p=7` and normalization about `0.0883882`; integer butterfly output 1,024 becomes about 90.5 before contracted rounding.
Widen before multiplying by 408 and implement the chosen signed rounding rule; avoid implementation-defined signed shifts when porting.
ExecuTorch `dd34e8da` measured 2.6x decode, 4.3x prefill and 49.8% RSS reduction with the full package, not the rational constant in isolation.

Distilled Weight Quantization (DWQ) selects top 1,024 teacher logits, caches indices and weights, and tunes quantizer scales/biases.
Use an online log-sum-exp (LSE) reducer over student logits so the normalizer still sees the full vocabulary.
If the sparse teacher is renormalized, the variable loss term is `LSE(student) - sum_j(p_teacher[j]*student[j])`; retain declared tail handling.
Example: on student logits `[0,ln(2),0]`, LSE is `ln(4)`; a teacher that selects only index 1 gives loss `ln(2)`.
MLX LM `b1cfe43`/`d5bdab1` report fused sparse-teacher calibration, saving about 2.5 GB per microbatch in the studied configuration.
Use a sensitivity pass to identify candidate escapes, then rerun the model with actual kernels rather than just fake-quant.

## Selective escapes and draft-only output heads

- Target fewer than 3% high-precision layers only when quality passes; preserve `o_proj`/`down_proj` at FP16/BF16 or widen accumulation on range failures.
- Check values around FP16 maximum 65,504 and E4M3 maximum 448, plus non-finite values. Scale and accumulator protections are separate.
- Protect MoE router, EAGLE feature-combination `fc`, final target paths and `attn_v` in sub-two-bit experiments where sensitive.
- Use group-32 `affine4` for appropriate draft-only heads; TensorFold reports +16.4% decode in the tested setup.
- Verify target distributions and draft acceptance independently. A lossy draft is valid only when verifier and correction enforce the target distribution.

## Port checklist and negative results

### Calibration table builder

```text
for arch, dtype in supported_runtime_pairs:
    for (M, N, K, phase) in served_shapes_plus_neighbors:
        eligible = compatible_kernels(arch, dtype, N, K, phase)
        if phase != prefill or M < 1024:
            eligible = without_w4a4(eligible)
        for kernel in eligible:
            assert_valid_execution_and_reference_parity(kernel)
            samples = paired_warm_and_cold_trials(kernel, M, N, K)
            record(samples, measured_bytes, spill_count, activation_format)
        publish_winner_if_margin_holds_across_neighbors()
```

In the middle regime a streaming panel often wins before dynamic activation quantization: keep separate table entries for the W4A16 and W4A8 launch shapes.
Use enough distinct panels that cache reuse reflects a whole model. Under aggressive shared-expert residency, separately tune the intentionally hot expert subset.
For long reductions split at compatible block-scale boundaries. If an architecture has no fast cross-block reduction, prefer short M tiles to avoid paying workspace overhead.
When using semaphore-based one-kernel reductions, prove forward progress for the intended launch geometry and reset each generation only after its consumers complete.
For Vulkan or Intel, test matrix shapes and packed operand layouts that the exact feature set permits; an advertised extension is not proof every matrix shape is supported.
Collect independent counters for quantization, unpack, dot, epilogue and padded work so a speedup can be assigned to the correct mechanism.

### Field diagnostics

| Symptom | Likely boundary | Discriminator |
|---|---|---|
| Wide M stalls on a few units | Grid too small | Compare block count before and after the geometry change |
| Entire activation block clamps | Wrong normalization or dynamic scale | Inspect scale-roundtrip and prequant FP32 range |
| Exact weight unpack but wrong projection | Group/affine ordering | Evaluate single group against integer dot plus saved `bsums` |
| Stable microbench but serving loses | Cold memory, different expert density | Track full-layer bandwidth and actual row histograms |
| Palette mostly misses | Metadata is not local | Measure reuse and raw-pair fallback before growing scratch |

- Compute tiny scalar references for unpack, zero-point, scale placement, ties and group tails. Check byte offsets with unaligned logical sizes.
- Fit cold multi-layer and warm curves at neighbor row counts; measure sustained traffic and metadata footprint.
- Confirm generated instructions and no spills, especially with scale staging and multi-output fusion.
- Reject pre-MMA BF16 scale rounding, hot-loop tuning and dynamic inference of the stored format from the device.
- Test large-M four-bit activation quality before enabling, even if E2M1 encode throughput is excellent.
- Record kernel, packing format version, row-class thresholds, accuracy tier, hardware and driver in the dispatch receipt.
