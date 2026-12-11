---
name: kv-quantization-and-tail-accuracy
description: Reduce attention cache bytes using rotated codecs, precision asymmetry, integer attention and long-context quality gates.
surprise_score: 9.0
surprise_tier: 4
effectiveness_score: 8.3
effectiveness_tier: 4
---

# Key/value quantization and long-context accuracy

## When to Use
### Mental Model (First Principles)

The key/value (KV) cache holds two vectors per past token and attention head: a key says when to use that token and a value says what to retrieve. Decode reads the cache to generate the next token, while prefill processes the prompt and writes the initial cache. One head with width 128, two-byte elements and 32,768 tokens uses 16 MiB, so reducing the cache can avoid both slow scans and running out of memory. A single extreme key channel can set the scale for an entire group, and errors in keys affect which values are selected more sharply than comparable errors in values. Look for large memory reads in the attention kernel or errors concentrated in long-context retrieval before choosing a codec.

Use [the rotation and tail-gate playbook](references/kv-quant-rotation-and-tail-gates.md).
Measure how often the changed codec fits a workload that the wider cache cannot serve.
If the target model shares values and keys at only some layers, budget each layer class separately.

## Quantitative Crossovers & Equations

`K8V4` means eight-bit keys and four-bit values; it uses 12 rather than 16 payload bits for one element pair versus eight bits for both, a 25% payload saving before scales.
An orthogonal transform `R` satisfies `R*R^T=I` (`^T` is transpose; `I` is the identity matrix). Applied after rotary position embedding (RoPE), `(Q*R)*(K*R)^T=Q*K^T` for queries `Q` and keys `K` before rounding.
Example: rotating `[8,0]` by the normalized two-element Walsh–Hadamard transform gives `[5.657,5.657]`; its self-dot stays 64 before quantization.
For rotated values `V*R`, merge in that basis and multiply the normalized result by `R^T` once; a different key transform need not equal the value transform.

For base-two logits `s_j` (scores for token `j`) and positive value scale `vscale_j`, `2^(s_j+log2(vscale_j)-m)=vscale_j*2^(s_j-m)`.
Example: `s_j=2`, `m=3`, `vscale_j=0.25` gives a numerator factor `0.125` but denominator factor `0.5`.
Fold scales only into the numerator. For unsigned bytes with offset 128, subtract `128*sum(p_code)` from each integer dot before applying its output factor.
Lazy rescale at a rise above 8 base-two log units avoids repeated vector scaling; an 8-unit rise is a 256x factor.

Select FP8 (eight-bit floating point) only if extra unpack time is less than saved bytes divided by sustained bandwidth.
Example: saving 8 MiB at 800 GB/s saves at most 10.5 microseconds; an added 14-microsecond software decode loses.

## Step-by-Step Optimization Recipe

### Naive (Slow/Broken) vs. Optimized (Fast/Exact)

```text
# Naive: overwrite all cache entries with uniform four-bit quantization.
cache[pos] = raw_int4(key, value)
dequantize_everything_then_attend()

# Optimized: preserve rollback and match codec to the attention kernel.
rotated_query = rotate(query_after_position)
recent[pos % ring_capacity] = key_after_position, value
seal_aligned_committed_blocks(behind=end_minus_lag, never_touch_sinks=True)
partials = attend_in_codec_basis(rotated_query, immutable_sealed, exact_recent)
return merge_and_inverse_rotate_once(partials)
```

SealKV uses 128 exact sink tokens and a 256-slot FP16 (16-bit floating-point) ring; seal older blocks with 4- or 2-bit Lloyd–Max (minimum squared-error centroid) codes.
Set lag to 32 only when the maximum speculative verify window is strictly smaller and the ring can retain unsealed and in-flight tokens.
Keep full-precision formats for unsupported shapes and preserve shared-memory layout compatibility across cache migration and prefix reuse.
For Magnitude-style affine folding, precompute head query sum `qsum[h]` and carry head bias `bias[h]` to avoid element-wise FP16 unpack.
For shared `K==V`, keep one unrotated value array and derive the key in the attention path if the model requires positional transformation.

## Cross-Engine Evidence

- Strata SealKV: 5.00 GiB FP16 to 1.39 GiB sealed four-bit, or 0.76 GiB sealed two-bit, in the reported 256K case.
- uzu uses randomized Hadamard transform (RHT) and unsigned byte probability/value dot products; biased value correction and the true softmax denominator are separate.
- Strata's automatic format policy found CUDA up to +150% in one case, RDNA4 −17% and M5 Max about −12% with software FP8 unpack.
- RustingStrata TurboQuant and ExecuTorch TQ4 use rotated codebooks. ExecuTorch reports 64K capacity and a separate −30.4% 8K speed result, not a universal speed win.
- Basalt's mixed latent format used 920 B/token, below 1 GiB at about one million positions; Gemma 4 shared layers avoid a duplicate cache copy.

## Anti-Patterns & Reverted Traps

- Never seal uncommitted tokens or expose a mixed code-and-scale generation across asynchronous readers.
- Never treat perfect single-needle retrieval as proof: narrow top-token margins in reasoning and tool use can still flip.
- Break equal-magnitude signed maxima identically in all lanes: `a > amax || (a == amax && v > mval)` where `a=abs(v)`.
- A Johnson–Lindenstrauss (JL) residual sketch is geometry-dependent; two sign bitsets alone are not a general unbiased dot estimator.
- Do not rotate shared cache storage without proving both the key and value readout remain correct.

## Verification Contract

Run G3 in the [verification skill](../../../skills/common/five-gate-verification-and-negative-results/SKILL.md).
Use at least 32K tokens, teacher-forced fixed token IDs, and the 99th percentile of Kullback–Leibler (KL) divergence; the quantized tier caps it at 0.005.
Compare multi-hop retrieval, exact structured tool output and code first-attempt success; report absolute percentage-point changes.
Fuzz ring wrap, seal alignment, partial branch acceptance and negative-zero/tie cases; compare against the same committed prefix without speculation.
Benchmark cold and warm at 4K, 32K and 128K, reporting capacity headroom separately from speed.
