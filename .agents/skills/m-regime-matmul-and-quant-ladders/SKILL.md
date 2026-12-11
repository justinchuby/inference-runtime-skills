---
name: m-regime-matmul-and-quant-ladders
description: Select shape-specific matrix kernels and low-bit weight layouts without sacrificing long-tail quality.
surprise_score: 5.7
surprise_tier: 2
effectiveness_score: 9.1
effectiveness_tier: 4
---

# Matrix multiplication and quantization ladders

## When to Use
### Mental Model (First Principles)

A linear layer converts each token's input vector into a new vector by taking dot products with columns of learned weights. Prefill processes many prompt tokens together, while decode generates a new token per live sequence and often has just one row of input. A 4,096 by 4,096 matrix of four-bit weights occupies 8 MiB before scales; reading it anew at 800 GB/s already costs about 10.5 microseconds. Quantization stores smaller numbers plus scales, but unpacking and activation conversion can cost more than the bytes they save. High memory bandwidth with low math utilization, or a sudden slowdown at four or eight rows, points to this skill.

Work from [the engineering matrix](references/quant-and-m-regime-matrix.md).
Measure projection, expert bucket and verify shapes separately: twelve tokens routed to three experts do not guarantee four rows per expert.

## Quantitative Crossovers & Equations

`M` is input token rows, `K` inputs per row, and `N` outputs per row. General matrix-vector multiplication (GEMV) uses one row; general matrix-matrix multiplication (GEMM) reuses weights across rows.
Counting one multiply and one add per product gives `2*M*K*N` operations. Ignoring activations and metadata, `M=1` gives 4 operations/byte with four-bit weights; `M=1024` gives 4,096 operations/byte before other traffic.

Matrix multiply-accumulate (MMA) instructions operate on tiles. For tiles of `BM` by `BN`, block count `G = ceil(M/BM) * ceil(N/BN)`.
Example: `M=32, N=4096, BM=BN=128` gives 32 blocks, only half a wave on a 64-unit device; `BM=16` gives 64. One wave means one block per physical compute unit, not full occupancy.

| Regime | Starting candidates |
|---|---|
| I: `M=1` (sometimes 2) | Register unpack and vector dot; avoid redundant activation conversion |
| II: `M=2..24`, large weight matrix | Narrow streaming MMA; reuse each fetched weight across rows |
| III: `M=17..256`, underfilled grid | Shorter output tile or Split-K (partition dot products, then reduce) |
| IV: broad compute-bound prefill | Deep tiled pipeline; consider four-bit activations only from `M>=1024` and after accuracy gating |

`W4A16`, `W4A8`, and `W4A4` mean four-bit stored weights with 16-, eight-, and four-bit activations.
Store one weight representation feeding multiple kernels. Basalt's four-bit activation decode increased Kullback–Leibler divergence (KLD, output-distribution distance) by about 50%; this is not a universal numerical safety threshold.

For group `b`, weight `w_i = s_b*q_i + z_b` combines code `q_i`, scale `s_b` and additive bias `z_b`.
Dotting with activations `x_i` gives `s_b*sum(q_i*x_i) + z_b*B_b`, where `B_b=sum(x_i)` is the pre-sum.
Example: codes `[1,3]`, activation `[2,4]`, scale `0.5`, bias `-1` yield `0.5*14 - 6 = 1`, same as reconstructing the weights first.
Sixteen stored sums for 256 activation codes save 240 repeated per-weight bias terms per output row.

## Step-by-Step Optimization Recipe

### Naive (Slow/Broken) vs. Optimized (Fast/Exact)

```text
# Naive: unpack every weight to half precision, then launch one giant tile.
O = giant_matrix_kernel(X, unpack_to_half(W))

# Optimized: preserve the declared representation and use a shape table.
codes, act_scale, bsums = encode_activations_once(X, selected_path)
for tile in launch_grid(M, N, K, cold_calibration, phase):
    for group in tile.groups:
        dots = dot_register_codes(group.weights, codes)
        s, bias = group.palette_pair()
        tile.acc32 += act_scale[group] * (s * dots + bias * bsums[group])
```

Keep the 32-bit floating-point (FP32) scale and bias application after accumulation of a compatible group; do not sum dots across unlike scales.
Separate packed bit planes from scale planes, align bulk transfers and use 16-bit palette indices only where cardinality and reuse justify it.
For tiny rows, prefer a naturally narrow tile; use Split-K only when partial writes and reduction cost win.
Sweep cold last-level cache (LLC) across actual projection sizes before persisting a dispatch table.

Use the fast Walsh–Hadamard transform (FWHT), a sum/difference butterfly, only with weights trained or transformed into the corresponding basis.
Calibrate asymmetric codebooks, sparse teacher distillation, outlier escapes and draft-only output heads separately.
Quantize only the draft head with group-32 `affine4` when retaining a full target verifier and correct sampling correction.

## Cross-Engine Evidence

| Runtime | Measured mechanism |
|---|---|
| TensorFold #4951, #2760 | 16-by-128 tile 4.11x on the tested shape; palette reduced memory by 7.19 GiB |
| MLX #4787, #4781 | Narrow matrix path 2.89x at `M=8`; medium-row Split-K 1.3–2.6x |
| TensorRT-Edge-LLM `471d34d6` | Split-plane `IQ2_XXS`; apply super-scales after FP32 MMA |
| llama.cpp #1684 | `q8_K.bsums[16]` moves affine terms outside the integer dot loop |
| ExecuTorch `dd34e8da` | SpinQuant and integer Hadamard `408/577`: 2.6x decode, 4.3x prefill on the tested mobile target |

## Anti-Patterns & Reverted Traps

- TensorFold #1741: a warm `M=64` 2.6x result translated into a 6.7% cold-serving regression versus the `M=128` choice.
- Do not fold odd-power Hadamard normalization into changing dynamic scales; match the exported format's round-and-shift order.
- Do not apply a group scale before the inner dot in 16-bit brain floating point (BF16) when the quantizer expects an FP32 epilogue.
- Guard 16-bit floating-point (FP16) range `65,504` and the selected FP8 (eight-bit floating-point) range `448`; sensitive projections may need more precision, not just larger accumulators.
- Do not claim a decode gain from a format that only wins at prefill.

## Verification Contract

Sweep `M={1,2,4,8,16,24,32,64,128,256,512,1024}` with cold rotation and warm controls, plus 1,023/1,025 at the four-bit activation boundary.
Compare packed code reconstruction exactly, group dot accumulation against a scalar reference, and model outputs with the [five gates](../../../skills/common/five-gate-verification-and-negative-results/SKILL.md).
Measure outlier layers, scale overflow and draft acceptance, not only mean quality and average throughput.
