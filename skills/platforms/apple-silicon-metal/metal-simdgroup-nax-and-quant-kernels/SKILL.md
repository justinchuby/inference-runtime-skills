---
name: metal-simdgroup-nax-and-quant-kernels
description: Optimize Apple Silicon Metal kernels across M1-M6 (g13-g18) via 4-stage qmv/qmv_mma/splitk/qmm_int_nax dispatch, [64, 4E) MoE sort guards + MoeMega, >=64B BypassL1L2 streaming, RHT-INT8 log2(v_scale) KV SDPA, and 512B F8_E4M3 LUTs.
surprise_score: 9.8
surprise_tier: 4
effectiveness_score: 7.9
effectiveness_tier: 3
---

# Apple Metal matrix, quantization, and attention kernels

## When to Use

### Mental Model (First Principles)

An Apple graphics processing unit (GPU) runs Metal Shading Language (MSL) kernels in groups of 32 lanes called simdgroups, which execute one instruction on multiple data values.
Several simdgroups form a threadgroup and can communicate through a fast scratchpad made of static random-access memory (SRAM), limited to 32 kibibytes (KiB) on the paths here.
A load generally moves a 64-byte cache sector, so scattering nearby lanes across different sectors wastes bandwidth; the shared system-level cache (SLC) can still serve data that bypasses the GPU's own L1/L2 caches.
Older generations (`g13..g16`, M1–M4) use `simdgroup_matrix` 8×8 tiles, whereas Metal 4 can access on-GPU Neural Accelerators (NAX) with 16×16 tiles on qualifying newer chips.
These matrix units are not the separate Apple Neural Engine (ANE), and a wide matrix tile can be slower than a vector dot when most rows would be padding.

Use for a matrix or attention hot path with register spills, small verify batches, model weights streamed more than once, or expert routing that sorts without reusing weights.
Distinguish decode (generate tokens), prefill (consume prompt), and verification (evaluate several proposed tokens).
See the [generation and kernel cookbook](references/apple-gpu-generations-and-msl-rules.md) for precise predicates and exceptions.

## Quantitative Crossovers & Equations

For quantized weights `[N,K]` ($N$ output channels and $K$ inner elements) and $M$ token rows, classify by chip generation, die tier, type/layout, and how many useful tiles reach cores. NVFP4 is NVIDIA's four-bit floating-point weight format.

| Stage | Starting rule |
|---|---|
| Streamed quantized vector (`qmv`) | Use at $M=1..2$ or below the matrix minimum. Four rows per simdgroup is not free: M5 Max `#3961` drops to two for wide NVFP4. |
| Streaming matrix (`qmv_mma` / `qmv_nax`) | Only non-batched weights and $M \le 16$ **on every generation**. Minimum 3/4/6 rows depending on format/generation, `K % 128 == 0`, activation offset aligned to eight elements, weights to 16 B; see exact size gates. |
| Split the contraction (`qmm_splitk_nax`) | Use additional groups to fill idle cores, then reduce partials. Measure the $M=17..32$ gap first and sweep larger underfilled shapes. `#4781`: 1.3–2.6× geometric-mean gain on cited low-bit shapes. |
| Full matrix multiply (`qmm_int_nax` / Steel) | Metal Performance Primitives (MPP) integer path: $M \ge 32$, qualifying affine quantization, group size at least 64 and enough output tiles; else benchmark Steel 32×32 or other generation-appropriate kernels. |

`get_qmv_batch_limit`, columns `max(K,N) <= 2048 / <= 4096 / > 4096`: Ultra (`d`) `32/18/12`; `g17+` non-Ultra `33/25/13`; `g15–16` non-Ultra `13/15/13`; `g13–14` non-Ultra `14/10/7` for `g13s` and `14/10/6` otherwise.
The early matrix-vector gate uses $N K \ge 2^{20},2^{21},2^{22}$ in different regimes, with `N,K >= 4096` Ultra guards; a 2048×1024 matrix has $2^{21}$ weights.
For grouped-query attention (GQA), let $G$ query heads share one key/value cache (KV) head, $D$ be head width and HPT be the staged head-partition factor. Scratch is $4 G\,\mathrm{HPT}\,D$ bytes for 32-bit floats before bookkeeping.
At $G=16,D=128$, HPT=4 fills 32 KiB before overhead; HPT=2 uses 16 KiB plus bookkeeping (about 16.6 KiB in the cited layout).
For mixture-of-experts (MoE), sort only if $R=B L k \ge \max(64,4E)$ under the cited backend policy: with batch $B$, tokens per request $L$, top-$k$, and $E=256$ experts, rows `[64,1024)` otherwise pay sorting without grouped matrix work.

## Step-by-Step Optimization Recipe

1. **Probe before dispatch.** On pre-M3 use conservative unroll and 8 folded query rows for vector attention; on M3+ consider 32 rows and Dynamic Caching (hardware allocates on-chip storage based on active needs). Compare `threadExecutionWidth`, compiled threadgroup limit, and actual scratch.
2. **Pick the same gate for sort and grouped work.** For small batches (`<=32`) on supported M3+, consider `MoeMega`, a resident single-dispatch router/experts pipeline. On qualifying M6, `yield_simdgroup(1)` yields issue resources inside a bounded wait; it does not make an oversubscribed barrier safe.
3. **Stream only full sectors.** `BypassL1L2=3` skips GPU L1/L2, not SLC. On Apple9/M3+ use only for cold contiguous 64-byte-or-wider sector consumption with at least 320 KiB of eligible work; fragmented reads can fetch 2–4× the useful bytes. Use `__builtin_nontemporal_load` (non-reuse hint) or normal caching on older chips.
4. **Prefer public integer matrix kernels.** MPP `matmul2d` computes integer products into 32-bit integers. For a qualified private path, build Apple Intermediate Representation (AIR) bitcode from textual LLVM intermediate representation (`.ll`) for `@llvm.agx3.igemm16x16x16[.fp]`; `.fp` fuses conversion from 32-bit integer to 32-bit float. M6/Apple11 `8x16x16` can issue twice as often on the narrow tile. Version gate and keep a public fallback.
5. **Fuse dequantization with scaled dot-product attention (SDPA).** Don't materialize score matrices. The NAX floating `fgemm` truncates to 10-bit TensorFloat-32 (TF32) precision toward zero, biasing nonnegative probabilities downward. Use randomized Hadamard transform (RHT) plus 8-bit integers, absorb `log2(v_scale)` into base-2 scores for the numerator, and multiply quantized unsigned `P` by signed/appropriately rebased `V` using integer `igemm`. Normalize with the original probability mass.
6. **Protect reused SRAM.** Use a full-group `threadgroup_barrier(mem_threadgroup)` before reusing a region another simdgroup may still read and before consuming new writes. A 256-entry look-up table (LUT) of 16-bit halves for E4M3 eight-bit float (4 exponent/3 mantissa bits) uses 512 B.

### Naive (Slow/Broken) vs. Optimized (Fast/Safe)

```cpp
// Naive: sorts even if backend will execute independent vector dots.
if (routed_rows >= 64) sort_assignments();
dispatch_experts();

// Optimized dispatch pseudocode: same predicate owns the layout and the kernel.
if (supports_grouped && routed_rows >= max(64, 4 * experts)) {
    auto sorted = sort_and_index_nonempty_experts();
    grouped_matmul_and_unsort(sorted);
} else if (supports_resident_mega && batch <= 32 && all_groups_resident()) {
    run_fused_experts_with_ordered_handoffs();
} else {
    run_direct_vector_experts();
}
```

Use `sdpa_split` for the mid-row verification gap; at five draft queries times eight GQA heads, 40 folded rows fit the cited `33..128` path.
In Gated DeltaNet (GDN) recurrent compute, reassociate contractions and replace long triangular inverse loops with a masked six-multiply Neumann variant; preserve the mask and correction.
Compress optional Metal libraries with `COMPRESSION_LZMESH` (`0xE05`) only after versioning and validating the compiled payload and retaining an uncompressed fallback.

## Cross-Engine Evidence

| Receipt | What it shows |
|---|---|
| MLX `#4787`, `#4781`, `#4961`, `#5072` | 2.89× small-$M$ on M2 Pro, 1.3–2.6× split-$K$, 1.52–1.82× smaller Steel tile, and a public integer MPP path. |
| MLX `#4380`, `#4723`, `#5074` | Shared-KV HPT tradeoff, 2.20× vs regressed verify on M5 Max, and 1.51× GDN kernel speedup. |
| uzu `intrinsics/nax.rs`, `matrix_mxu.h`; mlx-lm `attention.py` | Private integer matrix path and denominator-aware scaling avoid TF32 bias and a three-launch quantized path. |
| llama.cpp `#33533`, `8fe6fb6`; Strata `#6983` | Isolated 512 B LUT gains +30.8% M2 Ultra / +5.2% M5 Max; unrelated CPU fallback removal gave 75.6× prompt speedup; software FP8 KV cost 10–12% on M5 Max. |

## Anti-Patterns & Reverted Traps

- Don't apply g15+ unrolls to fixed-register g13/g14, or confuse GQA row caps with the matrix-vector cap.
- Don't count a CUDA MoE result (`MLX #4853`) as a Metal result. Metal sorted NAX evidence is 1.17–1.46× on the cited cases.
- Don't use cache bypass for sub-sector strides, or claim a LUT speedup covers the cost of software-quantized KV decode.
- Don't overwrite former LUT/reduction storage after only a simdgroup barrier. `mlx-lm #2010` showed up to 34% numerical error from reused scratch.

## Verification Contract

1. Compile supported generations and keep driver/operating-system versions, actual scratch, registers/spill evidence, and output tile limits.
2. Sweep threshold edges (2/3/4/6/16/17/32 rows, 63/64 and `4E-1/4E` routes), aligned/misaligned tails and contiguous/random sectors.
3. Compare integer `PV` and the floating baseline against high-precision attention at long context (including 32K), report signed mean drift, probability mass and non-finite parity.
4. Stress multi-simdgroup scratch aliasing and resident-grid progress, and measure live model throughput as well as isolated kernel rate.
