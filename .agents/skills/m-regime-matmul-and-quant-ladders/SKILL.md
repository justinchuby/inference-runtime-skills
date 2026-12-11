---
name: m-regime-matmul-and-quant-ladders
description: Dispatch quantized linear projections across the 4-tier M-regime ladder (M=1 GEMV -> M=2..24 narrow streaming MMA -> medium-M tile/Split-K -> large-M W4A4/W8A8 GEMM), hoist zero-points via activation bsums, compress scales into palettes, and guard selective FP16 outlier layers.
surprise_score: 5.7
surprise_tier: 2
effectiveness_score: 9.1
effectiveness_tier: 4
---

# M-Regime Matmul & Quantization Ladders

## When to Use

Load this skill whenever optimizing linear projections (`qkv_proj`, `o_proj`, `gate_up_proj`, `down_proj`, `lm_head`) or weight quantization formats across decode, speculative verification, continuous batching, or prefill:

- **2×–11× throughput cliff at $M \in [2, 256]$**: Two-tier (`M=1` GEMV + `64×64`/`128×128` GEMM) stacks waste up to 97% of MMA lanes or starve SMs/GPU cores during speculative verification (`M=4..64`), MTP (`M=2..16`), and MoE buckets.
- **Dynamic activation quantization (`W4A4`/`W4A8`) slower than `W4A16`** at small batch sizes ($M \le 6$).
- **Asymmetric affine weights (`w = s*q + z`) forfeit integer/FP4 Tensor Cores** because kernels unpack $q$ to FP16 just to add zero-point $z$.
- **2-bit / 3-bit / 4-bit accuracy collapse or FP16/FP8 overflow** on final decoder layers, EAGLE feature fusion, or shared experts.

Companion deep-dive tables: [`references/quant-and-m-regime-matrix.md`](references/quant-and-m-regime-matrix.md) and [`docs/cross-pollination/quantization-graph-fusion-and-collectives.md`](../../../docs/cross-pollination/quantization-graph-fusion-and-collectives.md).

## Quantitative Crossovers & Equations

Let $M$ be token rows, $K$ reduction dim, $N$ output cols, $N_{\text{CU}}$ physical compute units (SMs / GPU cores / Xe-cores), and $(B_M, B_N)$ candidate tile dimensions:

1. **4-Regime $M$-Dispatch Boundaries**:
   - **Regime I ($M = 1$, or $M \le 2$)**: Pure bandwidth-floor vector dot (`MMVQ` / `qmv_fast`) with `W4A16` / `W2A16` register dequant or pre-summed `q8_1` dot products.
   - **Regime II ($M \in [2, 24]$, $N \cdot K \ge 2^{18}$)**: **Weight-streaming narrow MMA** (`qmv_mma` $8\times 8$, `qmv_nax` $16\times 16$, `MMQ-few` 16-row MMA, ESIMD DPAS) — streams weights once while sharing them across $M$ rows in registers/SRAM (**2.89×** at $M=8$ on Metal; **+23–41%** on CUDA/ROCm).
   - **Regime III ($M \in [17, 256]$ when $G_{2\text{D}} \le \eta \cdot N_{\text{CU}}$, $\eta \in [0.5, 2.0]$)**:
     $$G_{2\text{D}}(M, N) = \left\lceil \frac{M}{B_M} \right\rceil \left\lceil \frac{N}{B_N} \right\rceil \le \eta \cdot N_{\text{CU}}$$
     Never launch `128×128` tiles below $0.5 \cdot N_{\text{CU}}$ blocks (`TensorFold #4951`: stepping down to `16×128` yields **4.11×**). Otherwise apply deterministic Split-$K$ up to $S_K \le 4$ with $K / S_K \ge 256$ (`mlx-core #4781`: **1.3–2.6×**).
   - **Regime IV ($M > 256$, $G_{2\text{D}} > \eta \cdot N_{\text{CU}}$)**: Multi-stage async `W4A4` / `W8A8` / `FP8` MMA (`tcgen05` / `wgmma` / `NAX` / `coopmat1` / L2-panel `256×256` CPU GEMM).

2. **Dual-Path Shared-Weight Crossover & Strict `W4A4` Decode Ban (`Opus B13`, `Basalt`, `mlx-core`)**:
   - **Never run `W4A4` on decode or small-$M$ verify!**: `W4A4` (`NVFP4`/`MXFP4` dynamic activation quant) causes **`+50%` KLD degradation on decode** (`Basalt`) and only beats `W4A16`/`W4A8` on pure compute-bound prefill at **`M >= 1,024` tokens** (`calibrate: M_w4a4 >= 1024`). Keep $M < 1024$ on `W4A16` ($M \le M_{\text{act}}^*$) or `W4A8` (`FP8`/`Q8_1` activations) sharing the **exact same physical 4-bit weight buffer**!
   - **Per-Chip + Per-Dtype `M` Table (`Opus B13`)**: Never hardcode a universal `M` crossover — `mlx-core` varies `qmv -> qmm` from **`M=6` to `M=33`** by Apple chip generation (`matmul.cpp:587`), and `llama.cpp` Metal varies GEMV$\to$GEMM from **`M=2` to `M=6`** by quantization format (`ggml-metal-ops.cpp:1760`)! Calibrate a `(chip, quant_dtype) -> M_crossover` table using cold-rotation sweeps ([determinism-batch-invariance-and-autotuning](../../../skills/common/determinism-batch-invariance-and-autotuning/SKILL.md)).

3. **Asymmetric Zero-Point Hoisting (`bsums`)**:
   $$\sum_{i \in b} (s_b q_i + z_b) x_i = s_b \sum_{i \in b} q_i x_i + z_b B_b, \quad B_b = \sum_{i \in b} x_i$$
   Precomputing `int16_t bsums` during companion `x -> q8` quantization keeps the inner loop 100% symmetric integer/FP4 MMA plus 1 scalar MAC per 16–32 elements (`llama.cpp #1684`).

## Step-by-Step Optimization Recipe

1. **Audit current dispatch cliffs with the bundled CLI advisor**:
   ```bash
   python skills/common/m-regime-matmul-and-quant-ladders/scripts/matmul_regime_advisor.py \
     --m 8 --n 4096 --k 4096 --num-cus 128 --weight-bits 4 --fused-act-quant
   ```
2. **Split quantized payload planes from scale/metadata planes at load/repack time**:
   - Never keep odd-byte interleaved blocks (e.g., 18B `Q4_0`, 66B `IQ2_XXS`, 17B `MXFP4`) on hot GPU/NPU paths; separate aligned bit-planes (`128B` / `2KB` TMA-aligned) from scale planes (`TensorRT-Edge-LLM 471d34d6`, `TensorFold 1672502d4`).
   - Compress repeated `(scale, bias)` pairs per projection into a **16-bit SRAM-resident palette** (`< 65,536` unique pairs, saving **20–25% metadata bytes**, `-7.19 GiB` on 120B models, `TensorFold #2760`).
3. **Multiply group/super-block scales *after* FP32 MMA accumulation**:
   - Accumulate unscaled integer/FP4 dot products into FP32 registers first, then apply `(scale, bsums * zero_point)` in FP32 to eliminate BF16 double-rounding error on 2–3 bit lattices (`TensorRT-Edge-LLM 471d34d6`, `ExecuTorch #26183`).
4. **Insert the missing Regime II (`M=2..24`) and Regime III (`G_2D <= 0.5 * N_CU`) kernels**:
   - Route $M \in [2, 24]$ to narrow MMA (`8×8` / `16×8` / `16×16`) streaming weights directly into registers/threadgroup memory without full 2D shared-memory staging.
   - Fuse dynamic activation quantization (`FP4` / `INT8` + `bsums` + optional online `FWHT-128` using rational `(x * 408 / 577) >> (log2_N / 2)` for odd $\log_2 N$) into `RMSNorm` and share it across sibling `Q+K+V` or `gate+up` projections (`FlashInfer #2233`, `ExecuTorch dd34e8da`, `TensorFold 8eb95ea22`).
5. **Preserve `<3%` high-leverage outlier escapes, compress drafters aggressively**:
   - Keep final decoder layer `o_proj`/`down_proj` (when activations approach FP16 `65,504` / FP8 `448`), MoE `router`, EAGLE `fc`, and `<2 bpw` `attn_v` at 6–16 bits via selective mixed-precision layer promotion.
   - Quantize speculative MTP/DFlash `lm_head` to **4-bit group-32 `affine4`** (`+16.4%` decode, zero target distribution drift).
6. **Pair with platform kernel skills**: `skills/platforms/cuda-nvidia/blackwell-sm100-vs-sm120-kernels`, `skills/platforms/apple-silicon-metal/metal-simdgroup-nax-and-quant-kernels`, `skills/platforms/amd-rocm-hip/rdna-cdna-wmma-and-vgpr-discipline`, `skills/platforms/vulkan-intel-xpu-webgpu/vulkan-coopmat-command-batching-and-tp`, or `skills/platforms/mobile-npu-arm-cpu/arm-kleidiai-sme-sve-and-big-little-scheduling`.

### Reference Dispatch & `bsums` Pattern

```cpp
// 4-regime M-dispatch + symmetric integer MMA with hoisted zero-point bsums
Kernel select_qlinear_kernel(int M, int N, int K, int num_cus, bool fused_act_quant) {
  const int m_w4a8_crossover = fused_act_quant ? 1 : 6;
  const int m_w4a4_crossover = 1024; // Ban W4A4 below M=1024 (+50% decode KLD)
  if (M == 1) return Kernel::QMV_Vector_W4A16;                        // Regime I: pure BW floor
  if (M <= 16 && (int64_t)N * K >= (1LL << 18)) return Kernel::QMV_Narrow_MMA_16x8; // Regime II: streaming MMA
  const int grid_128 = ((M + 127) / 128) * ((N + 127) / 128);
  if (grid_128 <= num_cus / 2) return (M <= 32) ? Kernel::GEMM_16x128_SplitK : Kernel::GEMM_32x64_SplitK; // Regime III
  if (M >= m_w4a4_crossover) return Kernel::GEMM_W4A4_SharedWeight;   // Regime IVa: compute-bound W4A4 prefill
  return (M > m_w4a8_crossover) ? Kernel::GEMM_W4A8_SharedWeight : Kernel::GEMM_W4A16_LargeTile; // Regime IVb
}

// Post-FP32-MMA super-block scale + hoisted zero-point epilogue (1 MAC per 32 weights)
float finish_group32(int32_t mma_q_dot_x, int16_t act_bsum, uint16_t pal_idx, const half2* palette) {
  const float2 sb = __half22float2(palette[pal_idx]); // {scale, zero_point}
  return sb.x * static_cast<float>(mma_q_dot_x) + sb.y * static_cast<float>(act_bsum);
}
```

## Cross-Engine Evidence

| Runtime | Commit / PR | Mechanism | Measured Result |
| :--- | :--- | :--- | :--- |
| `TensorFold` | `#4951`, `#2760` | `16×128` small-$M$ tile (`blocks <= 0.5*SMs`) + 16b scale palette | **4.11×** small-$M$ GEMM; **-7.19 GiB RAM**, **+3.2% decode** |
| `mlx-core` | `#4787`, `#4781` | `qmv_mma`/`qmv_nax` ($M \in [3,16]$) + dynamic Split-$K$ | **2.89×** at $M=8$; **1.3–2.6× geomean** at $M \in [17,256]$ |
| `TensorRT-Edge-LLM` | `471d34d6`, `e649dadc` | Shared-weight `W4A16` ($M \le 4$) + `W4A4` ($M > 4$); split-plane `W2A16` | **3.42×** NVFP4 on Thor; **1.4–1.7×** `W2A16` 74B in 24 GB |
| `llama.cpp` | `#1684`, `#26079`, `#33533` | `q8_K.bsums[16]` ZP hoist; `MMQ-few`; 512B Metal `F8_E4M3` LUT | **+23–41%** at $M=8$; **75× PP** (`4.5 -> 340 tok/s`) on Metal |
| `ExecuTorch` | `dd34e8da` (`#19866`) | `SpinQuant` `8da4w` + rational `408/577` int32 FHT on KleidiAI | **2.6× decode**, **4.3× prefill**, **-49.8% RSS** on SD 8 Gen 3 |

## Anti-Patterns & Reverted Traps

- **Calibrating $M$-crossovers on single-layer warm microbenchmarks (`TensorFold #1741` revert)**: Single-layer loops stay L2-resident (`M=64` won microbench by `2.6×`), but multi-layer serving streams cold weights from DRAM (`M=64` regressed 16-stream serve by **-6.7%** vs `M=128`). Always sweep crossovers across **full cold-weight multi-layer forward passes**.
- **Folding odd-power Hadamard $1/\sqrt{2}$ into dynamic activation quant scales (`ExecuTorch dd34e8da`)**: Inflates activation variance across 30+ residual layers and clips INT4/INT8 activations; apply explicit rational `408/577` bit-shift inside the integer butterfly.
- **Pre-MMA BF16 scale multiplication on 2–3 bit weights (`TRT-Edge 471d34d6`)**: Rounding `q * sub_scale` into BF16 before MMA causes severe perplexity loss; multiply scales in FP32 *after* MMA.
- **Quantizing EAGLE-4 `fc` or DFlash's final decoder layer (`TRT-Edge 471d34d6`)**: Collapses speculative acceptance length `AL`; keep both in FP16/BF16.

## Verification Contract

1. Run `python skills/common/m-regime-matmul-and-quant-ladders/scripts/matmul_regime_advisor.py --self-test`.
2. Verify cold-L2 multi-layer latency across $M \in \{1, 2, 4, 8, 16, 32, 64, 128, 512\}$ (no single $M$ bucket may regress $>2\%$).
3. Pass the 4-layer teacher-forced Gate 3 check (`dual_accuracy_gate.py --tier quantized`, or `--tier aggressive_lowbit` for `W2A16`) in [`../five-gate-verification-and-negative-results/SKILL.md`](../../../skills/common/five-gate-verification-and-negative-results/SKILL.md).
