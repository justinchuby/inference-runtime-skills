# Quantization Co-Design & 4-Regime $M$-Dispatch Reference Matrix

Distilled from [`docs/cross-pollination/quantization-graph-fusion-and-collectives.md`](../../../../docs/cross-pollination/quantization-graph-fusion-and-collectives.md) and the 7 Phase 1 forensic reports in [`docs/forensics/`](../../../../docs/forensics/README.md).

## 1. Cross-Platform 4-Regime $M$-Ladder Lowering Table

| $M$ Regime | Universal Condition | CUDA (`SM80..121`) | Apple Metal (`M1..M5`) | AMD ROCm (`CDNA/RDNA`) | Vulkan / Intel Xe2 | ARM / x86 CPU & NPU |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Regime I: Pure Decode** | $M = 1$ (or $M \le 2$) | `MMVQ` (`dp4a` + `q8_1`) or 4-`lop3` `W4A16` GEMV; `prefetch.global.L1` **only** on `SM121` GB10 (`#26705`) | `qmv_fast` (halve rows/simdgroup $4 \to 2$ when $N \ge 4096$ on NVFP4 `#3961`) | `MMVQ` / `v_dot2_f32_bf16` (`ne11 < 4`, `#33448`) | 32-col `uvec4` Q4 tile GEMV (`1672502d4`, **3.0×**) | KleidiAI `8da4w` GEMV / SVE bit-split `svusdot` (`#31736`) |
| **Regime II: Speculative / Micro-Batch** | $M \in [2, 24]$ and $N \cdot K \ge 2^{18}$ | `MMQ-few` 16-row 2-stage ring (`#26079`, `#32610`) or `nvfp4A16` ($M \le 6$) | `qmv_mma` ($8\times 8$, M1–M4) / `qmv_nax` ($16\times 16$, M5) (`#4787`, **2.89×**) | `MMQ` lowered crossover at $M \ge 4$ (`#33448`, **+34–39%**) | ESIMD XMX DPAS multi-col ($M \in [2,80]$, `#29864`); 4-row cap on Vulkan (`7ef716e5c`) | Multi-row KleidiAI `rhs` packed microkernel; `decode_1` / `verify_K` NPU signature |
| **Regime III: Tile-Starved Medium-$M$** | $M \in [17, 256]$ and $\lceil M/B_M \rceil \lceil N/B_N \rceil \le \eta N_{\text{CU}}$ | `16×128` aspect tile (`TensorFold #4951`, **4.11×**) or deterministic Split-$K$ | `32×32` Steel GEMM / 1-barrier `4×(16×64)` `qmm_t_nax_splitk` (`#4682`, `#4781`) | `pp8` Stream-K / Split-$K$ gated by CU occupancy | SIMD8 `16×16` `coopmat1` (`#32706`, **1.72×**) + `coopmat2` Stream-K (`#28528`) | L2-panel unpack **disabled** for $M < 32$ (`#27851`) |
| **Regime IV: Compute-Bound Prefill** | $M > 256$, grid saturates $N_{\text{CU}}$ | `tcgen05` UMMA+TMEM (`SM100/110`) vs `mma.sync.block_scale` (`SM120/121`) + fused `rmsnorm_fp4quant` | Multi-stage `NAX` `matmul2d` + 512B `half[256]` LUT for `F8_E4M3` (`#33533`, **75×**) | 0-bit-exact `16×16×16` IU8 WMMA (`731c6c1f1`, **+38–45%**) | Full `KHR_cooperative_matrix` `dq8ca_q4gsw` | `256×256` L2-tiled K/IQ unpack ($M \ge 32$, **3–6×**); static NPU `{128..1024}` chunks |

## 2. `PC-PMML` Composite Quantization Checklist

1. **Offline SpinQuant / Cayley Folding**: Absorb $R_1, R_2$ into weights at export time (`0` runtime FLOPs).
2. **Plane Separation**: Emit `payload_plane` (128B/2KB aligned) and `palette_idx_plane` (`uint16_t` into `<65,536` `(scale, zero_point)` pairs).
3. **Fused Input Prologue**: `RMSNorm -> Rational FWHT-128 (408/577) -> Companion Quant + bsums[16]` shared across `Q/K/V` and `gate/up`.
4. **Post-MMA Epilogue**: `acc_fp32 = mma_unscaled(q_w, q_x); out = s * acc_fp32 + z * bsums`.
