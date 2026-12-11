# Apple Silicon GPU Generations (`g13–g18`) & MSL Optimization Matrix

Distilled from [mlx-and-metal-fastpath-and-effectiveness.md](../../../../../docs/forensics/mlx-and-metal-fastpath-and-effectiveness.md), [mlx-metal-moe-and-multimodal-synthesis.md](../../../../../docs/cross-pollination/mlx-metal-moe-and-multimodal-synthesis.md), [mlx-core.md](../../../../../docs/forensics/mlx-core.md), and [llama-cpp.md](../../../../../docs/forensics/llama-cpp.md).

## 1. Apple GPU Microarchitecture Dispatch Table (`g13–g18`)

| Generation | SoCs | Register & Cache Physics | Matrix Hardware | Required Kernel Specialization |
| :--- | :--- | :--- | :--- | :--- |
| **`g13` (`Apple7`, M1 / A14)** | M1, M1 Pro/Max/Ultra | Fixed static SRAM/SIMD; `__builtin_nontemporal_load` | `8×8` `simdgroup_matrix<half/float>` (No native BF16 MMA) | `UNROLL=1`, `NR0=2`, `GQA_vec<=8`, software BF16 cast (`qmv_mma` `M=3..16`) |
| **`g14` (`Apple8`, M2 / A15–A16)** | M2, M2 Pro/Max/Ultra | Fixed static SRAM/SIMD; `__builtin_nontemporal_load` | `8×8` `simdgroup_matrix` + native `bfloat` | `UNROLL=1..2`, `NR0=2`, `GQA_vec<=8`, check `maxTotalThreadsPerThreadgroup` |
| **`g15–g16` (`Apple9`, M3–M4 / A17)** | M3, M4, M3 Ultra, M4 Max | **Dynamic Caching** + **`BypassL1L2=3`** (`>=64B` sector, hits SLC) | `8×8` `simdgroup_matrix` + faster `bfloat`/atomics | `NR0=4`, `GQA_vec<=32`, `qmv_mma` (`M=4..16`), persistent `MoeMega` (`batch<=32`) |
| **`g17` (`Apple10`, M5 / A19 Pro)** | M5, M5 Pro/Max (`OS>=26.2`; `A18 Pro` has no NAX) | Dynamic Caching + Metal 4 MPP + `BypassL1L2=3` | **`16×16` `NAX` Neural Accelerators** (`fgemm` 10-bit TF32 + `igemm` INT8) | `qmv_nax` (`M=4..16`), `qmm_splitk_nax`, MPP `qmm_int_nax` (`M>=32`, `1.3–1.9×`), `log2(v_scale)` `UINT8` PV, `512B` `F8_E4M3` LUT (`+30.8%` M2U / `+5.2%` M5 Max) |
| **`g18` (`Apple11`, M6 / A19+)** | M6 (`applegpu_g18*`, `OS>=26.2`) | Dynamic Caching + Metal 4 + `yield_simdgroup(1)` | **`2×` throughput `8×16×16` narrow `NAX`** (`llvm.agx3.*8x16x16`) | `Mxu8x16x16` narrow tiles for `M in [5, 16]` & low-density MoE experts; `yield_simdgroup(1)` in grid-barrier loops |

## 2. Exact `MLX` Quantized Linear & MoE Routing Thresholds (`c22548bf9` / `3c5fda5`)

| Kernel / Gate | Exact Source Predicate (`quantized.cpp` / `moe.py`) | Measured Gain / Failure Prevented |
| :--- | :--- | :--- |
| **`get_qmv_batch_limit(K, N)`** | `(<=2048, <=4096, >4096)` -> Ultra (`d`): `32/18/12`; `g17+`: `33/25/13`; `g15–16`: `13/15/13`; `g13–14`: `14/10/7(g13s)-or-6` | Prevents premature `32×64` tile launch when vector/streaming kernels win |
| **`use_qmv_mma` (`M <= 16` non-batched)** | `K % 128 == 0`, 16B weight align; `min_rows = 3` (`g13/g14` affine), `4` (Ultra/`g15+` affine or NAX 4b), `6` (FP/other NAX); `N*K >= 2^21` (`g13/14`), `2^20` (`g15+`), `2^22` (FP), Ultra `N,K >= 4096` | **2.89×** `M=8` (M2 Pro), **2.0–2.1×** `M=16` FP4 (M5 Max); `ExecuTorch #26183` **+26.3–31.6%** M2 Ultra |
| **`use_qmm_int_nax` (`M >= 32`)** | `NAX && affine && bits in {4,6,8} && gs >= 64 && dtype in {f16,bf16} && K,N % 64 == 0 && 2*tiles >= 3*cores` | **1.3–1.9×** over FP32-accumulated NAX/Steel using public Metal 4 MPP `matmul2d<int32_t>` |
| **`use_qmm_nax_splitk`** | `NAX && N,K % 64 == 0 && K % (2*max(64,gs)) == 0 && 2*tiles <= 256` (also bridges `8 <= M < M_vec` when `M*N >= 16384`) | Fills GPU cores in the `M = 17..32` gap above `qmv_mma` (`M <= 16`) |
| **MoE `[64, 4E)` Sort Mismatch** | `mlx-lm` sorts at `B*L*k >= 64`, while `GatherQMM` requires `B*L*k >= 4E` for `gather_qmm_rhs` (`[64, 1024)` at `E=256`) | Gate sort on `B*L*k >= max(64, 4E)` or dispatch `uzu` `MoeMega` (`Apple9+`, `batch <= 32`) |
| **NAX `PV` TF32 Bias Fix** | Fold `log2(v_scale)` into base-2 `QK^T` logits + `8.0` lazy rescale; run $P \cdot V$ on unsigned `uint8_t` `igemm16x16x16` | Eliminates 10-bit TF32 round-toward-zero negative bias & 3-launch `[B,Hq,qL,kL]` DRAM blowup |

