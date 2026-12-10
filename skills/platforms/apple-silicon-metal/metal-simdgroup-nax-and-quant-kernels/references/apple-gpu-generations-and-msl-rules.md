# Apple Silicon GPU Generations (`g13–g17`) & MSL Optimization Matrix

Distilled from [docs/forensics/mlx-core.md](../../../../../docs/forensics/mlx-core.md), [docs/forensics/llama-cpp.md](../../../../../docs/forensics/llama-cpp.md), and [docs/cross-pollination/attention-uma-and-register-diet.md](../../../../../docs/cross-pollination/attention-uma-and-register-diet.md).

## 1. Apple GPU Microarchitecture Dispatch Table

| Generation | SoCs | Register Architecture | Matrix Hardware | Required Kernel Specialization |
| :--- | :--- | :--- | :--- | :--- |
| **`g13` (M1 / A14)** | M1, M1 Pro/Max/Ultra | Fixed static SRAM/SIMD | `8×8` `simdgroup_matrix<half/float>` (No native BF16 MMA) | `UNROLL=1`, `NR0=2`, software BF16 cast (`llama.cpp` fallback) |
| **`g14` (M2 / A15–A16)** | M2, M2 Pro/Max/Ultra | Fixed static SRAM/SIMD | `8×8` `simdgroup_matrix` + native `bfloat` | `UNROLL=1..2`, `NR0=2`, check `maxTotalThreadsPerThreadgroup` |
| **`g15–g16` (M3–M4 / A17–A18)** | M3, M4, M4 Max, M3 Ultra | **Dynamic Caching** (shared Reg/TG/L1 pool) | `8×8` `simdgroup_matrix` + faster `bfloat`/atomics | `NR0=4`, `32×32` / `64×32` Steel GEMM, `qmv_mma` (`M=3..16`) |
| **`g17` (M5 / A19)** | M5, M5 Pro/Max | **Dynamic Caching** + Metal 4 | **`16×16` `NAX` Neural Accelerators** | `qmv_nax` (`M=3..16`), `64×64` NAX Steel GEMM (`3.3–4.5×`), 512B `F8_E4M3` LUT (`75×`) |
