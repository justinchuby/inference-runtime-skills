# Graph Fusion Liveness & 4-Quadrant Unified Memory Reference

Distilled from [`docs/cross-pollination/attention-uma-and-register-diet.md`](../../../../docs/cross-pollination/attention-uma-and-register-diet.md), [`docs/cross-pollination/quantization-graph-fusion-and-collectives.md`](../../../../docs/cross-pollination/quantization-graph-fusion-and-collectives.md), and [`docs/diagrams/README.md`](../../../../docs/diagrams/README.md).

## 1. The 4-Quadrant UMA Decision Matrix

| Quadrant | Hardware Examples | Weight Loading Strategy | Dynamic KV / Arena Strategy | Fatal Anti-Pattern |
| :--- | :--- | :--- | :--- | :--- |
| **Q1: Coherent Apple UMA** | M1–M5 Mac, iPhone/iPad A17–A19 | 16 KB-aligned `mmap` + `newBufferWithBytesNoCopy` + `MADV_DONTNEED` after copy-repack | `MTLHeap` / dynamic buffers sharded across **`<= 32` `MTLResidencySet`s** (`<= 5%` working set each) | Single monolithic `MTLResidencySet` (`0.39 tok/s` thrash) or adding `mmap` buffers to residency set |
| **Q2: Non-Metal Desktop/Server iGPU & C2C** | AMD Strix Halo (`gfx1151`), Intel Arc/Lunar Lake iGPU, NVIDIA GB10 Spark (`SM121`) | **Disable `mmap` (chunked file-stream loader)**; read `8 MiB` `O_DIRECT` / buffered spans into device-local / `cudaMallocAsync` pool | `cuMemMap` / device-local pool; keep `< 16 KB` metadata in separate pinned pool | `mmap` (`2×` page-cache + GTT RAM) or `hipHostMalloc` on weights (CPU cache-snoop collapse) |
| **Q3: Non-Coherent Tegra SoC** | Jetson Orin (`SM87`), Jetson Thor (`SM110`) | Chunked `fread` `< free_ram` or active-span `cudaHostRegister` -> GPU repack into L2-cached `cudaMalloc` -> `munmap` | Shared-scratch dual `IExecutionContext` + `cuMemMap` virtual KV | `cudaMallocManaged` (page-fault migration storms + coherency stalls) |
| **Q4: Mobile NPU + CPU/GPU** | Snapdragon QNN HTP, Dimensity NeuroPilot, Tensor EdgeTPU | `16 MB`-capped streaming into `AHardwareBuffer`/`ION` + single-delegate CPU fallback release (`-3 GB`) + `(len,sha256)` dedup | Compile-time greedy-by-size 3-arena (`SRAM` vs `DRAM` `mem_id`) + post-plan view erasure | `MADV_DONTNEED` on `MAP_PRIVATE` COW-patched FlatBuffer pages |

## 2. `SVH-VCA` Fusion & Arena Compiler Pass Order

1. **Pass 1**: Erase identity permute/reshape chains (`#25695`).
2. **Pass 2**: Iterative `vertical_fusion || byte_scored_horizontal_fusion(distance=0, dfs_acyclic)` emitting `elem_to_loc` stride descriptors (`#4953`).
3. **Pass 3**: Lower `cat`/`slice`/`split` to compile-time byte-offset constraints (`_cat_nop`, `#22651`) and delete the view ops.
4. **Pass 4**: Inject `alloc_dep(live_source, fused_consumer)` edges (`#27301`), then run greedy-by-size `SharedObject` interval packing (`#21840`).

## 3. The 4-Level `RMSNorm` & Sublayer Epilogue/Prologue Fusion Ladder

| Level | Fused Kernel / Pattern | Bytes / Launches Eliminated | Provenance & Measured Gain | Mandatory Guard / Backend Caveat |
| :--- | :--- | :--- | :--- | :--- |
| **Level 1: Residual + Norm + Scale** | `r = x + res` written once; variance reduction + `r * rsqrt(var + eps) * weight` kept in registers/SRAM | Cuts `[M, H]` global passes from `5` down to `3` (`read x, read res, write r, write y`) | `llama.cpp #28024, #29393` (**+4.2–4.8% E2E**); `SGLang`/`vLLM` AVX-512 `add_rmsnorm` | **x86 CPU Gap**: `ggml-cpu` only fuses `F32` `RMS_NORM + MUL`, missing `ADD` and `BF16` — fuse `ADD + RMS_NORM + MUL` in one SIMD pass! |
| **Level 2: Norm + Companion Quant (+ FWHT-128)** | `Add + RMSNorm + Scale + Optional FWHT-128 + NVFP4/MXFP4/Q8_K(+bsums)` | Eliminates standalone dynamic quant kernel & `[M, H]` FP16/BF16 write+read; drops $M_{\text{act}}^*$ from `4..6` to **`1`** | `FlashInfer #2233` `add_rmsnorm_fp4quant` (**1.74×**, `4.4 vs 7.6 µs` on B200); `TRT-Edge rmsnorm_quant`; `TensorFold 8eb95ea2` 8-warp `fwht128` `rot_in` | Share the single rotated/quantized activation buffer across sibling projections (`Q/K/V` or `gate/up`) |
| **Level 3: Per-Head QK-Norm + RoPE + KV Scatter** | `QK-RMSNorm + MUL + RoPE + VIEW + SET_ROWS (+ FP8 KV Quant)` | Collapses `5–6` tiny memory-bound head-wise launches into `1` kernel | `llama.cpp #26767, #34163`; `FlashInfer #1924` (**5.7×**, `0.031 vs 0.178 ms` on GB300); `TRT-Edge e649dadc` (**+9–17% prefill**) | Must assert `use_count == 1` on every elided intermediate node (`#34163`) after stripping identity `VIEW`s (`ExecuTorch #25695`) |
| **Level 4: Topology & Hyper-Connection (`HC`) Guards** | Batch-invariant `STRUCTURAL` pass + `alloc_dep` + fused Sinkhorn `[4,4]` / SMEM `HC` norm-mix | Eliminates `24×` tiny launches/layer on DeepSeek-V4 `HC` & prevents `ubatch` arena re-reservation | `llama.cpp #26578` (**eliminates 32% of decode op time** on Strix Halo), `#29986`, `#27301`; `TensorFold ee13555c` (**-40%** kernel time at `M=3072`) | Never branch Phase-1 graph topology on `ubatch` (`#29986`); gate SMEM `HC` readout fusion at **`M >= 768`** (`M=256` regresses `+12.5%` from occupancy loss) |

