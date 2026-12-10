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
