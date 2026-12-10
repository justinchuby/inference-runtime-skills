# NVIDIA Compute Capability, Tensor Core ISA & SKU Gating Reference

Distilled from [docs/forensics/tensorrt-edge-llm.md](../../../../../docs/forensics/tensorrt-edge-llm.md), [docs/forensics/tensorfold.md](../../../../../docs/forensics/tensorfold.md), and [docs/forensics/sota-ecosystem.md](../../../../../docs/forensics/sota-ecosystem.md).

## 1. SM Generation & Tensor-Core Capability Matrix

| Arch Target | Representative GPUs | TMEM | Primary Low-Bit MMA Instruction | Cluster / TMA Rules | Memory Hierarchy Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`sm_80` / `sm_87`** | A100, Jetson AGX Orin | 0 B | `mma.sync.aligned.m16n8k16` (`FP16`/`BF16`), `m16n8k32` (`INT8`/`INT4`), `__dp4a` | `cp.async.ca/cg` (16B) | Orin (`sm_87`) is non-coherent UMA: use L2-cached `cudaMalloc`, never `cudaMallocManaged` |
| **`sm_89`** | L40S, RTX 4090 | 0 B | `mma.sync...e4m3.e4m3` (`FP8`) + `W4A16` `lop3` | `cp.async` (16B) | **GeForce RTX 4090 halves FP32-acc MMA** (`#20612`); check NVML SKU |
| **`sm_90a`** | H100, H200, GH200 | 0 B | `wgmma.mma_async` (warpgroup 128 threads, reg/SMEM -> reg) | TMA `cp.async.bulk.tensor` + `2CTA` multicast | PDL (`griddepcontrol`) supported; use `SWIZZLE_128B` |
| **`sm_100a`** | B200, GB200, GB300 | **256 KB/SM** | `tcgen05.mma` (`UMMA`, 1-thread issue, SMEM/TMEM -> TMEM) | **`2CTA` (`2×1×1`)** + **`>= 2 KB` TMA rows** | Needs `-DCUTLASS_ENABLE_GDC_FOR_SM100=1` for PDL! |
| **`sm_110a`** | Jetson AGX Thor | **256 KB/SM** | `tcgen05.mma` (`UMMA`, `NVFP4`/`FP8`/`FP16`) | **`1SM` (`1×1×1`) only** + **`>= 2 KB` TMA rows** | `273 GB/s` non-coherent LPDDR5X (`245 GB/s` achieved with `4 KB` TMA rows) |
| **`sm_120a` / `sm_121a`** | RTX 5090, RTX Pro 6000, DGX Spark (`GB10`) | **0 B** | `mma.sync.aligned.m16n8k64...kind::f8f6f4.block_scale` | `1×1×1` TMA into SMEM; **NO `tcgen05`** | **GeForce RTX 5090 halves FP32-acc**; `GB10 Spark` is C2C LPDDR5X (`disable mmap`, use `cudaMallocAsync`) |
