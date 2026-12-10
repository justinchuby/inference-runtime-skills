# AMD ROCm (`RDNA3.5`, `RDNA4`, `CDNA3/4`) ISA & Memory Reference

Distilled from [docs/forensics/tensorfold.md](../../../../../docs/forensics/tensorfold.md) and [docs/forensics/llama-cpp.md](../../../../../docs/forensics/llama-cpp.md).

## 1. Architecture Comparison (`gfx1151` vs `gfx1201` vs `gfx942/gfx950`)

| Target | Hardware | Wave Size | Preferred Low-Bit Matrix Op | Memory / Allocation Rule |
| :--- | :--- | :--- | :--- | :--- |
| **`gfx1151` (RDNA3.5 APU)** | Ryzen AI Max+ 395 (`Strix Halo`, up to 128 GB LPDDR5X) | `Wave32` | `wmma_i32_16x16x16_iu8_w32` (`0-bit` exact) | **Disable `mmap` & `hipHostMalloc`**; stream into `hipMalloc` device heap |
| **`gfx1201` (RDNA4 dGPU)** | Radeon RX 9070 / 9070 XT | `Wave32` | `wmma_i32_16x16x16_iu8_w32_gfx12` + `FP8` WMMA | Guard recurrent `GDN`/`Mamba` projections against `BF16` WMMA 1-ULP drift; `LDS <= 8 KB` |
| **`gfx942` / `gfx950` (CDNA3/4)** | Instinct MI300X, MI325X, MI355X | **`Wave64`** | `mfma_f32_16x16x32_fp8` / `mfma_scale_f32_16x16x128_f8f6f4` | Use `uint64_t` lane masks, `aiter` asm kernels, and 1-shot XGMI custom collectives |
