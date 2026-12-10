# Vulkan `SPIR-V`, Cooperative Matrix & Command Batching Reference

Distilled from [docs/forensics/llama-cpp.md](../../../../../docs/forensics/llama-cpp.md) and [docs/cross-pollination/attention-uma-and-register-diet.md](../../../../../docs/cross-pollination/attention-uma-and-register-diet.md).

## 1. Cross-Vendor Vulkan Capability & Subgroup Matrix

| Vendor / Driver | Subgroup Size | Matrix Extension | Critical Driver / Memory Gotcha |
| :--- | :--- | :--- | :--- |
| **AMD (`RADV` / AMDVLK)** | `32` (`Wave32`) or `64` | `VK_KHR_cooperative_matrix` (`16×16×16` `IU8`/`FP16`) | Disable `mmap` on integrated APUs (`Strix Halo`, `890M`) |
| **Intel (`ANV` / Windows Xe)** | `8`, `16`, or `32` (`reqd_subgroup_size`) | `VK_KHR_cooperative_matrix` (`DPAS` `8×16` / `16×16`) | Request explicit `VK_EXT_subgroup_size_control` (`16` for Xe2 DPAS, `8/16` for GEMV) |
| **NVIDIA Vulkan** | `32` | `VK_KHR_cooperative_matrix` + `VK_NV_cooperative_matrix2` | Avoid SPIR-V `SpecConstant` array bounds; batch `128–256` dispatches |
| **Qualcomm Adreno / ARM Mali** | `64` / `16` | `uvec4` / `rgba16f` texture gather + `dotPacked4x8EXT` | Prefer `readonly image2D`/`texelFetch` for L1 texture-cache weight streaming on mobile GPUs |
