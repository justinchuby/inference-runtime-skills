---
name: vulkan-coopmat-command-batching-and-tp
description: Accelerate cross-vendor Vulkan 1.3/1.4 LLM runtimes via (vendor, driver, UMA, arch) register/occupancy rules, zero-ROCm RDNA3/Strix Halo coopmat + RADV/LLPC workarounds, WC MOVNTDQA + conditional-rendering TDR guards, Adreno QCOM coopmat, and 200 us spin TP.
surprise_score: 8.7
surprise_tier: 4
effectiveness_score: 6.9
effectiveness_tier: 3
---

# Vulkan Cooperative Matrix, Driver Register Diets & Multi-GPU TP

## When to Use

Load this skill whenever optimizing cross-vendor `Vulkan` / `GLSL` / `SPIR-V` inference backends across AMD (`RADV`/`LLPC`), Intel (`ANV`), NVIDIA, Qualcomm Adreno, or ARM Mali GPUs (`llama.cpp`, `Magnitude`, `RustingStrata`, `uzu`, `ExecuTorch`), paired with [m-regime-matmul-and-quant-ladders](../../../skills/common/m-regime-matmul-and-quant-ladders/SKILL.md) and [attention-kernel-scheduling-and-split-kv](../../../skills/common/attention-kernel-scheduling-and-split-kv/SKILL.md):

- **Consumer AMD RDNA3 / Strix Halo (`gfx1151`) needs near-ROCm speed (`632 vs 500 tok/s`) without ROCm driver friction** via pure Vulkan 1.4 `KHR_cooperative_matrix`.
- **Vulkan FlashAttention or `coopmat` regresses `2×–40×` on Intel Arc, Qualcomm Adreno, or RDNA** due to driver-specific register spills, occupancy over-subscription, or `RADV`/`AMDVLK` SPIR-V miscompiles.
- **Long PCIe CPU$\to$GPU expert uploads or GPU spin-waits trigger Windows/Linux 2 s TDR (`VK_ERROR_DEVICE_LOST`)**.
- **Integrated Vulkan GPUs (`Radeon 890M/8060S`, `Intel Arc iGPU`) allocate `2×` model RAM** on `mmap`.

Deep-dive reference: [references/vulkan-spirv-and-batching-rules.md](references/vulkan-spirv-and-batching-rules.md), [docs/forensics/magnitude.md](../../../docs/forensics/magnitude.md), and [docs/forensics/tip-of-main-silent-baselines.md](../../../docs/forensics/tip-of-main-silent-baselines.md).

## Quantitative Crossovers & Equations

1. **Open `VkCommandBuffer` Dispatch Batching + TDR Budget (`llama.cpp`, `RustingStrata`)**:
   $$\text{Submits per Token} = \left\lceil \frac{N_{\text{dispatches}}}{B_{\text{cmd}}} \right\rceil, \quad B_{\text{cmd}} \in [128, 256]$$
   Keeping one `VkCommandBuffer` open for `128–256` dispatches cuts WDDM/DRM `vkQueueSubmit` overhead by **`> 90%`**. When spinning on host DMA in GPU shaders, cap each dispatch at **`2^19` (`524,288`) polls** (`< 2 s` TDR) and chain `4` dispatches gated by `VK_EXT_conditional_rendering` (`RustingStrata gpu.rs`).

2. **Zero-ROCm RDNA3 / Strix Halo Vulkan 1.4 `coopmat` (`Magnitude #374–#385`)**:
   `VK_KHR_cooperative_matrix` (`16×16×16` FP16/BF16 $\to$ FP32) + subgroup shuffle Q8 activation reuse + `VK_EXT_external_memory_host` reaches **`632 tok/s` vs `500 tok/s` ROCm** (`1.26×`) on Strix Halo Qwen3.5-35B-A3B Q4_0 with zero ROCm SDK dependency.

3. **Vendor-Tuple `(vendor, driver, UMA, arch)` FlashAttention & `coopmat` Dispatch (`llama.cpp ggml-vulkan.cpp:1510`)**:
   - **`coopmat1` doubled rows**: Enable **only on UMA** (`Strix Halo` / RDNA3/4 APU); discrete PCIe cards hit register ceilings.
   - **Intel `Arc A770`**: Force **1 row/thread** (`128` 32B regs/thread ceiling); larger `D` spills immediately.
   - **Qualcomm Adreno (`D > 128`)**: Cap `block_rows <= 8` (`277fc1220`) to avoid a **40× register-spill + TDR reset**, and pack vectors into `f16` `coopmat` via `OpCompositeConstructCoopMatQCOM` (`uzu`).
   - **AMD RDNA (`gfx11`/`gfx12`)**: Reserve dummy **`26 KB` / `30 KB` shared memory** in FA shaders to cap occupancy at `2–3` workgroups/WGP and prevent L1/VGPR thrashing (`ggml-vulkan.cpp:1580`).
   - **200 µs Host Spin-Poll Multi-GPU TP (`llama.cpp #34027`)**: Userspace timeline-semaphore spin for `200 µs` yields **+54% multi-GPU Vulkan decode tok/s**.

## Step-by-Step Optimization Recipe

1. **Use SPIR-V `SpecConstant` Properly + Audit `VK_KHR_pipeline_executable_properties`!**:
   - `llama.cpp` uses `SpecConstant` (`constant_id`) heavily across `100+` shaders (`Dk`, `Dv`, ` Br`, `Bc`) where `spirv-opt --freeze-spec-const` folds them cleanly at pipeline creation. **Only** replace `SpecConstant` with `#define` variants when `VK_KHR_pipeline_executable_properties` reports non-zero `ScratchSize` / `Spill` on a specific driver!
2. **Apply the 3 Mandatory `RADV` / `AMDVLK (LLPC)` `coopmat` Compiler Workarounds (`Magnitude`)**:
   - Emit explicit SPIR-V **`OpFmaKHR`** (`coopMatMulAdd`) rather than decomposed mul+add (`RADV NIR` misoptimizes decomposed accumulators).
   - Strip `#if` compile-time dead branches around `coopmatLoad` rather than relying on runtime `if (false)` (`LLPC` hoist crash).
   - Route zero-initialization through a single `coopmat<float, ...>(0.0)` helper so `AMDVLK` allocates uniform SGPRs instead of duplicating VGPR constants.
3. **Stream Host$\to$GPU Miss Experts via Write-Combining `MOVNTDQA + mfence` (`RustingStrata`)**:
   - Map `HOST_VISIBLE | HOST_COHERENT` (non-cached WC) staging BAR memory and copy with **`_mm256_stream_load_si256` (`MOVNTDQA`) + `_mm_mfence()`** so CPU reads never pollute LLC and GPU reads complete without TDR timeouts.
   - Disable `mmap` whenever `deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU` (`llama.cpp #26081`).
4. **Batch `128` Dispatches per `VkCommandBuffer` + `200 µs` Timeline-Semaphore TP**:
   - Insert `VkMemoryBarrier2` (`COMPUTE_SHADER_BIT`) only on true producer-consumer hazards; flush every `128` dispatches on prefill.

### Reference `(vendor, UMA, arch)` Dispatch & `VK_KHR_pipeline_executable_properties` Audit

```cpp
// Per-(vendor, UMA, arch) FlashAttention tile selector (llama.cpp + Magnitude + uzu)
FaVkConfig select_fa_vk_tile(VkVendorId vendor, bool is_uma, uint32_t head_dim) {
  if (vendor == VK_VENDOR_ID_INTEL)    return {/*rows_per_thread=*/1, /*shmem_pad=*/0};
  if (vendor == VK_VENDOR_ID_QUALCOMM) return {/*block_rows=*/head_dim > 128 ? 8u : 16u, 0};
  if (vendor == VK_VENDOR_ID_AMD)      return {/*double_rows=*/is_uma ? 2u : 1u, /*shmem_pad=*/26 * 1024};
  return {1u, 0u};
}
```

## Cross-Engine Evidence

| Runtime | Commit / File | Mechanism | Measured Result |
| :--- | :--- | :--- | :--- |
| `Magnitude` | `#374–#385` | Zero-ROCm Vulkan 1.4 `coopmat` + 3 `RADV`/`LLPC` workarounds | **`632 tok/s` vs `500 tok/s` ROCm** (`1.26×`) on Strix Halo |
| `llama.cpp` | `ggml-vulkan.cpp:1510`, `#34027`, `#26081`, `277fc1220` | `(vendor, UMA)` FA dispatch, Adreno `block_rows<=8`, `200 µs` TP spin, iGPU `mmap=0` | Eliminates **40×** Adreno spill, **+54%** multi-GPU TP, `0` iGPU OOM |
| `RustingStrata` | `src/gpu.rs` | `MOVNTDQA + mfence` WC BAR upload + `VK_EXT_conditional_rendering` `2^19` poll | Zero 2 s Windows/Linux TDR resets under PCIe expert streaming |
| `uzu` | `backends/vulkan/` | Qualcomm `OpCompositeConstructCoopMatQCOM` vector-to-matrix ALU path | Tensor-core throughput from vector Q4 unpack on Adreno |

## Anti-Patterns & Reverted Traps

- **Applying a single cross-vendor tile shape or blanket `coopmat1` doubled rows across discrete + UMA GPUs (`llama.cpp`)**: Spills `Arc A770` (`>128` GRFs) and `Adreno` (`40×` slowdown at `D > 128`).
- **Skipping `VK_KHR_pipeline_executable_properties` scratch checks**: Silent driver JIT spills turn compute-bound `coopmat` shaders into VRAM-bound scratch thrash.
- **Unbounded GPU spin-wait or >128-dispatch `8K` prefill on WDDM (`RustingStrata`)**: Trips the 2.0 s OS TDR watchdog; bound polls to `2^19` + conditional rendering.
- **Enabling `mmap` on `VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU` (`llama.cpp #26081`)**: Doubles physical RAM usage.

## Verification Contract

1. Query `VK_KHR_pipeline_executable_properties` on compiled pipelines (`RADV`, `ANV`, `NV`, `QCOM`) and assert `ScratchSize == 0` / `Spill == 0`.
2. Run `VK_LAYER_KHRONOS_validation` (`syncval` enabled) across 32 batched decode steps and assert **0 synchronization hazards**:
   ```bash
   VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation VK_LAYER_ENABLES=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT ./bench_vk
   ```
3. On integrated Vulkan GPUs, verify Peak Host + Device RAM during load stays `<= 1.05 * weight_bytes`.
4. Pass Gate 3 (`--tier quantized` or `--tier lossless`) in [five-gate-verification-and-negative-results](../../../skills/common/five-gate-verification-and-negative-results/SKILL.md).
