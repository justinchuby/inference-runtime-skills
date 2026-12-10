---
name: vulkan-coopmat-command-batching-and-tp
description: Accelerate cross-vendor Vulkan LLM runtimes via load-time 32-column uvec4 Q4 repacking, 128-dispatch open VkCommandBuffer batching, KHR_cooperative_matrix (16x16 / SIMD8), SPIR-V SpecConstant de-scalarization bans, and 200 us spin-wait multi-GPU TP.
---

# Vulkan Cooperative Matrix, Command Batching & Multi-GPU TP

## When to Use

Load this skill whenever optimizing cross-vendor `Vulkan` / `GLSL` / `SPIR-V` inference backends across AMD, Intel, NVIDIA, Qualcomm Adreno, or ARM Mali GPUs (`llama.cpp`, `ExecuTorch`, `LiteRT-LM`), paired with [m-regime-matmul-and-quant-ladders](../../../common/m-regime-matmul-and-quant-ladders/SKILL.md) and [liveness-safe-graph-fusion-and-arenas](../../../common/liveness-safe-graph-fusion-and-arenas/SKILL.md):

- **Vulkan decode is 30–60% slower than native CUDA/HIP/Metal** due to `vkQueueSubmit` CPU overhead or strided 18-byte `Q4_0`/`Q4_K` byte-loads.
- **Changing a `#define` constant into a SPIR-V `constant_id` (`SpecConstant`) regresses shader speed by `2×–4×`** due to mysterious scratch-memory register spills!
- **Multi-GPU Vulkan Tensor Parallelism (`TP=2..4`) stalls `0.5–2 ms` per layer** on `vkWaitForFences` / OS futex wakeups.
- **Integrated Vulkan GPUs (`Radeon 890M/8060S`, `Intel Arc iGPU`) allocate `2×` model RAM** and OOM on `mmap`.

Deep-dive reference: [references/vulkan-spirv-and-batching-rules.md](references/vulkan-spirv-and-batching-rules.md), [docs/forensics/llama-cpp.md](../../../../docs/forensics/llama-cpp.md), and [docs/cross-pollination/attention-uma-and-register-diet.md](../../../../docs/cross-pollination/attention-uma-and-register-diet.md).

## Quantitative Crossovers & Equations

1. **Open `VkCommandBuffer` Dispatch Batching Sweet Spot (`llama.cpp`)**:
   $$\text{Submits per Token} = \left\lceil \frac{N_{\text{dispatches}}}{B_{\text{cmd}}} \right\rceil, \quad B_{\text{cmd}} \in [128, 256]$$
   Submitting every op individually (`1,500+` `vkQueueSubmit`s/tok) burns `8–20 ms` of WDDM / Linux DRM ioctl overhead; keeping **one `VkCommandBuffer` open for `128–256` dispatches** with explicit `VkMemoryBarrier2` cuts submission overhead by **`> 90%`** without triggering Windows TDR timeouts on heavy prefill.

2. **Load-Time 32-Column `uvec4` Q4 Tile Repack (`llama.cpp`, `ExecuTorch`)**:
   Repacking row-major 4-bit blocks at model load time into **32-column interleaved `uvec4` (`16-byte`) strips** + aligned FP16 scale lanes replaces `4×` unaligned `uint8_t` gather loads + bitfield shifts with **one coalesced 128-bit `uvec4` load per lane** (**+25–45%** `MMVQ` decode bandwidth).

3. **200 µs Host Spin-Poll Window for Multi-GPU Vulkan TP (`llama.cpp #34027`)**:
   Spinning on timeline semaphore / mapped completion counters for **`T_spin = 200 µs`** in userspace before falling back to `vkWaitSemaphores` kernel sleep avoids Linux/Windows scheduler wakeup latency and delivers **+54% multi-GPU Vulkan decode tok/s**.

## Step-by-Step Optimization Recipe

1. **Ban SPIR-V `SpecConstant` (`constant_id`) from Private-Array Sizes & Unrolled Loop Bounds!**:
   - In `glslc` / `DXC` / driver JITs (`Mesa RADV`, `ANV`, `NVIDIA SPIR-V`), array declarations like `float acc[SPEC_CONST_N];` or `#pragma unroll` loops bounded by a `SpecConstant` cannot be scalarized at SPIR-V compile time — the driver **spills `acc[]` to VRAM scratch memory** (`-50% to -75%` throughput)!
   - **Fix**: Compile a small static permutation table of **compile-time `#define` shader variants** (`DK=64, 128, 256`, `BN=32, 64`), reserving `SpecConstant` strictly for branchless scalar flags or grid bounds that never size register arrays!
2. **Repack Quantized Weights at Load Time + Dispatch `VK_KHR_cooperative_matrix`**:
   - Stream-repack `Q4_0`/`Q4_K`/`IQ4` weights during load (`1.02×` RSS window) into `32-col` `uvec4`-aligned tiles; disable `mmap` automatically whenever `VkPhysicalDeviceProperties.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU` (`llama.cpp #26081`).
   - Route $M=1..2$ to subgroup `subgroupAdd` `uvec4` GEMV, $M \in [3, 16]$ to narrow `8×8`/`16×8` subgroup/coopmat (`SIMD8` on Intel, `Wave32` on RDNA), and $M > 16$ to `VK_KHR_cooperative_matrix` (`16×16×16` `INT8`/`FP16` into `FP32`).
3. **Batch `128` Dispatches per `VkCommandBuffer` with Fine-Grained `VK_KHR_synchronization2`**:
   - Record dispatches continuously into an open command buffer, inserting `VkMemoryBarrier2` (`COMPUTE_SHADER_BIT`, `SHADER_WRITE_BIT -> SHADER_READ_BIT`) **only** when a tensor's producer dispatch occurred since the last barrier (identical to Metal's untracked read/write hazard set!).
   - Flush every `128` dispatches on prefill (prevents Windows `2s` WDDM TDR resets) and once per full forward pass on decode.
4. **Scale Multi-GPU Vulkan TP with Timeline Semaphores + `200 µs` Spin (`llama.cpp #34027`)**:
   - Split KV heads and column/row shards across Vulkan devices, synchronize via `VK_KHR_timeline_semaphore` + host-coherent staging rings (when external P2P memory is absent), spin-polling `vkGetSemaphoreCounterValue` / mapped `std::atomic` for `200 µs` before sleeping, and enforce symmetric `T_wire` rounding (`#22299`).

### Reference SPIR-V Scalar-Safe Shader vs `SpecConstant` Trap

```glsl
#version 450
#extension GL_KHR_shader_subgroup_arithmetic : enable
// GOOD: Compile-time #define guarantees SPIR-V scalarization into VGPRs (0 scratch spill!)
#ifndef HEAD_DIM_VEC4
#define HEAD_DIM_VEC4 32  // 128 dims / 4 -> compiled for {16, 32, 64} permutations
#endif
// SAFE SpecConstant usage: scalar scale/gate flag ONLY — NEVER array size `vec4 q_reg[SPEC_D]`!
layout(constant_id = 0) const float LOG2_SCALE = 0.125;

layout(local_size_x = 32, local_size_y = 1, local_size_z = 1) in;
layout(binding = 0) readonly buffer QBuf { vec4 q[]; };
void main() {
  vec4 q_reg[HEAD_DIM_VEC4]; // 100% register-promoted across RADV, ANV, NV, Adreno!
  #pragma unroll
  for (int i = 0; i < HEAD_DIM_VEC4; ++i) q_reg[i] = q[i] * LOG2_SCALE;
}
```

## Cross-Engine Evidence

| Runtime | Commit / PR | Mechanism | Measured Result |
| :--- | :--- | :--- | :--- |
| `llama.cpp` | `#34027`, `#26081`, `ggml-vulkan` | `200 µs` TP spin, iGPU `mmap` disable, `128`-op batching, `coopmat` | **+54%** multi-GPU Vulkan TP; **2–3×** prefill; `0` iGPU `2×` OOM |
| `ExecuTorch` | Vulkan `Q4gsw` / `8da4w` | Load-time `uvec4` 4-bit weight repack + texture/SSBO split | **2.1–2.8×** mobile Adreno/Mali GPU decode |

## Anti-Patterns & Reverted Traps

- **Sizing GLSL local arrays or `#pragma unroll` trip counts with `layout(constant_id = ...)`**: `spirv-opt` leaves `OpAccessChain` into `Function`-storage arrays dynamically indexed until driver JIT, frequently spilling to global memory.
- **Unbounded single `VkCommandBuffer` for `8K`-token prefill on Windows**: Exceeds the `2.0 s` WDDM Timeout Detection & Recovery (`TDR`) watchdog and resets the display driver (`VK_ERROR_DEVICE_LOST`); chunk prefill submits to `<= 128` dispatches.
- **Enabling `mmap` on `VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU` (`llama.cpp #26081`)**: Doubles physical RAM usage across OS page cache and Vulkan host-visible heap.

## Verification Contract

1. Inspect compiled SPIR-V (`spirv-dis`) on hot GEMV/FA shaders to verify private accumulators are SSA scalar/vector registers, **not** dynamically indexed `OpVariable ... Function` arrays:
   ```bash
   glslc --target-env=vulkan1.3 -O -DHEAD_DIM_VEC4=32 flash_attn.comp -o flash_attn.spv
   spirv-dis flash_attn.spv | grep -E "OpSpecConstant|OpAccessChain.*Function"
   # Run Khronos synchronization validation across 128-dispatch command buffers
   VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation VK_LAYER_ENABLES=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT ./bench_vk
   ```
2. Run `VK_LAYER_KHRONOS_validation` (`syncval` enabled) across 32 batched decode steps and assert **0 read-after-write / write-after-write synchronization hazards**.
3. On integrated Vulkan GPUs, verify Peak Host + Device RAM during load stays `<= 1.05 * weight_bytes`:
   ```bash
   # Verify UMA detection disables mmap double-allocation on Strix Halo / Intel iGPU
   GGML_VK_VISIBLE_DEVICES=0 ./llama-bench -m model-q4_k_m.gguf --mmap 0 -p 512 -n 128
   ```
4. Pass Gate 3 Dual Accuracy (`cosine >= 0.995`, `norm_ratio in [0.98, 1.02]`) in [five-gate-verification-and-negative-results](../../../common/five-gate-verification-and-negative-results/SKILL.md).
