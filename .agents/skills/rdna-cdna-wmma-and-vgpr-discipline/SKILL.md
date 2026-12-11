---
name: rdna-cdna-wmma-and-vgpr-discipline
description: Optimize AMD ROCm/HIP kernels across RDNA3.5/Strix Halo (gfx1151), RDNA4 (gfx1201), and CDNA3/4 (MI300X/MI355X) via 0-bit-exact INT8 WMMA prefill, RDNA4 BF16 1-ULP recurrent drift guards, multi-row shared KV walks, pp8 Stream-K, and zero-VGPR-spill CI gates.
surprise_score: 8.9
surprise_tier: 4
effectiveness_score: 7.2
effectiveness_tier: 3
---

# AMD ROCm / HIP: RDNA & CDNA WMMA, Multi-Row KV & VGPR Discipline

## When to Use

Load this skill whenever writing, porting, or debugging HIP / `rocWMMA` / `Composable Kernel` / `aiter` shaders across AMD APUs (`Ryzen AI Max+ 395 Strix Halo gfx1151`), discrete Radeon (`RX 9070 XT gfx1201`), or Instinct (`MI300X/MI325X/MI355X` CDNA3/4), paired with [m-regime-matmul-and-quant-ladders](../../../skills/common/m-regime-matmul-and-quant-ladders/SKILL.md):

- **Prefill on `Strix Halo` (`gfx1151`) or `RDNA4` (`gfx1201`) runs `35–55%` below hardware matrix peak** due to scalar/vector dot loops instead of `IU8` WMMA.
- **Speculative decoding / code generation regresses `-6.2%` on `RDNA4`** after adding a BF16 WMMA verify kernel on a hybrid recurrent (`GDN`/`Mamba`) model.
- **Unified-memory `Strix Halo` (`128 GB`) OOMs or loses bandwidth** under `mmap` or `hipHostMalloc` weight buffers.
- **Adding a tiny epilogue or loop unroll drops ROCm kernel throughput by `30–50%`** due to crossing a VGPR occupancy cliff or spilling to scratch VRAM.

Deep-dive matrix: [references/amd-gfx-isa-and-vgpr-matrix.md](references/amd-gfx-isa-and-vgpr-matrix.md), [docs/forensics/tensorfold.md](../../../docs/forensics/tensorfold.md), and [docs/forensics/llama-cpp.md](../../../docs/forensics/llama-cpp.md).

## Quantitative Crossovers & Equations

1. **0-Bit-Exact `INT8` WMMA Prefill (`TensorFold 40328547`)**:
   Both `v_dot4_i32_i8` (`M=1..4`) and `v_wmma_i32_16x16x16_iu8` / `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32` (`M >= 8`) compute **exact integer inner products** in `int32`! Switching MoE & dense `Q8_0`/`Q4_K` (`q8_1` activation) prefill to `INT8` WMMA yields **+40.3% to +54.9% prefill throughput** with **0-bit numerical difference** vs scalar/dot4 paths.

2. **The RDNA4 `BF16` WMMA 1-ULP Recurrent Drift Hazard (`TensorFold 57805d5f`)**:
   Unlike `INT8` WMMA, `gfx1201` `BF16` WMMA (`16×16×16`) accumulates internal dot products in a different rounding tree than `M=1` `v_dot2_f32_bf16`. On recurrent `GDN`/`Mamba` state projections (`in_proj_qkvz`), that **1-ULP mantissa delta** shifts greedy token trajectories during multi-row speculative verify and **regresses 2-stream code tok/s by `-6.2%`**! Keep recurrent state-feeding projections on `IU8` WMMA or bit-matched FP32 dot paths.

3. **`8 KB` LDS Tile Cap & `pp8` Stream-K Crossover (`TensorFold`, `llama.cpp`)**:
   - Keep per-workgroup LDS `<= 8 KB` on RDNA3.5/RDNA4 (`64 KB` CU LDS $\implies \ge 8$ concurrent workgroups/WGP).
   - Enable persistent **Stream-K** at `M == 8..32` (`pp8`) when standard `64×64` tiles leave $> 40\%$ of WGPs idle during the final wave (**+8–19%** verify throughput).

## Step-by-Step Optimization Recipe

1. **Dispatch `IU8` (`16×16×16`) WMMA on `gfx11` / `gfx12` (`Wave32`) vs `MFMA` on `gfx942/950` (`Wave64`)**:
   - Guard wave-size intrinsics (`__ballot`, lane masks `uint32_t` vs `uint64_t`) cleanly between RDNA (`warpSize == 32`) and CDNA (`warpSize == 64`).
   - Repack `Q4` / `Q8` tiles and companion `q8_1` activations (`bsums` hoisted) to feed `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12` (`gfx1201`) / `_gfx11` (`gfx1100/1151`), applying group scales in FP32 *after* the integer WMMA loop.
2. **Walk Shared KV Pages Across Multiple Query Rows per Wave (`TensorFold` Multi-Row KV)**:
   - During speculative verification (`M_verify = 4..16`) and GQA (`H_q / H_kv = 4..16`), pack `[GQA * M_verify]` query vectors into LDS (`<= 8 KB`) and stream each K/V block from HBM/LPDDR5X **once** per wave (**+20–35%** attention verify).
3. **Enforce RDNA4 FP16 KV Default, `64 MiB WeightArena` & HIP VMM *Map-All-Before-Zero* (`Strata`, `llama.cpp`)**:
   - **Never default RDNA4 (`gfx1201`) KV to FP8**: software bit-unpacking regresses `RX 9070 XT` decode by **`-17%`** vs FP16 (`Strata` capability router); dispatch `FP16` or integer-friendly `K8V4` ([kv-quantization-and-tail-accuracy](../../../skills/common/kv-quantization-and-tail-accuracy/SKILL.md)), and disable mid-regime per-expert kernel switching on HIP (`#6791`).
   - **Sub-allocate weights from `64 MiB` `WeightArena` slabs (`Strata`)**: Replacing thousands of individual `hipMalloc` calls cuts ROCm page-table/TLB walk overhead for **+20.5% decode throughput** on RX 9070 XT!
   - **HIP VMM *Map-All-Before-Zero* Law (`llama.cpp 5173db096`)**: On Linux ROCm (`hipMemMap` + `hipMemSetAccess`), **map and set access permissions on ALL virtual address granules BEFORE issuing `hipMemset`** — interleaving `map -> memset -> map` stalls the ROCm KFD VM page-table lock by `10–50×`!
   - **Consumer `Strix Halo` / RDNA3 Zero-ROCm Option (`Magnitude`)**: When ROCm userland is unavailable or slower on APUs, route directly to Vulkan 1.4 `KHR_cooperative_matrix` (`632 vs 500 tok/s`, see [vulkan-coopmat-command-batching-and-tp](../../../skills/platforms/vulkan-intel-xpu-webgpu/vulkan-coopmat-command-batching-and-tp/SKILL.md)); on ROCm UMA, always disable `mmap` (`#26081`) and `hipHostMalloc` (`#28604`).
4. **Enforce CI VGPR Spill == 0 & Safe HIP Stream Cancel Drain (`llama.cpp #32365`)**:
   - Compile HIP kernels with `-Rpass-analysis=kernel-resource-usage` (`--save-temps` / `llvm-objdump`) in CI: fail any PR that introduces **`> 0` `ScratchSize` / VGPR spill bytes** or drops target waves-per-SIMD (`__launch_bounds__(256, 4)`).
   - When cancelling an aborted request on a HIP stream, **drain/synchronize in-flight kernels before freeing or recycling arena/KV blocks** to prevent GPU VM faults (`TensorFold`).

### Reference RDNA `IU8` WMMA Inner Loop & `__launch_bounds__` VGPR Guard

```cpp
// Wave32 RDNA3.5 (gfx1151) / RDNA4 (gfx1201) 0-bit-exact INT8 WMMA + post-MMA FP32 scale
using int32x8_t = int32_t __attribute__((ext_vector_type(8)));
using int32x4_t = int32_t __attribute__((ext_vector_type(4)));

__global__ __launch_bounds__(128, 4) // Hard-cap VGPRs (>=4 waves/SIMD) & 0 scratch spills!
void q8_wmma_16x16_prefill(const int32x4_t* __restrict__ w_i8,
                           const int32x4_t* __restrict__ x_i8,
                           const float* __restrict__ w_scale,
                           const float* __restrict__ x_scale, float* out, int K16) {
#if defined(__gfx12__)
  int32x8_t acc = {0, 0, 0, 0, 0, 0, 0, 0};
  for (int k = 0; k < K16; ++k) {
    // Bit-exact integer inner product — zero mantissa drift vs v_dot4_i32_i8!
    acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
        true, w_i8[k], true, x_i8[k], acc, false);
  }
  out[threadIdx.x] = static_cast<float>(acc[0]) * (w_scale[0] * x_scale[0]);
#endif
}
```

## Cross-Engine Evidence

| Runtime | Commit / PR | Mechanism | Measured Result |
| :--- | :--- | :--- | :--- |
| `TensorFold` | `40328547`, `57805d5f` | `gfx1151`/`gfx1201` `IU8` WMMA prefill + RDNA4 BF16 GDN guard | **+40.3% to +54.9% PP** (`0-bit` diff); avoids **-6.2%** GDN drift |
| `llama.cpp` | `#26081`, `#28604`, `#32365` | `Strix Halo` `mmap`/`hipHostMalloc` disable + CI VGPR spill gate | Eliminates `2×` RAM OOM, restores full LPDDR5X BW, `0` spills |
| `vLLM` / `SGLang` | `aiter` MI300X/MI355X | Asm-tuned `MFMA` FP8/MXFP4 + custom P2P XGMI allreduce | **1.4–2.1×** MI300X/MI355X MoE & MLA throughput |

## Anti-Patterns & Reverted Traps

- **Mixing `gfx1201` BF16 WMMA verify with `v_dot2` 1-row decode on recurrent models (`TensorFold 57805d5f`)**: 1-ULP mantissa mismatch degrades speculative acceptance and E2E tok/s (`-6.2%`).
- **Using `hipHostMalloc` or `mmap` for weights on `Strix Halo` (`llama.cpp #26081, #28604`)**: Triggers PCIe/CPU cache-coherency snoops on every GPU read and duplicates physical pages.
- **Hardcoding `warpSize == 32` in HIP reductions**: Silently corrupts upper 32 lanes on `MI300X`/`MI355X` (`Wave64`).

## Verification Contract

1. Parse `-Rpass-analysis=kernel-resource-usage` compiler output and assert **`ScratchSize == 0` (`0` VGPR spills)** and `LDS <= 8192 B` on latency-critical decode/verify kernels:
   ```bash
   hipcc -O3 --offload-arch=gfx1151 --offload-arch=gfx1201 \
     -Rpass-analysis=kernel-resource-usage -c q8_wmma.hip -o q8_wmma.o 2>&1 | tee rocm_vgpr.log
   # Fail CI if any kernel spills VGPRs to scratch memory
   ! grep -E "VGPRSpillCount: [1-9]|ScratchSize: [1-9]" rocm_vgpr.log
   ```
2. Assert exact **0-ULP integer output match** between `M=1` `v_dot4_i32_i8` and `M=16` `wmma_i32_16x16x16_iu8` before float scale multiplication.
3. On hybrid recurrent (`GDN`/`Mamba`) models on `gfx1201`, verify `drafted == undrafted` greedy `token_sha256` parity across 256 tokens ([five-gate-verification-and-negative-results](../../../skills/common/five-gate-verification-and-negative-results/SKILL.md)).
