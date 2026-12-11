---
name: metal-simdgroup-nax-and-quant-kernels
description: Optimize Apple Silicon Metal kernels across M1-M5 (g13-g17) using qmv_mma/qmv_nax M=3..16 streaming bridges, Metal 4 512B threadgroup F8_E4M3 LUTs, 2-pass FlashDecode + GQA qmul caching, Neumann GDN inverse, and M1/M2 vs M3-M5 register-diet specialization.
surprise_score: 9.8
surprise_tier: 4
effectiveness_score: 7.9
effectiveness_tier: 3
---

# Apple Silicon Metal SIMDGroup, M5 NAX & Quantization Kernels

## When to Use

Load this skill whenever writing or tuning `.metal` shaders (`MSL`) on macOS / iOS Apple Silicon (`M1–M5`, `A17–A19`) across `MLX`, `llama.cpp`, `TensorFold`, or `LiteRT-LM` (complements [m-regime-matmul-and-quant-ladders](../../../skills/common/m-regime-matmul-and-quant-ladders/SKILL.md) and [hybrid-recurrent-and-sparse-attention](../../../skills/common/hybrid-recurrent-and-sparse-attention/SKILL.md)):

- **Speculative verify / MTP / MoE (`M=3..16`) falls into an occupancy valley** between `M=1` `qmv` and `32×32` `Steel` GEMM.
- **M1/M2 (`applegpu_g13/g14`) kernel regresses `-20% to -45%` or fails threadgroup launch** after adding loop unrolling that sped up M3/M4/M5 (`g15–g17`).
- **Software bit-manipulation FP8 (`F8_E4M3`) dequantization bottlenecks prompt processing** (`< 10 tok/s`) on Macs lacking native FP8 ALU.
- **Long-context GQA decode (`GQA >= 4..16`, `L >= 8K`) underutilizes GPU cores** or `threadgroup` memory reuse silently corrupts activations.

Deep-dive reference: [references/apple-gpu-generations-and-msl-rules.md](references/apple-gpu-generations-and-msl-rules.md), [docs/forensics/mlx-core.md](../../../docs/forensics/mlx-core.md), and [docs/cross-pollination/attention-uma-and-register-diet.md](../../../docs/cross-pollination/attention-uma-and-register-diet.md).

## Quantitative Crossovers & Equations

1. **Apple GPU Generational Register-File Cliff (`g13/g14` Fixed vs `g15–g17` Dynamic Caching + NAX)**:
   - **`M1 / M2` (`g13 / g14`, Metal Arch `< 150`)**: Fixed static per-SIMD register file. Exceeding `~104` FP32-equiv registers drops `maxTotalThreadsPerThreadgroup` below `1024` (`< 512` above `128` regs) and spills to slow device DRAM! Force **`UNROLL=1`, `NR0=2`**, and conservative tile blocking (`mlx-core #4973`).
   - **`M3 / M4` (`g15 / g16`)**: Hardware **Dynamic Caching** carves register + threadgroup + L1 from unified SRAM dynamically; tolerates wider `NR0=4` / `32×32` Steel tiles.
   - **`M5` (`g17`, Metal 4 `NAX`)**: Neural Accelerators inside GPU cores expose **`16×16` `NAX` matrix ops** (`UMMA=64`, `BK=64/128`), delivering **3.3×–4.5× higher FP16/4-bit prefill** than `8×8` `simdgroup_matrix` (`mlx-core #4046`, `llama.cpp #25686`).

2. **The `M in [3, 16]` Streaming-Weight MMA Bridge (`mlx-core #4787`)**:
   $$\text{Dispatch } \begin{cases}
   M \in \{1, 2\}: & \texttt{qmv\_fast} \text{ (`simd_sum` vector dot)} \\
   M \in [3, 16],\; N \cdot K \ge 2^{18}: & \texttt{qmv\_mma} \text{ (`8×8` M1–M4) / } \texttt{qmv\_nax} \text{ (`16×16` M5)} \implies \mathbf{2.89\times}\text{ at } M=8 \\
   M > 16: & \texttt{Steel qmm} \text{ (`32×32` / `64×64` + dynamic Split-}K \le 4\text{)}
   \end{cases}$$

3. **512-Byte Threadgroup `F8_E4M3` LUT Law (`llama.cpp #33533`)**:
   Every byte $b \in [0, 255]$ of `F8_E4M3` maps bijectively to `half lut[256]` (`512 bytes` total in zero-bank-conflict `threadgroup half[256]`), turning `4.5 tok/s` bitwise emulation into **`340 tok/s` (`75×` speedup)** on M5!

## Step-by-Step Optimization Recipe

1. **Specialize MSL Function Constants & Direct `.ll` AIR `llvm.agx3.*` Intrinsics (`mlx-core`, `uzu`)**:
   - Pass `[[function_constant(0)]] const int arch_gen` (`13/14` M1/M2 fixed reg file vs `15/16` M3/M4 Dynamic Caching vs `17+` M5/M6 NAX).
   - **Undocumented AGX3/M5/M6 AIR Intrinsics (`uzu` build-time `.ll` $\to$ `.air`)**: Public MSL `tensor_ops` omits native `INT8` tensor cores and fine-grained cache hints! Assembling LLVM `.ll` directly unlocks **`@llvm.agx3.simdgroup.igemm16x16x16`** (`INT8xINT8->INT32`), **`igemm16x16x16.fp`** (`INT8xINT8 * scale -> FP32` in hardware!), **M6 `applegpu_g18s` dual `2× igemm8x16x16`**, **`BypassL1L2=3` streaming loads** (must coalesce `>= 64 B` per simdgroup or suffer a **4× LSU sector penalty**!), and **M6 `yield_simdgroup(1)`** between dependent MMA chains.
2. **Add `qmv_mma` / `qmv_nax` (`M=3..16`, `calibrate:` per chip/dtype) + `BN=64` Narrow-Expert MoE Tiles**:
   - Stream quantized weights directly into registers (like `qmv`), dequantize once (`| 0x43004300u` magic bias or `512 B` `F8_E4M3` LUT), and multiply against $M$ cached activation rows; calibrate `(chip, quant_dtype) -> M_crossover` (`2..33`).
   - For narrow MoE experts (`N_expert % 128 == 64`), dispatch `BN = 64` tiles (**2.3×–3.8×** speedup).
3. **Accelerate Long-Context GQA Attention with 2-Pass FlashDecode + `qmul` SRAM Sharing (`mlx-core #4973`, `llama.cpp`)**:
   - Fold all `qmul = H_q / H_kv` query heads (and speculative verify tree rows sharing a KV head) into the **same threadgroup** so each K/V cache line is read from Unified Memory **once** (`+4–8%` short, `+25%+` long GQA).
   - Switch from 1-pass to **2-pass partitioned FlashDecode** (`32` KV blocks/partition + log-sum-exp combine) as soon as `(B * H_kv) < 2 * N_gpu_cores` and `L_kv >= 1024`.
4. **Use 6-Multiply Neumann Series + Associative Reorder for GDN (`mlx-core #5074`)**:
   - Compute chunk-32 $(I + A)^{-1} = (I-A)(I+A^2)(I+A^4)(I+A^8)(I+A^{16})$ via `simdgroup_matrix` and reorder associative state decay right-to-left (`64 -> 8` registers/thread).
5. **Enforce the `threadgroup_barrier(mem_threadgroup)` Reuse Invariant (`llama.cpp #32461`)**:
   - Whenever two stages alias a `threadgroup` union/scratch array (e.g., K-tile staging followed by softmax reduction), place `threadgroup_barrier(mem_threadgroup)` **both after the last read of Stage 1 AND after the write of Stage 2** (`simdgroup_barrier` only synchronizes 32 threads, NOT a multi-simdgroup threadgroup!).

### Reference `512B` Threadgroup `F8_E4M3` LUT & `threadgroup_barrier` Guard

```metal
kernel void dequant_f8_e4m3_qmm_tile(
    device const uint8_t* w_fp8 [[buffer(0)]],
    constant half* global_e4m3_table [[buffer(1)]], // 256-entry constant table
    threadgroup half shared_lut[256],               // 512B SRAM LUT -> 75x faster than bitwise!
    uint tid [[thread_index_in_threadgroup]]) {
  if (tid < 256) shared_lut[tid] = global_e4m3_table[tid];
  threadgroup_barrier(mem_threadgroup);             // Mandatory full-TG barrier before reads!

  uint32_t packed4 = reinterpret_cast<device const uint32_t*>(w_fp8)[tid];
  half4 w = half4(shared_lut[packed4 & 0xFF], shared_lut[(packed4 >> 8) & 0xFF],
                  shared_lut[(packed4 >> 16) & 0xFF], shared_lut[packed4 >> 24]);
  // Before reusing `shared_lut` memory for an output reduction, barrier AGAIN:
  threadgroup_barrier(mem_threadgroup);
}
```

## Cross-Engine Evidence

| Runtime | Commit / PR | Mechanism | Measured Result |
| :--- | :--- | :--- | :--- |
| `mlx-core` | `#4787`, `#4046`, `#4853`, `#5074` | `qmv_mma`/`qmv_nax`, M5 NAX `Steel`, `BN=64` MoE, Neumann GDN | **2.89×** `M=8`; **3.3–4.5×** M5 PP; **3.8×** MoE; `8×` fewer GDN regs |
| `llama.cpp` | `#33533`, `#25686`, `#32461` | 512B threadgroup `F8_E4M3` LUT, Metal 4 NAX, smem barrier fix | **75×** FP8 PP (`4.5 -> 340 tok/s`); zero multi-SG race corruption |
| `TensorFold` | `qwen35-ane-share` (negative) | Column-parallel GPU + Apple ANE decode split | **Rejected**: `IOSurface` sync + FP16 drift lost to pure Metal GPU |

## Anti-Patterns & Reverted Traps

- **Using `simdgroup_barrier` when reusing `threadgroup` memory across `>1` simdgroups (`llama.cpp #32461`)**: Warp 0 overwrites `threadgroup` SRAM while Warp 1 is still reading Stage 1, causing non-deterministic accuracy corruption under load.
- **Applying M4/M5 unroll counts (`UNROLL=4`) globally to M1/M2 (`mlx-core #4973`)**: Exceeds `g13/g14` fixed register file, halving occupancy or crashing `MTLComputeCommandEncoder` dispatch when `threadsPerThreadgroup > pipeline.maxTotalThreadsPerThreadgroup`.
- **Splitting single-token decode matmuls across Apple GPU + ANE (`TensorFold`)**: Keep decode 100% on Metal GPU; reserve ANE/BNNS only for isolated vision/audio encoders (`LiteRT-LM`).

## Verification Contract

1. Assert `threadsPerThreadgroup <= pipeline.maxTotalThreadsPerThreadgroup` dynamically at pipeline creation and check XCode / `xcrun metal` compiler stats for **0 bytes stack spill** across both `applegpu_g13s` and `applegpu_g17s` targets:
   ```bash
   # Offline compile MSL for M1 (g13) and M5 (g17) to verify zero register spill
   xcrun -sdk macosx metal -O3 -std=metal3.1 -c kernels.metal -o kernels.air
   xcrun -sdk macosx metallib kernels.air -o kernels.metallib
   MTL_SHADER_VALIDATION=1 MTL_DEBUG_LAYER=1 ./bench_metal_qmv_mma --m-list 1,4,8,16,64
   ```
2. Run 100-iteration race stress on multi-simdgroup kernels with `MTL_SHADER_VALIDATION=1` to confirm zero `threadgroup` barrier hazards.
3. Pass Gate 3 (`dual_accuracy_gate.py --tier quantized`) in [five-gate-verification-and-negative-results](../../../skills/common/five-gate-verification-and-negative-results/SKILL.md).
