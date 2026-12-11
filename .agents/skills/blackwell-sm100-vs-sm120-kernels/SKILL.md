---
name: blackwell-sm100-vs-sm120-kernels
description: Target NVIDIA Blackwell SM100/110 (B200/GB300/Thor tcgen05 UMMA + TMEM + >=2KB TMA rows) vs SM120/121 (RTX 5090/Pro 6000/Spark register mma.sync.block_scale, zero TMEM), gate GeForce FP32-acc halving via NVML, and optimize Ampere/Ada lop3 W4A16.
surprise_score: 9.1
surprise_tier: 4
effectiveness_score: 6.8
effectiveness_tier: 3
---

# NVIDIA Blackwell (`SM100/110` vs `SM120/121`) & Ampere/Ada Kernels

## When to Use

Load this skill whenever writing, porting, or tuning CUDA/PTX/CuTe/CUTLASS kernels across NVIDIA datacenter, workstation, consumer, or Jetson GPUs (paired with [m-regime-matmul-and-quant-ladders](../../../skills/common/m-regime-matmul-and-quant-ladders/SKILL.md)):

- **`cudaErrorIllegalInstruction` or silent compile failures** porting `SM100` (`B200`/`GB300`) `tcgen05` / TMEM kernels onto `SM120/121` (`RTX 5090`, `RTX Pro 6000`, `DGX Spark GB10`) or `SM110` (`Jetson Thor`).
- **TMA L2 memory bandwidth stuck at `< 50%` peak (`~109 GB/s` vs `273 GB/s` on Thor)** due to narrow `<= 1 KB` strided TMA tensor-map rows.
- **`RTX 5090` / `RTX 4090` GeForce MMA throughput drops by 50% (`+15–30%` latency)** compared to `RTX Pro 6000` / `L40S` on identical `SM120` / `SM89` silicon.
- **8–18% random register-spill swings** across `aarch64` (`Grace` / `Spark` / `Thor`) `nvcc` builds.

Deep-dive matrix: [references/nvidia-sm-isa-and-sku-matrix.md](references/nvidia-sm-isa-and-sku-matrix.md), [docs/forensics/tensorrt-edge-llm.md](../../../docs/forensics/tensorrt-edge-llm.md), and [docs/forensics/tensorfold.md](../../../docs/forensics/tensorfold.md).

## Quantitative Crossovers & Equations

1. **The Blackwell Architectural Bifurcation (`SM100/110` $\neq$ `SM120/121`)**:
   - **`SM100a` / `SM110a` (`B200`, `GB200/300`, `Jetson Thor`)**: Has **256 KB Tensor Memory (`TMEM`)** per SM + asynchronous **`tcgen05.mma`** (`UMMA`, single-thread warp issue) + `SM100` `2CTA` (`cluster_2x1x1`) multicast; **`SM110` (`Thor`) forces `1SM` (`cluster 1×1×1`)**.
   - **`SM120a` / `SM121a` (`RTX 5090`, `RTX Pro 6000`, `DGX Spark GB10`)**: Has **ZERO TMEM (`0 bytes`)** and **NO `tcgen05`**! Uses warp-synchronous register-file `mma.sync.aligned.m16n8k64.row.col.kind::f8f6f4.block_scale` (`NVFP4`/`MXFP4`/`MXFP8`) + standard `cp.async.bulk.tensor` TMA into SMEM.

2. **The `>= 2 KB` Contiguous TMA Row Law (`TRT-Edge 471d34d6`)**:
   $$\text{Bytes}_{\text{TMA\_dim0}} \ge 2048\text{ B} \implies \text{Full L2 sector utilization (`245/273 GB/s` on Thor vs `109 GB/s` at `1024 B`).}$$
   Interleave `64` output weight rows into `4096 B`-wide contiguous super-rows (`[N/64, K_bytes/64, 4096B]`) at engine build/load time.

3. **Consumer GeForce FP32-Accumulate Halving & FP16 Overflow Guard (`llama.cpp #20612`)**:
   Gaming SKUs (`RTX 4090`, `RTX 5090`) artificially **halve `mma.f32.f16.f16.f32` throughput** vs workstation/datacenter SKUs (`RTX Pro 6000`, `L40S`), whereas `mma.f16.f16.f16.f16` runs at full rate (**+15–20% prefill**). Query PCI bus ID + NVML name at init, **and keep `FP32` accumulate on deep models whose hidden norms risk `FP16` (`65,504`) saturation**.

## Step-by-Step Optimization Recipe

1. **Maintain explicit `SM100/110` (`UMMA+TMEM`) vs `SM120/121` (`mma.sync.block_scale`) kernel targets**:
   - Compile architecture-accelerated PTX (`-gencode arch=compute_100a,code=sm_100a`, `sm_110a`, `sm_120a`, `sm_121a`) — base `compute_100` / `compute_120` hides `tcgen05` and `.block_scale` instructions!
   - On `SM100` (`B200/GB300`), overlap MMA + Softmax + Correction across **3 warp-specialized `TMEM` stages** (`FlashInfer #1566`) and enable `2CTA` (`cluster_2x1x1`) TMA multicast (**1.88×** decode MLA `#2586`). On `SM110` (`Thor`), clamp cluster shape to `1×1×1`.
   - On `SM120/121`, fuse `silu_and_mul + block_scale NVFP4 quant` before `mma.sync...kind::f8f6f4.block_scale` (`FlashInfer #2176`: **2.5×**), and use **warp-group specialized DMA warps** (`cp.async.bulk` + `mbarrier`) feeding compute warps (`TensorFold #2918`: **+9.8%** on 120B).
2. **Enforce `>= 2 KB` TMA Tensor-Map Dim-0, `%globaltimer`-Paced L2 Prefetch & `SwapAB` (`TRT-Edge`, `Basalt`, `Strata`)**:
   - Repack `NVFP4`/`INT4`/`W2A16` weight planes into `64`-row interleaved panels with `dim[0] = 4096 B` and `CU_TENSOR_MAP_SWIZZLE_128B`; store `E4M3` block scales in a separate `128B`-aligned plane.
   - **Self-Throttling `%globaltimer` L2 Prefetch (`Basalt l2pace.cu`)**: Overlap next-projection weight warm-up via `cp.async.bulk.prefetch.L2` paced by `asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now))` against `target_MBps` so background L2 prefetch never starves foreground attention/norm DRAM reads!
   - **8-CTA DSMEM Cluster Radix Select & `MonoMoE SwapAB` (`Basalt`, `Strata`)**: On `SM90+`, run `256K`-vocab/indexer top-$k$ across 8-CTA Distributed Shared Memory (`mapa.shared::cluster`), and transpose small-token MoE MMA operands (`SwapAB`: `mma(W_tile, X_tile)`) so `1..8` routed tokens fill narrow `N=8` MMA columns with zero row-padding waste.
3. **Pack `W4A16` on `SM80–SM89` (`Ampere`/`Orin`/`Ada`) via `lop3` + `__dp4a`**:
   - Unpack 4-bit nibbles into `FP16x2` / `FP8_E4M3` in registers via 3-input `lop3.b32` + `fma` without lookup tables, or pair quantized weights with companion `q8_1` (`__dp4a` + hoisted `bsums`, `llama.cpp`: **1.6–4.3×** decode).
   - For online Softmax/Attention on Blackwell/Hopper, enable hardware `tanh.approx.f32` / `ex2.approx.ftz.f32` (`--use_fast_math` scoped only to safe kernels, `FlashInfer #2093`: **+50% Softmax throughput**).
4. **Eliminate the `aarch64` `nvcc` ASLR Register-Spill Lottery (`TensorFold fad7e142`)**:
   - On ARM64 Linux hosts (`GB200`, `DGX Spark`, `Thor`), always wrap `nvcc` / `ptxas` invocations in `setarch $(uname -m) -R` so pointer-ordered internal sets in `ptxas` never vary register pressure by `8–18%` across builds!

### Reference `SM100` vs `SM120` Dispatch & `>= 2 KB` TMA Descriptor

```cpp
// Runtime dispatch across Blackwell's two incompatible tensor-core ISAs
void dispatch_blackwell_fp4_linear(const DeviceProps& dev, const LinearArgs& args) {
  if (dev.major == 10 && (dev.minor == 0 || dev.minor == 1)) {
    // SM100 (B200: 2CTA cluster) vs SM110 (Jetson Thor: 1SM cluster only!)
    const int cluster_m = (dev.minor == 0 && args.M >= 128) ? 2 : 1;
    launch_sm100_tcgen05_tmem_gemm(args, cluster_m); // Uses 256 KB TMEM + >=2KB TMA rows
  } else if (dev.major == 12) {
    // SM120/121 (RTX 5090 / Pro 6000 / DGX Spark): 0 TMEM -> warp-sync block-scaled mma.sync
    launch_sm120_mma_sync_f8f6f4_block_scale(args);
  }
}

// Enforce >= 2048-byte contiguous inner TMA dimension to saturate L2->SMEM sectors
static_assert(kInterleavedRows * kTileKBytes == 4096 && 4096 >= 2048,
              "TMA dim[0] < 2KB leaves >50% of Blackwell/Thor memory bandwidth idle!");
```

## Cross-Engine Evidence

| Runtime | Commit / PR | Mechanism | Measured Result |
| :--- | :--- | :--- | :--- |
| `TensorRT-Edge-LLM` | `471d34d6`, `e649dadc`, `5136119f` | `SM110` `tcgen05` `4KB`-row TMA vs `SM120/121` resident-grid `mma.sync` | **`245/273 GB/s` (90% peak)**, **3.42×** GEMV on Thor; graph-safe Spark MoE |
| `FlashInfer` | `#1566`, `#2176`, `#2586`, `#2093` | 3-stage TMEM FA, `SM120` fused `silu+fp4`, `2CTA` MLA, fast `ex2` | **1.88×** B200 MLA, **2.5×** SM120 activation+quant, **1.5×** Softmax |
| `TensorFold` | `#2918`, `#4951`, `fad7e142` | Warp-group DMA `SM120` MoE, `16×128` small-$M$, `setarch -R` `ptxas` | **+9.8%** 120B decode, **4.11×** small-$M$, `0%` ASLR build variance |
| `llama.cpp` | `#20612`, `#26079` | NVML GeForce FP16-acc gate + overflow guard; `MMQ-few` | **+15–20%** GeForce prefill; **+23–41%** `M=8` verify |

## Anti-Patterns & Reverted Traps

- **Targeting `compute_120` instead of `compute_120a` (or emitting `tcgen05` on `SM120`)**: Fails at `ptxas` or crashes at runtime with `cudaErrorIllegalInstruction`.
- **1 KB TMA rows (`dim[0] = 1024 B`) on `SM100/110` (`TRT-Edge 471d34d6`)**: Wastes >50% of DRAM/L2 sector bandwidth (`109 GB/s` vs `245 GB/s`).
- **Blindly enabling `FP16` MMA accumulation on all GeForce models (`llama.cpp #20612`)**: Deep residual streams (`Gemma-3-27B`, `Qwen2.5-72B`) exceed `65,504` and output `NaN`; gate per model family.
- **Unrestricted `--use_fast_math` across RoPE / Kahan / GDN state reductions**: Corrupts long-context RoPE trig phases (`128K+`); apply PTX `ex2.approx` / `tanh.approx` explicitly inside bounded Softmax/MLP ops.

## Verification Contract

1. Disassemble built cubins (`cuobjdump -sass`) and verify `UTMMA` / `LDTM` on `sm_100a/110a` vs `OMMA` / `HMMA` block-scale on `sm_120a/121a` with **0 bytes local-memory spill**:
   ```bash
   # Deterministic ARM64/x86 PTX+SASS compile & spill check
   setarch $(uname -m) -R nvcc -O3 -gencode arch=compute_100a,code=sm_100a \
     -gencode arch=compute_120a,code=sm_120a -Xptxas -v kernel.cu -o kernel.cubin
   cuobjdump -sass kernel.cubin | grep -E "UTMMA|LDTM|OMMA|HMMA|STL|LDL"
   ```
2. On `aarch64`, compile the same TU twice under `setarch -R` and assert **byte-identical SASS register counts**.
3. Profile TMA read efficiency (`ncu --metrics lts__t_sectors_srcunit_tex_op_read.sum,dram__bytes_read.sum`) and verify `>= 85%` peak bandwidth on `>= 2 KB` TMA rows.
4. Pass Gate 3 (`dual_accuracy_gate.py --tier quantized`) in [five-gate-verification-and-negative-results](../../../skills/common/five-gate-verification-and-negative-results/SKILL.md).
