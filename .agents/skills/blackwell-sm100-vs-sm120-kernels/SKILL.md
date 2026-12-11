---
name: blackwell-sm100-vs-sm120-kernels
description: Target NVIDIA Blackwell SM100/110 (B200/GB300/Thor tcgen05 UMMA + TMEM + >=2KB TMA rows) vs SM120/121 (RTX 5090/Pro 6000/Spark register mma.sync.block_scale, zero TMEM), gate GeForce FP32-acc halving via NVML, and optimize Ampere/Ada lop3 W4A16.
surprise_score: 9.1
surprise_tier: 4
effectiveness_score: 6.8
effectiveness_tier: 3
---

# Pick NVIDIA kernels by instruction set, memory, and product

## When to Use

### Mental Model (First Principles)

A graphics processing unit (GPU) has many streaming multiprocessors (SMs), which run threads in groups of 32 called warps.
Each SM has fast private registers and shared memory (SMEM), an on-chip scratchpad that threads in a cooperative thread array (CTA, or thread block) can share.
Tensor Cores are dedicated matrix-multiply units; different generations feed them from registers, SMEM, or a separate on-chip Tensor Memory (TMEM).
A kernel can be legal on two chips yet fail on one because its scratchpad is too big, or run slowly because only a few blocks fit at once.
The portable Parallel Thread Execution (PTX) instructions you write are not the machine instructions in the final binary, often called SASS; check both the hardware limits and the compiled result.

Use this when porting a tiled multiply, quantization kernel, or mixture-of-experts (MoE) kernel; when a chip rejects an instruction; or when bandwidth drops after changing tile layout.
Decode generates new tokens; prefill processes prompt tokens. Compare tiny decode, verification, and large prefill shapes separately.
Read the [hardware matrix and cookbook](references/nvidia-sm-isa-and-sku-matrix.md) for instruction signatures and dispatch details.

## Quantitative Crossovers & Equations

Let $M$ be active token rows, $K$ the inner matrix dimension, and $N$ the number of output channels. One kibibyte (KiB) is 1,024 bytes.

| Target | Multiply and memory path |
|---|---|
| SM80/86/87/89: Ampere, Jetson Orin, Ada | `cp.async` asynchronously copies global memory to SMEM; `ldmatrix` loads matrix fragments into registers; `mma.sync` performs warp-synchronous multiply-accumulate (MMA). SM80 has 164 KiB shared per SM; SM86/89 opt-in per block is 99 KiB, not 164. Read both attributes. |
| SM90: Hopper | `wgmma.mma_async` issues asynchronous MMA from four warps (128 threads); Tensor Memory Accelerator (TMA) moves multidimensional tiles. Distributed SMEM (DSMEM) lets clustered CTAs access peer scratch; a reported two-CTA test achieved 2.82 TB/s, not off-chip bandwidth. |
| SM100/103/110: datacenter Blackwell, Jetson Thor | `tcgen05.mma` issues fifth-generation unified MMA (UMMA) into TMEM (256 KiB/SM). Use two-CTA matrix tiles/multicast on validated B200/GB300 shapes; Thor's studied path uses a single CTA, not a copied B200 cluster. |
| SM120/121: RTX 50, RTX PRO 6000, GB10 Spark | Zero TMEM and no `tcgen05`: use register-backed `mma.sync.aligned.block_scale` (per-block scale factors). TMA copies still work; the destination is SMEM, not TMEM. |

A mebibyte (MiB) is $2^{20}$ bytes; GB/s and TB/s are decimal gigabytes and terabytes per second.
On the Thor routed-weight path, widening a strided 1,024-byte row to 4,096 bytes changed 109 to 245 GB/s (2.25×); start with at least 2,048 contiguous bytes for that path.
Compute row width in **packed bytes**, not scalars: 4,096 four-bit values are 2,048 bytes. Repack separately addressed scale tiles to 128-byte alignment.
A separate FlashInfer quantizer crossed over to three-dimensional TMA with 128-byte swizzle at $M K \ge 2^{25}$ elements (6.7 TB/s on B200); swizzle means a layout mapping that spreads shared-memory accesses across banks.
For SMs with 65,536 32-bit registers, a 256-thread block at 128 registers/thread can fit two blocks by registers; at 129 it cannot, even before allocation rounding.
Actual active blocks are limited by the minimum of register, shared-memory, thread, and block limits. Use compiler reports plus the occupancy API.

## Step-by-Step Optimization Recipe

1. **Separate architecture from product.** Select the actual compute capability and architecture-accelerated binary rather than inferring capability from the Blackwell name. Query opt-in SMEM, cluster support, and peer layout.
2. **Choose the accumulation contract first.** On some gaming GeForce products, 16-bit floating-point (FP16) inputs with 32-bit floating-point (FP32) accumulation run at roughly half the FP16-accumulate Tensor Core rate. Use Peripheral Component Interconnect (PCI) bus ID to resolve the NVIDIA Management Library (NVML) brand, not a CUDA ordinal; preserve explicit FP32 requests and test FP16 overflow at 65,504.
3. **Choose quantization by workload.** Four-bit weights with 16-bit activations (W4A16) avoid dynamic activation quantization at small $M$; W4A8 is another measured option. Keep W4A4 behind quality-gated large prefill, not decode.
4. **Lay out tiles, then set the stages.** Separate 128-byte-aligned scales, measure 1/2/4 KiB rows, and tune stage count after checking opt-in SMEM. On register-backed Blackwell, compare dedicated data-movement warps with compute warps; synchronize transfers with `mbarrier`, a hardware memory barrier object.
5. **Choose the MoE progress guarantee.** On the cited SM120/121 kernel, at most 640 routed rows use a resident-grid phase barrier; larger shapes use an atomic task queue. Always prove every barrier participant is resident or choose a non-blocking queue/separate phases.
6. **Keep a reproducible binary.** Compile shape-only placeholders with `FakeTensor` (no model data) ahead of time (AOT); key reusable CUDA binary objects (cubins) on target, shape, types and toolchain. Just-in-time (JIT) object linking via `JITLink` reloads cached `.o` files in 3–30 ms in FlashInfer's receipt.

### Naive (Slow/Broken) vs. Optimized (Fast/Safe)

```cpp
// Naive: architecture name is not an ISA (instruction set architecture) check.
if (is_blackwell) launch_tcgen05(config);
else launch_three_stage(config);

// Optimized: pseudocode; “fits” includes dynamic bytes and opt-in attributes.
if (cc == 100 || cc == 103 || cc == 110)
    launch_tcgen05(config, cc != 110 && can_run_cluster_of_two(config) ? 2 : 1);
else if (cc == 120 || cc == 121)
    launch_register_block_scale(config);
else if (cc == 90)
    launch_hopper(config);
else
    launch_ampere(config, fits_three_stages(config) ? 3 : 2);
```

For SM90 without native 4-bit float MMA, fold the unsigned eight-bit exponent-only (`UE8M0`) scale into register conversion from microscaled four-bit float (MXFP4) to eight-bit float (FP8), then issue `wgmma`.
When peers or storage stall a layer, try prefetching only useful next-layer bytes into the second-level cache (L2).
In TensorFold `l2pace.cu`, `%globaltimer` is the device-wide timer used to pace requests; Basalt warmed up to 56 MB. Stop if current-layer latency rises.

## Cross-Engine Evidence

| Source | What was measured |
|---|---|
| TensorRT-Edge-LLM `471d34d6`, `5136119f`, `e649dadc` | Thor packed-row bandwidth and separate scale transfers; SM120/121 resident-grid vs queued MoE; CPU-only build with `FakeTensor`. |
| MLX `#5069`; llama.cpp `#30672`, `#31345` | A 144 KiB tile that fit A100 crashed on SM86/89; PCI ID/brand gating and propagation of explicit FP32 expert precision fixed separate issues. |
| FlashInfer `#3738`, `#2838`, `#3874` | Hopper exponent folding, 6.7 TB/s on B200 quantization, 3–30 ms cached object reload; three different measurements. |
| TensorFold `#2918`, `fad7e142`; Basalt `hy4flash` | Dedicated data-movement warps +9.8% in one 120B decode run; ARM64 compiler register swings 182 to 238; cache warming during idle MoE work. |

## Anti-Patterns & Reverted Traps

- Never emit TMEM operations for SM120/121 or assume a two-CTA B200 kernel works unchanged on Thor.
- Never infer legal per-block scratch from generation or total shared memory. Recompute the footprint after changing tile or stages.
- Never use FP16 accumulation for an untested layer just because GeForce is faster. A single overflow can flip generated tokens.
- Never run multi-pass full-model profiling on a unified-memory system like Thor or Spark; use an isolated layer and confirm with a served workload.
- On the affected ARM64 Linux `nvcc` compiler (NVIDIA CUDA compiler driver), `setarch -R` disables address-space layout randomization (ASLR) for the compiler process only. Do not change system security settings; compare binaries or use a known toolchain when unavailable.

## Verification Contract

1. Audit emitted architecture-specific instructions, actual registers, static/dynamic SMEM and local-memory spills for each shipped cubin; parse executable `.nv.info` resource metadata where available and corroborate with the compiler.
2. Sweep tile-edge sizes, quantization tails and alignment, 639/640/641 routed rows, and small/large $M$. Compare numerical results, non-finite classifications, output canaries, and repeatability.
3. Measure 1/2/4 KiB rows, cache-warm and rotating cold weights, prefetch-off/on, and resident-grid/queue variants. Record bandwidth, active blocks per SM, and end-to-end throughput rather than extrapolating one kernel.
4. On ARM64, compile identical source repeatedly and compare registers, instruction encodings and schedule words. Archive compiler, driver, product and flags with the measurements.
