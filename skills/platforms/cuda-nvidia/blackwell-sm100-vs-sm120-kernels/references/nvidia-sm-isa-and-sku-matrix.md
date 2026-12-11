# NVIDIA instruction, product, and kernel-layout cookbook

Start with [the skill](../SKILL.md). The cutovers below come from specific kernels; qualify the loaded binary and actual device before adopting them.
KiB and MiB are binary byte units; GB/s and TB/s are decimal. A SKU is a specific product variant, not an instruction set.

## 1. Four hardware tiers

| Tier / compute capability | Example | Programming contract | Failure to avoid |
|---|---|---|---|
| 1: SM80 | Ampere A100 | `cp.async`, `ldmatrix`, warp `mma.sync`; 164 KiB shared memory per streaming multiprocessor (SM) | Per-block opt-in limit is smaller than the per-SM budget. |
| 1: SM86 | Ampere RTX 30 | Same core warp instruction family; 99 KiB opt-in per block | MLX `#5069`: 144 KiB three-stage grouped tensor-float kernel cannot launch. |
| 1: SM87 | Jetson AGX Orin | Ampere-class warp pipeline on unified physical memory | Do not assume managed memory is equivalent to device-local cached allocation. |
| 1: SM89 | Ada RTX 4090, L40S | Native eight-bit float (FP8) warp MMA; 99 KiB opt-in class | Same compute capability does not mean same accumulator rate across products. |
| 2: SM90 | Hopper H100/H200/GH200 | Four-warp `wgmma`, Tensor Memory Accelerator (TMA), distributed shared memory in CTA clusters | FP4 weights need conversion; do not emit Blackwell-specific instructions. |
| 3: SM100, SM103 | B200/GB200 and B300/GB300 | `tcgen05`, Tensor Memory (TMEM), eligible two-block matrix tiles | Do not size the launch as if one independently resident block computes the whole tile. |
| 3: SM110 | Jetson AGX Thor | `tcgen05` and TMEM; use the validated one-block path | A B200 two-CTA tactic is not the Thor tactic. |
| 4: SM120 | RTX 50, RTX PRO 6000 Blackwell | Register warp `mma.sync` with block scales; TMA to shared memory | No TMEM and no `tcgen05`. |
| 4: SM121 | GB10 DGX/RTX Spark | Register warp block-scaled path; shared host/device physical memory | No TMEM; memory and graph tradeoffs are not discrete RTX tradeoffs. |

`a`-suffixed architecture targets enable architecture-specific PTX opcodes; they do not imply forward compatibility.
Supply a generic fallback for unsupported binaries; fail with device variant and required capability rather than a silent launch error.
Record driver, target suffix, and ISA (instruction set architecture) on every dispatch receipt.

## 2. Scratchpad, register, and tile budgets

A cooperative thread array (CTA) is a block scheduled as a unit. A warp is 32 lanes, and a Hopper warpgroup is four warps.
For a tiled matrix multiply let $M,N,K$ denote rows, columns, and the contracted dimension. $B_M,B_N,B_K$ denote tile extents.
If elements are packed, size each operand with its stored bit width, the tensor-map padding, and the scale plane:

```text
stage_bytes = a_pitch_bytes * a_rows + b_pitch_bytes * b_rows + scale_bytes
smem_block  = stages * stage_bytes + barriers + epilogue_scratch + padding
blocks_smem = floor(shared_bytes_per_SM / rounded_smem_block)
blocks_regs = floor(registers_per_SM / rounded_regs_per_block)
active_CTA  = min(blocks_smem, blocks_regs, threads_limit / threads, block_limit)
```

For half precision inputs, a 128×64 A tile plus a 64×128 B tile is 32 KiB before barriers.
Three copies are 96 KiB before padding/scales; a grouped kernel needing 144 KiB can fit A100 but not the 99 KiB consumer limit.
Read `cudaDevAttrMaxSharedMemoryPerBlockOptin` and the per-SM budget; set the dynamic SMEM attribute only for a legal launch.
Use alignment/quantization-aware rounding, not just `registers_per_thread * threads` in production.
Example: 256 threads × 128 registers = 32,768; two blocks can fit 65,536. At 129, even the unrounded number exceeds half the budget.
Even below that register cliff there may be a shared-memory bottleneck. Measure achieved occupancy and check barriers and unrelated spilled loads.

| Quantity | How to get it |
|---|---|
| Registers/thread | Compiler verbose resources and cubin `.nv.info`, e.g. TensorFold `cubin.zig`. |
| Static and dynamic SMEM | Kernel image metadata plus selected launch attribute and stage configuration. |
| Spill load/store bytes | Compiler report plus final disassembly; `LDL`/`STL` are local loads/stores, not automatically spills if local arrays are intentional. |
| Resident blocks | Occupancy API and profiler; multiply by SM count only for a validated grid shape. |
| Wave fit | `ceil(M/B_M) * ceil(N/B_N)`, adjusted for expert distribution; compare to the number of schedulable blocks per wave. |

## 3. Building operand pipelines

### Ampere and Ada

`cp.async.ca/cg` copies aligned bytes from global to shared storage asynchronously with different cache operators.
Group copies and wait before `ldmatrix`; use warp `mma.sync.aligned.m16n8k16` for compatible 16-bit operands.
Tile shapes in `int4_fp16_gemm_cutedsl` (`f98267ff`) include 16/32/64/128 × 128 × 64 with 2–4 stages.
Runtime gate the stage count; offline-reorder packed `uint32` weight words to match lane fragments.
For in-kernel split-K, require `ceil(K/64) % split_k == 0` in that tactic, plus explicit semaphore initialization and forward progress.
Quantized `q8_1` companion activations can use `__dp4a` (four packed 8-bit dot products into a 32-bit accumulator); hoist activation block sums.
`lop3.b32` computes a Boolean function of three 32-bit inputs. Marlin's `0xEA` form and paired half subtraction implement a register-only nibble-minus-eight decode:

```text
half2_bits = (packed & nibble_mask) | 0x64006400
signed_half2 = reinterpret_half2(half2_bits) - reinterpret_half2(0x64086408)
```

For NVIDIA E2M1 four-bit floats, `((c & 8) << 12) | ((c & 7) << 9)` makes half bit patterns, then scale by `16384.0h` for the cited codebook mapping.
Keep block scales and the global scale in the correct order. Do not equate NVFP4 E4M3 block-16 scales with microscaled FP4 power-of-two block scales.
For `IQ2_XXS`, extract the codebook lane and sign first; fold scale without successive brain floating-point (BF16) roundings where accuracy requires one round.

### Hopper

TMA `cp.async.bulk.tensor` copies a tensor-map box in hardware. A memory barrier object (`mbarrier`) tracks byte completion before consumers use the tile.
`wgmma.mma_async` uses warpgroup-wide operand coordination; pair the fence/commit/wait discipline with separate shared-memory lifetimes.
Cluster peers access distributed shared memory (DSMEM) with `mapa.shared::cluster` (map a shared address to a peer block).
Two-CTA cluster/multicast receipts include 2.82 TB/s in a local DSMEM test. Do not price it as high-bandwidth memory (HBM) or assume the number on other cluster sizes.
For large indexer radix selection, Basalt used eight clustered blocks to hold the working set; synchronize cluster lifetime before any peer exits.
No native Hopper MXFP4 MMA: FlashInfer `#3738` (`5823159c3b`) expands FP4 fragments directly to FP8, folding the unsigned exponent-only (`UE8M0`) block scale into bounded exponent shifts.
Test zero blocks, sign, range boundaries, subnormals, and block alignment against an explicit dequantized reference.

### Blackwell matrix and routed kernels

`tcgen05.mma` uses TMEM for accumulators and single-thread issue; `tcgen05` load/store and completion must match the tensor-memory layout.
Budget approximately 256 KiB TMEM per SM on the cited path, distinct from shared scratch and registers.
On B200, three warp-specialized attention roles overlap MMA, softmax, and correction (`FlashInfer #1566`).
Two-CTA multicast reached 1.88× in the specific multi-head latent attention (MLA) decode case (`#2586`); select one CTA for Thor's variant.
On SM120/121 `mma.sync.aligned.m16n8k64...kind::f8f6f4.block_scale` consumes packed operands and scale fragments from registers.
Use producer warps for bulk transfers and independent compute warps; TensorFold `#2918` saw +9.8% on 120B decode.
Fuse gated activation/quantization only when supported: FlashInfer `#2176` measured 2.5× for the activation+FP4 operation, not the whole model.
Edge `5136119f`: resident-grid phases (route, pack, first projection, activation, quantize, second projection, scatter) up to 640 routed rows with `H % 256 == 0`; queue tiles above it.
For the queue, publish each ready tile with release/acquire ordering; a worker that cannot progress must not prevent producers from becoming resident.
Thor W4A16 MoE (`e649dadc`) adapts token tile 8/16/32/64/128 at routed regimes `<=16/32/256/2048/>2048`; graph-friendly launch preallocates at most 1,024 tiles and masks invalid work.
Keep fixed-order FP32 expert reduction when routing/greedy parity matters (`23aa9e4d`); atomically accumulating FP16 partials can flip tokens.
Keep W4A4 off quality-sensitive decode; `wave3` measured divergence +50% on one model, and cites 1,024 prompt tokens as a calibration starting gate.

## 4. TMA bandwidth and cache prefetch

Pack 64 output rows into broad super-rows, e.g. `[N/64, K_bytes/64, 4096 B]` for the cited layout.
Give weight and scale TMA separate descriptors/access checks with the scale base aligned to 128 bytes.
Satisfy descriptor box dimensions, strides, alignment, and shared layout for the selected `SWIZZLE_128B`; a packed 4 KiB logical row does not mean one 4 KiB box instruction.
Thor's end-to-end routed path compares 109 to 245 GB/s (2.25×); its standalone tensor-map sweep reported ~230 GB/s for narrow boxes and 258–270 GB/s for 2–4 KiB coalesced rows.
FlashInfer `#2838` (`d426b1831e`): use vector `ld.global.v4.u32` (four 32-bit global loads per vector) below $2^{25}$ elements; above it, one producer plus eight consumer warps use 3D TMA and 128-byte swizzle for 6.7 TB/s.
Do not confuse byte-row size, logical element count, and transfer sectors when comparing those experiments.
Swap A/B for tiny expert tiles when the instruction has narrow $N=8$ and wider $M=16$: map tokens to $N$, weights to $M$, then restore output indexing.

When the GPU waits for remote/CPU experts, use `%globaltimer` via `mov.u64` (read the device timestamp into a 64-bit register).
`cp.async.bulk.prefetch.L2` requests cache fill without keeping the tensor in registers. Time a byte quota; over a 250 µs window at 100 GB/s, the quota is 25 MB.
Basalt `hy4flash` reported warming up to 56 MB next-layer weights; TensorFold `l2pace.cu` is the pacing pattern.
Cap bytes by both slack time and available cache; discard unused prefetch choices and compare foreground latency and eviction counters.

## 5. Precision, portable builds, and compiler traps

GeForce can have half-rate FP16 × FP16 + FP32 relative to FP16 accumulation; llama.cpp `#30672` uses `nvmlDeviceGetHandleByPciBusId_v2` and brand checks.
Do not treat compute capability or visible-device ordinal as identity; RTX PRO, Quadro, datacenter, and GB10 do not inherit GeForce's selection rule.
`#31345` propagates the FP32 override through per-expert fallback; test large cancellation, final-layer overflow, and exact routing.
`ex2.approx.ftz.f32` is approximate base-2 exponentiation with flush-to-zero; `tanh.approx.f32` is approximate hyperbolic tangent. Scope them to validated kernels, not all phase/state arithmetic.
Ahead-of-time cross-compilation (`e649dadc`) uses CPU-only shape/stride/dtype placeholders (`FakeTensor`), compiles architecture-specific cubins, and checks resources on every build.
Disk-cache relocatable `.o` objects and use `JITLink` only with matching toolchain, layout and target (`FlashInfer #3874`: 3–30 ms vs 2–10 s runtime compile).
Deduplicate simultaneous artifact generation; verify cache version/hash and treat failed link as a measured fallback, not success.
On ARM64 Linux, `fad7e142` saw 8/100 SM80 builds differ (182 usual versus 193/199/200 registers) and 9/50 SM86 builds reach 238.
Pin compiler, input, and artifact identifiers; `setarch -R` changes address randomization for the compiler process only. Avoid system-wide workarounds.
Diff PTX and SASS instructions plus scheduling words, not only file size. Test build determinism across repeated compilations.

## 6. Build a capability and shape sweep

Start with four orthogonal experiments rather than a full application profile:

| Experiment | Sweep | Freeze |
|---|---|---|
| Warp operand delivery | 2/3/4 stages, 16/32/64 token rows | Clock band, tile order and numerical contract |
| TMA memory delivery | 1/2/4 KiB logical rows, 128-byte swizzle off/on | Same packed bytes and separate scale streams |
| Routing | 1, 8, 16, 640, and 641 routed rows, balanced and skewed | Model, bytes per expert and reduction mode |
| Product rate | FP16 vs FP32 accumulation with overflow fixtures | Shapes, clock band, precision reference |

For TMA, first use a copy-only fixture sized beyond L2 to isolate memory behavior. Then measure a tiled consumer to expose issue/barrier overhead.
Track read bytes versus useful bytes. A coalesced copy can post better raw GB/s yet move more unused padding than the original path.
For occupancy, sweep stages at fixed tile size first. A smaller tile can hide the degree to which a deeper pipeline raises pressure.
Test both partially filled last CTAs and odd-sized dimensions. A stage or producer that exits before arrival at its barrier can deadlock on tails.
For routed kernels, distinguish `M` tokens from `routed_rows = M * top_k`, and from padded expert rows. At `M=80`, top-8 already reaches 640 logical routed rows.
Retain the selected fallback in the receipt. An unexpected lower-stage dispatch might look like a fast build succeeded while actually bypassing the intended tactic.

### When last-layer accuracy or prompt speed regresses

- Check FP16 accumulators and the final conversion separately. Converting a finite FP32 result to half can overflow even with a correct FP32 accumulator.
- Run fixed-order reference reduction on route/pack cases with duplicate token contributions and high expert skew.
- Edge `e649dadc` inadvertently broke the fused gate/up tactic after a token-major layout change. Verify fusion count as well as output before shipping a repack.
- Keep both CUDA function resources and hardware launch limits in the report. An architecture-specific opcode audit won't find an unsupported launch footprint.
- Do not extrapolate a consumer card's rate from a datacenter peak formula. Record rates for the actual FP formats and shape.
- Verify compiler provenance per repeated build, not only after compiler upgrades. Recompile all modified architecture variants, including shared-source defaults.
- Report zero unintended local spill only after checking spills and stack separately under real optimized build flags.
- Measure foreground output with and without L2 pacing. A higher off-chip throughput number can correspond to slower critical-path kernels.

## 7. Review checklist and source map

- Check architecture and product identity separately.
- Check descriptor byte units and alignment separately from $M N K$.
- Match every shared-memory barrier, copy stage, cluster role, and queue producer with its consumer.
- Audit true device occupancy and verify that terminal outputs, scales and outliers pass a high-precision reference.
- Compare warm single-layer results with rotating cold model weights; do not deploy purely from warm cache timings.
- Reports: [TensorRT-Edge](../../../../../docs/forensics/tensorrt-edge-llm.md), [TensorFold](../../../../../docs/forensics/tensorfold.md), [MLX Core](../../../../../docs/forensics/mlx-core.md), [llama.cpp](../../../../../docs/forensics/llama-cpp.md), [Basalt](../../../../../docs/forensics/basalt.md), [ecosystem](../../../../../docs/forensics/sota-ecosystem.md), and [Wave 3](../../../../../docs/cross-pollination/wave3-14-runtime-synthesis.md).
