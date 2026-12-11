---
name: vulkan-coopmat-command-batching-and-tp
description: Accelerate cross-vendor Vulkan 1.3/1.4 LLM runtimes via (vendor, driver, UMA, arch) register/occupancy rules, zero-ROCm RDNA3/Strix Halo coopmat + RADV/LLPC workarounds, WC MOVNTDQA + conditional-rendering TDR guards, Adreno QCOM coopmat, and 200 us spin TP.
surprise_score: 8.7
surprise_tier: 4
effectiveness_score: 6.9
effectiveness_tier: 3
---

# Vulkan Cooperative Matrices, Command Batching & Tensor Parallelism

## When to Use

### Mental Model (First Principles)

A language model first processes many prompt tokens together, then usually generates one token at a time. A cooperative matrix lets a group of GPU lanes work on one small matrix tile together. A bigger tile can reuse more data, but it may overflow the lanes' fast registers and force them to use slower memory. Submitting each tiny kernel separately can cost more than running it, so record many kernels before handing them to the driver. Recording a command is not the same as running it: a CPU read must wait for the GPU to finish and make the bytes visible.

- Use on Vulkan 1.3/1.4 when a trace shows launch gaps, slow quantized matrix multiplication, spilled attention tiles, or a memory-budget cliff.
- Match by `(vendor, driver version, architecture, UMA, shape)`. UMA is unified memory architecture: CPU and integrated GPU share physical RAM, but a file view and driver allocation can still be separate physical copies.
- Use the [SPIR-V and batching reference](references/vulkan-spirv-and-batching-rules.md) for exact synchronization scopes, compiler regressions, and fallbacks. SPIR-V is the portable binary instruction format consumed by the driver.
- On Windows, [split long dispatches before capping submit time](references/windows-wddm-tdr-and-device-lost-recovery.md); budget against live residency and rebuild a lost device instead of increasing the watchdog timeout.

## Quantitative Crossovers & Equations

| Decision | Starting point and observed crossover |
| --- | --- |
| Pack four-bit weights (Q4) for adjacent output columns | Repack to 32-column tiles using `uvec4` (four 32-bit unsigned words, 16 bytes); 16 lanes each own columns `lane` and `lane+16`. Use `qmm_q4_tile_rows=4`: 32×32 output tile, +10.9% in the `8f0e497b` receipt; 8 rows/thread (64×32) spilled and lost 4.8–7.6% on Mesa Honeykrisp. |
| Fill matrix lanes in attention | In grouped-query attention (GQA), `g = H_Q/H_KV` query heads share one key/value (KV) head. Fold `g` into matrix rows: 8 queries × 4 heads/KV head = 32 rows per KV head. `coopmat1` accelerated 128-head multi-head latent attention (MLA), `D_K=576`, `D_V=512`, from 125.1 to 34.0 µs on RTX 5090 (3.68×). In that wide-value path, `split_k=1` at `D_V>=512` avoids the extra split workspace and merge. |
| Amortize queue submission | For `N` compute dispatches and cap `B`, uninterrupted submits = `ceil(N/B)`: 480 and 128 means 4 rather than 480, before transfers or deadlines. TensorFold's fastest receipt went from 8.0 to 3.4 s (2.35×). |
| Bound tensor-parallel waits | Tensor parallelism (TP) shards a layer across GPUs. Poll its timeline semaphore for up to 200 µs on the host, then block; dual RTX 4090 gained 54% versus kernel wakeups (`#34027`). This is not a GPU watchdog budget. |
| Price CPU expert placement | For mixture-of-experts (MoE) layers, prune CPU misses when `M*L²/(L+P) <= 2*t_rt`: `M` expected misses, `L` link time/miss, `P` CPU time/miss, `t_rt` one host boundary round trip. At `M=3`, `L=80 µs`, `P=40 µs`, estimated gain is 160 µs; two 90 µs boundaries cost 180 µs, so keep the GPU command batch intact. |
| Stop silent VRAM spill | On Linux RADV (Mesa's AMD Vulkan driver), reserve `min(2560 MiB, max(0, 2*(used-0.75*cap)))` extra beyond 75% of video RAM (VRAM). At 7 GiB used of 8 GiB, reserve 2 GiB. TTM, the kernel memory manager, can push device allocations into GTT, GPU-addressable host RAM, before allocation fails. |

## Step-by-Step Optimization Recipe

1. **Discover capabilities, not just extensions.** Query matrix scope, input/accumulator types, supported `(M,N,K)` tile (rows, columns, reduction width), alignment and lane counts. Select `VK_KHR_cooperative_matrix` (`coopmat1`) or `VK_NV_cooperative_matrix2` (`coopmat2`) only for valid configurations. Use `VK_KHR_shader_integer_dot_product` (or the promoted feature) for `dp4a`, a dot product of four packed byte pairs plus accumulator; otherwise retain vector/scalar kernels. Query packed-dot acceleration as well as legality.
2. **Optimize the byte layout before the shader.** Store packed Q4 codes with matching scale/bias planes for each contiguous 32-column tile; zero-pad the final tile, mask logical stores, and prove tail correctness. Start with four independent prompt rows per lane, compare vector at one row, and measure load/repack time and memory footprint separately.
3. **Fold attention only where it pays.** Group queries sharing KV, preserve masks and original head indices, and set `split_k=1` for the measured wide MLA case. On discrete GPUs start with one row/thread; enable doubled `coopmat1` rows only on a verified UMA variant. For RDNA (AMD GPU architecture), test dummy LDS (local data share, workgroup scratchpad) reservations of about 26 KiB on `gfx11` or 30 KiB on `gfx12` to limit resident groups per workgroup processor and stop L1-cache/vector-register (VGPR) thrashing.
4. **Apply vendor clamps and inspect generated code.** Start at one row/thread on Arc A770; for Adreno `D>128` start at ≤8 block rows (16 rows caused a 40× slowdown and Windows timeout detection and recovery, TDR). Use `OpCompositeConstructCoopMatQCOM` to build Qualcomm fragments directly from registers, with clamped reads and branch-free tail selection. Query `VK_KHR_pipeline_executable_properties` statistics (`ggml-vulkan.cpp:817–870`); unknown statistics are not proof of zero spills.
5. **Specialize before driver optimization.** Replace specialization-constant *indices into register arrays* with literal/unrolled indices (`#31022`, RTX 3090 −21%); flatten non-power-of-two shared `[A][B]` to `[A*B]` and hoist the row offset on RADV (`#33937`, 2–3× faster address path). Near GLSL `precise`, use `OpFmaKHR` for fused multiply-add; use `#if` to remove unused weight bodies before NIR (Mesa shader intermediate representation) copy propagation; use one `coopmat(0.0)` helper on Windows LLPC (LLVM-based Pipeline Compiler). Request Wave32 explicitly for compatible RDNA 32-lane algorithms; keep a safe fallback.
6. **Route all dispatches and transfers through one recorder.** Batch up to 128 compute dispatches, inserting barriers on overlapping buffer ranges (including aliased views). Flush earlier on transfers, TP handoffs, or deadlines. A barrier scoped only to `VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT` cannot cover host or transfer reads; make those dependencies explicit.
7. **Treat GPU/CPU expert overlap as an optional bounded path.** Magnitude prunes unprofitable CPU sites and moves misses on an asynchronous copy queue. RustingStrata instead overlaps resident GPU experts with a CPU worker using a mapped mailbox. Cap GPU polling at `2^19` iterations and a deadline, gate downstream work with `VK_EXT_conditional_rendering`, and replay from the failed combine on a cold NVMe (solid-state storage) miss. Every consuming `moe_combine.comp` lane must acquire the published sequence at device scope before reading results (`e61d71b`).

### Naive (Slow/Broken)

```text
pipeline = compile(one_tile_for_every_driver, rows_per_lane=8)
for op in layer: record(op); submit(); wait()    // overhead per tiny kernel
record_direct(greedy); copy_outside_recorder(); return *mapped  // stale bytes
while mailbox.sequence != wanted: pass          // unbounded GPU wait
```

### Optimized (Fast/Safe)

```text
pipeline = validated_variant(device_tuple, shape, types, spill_stats)
for op in layer:
    recorder.barrier_for_overlapping_access(op)
    recorder.record(op)
    if count == 128 or deadline_near: recorder.submit()
recorder.record(greedy)
recorder.barrier(COMPUTE_SHADER / SHADER_WRITE -> HOST / HOST_READ)
done = recorder.submit(); wait(done)
invalidate_if_noncoherent(mapped_range); return *mapped
```

If the value is in device-only memory, record a compute-to-transfer barrier, copy to staging, then record transfer-to-host visibility before submitting and waiting. On the expert path, a timed-out batch must leave unpublished state unreachable; replay only after the matching completion arrives.

## Cross-Engine Evidence

| Engine and anchor | Evidence and scope |
| --- | --- |
| TensorFold `6080bbef5`, `1672502d4`, `7ef716e5c`, `8f0e497b` | Contiguous Q4 tiles and four-row reuse on Honeykrisp; up to 3.0× with repack, then a separate four- versus eight-row crossover. |
| TensorFold `f176c9f52`, `5ae670ddf`, `5525f787b` | 128-dispatch batching gave up to 2.35×. `greedy.zig` bypassed `Commands.sync`; fixing host/transfer ordering restored greedy logits. Barrier narrowing alone then gained 2.3–5.9%. |
| llama.cpp `b11253a1d`/`#33267`, `43a775a69`/`#34027`, `277fc1220` | Folded MLA 3.68× kernel speed; bounded TP spin +54% decode; Adreno row clamp avoids a driver spill cliff. These are separate measurements. |
| Magnitude `#387`, `rdna3-vulkan.md`, `prices.rs` | Vulkan 1.4 on Strix Halo (RDNA 3.5) reached 632 vs llama.cpp Vulkan's 500 tokens/s in the cited prefill fixture, without AMD's ROCm runtime. RADV dead-branch removal cut compilation from 9.8 s/1.96 GB to 0.5 s/213 MB per pipeline; same techniques cover discrete RDNA3. |
| RustingStrata `mb_wait.glsl`, `moe_combine.comp`, `e61d71b` | 117.3 vs 118.2 tokens/s on RTX 3060 (99.2% of CUDA without multi-token drafting); bounded wait/replay and per-lane acquire are correctness mechanisms, not independent speedup claims. |
| uzu `qcom.slang`, `physical_device.rs`; ExecuTorch `6840285327` (`#24000`) | Implemented branch-free Adreno register construction, explicit RDNA Wave32, and capability-gated cross-vendor quantized cooperative kernels. |

## Anti-Patterns & Reverted Traps

- **Treating more occupancy as always better.** Adding dummy LDS intentionally reduces occupancy; keep it only if the end-to-end attention trace improves and the pipeline still fits shared-memory limits.
- **Assuming specialization constants are literals in the compiler pass that matters.** Compile a variant with literal bounds/indices or flattened indexing; audit scratch and timing again after driver changes.
- **Waiting without visibility, or making data visible without waiting.** Submission, barrier, completion and mapped-memory invalidation have distinct jobs. A direct greedy readback is not exempt.
- **Mapping the full model before uploading on Linux/Windows UMA.** The OS page cache plus driver GTT can approach 2× weight RAM (`#26081`); use bounded reads into staging unless true aliasing is verified.
- **Equating poll counts with wall time or a subgroup broadcast with an acquire.** Measure timeout for each driver/clock; all readers synchronize individually. Host TP spin and GPU MoE timeout solve different problems.

## Verification Contract

1. Record the vendor/driver tuple, selected shader and features. Report spills and scratch by executable, plus compile wall time and peak resident memory; capture profiler/compiler evidence if stats are missing.
2. Compare served and ragged Q4/attention shapes to a reference, including empty/masked KV, exact greedy token IDs, and repeatable reduction order. Plant a bad tail and a missing synchronization dependency and require failure in their targeted tests.
3. Enable Vulkan synchronization validation and test at least 32 decode steps spanning a batch boundary, greedy direct recording, same- and cross-queue copies, and noncoherent readback. Check no stale reads, buffer overruns or hazards.
4. Measure paired runs for prompt and decode separately: dispatches/submit, GPU busy time, kernel and host wait p50/p99 (50th/99th percentiles), TP CPU burn, and VRAM/GTT and host memory near 75% VRAM. Verify steady-state UMA does not retain two weight copies.
5. Inject a delayed and failed CPU expert reply, sequence wrap/reuse, and unsupported extensions. Require bounded completion, no device reset, and exactly-once state advance after replay. Publish scoped results; never transfer vendor-specific percentages to another device without a receipt.
