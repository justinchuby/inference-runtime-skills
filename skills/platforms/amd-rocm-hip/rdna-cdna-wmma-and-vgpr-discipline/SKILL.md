---
name: rdna-cdna-wmma-and-vgpr-discipline
description: Optimize AMD ROCm/HIP kernels across RDNA3.5/Strix Halo (gfx1151), RDNA4 (gfx1201), and CDNA3/4 (MI300X/MI355X) via 0-bit-exact INT8 WMMA prefill, RDNA4 BF16 1-ULP recurrent drift guards, multi-row shared KV walks, pp8 Stream-K, and zero-VGPR-spill CI gates.
surprise_score: 8.9
surprise_tier: 4
effectiveness_score: 7.2
effectiveness_tier: 3
---

# AMD ROCm/HIP: wave size, integer matrix tiles, and memory ordering

## When to Use

### Mental Model (First Principles)

AMD's ROCm software stack runs GPU kernels written with the Heterogeneous-computing Interface for Portability (HIP).
The GPU schedules threads in lockstep groups called waves: the Radeon RDNA kernels here use 32 lanes, while the Instinct Compute DNA (CDNA) kernels use 64.
Waves can feed a dedicated matrix unit, but each lane also needs vector general-purpose registers (VGPRs) to hold the pieces of the calculation.
If a kernel needs too many registers, fewer waves can run at once, or the compiler can spill values into slower scratch memory.
Prompt processing, or prefill, gives the matrix unit several token rows that can share weights; generating one token often works better with a small vector dot.
Speculative verification checks several guessed tokens, so it can reuse cached attention data across those rows, but even a small change in rounding can change the next token.

Use this when adding a quantized matrix tile, shared attention walk, allocator, or cross-device collective to an AMD backend.
Start with the compiler target (`gfx` identifier), served tensor shapes, observed wave width, and whether the GPU shares system memory with the CPU.
Use the [hardware matrix and cookbook](references/amd-gfx-isa-and-vgpr-matrix.md) for lane layouts, recovery sequences, and evidence.

[Choose a deployment experiment](references/amd-gfx-isa-and-vgpr-matrix.md#7-select-an-inference-experiment-by-deployment) for Instinct collective and GEMM tuning, Radeon occupancy or Ryzen shared memory.

## Quantitative Crossovers & Equations

### 1. Select by actual rows and the cost of reused bytes

For `Y[M,N] = A[M,K] * W[N,K]^T`, `M` is input rows (per expert if routed), `N` output columns, and `K` the reduction length.
On RDNA3/3.5/4 (`gfx1100`, `gfx1151`, `gfx1201`), start with Wave32 `v_dot4_i32_i8` (four signed 8-bit products into a signed 32-bit accumulator) at one row.
Try Wave32 `16x16x16` integer wave matrix multiply-accumulate (WMMA) for multi-row tiles. A tile that serves four rows uses only `4/16=25%` of the row dimension without packing other independent work.
On CDNA2/3 (`gfx90a/942`) and CDNA4 (`gfx950`), use Wave64 matrix fused multiply-add (MFMA), with a separate load layout and reduction for each architecture.
Sweep the quantized narrow-batch boundary starting at `ne11 >= 4` (`ne11` is the input's row dimension). Vega20 `#33448` actually switches from the vector path at rows 5 or 6, depending on quant type, and gained `33.9-38.6%` at eight prompt rows. This is a tuning seed, not a WMMA feature test.
For `M=8..32`, compare narrow tiles with Stream-K (divide the reduction across workgroups to fill otherwise idle compute units). If a device fits 100 active groups and has 120 equal tiles, the last wave of groups is only 20% filled; measure whether splitting repays fix-up work.

### 2. Count on-chip storage and prove arithmetic

A workgroup shares local data share (LDS), fast on-chip memory. At `64 KiB` per scheduling domain and `8 KiB` per group (`1 KiB=1024 bytes`), LDS permits at most eight resident groups; register allocation, wave limits and the hardware's actual allocation scope may lower this.
Dynamic `A8` means quantizing input activations to signed 8-bit integer (`INT8`) once, then using `16x16x16` IU8 WMMA (integer byte operands, signedness selected by the instruction variant) and a signed 32-bit accumulator (`INT32`).
`16*127*127 = 258064`, safely below `2^31-1`; check the **entire** accumulation chunk and affine corrections, not merely one tile. For `a=d_a*q_a`, `w=d_w*(q_w-z)`, apply `d_a*d_w*(sum(q_a*q_w)-z*sum(q_a))` at each scale boundary.
Keep the scale and rounding order of the reference. TensorFold's cited optimized path gained `+38-45%` prefill with zero spills and identical token hashes; an integer dot alone does not prove identical model outputs.

### 3. Price extra bytes and rounding before lowering precision

For a historical prefix shared by two query rows, reading a `4 KiB` key block once transfers `4 KiB` instead of `8 KiB`. Four query rows reusing a value block reduce that read from `16 KiB` to `4 KiB`, before extra masks/state and possible cache hits.
Key/value (KV) tensors store past attention keys and values. On RDNA4 use 16-bit floating point (FP16) by default in the measured short-slot regime, or qualify `K8V4` (8-bit keys, 4-bit values) with the actual kernel; 8-bit floating point (FP8) software unpack made decode `17%` slower in the Strata fixture.
BF16 is 16-bit bfloat. The RDNA4 BF16 WMMA and single-row `v_dot2_f32_bf16` (two BF16 products into a 32-bit float) use different accumulation/rounding, with an observed one unit in the last place (ULP) gap. In a recurrent model that gap feeds the next step; large prompt wins do not justify changing decode arithmetic.

## Step-by-Step Optimization Recipe

### 1. Compile the right wave and tile for each target

- Select Wave32 versus Wave64 at compilation and dispatch. Ballots (`__ballot`, a bit mask of lanes whose predicate is true), shuffle widths and shared tiles must match; do not truncate a 64-lane mask to `uint32_t`.
- Use the target's version of `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32` (compiler intrinsic for the integer tile), its operand ownership and register count. Derive the `gfx11` versus `gfx12` fragments from their compiled contract, not from the tile's logical shape. On CDNA use `lds_direct` (a supported load path that stages data directly into LDS) only where the target/compiler lowers it as intended.
- Quantize one activation row per group, record its scale and sum, and reuse it across the output rows that consume it. Handle padded `K` with neutral codes and valid extents. Keep one-row dot, small multi-row narrow tile, and dense prompt paths separately dispatchable.
- On `gfx1201`, keep BF16 WMMA strictly in qualified large-`M` prefill. Do not mix it into greedy verification or recurrence-feeding decode; exactness-sensitive prompt-to-decode state needs its own parity gate.

### 2. Share only the historical part of attention

- During verification, apply the same key tile to two queries and the same value tile to four; keep separate masks, maxima, sums, and outputs. Preserve each row's reduction order, including its private speculative tail. On TensorFold the long-context example starts at 16,384 keys and head width 256.
- Dispatch one-row, undrafted work to the one-row kernel. Grouped-query attention (GQA) can also fold heads sharing one KV head into matrix rows (`llama.cpp #32930`); test GQA and verification row folding separately to avoid multiplying live state until the kernel spills.

### 3. Make allocation a transaction, not a sequence of individual zeroes

Virtual memory management (VMM) binds physical allocation handles to reserved GPU virtual addresses (VAs).
`hipMemMap` binds ranges, `hipMemSetAccess` authorizes a device to touch them, and `hipMemsetAsync` enqueues initialization on a HIP stream.

**Naive (Slow/Broken) vs. Optimized (Fast/Safe):**

```text
# Naive: a zeroing kernel races the incomplete pool mapping
for array in growth:
    map_and_set_access(array)
    enqueue_zero(array, init_stream)

# Optimized: every array's mapping and access succeeds before any zero
for array in growth:
    check(hipMemMap(array.range, array.handle))
    check(hipMemSetAccess(array.range, target_device))
for array in growth:
    check(hipMemsetAsync(array.range, 0, init_stream))
publish_ready_after_successful_event(init_stream, growth)
```

On allocation failure, stop, undo only unpublished mappings and drain any queued initialization before reuse.
Use `64 MiB` weight slabs (`1 MiB=1,048,576 bytes`) with 256-byte suballocation alignment to avoid rounding hundreds of small tensors to 2 MiB each on the reported driver.
If pausing a model frees physical pages, retain or re-reserve its placeholder VA. Preserve the extra unmapped guard granule: a host registration starting exactly at the mapped range end can make HIP reject unmap/access changes (`#68090`).
On Strix Halo (`gfx1151`) with unified memory architecture (UMA), stream model bytes to the device heap instead of retaining a duplicated file mapping (`mmap`); detect integration, but do not let `prop.integrated` select `hipHostMalloc` (pinned host allocation) for hot ROCm weights.

### 4. Separate overlap from contention, and compile resource budgets into checks

- For tensor parallelism (TP), separate host staging on a dedicated HIP proxy stream at `>=16 KiB` where the caller-stream path raced. Record input-ready and receive-ready events; don't free a live staging slot on cancellation or peer death. For prompt MoE, reduce-scatter output by rows if downstream keeps row shards; this cut fabric bytes `41%` in the cited TensorFold TP fixture.
- Throttle expert-cache admission if the system direct memory access (SDMA) engine steals bandwidth from compute. The aggressive online swap cadence regressed `7.8%` on `gfx1100`; a CUDA win is not a reason to port the same rate.
- Gate the compiled HIP shared-object code (`.hsaco`): inspect its Executable and Linkable Format `.note` metadata with `hsaco.zig` or equivalent, decode MessagePack (compact binary fields), and compare `vgpr_count`, `sgpr_count` (scalar general-purpose registers) and scratch bytes (`.private_segment_fixed_size`; normalize to `scratch_memory_size` if used in reports).
- Demand zero scratch for the audited latency-critical variants and no occupancy loss per compute unit (CU) versus baseline. Launch bounds express a compiler resource target, not proof of achieved occupancy or of zero spills.

## Cross-Engine Evidence

| Evidence | Result | Scope |
| --- | --- | --- |
| TensorFold `17324e0d`, `9857d7b2d`, `731c6c1f` | `+38-45%` prefill, zero scratch and identical tokens | Dynamic INT8 prefill and exact scale/correction; `gfx1151` register use differed for gate/up and down. |
| TensorFold `57805d5f` | `+67.9%` prefill at 512 tokens; `-6.2%` one-stream code decode and greedy drift | Four `gfx1201` Radeon AI PRO R9700s; keep the paths separate. |
| TensorFold `#4673`, `#3811`, `4699c1e7` | Two-query key and four-query value walks | Gains vary by model/context and score/value stage; one-row bypass is part of the design. |
| llama.cpp `#32365`, `#26081`, `#28604` | Compiled spill/occupancy checks, UMA file/pinned-weight safeguards | Rank compiled kernels per architecture, user memory map and device placement. |
| Strata `5173db09`, `INKLING_KV.md`, `arena.rs`, `#6791` | Fix about 50% VMM faults; avoid `-17%` FP8 KV loss; `+20.5%` from more cached experts; avoid `-7.8%` swaps | Separate driver, decode-kernel, memory-capacity and copy-contention effects. |
| TensorFold `e0378087`, `954e82df`, `#2977` | Dedicated staging fixes HIP race; `5.81 -> 3.43 MiB/token` for prompt row reduce-scatter | The row-sharding receipt is a TP fabric result, not an AMD-only bandwidth multiplier. |

## Anti-Patterns & Reverted Traps

- **Using one signedness/layout for both WMMA generations.** A tile's declared `16x16x16` shape does not define lane ownership; run lane-index fixtures and check emitted instructions.
- **Assuming FP8 KV must be faster than FP16.** Saved memory traffic can cost more in software conversion, and the benefit changes with context, kernel and concurrent slots.
- **Treating reduced register count as sufficient.** A spill can replace registers with memory traffic; a scratch-free kernel can still fit fewer waves because counts are rounded to allocation granules.
- **Interleaving VMM map and asynchronous zero, or cancelling by freeing buffers.** Close admission on a cancelled stream, then drain outstanding work before releasing memory. Don't enqueue not-yet-started prefill chunks just to drain them.
- **Promoting a synthetic kernel win to an end-to-end default.** TensorFold `#3305` sped up 3-4 row matmuls by `3.4-5.9%` but lost `2.3-3.2%` two-stream because changed costs shifted the draft controller.

## Verification Contract

1. Compile each active `gfx` target with the release compiler, check wave mode and lowering, and fail on critical scratch use or unapproved CU occupancy regression. Treat missing metadata as a check failure, not zero.
2. Compare scalar, vector and WMMA **integer** partials exactly, including signedness boundaries, quantized padding and ragged scales. Verify final outputs and stable greedy token hashes for admitted exact paths; separately test non-finites and recurrence across prefill/decode transitions.
3. Sweep actual rows, head width, context, streams and slot counts. Monitor bytes, waves, per-stage times and acceptance rate; compare one-row, shared walk, quantized KV and BF16 prompt decisions with their corresponding baselines.
4. Stress VMM growth, partial failures, sleep/wake, and pinned/unpinned UMA allocations. Re-run the grow test with concurrent queues, then check touchability and initialized data only after the ready event.
5. Stress collective buffers around `16 KiB`, row-shard tails, cancellation and failed peers. Prove deterministic rank results, no early buffer reuse, and no GPU or host worker still touching a retired arena.
