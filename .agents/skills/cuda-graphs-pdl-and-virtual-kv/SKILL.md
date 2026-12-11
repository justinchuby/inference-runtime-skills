---
name: cuda-graphs-pdl-and-virtual-kv
description: Eliminate CUDA launch latency, PDL memory-ordering races, graph-instantiation stalls, and KV fragmentation via 512-node chunked CUDA Graphs, PTX/SASS __restrict__ + SM100 GDC audits, cuMemMap virtual KV pools, and <16KB host-pinned metadata isolation.
surprise_score: 9.6
surprise_tier: 4
effectiveness_score: 7.1
effectiveness_tier: 3
---

# CUDA Graphs, Programmatic Dependent Launch, and Virtual KV

## When to Use

### Mental Model (First Principles)

Each kernel, a function that runs on a graphics processing unit (GPU), normally needs a separate launch from the central processing unit (CPU); a tiny kernel can lose 5–15 microseconds (µs) to this submission and scheduling overhead.
A graph in NVIDIA CUDA (Compute Unified Device Architecture) records operations and their dependencies once; replay submits a compiled recording instead of reissuing every command.
Programmatic Dependent Launch (PDL) is different: it lets a dependent kernel start independent work while the previous kernel is finishing, provided it waits before consuming the previous kernel's outputs.
CUDA Virtual Memory Management (VMM) lets code reserve addresses without buying physical device memory, then back only the pieces it uses.
Stable virtual addresses (VAs) let graphs keep using the same pointers as an attention key/value cache (KV) grows, but an address with no backing is not safe to access.

Use for short repeated decode, deep graphs that stall on enqueue, stale values under PDL, or KV pools that move during growth.
Do not reach for graphs if a trace shows that GPU computation already dominates.
See the [graph, PDL and VMM cookbook](references/pdl-graphs-and-vmm-patterns.md).

## Quantitative Crossovers & Equations

- **Capture break-even:** replay $n$ times only if $n(T_\text{eager}-T_\text{replay}) > T_\text{capture}+T_\text{instantiate}$. At a 20 µs saving and 2 ms setup, the 101st replay is the first net win. A two-identical-call gate is a heuristic, not a payoff guarantee.
- **Chunking:** Start near 512 nodes per executable graph only when submission dominates; never cut a fused tuple or an active concurrent fork/join span. TensorFold reported 173 µs less host wait and +11.1% two-stream throughput; llama.cpp `#30804` showed overlap on deep graphs.
- **Single root:** GB10 (SM121, compute capability 12.1) is a separate case: one zero-work kernel as the predecessor of every former root repaired multi-root capture and gave +45–51% prompt throughput in MLX `#4745`.
- **Allocation:** Keep host-touched metadata below 16 KiB (16,384 bytes) in a persistent small host-accessible slab; if using `cudaMalloc` for small **device-only** allocations, do it outside capture. Use stream-ordered `cudaMallocAsync` for large compute allocations and keep their address/lifetime explicit. MLX `#2725` measured 7.92× prompt TPS (tokens per second) on B200 and 2.81× prompt/1.41× decode on GB10 versus its prior allocator.
- **Elastic backing:** Query the device granularity; 2 MiB (2,097,152 bytes) is the `PooledKv` example. At 64 KiB per position one granule backs 32 positions across all layers, not one granule per layer.

## Step-by-Step Optimization Recipe

1. **Warm before capture.** On call 1 record properties (operator, extents, strides, pointer, parameters); on call 2 compare exact properties. Run an eager pass and wait before recording to settle library and compiler initialization. Route plugin scratch into preassigned workspace during capture.
2. **Key by identity, not just shape.** Store engine, optimization profile, execution context, every binding pointer and shape, and lane/rank as applicable. Use the hash only to find candidates in a bounded least-recently-used (LRU) graph cache; verify the full snapshot. Rebind `kvcache_start_index` and all dynamic tensors after profile switches.
3. **Isolate workspace.** `createExecutionContextWithoutDeviceMemory` lets prefill and decode contexts share one activation scratch arena if their events prove non-overlap; use separate partitions if they can overlap. Use persistent pinned host buffers for asynchronous metadata uploads, not pageable temporaries.
4. **Capture dependency-safe chunks.** Test monolithic and chunked submission; add a dummy root only where it helps. On CUDA 12.9 Hopper `sm_90`, compare `cudaLaunchAttributeClusterDimension` with `cudaGraphKernelNodeGetAttribute`; re-instantiate the changed chunk instead of assuming `cudaGraphExecUpdate` accepts it (`#31284`).
5. **Replace host round trips.** The CUDA UnBound (CUB) GPU library's `DeviceSegmentedRadixSort` replaced graph-breaking `DeviceSegmentedSort` (`#21718`). GPU `ClassLRU` lookup/eviction and copies from pinned expert homes remove per-layer synchronization (`#33963`); storage misses still need a separately safe path.
6. **Enable PDL only with an auditable boundary.** Set `cudaLaunchAttributeProgrammaticStreamSerialization` on supported targets. The producer's `cudaTriggerProgrammaticLaunchCompletion()` (`griddepcontrol.launch_dependents`, the PTX launch hint) permits the consumer prologue; it is not a completion fence. The consumer calls `cudaGridDependencySynchronize()` (`griddepcontrol.wait` in Parallel Thread Execution, PTX; typically `ACQBULK` in final machine code, SASS) before touching predecessor-owned bytes.
7. **Reserve before recording, map before use.** `cuMemAddressReserve` holds VA; `cuMemCreate`, `cuMemMap` and `cuMemSetAccess` supply physical backing and permissions. Publish committed length after mapping; wait for every reader before unmapping.

### Naive (Slow/Broken) vs. Optimized (Fast/Safe)

```cpp
// Naive: __ldg uses a read-only load on a producer-owned buffer.
auto stale = __ldg(producer_out + i);
cudaGridDependencySynchronize();
consume(stale);

// Optimized consumer fragment: weights must be immutable across these launches.
auto w = load_immutable_weight(weights, i);
cudaGridDependencySynchronize();
auto x = producer_out[i];  // ordinary load, no __restrict__ on this argument
consume(x, w);
```

In the affected CUTLASS (CUDA Templates for Linear Algebra Subroutines) configuration, define `CUTLASS_ENABLE_GDC_FOR_SM100=1` at build time or its grid-dependency-control wait can compile to nothing.
`const __restrict__` or `__ldg` can select PTX `ld.global.nc` (non-coherent global load) / SASS `LDG.E.CONSTANT` (read-only-cached global load) and put the dependent read above `ACQBULK`.
Use `audit_ptx_pdl_and_spills.py` and Basalt `check_pdl_order.py` to follow kernel parameter origins through derived addresses; allow only independently verified immutable pointers before the wait.
Pack each position's layer entries with 16-byte alignment (`PooledKv::add_cells`); map fixed recurrent/graph scratch only for active slots. Idle slots consume 0 bytes of physical backing in this layout, not zero process GPU memory.

When a replay fails, isolate its failing node with a labeled eager replay or a debug-only node-progress latch.
Preserve the failing executable's exact device targets, launch dimensions, pointer map, and inputs before attempting a fix.
For long context, exercise capacity growth independently from kernel updates: increasing committed bytes should not change stable bindings.
If a new request would exceed the reserved address range, choose a larger allocation and recapture rather than pretending old graphs are valid.
If memory cannot be mapped, fail before publishing sequence length and report the requested granules and current budget.

## Cross-Engine Evidence

| Source | Evidence |
|---|---|
| TensorRT-Edge-LLM `trtEngineExecutor.cpp`; `0ce6ce25` | Exact binding snapshot, profile rebinding, eager warmup, scratch diversion and shared context space. |
| llama.cpp `#19754`, `#30804`, `#31284`, `#21718`, `#33963` | Stability, safe chunk cuts, cluster repair, and removal of graph-breaking operations. |
| TensorFold `60e67379`; Basalt `8973f6cc`; FlashInfer `#2716/#2780` | +6.8% plain decode on dual GB10 with safe PDL; binary-level audit and CUTLASS mask-out failure. |
| Basalt `PooledKv`; vLLM `#59909` | Interleaved granules and VA-preserving sleep that also frees `cudagraph_scratch` (4–12 GiB observed leak). |

## Anti-Patterns & Reverted Traps

- Do not replay from a hash match, across an unverified profile change, or after a buffer has been moved or unmapped.
- Do not declare a PDL consumer safe because a serialized debugger run passed. It can hide both missing waits and hoisted loads.
- Do not unmap live communication-registered buffers or assume collective registration survives remap. Re-establish registrations before replay.
- Do not use stream synchronization inside capture to fix a race. Express an event, use the correct stream, or separate the uncapturable operation.

## Verification Contract

1. For each architecture/toolchain, compare PTX and SASS and audit every mutable-pointer load path against the wait. Reject missing waits, ambiguous origins, and unsafe cached loads.
2. Compare eager and replay across shape/profile switches, pointer replacement, short/long graphs, and forced cache eviction. Measure capture, instantiate, host enqueue, and GPU interval union separately.
3. Replay at least 10,000 times with varied shapes and poisoned scratch; compare outputs and test graph instantiation with changed cluster dimensions. Include known bad PDL controls.
4. Exercise zero-to-one position, exact granule edges, shrink during queued work, canceled requests, and quiescent sleep/wake. Require zero stale reads, stable VAs, and correct release of graph scratch and registered resources.
