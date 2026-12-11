# CUDA Graphs, dependent launches, and stable virtual pools

This companion to [the skill](../SKILL.md) defines three distinct contracts: host submission, device ordering, and allocation lifetime.
CUDA Graphs optimize repeated launches; Programmatic Dependent Launch (PDL) overlaps kernels; Virtual Memory Management (VMM) decouples addresses from physical storage.
Each can be used without the others.

## 1. Capture and replay state machine

| State | Invariant | Action on mismatch |
|---|---|---|
| Observe | Record operation, extents, strides, data pointer, parameters, streams and roles | Run eagerly. |
| Stable | Two consecutive calls match exact node properties (`#19754`) | Reset stability for the affected bucket. |
| Warm | Every lazy handle, tactic, allocator and module is initialized | Run eager enqueue and synchronize outside capture. |
| Capture | All pointers and lifetimes are known; no blocking host reads or unsupported operations | Abort capture safely, report operator/reason, fall back eagerly. |
| Instantiate | Executable exists for the exact bindings/profile/cluster attributes | Instantiate outside the hot replay window if possible. |
| Replay | Snapshot equal; mapped pages ready; executable/workspace not busy on another lane | Choose a matching graph or recapture; check permissions. |
| Evict | Last replay event complete before disposing executable/arena | Defer free; never invalidate a pointer still used by a node. |

A TensorRT optimization profile names the shape ranges and tactics selected at build time.
TensorRT-Edge hashes engine identity, active profile, execution-context pointer, every tensor address and every tensor shape.
The hash indexes candidate entries; compare the owned snapshot, not transient references, before reusing one.
Engine generation and pointer provenance belong in the key if an allocator can reuse the same numeric address for different storage.
At profile switch, rebind every dynamic address on the correct stream, including `kvcache_start_index`, then capture or compare exact bindings.
Warm TensorRT `enqueueV3` before `cudaStreamBeginCapture`. Check `cudaStreamIsCapturing` inside plugins and use assigned execution workspace instead of lazy allocation/initialization.
For multi-bucket speculative batches, put instantiated graphs in a bounded least-recently-used (LRU) cache; charge actual executable/scratch bytes, not just entry count.
Grow look-up tables in stable capacity buckets. MLX `#5061` unsliced key/value (KV) capacity before keying compute-library attention plans; hit was 39.4→0.37 ms in that test.
Mutable scalars such as `seq_len` belong in persistent device metadata, with ordered updates before the replay that consumes them.
Where a captured memcpy has a host source, pin it and don't overwrite it until a completion event. Pageable `std::vector` memory can silently serialize an “async” copy.

### Scratch: separate identity, share lifetime

Create separate TensorRT `IExecutionContext`s with `createExecutionContextWithoutDeviceMemory`, supply a buffer sized and aligned to the largest context requirement.
Share it only on a strictly mutually exclusive lane, or enforce non-overlap with events. Scratch may be active well after host enqueue returns.
On shutdown, drain all in-flight contexts before freeing or returning scratch to a different allocation class.
Example: prefill requires 512 MiB and decode 256 MiB; serialization permits 512 instead of 768 MiB. Concurrent launch requires disjoint scratch.

### Chunking without breaking lifetime or fusion

`llama.cpp #30804` (`280141e6d`) starts near 512 captured nodes/chunk for graphs with over 3,000 nodes.
Mark fused operator tuples and live fork/join regions as indivisible before cutting. An oversized indivisible region must stay intact.
During liveness planning, interleave independent branch reservations so they're not incorrectly assigned the same scratch, then restore branch-contiguous execution order for fusion.
Submit on ordered streams or connect chunks with explicit events so GPU chunk 0 executes while host submits chunk 1.
`TensorFold #3335` measured 173 µs less host wait and +11.1% two-stream throughput; short graphs can lose from extra submission.
GB10 compute capability 12.1: stitch multiple roots beneath a single empty kernel, preserving branch independence (`MLX #4745`, +45–51% prompt throughput). This is not a requirement to chain sibling roots serially.
In CUDA 12.9 on `sm_90`, compare `cudaLaunchAttributeClusterDimension` via `cudaGraphKernelNodeGetAttribute`; re-instantiate if the dimension changed (`llama.cpp #31284`, `2e325dcd5`).
Treat update failure as an explicit graph cache miss and retire the old executable after its last use; never replay an executable with stale launch attributes.
Replace non-capturable CUDA UnBound (CUB) `DeviceSegmentedSort` with `DeviceSegmentedRadixSort` (`#21718`); preallocate temporary storage and validate ties and ranges.
Use in-graph `ClassLRU` (`#33963`) for pinned-host expert homes at small batch; keep both eviction bookkeeping and device upload ordered with last consumers. Out-of-core disk faults aren't an in-graph substitute.
Diagnose a node-level illegal-address fault with labeled replay or a debug-only node-progress latch/interposer, not the last host `cudaGraphLaunch` frame.

## 2. PDL and binary ordering

The producer calls `cudaTriggerProgrammaticLaunchCompletion()` at a program point safe for early start; `griddepcontrol.launch_dependents` is a scheduling hint, not an all-writes-complete guarantee.
The consumer may do pointer-independent work (index math, immutable weights, checks) before `cudaGridDependencySynchronize()`; it cannot read or overwrite any predecessor-owned memory until the dependency is satisfied.
With runtime APIs, test `cudaLaunchKernelEx` and the programmatic stream serialization attribute; test captured and eager paths independently.
Inside the kernel, only immutable model weights with stable contents throughout both launches can use the read-only load optimization across the boundary.
TensorFold `60e67379`: weight streaming overlapped the tail on two GB10 devices, 24.50→26.15 tokens/s (+6.8%), 6.3% lower median inter-token latency, and +4.6% four-stream throughput.
Compiling CUTLASS (CUDA Templates for Linear Algebra Subroutines) without `CUTLASS_ENABLE_GDC_FOR_SM100=1` omitted the wait on tested SM100 builds (`FlashInfer #2716/#2780`).
A C++ call in source proves nothing about the compiled wait. A debugger often serializes execution, which conceals errors.

### Audit recipe: parameter provenance, not grep alone

1. Emit Parallel Thread Execution (PTX) and disassemble the **loaded** cubin to Streaming Assembler machine code (SASS); name the kernel variant and target.
2. Verify PTX `griddepcontrol.wait` and find corresponding `ACQBULK` in SASS. Require the wait on all control-flow paths to a mutable access.
3. Inventory mutable input/output pointers and immutable parameters using each kernel's parameter-bank layout; offsets vary by signature/target.
4. Follow pointer materialization from the constant parameter bank (e.g. `c[0x0][0x160]`) through moves, address arithmetic, registers and predicate paths.
5. Flag `LDG.E`, `LDG.E.CONSTANT`, vector and derived loads above the acquire when their origin is mutable or unresolved. Loading a pointer value from the bank is not itself a payload load.
6. Remove `const __restrict__` / `__ldg` where they encourage `ld.global.nc` non-coherent reads of predecessor output; rebuild and re-audit. Normal loads still need the wait.
7. Whitelist concrete immutable parameter offsets only after checking aliasing, writes from other streams, and adapter/weight reload lifetime.
8. Use `audit_ptx_pdl_and_spills.py` plus Basalt `tools/check_pdl_order.py` (`8973f6cc`). If a lightweight scanner cannot follow a path, require manual review, not a pass.
9. Fault-inject a missing wait and a hoisted read, verify both fail your gate, then stress overlapping replay with delayed producers and poisoned scratch.

| Pre-wait item | Allowed? | Why |
|---|---|---|
| Read a parameter address from constant bank | Yes, absent a dependent dereference | Pointer bits are launch metadata. |
| Dereference immutable weight tensor | Yes, if disjoint and frozen | Producer doesn't change its contents. |
| Dereference aliased read-only activation | No | `const` is local to the consumer, not a cross-kernel contract. |
| Reuse predecessor's scratch | No | Write-after-read is also a dependency. |
| Call a helper with unknown dataflow | No | Inline or analyze to prove provenance. |

## 3. Allocation and KV VMM ledger

| Size / residency | Pattern |
|---|---|
| Scalars ≤8 bytes | Allocate 8-byte subslots from a persistent 64 KiB host-accessible slab if the ABI allows. |
| Host-touched `<16 KiB` | Use a persistent pinned or supported managed slab (`concurrentManagedAccess` on all GPU paths); keep device-only `cudaMalloc` outside capture if chosen. |
| Device compute `>=16 KiB` | `cudaMallocAsync` with lifetime ordered through its stream/pool; prevent host-pinned blocks returning from a device-cache lookup (`MLX #4868`). |
| Large growing KV | Reserve VA once, use device allocation granularity for backing, and publish committed bytes separately. |

MLX `#2725` compares mainly against prior `cudaMallocManaged`, not a benchmark finding that every 16 KiB allocation should switch.
Its prompt gains were 7.92× on B200 and 2.81× on Spark; Spark decode 1.41×. Treat 16 KiB as policy, not hardware law.
Reserve a per-slot capacity aligned to `cuMemGetAllocationGranularity` for the intended allocation properties; `cuMemAddressReserve` establishes a stable base before capture.
Map with `cuMemCreate` → `cuMemMap` → `cuMemSetAccess`; check driver errors and roll back partial mappings.
Initialize new pages or deliberately require producers to write every valid element before publication; access limits must cover any vectorized padding reads.

```text
for each layer:
  layer_off[layer] = align_up(cursor, 16)
  cursor           = layer_off[layer] + bytes_per_position[layer]
stride   = align_up(cursor, 16)
addr(l,p)= slot_base + p * stride + layer_off[l]
backing  = ceil(positions * stride / granularity) * granularity
```

In Basalt `PooledKv::add_cells`, a 2 MiB page then covers all layers for each of its positions; 40 independent layers could otherwise consume 80 MiB for their first mapped pages.
Use `add_fixed` for recurrent, sliding-window and graph scratch that only exists when positions are nonzero.
An idle slot thus has 0 B physical backing for those allocations, not zero reserved VA/driver resources.
`cuMemUnmap` and `cuMemRelease` retire backing after every reader completes; free the VA reservation only after destroying all graphs and pointer owners.
Speculative rollback and short-lived views must not advertise more writable positions than are mapped.
Choose expert pages to donate under a common ledger but honor outstanding loads, PEER accesses, and registered memory before retiring any physical handle.

## 4. Failure injection by layer

### Graph cases

- Same bucket, new input pointer, same shape: an old executable must never run.
- Same address, retired allocation generation: check provenance if equivalence depends on the arena generation.
- Two profiles, same apparent binding addresses: compare exact engine/profile context and rebind all dynamic inputs before replay.
- Multi-stream branches with unequal lifetimes: assert independent scratch reservations, retain fan-in, and compare branch outputs.
- CUDA 12.9/Hopper cluster attribute deliberately changed: require correct re-instantiation of the affected chunk.
- New candidate graph never repeated: log eager decision; do not cache one-shot graph in preference to a useful decode bucket.
- Simultaneous capture/replay with shared scratch: enforce per-lane events or split arenas, then compare simultaneous outputs.

### Compiler cases

- Known missing grid-dependency-control macro: compilation may succeed, but the audit must reject the missing wait.
- `const` plus `__restrict__` test kernel reading producer output near the wait: require parameter-aware inspection even if optimized code sometimes happens to be safe.
- Read-only weight accessed before acquire: accept only the documented immutable parameter bank origin.
- Conditional branch that bypasses the acquire: require dominance for the dependent load, not a grep result on a different branch.
- With toolchain changes, track resource changes and stack/spill traffic separately from PDL wait behavior.

### Virtual-memory cases

- `positions=0` then `1`: check 0 B idle backing, granule creation, access permissions and ordered publication.
- 2 MiB page + tail: include vector load padding in the committed extent.
- Driver fails mapping page 2 after page 1 succeeds: roll back the range owned by the failed operation without disturbing the live prefix.
- Read on a non-default stream delayed during shrink: fence all readers, not just the allocating stream.
- Captured pointer still live while a slot retires: preserve the reservation until graph destruction, even if all physical pages were returned.
- Live length becomes smaller after rollback: update logical length first only where no active reader can use stale metadata; retire backing afterward.
- Rank retries and registration: no peer uses a previous mapping's registration after wake, even if numeric VA matches.

### Timings to report

| Surface | Record | Why |
|---|---|---|
| Eager / first capture | Host launch and instantiation time separately | Setup is paid once per true key, not once per entire service. |
| Steady decode | Replay time, shape bucket reuse and device active interval union | Exposes missed overlap and host launch bubbles. |
| Growth/shrink | Map count, initialized bytes, committed high-water mark | Stable addresses do not imply low memory use or cheap mapping. |
| Sleep/wake | Number of retained VAs, physical bytes released, first replay | Proves the right pool was released and re-established. |

## 5. Sleep/wake and verification worksheet

1. Stop admission, drain GPU queues for each rank, and record a checkpoint; check that VA-owning objects and executable graphs can safely survive pause.
2. Quiesce communication, unregister or isolate buffers with collective handles, and unmap the allowed weights, KV and `cudagraph_scratch`.
3. `vLLM #59909` (`c5d66f10`) found 4–12 GiB still allocated after releasing only weights/KV; `#54108` found failures after unmapping registered collective storage.
4. At wake remap the same address ranges, restore contents and access, refresh stale scale/registration state, then allow replay.
5. Validate at least 20 sleep/wake cycles and 10,000 mixed-bucket replays; guard graph pointers, live lengths, scratch budgets and rank consistency.
6. Benchmark first capture, cache hits, graph misses, launch latency and device interval union; measure end-to-end before and after each mechanism separately.

## Source map

- [TensorRT-Edge](../../../../../docs/forensics/tensorrt-edge-llm.md): full snapshots, dual contexts, profile binding, plugin workspace.
- [llama.cpp](../../../../../docs/forensics/llama-cpp.md): stability gate, LRU instances, chunk boundaries, cluster re-instantiation, graph-safe ops.
- [MLX Core](../../../../../docs/forensics/mlx-core.md): single-root graph, allocator, cuDNN plan capacities.
- [TensorFold](../../../../../docs/forensics/tensorfold.md) and [Basalt](../../../../../docs/forensics/basalt.md): PDL proof, parameter-bank tracing, VMM cell interleaving.
- [Wave 3 synthesis](../../../../../docs/cross-pollination/wave3-14-runtime-synthesis.md) and [sleep/wake synthesis](../../../../../docs/cross-pollination/multi-agent-and-multi-model-serving.md): physical pool and graph scratch repairs.
