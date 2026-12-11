# Metal residency, command encoding, and Thunderbolt 5 cookbook

This follows the [skill](../SKILL.md) and reconciles C7–C11 and B52–B58 in the Apple synthesis.
Use byte units for capacity, elapsed time for stalls, and both when comparing workloads. MiB and GiB are binary.

## 1. XNU residency and memory financing (C7, C8)

Apple unified memory architecture (UMA) shares physical memory between central processor (CPU), graphics processor (GPU), neural accelerator, and storage transfers.
XNU manages wired (nonreclaimable), active/inactive, compressed, and swapped pages. `StorageModeShared` permits CPU and GPU access; it does not make all GPU references resident or coherent without ordering.
`recommendedMaxWorkingSetSize` is an advisory GPU working-set budget. Reserve for other processes and the compositor; never treat it as exclusively owned RAM.
On the failure in MLX `#4211`, one giant `MTLResidencySet` was effectively evicted as a unit. Large model decode fell to 0.39 tokens/s on 512 GB M3 Ultra, then recovered to 21.96 (56.3×) with sharding.
Keep at most `kMaxSets = 32`; use capped first-fit, aiming for `max(64 MiB, 0.05 * recommendedMaxWorkingSetSize)` in each set, not equal hashing.
For a 16 GiB recommendation, each shard targets ~819 MiB. You do not get 32 × 819 MiB of permitted wired memory.
Resource membership, resident bytes and whole-process wiring are different ledgers. Surface an admission error for a too-large allocation, or explicitly handle it outside normal small shards under the same total budget.
Do not silently overload a shard to masquerade as capped placement. At the shard count limit, measure any bounded overflow strategy against a safe exclusion/separate resource plan.
`#4883`: `mmap` (file-mapped pages), `bytesNoCopy`, and caller-owned buffers must not be added; wiring them can force the entire mapped file in and crush swap/latency.
Pin actual resident workload, not apparent address space. Queue drain and owner lifetime must both hold before lowering the scoped wired limit.

### Default-on idle renewal for at-risk weights

Use the following as scoped defaults, not as OS guarantees:

| Runtime | Policy | Evidence |
|---|---|---|
| Magnitude `d21dd16`, `device.rs` | 100 ms renewal worker while the large model stays warm | Fixes `#318`, 78.9% of display-on decode time paused on M5 Max 128 GiB. |
| llama.cpp `ggml-metal-device.m:983–1031` | 5 ms `requestResidency` heartbeat, bounded to 3 min, plus one-byte dummy blit on teardown | Keep a real scheduling path alive until the release sequence. |
| TensorFold idle keepalive | Default on, compare long user idle periods | M3 Ultra post-idle first-token latency 1.95–2.61→0.13–0.15 s (~15× quoted). |
| MLX `resident.cpp:52` | Has refresh worker, interval initially zero | Presence in code is not default-on behavior. |

Default the worker on for active at-risk models (start calibrating above half of physical RAM). Stop on unload, bounded expiry, or actual host distress; renew only owned hot sets.
Use host-wide arbitration: one broker prices model/activation/scratch/KV/expert/vision bytes per process. Track reservations, live bytes, lease expiry and release completion.
Use events to order set teardown and resource destruction; waking a worker must not race removal. Check actual battery and scheduler effect before aggressive polling.
On some observed macOS versions, residency decayed after ~1 s and refault cost was ~10 ms/GB. Compare short/long idle with display on and off and with a real second workload.

### Pressure without swap amplification (C9)

Magnitude `#383` (`8127227c`): exclude Apple File System (APFS) `vm.swapusage.xsu_avail` from cold-reclaimable capacity. It's disk, not available wired RAM.
Combine `iogpu_in_use` with XNU `wire_count` to account for telemetry lag. Sample every 500 ms; distress decisions used ~30 s of sustained pressure, not an isolated weight-import burst.
As a starting allowance for live execution, reserve `max(512 MiB, wired_limit/12)` in the broker; e.g., ~8 GiB for a 96 GiB limit.
Delay or shed lowest-value idle allocations before expanding the active run. Continue observing swapped bytes, faults, compression/decompression, and service latency.
When the recommended budget is safe and actual pressure supports it, the uncapped expert-bank case rose from 17.3→29.4 tokens/s (~1.70×). Do not abandon admission control.
For genuinely cold expert/embedding rows, use `pread` on a bounded pre-wired staging pool with `F_NOCACHE` and read-ahead disabled. Small random reads lost 2–5× through Metal I/O command queues in uzu.
Use a 50–60% wiring threshold only as a calibration starting point, not permission to wire an extra 50–60% per process. Shared-bus CPU offload cannot add memory bandwidth by fiat.

## 2. Sparse buffers, allocator discipline, and byte-range ordering

### Metal 4 placement-sparse KV

uzu `sparse.rs` reserves contiguous private virtual key/value (KV) codes and scales; shaders use flat geometry instead of a per-access block table.
The `MTLHeapType::Placement` pool tracks sparse physical ranges; a 256 KiB page is the reported case, so query supported page size on each device.
Use a best-fit heap (fewest free pages first) and merge adjacent free ranges. Reserve for code and scale planes independently and align every mapped range.
Map the new high-water span with queue `update_buffer_mappings`, establish residency, and publish logical length only when the mapping is visible.
On drop, return pages only from the completion callback associated with the latest queue event value. Dense rings can be simpler for bounded sliding windows or unsupported devices.
Example: at 12 KiB/position in one plane, a 256 KiB mapping covers 21 complete positions; the 22nd crosses the boundary. Account for vectorized overreads.

### Three untracked encoder styles

| Engine | Mechanism | Failure to avoid |
|---|---|---|
| uzu Metal 4 | Pooled `MTL4CommandAllocator`; one `MTL4ComputeCommandEncoder`, compute copy/fill (16/4/1-byte alignments), `RangeSet<u64>` | Omitted base allocation or byte span in generated wrapper |
| llama.cpp | Up to 64-node greedy byte-range directed acyclic graph (DAG) reorder, `ggml-metal-common.cpp` | Reordering across aliases/dependencies or side effects |
| MLX `#1509` | Persistent `MTLComputeCommandEncoder`; read/write sets, 20/40/50-op batches, `BufferCache`, fast atomic `fence_wait` (`#4689`) | Unbounded encoding or reusing storage still in use |

`MTLHazardTrackingModeUntracked` opts out of driver hazard tracking. A tracked resource or fence on another queue does not fix a missing dependency here.
Represent normal views as half-open ranges `[base+offset, base+offset+size)`. For strided views take the union of touched ranges or a conservative covering span.
For access $A$, a read conflicts with earlier writes; a write conflicts with earlier reads and writes. Compare same physical backing even if wrapper identity differs.
Examples: `[0,64)` and `[64,128)` don't overlap; `[48,80)` overlaps both; two reads can overlap without a hazard.
Insert a dispatch-to-dispatch barrier at appropriate scope, reset prior interval state when safe, then register the new operation.
Use Metal events/fences when crossing encoders/queues. Device-scope atomics cannot synchronize host/RDMA observers without the supported system-coherent contract.
Run a conservative greedy ready-list search of at most 64 candidate nodes and choose a ready node with no interval conflict. Never remove an edge to save a barrier.
MLX auto-commit examples: phone 20 ops/40 MB, mid 40/40, wider 50/50. Use actual throughput/tail latency; split before the cited 500,000-binding limit (starting at 450,000).
MLX `BufferCache` best-fit reuse for a buffer of size $S$ and request $R$: $R \le S < \min(2R, R+2\,\text{page size})$; larger leftovers stay out of hot allocation.
Small scalars below 256 B can suballocate from a 1 MiB heap (`#1911`). Avoid descriptor storms and don't make one Metal allocation per scalar.
Trim from the least-recently-used end or clear when near total eviction. Tag memory class; cached host-owned and GPU-owned buffers are not interchangeable.

### Packed batches and host completions (C10)

Flatten ragged tokens, cumulative `cu_seqlens`, per-row position offsets and key/value block mappings. Preserve request boundaries, masks, resets and tail validity.
For sequence lengths 3 and 5, use packed length 8 with prefix offsets `[0,3,8]` instead of 10 padded slots. Verify which query belongs to each key block.
vLLM Metal `7c93bc0` measured 10.99→3.64 s (3.02×) on eight ragged requests, not on eight equal requests.
LiteRT-LM `39889f6f` observed 150–400 µs wake/migration on A17 Pro iPhone 15 Pro with a blocking wait, costing 15–25% decode.
For a short expected wait, `LDAXR` acquire-loads the completion word and sets the exclusive monitor; `WFE` waits for an event; `CLREX` clears the monitor.
The completion callback stores with release and calls `__sev()` to signal an event. Always recheck the predicate and handle errors, timeouts, and callback lifetimes.
On hosts without that capability or with longer waits, compare normal event-driven completion; don't extrapolate the iPhone savings to a Mac.

## 3. Multimodal scheduler and ANE limits (C11)

ANE means Apple Neural Engine. A Vision Transformer (ViT) encodes image patches; CoreML is Apple's model execution interface. Start by measuring encode-only and concurrent decode.
Unfused attention can use roughly $8Ld+2HL^2$ bytes of scratch for $L$ patches, width $d$, and $H$ heads. ANE SRAM is finite (~24–32 MiB quoted); fused GPU attention avoids the full matrix.
On A18 Pro the cited comparison is 61.8 ms ANE vs 487.8 ms GPU. Cache reusable post-projector features by content + transform/precision epoch, not just filenames.
Mac Max/Ultra: standalone ANE only won in the measured `[75,1205)` patch band. Model/driver differences can move it; compute memory plausibility and sweep both boundaries.
Concurrent turn-$t+1$ ANE vision and turn-$t$ GPU decode lost 0.04 vs 3.36 tokens in the cited comparison. Shared bandwidth can still make overlap slower in other workloads.
Keep ANE FP16 weights + GPU model working set within about 70% of host RAM and include concurrent working buffers, other processes, and headroom.
TensorFold `#643`: unmanaged CoreML exceeded headroom and used 62 GB swap; M1 Ultra MLP column splitting barely changed decode and lost ~75% TTFT at 5.6K, with FP16 token flips.
GPU alternatives: patchify-as-linear, tiled attention, reusable feature cache (6.1× vision multi-turn receipt; TensorFold 41% less vision and LiteRT-LM 10.4× audio reuse in separate workloads).
For per-layer embeddings, deduplicate token IDs and use bounded uncached I/O when data does not fit; don't wire arbitrary multi-gigabyte cold tables to avoid one stream transfer.

## 4. TB5 interconnect and rank schedule (B56)

Thunderbolt 5 (TB5) RDMA moves data through registered buffers. `jaccl` uses `librdma.dylib` on qualified macOS with InfiniBand-style verbs (`ibverbs`).
Use Unreliable Connected queue pairs (UC QPs), with maximum transfer unit of 1,024 B in the cited connection recipe. Bring QPs through RESET, INIT, receive-ready (RTR), then send-ready (RTS).
Allocate page-aligned shared rings, register once using `ibv_reg_mr`, and reclaim after the last completion queue (CQ) event. Avoid per-token registration calls.
In a direct 2–8 peer mesh, send in parallel using two pipeline stages; dual cables per peer may stripe transfers. In neighbor-only topologies use two-buffer ReduceScatter + AllGather rings with worker threads for extra links.
Poll completion via `ibv_poll_cq` and qualify `QOS_CLASS_USER_INTERACTIVE` for short waits; TensorFold observed +61.5% polling-dependent decode with that scheduling class.
Keep communication on a separate stream and fence data sharing. Use fixed rank-order sum where deterministic output matters, and handle peer timeouts.
Receipt scale: ~8.9 µs in the best small case, 8.9–19 µs in cited mesh measurements, and ~15–22 µs in a cited 4-node ring; ~250 µs software networking is a different regime.
For pipeline parallelism (PP), reverse rank placement keeps final layer and sampling near the originating rank. Overlap independent prompt chunks; still expect one active rank per single-stream decode step.
Reverse-rank PP gives ~1.8× 64K time-to-first-token improvement in the receipt, not 1.8× batch-one decode.

### Calculate with consistent latency units

Compare $T_\text{TP}=T_\text{single}/N + A T_\text{collective}(b)$ versus the PP or local baseline for active weights, not total on-disk MoE bytes.
For full-collective intercept $\alpha$ and effective payload bandwidth $\beta$, estimate $\alpha^*=T_\text{single}(1-1/N)/A-b/\beta$.
For a per-hop intercept instead, divide the saved per-collective budget by the number of serialized hops after subtracting their payload costs. Don't mix these intercepts.
Example: on four devices at 819 GB/s with 20 GB active per step and 120 collectives, ideal saved compute/memory time is 18.3 ms/step: 152.6 µs/collective, or ~25.4 µs/hop for six serialized phases before payload.
The synthesis also quotes ~547 µs for a large dense case and ~25 µs for sparse MoE; treat these as regime examples, not identical fabric parameters or derivations.
Actual receipts for 816B-A42B: 15.74 (2-PP), 24.99 (2-TP), 36.73 tokens/s (4-TP). Only claim the topology and benchmark you actually tested.

## 5. Implementation worksheet

### Broker and sparse allocation lifecycle

| Event | Required ledger change | Cleanup or fallback |
|---|---|---|
| Request allocation | Reserve from shared host budget; classify ownership, remote use and expected duration | Reject or wait with an actionable estimate before creating sparse mappings. |
| Issue map / make resident | Keep backing in-flight until completion; distinguish queued from resident bytes | Roll back only resources owned by the failed request. |
| Publish length | Record geometry generation and visible prefix | Delay execution if the mapping is not committed. |
| Reclaim | Retire readers first; shorten logical length; return resources when event allows | Prefer releasing a low-value idle residency lease rather than moving live pointers. |
| Shutdown or pressure | Stop renewal; drain users; deregister or destroy after the last use | Avoid lowering a shared budget while other workers still rely on it. |

Maintain per-lane accounts for expected peak overlapping work: weight residency + active KV + prompt scratch + multimedia scratch + driver reserve.
An allocation can share physical memory yet still require two copies because transformed and original formats both live. Repack in a bounded phase and retire original storage when possible.
Avoid a length-hysteresis loop that maps/unmaps the same page at adjacent sequence lengths. Track reserved, mapped, active and retained bytes separately.
For empty runs, allow zero mapped tail pages while still retaining a reservation; verify a stale command cannot target the retired range.
If a new shard is larger than target but within configured global budget, label its exception in telemetry; load-test compositor pressure rather than assuming it will stay resident.

### Scheduling and publication edge fixtures

1. Build a three-node graph: A writes `[0,64)`, B reads `[64,128)`, C reads `[0,32)`. A and B may overlap; C must wait for A.
2. Alias `[0,64)` through two different views. Require the exact same ordering as a single wrapper; then test a strided range with gaps.
3. Issue a buffer recycle on a second queue while the first queue is delayed. Require event chaining, not a local untracked barrier.
4. Trigger an encoder split on the descriptor threshold with independent branches encoded on both sides; all post-split hazards must still be respected.
5. Kill or cancel an owner with a keepalive operation in flight. Validate removal of broker reservation and safe completion of any renewal callback.
6. Compare page-ins and compression during a short burst and a sustained pressure window. Only the latter should trip the cited distress threshold under equivalent batch admission.
7. Delay a Metal completion beyond the short `WFE` wait path; verify bounded behavior and eventual error/completion, with the CPU flag lifetime intact.
8. Check that per-sequence attention in the packed batch cannot see another request's token even when no padding is present.

### Interconnect and multimodal deployment checks

| Trial | Measure | If it fails |
|---|---|---|
| Cold vision encoder | Weights load, compile, first encode, memory peak | Choose a prevalidated static shape or stay on GPU. |
| Vision + active decode | Time to next emitted token, GPU/ANE overlap and accuracy | Disable overlap if the shared memory bus becomes critical. |
| RDMA, small payload | Collective median, tail, rank agreement and poller CPU use | Recalibrate PP threshold or choose another topology. |
| RDMA, large payload | Actual per-link bandwidth, receive pressure and completions | Retune chunking and ring vs mesh with the same model. |
| Post-idle user turn | Refault bytes, first-token latency, energy | Adjust renewal only within pressure and lease policy. |

## 6. Verification and source map

- Run distinct idle-wake tests for resident shard loss, operating-system faults, and scheduler wake, with sampled GPU submit/completion times.
- Inspect byte-range ordering under aliased and adjacent ranges, cross-queue reuse, allocation teardown, and a negative missing-fence control.
- Test equal and unequal ragged batches, masks, empty requests and causal boundaries against a padded reference.
- Compare phone and desktop encoders including compile, first use, pressure, output parity and simultaneous decode.
- [Apple synthesis](../../../../../docs/cross-pollination/mlx-metal-moe-and-multimodal-synthesis.md), [Metal fastpaths](../../../../../docs/forensics/mlx-and-metal-fastpath-and-effectiveness.md), [MLX Core](../../../../../docs/forensics/mlx-core.md), [MLX-LM](../../../../../docs/forensics/mlx-lm.md), [uzu](../../../../../docs/forensics/uzu.md), [Magnitude](../../../../../docs/forensics/magnitude.md), [TensorFold](../../../../../docs/forensics/tensorfold.md), and [llama.cpp](../../../../../docs/forensics/llama-cpp.md).
