# Host I/O, virtual memory, and residency cookbook

The [skill](../SKILL.md) routes by operating system (OS), physical topology, usable memory and storage queueing.
RAM is random-access main memory; VRAM is video memory or a GPU-local budget; UMA (unified memory architecture) means the processor and graphics processor share physical memory.
Throughput in GB/s is decimal, GiB/s is binary, and KiB/MiB are binary byte sizes. Queue depth (QD) is outstanding requests, not thread count.

## 1. Choose a read and placement strategy

| Topology / OS | Usually safe starting point | Avoid or measure |
|---|---|---|
| Linux discrete graphics processing unit (GPU) | Cache hot experts in VRAM; Linux `O_DIRECT` / `io_uring` for actual storage misses | Pinning more system memory than can be reclaimed; assuming broadcast/random reads are sequential |
| Linux or Windows integrated GPU / UMA | Stable packed weights plus bounded direct-read staging | File cache duplicates transformed weights; CPU offload contends for same fabric |
| macOS UMA | Peak budget for both wired GPU and pageable host assets; uncached positional read pool for cold experts | `mmap` faults and Metal I/O command queue for small random reads |
| Windows discrete WDDM | Overlapped unbuffered I/O with bounded pinned slots, live GPU budget | Fixed startup estimate; kernel paging to shared memory |
| WSL2 guest | Native Linux virtual disk, qualified bounded pinned memory | Host-mounted dataset, balloon oversubscription, unbounded host-KV spill |

`mmap` maps the kernel's cached file pages, not magically an asynchronous prefetch lane.
Sequential warm `mmap` can win if reuse fits; sparse first touches issue small 4 KiB or 16 KiB faults and may serialize on the inode page-cache path.
At 100 µs per page, QD=1 at 4 KiB yields 41 MB/s; at 16 KiB about 164 MB/s. Compare that with eight 1 MiB outstanding reads before blaming the GPU.
Mapped pages plus an independently packed or uploaded model can approach 2× physical occupancy on UMA; a true alias to the same storage is not a second copy.
Estimate transfer time per step from the bytes that actually miss: `miss_time ≈ (1-hit_rate)*routed_bytes/effective_drive_bw`. Subtract overlapped GPU time only where data dependencies allow it.
For >90% of RAM-resident speed, test high hit rates (93–95% in a cited macOS model) and real skew. With 40 MB routed and 0.9 hit rate, 4 MB takes ~0.8 ms at 5 GB/s before queueing.
Discrete graphics and host buses may be additive during CPU expert execution; on UMA $T_\text{memory} \ge D/\beta_\text{shared}$ before CPU/GPU synchronization, so the memory-bound speedup cannot exceed 1.0× versus saturation.
Strata measured 0.99× CPU-expert offload on M4 Pro; assess compute-bound CPU work and true latency overlap independently.

## 2. Streaming ring and safe OS APIs

### Common slot ownership

```text
free -> io_pending(generation) -> verified -> gpu_in_flight -> free
```

Make reads position-explicit and immutable. Deduplicate rows, sort needed offsets where legal, and merge nearby requests only when gap bytes fit the bandwidth budget.
Check completion length and error code before publishing backing. Handle directed cancellation and short reads explicitly; never accept a partially initialized expert as valid.
On asynchronous cancellation, don't free or reuse the registered buffer until every outstanding I/O completion and GPU copy has retired.
Bound slots by **live** host pin budget, not drive speed alone. A 32 × 1 MiB ring costs 32 MiB plus other host storage and device slots.
Before ramping in bytes, compare time to read the first needed layer and time to saturate the drive. A geometric byte ramp is general advice, not the uzu token experiment.
Use operating-system notifications/events to coordinate completed work; a GPU waiting indefinitely for a failed read can trigger device watchdog.

### Linux: `O_DIRECT`, `io_uring`, and mixed cache residency

`O_DIRECT` requests bypass of buffered filesystem I/O. Probe filesystem/device alignment (e.g. `statx` with `STATX_DIOALIGN` where supported).
Cover file offset, read length, and destination alignment. For a final short tail use a separately staged aligned span or an explicitly buffered fallback with correct ordering.
`io_uring` uses shared submission/completion queues; register a fixed ring of aligned buffers and submit batched fixed-buffer reads to reduce setup.
TensorFold `408e537ad` overlaps 32 × 1 MiB direct reads with SHA-256 integrity work: 2,637→7,808 MB/s (3.0×), M1 Max running Linux.
`#3667` comparison: strided 8 KiB reads at 640 MB/s, 8 MiB spans at 4.7 GB/s. Try 1–8 MiB coalesced spans rather than mandating the largest read.
TensorFold's direct 16-worker load plus file-cache advice changed one GLM cold load from 74→43.5 s; not synonymous with the session-state ring benchmark.
llama.cpp `#33698` (`2ed8d0971`): at `unpinned_experts > 1.2 * available_ram_or_cgroup_budget`, use eight workers and a 64 MiB staging ring; overlap read completion and GPU upload.
Related Threadripper + RTX PRO 6000 x86 data in `#33490`: 1.67–2.69× decode, 2.45–3.15× prefill latency benefit in 1.6–3.2×-capacity cases.
At warm ~1.3× RAM decode was 0.92×; another warm desktop at ~1.4× limit was 0.52×. Tune the threshold with cold and warm runs, not an unconditional policy.
`RustingStrata Pages::Drop`: when model > RAM, evict duplicate file pages for hottest two-thirds of GPU-resident experts; retain the coldest third's page cache for swaps.
`madvise(MADV_DONTNEED)` drops process mapping residency; `posix_fadvise(..., POSIX_FADV_DONTNEED)` advises dropping clean file-cache pages. The former alone does not guarantee shared file-cache eviction.
Drop only after validating transformed GPU copies, align advice to page extents, and protect active readers. Windows implementations have their own discard primitive and validity rules.
The selective policy measured warm `pp512` 5.5→1.6 s (3.44×). Unconditionally dropping all pages turns recurring swap candidates into storage misses.
For buffered first-load fallback, orderly walks can use sequential read advice and sorted warm touches; Strata reported 120.5→23.5 s vs random faults.

### Darwin/macOS: uncached `pread`, wire budgets, and narrow reads

Set `fcntl(fd,F_NOCACHE,1)` to suppress caching on the descriptor and `fcntl(fd,F_RDAHEAD,0)` to turn off kernel read-ahead for randomly accessed tables.
`pread` uses an explicit offset without changing the shared file cursor. Run eight to sixteen workers, near 1 MiB spans, and measure achieved QD ≥ 8, not merely worker count.
Feed bounded `MTLStorageModeShared` staging slots; manage ownership with eviction such as CLOCK (round-robin aging) or TensorFold Fluid Subgraph Residency (FSR), not an unbounded warm map.
llama.cpp `#34226` (`4f70dda5`): 5.07× M2 Pro and 7.43× M4 Max decode; 5.25–12.50× prefill. Strata: 2.37× decode and 3.5× prefill in its receipt.
At 60% hit rate, the cited `mmap` cold-miss baseline ran ~0.40 tokens/s vs ~8.37 tokens/s using an uncached pool (roughly 21×); this is not all-file scan throughput.
uzu `utils/file.rs:68`: small random `MTLIOCommandQueue` reads ran 2–5× slower than `pread`; measure large sequential I/O separately.
TensorFold M6 FSR case +84.8%; M5 Max Batched Darwin Per-Layer Embedding (PLE) `#1462` +38.7% decode and 3.2× cold first-token speed for 2K.
When CPU locking is needed, keep `mlock` below a measured safe share (Strata suggests below 60% physical memory) and distinguish it from GPU residency.
Use sharded Metal residency for hot engine-owned buffers (≤32 capped first-fit, per-shard `max(64 MiB,5% budget)`); leave file-backed/no-copy buffers out. Renew at-risk hot residency by default (Magnitude 100 ms).
Exclude APFS (Apple File System) swap `xsu_avail` from budget (`Magnitude #383`); pair GPU live wired usage with host page telemetry. Exclude disposable generated caches from backup/indexing using supported OS policy; xattr hints are not a guarantee.

### Windows: overlapped buffers and working-set rules

Use `CreateFileW` with `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED`. Query volume/sector alignment; allocate aligned buffers and issue aligned file offsets and lengths.
Attach to I/O Completion Ports (IOCP); retain the `OVERLAPPED` structure and payload buffer until completion. Associate the completion ticket with request, file, slot and generation.
Handle synchronous success and `ERROR_IO_PENDING` according to the chosen completion-notification mode; do not complete the same request twice.
Lock only needed staging/parked pages with `VirtualLock`; manage their budget with `SetProcessWorkingSetSizeEx` if allowed.
Basalt `#2115` (`66240297`): track live locked bytes and adjust the working-set floor using 512 MiB hysteresis so release doesn't leave an overlarge floor. The prior incident paged 212k pages/s (~0.81 GiB/s).
Large pages require allocation alignment/size and `SeLockMemoryPrivilege` on the process token; provide a base-page fallback. Avoid routinely elevating an inference service.
Strata's Task Scheduler `d3095e5` report: `Below Normal` under its least-privilege startup/locking path gave about 0.05 GiB/s versus 1.5 GiB/s (~28–30× gap).
Separate priority, storage layout, large-page privilege and page locking in a controlled startup matrix. Scheduler settings and locked memory are interacting conditions, not proof that least privilege alone slows all reads.
`PrefetchVirtualMemory` is not a cheap per-token substitute; Strata measured 25–30% loss in affected 2/3-row prediction decode.

### WSL2 filesystem and pinning

Windows Subsystem for Linux 2 runs a Linux guest on Hyper-V. Put model/cache files on its native `ext4` virtual disk; measure host-mounted file translation separately.
Don't assume all guest physical memory is pin-eligible. Keep a conservative cap based on measured register/lock success, combined Windows/guest pressure, and service policy.
With a 64 MiB nominal ring, a 24 MiB safe pin budget admits at most 24 one-MiB slots before headroom and other pin users. Reduce QD or switch to an explicitly slower buffered path.
If the intended host-KV offload fails its pin/tail-quality check, keep hot KV on device (quantize only if quality permits) or decline the workload cleanly.
MLX `#4868`: a host-pinned `BufferCache` entry returned to compute made a matmul ~700 ms instead of ~8.8 ms on affected Windows/WSL paths. Tag pools by memory class.

## 3. Live headroom: physical bytes, process bytes, reserved bytes

### Linux unified and discrete guardrails

Estimate base-page growth from `/proc/meminfo`: `MemAvailable - Shmem - Dirty - Mlocked`; this is conservative policy, not an exact allocator view.
Only add eligible free huge-page bytes for allocations able to use `MAP_HUGETLB`: `(HugePages_Free - HugePages_Rsvd) * Hugepagesize`, floored at zero and constrained by node/pool.
From `/proc/zoneinfo`, compute relevant higher free watermarks; combine with `min_free_kbytes`, floored at `min(total/64,2 GiB)` as in Magnitude `#338/#418`.
At 128 GiB total, the floor is 2 GiB; at 64 GiB it's 1 GiB. If target zones are below high watermarks, defer growth even if aggregate free RAM looks healthy.
Look at per-zone direct reclaim and pinned/direct-memory-access eligibility. `kswapd` is background reclaim; synchronous allocator reclaim can still block a hot path.
With discrete CUDA, use physical capacity for the persistent reserve formula `(capacity/32).clamp(256 MiB,512 MiB)` (`Magnitude #431`), not live free and a second subtraction of your own allocations.
With RADV (Radeon Vulkan) and discrete AMD memory, guard Translation Table Manager (TTM) migrations into Graphics Translation Table (GTT) system memory.
Use a baseline reserve up to 75% capacity and add guard `2*(projected_used - 0.75*capacity)` above it, capped per assessed policy (2,560 MiB in the cited model).
On a 16 GiB device at 13 GiB projected, excess past 12 GiB is 1 GiB, so add 2 GiB guard. Validate actual bandwidth rather than trust requested heap flags.

### Windows graphics memory

Windows Display Driver Model (WDDM) Video Memory Manager (VidMm) can leave a stale DXGI (DirectX Graphics Infrastructure) process budget until next submission.
Reserve `(process_budget/16).clamp(512 MiB, 1024 MiB)` in the cited discrete policy, then limit new allocations to `min(max(0,budget-current_usage-reserve), live_nvml_physical_free)`.
Use NVML (NVIDIA Management Library) by physical device identity, e.g. `nvmlDeviceGetMemoryInfo_v2`, and `IDXGIAdapter3::QueryVideoMemoryInfo` for local usage/budget. Treat missing telemetry explicitly.
Example: 10 GiB budget, 7 GiB process use, 0.625 GiB reserve and 1 GiB real free admits at most 1 GiB, not 2.375 GiB.
This clamp (`1e5c83d5`) prevents the observed ~10× paging cliff; desktop accounting is already partly in DXGI, so avoid subtracting the same reserve twice.
Ignore the secondary 256 MiB Base Address Register (BAR) aperture when identifying true integrated Accelerated Processing Unit (APU) heap capacity (`#458`).
Separate VRAM growth/shrink hysteresis from locked-host hysteresis: Strata used 192 MiB/512 MiB for VRAM pressure, Basalt used 512 MiB for its host working-set ledger.

## 4. APST tail latency and n-gram overlap

NVMe Autonomous Power State Transition (APST) trades idle power for wake latency; the cited consumer-drive tail was 5–30 ms.
Basalt `PleReader::set_keepalive` issues periodic dummy unbuffered reads from an already scoped, readable extent (e.g. one aligned page). A buffered read might hit RAM and never wake the SSD.
Set the period from measured idle-state entry times; cap to interactive activity and shut off on expiry, cancellation and pressure. Track power/tail change; don't disable system power management.
`PleReader` layers a lock-free submission queue, 8-way row cache, and bounded 2,000 µs collect-spin window. Compare against event-driven waiting for longer reads.
uzu `stream.rs:207–246`: use the geometric target $256(11/5)^n$ **tokens** (256, 563, 1,239 before clamping); bound by remaining tokens, buffer capacity and measured lookahead.
If prefill costs 125 µs/token and overlapped SSD row lookup 55 µs/token at QD64, 256 tokens compute in 32 ms and 563 tokens fetch in ~31 ms.
In practice serial admission and batch startup overhead reduce the usable ratio; tune by tail latency. Do not copy the token recurrence into arbitrary byte-sized reads.
Speculative n-gram fetch can deduplicate `(file_addr, offset)` across lookahead and final tree, fetching only the missing rows; priority goes to committed work.

## 5. Integration and measurement worksheet

### A direct-read request from admission to completion

1. Select the actual model/expert file and stable identity (generation, geometry, expected byte length and immutable contents). Never publish old pages into a model reloaded at the same path.
2. Read the backend's required logical offset/length alignment and physical buffer alignment. Report both, separately.
3. Keep data and alignment padding distinct. On a 4 KiB boundary, a required 5 KiB slice usually needs 8 KiB of aligned storage; don't read past the valid file without defined tail handling.
4. Choose ring size from pin limit, I/O service time and simultaneous requests. A read of 1 MiB at 7 GB/s takes at least ~150 µs; additional fixed costs require enough in-flight requests to keep the drive busy.
5. Prioritize a current miss over prefetch for an already resident or merely predicted expert. Feed the earliest useful span first, then smooth the queue across later layers.
6. Publish only verified generation-matching slots. Signal via completion event; update the expert mapping only once the destination bytes and metadata are ready.
7. Release pinned buffers through the I/O and GPU completion paths, not the request destructor. Reserve recovery capacity if every slot could otherwise be occupied during cancellation.

### Storage power and operating-system test matrix

| Experiment | Record | Failure indication |
|---|---|---|
| Cold scattered vs repacked | QD, request histogram, useful/read bytes and inode wait | Small faults dominate instead of physical drive bandwidth. |
| Warm within memory budget | Reuse hit rate, faults, load time and compute slowdown | Direct mode loses and unnecessarily evicts useful pages. |
| Scheduled Windows service | Process priority, token privileges, lock time, unbuffered I/O throughput | `Below Normal` launch or large-page fallback changes the bottleneck. |
| Pressure from another process | GPU physical free, DXGI usage, guest/host or XNU pressure, resident bytes | Stale budgets or host working-set thrash at admission. |
| Idle then miss | Time since real I/O, first-read latency, GPU post-idle refault independently | APST wake or idle unwiring is misclassified as slow storage. |
| Simultaneous reads and GPU work | Real overlap, bus utilization and tail latency | UMA transfers and compute contend for the same memory controller. |

Use paired cold/warm comparisons and several replicas rather than reporting the highest sequential read. Document drive model, filesystem, pressure and startup priority.
On Windows, call `GetLargePageMinimum` before accepting a large-page path and treat failure of `VirtualAlloc` with `MEM_LARGE_PAGES` as an explicit fallback. Don't conflate GPU local aperture bytes with the host's page-locking grant.
For unbuffered Windows tails or unsupported filesystem direct I/O, use a distinct buffered handle if needed; avoid conflicting cached/direct writes or mappings of the same mutable area.
For persisted KV prefixes, verify model and layout geometry, token range, and checksums before publishing recovered state. Storage caching does not authorize prefix reuse across different model versions.
Split a partially reclaimable region before advising it away; the hot/cold third rule applies to cached **GPU experts**, not an entire checkpoint or all host buffers.
For idle SSD keepalive, compare real workload p99 (99th percentile) with and without dummy reads. Disable the worker when speculative traffic already keeps the drive active.
Keep growth/shrink thresholds and deferral explicit. Hysteresis is not permission to silently stop streaming or return an empty result.

## 6. Acceptance checklist and source map

1. Establish cold, warm and post-idle baselines with private fixtures. Use a matched workload under pressure instead of globally purging shared storage caches.
2. Log per-request span, good bytes, queue depth, service time, misses, pinning and actual topology. Measure model first-token latency, decode rate and 99th-percentile delay separately.
3. Inject short reads, a failed mapping, an expired epoch and an oversized pin request; require safe rollback and byte equality against resident execution.
4. On Windows compare matching configurations for scheduled priority and privilege; use real WDDM contention rather than artificial fixed-budget tests only.
5. On macOS test display-on idle, memory broker limits and queue ordering; on Linux test zones/cgroups and direct-I/O alignment; on WSL2 test real host contention before increasing ring size.
6. Sources: [TensorFold](../../../../../docs/forensics/tensorfold.md), [Basalt](../../../../../docs/forensics/basalt.md), [Magnitude](../../../../../docs/forensics/magnitude.md), [llama.cpp](../../../../../docs/forensics/llama-cpp.md), [x86 receipts](../../../../../docs/forensics/llamacpp-x86-cpu-fastpath-and-effectiveness.md), [Strata/RustingStrata](../../../../../docs/forensics/strata-and-rustingstrata.md), [uzu](../../../../../docs/forensics/uzu.md), [MLX Core](../../../../../docs/forensics/mlx-core.md), [Wave 3 synthesis](../../../../../docs/cross-pollination/wave3-14-runtime-synthesis.md), and [Apple synthesis](../../../../../docs/cross-pollination/mlx-metal-moe-and-multimodal-synthesis.md).
