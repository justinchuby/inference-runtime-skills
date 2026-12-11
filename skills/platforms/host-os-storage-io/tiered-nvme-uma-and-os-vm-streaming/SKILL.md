---
name: tiered-nvme-uma-and-os-vm-streaming
description: Maximize out-of-core NVMe/RAM/VRAM streaming and eliminate OS virtual-memory stalls via geometric chunk ramps, io_uring/IOCP direct I/O, APST keepalives, WDDM/RADV/WSL2 budget clamps, macOS 100ms residency renewal, and UMA BW_shared pricing.
surprise_score: 8.9
surprise_tier: 4
effectiveness_score: 8.5
effectiveness_tier: 4
---

# Host I/O, NVMe streaming, and unified-memory limits

## When to Use

### Mental Model (First Principles)

The operating system (OS) caches recently read file pages in main memory; `mmap` exposes those pages as addresses but a first access can fault and wait for storage.
Sparse access can turn this into serialized 4- or 16-kibibyte (KiB) reads at queue depth one, so even a fast drive goes mostly idle.
Direct input/output (I/O) bypasses or suppresses that cache and lets the engine issue several reads in advance into buffers it owns.
On a unified memory architecture (UMA) system, cached file bytes and a separate packed graphics processing unit (GPU) copy occupy the same physical pool and can use nearly twice the model memory.
On Windows the Windows Display Driver Model (WDDM) can also move supposedly device-local allocations to shared memory under pressure, so an address or successful allocation alone doesn't prove fast residency.

Use for a model larger than fast memory, expert or embedding misses during decode, slow cold start, or suspicious first-token stalls after idle.
First distinguish read latency, allocation pressure, and fabric contention using a timeline of drive, CPU (central processing unit), and GPU activity.
See the [OS and I/O cookbook](references/os-io-vmm-and-residency-matrix.md) for admission formulas and API-specific details.

## Quantitative Crossovers & Equations

- **Queue depth (QD) and span size:** effective bandwidth is bounded by `min(drive BW, QD * span_bytes / latency)`. For 16 KiB at 60 µs and QD=1, that's 0.27 GB/s. TensorFold measured 640 MB/s for strided 8 KiB vs 4.7 GB/s for 8 MiB spans (7.4×); coalesce only ranges whose useful bytes justify reading gaps.
- **Linux switch:** llama.cpp `#33698` auto-selects unbuffered I/O when unpinned expert bytes exceed 1.2× *available* host memory or the applicable control-group allowance. This is a crossover prior. The related x86 tests in `#33490` showed 1.67–2.69× decode under pressure but 0.92× in a warm ~1.3× RAM case.
- **Shared bus:** for memory-bound execution, moving misses to the CPU doesn't add bandwidth on UMA. If total bytes are $D$ and shared peak is $\beta$, ideal time is at least $D/\beta$ plus synchronization; Strata measured 0.99× on M4 Pro. Discrete GPU memory and processor memory may have independent buses.
- **Tail overlap:** a nonvolatile memory express (NVMe) solid-state drive (SSD) with Autonomous Power State Transition (APST) can add 5–30 ms on first read after deep sleep. Try a bounded periodic direct read only if it improves the measured tail.
- **Pipeline ramp:** uzu grows **n-gram token chunks**, not byte spans: use the geometric target $256(11/5)^n$ tokens, e.g. 256→563→1239. At 55 µs I/O/token and 125 µs GPU/token, the next chunk can be up to 2.27× as large as the current compute chunk without exposing I/O.

## Step-by-Step Optimization Recipe

1. **Shape the reads.** Repack repeatedly scattered experts into adjacent spans (candidate size 1–8 MiB), and deduplicate row IDs for per-layer embeddings (PLE). Keep open file descriptors and tag each completion with slot generation so a late read can't overwrite a new expert.
2. **Linux:** `O_DIRECT` requests direct file I/O and `io_uring` queues requests/completions through shared rings. Discover alignment (including offsets and buffers); handle final tails explicitly. TensorFold `408e537a`: submit 32 × 1 MiB fixed-buffer reads, overlap checksum, and keep pinning bounded (2.637→7.808 GB/s).
3. **Linux cache split:** if model exceeds RAM (random-access memory), drop original mapping pages (`madvise(MADV_DONTNEED)`) and advise file-cache eviction (`POSIX_FADV_DONTNEED`) for the hottest two-thirds *of GPU-cached experts*; retain the coldest third's file pages for likely swaps. Measure residency; advice isn't a guarantee. RustingStrata measured 5.5→1.6 s warm 512-token prefill (3.44×).
4. **macOS:** `fcntl(F_NOCACHE,1)` discourages caching, `F_RDAHEAD=0` disables read-ahead, and position-explicit `pread` workers maintain QD≥8 into fixed `StorageModeShared` Metal slots. Compare ~1 MiB reads; cold mmap misses were ~21× slower in the cited comparison and Metal I/O command queue (`MTLIO`) 2–5× slower on small random reads.
5. **Windows native:** use `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED` with completion dispatch through I/O Completion Ports (IOCP); query actual sector alignment. Clamp DirectX Graphics Infrastructure (DXGI) budget minus current usage/reserve by live physical free from NVIDIA Management Library (NVML). Exclude a secondary 256 MiB Base Address Register (BAR) aperture when identifying true integrated-GPU capacity.
6. **Windows pinning:** track working-set floor with `VirtualLock` / `SetProcessWorkingSetSizeEx` and 512 MiB hysteresis; use ordinary pages if `SeLockMemoryPrivilege` (Lock pages in memory) isn't granted for a large-page path. Test scheduled launches at Normal priority under the required least-privilege account, not only an interactive administrator.
7. **Linux UMA and RADV:** reserve free-zone high watermarks plus `min_free_kbytes`, conservatively floor at `min(total/64,2 GiB)`. Estimate available physical growth with `MemAvailable - Shmem - Dirty - Mlocked` and separately admit eligible free huge pages. For Radeon Vulkan (RADV), above 75% of video memory (VRAM) add a Translation Table Manager (TTM) spill guard of `2*(projected_used - 0.75*capacity)` against migration into Graphics Translation Table (GTT) system memory.
8. **Windows Subsystem for Linux 2 (WSL2):** prefer the guest Linux filesystem in its virtual disk over host-mounted files. Enforce a measured, conservative pinned-memory cap; shrink the ring or avoid host-parked key/value cache (KV) if Windows/guest pressure makes locking unreliable.

### Naive (Slow/Broken) vs. Optimized (Fast/Safe)

```text
Naive:
  touch_each_requested_expert_through_mmap_in_execution_order()
  grow_pinned_buffers_using_startup_vram_estimate()

Optimized:
  live_budget = min(dxgi_growth_after_reserve, nvml_physical_free)
  misses = deduplicate_and_coalesce(pending_experts, measured_span_limit)
  for available_slot in bounded_ring(live_budget, host_pin_budget):
      submit_aligned_read(misses, available_slot, current_generation)
  publish_only_complete_verified_slots_then_transfer_or_execute()
```

This example shows the Windows GPU clamp; on other platforms use their OS-specific ledgers and keep pinned-system memory separate from device allocation limits.
On macOS enable bounded automatic residency renewal for vulnerable large models (Magnitude 100 ms); exclude APFS (Apple File System) swap availability from usable memory and keep backup/indexing away from disposable generated caches where permitted.
Set the engine's read-ahead and queue depth using cold/warm runs. Too much speculative I/O increases bandwidth contention and prolongs recovery under pressure.

For each ring slot, record who owns it: the storage worker, verification, or GPU. Don't recycle it until the last owner signals completion.
If a direct-read request is unsupported, report file, offset, length, alignment and the failing API (application programming interface); retry through a bounded buffered path only if that path meets the serving contract.
Measure span efficiency as useful bytes divided by read bytes. Coalescing two 4 KiB rows 60 KiB apart can read 64 KiB for 8 KiB of useful data; one submission is not always cheaper.
Where a KV transfer competes with experts on the same drive, admit critical fetches first and bound speculative work. Idle keepalive always yields to real reads.
Use pressure hysteresis and separate headroom ledgers; returning a GPU allocation does not necessarily unpin the host buffer that staged it.
If a process shares the machine with other models, reserve warm and in-flight bytes centrally rather than promising each worker the same available capacity.

## Cross-Engine Evidence

| Receipt | What it shows |
|---|---|
| TensorFold `408e537a`, `#3667`, `#1462` | 3.0× fixed-buffer Linux read throughput; 7.4× coalesced-span advantage; separate macOS expert/PLE receipts +84.8% and +38.7%. |
| llama.cpp `#33698`, `#33490`, `#34226`; Strata | Direct-read switch and x86 warm reversal; uncached Darwin `pread` 5.07–7.43× decode in llama.cpp and 2.37× in Strata. |
| Magnitude `1e5c83d5`, `#458`; Basalt `#2115` | Live physical free clamp avoids the WDDM ~10× paging cliff, ignores secondary aperture, and bounds locked working sets. |
| Strata `d3095e5` report; RustingStrata; uzu; Basalt | Task Scheduler startup I/O ~0.05 vs ~1.5 GiB/s (28–30× stall context); 3.44× cache split; n-gram token ramp; `PleReader::set_keepalive` avoids NVMe wake spikes. |

## Anti-Patterns & Reverted Traps

- Do not assume I/O behaves like direct storage because it uses `mmap`, or evict the entire useful warm cache to conserve memory.
- Do not use startup WDDM numbers forever, or conflate budget, usage, available reservations and physical free bytes.
- Do not combine a large locked working set with a `Below Normal` scheduled process and assume startup matches an interactive Normal-priority run; measure scheduler priority and privileges independently.
- Do not run full-model pinned replicas, unconditional disk keepalives, or bulk page-cache flushes on shared hosts.

## Verification Contract

1. Benchmark cold, warm, and post-idle reads with span/QD sweeps; report separate 99th-percentile stall and throughput numbers.
2. Track page faults, pin bytes, hardware-local residency, memory pressure and actual GPU I/O overlap; exercise pressure added by a second process.
3. Test unaligned tails, partial reads, failed completions, canceled requests, stale slot generations and device/host oversubscription. Verify byte integrity and model parity.
4. On Windows and WSL2 compare service-token access/priority, pin denial, real effective disk throughput and live budget changes. Gate honest fallbacks before deploying.
