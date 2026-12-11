# Elastic KV: Virtual-Memory Layouts and Shadow-Pricing Playbook

## 1. Diagnose and define the accounting boundary

- Key/value (KV) state is attention history; mixture-of-experts (MoE) weights are only used when routed. Prefix state is retained work, not necessarily live demand.
- Video random-access memory (VRAM) is device memory; unified memory architecture (UMA) shares physical memory with the central processing unit (CPU). Do not count the same bytes in both budgets.
- Virtual memory management (VMM) reserves virtual addresses separately from physical backing. A stable pointer alone does not make an unbacked address readable.
- Units: B = byte, KiB = 1,024 B, MiB = 1,024 KiB, GiB = 1,024 MiB. In fixture context lengths, `K` denotes thousands of tokens as reported.
- Measure process physical backing by owner and tier, live bytes vs committed bytes, expert miss traffic, prefix-reuse lengths, transfer overlap, faults and swap. Measure time to first token (TTFT), not just steady decode tokens/s.
- Distinguish stranded capacity at short context, internal fragmentation from minimum mapping units, and real long-context overcommit. A broker addresses the first two; it cannot fit a physically impossible live working set.
- Example: fixed 12 GiB KV plus 12 GiB weights on a 24 GiB budget wastes 10 GiB at 2 GiB live KV. At 14 GiB live KV it spills or fails unless less valuable weights yield. Static layer residency has the same failure if whole cold layers cannot donate.
- Make a separate ledger for each physical store: dedicated VRAM, host memory by locality, and disk budget. Track virtual span size separately, never as resident memory.
- Ledger row: `{handle, physical_bytes, store, state, owner, aliases, last_use_fence, generation, reclaim_cost_s, last_value_s_per_B}`. Attribute shared pages once, even if several cache entries reference them.
- Account for model weights, graph workspaces, compute scratch, indexers, recurrence, staging, pinned pages, allocator reservation already held, metadata and concurrent writes before budget is offered to caches.
- Report free bytes, committed device bytes, live payload bytes and pinned/leased bytes separately. Compare against *budget* and *physical free* with consistent “total” versus “remaining” semantics.

## 2. Cross-engine mechanism matrix

| Runtime / source anchor | Allocation unit and design | What to keep |
|---|---|---|
| Magnitude `engine/executor/src/domain/serving_heap.rs`, `memory/ledger/`, `#262`, `#389` | 64 MiB **logical slabs** per store for expert bank, KV/recurrent state, prefixes and streamed tables | One owner per slab; metadata-only transfer when no tensor must move; cold free extents can be compacted before returning an operating-system (OS) block. |
| Basalt `kv_pool.cu`, `pooled_kv.hpp`, `vmm.cpp` | 16 B aligned cells, 2 MiB backing in the reported CUDA layout, lazy fixed arrays | A slot packs layers into the same virtual span and returns fixed as well as growing backing on idle. |
| Strata `KvElastic`, `5173db096` | 2 MiB expert-to-KV pages across graphics processing unit (GPU) global KV and sparse indexer pools | One-visit cold experts donate first, held or reading experts do not; on AMD batch every map/access before any fill. |
| vLLM `#56492` / `860da3dafd`, `vllm/v1/worker/extensible_kv_cache.py` | Stable addresses, `commit` block-aligned chunks after graph setup | Budget PyTorch growth and `reserved_headroom_bytes`; stable KV addresses do not freeze graph topology or workspace. |
| LiteRT-LM `llm_litert_compiled_model_executor.cc` (around 3108, 3180) | `kv_increment_size` expands compiled KV buffers by increments, including mask/buffer shape handling as needed | Validate bindings and data preservation across increments; no promise of VMM, pointer identity or zero copy. |
| uzu `backends/metal/buffer/sparse.rs`, `heaps.rs` | 256 KiB placement-sparse pages in the targeted Metal 4 layout; physical `MTLHeapType::Placement` heaps | Query capability and selected page size; do not assume generic 16/64 KiB upper-level page estimates are this layout. |
| SGLang `HiRadixCache` | Page-aligned blocks across GPU, locality-aware host RAM and disk/remote storage | Cost-aware time-based least-recently-used eviction (`TLRU`) and `StateCost` by state class; do not price a recurrent checkpoint as only the bytes of its attention keys. |
| TensorFold `cuda_memory.zig`, `parked_pages.zig` | Byte-exact admission and Linux per-CPU page-list accounting | Reserve OS headroom; distinguish reclaimable supply from a hard capacity contract. |

CUDA is NVIDIA's device programming platform; HIP is AMD's Heterogeneous-computing Interface for Portability. RAM is random-access memory; Non-Volatile Memory Express (NVMe) is the disk interface. Exact arithmetic/layout/lifetime rules below are invariants; numeric thresholds and receipts marked as fixtures are not portability claims.

## 3. Price bytes on a common horizon

1. Choose `H` decode steps and optionally estimate `t_H` seconds from the workload's recent step time. Keep that horizon common across bidders; do not mix seconds/process-second with seconds/request.
2. Let `C` be safe physical bytes and `F` mandatory bytes. Mandatory includes live KV through the next committed and in-flight writes, recurrent state, immutable weights, live scratch and protected expert floors.
3. Give pools `x_i` elastic bytes subject to `F + sum(x_i) <= C`. Minimize expected exposed latency `T_H` in seconds. A gain of 1 ms hidden behind compute is not 1 ms of savings.
4. Karush–Kuhn–Tucker (KKT): for differentiable diminishing returns `mu_i = -d(T_H)/d(x_i)` (s/B); at a tight limit `mu_i = lambda` for interior pools, `mu_i <= lambda` at a lower bound and `mu_i >= lambda` at an upper bound. A slack limit has zero shadow price `lambda` under this model.
5. For integer grants evaluate `gain_s / new_committed_B` for the admissible next grant and `loss_s / bytes_released` for the last evictable grant. Bundles with different page sizes, alias constraints, or indivisible experts do not guarantee a global optimum by greedy sorting.

| Consumer | Horizon value in seconds (divide by physical bytes freed or charged) |
|---|---|
| Expert record | `H * additional_hits_per_step * max(0, exposed_miss_s - resident_s)`. Use marginal hits at the current occupancy/visit schedule, not aggregate hit rate. |
| Retained prefix block | `P(reuse_by_H) * max(0, prefill_saved_above_retained_ancestor_s - restore_s)`. Bound by an actual valid checkpoint. |
| Tool-wait state | `P(return_by_H) * min(valid_recompute_s, reload_s)` for the retained copy if it avoids that work. Demote unpinned state if another tier is viable. |
| Sleeping model | `expected_wakes_by_H * (cold_wake_s - resident_wake_s)`. If arrivals are stable at `r` wakes/s, `r * t_H` approximates expected wakes. |
| Low-rank adaptation (LoRA) | `expected_adapter_loads_by_H * exposed_load_s`. Charge the rank-bucketed slot size including alignment, not ideal tensor size. |
| Draft/verify workspace | With `A` accepted tokens/round and comparable outputs, `H * max(0, baseline_s_per_token - full_round_s / A)` minus any new misses not already in round time; compare adjacent widths, not every width to zero. |
| Streamed embeddings/tables | Expected extra row hits times exposed fetch latency. Compute the weakest real reclaimable chunk including pinned rows. |

- Worked arbitration: a 64 MiB expert grant saves 12 ms over 24 steps and a 64 MiB prefix victim loses 4 ms. Bids are `1.79e-10` and `5.96e-11 s/B`; 8 ms remains before migration cost. Retain the prefix if the prefix still has an alias or the victim's actual loss exceeds the predicted 4 ms.
- Worked draft check: 30 steps at 15 ms/token vs 45 ms/round accepting 4 tokens saves `30 * (15 - 45/4) = 112.5 ms`; if displaced experts add 4 ms per token, the proposal actually loses 7.5 ms. Charge that cost only once.
- Compare `gain_s - loss_s` with `map_unmap_s + copy_B / effective_B_per_s + guard_s`. `copy_B` is the actual copy traffic, zero for metadata-only ownership transfer. Include translation invalidation and queue gaps in measured remap cost.
- At 8 GiB/s a 2 MiB copy takes 0.244 ms. With 0.10 ms remap and 0.10 ms margin, a 0.60 ms gain passes; a 0.35 ms gain fails. If input bids are per step, multiply by `H` once, not again after integrating.
- Begin with `H >= 16` steps for optional moves, plus a cooldown and separate pressure watermarks; treat these as tuning seeds. Mandatory safe growth does not wait for an optional bid to overtake it.
- Test equal bids, no donor, different page sizes, stale bids and a short load spike. Keep the existing assignment when gain is equal to cost; pick stable tie-breaks for reproducibility.

### Observed turns, held expert floor and prefix retention

- Track actual turn lengths separately for appended prompt growth (tokens) and decode reuse horizon (steps). Update an exponential moving average plus a high percentile per workload; clamp to remaining capacity and back off to a short default for cold starts.
- Keep absolute live bytes plus the next bounded writes non-negotiable. Estimate only **additional** growth from observed tokens times physical bytes/token; never substitute a half-context estimate.
- At 2 KiB/token, observed growth of 4 Ki tokens needs 8 MiB, versus 128 MiB at half a 128 Ki-token limit. Round both to the real page unit and retain mandatory pages already mapped.
- `serving_heap.rs`/`#389`: wrong `context_limit / 2` priced the ExpertBank on a fictitious long decode horizon and let speculative OS-slack filling take retained prefix slabs; observed-turn valuation **and** unclaimed-only (`take_unclaimed`) speculative growth fixed it.
- Enforce a per-layer/class held expert floor in the broker: below the floor candidates cannot be donors; any expert pinned by current work remains untouchable even above it. Resizeable occupancy excludes these bytes. Expose both floors and fence leases in telemetry.
- Magnitude `ReliefBoundary::{Idle, InFlight}` and `ExpertBank::release_running` release unused/unmapped records mid-chain without waiting on the entire queue (which could deadlock the operation requesting relief). If more bytes are needed than safely yieldable, defer or preempt at a completion boundary.
- Magnitude `#389` reported **22.7× Turn-7 TTFT**. The detailed analysis describes the Turn-3 40K prefix eviction (129.4 s cold re-prefill and out-of-memory crash) and the fixed Turn-7 5.7 s TTFT with 88.6% prefix hits. An upstream summary also quotes 1.53 s → 0.067 s without a matching fixture description; do not merge those absolute timings.
- Rank prefix survivors by marginal saved rows over the deepest retained ancestor, with smoothed reuse. For example, 600 unique rows at 2,000 rows/s save 0.30 s before restore; if reusing by the horizon has 10% probability and restore costs 0.04 s, the bid numerator is 0.026 s.
- Store exact token, model/layout, adapter, rotary-position and media identity in the prefix key; salt by tenant. Use reference counts and copy-on-write for active forks. In-flight peers sharing a prefix need not get duplicate physical backing.
- Plain attention can trim masked trailing positions; sliding-window attention (SWA) rings and recurrent state need a valid checkpoint when a write overwrites history. Do not fork inside recurrent or drafter-coupled state unless the model has an exact restore path there.
- Tool-wait regime: admit protected live state; as waits age, soft-hold only while worth its bid, offload asynchronously to available host/disk, or recompute. Price state plus its draft/indexer sidecars if needed to resume; do not accidentally unpin an active alias.

## 4. Implement packed virtual KV and its lifetime

1. Record each growing slice's payload bytes (codes, scales, alignment, indexing metadata), layout, and producer. Full attention grows by position; cap a short SWA ring by window length. Allocate bounded state separately if it would otherwise be charged every position.
2. Basalt `PooledKv::add_cells`: lay out growing cells side by side for position zero, then one identical stride per position: `offset[i] = sum(align_up(bytes[j],16), j < i)` and `stride = sum(align_up(bytes[i],16))`. The address is `base + p * stride + offset[i]` for position `p`.
3. Round **physical committed span** to the queried VMM granule, not every layer cell. With 64 layers of 16 B each, stride is 1,024 B and a 2 MiB granule covers 2,048 positions for all layers. With a 1,536 B stride it covers 1,365 whole positions; the next position may straddle pages.
4. For 64 separate 2 MiB mappings × 64 active short slots, the minimum is 8 GiB. Packed mapping uses 128 MiB for one granule per slot, a 64× ratio; 40 layers produce 40× in the same model. Separate K/V ranges in 60 layers floor at 240 MiB per slot. The 920 B/token payload reported for a mixed Basalt model is format-specific and not necessarily its aligned stride.
5. `add_fixed(bytes)` uses non-growing arrays for recurrent matrices, convolution rings, draft rings and slot-owned scratch. Activate on first live position; `set_unmapped`/`trim(0)` returns both growing and fixed physical pages only after readers finish. Pool-retained reusable physical handles and global graph overhead are not the slot's idle backing.
6. Reserve all required address spans before pointer capture. Check address and requested map alignment, device access permissions, actual mapped capacity, and overflow in `position * stride`; ensure every byte an issued vector load can touch is mapped.
7. Prefer logical same-dtype attention reset when the kernel never reads discarded cells. Cross-class/dtype reuse can turn old bits into not-a-number (NaN); vLLM `#35219` zeroes those recycled pages. Zero live unmasked state, not the full maximum allocation. A mask that multiplies by zero *after* reading a NaN is insufficient.

```text
grow(slot, next_live, pending, state_kind):
    target = checked_layout_high_water(next_live, pending, state_kind)
    if target > slot.reserved: return refuse_at_safe_boundary
    grants = broker.claim_all_or_none(target - slot.mapped, mandatory=True)
    if not grants: return yield_or_park_at_safe_boundary
    try:
        for array in target.arrays: map_new_pages_and_set_access(array, grants)
        fill_mapped_ranges_requiring_init(target)  # after ALL maps/access
        publish_after_map_and_fill_dependency(slot, target, next_live)
    on_error:
        undo_partial_grants_after_recorded_fences(); keep_old_state_visible()
        return safe_failure

retire(slot, new_live):
    publish_smaller_mapping_epoch_for_new_work(new_live)
    retire_only_unaliased_high_pages_after_last_reader()
    release_backing_not_reserved_addresses()
```

- Implementation state machine: `FREE → CLAIMED → MAPPED → READY → RETIRING → FREE`. Failed maps roll back only the claim, not the prior live mapping. Commit lengths and slot metadata only after ordered dependencies are recorded.
- HIP `5173db096`: on `gfx1201` / ROCm 7.10, zeroing each already-mapped array while other pool arrays were still unmapped caused shader write faults in about half the fixture runs. Map **and set access everywhere in the growth batch first**, then run any zero fills.
- vLLM `ExtensibleKVCache`: reserve virtual space, complete graph setup, then measure framework/graph workspace and commit published blocks. Subtract the unspent portion of `torch_reserve_growth_bytes` and `reserved_headroom_bytes` without double-counting already committed PyTorch bytes; reserve headroom for capture and subsequent allocator growth.
- LiteRT incremental growth: if an engine grows by `g` token rows, round required rows up to a multiple of `g` (within the maximum), preserve valid KV, rebind tensors/mask as needed, and drain old-buffer readers before release. At 512 rows/increment, growth from 512 to 513 needs 1,024 rows, not max context. Measure copy peaks.
- uzu Metal: create private placement-sparse K/V code and scale buffers at maximum virtual span; map only crossed 256 KiB placement pages into those flat pointers using `MTL4CommandQueue::update_buffer_mappings`. CUDA/HIP and Metal page units are not interchangeable.
- `MetalHeaps` best fit chooses the heap with the fewest free pages that can satisfy a request, coalesces adjacent freed ranges and can return whole empty heaps. Order the mapping with `MTLResidencySet` and consumer work, and recycle pages asynchronously via `MTLSharedEvent` after the last signal. Use dense bounded rings when sparse buffers are unsupported or offer no advantage.

## 5. Tiering, lending, and fallbacks

- Strata `KvElastic`: reserve contiguous global KV and sparse indexer virtual spans; donate 2 MiB cold pages from eligible weight slots on growth and give pages back via `shrink_to` on completion. Treat `one visit` before `three visits` as the looped-model tie-break/priority, not a rule overriding current holds.
- Fixture: RTX 5070 **12 GB** Inkling-2-Mini `8.1 → 42.7` tokens/s at 128K, `4.1 → 27.8` at 262K vs host KV, **5.27×–6.78×**. Separate RTX 4060 Ti 16 GB result at 200K: `8.3 → 27.0` tokens/s. Do not generalize to other attention shapes or call the 5070 fixture a 16–24 GB GPU result.
- Basalt `ExpertTier::lend`: spare KV capacity lends hot experts GPU space, reclaimed in 256 MiB lending segments in its policy. This is a loan-policy unit, not the hardware granule. Prompt Loan stores temporary expert copies in idle prefill staging during decode; retain a valid authoritative copy.
- Dynamic vision transformer (ViT) encoding takes fenced loans from prefill/expert space; encode publishes completion and gives pages back. A reserved virtual range or a resident model parameter is not automatically “zero resting” physical scratch.
- If live KV exhausts all eligible donors: cap admission or chunk prefill; at safe boundaries park the newest eligible sequence's exact KV **and** recurrent checkpoint to available pinned RAM and resume parked work oldest-first (Basalt's ordering). If host budget is also unsafe, reject rather than silently dropping state.
- Keep a bounded native Strata VRAM→RAM tail-streaming path separate from VMM growth: fixture uses a 32K-token resident window, allows the path from 64K, and charges roughly 13.7 KB host memory per streamed token. E.g. 32,000 streamed tokens need about 438 MB before staging; use exact layout bytes and measured link bandwidth.
- Never use that Strata tail-streaming path under Windows Subsystem for Linux (WSL). Disable unsupported mapping/async capabilities and retain a tested non-streaming or safe-admission path.
- In the distinct Strata 1M design, keep the 40 local SWA-1024 visits in bounded device rings, place eight global-layer spans across VRAM, bounded mapped host RAM, and aligned 2,048-token NVMe pages. Double-buffer 66–128 MiB staging (fixture); order copies before split-key attention and enforce file alignment. If direct I/O is unsupported, use bounded buffered reads/writes with eviction advice rather than unsafe alignment assumptions.
- Basalt `kv_stream.cu` uses device-resident stamps and second-chance clock to page from pinned RAM; current-epoch pages are pinned, the last arriving thread block fences then enqueues copies, and attention waits on completion. Fixture was `1,152` vs `1,178` tokens/s at 32K and token-identical to all-VRAM KV; no same result promised for other layouts.
- Sparse query-sparse attention can save more expert misses than host KV costs by fetching selected rows; dense grouped-query attention scans history. GTX 1660 Super 28K fixture: sparse `+16.6%`, dense `−55.0%` after increasing expert slots `333 → 2,453`. Measure, never prefer RAM just because it has capacity.
- Intel Arc Pro B70's SYCL backend (a cross-device C++ programming model) regressed about 15% and corrupted output from token 1 in the layer-ahead KV copy fixture (`48db640eb`). Disable that path until it passes correctness; CUDA overlap proof is not portable.

## 6. OS safeguards and regression gates

- Linux UMA: start from `/proc/meminfo` `MemAvailable`, cap by actual cgroup remaining and engine reservations. Account for shared/dirty/locked data and usable huge pages only once. TensorFold `parked_pages.zig` parses per-CPU free-page lists in `/proc/zoneinfo` to find about 1 GiB missed by `MemAvailable` on GB10; treat it as reclaimable credit, never add all parked bytes unconditionally.
- Reserve OS high watermarks plus `min_free_kbytes`, with Magnitude's fixture floor `min(total_RAM/64, 2 GiB)` (`#338/#418`). Linux discrete CUDA sizes its reserve from capacity, not repeatedly from net `cuMemGetInfo` (`#431`).
- Windows WDDM (Windows Display Driver Model): clamp the reported local budget against physical free; stale idle-process budgets otherwise page on submission (`1e5c83d5`). Exclude small secondary Base Address Register (BAR) aperture heaps. Strata's 192 MiB shrink / 512 MiB grow watermarks are fixture settings to remeasure.
- Basalt `WorkingSetLedger` `#2115`: pair `VirtualLock` and working-set limits with exact locked-byte accounting and 512 MiB hysteresis. Unbounded pinning does not make RAM free; before the fix one fixture paged about 212,000 pages/s. Release locks and reduce the floor when checkpoints retire.
- macOS UMA: use `MTLResidencySet` renewal if required (Magnitude used 100 ms against a reported roughly 1 s idle lapse); do not count disk swap as reclaimable resident RAM. Compare cold idle-to-decode faults, not just steady throughput.
- Linux RADV (Mesa's AMD Vulkan driver): watch the Translation Table Maps (TTM) spill to slower system memory. A measured policy started increasing reserve above 75% capacity; a high VRAM-use counter is not proof of locality.
- Basalt parked conversation copies use page-locked slabs with buddy splitting/coalescing. A custom vector allocator `construct()` disabled trivial bulk copy; removing it changed a 112 MiB copied checkpoint from 31 ms to 4.4 ms in one fixture.
- Before promotion, fake pressure and inject failure on each state transition: short grant, partial map, changed access, canceled copy, stale lease, racing rewind and reborrow. The previous length must remain valid, with no dangling aliases or lost physical handles.
- Run solo and concurrent cold/warm turns, repeated short-to-long→shrink→regrow, empty slots, shared-prefix forks, prefill/vision borrowing and idle renewals. Assert page conservation, valid generations, held floors, unchanged graph base addresses, and 0 B **slot-owned** backing after the last fence.
- Check reference attention and deterministic greedy tokens after restoring position-masked and recurrent state, including rejected draft rows. Poison mapped reusable padding with `0xff`; detect load-before-mask contamination and separately test unmapped ranges with bounds instrumentation. Gate quantized state against long-document loss, retrieval and task quality.
- Compare fixed vs elastic pools in an alternating baseline/candidate/candidate/baseline run; report median and 99th-percentile TTFT, decode time, hits, exposed migration seconds, mapped/locked bytes and faults. Start with a <1% time-in-remap target and tune by hardware.
- Keep negative receipts: no pressure means little expected gain; poor locality, long dense host scans, an expensive remap, frequent shrink/grow, or a stale horizon can outweigh more hits. Roll back the optional policy while keeping admission and lifetime invariants.

## 7. Bring-up fixtures for the broker and allocator

### A. Deterministic broker transaction

Start with a simulator using page ownership and synthetic fences, then replace its backend with the real device primitives. Fix the operation order before adding adaptive valuation.

| Transition | Required precondition | Publish / verify |
|---|---|---|
| Quote | Snapshot capacities, aliases, protected expert floor and pool generation | Pure computation; no reservation or deletion yet. |
| Claim free units | Satisfy budget and allocation compatibility (store, access, size, alignment) | Reserve all claims or none; keep unclaimed headroom outside optional churn. |
| Mark victim retiring | All final readers can be identified; incoming claim is still valid | Stop issuing new victim leases; a stale quote must retry against current ownership. |
| Detach completed victim | No aliases that retain the chunk; final-use event has passed | Remove stale lookup before release; key metadata by generation to avoid an old completion affecting the new owner. |
| Assign / populate | Compatible backing, permissions, and source state still valid | Move only live bytes that require migration; do not manufacture a copy when ownership metadata alone suffices. |
| Complete growth | Page initialization/mappings ordered before all dependent compute | Publish one versioned mapping/length; restore cleanly on any partial allocation or map failure. |
| Return | Consumers see the retire boundary, and final fence passed | Reconcile physical counts with backend; verify other slots' addresses and contents are unchanged. |

- Test budget and reclaimability independently: 10 free virtual pages with zero reclaimable physical pages cannot admit growth. Likewise, eight free physical pages of the wrong allocation type are not an eight-page grant.
- Test incompatible handles before waiting: a host-visible handle with different access/alignment or a slab from another memory store cannot substitute for a device-local backing chunk.
- Example: six free compatible 2 MiB pages plus four referenced victim pages cannot satisfy eight new pages. Admit the smaller bounded step or yield; do not stage a half-built slot to make the accounting pass.
- Price the floor before a shadow quote: if a 5-slot layer has four eligible candidates but its protected floor is four slots, at most **one** grant can move even if the candidates appear cheaper than another pool's victim.
- A lender can offer idle *budget* without offering the exact same physical handle. Track whether reuse is a metadata move, remap, or a migrate-and-free transition; validate its real cost.
- Journal per event: timestamp, sequence, physical store, grant ID/generation, old/new owner, released bytes, migrated bytes, reasons, bid horizon, exposed wait and held/fenced status.
- Admit provisionally while other operations run by subtracting already claimed bytes before issuing a quote. Avoid check-then-act races when two simultaneous prefill chunks cross a boundary.
- A completed live-prefix copy does not make the destination authoritative until metadata publication. A failed transfer must keep the original checkpoint readable or mark the entry absent and recover by exact replay.
- If pool compaction is needed to return a whole OS block, select only proven movable ranges, reserve peak destination bytes, and never compact against the same floor you are protecting.

### B. Layout, resume, and porting fixtures

- Byte layout fixture: growing slices of 13, 30 and 17 B align to 16, 32 and 32 B. Offsets are 0, 16, 48; stride is 80 B. Position `p=3`, slice `i=2` addresses `base+288`, not a per-tensor base.
- Granule-edge fixture with `stride=80`: 26,214 positions fit in 2 MiB with 32 B remaining. Position 26,214 straddles the boundary; charge and map two pages before writing that position.
- Construct a layout with separate fixed state and heterogeneous global/SWA slices. Test first live token, last token in a page, first crossing, a wrapped local ring, and two-step rollback.
- Use an explicit verified dense fallback if the attention kernel cannot consume strided cells efficiently. Confirm cell alignment, vector loads, coalescing, and measured bandwidth before trading bytes for worse access locality.
- For graph capture with uncommitted ranges, record kernels against stable addresses but never execute warmup or graph replay over unmapped bytes; map minimal valid warmup backing or use a capture path that does not launch them.
- For Tier-2 direct reads, test a last partial record, short read, canceled copy and wrong layout header. Reject invalid payload before a GPU consumer sees it; never pad a valid short read with guessed KV.
- Reconstruct eviction/resume metadata with layout/dtype, context positions, recurrent checkpoint, and model/adapter identity. Resuming weights under a different model or hash domain is not exact KV reuse.
- Test template edits with position changes: find the real common rendered-token prefix and load only a valid checkpoint. Preserve separate semantic boundaries for immutable prompt root, media, and turn history (Basalt's `root_at`, `media_prefix_at`/`media_at`, `turn_at`).
- For append-only cached turns, test a reused prompt above a tool-wait eviction and one invalidated by retained or stripped reasoning text. Restore at the valid boundary and replay the visible suffix at its actual positions.
- For SGLang-style heterogeneous state, estimate replay time as a function of distance and kernel/state class rather than a universal bytes/token constant. Some measured hybrid replay has quadratic gap cost; fit it only for the path that incurs it.
- Test TP (tensor parallelism) ranks with the same logical allocation/refcounts. A per-rank event query is not a collective agreement on ownership; either make choices deterministically or coordinate explicitly, then wait on device fences locally.
- In testing pinning and pressure, include external allocation bursts and slow host workers. One process's stable throughput is not a guarantee of OS safety for shared devices.

### C. Suggested activation order

1. Ship the byte ledger and hard admission without lending; compare predictions against physically committed bytes at each phase.
2. Introduce incremental backing and private idle-slot release; hold model arithmetic, layer placement and graph shape constant.
3. Add one class of donation with static measured bids and floor protection. Observe fault and migration counters at short, medium and long context before enabling learned forecasts.
4. Add observed-turn bids, unclaimed-only speculation and asynchronous lending once invariant traces are stable. Test behavior when the forecast lags an abrupt workload change.
5. Add host/disk fallback behind capability and bandwidth gates. Re-run exactness and tail latency with the fallback forced, then leave it off where its break-even and safety are not demonstrated.

### D. Counterexamples to include in a capacity replay

| Replay variation | Expected behavior when the implementation is correct |
|---|---|
| Large reserved context, tiny first turn | Exact live mapping fits; observed forecast uses unclaimed units and caches keep surplus capacity. |
| Long turn arriving after many short turns | Hard admission prices the true next-step bytes even if the learned horizon is too small. Shrink the warm bank without crossing its held floor. |
| Reclaim with all cost-optimal victims in flight | Broker skips protected records, tries feasible alternatives, then yields or refuses without waiting on its own producing queue. |
| Bursty growth and shrink around one page | Mandatory work may cross the boundary, but speculative rewarming stays out until pressure clears and projected gain beats hysteresis. |
| Distinct tenants with identical token IDs | No shared prefix or parked disk checkpoint crosses the declared cache identity domain. |
| CPU pinning that raises throughput while OS swap rises | Failed capacity replay, not an accepted optimization. Reduce locked hours/bytes and retest with another active process. |
| Short-context dense attention fits while a much longer prompt does not | Avoid host tail reads on the successful short case; measure additional bytes and stalls before supporting the long case. |

- Record whether each policy fired because of mandatory growth, optional bidding, or OS pressure. These are separate causes; a decoding improvement under one does not validate the others.
- In the registry of fixtures retain per-store page-size queries and allocator-API versions so a driver change reruns capability, permission and last-use tests.
