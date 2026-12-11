---
name: memory-arbitration-elastic-kv-and-expert-tiering
description: Arbitrate physical VRAM/UMA dynamically across MoE expert caches, growing KV caches, prefix caches, and speculative scratch via marginal s/B shadow pricing, side-by-side PooledKv VMM cells, and 2 MiB cold-expert page donation.
surprise_score: 8.1
surprise_tier: 3
effectiveness_score: 8.8
effectiveness_tier: 4
---

# Dynamic Memory Arbitration, Elastic KV & Expert Tiering

## When to Use
### Mental Model (First Principles)

The key/value (KV) cache stores attention history, while a mixture-of-experts (MoE) cache keeps frequently reused weight blocks near the processor. A virtual address can stay fixed without occupying physical memory until a page is mapped behind it. A fixed memory fraction or static layer placement can waste gigabytes at short context, then force slow fetches or run out of memory at long context. Live KV and work already submitted to the device are obligations; only bytes no running work needs can change owners. Compare mapped bytes, expert miss traffic, page faults and remap time against time to first token (TTFT) and time per generated token to see which allocation is hurting.

- Use when video random-access memory (VRAM) or unified memory architecture (UMA, shared physical memory) must fit active KV, expert weights, prefix reuse or workspace for drafting and verifying proposed tokens.
- Diagnose before redesigning: committed KV near capacity at short context means over-reservation; tiny occupied slots with many physical pages mean fragmentation; sawtooth page transfers and a late-turn TTFT cliff mean eviction churn.
- Open the [implementation matrix](references/elastic-vmm-and-shadow-pricing-matrix.md) for allocator layouts, state-machine rules, operating-system limits and fixture details.

## Quantitative Crossovers & Equations

**Budget.** `C` is safe physical capacity (bytes) after operating-system (OS) and framework headroom. `F` is fixed and protected bytes, including held experts and active state. For elastic pool `i` let `x_i` be its extra physical bytes; require `F + sum(x_i) <= C`. One mebibyte (MiB) is `2^20` bytes; one gibibyte (GiB) is `2^30` bytes. A fixed 12 GiB KV partition on a 24 GiB device strands 10 GiB if live KV needs 2 GiB and is still 2 GiB too small if live KV reaches 14 GiB.

**Marginal value / shadow price.** Estimate `mu_i = -d(T_H)/d(x_i)` in seconds saved per byte over a common horizon `H` (decode steps); `T_H` is expected latency over that horizon (seconds).

- Expert: `mu = H * marginal_hits_per_step * miss_penalty_s / slot_bytes`. Measure added hits per step, including repeated layer visits, and use the *exposed* storage/host latency minus the resident latency.
- Prefix: `mu = reuse_probability_by_H * (prefill_s - restore_s) / retained_bytes`. Count only work above the deepest surviving prefix, not overlapping ancestors twice.
- Tool-wait state: expected return probability times the exposed cost avoided (the cheaper of reload and valid recomputation), divided by retained bytes. Sleep/wake and low-rank adaptation (LoRA) use expected activations over the **same** horizon times wake/load seconds, divided by resident bytes. Draft scratch bids on measured end-to-end net savings from additional accepted tokens, not raw verify throughput.

Karush–Kuhn–Tucker (KKT) conditions say smooth pools with diminishing returns and interior allocations have equal marginal `mu_i = lambda` at a tight budget (`lambda` in seconds/byte); at lower and upper bounds bids may differ. With integer pages use the next admissible gain and last reclaimable loss, not an exact continuous solver. Example: two 64 MiB slabs save 12 ms for the next expert slab and 4 ms for the weakest held prefix slab. Their bids are `1.79e-10` and `5.96e-11 s/B`; that transfer saves 8 ms before costs and stops being attractive once the bids meet or the floor binds.

**Hysteresis.** Transfer one eligible granule of `D` bytes only when `(mu_in - mu_out) * D > map_unmap_s + bytes_actually_copied / BW + guard_s`. `BW` is measured effective transfer bandwidth in bytes/second and `guard_s` is a safety margin in seconds. If bids are per step, multiply their difference by `H` **once**; start by testing horizons of 16 or more steps, not a universal setting. Moving 2 MiB at 8 GiB/s costs 0.244 ms plus mapping; with 0.10 ms map time and 0.10 ms margin, a 0.60 ms horizon gain passes but a 0.35 ms gain fails. Same-pool ownership transfer without copying has no transfer term.

**Turn demand.** Reserve mandatory bytes through the current step including its accepted and in-flight writes. Size optional forecast from observed turn growth and price expert reuse against observed *remaining decode steps*, never `context_limit / 2`. At 2 KiB/token, a 128 Ki-token maximum implies 128 MiB at half the limit, versus 8 MiB for a 4 Ki-token observed turn (`Ki` = 1,024). This is an example of growth bytes, not a cap on already-live history; opportunistic growth takes only unclaimed memory.

**Packing.** `stride = sum(align_up(cell_bytes[i], 16))` includes the real bytes and padding of every growing layer slice; position `p` of slice `i` is `base + p * stride + offset[i]` (all addresses and offsets in bytes). With 64 layers and one 16 B cell per layer, a 2 MiB granule backs 2,048 all-layer positions; a per-layer map spends at least 128 MiB for the first positions. If 60 layers use separate K and V spans, their minimum is 240 MiB. Query actual device granularity; 16 B is alignment, not a universal payload size.

## Step-by-Step Optimization Recipe

1. **Build a byte ledger before changing allocation.** Charge mapped physical bytes (not unbacked address space), immutable weights, driver and graph scratch, framework allocator high-water, pinned host staging, metadata, sharing references and in-flight work. Track capacity, map/unmap and exposed transfer time separately for each tier. On Linux UMA count reclaimable per-processor parked pages only after watermark and cgroup (control-group) checks; TensorFold recovered about 1 GiB in one fixture.
2. **Reserve virtual addresses early; commit by demand.** Virtual memory management (VMM) reserves stable spans before graph capture (`cuMemAddressReserve`, `hipMemAddressReserve`). Map and set access before publication; on AMD's Heterogeneous-computing Interface for Portability (HIP), map **all arrays** in a growth operation before zeroing **any**. vLLM `ExtensibleKVCache` charges `torch_reserve_growth_bytes` and `reserved_headroom_bytes` against PyTorch's caching allocator after graph setup. LiteRT's `kv_increment_size` grows compiled-model KV in bounded increments; do not assume it guarantees address stability.
3. **Map a slot, not a page per tensor.** Use Basalt `PooledKv::add_cells` for growing cells and lazy `add_fixed` for recurrent state, bounded rings or slot-owned scratch. Retire on the last-use fence, then `set_unmapped`/`trim(0)`; zero idle backing means slot-owned pages, not zero process footprint. uzu uses 256 KiB Metal 4 placement-sparse pages, a best-fit heap and asynchronous event retirement.
4. **Protect floors, then lend.** Preserve `serving_heap.rs`'s held-expert floor: exclude held/in-flight slots even when their bid is low. Give active KV first claim on safe free pages, then fence and reclaim the weakest eligible whole grant. Strata `KvElastic` gives up cold one-visit experts before three-visit core experts in its looped model. Return pages on shrink; do not preempt a live prefix to fill speculative capacity. Basalt's Prompt Loan lends idle prefill staging to experts; dynamic vision transformers (ViTs) borrow pages only for encode and return them at completion.
5. **Gracefully exhaust the broker.** Reduce pending admission, split a prefill into bounded chunks or park a checkpoint before risking out-of-memory (OOM). If native Strata tail streaming is supported, start from its 32K-token resident window and bounded random-access memory (RAM) tail (fixture enabled from 64K); never enable that path in Windows Subsystem for Linux (WSL). Price dense history scans separately from sparse gathers. Watch the operating-system pressure floor and use separate grow/shrink watermarks.

### Naive (Slow/Broken)

```text
expert_bytes = floor(capacity * fixed_fraction)
allocate_per_layer_kv(max_context / 2)
on_growth: evict_lowest_hit_expert_even_if_held(); update_context_length()
```

### Optimized (Fast/Exact)

```text
serve(next_step):
    need = rounded_bytes_for_live_and_pending_writes(next_step)
    grant = claim_free_or_fenced_reclaimable(need, excluding=held_floors)
    if not grant.complete: return safe_yield_or_admission_failure()
    map_every_array_and_set_access(grant)
    initialize_required_state_then_publish_length(next_step)
    # Optional growth cannot displace a protected page or consume OS reserve.
    lend_if_gain_beats_cost(common_horizon_bids(), measured_copy_and_remap_cost())
on_trim: retire_unneeded_pages_after_last_reader_then_return_to_pool()
```

## Cross-Engine Evidence

| Runtime / anchor | Mechanism and scope of evidence |
|---|---|
| Magnitude `serving_heap.rs`, `#389` / `60f03512` | 64 MiB ledger slabs, unclaimed-only speculative growth and observed-turn expert valuation; reported **22.7×** Turn-7 TTFT, not a single-turn throughput multiplier. |
| Basalt `PooledKv`, `#2115` | Side-by-side 16 B aligned cells avoid **40–64×** small-slot granule waste in reported layouts; `add_fixed` supports 0 B idle slot backing. Windows pinning ledger uses 512 MiB hysteresis. |
| Strata `KvElastic`, `5173db096` | 2 MiB expert-to-KV donation vs host KV: RTX 5070 12 GB, `8.1 → 42.7` tokens/s at 128K, `4.1 → 27.8` at 262K (**5.27–6.78×**). Separate HIP map-before-zero fix. |
| vLLM `#56492`; LiteRT `kv_increment_size`; uzu Metal 4 | Stable virtual address and late physical commit; incremental compiled-model buffers; placement-sparse private buffers, respectively. Do not equate the three implementations. |
| TensorFold `parked_pages.zig`; SGLang `HiRadixCache` | Linux UMA per-processor free-page credit (about 1 GiB on GB10); tiered prefix retention values expensive hybrid checkpoint replay. |

## Anti-Patterns & Reverted Traps

- Stable pointers do not make out-of-range loads safe. Mask before the load, count speculative writes, and never zero an unmapped tail; explicit zero fills reset required recurrent state.
- Do not cost every virtual byte as resident or every map as a copy. Do not use half the context limit for pricing or double-charge allocator reservations against an already-net free-byte reading.
- Do not reclaim pages referenced by an active graph, lookup result, or prefix with live aliases. Waiting for the entire queue mid-chain can deadlock; release provably unused records, or yield at a safe boundary.
- Do not move one granule back and forth on single-step ties, count swap as RAM, or page dense history over a slow link before measuring exposed transfers.

## Verification Contract

1. **Safety:** Assert physical conservation and no below-floor donor after every transition. Inject allocation failures before and after mapping, hold expert and prefix leases across reclamation, and verify deterministic recovery without a global queue wait.
2. **Address and idle:** Run `1K → 128K → 0 → regrow` with supported captured graphs; check unchanged base addresses, zero backing for retired private slot pages after fence and zero recaptures *from backing changes alone*. Record expected shape-driven recaptures separately.
3. **Correctness:** Compare clean vs grown/reused cache logits and greedy sequence; cover window wrap, prefix sharing, recurrent reset, rejected verify rows and shrink while readers are queued. Poison accessible padding with `0xff` (not the unmapped range) and verify no not-a-number (NaN) propagation. For quantized layouts also gate long-context distribution and task accuracy.
4. **Performance:** Replay short turns, cache hits, mixed concurrency, idle then burst and one 128K turn against fixed pools. Report median/99th-percentile TTFT, decode tokens/s, bytes by tier, remap time, hits and faults. Start with a <1% remap-overhead target; only promote where total workload latency improves without paging or quality regression.
