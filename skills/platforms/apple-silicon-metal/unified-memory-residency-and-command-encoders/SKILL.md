---
name: unified-memory-residency-and-command-encoders
description: Prevent 56x macOS Metal residency thrashing via <=32 sharded MTLResidencySets + default-on idle keepalive, pack varlen ragged batches (3.02x), reorder 64-node byte-range hazards, route bimodal ANE vs GPU ViT, and scale TB5 RDMA (jaccl) MoE/dense clusters.
surprise_score: 9.2
surprise_tier: 4
effectiveness_score: 8.4
effectiveness_tier: 4
---

# Apple unified memory, Metal encoders, and Mac-to-Mac placement

## When to Use

### Mental Model (First Principles)

Apple unified memory is one physical pool for the central processing unit (CPU) and graphics processing unit (GPU), and a Metal buffer in `StorageModeShared` exposes those bytes to both.
XNU, the Apple operating-system kernel, keeps some pages wired (not reclaimable) while ordinary active or compressed pages can be reclaimed under pressure.
Metal's `recommendedMaxWorkingSetSize` gives an advisory budget, and an `MTLResidencySet` lets the engine ask for a group of allocations to stay accessible, not demand unlimited wiring.
Tracked resources let Metal enforce ordering for you; untracked resources can cost less to encode, but the engine must add barriers whenever queued operations overlap the same bytes and at least one writes.
Thunderbolt 5 (TB5) remote direct memory access (RDMA) moves registered bytes between Macs, but each exchange has a fixed time cost that can dominate a tiny token step.

Use when a large model stalls after seconds of idle time; an encoder serializes independent work; padded batches waste compute; or access to the Apple Neural Engine (ANE) or a second Mac might overlap GPU work.
Record first-token latency (TTFT), pause lengths, physical/wired bytes, and exact traffic direction.
See the [residency, encoder, and TB5 cookbook](references/metal-residency-encoder-and-tb5-matrix.md).

## Quantitative Crossovers & Equations

- **Residency:** start capped first-fit placement into at most 32 `MTLResidencySet`s, aiming for `max(64 MiB, 0.05 * recommendedMaxWorkingSetSize)` each. At 128 GiB recommended, the target is 6.4 GiB; the targets do not multiply into a new global budget. Exclude externally owned, file-mapped (`mmap`) and `bytesNoCopy` buffers; reject allocations exceeding wired budget.
- **Idle renewal:** default on in the at-risk regime (start at model bytes over half of physical memory), with pressure/teardown rules. Magnitude `d21dd16` renewed at 100 ms; llama.cpp used a 5 ms `requestResidency` heartbeat for 180 s plus a 1-byte teardown blit; MLX had refresh disabled by default.
- **Command buffering:** split conservatively near 450,000 accumulated descriptor bindings versus the cited 500,000 limit. Count true bindings, not kernels. Overlap unordered disjoint work, not read-after-write (RAW), write-after-read (WAR), or write-after-write (WAW) ranges.
- **Neural Engine:** for patch count $L$, width $d$, and $H$ attention heads, a rough unfused ANE footprint is $8Ld+2HL^2$ bytes. At $L=1205,d=1024,H=16$ it is about 54 MiB: capacity alone does not predict the measured latency crossover. The phone and Mac implementations are different regimes.
- **Parallel Macs:** tensor parallelism (TP) splits tensor math and pays an AllReduce at each dependency; pipeline parallelism (PP) splits layers temporally. If $\beta$ is measured link bandwidth, $b$ bytes per effective collective, $A$ the number of collectives, and $N$ ranks, a first model is $\alpha^* = T_\mathrm{single}(1-1/N)/A - b/\beta$; use measured collective costs, not single-hop raw latency. Receipts cite about 25 µs for sparse mixture-of-experts (MoE), 547 µs for a large dense case.

## Step-by-Step Optimization Recipe

1. **Budget the whole host.** Use XNU wire count plus GPU bytes and pressure state; storage swap availability is not reclaimable memory. Magnitude `#383` excludes Apple File System (APFS) `vm.swapusage.xsu_avail` from headroom; one receipt is 17.3→29.4 tokens/s (~1.70×). Maintain a host-wide broker across runtime processes.
2. **Separate residency classes.** Keep first-fit shards for engine-owned hot weights, activations and dynamic allocations. On the qualified Metal 4 path reserve sparse virtual key/value (KV) buffers and back them from `MTLHeapType::Placement` using device-supported pages (256 KiB in uzu's path). Release backing only after an event completes.
3. **Keep hot residency alive by default.** Enable a bounded renewal worker for vulnerable active models; budget the wake cost. Stop or release under actual pressure or unload, and synchronize all affected queues before shrinking wired limits or releasing sets; restore earlier limits in a scoped cleanup.
4. **Make resource dependencies explicit.** With `MTL4ComputeCommandEncoder`, register normalized half-open address ranges (`RangeSet<u64>` in uzu), issue dispatch-stage barriers on overlap, and reorder only within a legal dependence graph. llama.cpp examines up to 64 nodes; MLX batches near 20/40/50 operations on qualifying tiers, reuses `BufferCache`, and uses a fast atomic `fence_wait` kernel (`#4689`) where appropriate.
5. **Pack ragged tokens instead of padding.** Cumulative sequence lengths (`cu_seqlens`), block tables and per-request position metadata preserve causal attention with unequal request lengths. vLLM Metal: 10.99→3.64 s on eight ragged requests.
6. **Avoid scheduler migration on short completions.** On tested 64-bit Arm (ARM64), `LDAXR` is an acquire exclusive load; `WFE` waits for an event; `CLREX` clears the exclusive monitor. Store completion with release and signal with `__sev()` (send event) in `addCompletedHandler`. Use predicate loops and bounded fallback, not an unconditional spin. The 15–25% decode loss avoided was on iPhone 15 Pro.
7. **Place vision by experiment.** Vision Transformer (ViT) encoding on A18 Pro: ANE 61.8 ms versus GPU 487.8 ms (~8×). On tested Max/Ultra Mac geometry, compare `[75,1205)` patches or concurrent ANE vision and GPU decode; keep ANE floating-point 16-bit (FP16) weights plus model under ~70% of physical memory. Don't column-split dense multilayer perceptrons (MLPs) onto ANE by default.
8. **Qualify TB5 ranks.** `jaccl` uses InfiniBand-style verbs (`ibverbs`) and Unreliable Connected queue pairs (UC QPs), registered staging and mesh/ring schedules. Keep a distinct communication stream and bounded poller priority. Use reverse-rank chunked PP where TP's per-collective latency dominates.

### Naive (Slow/Broken) vs. Optimized (Fast/Safe)

```text
Naive:
  make_one_residency_set(every_buffer_including_mmap)
  dispatch_untracked(node)

Optimized:
  first_fit_eligible_engine_owned_buffers(global_wired_budget)
  renew_hot_sets_while_active_and_pressure_allows()
  ranges = normalize_storage_intervals(node.views)
  if dependencies_conflict(ranges): encode_barrier_then_clear_prior_ranges()
  record_ranges_and_dispatch(node, ranges)
```

The range tracker must distinguish same-storage views from unrelated resources; across queues use events/fences that cover the lifetime.
For CPU or RDMA access, choose system-coherent ordering where supported; a device-scoped atomic is not a host visibility guarantee.
Prove that a planned alias can be reused before making it available to the allocator.

For example, a write to bytes `[0,64)` doesn't block a reader of `[64,128)`, but it must finish before a reader of `[32,96)`.
If two views alias the same physical allocation, normalize them to the same storage coordinate system before comparing spans.
An order enforced by one compute encoder doesn't retire work on a second queue; have that queue wait on a shared event.
Fall back to tracked resources or a conservative whole-resource barrier when reliable byte intervals aren't available.
Measure encoding time and GPU idle gaps separately to identify which layer actually improved.

## Cross-Engine Evidence

| Receipt | What it shows |
|---|---|
| MLX `#4211/#4883`; Magnitude `#318`, `d21dd16` | `0.39→21.96` tokens/s (56.3×) sharding recovery; no-copy exclusion; 100 ms renewal fixes 78.9% paused decode on the display-on incident. |
| TensorFold idle keepalive; llama.cpp `ggml-metal-device.m` | Roughly 15× post-idle TTFT on M3 Ultra (1.95–2.61→0.13–0.15 s); bounded heartbeat and dummy blit. |
| uzu `sparse.rs`, `heaps.rs`, `RangeSet`; MLX `#4689`; LiteRT-LM `39889f6f` | Sparse heap and interval hazards, GPU wait improvement, and A17 Pro short waits. |
| vLLM Metal `7c93bc0`; TensorFold ANE; MLX `jaccl`/`mlx-lm pipeline.py` | 3.02× ragged batch; M1 Ultra MLP split lost ~75% TTFT and flipped FP16 tokens; 1.8× 64K PP TTFT improvement, not batch-1 decode speed. |

## Anti-Patterns & Reverted Traps

- Don't count inactive swap disk as free physical memory or have each process independently claim the full GPU budget.
- Don't put a caller-owned mapping in a shard; `bytesNoCopy` is a storage relationship, not consent to wire the entire file.
- Don't treat no buffer-object identity conflict as no hazard: inspect underlying byte spans, asynchronous transfers and resource lifetime.
- Don't transport sparse MoE TP over a ~250 µs software network if the measured break-even is ~25 µs; choose PP or a measured low-latency fabric.
- Don't interpret the phone ANE win as a blanket Mac improvement; measure overlap and cold/warm component load separately.

## Verification Contract

1. Reproduce display-on idle, contention from a second engine, and pressured teardown; measure TTFT and page-in deltas against a matched idle baseline.
2. Verify no file-backed allocation in residency tracking, no sparse access before mapping or after release, and no borrowed scratch crossing a queue lifetime.
3. Compare tracked/untracked output under random interval aliasing, ragged empty requests and repeated resource reuse. Exercise descriptor-limit splitting and error exits.
4. Benchmark ANE/GPU separately and overlapped, and TB5 collective latency and application speed across ranks and lengths. Check parity, tail latency, and lost decode tokens.
