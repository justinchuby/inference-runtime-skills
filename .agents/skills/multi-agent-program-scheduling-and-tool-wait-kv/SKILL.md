---
name: multi-agent-program-scheduling-and-tool-wait-kv
description: Schedule multi-turn agent DAGs, price tool-wait KV hold vs async host/NVMe offload, accelerate sub-agent fan-out via CoW + Cascade Attention + mid-prompt selective recompute, bound grammar caches, and enforce salted tenant isolation.
surprise_score: 8.0
surprise_tier: 3
effectiveness_score: 7.8
effectiveness_tier: 3
---

# Multi-Agent Program Scheduling & Tool-Wait KV Lifecycle

## When to Use

### Mental Model (First Principles)

An agent workflow is a directed acyclic graph (DAG): calls depend on earlier calls, and independent branches can run while a slow tool is waiting.
The model's key/value (KV) cache stores attention history so each new token can read the prior conversation without replaying it.
An idle call may still occupy 2 GiB (gibibytes) of graphics processing unit (GPU) memory; pausing ten such calls can crowd out work that is ready to run.
Copying those 2 GiB to host memory can take about 40 milliseconds each way on a fast link, while rebuilding a long conversation can take seconds.
Look here if tool-heavy traces show many paused bytes, repeated prompt work, and rising time to first token (TTFT), even when individual model kernels have not slowed down.

Distinguish workflow completion time from call latency; the **critical path** is the longest dependency chain to completion, not the queue of shortest individual model calls.
In the `B16–B24` failure cases, fair interleaving without offload drove a reported 14× goodput collapse (goodput counts completed workflows, not repeated tokens).
Cold-prefix starvation, duplicate prefills at fan-out, and host memory growing with each output schema are separate diagnoses.
Use the [scheduler playbook](references/tool-wait-and-program-scheduling-matrix.md) and [fan-out and isolation playbook](references/fanout-cascade-and-tenant-isolation.md) for layouts, pseudocode, and gate fixtures.

## Quantitative Crossovers & Equations

**Law 1 — Price a paused context.** Let $L$ be context length in tokens, $b$ bytes per token over all layers, $B=Lb$ payload bytes, $R_{\mathrm{pf}}$ prefill (prompt-processing) throughput in tokens/s, and $\mathrm{BW}$ effective host-link bandwidth in bytes/s.
The round-trip offload versus replay ratio is $\rho=(2B/\mathrm{BW})/(L/R_{\mathrm{pf}})=2bR_{\mathrm{pf}}/\mathrm{BW}$; if already backed up, the read-only ratio is half.
At 32,000 tokens, 64,000 bytes/token, 8,000 tokens/s and 50 GB/s (decimal gigabytes/s), replay is 4 s; transfer of 2.048 GB each way takes 81.92 ms total ($\rho=0.02048$).
Under pressure, a wall-time heuristic is $T^*=2B/\mathrm{BW}+w/(\mu\,\mathrm{BW})$, where $w$ is queued interfering bytes and $0<\mu\le1$ the effective link fraction for those bytes.
With $w=0.5$ GB and $\mu=0.5$, the heuristic is 101.92 ms; if advance notice covers the 40.96 ms restore and its interference, use 81.92 ms instead.
For economic decisions, compare transfer cost with occupancy rent over estimated tool wait $T$; the reference distinguishes per-allocation rent from per-byte rent.

Soft-Hold keeps lookups after unpinning. Its survival estimate is $P_{\mathrm{surv}}(T)\approx\exp(-Tr_{\mathrm{alloc}}/C_{\mathrm{ahead}})$, with allocation rate $r_{\mathrm{alloc}}$ in bytes/s and $C_{\mathrm{ahead}}$ evictable bytes ahead of the entry.
After 4 s at 0.5 GB/s with 4 GB ahead, survival is about 0.61: stage the dirty tail rather than counting on a hit.
For hybrid recurrent state (an updated summary that cannot be truncated), checkpoint spacing is $\Delta^*=\sqrt{2LS_{\mathrm{rec}}T_{\mathrm{hold}}\lambda R_{\mathrm{pf}}/P_{\mathrm{div}}}$ tokens.
Here $S_{\mathrm{rec}}$ is bytes per snapshot, $T_{\mathrm{hold}}$ seconds retained, $\lambda$ compute seconds charged per byte-second, and $P_{\mathrm{div}}$ the chance of interior divergence.
With $L=32{,}768$, $S_{\mathrm{rec}}=8$ MiB, $T_{\mathrm{hold}}=5$ s, $\lambda=10^{-12}$, $R_{\mathrm{pf}}=8{,}000$, and $P_{\mathrm{div}}=0.25$, $\Delta^*\approx297$ tokens. Round only to legal checkpoint boundaries.

**Law 2 — Stabilize before interleaving.** Require $\rho_{\mathrm{eff}}=\rho_0(1+m\kappa)<1$: $\rho_0$ is utilization without misses, $m$ is miss probability, $\kappa$ is miss cost divided by ordinary turn cost.
At $\rho_0=0.8$, $m=0.5$, $\kappa=1$, demand is 1.20× capacity; replacing replay with a host restore that makes $\kappa=0.05$ reduces it to 0.82.

**Law 3 — Schedule the program.** Program-Level Attained Service (PLAS) charges used GPU time to the workflow; ATLAS-style service charges the longest already-served dependency path.
If two parents have 120 and 300 ms of path service and a child has used 50 ms, the child's path charge is 350 ms, not 470 ms.
Use a multilevel feedback queue (MLFQ) of service quanta, hard aging at 20–30 s, and longest-prefix match (LPM) only among the oldest $W=64$ eligible ties.
Stamp monotone admission order `t0`; under pressure swap newest out, then restore oldest before new admissions.

**Law 4 — Cap chunks by decode latency.** Time per output token (TPOT) is the interval between emitted tokens; set its service-level objective (SLO) to $T_{\mathrm{SLO}}$ seconds.
For decode traffic $B_{\mathrm{dec}}$ bytes, device memory bandwidth $\mathrm{BW}_{\mathrm{mem}}$ bytes/s, sustained $F$ floating-point operations/s, and $P_{\mathrm{active}}$ active parameter count, use
$C^*=\lfloor F(T_{\mathrm{SLO}}-B_{\mathrm{dec}}/\mathrm{BW}_{\mathrm{mem}})/(2P_{\mathrm{active}})\rfloor$ tokens, then clamp and round down to a legal grid.
For a 12 ms target, 4 ms decode floor, 800 trillion operations/s and 10 billion active parameters, $C^*=320$ tokens; a 256-token grid admits 256.
Basalt's `BYIELD` rule yields at an actual checkpoint if $2L_{\mathrm{short}}\le L_{\mathrm{long}}$ (remaining prompt lengths in tokens); 128 versus 512 qualifies.

**Law 5 — Share reads as well as storage.** Copy-on-write (CoW) shares immutable pages until a branch writes. For $K$ branches, prefix length $P$ tokens, $b$ all-layer bytes/token and extra all-layer merge time $t_{\mathrm{merge}}$ seconds, use
$P^*=t_{\mathrm{merge}}\,\mathrm{BW}_{\mathrm{mem}}/((K-1)b)$ for $K\ge2$.
With 40 layers, 2 microseconds overhead per layer, 1 TB/s (terabyte/s) and $b=100{,}000$ bytes/token, four branches cross over at about 267 prefix tokens. Use measured effective bandwidth and round the dispatch threshold up.
`merge_states` uses stable log-sum-exp to combine separately normalized prefix and suffix outputs; it does not average them.

## Step-by-Step Optimization Recipe

### Naive (Slow/Broken)

```text
on_tool_wait(req): keep_pinned_forever(req.pages)
pick_next(): return globally_longest_cached_prefix(ready)
fork(req): return duplicate_all_pages(req)
```

### Optimized (Fast/Exact)

```text
on_tool_wait(req):
    endpoint = committed_hybrid_checkpoint(req)
    if fits_headroom_and_short_wait(req): return hold(endpoint)
    if transfer_beats_replay(endpoint):
        begin_copy_with_read_lease(endpoint, dirty_tail_only=True)
    drop_active_pin(endpoint)  # copy lease survives until publish or failure
    return soft_hold_hash(endpoint)

pick_next():
    if oldest_swapped_fits(): return restore_oldest_swapped()
    if aged_ready(): return oldest_aged_fifo()
    return best_prefix_among_oldest_64_in_selected_service_bucket()
```

1. Make host offload stable first. Publish a host copy only after its transfer completes; return device pages only after all reader leases end. On a missing or invalid copy, replay tokens.
2. Observe real template output. Three private-use `U+E000` sentinel renders establish last-message, last-user, and next-turn divergence. Do not fork inside a recurrent checkpoint; match attention and recurrent endpoints.
3. Join simultaneous cold prefixes by the same fully scoped key; park followers with zero KV slabs. Close the leader's commit fence, attach immutable prefix leases, then use CoW for divergent tails. Enable cascade only above its measured crossover.
4. For reordered retrieval-augmented generation (RAG) or tool chunks, adjust cached key positions with rotary position embeddings (RoPE), the position-dependent rotations applied to attention keys and queries. `CacheBlend` recomputes the highest-deviation ~15% of tokens; unlike cascade, this path is approximate and needs an accuracy gate.
5. Cache compiled finite-state machines (FSMs), which track what tokens a schema permits next, in a byte-bounded, approximately 1 GiB least-recently-used (LRU) store. Independent cursors write pinned mask rows `[R, ceil(V/32)]`: $R$ request rows, $V$ vocabulary entries, 32 bits per word, rounded up.
6. Bind the chained cache key to tenant salt, model identity, weight generation, immutable adapter identity and version, and numerical contract. Apply the same root namespace to multimodal hashes (`mm_hash`), coalescer, drafter and routing; timing padding, when required, is a separate measured feature.

## Cross-Engine Evidence

| Runtime | Engine mechanism | Evidence and scope |
|---|---|---|
| SGLang | `HiRadixCache`, bounded LPM, recurrent `StateCost` | `#48409` addresses ~7× cold-tail starvation; `#34012`, `#50122` cover retention/eviction |
| vLLM V1 | Zero-reference cache, asynchronous `KVConnector`, cryptographic block keys | `#63919` backup; `#59335` stale adapter slot collision; `#45087` after 250–380 MB (megabytes) per schema host growth |
| Magnitude | `shared_with_prompt_of`, `forkable_at`, template probes | `#309` parks followers without slabs; coalesces only matching namespace and spans |
| Basalt | Monotone `t0`, `BYIELD`, scoped disk store | `session_engine.cpp:1789`, `43e47bd0`; yield preserves a committed partial prefix |
| FlashInfer / ExecuTorch | `cascade.py:303`, `CellCache::seq_clone` | Shared-prefix reads / 64-bit per-cell ownership, respectively |
| TensorRT-Edge-LLM | Quantization, tree drafts, hybrid prefix reuse | 6.4× on Thor over 1,007 sequential turns, not proof of concurrent workflow scaling |

## Anti-Patterns & Reverted Traps

- Do not enable fair interleaving over an unstable offload tier or treat all concurrent tool waits as memory-free.
- Do not run prefix-first priority globally, favor cheap but blocked-path leaves, or evict oldest and restore newest.
- Never infer recurrent validity by trimming attention pages; never treat reordered chunks as an exact prefix hit.
- Do not use integer adapter slots as persistent identity. Salting KV alone does not isolate a shared encoder, drafter or in-flight table.
- Do not unpin DMA (direct memory access) inputs before the copy fence or compile each schema inline on the decode thread.

## Verification Contract

1. `G9` isolation: identical text and media across tenants, adapter slot reuse, and weight reload must yield zero cross-domain hits across every tier and side cache. Measure hit/miss TTFT distributions with padding on; output isolation alone is insufficient.
2. `G10` goodput: replay 64 workflows, 1–30 s waits, four-way fan-out, 10% cold prefixes and 32 schemas near 92% memory load. Require $\rho_{\mathrm{eff}}<0.95$, cold p99 (99th percentile) TTFT at most 2.5× median, p99 TPOT within 1.05× SLO, grammar-related resident set size within 1.1× cap, and zero swap oscillations.
3. Compare cascade to flat attention (99th-percentile Kullback–Leibler distribution divergence at most `1e-4`); gate approximate mid-prompt reuse separately (`5e-3`). Test empty suffix, divergent tails, leader cancel, bad disk geometry, page reuse and a recurrent edit before the checkpoint.
