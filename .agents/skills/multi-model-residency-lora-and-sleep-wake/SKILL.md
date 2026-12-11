---
name: multi-model-residency-lora-and-sleep-wake
description: Multiplex base models and LoRA adapters via rank-bucketed Multi-LoRA + Cake MoE binning, VA-preserving VMM sleep/wake, ski-rental residency, GDSF eviction, Green Context co-residency, and Scout-to-Reasoner Cache Bridge handoff.
surprise_score: 8.1
surprise_tier: 3
effectiveness_score: 7.7
effectiveness_tier: 3
---

# Multi-Model Residency, Batched Multi-LoRA & VMM Sleep/Wake

## When to Use

### Mental Model (First Principles)

Low-Rank Adaptation (LoRA) gives each fine-tune two skinny matrices instead of making another copy of a base model that may weigh tens of gigabytes.
Punica-style kernels run the base for every row, then shrink and expand only the adapted rows, so paying for a rank-64 workspace for rank-8 rows wastes memory.
Virtual memory management (VMM) on a graphics processing unit (GPU) lets a captured computation keep the same pointers while the engine takes away or replaces the physical pages behind them.
In a model handoff, a fast Scout sends conversation history to a stronger Reasoner, but the Scout's saved attention state is not the Reasoner's state even for identical tokens.
Look here if device memory remains occupied after sleep, a rare adapter waits indefinitely, or escalating a long prompt takes seconds before the first output token.

Choose the narrowest sharing that fits: one base with many adapters, one device time-sliced across models, or two genuinely complementary workloads at once.
The audited `B25–B31` failure cases cover starvation, rank padding, stale graph/collective buffers, corrupt wakes, bandwidth collision, bad eviction, and compounded handoff drift.
Use the [adapter and wake playbook](references/multi-lora-and-vmm-sleep-wake-internals.md) and [co-residency and handoff playbook](references/co-residency-gdsf-and-cross-model-handoff.md) for allocation lifetimes and gates.
For [on-device adaptation and looped depth](references/on-device-lora-tta-and-looped-adapters.md), publish immutable adapter generations and scope state to the exact weights and execution visits.

## Quantitative Crossovers & Equations

**Law 6 — Batch skinny updates.** For row vector $x_i$ with $d_{\mathrm{in}}$ features, base matrix $W_0$ maps to $d_{\mathrm{out}}$ features; adapter $a$ stores $A_a[d_{\mathrm{in}},r_a]$ and $B_a[r_a,d_{\mathrm{out}}]$, where $r_a$ is rank (intermediate width).
With dimensionless adapter scale $s_a$, compute $y_i=x_i W_0+s_a(x_i A_a)B_a$.
At $d_{\mathrm{in}}=d_{\mathrm{out}}=4096$, rank 16 and 2 bytes/element, the pair costs 256 KiB (kibibytes) versus 32 MiB (mebibytes) for the matrix.
The first-pass traffic ratio is $\psi=\sum_a r_a\beta/W$, where $W$ is base weight bytes and $\beta$ is adapter bytes per rank unit summed across adapted modules.
With $W=1$ GiB (gibibyte), $\beta=128$ KiB and ranks 8, 16 and 64, adapters contribute 11 MiB, or 1.07%; padding all three to 64 would cost 24 MiB.
Split a hot adapter into a merged worker only beyond the measured roofline knee (the utilization point where frequent shrink/expand costs more than an extra weight replica). Low $\psi$ does not prove low launch overhead.

**Law 7 — Sleep when renting memory costs more than waking.** Let $W$ be resident weight bytes and $f_{\mathrm{rent}}$ cost per byte-second. Let $T_{\mathrm{wake}}$ be seconds to transfer, repack and warm, and $c+w$ cost per wake second (compute plus link use).
Then $\tau_{\mathrm{sleep}}=(c+w)T_{\mathrm{wake}}/(W f_{\mathrm{rent}})$ seconds; use the remaining idle-time forecast, or $1/\lambda_{\mathrm{arr}}$ for a stationary arrival rate $\lambda_{\mathrm{arr}}$ in arrivals/s, as a first approximation.
If wake costs 3 units, and a 10 GiB model costs 0.5 units/s to hold, the timeout is 6 s; an expected 20 s gap favors sleeping.
For pinned host backup, $V_{\mathrm{pin}}(m)=\lambda_m(T_2-T_1)/W_{\mathrm{host}}$ ranks model $m$ by saved wake seconds per wall second per byte. $T_2$ and $T_1$ are disk and host wake seconds, and $W_{\mathrm{host}}$ is backup size in bytes.
At one wake per 20 s, 5 s disk versus 1 s host, and 10 GiB backup, value is 0.02 saved seconds per second per GiB.

**Law 8 — Privilege complementary workloads, not model count.** For workload $i$ let $c_i$ and $m_i$ denote normalized compute and memory-bandwidth demand over the same profiling window.
Compute $G=\sum_i\max(c_i,m_i)/\max(\sum_i c_i,\sum_i m_i)$, a predicted gain, not a measured speedup. Encoder `(0.80,0.25)` plus decode `(0.10,0.80)` gives $1.60/1.05=1.52$; two memory-bound decode workloads give 1.00.
Test co-residency if $G>1.12$. For eviction use GreedyDual-Size-Frequency (GDSF): $H(m)=L_{\mathrm{clock}}+\mathrm{freq}(m)T_{\mathrm{load}}(m)/W(m)$.
$L_{\mathrm{clock}}$ is the last victim's priority, $\mathrm{freq}$ is effective hit count, $T_{\mathrm{load}}$ seconds, and $W(m)$ bytes. With clock zero, 3 hits at 14 s/70 GiB score 0.60 s/GiB; one hit at 0.08 s/0.4 GiB scores 0.20 s/GiB. Equal hit counts would tie in this example.

**Law 9 — Prefer the Reasoner's own state.** With $L_{\mathrm{hit}}$ validated target prefix tokens, $b_T$ target bytes/token, $\mathrm{BW}_{\mathrm{tier}}$ transfer bytes/s, and $R_T$ target prefill tokens/s, loading beats replay when $b_T R_T/\mathrm{BW}_{\mathrm{tier}}<1$ before fixed overheads.
At 50,000 bytes/token, 8,000 tokens/s and 4 GB/s, the ratio is 0.10; restoring 32,000 tokens takes 0.4 s versus 4 s prefill. The remaining tail is prefilled on target either way.
If both exact paths miss the time-to-first-token (TTFT) objective, an eligible approximate bridge can cut the first-token stall; it must heal before another bridge. A two-hop error illustration with independent fractional loss 5% per hop accumulates to 9.75%, not 5%.

## Step-by-Step Optimization Recipe

### Naive (Slow/Broken)

```text
for request in batch: run_separate_finetune(request)
sleep(model): free_all_device_allocations(model)   # captured pointers dangle
handoff(scout, target): target.cache = scout.cache # incompatible state
```

### Optimized (Fast/Exact)

```text
y = base_linear(all_rows)
segments = stable_group(adapted_rows, key=(rank_bucket, adapter_slot))
for seg in segments: y[seg.rows] += expand(shrink(seg.rows, seg.A), seg.B) * seg.scale

sleep(model): drain_and_barrier(); backup_if_L1(); unmap_backing_keep_va()
wake(model):
    map_and_populate_weights()
    repack_refresh_scales_and_drafter()
    map_kv_and_scratch(); rebind_registrations(); rank_barrier(); publish_new_epoch()
```

1. Bucket adapter rank `{8,16,32,64}`; keep fixed graph buffers for token indices and segment offsets. Use `-1` for the base row and mask rank zero before reading adapter tensors. In tensor parallelism (TP, splitting matrices across devices), gather `[M,r]` shrink features for column-parallel expansion, not `[M,N]` output features; $M$ is row count, $r$ rank, $N$ output width. Add row-parallel adapter update before the single sum across ranks.
2. Cake bins by `(adapter, expert)` for mixture-of-experts (MoE) layers, which send each token to a few specialist subnetworks. Try batched grouped matrix-vector work below four routes, Tensor Memory Accelerator (TMA) matrix-matrix work at four or above on supported hardware. Drain a slot with `LoRADrainer` and overlap the incoming copy with `LoRAOverlapLoader`, but never overwrite a leased slot. Bind cache entries to immutable `(lora_name, lora_path)` plus version/digest, not a slot.
3. Reserve virtual addresses (VAs) separately from backing. Sleep Level 1 copies weights to pinned host memory, Level 2 keeps no weight backup. Release key/value (KV) cache and `cudagraph_scratch` physical pages in both. Preserve graph pointers; rebuild NVIDIA Collective Communications Library (NCCL) registrations before replay, or use graph-independent collective buffers. On the AMD ROCm HIP backend keep a reserved placeholder with a guard granule.
4. Wake in two phases behind a rank barrier, where every participating process waits before admission. Restore or repack Marlin / NVIDIA 4-bit floating-point (NVFP4) layouts, refresh 8-bit floating-point (FP8) scales, and validate both target and speculative drafter weights before mapping fresh state. The drafter proposes tokens for the target to verify; do not publish until all ranks can execute the same epoch.
5. Co-locate only complementary loads and sufficient memory. Hopper/Blackwell FlashInfer Green Context partitions in the cited path align to eight streaming multiprocessors (SMs). Unified memory architecture (UMA) requires a host-wide wired-memory broker. Share immutable ExecuTorch `.ptd` weights instead of duplicating them per session.
6. Try Scout-to-Reasoner handoff in order of justified cost: shadow target delta-prefill, host target prefix + tail, scoped disk target prefix + tail, exact target re-prefill, then calibrated approximate bridge when exact latency misses target. Gate the approximate path separately.
7. Approximate path: in 64-bit floating point (FP64), undo source rotary position embeddings (RoPE), apply calibrated ridge maps with target token embeddings, redo target RoPE, rebuild indexer metadata, and transform Gated DeltaNet (GDN) state by learned $A S B$ matrices (left map, source state, right map) per paired head. The recurrent transform is constant time in sequence length, not the entire bridge. Replay at least 12 native tail tokens and mark provenance `bridged` until exact target state replaces it at a safe boundary.

## Cross-Engine Evidence

| Evidence | Mechanism and scope |
|---|---|
| vLLM `#59909`, `#54108`, `#58712`, `#61240`, `#62405`; ROCm `#68090` | Scratch leak, stale collective registration, missing rank barrier, scale refresh, drafter reload and guard granule hazards |
| vLLM `#67787`, `#59335`; LiteRT-LM `4d4fd6e5` | Graph-stable base sentinel, immutable adapter identity, and rank-zero zero-fill |
| SGLang `#19820` | Adapter drain and copy overlap bound cold-adapter wait |
| FlashInfer `#5727`, `green_ctx.py` | Reported 1.37–1.65× on routed LoRA fixtures; eight-SM alignment for audited GPU path |
| Strata `3b4c803c4`; ExecuTorch `73f5b20d` | Calibrated hybrid-state bridge with tail replay; share read-only program constants |

## Anti-Patterns & Reverted Traps

- Do not skip a cold adapter forever, size every slot for one outlier, or assume a hot merged quantized model reproduces an unmerged kernel bit for bit.
- Do not unmap with active graph or collective readers, leak private scratch, or free a VA that captured graphs still name.
- Do not wake on unmapped drafter weights, stale scales, or a stale collective handle.
- Do not score eviction by model count, or treat disjoint SMs as disjoint memory bandwidth.
- Do not chain approximate state or sample again during exact healing; replay the already emitted tokens as fixed history.

## Verification Contract

1. `G11-A`: run 20 Level 1/2 cycles alternating models, with rank barriers, graph replay, collectives and drafting. Require sleeping residual at most 64 MiB on the fixture, zero wake errors, advanced reload epoch, and `G2` post-wake distribution parity for the declared numerical tier.
2. `G11-B`: on contexts at least 32,000 tokens, require bridged token-1 TTFT at most 0.15× exact full prefill, 99th-percentile top-20 Kullback–Leibler divergence (a measure of token-probability drift) at most 0.02, and at most one percentage point loss on the RULER long-context benchmark and tool-argument validity. Try a second hop before healing and assert it is rejected.
3. `G9/G10`: with 12 skewed adapters and mixed ranks, check zero stale KV hits after slot/version reuse and cold-adapter p99 (99th-percentile) TTFT within 2.5× median. Compare real speeds, not just occupancy or predicted $G$.
