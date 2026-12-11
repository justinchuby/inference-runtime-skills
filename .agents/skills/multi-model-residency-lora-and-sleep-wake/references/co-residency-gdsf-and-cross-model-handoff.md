# Co-Residency, Model Eviction, and Scout-to-Reasoner Handoff Playbook

Laws 8 and 9 decide whether two models should share a device and how to transfer a conversation to a different checkpoint.
The [adapter and wake playbook](multi-lora-and-vmm-sleep-wake-internals.md) covers laws 6–7, graph addresses, and pinned host pricing.
A bridge is an approximate latency optimization. Exactness means using state the destination model actually computed from the destination token history.

## 1. Profile resource complementarity (Law 8)

For worker $i$, record normalized compute occupancy $c_i$ and memory-bandwidth demand $m_i$ on a common device and time window. Use measured work and device limits rather than summing overlapping kernel durations.
Candidate gain $G=\sum_i\max(c_i,m_i)/\max(\sum_i c_i,\sum_i m_i)$ compares ideal serialized with ideal overlapped time at fixed capacity. Skip an idle/empty denominator.
For $(c_1,m_1)=(0.80,0.25)$ and $(c_2,m_2)=(0.10,0.80)$, $G=1.60/1.05=1.52$.
A verifier or chunked prefill at `(0.85,0.30)` with decode at `(0.12,0.78)` gives $1.63/1.08=1.51$.
Two decoders with `(0.08,0.85)` and `(0.10,0.85)` give 1.00. Splitting compute cores does not duplicate memory channels (`B29`).
Treat $G>1.12$ as an experiment admission threshold, not guaranteed gain. Co-run both and compare completed work, transfer traffic, and time per output token at each workload's service objective.

### Partition physical resources, not just worker count

- On the cited Hopper (`SM90`) and Blackwell (`SM100`) FlashInfer paths, Green Contexts partition CUDA compute resources in 8-streaming-multiprocessor (SM) units. Query driver capabilities and honor actual cluster launch alignment.
- Use `cuGreenCtxCreate` with a negotiated `CUdevSmResource` partition; benchmark representative tile occupancy. Do not divide SMs so finely that a cluster kernel becomes illegal or a large prompt loses useful waves.
- Partition high-bandwidth memory (HBM) capacity into per-worker minimum and elastic quota. Shared last-level cache and HBM channels remain interference sources.
- Pin capacity for weights, key/value (KV) histories, graph-private workspace, registered collective buffers, and in-flight copies. If total safe demand exceeds physical memory, time-slice.
- In unified memory architecture (UMA), enforce one host-wide broker. Independent processes each claiming 70–75% of total physical memory can exceed wired-memory limits even if each sees a valid per-process recommendation.
- On the documented Apple Metal path, keep residency-set churn low and use the audited <=32 set working target where applicable; it is not a universal OS guarantee.
- At the edge, a neural processing unit (NPU) can prefill while a graphics processing unit (GPU) decodes. Android `AHardwareBuffer` and Linux DMA-BUF share backing only when layout, alignment, ownership and cache coherency agree; fence before reading.
- In encoder/prefill/decode disaggregation, transport immutable media products and typed state through a compatible host or remote path, and measure link delay under simultaneous wakes and tool restores.
- ExecuTorch `73f5b20d`: multiple sessions can share the immutable `Program` constant segment, optionally stored in an external `.ptd` weights file. Key mappings by model digest and loader/segment contract; mark read-only, retain mapping while sessions reference it, and keep mutable activation/KV arenas private.
- A common base plus skinny adapters is narrower sharing than a worker per model. Compare memory, wake latency and numerical settings before duplicating a base.

```text
if not enough_memory_for_weights_kv_scratch_and_headroom(a, b):
    return temporal_partition_with_sleep()
if complementarity(a, b) <= 1.12:
    return isolated_or_time_sliced_workers()
measure_pair_with_supported_sm_alignment(a, b)
return co_locate_only_if_both_service_targets_hold()
```

### Model catalog eviction: GreedyDual-Size-Frequency (GDSF)

Track resident footprint $W(m)$ in consistent units, cold load plus repack seconds $T_{\rm load}(m)$, and effective hit count $f(m)$. Model score $H(m)=L_{\rm clock}+f(m)T_{\rm load}(m)/W(m)$ has time-per-byte units.
$L_{\rm clock}$ is the global aging floor, initialized to zero. On eviction advance it to the victim's score (never backwards when feasibility filters skipped lower values).
On a hit update $f\leftarrow\gamma f+1$, where $\gamma$ in `[0,1]` is an aging factor, and recompute the model score using current load/size estimates. Time-decay when stale heat otherwise survives too long.
At 70 GiB and 14 s reload, the density is 0.20 s/GiB; at 0.4 GiB and 80 ms it is also 0.20 s/GiB. Equal frequencies tie: GDSF is not "always preserve the bigger model."
With three versus one effective hits at zero clock, the scores are 0.60 and 0.20 s/GiB. At 0.5 GiB and 25 ms the smaller model instead starts at 0.05 s/GiB.
Count-only least-recently-used (LRU) can kick out a 70 GiB model for a small helper solely because a count was exceeded (`B30`). First check byte headroom, then seek low-value eligible victims.

```text
admit(requested):
    if requested.weight_bytes > capacity_without_pinned_reservations:
        return route_to_other_tier_or_refuse
    protect_running_and_copy_leased_models()
    while free_bytes < requested.total_admission_bytes:
        victim = smallest_GDSF_eligible()
        if victim is None: return wait_or_refuse
        reclaim_backing_with_retire_fence(victim)
        clock = max(clock, victim.score)
    map_and_validate_before_routing(requested)
```

Use current mapped bytes for reclamation, actual admission bytes for new requests, and one consistent tier for each score. Choose Level 1 host backup by future saved wake time, not by HBM score alone.
One-size content-agnostic scoring may admit a huge cold load too readily; account tenant quotas, deadlines, pinned safety reservations and indivisible allocation granules.
`D6` proposed design: shared physical-granule broker prices active KV, paused KV, prefix, experts, LoRA slots and sleeping bases on a common saved-time budget. Combine with earliest-deadline-first transfers, not independent copy engines fighting for one physical link.

## 2. Five-tier handoff selector (Law 9)

Let Scout $S$ run cheap turns and Reasoner $T$ handle escalation. Let $L$ be target context tokens, $L_{\rm hit}$ target-authored cached tokens, $\Delta L=L-L_{\rm hit}$ target tail tokens, and $R_T$ effective target prefill tokens/s.
Before selecting a path, canonicalize target tokenization, system/tool and media presentation, and adapter/version/numerics identity. Even when tokenizers match, $S$ state is not $T$ state.

| Tier | Precondition | Work in critical path | Fidelity |
|---|---|---|---|
| 1. Shadow delta-prefill | Forecast escalation pays for background target prefill and has slack | Last $\Delta L$ tokens | Exact |
| 2. Host target prefix + delta | Committed matching target record in pinned host memory | Restore bytes then $\Delta L$ tokens | Exact |
| 3. Scoped disk target prefix + delta | Geometry and scope match; disk faster than prefill | Read bytes then $\Delta L$ tokens | Exact |
| 4. Full target re-prefill | No valid retained prefix or exact fallback fast enough | $L/R_T$ seconds | Exact |
| 5. Calibrated bridge + heal | Cold target, long context, approved quality tier, eligible pair and endpoint | Source-to-target projection then native tail replay | Approximate until healed |

- Shadow decision: warm $T$ only if expected saved stall $p_{\rm esc}C_{\rm saved}$ exceeds background cost $C_{\rm pf,T}$, both in the same seconds or valuation units. For 0.40 s cost and a 4 s stall saving, threshold is 10%; protect decode chunk deadlines even when the expected gain is positive.
- Advance shadow using exactly finalized turns; losing a prompt race must not publish the wrong snapshot. If the Scout tokenization differs, rerender and tokenize under the target contract rather than copying token IDs.
- Host/drive restore time is $L_{\rm hit}b_T/\mathrm{BW}_{\rm tier}+\Delta L/R_T$ before fixed overhead, where $b_T$ is target bytes/token and $\mathrm{BW}_{\rm tier}$ bytes/s. At 30,000 cached tokens, 50 KB/token and 4 GB/s, restore takes 375 ms; a 2,000-token tail at 8,000 tok/s adds 250 ms.
- Prefer a matching host prefix to disk only when its measured critical path is cheaper; check queueing, restore granules and recurrent state validity. Disk condition $b_TR_T/\mathrm{BW}_{\rm disk}<1$ compares variable costs only.
- Saved target state on disk (`.stratapc`, scoped Basalt or third-tier Radix cache) validates tenant, geometry, codec, checksum, positional contract and weight epoch before touching live pages.
- Full prefill is both fallback and oracle. Even on long requests it is required when the bridge is out of distribution or exactness is required.
- Try a calibrated bridge at long context (cited 32K–256K tokens), with no timely exact state and approved approximate serving. Fall back immediately on mismatch; don't poison exact caches.

## 3. Cache Bridge pipeline and data geometry

The Strata path `3b4c803c4` (`q4_cache_bridge.cpp:517–1072`) maps hybrid attention and recurrent state. The transform is trained offline on paired source and target trajectories.
Query-Sparse Attention (QSA) selects a subset of cached positions for each query; its index keys and pooled lookup envelope are separate from regular keys and values.

1. Dequantize source keys to the declared compute format. In 64-bit floating point (FP64), undo partial rotary position embeddings (RoPE) using the source's exact angle law and rounding, e.g. 64 rotary dimensions of a 256-dimensional head in the audited fixture.
2. Fit per-target-layer ridge regression (least squares with a weight penalty) over $\nu$ nearby source layers and target token embedding $E_T(\mathrm{id}_t)$ for target token $t$.
3. If $z_t$ concatenates unrotated source keys and that embedding, estimate $\hat k^0_{l,t}=W_l^K z_t+b_l^K$ at target layer $l$, with learned projection $W_l^K$ and bias $b_l^K$. Use an analogous value projection on source values.
4. Apply the target forward rotary rule to $\hat k^0$, preserving non-rotary components. Project raw 128-dimensional sparse index keys from source and embedding; rebuild four-token pooled envelopes (`IxPooledBuilder`) instead of blindly copying the old index.
5. Translate Gated DeltaNet (GDN) recurrent state per compatible layer and query-head group. If $S$ is source state of shape `[d_kS,d_vS]`, apply $A S B$ with $A[d_{kT},d_{kS}]$ and $B[d_{vS},d_{vT}]$. Sum contributions from mapped source value heads when the fitted bridge requires it.
6. Map head layouts explicitly: grouped index `qh * 3 + v` and tiled index `v * 16 + qh` in the cited fixture, where `qh` is query head and `v` intra-group value head. The general tiled lookup uses `vh % HK`; grouped uses `vh / VPK` with integer division, where `HK` is key-head count and `VPK` value heads per key head.
7. Replay `r = max(12, h_conv, h_PLE)` native target tail tokens when required: `h_conv` and `h_PLE` are convolution and per-layer embedding history lengths in tokens. The audited setup includes a 3-token convolution and 9-token embedding history.

FP64 inverse rotation isolates the position transform from the fitted projection; it does not make the cross-model result exact. Even exact inverse rotation cannot recover information discarded by quantization.
For source state `[128,128]`, the learned left/right maps depend on widths and head groups but not on sequence length: doubling 32K to 64K tokens does not double recurrent transform time. The attention and index projection still process all bridged tokens and scale with length.
Check the state tensor orientation explicitly. When stored as `[value,key]` rather than `[key,value]`, transpose the algebra or its inputs/outputs consistently.
Native tail replay must start from the matching translated **pre-tail** endpoint when updating recurrent layers. Never feed an already-applied suffix through a state a second time; if that endpoint is unavailable, obtain it or use an explicit history-only refresh implementation.

```text
Segment = {start, end, written_by, model_epoch, state_kind, generation}
assert all_segments_native_source_and_scope_matches()
tip = translate_prefix_at(pre_tail_endpoint)
tip = replay_fixed_target_tokens(tip, trailing_token_ids)
publish(tip, provenance="bridged", tail="tail_replayed")
schedule_exact_target_prefill(history_and_emitted_tokens)
compare_and_swap_on_committed_boundary(expected_generation, exact_new_tip)
```

### Bridge-then-Heal

- Mark translated spans `bridged` in `SegmentTable`; native tail writes are `tail_replayed`. A native suffix does **not** make an approximate ancestor native.
- Forbid using a bridge-derived segment as the source for any further bridge. A chain with illustrative independent loss $\varepsilon$ per hop accumulates as $1-(1-\varepsilon)^k$ after $k$ hops; at 5% per hop, two give 9.75%. This is a risk model, not an accuracy bound.
- Build exact target state asynchronously from canonical tokens on spare prefill quanta. Include tokens already emitted to the user as teacher-forced fixed history; healing must not change previously emitted text.
- Lease the approximate and healed endpoints independently. At a commit fence, check generation and token endpoint; replay intervening emitted tokens if the exact worker is behind before atomically swapping the active history.
- Do not block a live request behind an obsolete healing job. Cancel it on version, adapter, positional, or tool-history changes and route subsequent escalation through a native target path.
- The bridge path never grants authorization or lets one model access another namespace. Apply the same tenant/version isolation as exact target caches.

### Worked handoff decisions and edge vectors

Assume $L=32{,}000$ tokens, $R_T=8{,}000$ tokens/s, a 30,000-token saved target prefix, $b_T=50{,}000$ bytes/token and link bandwidth 4 GB/s.
An exact cold run takes 4 s; target disk restore and tail take 625 ms before fixed overhead. If the measured restore setup is 50 ms, the third tier takes 675 ms.
If a shadow cache is already committed to token 31,600, only 400 tokens remain; at the same rate that is 50 ms. Do not mix the 30,000 and 31,600 endpoint histories.
With a 3 GB/s disk and 24,000 tok/s target, $b_TR_T/\mathrm{BW}_{\rm disk}=0.40$. A storage queue that adds 2 s can still invert the decision; profile under concurrent tier traffic.
If a target can replay 4 s of prompt but the objective is 500 ms, bridge admission still requires a calibrated pair and approved approximate mode. A wrong scope always fails before costing.

| Input state | Expected decision |
|---|---|
| Exact target prefix keys but recurrent endpoint missing | Reuse only up to the deepest matching attention and recurrent checkpoint |
| Same model ID, weights reloaded at a new epoch | Reject old target shadow/disk state |
| Source embeddings switched tokenizers mid-session | Reject bridge unless validated token alignment and target tokenization exist |
| Copied 3D media positions changed after compaction | Revalidate positional contract; do not map with stale rotary geometry |
| Healing computed through token 100 but live stream committed 108 | Catch up exact state with the same eight tokens before cutover |
| Stream ended while exact heal is pending | Cancel or persist only if identity and retention policy still allow it |
| Only bridge-derived state survives for new escalation | Use shadow, restore, or exact target prefill; never bridge it again |

### Small resource-model check

```python
def complementarity(workloads):
    compute = sum(c for c, _ in workloads)
    bandwidth = sum(b for _, b in workloads)
    total = max(compute, bandwidth)
    return sum(max(c, b) for c, b in workloads) / total if total else 1.0

assert complementarity([(0.8, 0.25), (0.1, 0.8)]) > 1.12
assert complementarity([(0.08, 0.85), (0.10, 0.85)]) == 1.0
```

This only models a two-resource idealization. A real allocator must separately account for free bytes, queues and launch occupancy.

## 4. Gate the actual execution

- `G11-B` fixture: Scout-to-Reasoner pairs at >=32K target tokens; sweep lengths, layout pairs, tool/media contexts and quantization versions.
- Require bridged token-1 time-to-first-token (TTFT) <=0.15× full prefill, 99th-percentile top-20 Kullback–Leibler distribution divergence <=0.02, and at most one percentage point loss on RULER long-context and tool-JSON benchmarks relative to target prefill.
- Compare teacher-forced logits on the same tokens, including layer/position slices after the bridge and after heal. Include retrieval far from the tail, a convolution history boundary, and head permutation mismatches.
- Attempt a second handoff while the first heal is pending, then retry after atomic target publication. The first must not use a bridge; the second may use now-native state if all gates still pass.
- Exercise target drift during heal, bad disk geometry, invalid scope, unsupported target token IDs, and missing pre-tail snapshots. Each case must fail closed to native execution or a visible error.
- Compare co-resident versus isolated workers with actual bandwidth and per-model service targets. Run two decode-heavy workers as a negative control and a complementary pair as positive.
- Saturate host pinned memory while serving wake and tool DMA (direct memory access). Prove the broker accounting and fairness hold across **processes** before adding more devices.
- Compare catalog eviction by count, byte-aware recency, and GDSF on mixed heavy reasoners and small helpers; report reload seconds, eviction churn, and lost KV capacity, not just warm hit counts.
- Provenance: FlashInfer `6552de6cfd95` for Green Context partitions, Strata `7db50583` + `3b4c803c4` for bridge geometry, ExecuTorch `2f5903be` / `73f5b20d` for shared constants, LiteRT-LM `07a6d9c8` for shared edge buffers. Treat `D6`/`D7` composites as proposed integration designs, not one engine's measured end-to-end implementation.
