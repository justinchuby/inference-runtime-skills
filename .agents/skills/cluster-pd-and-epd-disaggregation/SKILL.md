---
name: cluster-pd-and-epd-disaggregation
description: Price KV and multimodal embedding wire transfer against colocated chunked prefill, map heterogeneous TP shards, and enforce lease-safe RDMA state handoffs across E/P/D pools.
surprise_score: 8.5
surprise_tier: 4
effectiveness_score: 8.1
effectiveness_tier: 3
---

# Cluster prefill/decode and encoder disaggregation

## When to Use
### Mental Model (First Principles)

Prefill (`P`) reads many prompt tokens; decode (`D`) repeatedly generates one token. A large prefill chunk can make unrelated decoding wait. Moving prefill to its own pool removes that contention but requires moving state: the key/value (KV) attention cache and any recurrent state. A separate encoder (`E`) can supply projected image/audio vectors before language prefill; those vectors are not KV. A handoff is an ownership transition, not just a fast copy.

Only consider splitting after tuning colocated chunked prefill. Look for measured tail interference, independent capacity needs, or different stage bottlenecks. Read the [wire and crossover playbook](references/pd-epd-wire-abi-and-colocated-crossover.md), and use `docs/checklists/profiling-and-timing-pitfalls.md` to audit timing boundaries.

## Quantitative Crossovers & Equations

With group-query attention (GQA), `kv_bytes/token = layers * kv_heads * head_dim * (bytes_K + bytes_V)`. For 32 layers, 8 KV heads, 128 elements per head and 2 bytes each for BF16 K and V: **128 KiB/token**, **512 MiB** for 4,096 uncached tokens, **26.8 ms** serialization at sustained 20 GB/s (decimal). Add setup, replica sends, metadata, staging, queueing and visibility waits. Use destination misses rather than total prompt tokens where exact reuse holds.

Multi-head latent attention (MLA) can send the compressed latent and rotary key once per layer. A 512-wide latent plus 64 rotary elements at BF16 is **1.125 KiB/token/layer**; that number alone is not model-wide. A wire layout with **1.125 KiB total/token** would be **114x** smaller than 128 KiB; the same 32 layers with that 576-element BF16 state are **36 KiB/token**, or **3.56x** smaller. Always compare at the same layer and replication scope.

`embedding_bytes = kept_rows * projected_width * bytes_per_element + position_and_mask_bytes`. For 576 rows of width 4,096 BF16, payload before metadata is 4.5 MiB. Verify the encoder route independently of KV transfer.

Joint goodput is successful requests meeting both TTFT (time to first token) and TPOT (time per output token) SLOs per wall second per allocated GPU. At 80 offers/s, 90% joint attainment and eight GPUs it is 9 req/s/GPU. Also require the fleet's client-observed TTFT p99 and TPOT p99 to meet budgets; rejects/timeouts count against attainment.

## Step-by-Step Optimization Recipe

### Naive (Slow/Broken) vs. Optimized (Fast/Exact)

```text
# Naive: copy an entire producer buffer based on the peer's advertised address.
reserve_decode(); send_raw_prefill_pointer(); decode_on_first_completion()

# Optimized: validate identity and geometry, then transfer fenced missing ranges.
contract = negotiate(model_hash, kv_layout_ver, rope_abi, quant_scale_abi)
plan = map_logical_ranges(contract, source_tp, destination_tp, scoped_radix_hits)
for ready_range in plan: transfer_after_producer_fence(ready_range, byte_credits)
publish_after_visibility_and_complete_manifest()
release_source_after_last_transport_access()
```

1. **Baseline fairly.** Sweep chunk size and scheduler policy on fixed arrivals, model, task quality and total device budget. Include E+colocated language service when testing E/P/D. Count idle or reserved GPUs and duplicated weights.
2. **Negotiate an ABI (application binary interface) before allocating/registering memory.** Bind tenant, adapter/model epoch, layer/cache-group identity, position and mask semantics, valid token spans, strides and scale encoding. Transport support (NIXL/UCX or Mooncake) is not layout compatibility.
3. **Plan unequal tensor parallelism (TP).** `TP_P != TP_D` maps `(layer, KV head or latent shard, token range)` to a canonical owner, then fans out to destination owners. Gather or split logical slices, collapse duplicate source replicas, and budget destination replication and explicit repack. Reject unsupported layouts rather than copying matching byte counts.
4. **Overlap and admit.** Pipeline ready layer spans within per-peer byte credits. Compare early D reservation (potentially faster first decode, but held memory) to late reservation (more exposed copy and longer P leases). If D has a matching radix prefix, pull only missing ranges; for sliding-window attention (SWA) plus recurrence send live ring tail and a committed recurrent endpoint, not evicted history.
5. **Keep E/P separate.** Handoff projected rows, masks and original time/height/width indices for 3D multimodal rotary position embeddings (3D-mRoPE). Preserve ordering after pruning; scope the media cache to tenant, preprocessing, projector and position policy. See [local multimodal placement](../../../skills/common/multimodal-vision-audio-and-ple-disaggregation/SKILL.md).
6. **Retire with proof.** Separate sender read lifetime, receiver remote-write lifetime and D local consumer lifetime. On dead link, stop submissions, revoke/disconnect and wait for transport/device teardown guarantees before deregistering the memory region (MR) or recycling addresses. Use the [serving lifetime skill](../../../skills/common/serving-loop-admission-and-request-lifetimes/SKILL.md); before output, use bounded local recompute if compatible remote state isn't safely available.

## Cross-Engine Evidence

- [DistServe (OSDI '24)](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin) reports up to 7.4x load or 12.6x tighter SLO in separate tested conditions, not against every modern chunked baseline.
- [SGLang #19746](https://github.com/sgl-project/sglang/pull/19746) reuses the decode-side radix prefix and pulls missing ranges; SGLang P/D compares early and late destination allocation.
- [vLLM NIXL](https://docs.vllm.ai/en/stable/features/nixl_connector_compatibility/) documents heterogeneous TP and layout constraints. [SGLang E/P/D](https://docs.sglang.io/docs/advanced_features/epd_disaggregation) and [vLLM #41567](https://github.com/vllm-project/vllm/pull/41567) represent independent embedding handoff mechanisms including Mooncake; don't infer KV compatibility from them.
- TensorFold `b363573`/`0e70008` show asynchronous tenant-scoped remote prefix reuse with local prefill fallback and preference for deeper local state. MLX `1ba7f96`/`c22548b` show RDMA dead-link timeout and MR teardown in collectives, not a complete P/D server.

## Anti-Patterns & Reverted Traps

- Don't count a layer's transfer as hidden by that same layer's compute; the data does not yet exist.
- Don't neglect mixed flows on a shared NIC or trade away decode p99 for an isolated-bandwidth result.
- Don't treat remote notification as device visibility, timeout as quiescence, or matching bytes as compatible state.
- Don't shift the wait from TTFT into the first inter-token gap and claim a tail improvement.

## Verification Contract

Apply **G21** and the [five gates](../../../skills/common/five-gate-verification-and-negative-results/SKILL.md). Under identical open-loop traffic, require increased joint SLO req/s/GPU over tuned colocated chunked prefill, plus TTFT p99 and TPOT p99 within budget. Check first-token and next-gap latency, SLO attainment including rejects, and quality/partition parity. Inject cancellation, duplicate completion, partial writes, peer loss and rolling version skew; require isolation, safe fallback and bounded drain with no live-slot reuse. Use the [advisor](scripts/pd_disaggregation_advisor.py) to price the hypothesis, not as evidence it won.
