# Multi-LoRA Kernels and Virtual-Memory Sleep/Wake Playbook

This playbook implements laws 6 and 7: share a base across fine-tunes without starving adapters, then reclaim idle device backing without losing captured graph addresses.
The [co-residency and handoff playbook](co-residency-gdsf-and-cross-model-handoff.md) covers laws 8 and 9.

## 1. Choose what to share

| Regime | State that is shared | State that remains private | Use when |
|---|---|---|---|
| Batched Multi-LoRA | One immutable base, dense base kernels | Per-adapter skinny weights and request caches | Many fine-tunes of one base; rank costs are small |
| Virtual memory sleep | Physical memory over time; stable virtual addresses per model | Graph topology and address reservation per model | Models alternate in bursts |
| Spatial partition | Device with partitioned compute and shared memory channels | Worker scratch, key/value cache and registered allocations | Resource profiles are complementary |
| Byte-budgeted worker catalog | Central admission, reload and eviction information | Architecture-specific execution contexts | Models do not share base, graph, or numerical layout |
| Encoder/prefill/decode disaggregation | Read-only media products or serialized typed state | Stage-specific weights, rings, queues | Heterogeneous compute and a link that can afford migration |

Low-Rank Adaptation (LoRA) changes $W_0$ by a low-rank product, not by replacing the entire base matrix. Preserve original immutable weights if concurrent requests pick different adapters.
High-bandwidth memory (HBM) is the fast device memory here; a unified-memory system needs a global broker instead of treating accelerator and host capacity as independent.
Reported subsecond Level 1 wakes (`0.2–0.8 s`) and multi-second Level 2 wakes (`1.5–6 s`) are fixture ranges, not bounds on whole model sizes or links.

## 2. Rank-segmented Punica shrink/expand (Law 6)

For $M$ token rows, base tensor `X[M,K] @ W0[K,N]` produces `Y[M,N]`; $K$ and $N$ are input/output widths.
Each adapter $a$ stores `A[K,r_a]` and `B[r_a,N]`, with rank $r_a$ and scalar multiplier $s_a$ (apply the checkpoint's scaling convention).
Compute base once, then `H[rows,r_a] = X[rows,:] @ A` and `Y[rows,:] += s_a * H @ B`. This is Punica-style segmented shrink/expand.
Allocate workspace by actual rank bucket `{8,16,32,64}` and active rows, not widest model's worst case. Add a validated larger bucket or fall back when a model truly requires rank >64.
Bucket zero is a bypass, not a read of arbitrary adapter memory multiplied by zero. `0 * NaN` is `NaN`; LiteRT-LM `4d4fd6e5` additionally zero-fills externally bound optional buffers.

```text
Adapter = {uid, content_version, modules[], rank, scale, slot, generation}
Slot = {bucket_rank, fixed_va, refcount, generation, ready_fence}
Meta = {sorted_token_ids[M_pad], adapter_slot_ids[S_max],
        adapter_token_start[S_max+1], num_tokens_per_lora[S_max],
        real_rank[S_max], live_rows, epoch}
```

`M_pad` is graph row capacity, `S_max` is graph segment capacity, and `va` is virtual address.
Write graph metadata before replay into fixed-address buffers. Sort row **indices**, not model state; preserve original row order on scatter or use a deterministic index convention.
Use `-1` for the base; base rows still enter the base multiply and are excluded from adapter work.
Build exact segment offsets and a terminal sentinel. Padded rows and tail ranks must not modify outputs or expose stale data.
Bind generation checks and leases to the adapter for an entire replay; a mutable slot is a storage address, not cache identity.

```text
out = base_mm(X, W0)
segments = histogram_and_stable_pack(active_adapter_rows)
fill_fixed_graph_buffers(segments)
wait_for(slot.ready_fence for slot in segments)
for segment in segments:
    if segment.rank == 0: continue
    z = segmented_shrink(X, segment.A, segment.rows, segment.rank)
    segmented_expand_add(out, z, segment.B, segment.rows, segment.scale)
```

### Compute, memory, and rank crossover

For bytes per rank unit $\beta$ summed across modules, base weight bytes $W$ and read ranks $r_a$, $\psi=\sum_a r_a\beta/W$ approximates extra weight traffic.
For half precision at 2 bytes/element and a 4096-to-4096 projection, $\beta=16{,}384$ bytes/rank. One rank-64 and seven rank-8 adapters read 1.875 MiB, versus 8 MiB uniformly padded to rank 64.
At 32 MiB base footprint the extra traffic ratio is about 5.86% before cache hits; the eight uniformly padded ranks consume over 4× the adapter traffic.
$A_{\rm max}\bar r\approx W/\beta$ describes traffic parity, not a practical adapter count limit. $A_{\rm max}$ is adapter count and $\bar r$ mean rank.
Small segmented kernels can be launch- or occupancy-limited even when $\psi$ is negligible. Profile kernel launch, cache reuse, weight layout, gather, and quality.
`B26` hot-adapter split: compare the measured shrink/expand and gather tax for the adapter's traffic to the memory rent of a duplicate merged worker (including reduced context capacity).
For 900 hot rows/s and 20 microseconds extra per row, you save 0.018 worker seconds/s; if the merged replica costs 0.03 worker seconds/s, keep it shared. Reprice the knee at real batch and rank mix.
When heat is persistent and savings exceed rent, merge/requantize an independent warm worker and keep the long tail segmented. Merged/requantized numerics get a new identity and an accuracy gate.

### Tensor-parallel communication and routed adapters

Tensor parallelism (TP) splits one layer's matrices across devices. A column-parallel expansion wants all shrink features; gather `[M,r]` when split, then apply the local output slice. When shrink is replicated, its result needs no gather.
For row-parallel input, compute local base and adapter updates and add them before the single AllReduce (sum across participants). Bias, scaling and reduction order must match the declared contract.
At $M=64$, $r=16$, $N=4096$, and 2 bytes per element, intermediate payloads are 2 KiB versus 512 KiB before accounting for link topology.
For mixture-of-experts (MoE), collect `(adapter_slot, expert_id, token_row, route_ordinal)` over all active routes. One token can occur in multiple expert bins; retain the route ordinal for deterministic combine.
Cake dispatches batched grouped matrix-vector (BGMV) for 1–3 routes per joint bin and grouped matrix-matrix using Tensor Memory Accelerator (TMA) for >=4 on the supported GPU path.
`FlashInfer #5727` reports 1.37–1.65× over the cited routed setups on H100/B200/GB300. Count **pair** occupancy, not token batch or expert-only occupancy, and remeasure on another GPU.
For example, 128 routes across 96 bins may have few groups above four; do not globally force a wide tile. Skip empty bins and the base branch sentinel.

## 3. Bounded adapter waits and immutable identity

```text
if absent_adapter.oldest_wait > drain_after:
    victim = choose_unpinned_or_draining_slot(rank_bucket)
    stop_new_conflicting_admissions(victim)
    stage_copy_on_adapter_stream(absent_adapter)
    wait_for_last_execution_lease_and_copy_fence()
    atomically_publish_slot_generation(absent_adapter)
    resume_waiters_in_age_order()
```

`LoRADrainer` prevents indefinite skip-on-miss; `LoRAOverlapLoader` overlaps the host-to-device copy with current work when there is staging headroom.
Use 250 ms as an illustrative drain budget, not a limit if the model cannot safely end the current quantum. Measure wait including drain and transfer.
Size-capped host storage can outlive device slots, but count physical pinned bytes and reject a malformed rank or module shape before assigning a slot.
At eviction, previous graph consumers must finish and slot generations must change. If copying fails, do not publish partial weights; backpressure or keep the old generation available to its legitimate holders.
For automatic prefix caching (APC), vLLM `#59335` switched from mutable integer `lora_id` to `(lora_name, lora_path)`. For dynamic or replaceable paths include a content digest/version; the tuple by itself is not immutable if a file is overwritten.
Test mixed ranks, slots reused across adapters, base sentinel, disabled modules, padded final segments and a skewed arrival stream. One queue full of hot adapters must not keep a rare adapter waiting forever.

## 4. Virtual-address-preserving sleep and wake (Law 7)

A virtual address (VA) can outlive its physical mapping. Keep reservations used by captured GPU graphs; free backing only after kernels, copies and collective registrations are safe.
CUDA primitives: `cuMemAddressReserve` holds VA; `cuMemCreate` acquires a physical handle; `cuMemMap` maps it; `cuMemUnmap` and `cuMemRelease` remove backing. Re-establish access permissions on remap.
Tag allocations as weights, drafter, key/value (KV) cache, graph-private scratch, and collective buffers. Mapping granularity comes from the driver, not a universal 2 MiB constant.
`L1` copies restorable weights to pinned host DRAM before release; `L2` preserves no weight backup and reloads from disk/network/checkpoint. Both invalidate mutable KV unless explicitly checkpointed under the correct identity.
`cudagraph_scratch` is a first-class tag. Releasing weights and KV alone left 4–12 GiB allocated (`vLLM #59909`, `c5d66f10`).

```text
ACTIVE -> DRAINING -> RANK_BARRIER -> BACKING_RELEASE -> SLEEPING
SLEEPING -> MAP_WEIGHT -> LOAD_REPACK_VALIDATE -> MAP_STATE
         -> REBIND_COLLECTIVES -> RANK_BARRIER -> PUBLISH_EPOCH -> ACTIVE
```

1. Stop admissions and quiesce in-flight decode, prefill, drafting, copies and collectives. A rank barrier after draining prevents an early unmap during another rank's reduction (`#58712`).
2. With Level 1, reserve pinned host bytes and wait for device-to-host copies to finish before unmap. If budget prohibits backup, choose Level 2 explicitly and recalculate wake costs.
3. Keep the graph executable and VA reservations, detach registrations where needed, then unmap/release backing. On AMD ROCm, preserve a placeholder and guard granule to prevent VA theft (`#68090`).
4. Map weights at identical addresses, restore Level 1 prepared layout or load and repack Level 2. The repack path includes Marlin, NVIDIA FP4 (NVFP4), and derived FP8 (8-bit float) scales (`#61240`).
5. Reload or validate EAGLE/multi-token prediction (MTP) drafter weights and shapes before any speculative replay (`#62405`). Target reload success does not prove the drafter is initialized.
6. Map KV and scratch; clear required zero-initialized state, rebuild/rebind graph-registered NVIDIA Collective Communications Library (NCCL) handles if used, and fence across ranks.
7. Publish the new `weight_reload_epoch` and invalidate stale keys. Replay only when all ranks agree on mapping generation and numerical layout.
8. On any failure mark the worker not ready, unwind only the newly mapped backing after synchronizing all readers, and retry from a coherent checkpoint or return a reload error. Never publish a partial wake.

Do not treat pointer stability as registration stability: `NCCL_GRAPH_REGISTER=0` is the alternative audited in `#54108` when registrations cannot be safely rebuilt. The reported roughly 3% batch-one TP cost is workload-specific.
Preserving the same VA does not make a changed shape or graph topology safe. Recapture explicitly if the binding contract changed.
`torch_memory_saver` `f67956841b39` wraps allocation and supports tag-scoped pause/resume with optional host backup; it does not eliminate application-level quiescence.

## 5. Wake pricing, host backup, and verification

Let $W$ bytes be weights, $\mathrm{BW}_{\rm tier}$ effective bytes/s, and $t_{\rm repack}$ seconds; $T_{\rm wake}=W/\mathrm{BW}_{\rm tier}+t_{\rm repack}$ before queueing.
With total wake charge $(c+w)T_{\rm wake}$ (compute and link cost) and per-byte-second rent $f_{\rm rent}$, deterministic ski-rental timeout is $\tau=(c+w)T_{\rm wake}/(W f_{\rm rent})$.
For 24 GiB at 12 GiB/s plus 0.5 s repack, $T_{\rm wake}=2.5$ s. If holding costs 0.4 units/s and wake one unit/s, sleep crossover is 6.25 s.
For a stationary rate $\lambda_{\rm arr}$ in arrivals/s, compare $1/\lambda_{\rm arr}$ with timeout; for bursty service use the measured idle-gap survival curve and a hysteretic decision.
The randomized ski-rental idealization draws an idle timeout with density proportional to $e^{t/\tau}$ on `[0,tau]`; the classical $e/(e-1)\approx1.58$ competitive ratio assumes fixed rent/buy costs, not arbitrary queue contention.
Pin Level 1 copies by saved wake cost density: $V_{\rm pin}(m)=\lambda_m(T_2-T_1)/W_{\rm host}$ (saved compute-equivalent seconds per second per byte); consider host backup granules, hard reserves and request deadlines.
If a model wakes 0.05 times/s and host saves 4 s at 10 GiB, its density is 0.02 saved seconds per second per GiB; another saving 1 s at 0.1/s and 2 GiB scores 0.05 in the same units.
Schedule competing transfers earliest-deadline-first (EDF) when jobs can be chunked; use link admission and bounded waits rather than queuing an oversized restore ahead of everything.
Pinning too many sleeping models can crowd out paused tool KV. Price both in the same host ledger and reserve foreground wake headroom.

### Minimal executable dispatch and timeout model

This Python model checks rank boundaries and the rent calculation. Production dispatch must also check kernel availability, adapter leases and measured service load.

```python
from math import isfinite

BUCKETS = (8, 16, 32, 64)

def adapter_bucket(rank):
    if rank == 0:
        return 0
    if rank < 0:
        raise ValueError(f"adapter rank {rank} is negative; check checkpoint metadata")
    for limit in BUCKETS:
        if rank <= limit:
            return limit
    raise ValueError(f"rank {rank} exceeds the 64-rank pool; select a verified fallback")

def sleep_timeout(wake_seconds, wake_cost_per_second, resident_bytes, rent_per_byte_second):
    values = (wake_seconds, wake_cost_per_second, resident_bytes, rent_per_byte_second)
    if any(not isfinite(x) or x <= 0 for x in values):
        raise ValueError("use positive finite wake time, cost, resident bytes and rent")
    return wake_seconds * wake_cost_per_second / (resident_bytes * rent_per_byte_second)

assert [adapter_bucket(r) for r in (0, 8, 9, 33, 64)] == [0, 8, 16, 64, 64]
assert sleep_timeout(2.5, 1, 24 * 2**30, 0.4 / (24 * 2**30)) == 6.25
```

In the state-machine harness, issue a graph and a host transfer, then request sleep before either completes. Confirm the rank barrier is not counted as a substitute for stream completion.
Verify that an immutable external constant mapping can outlive a session while transient adapter metadata cannot outlive its lease.

### Acceptance

- `G11-A`: test 20 cycles of Level 1 and Level 2 sleep, overlapping peer activity, graph replay, tensor-parallel collectives and speculative first steps.
- Require fixture residual device allocation <=64 MiB with scratch included; require zero collective, mapping and drafter failures and `G2` parity at the declared precision tier.
- Inject failure into one rank at backup, map, repack and bind. Ensure nobody enters the new epoch or waits forever after another rank abandons it.
- Test incompatible architectures, WDDM/ROCm allocator limits, stale physical registrations, and concurrent slot reuse, not only repeated wake of one unchanged model.
- `G9/G10`: base sentinel and version isolation survive adapter rebind; cold adapter p99 time-to-first-token stays within 2.5× median in the 12-adapter skewed fixture.
