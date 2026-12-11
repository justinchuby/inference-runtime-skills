# Tool-Wait KV Lifecycle and Program-Aware Scheduling Playbook

A workflow is a directed acyclic graph (DAG) of model calls and tools; only nodes whose dependencies are satisfied can run.
This playbook covers laws 1–4 and the scheduler half of `G10`. The [fan-out playbook](fanout-cascade-and-tenant-isolation.md) covers law 5, cache identity, and grammar lifetimes.
All thresholds are initial calibration points unless an explicit gate or lifecycle invariant says otherwise.

## 1. Inventory the pressure before changing priorities

- Record device-resident bytes separately for active, held, soft-held, copying, and reclaimable pages.
- Count host backup bytes, queued copy bytes, storage bytes, restore time, and replay time. Device memory can be free while the transfer link is at capacity.
- Per workflow, trace ready, admitted, running, tool-wait, swapped, and terminal time; use monotonic stamps rather than wall-clock timestamps to order admissions.
- A pause does not finish a workflow. Count completed workflows/s as useful throughput and a replayed token as overhead, even when it saturates the GPU.
- Record time to first token (TTFT), time per output token (TPOT), 99th-percentile queue waits, and the number of copies into/out of each allocation.
- Attribute observed stalls to the critical path (longest dependency chain) before trying to optimize a non-blocking sibling.
- Treat host dynamic random-access memory (DRAM), including pinned pages that cannot be paged out, as a second finite resource.
- High-bandwidth memory (HBM) is the accelerator's fast device memory in the examples; the same ledger can represent a unified pool with different copy costs.

## 2. State records and the four-rung ladder (Law 1)

```text
Turn = {workflow_id, call_id, parents[], t0, ready_at, status, endpoint}
Endpoint = {scope, block_root, committed_tokens, page_ids[], recurrent_id,
            logical_positions, format_id, generation}
Page = {device_slot, generation, active_refs, read_leases, host_copy, disk_ref}
HostCopy = {pinned_range, format_id, generation, ready_fence, status}
```

An active reference prevents eviction by policy; a read lease prevents physical reuse while a copy, GPU kernel, or reader still touches the page.
A block is eligible for reclamation only after its active reference and read lease counts permit it.
Terminal cancellation releases ownership but cannot pretend an outstanding device-to-host copy has completed.

| Policy | Commit action | Resume action | Selection |
|---|---|---|---|
| Hold | Retain active page lease | Resume at endpoint | Short wait, spare capacity; a starting guard is below 0.25× the crossover |
| Soft-Hold | Drop active pin but keep hash; optionally back up dirty tail | Fast device hit or host restore | Medium wait or spare capacity with eviction risk |
| Host/disk reclaim | Start backup; publish copy and retire pages when safe | Restore before decode; prefetch if tool notice arrives early | Long wait, pressure, or low estimated survival |
| Drop and replay | Keep tokens, geometry and metadata; free payload | Re-prefill from deepest valid exact endpoint | Transfer loses to replay, no capacity, or corrupt backup |

```text
on_wait(turn, forecast):
    endpoint = freeze_committed_endpoint(turn)
    if short(forecast) and below_headroom_cap(endpoint):
        return HOLD
    lock_reads(endpoint)
    if backup_worthwhile(endpoint) and reserve_pinned_host(endpoint.dirty_delta):
        fence = copy_on_background_stream(endpoint.dirty_delta)
        publish_after(fence, endpoint.generation, endpoint.scope)
        release_read_leases_after(fence)
    else:
        unlock_reads(endpoint)
    unpin_keep_index_if_present(endpoint)
    return SOFT_HOLD_OR_REPLAY

resume(turn):
    for candidate in [resident_hit, valid_host_record, valid_scoped_disk_record]:
        if restore_and_acquire_ready_lease(candidate, turn.endpoint):
            return restore_recurrent_and_positions(candidate)
    return replay_from_longest_exact_checkpoint(turn)
```

Publish only completed, geometry-matching data. Treat generation mismatch, checksum error, lost copy, and partial write as misses with recorded causes.
Deduplicate already backed-up pages; why pay twice for the same immutable prefix? Publish only the changed tail while leasing its ancestor.
Do not queue a copy that misses the link deadline solely to retain an attractive hash hit count.
Use bounded queues and copy bandwidth limits; prefetch on tool completion notice only when the predicted notice covers a restore and does not starve active decode.

### Transfer, rent, and survival

Let $b$ be attention bytes/token, $L$ tokens, $S_{\rm rec}$ snapshot bytes for recurrent state, $B=Lb+S_{\rm rec}$ total bytes, $\mathrm{BW}$ measured bytes/s on the selected link, and $R_{\rm pf}$ prefill tokens/s.
For pure attention $\rho=(2B/\mathrm{BW})/(L/R_{\rm pf})=2bR_{\rm pf}/\mathrm{BW}$; use $B$ directly when a recurrent snapshot is included.
One-direction restore after async write-through halves the transfer term; include queue wait, decompression, and copy launch if they are visible.
If $\rho<1$, copying is less service work than replay; it is not itself proof that copying wins queueing delay.

| Illustrative payload, 32,000 tokens | Prefill | Payload | Round-trip at 56 GB/s | Transfer/replay |
|---|---:|---:|---:|---:|
| Dense grouped-query attention, half precision, 327,680 B/token | 6,500 tok/s | 10.486 GB | 374.5 ms | 0.0761 |
| Hybrid 49,152 B/token, 24 MiB recurrent state | 18,000 tok/s | 1.598 GB | 57.1 ms | 0.0321 |
| Multi-head latent attention, 35,136 B/token | 24,000 tok/s | 1.124 GB | 40.2 ms | 0.0301 |

The hybrid crossover rises when copy competes with decode. If queued bytes $w=1$ GB and effective share $\mu=0.5$, the reactive hold heuristic $T^*=2B/\mathrm{BW}+w/(\mu\mathrm{BW})$ rises from 57.1 to 92.8 ms.
A tool notice at least $B/\mathrm{BW}=28.5$ ms ahead can hide the restore when the link admits it; the base pressure heuristic is then 57.1 ms.
Use a different measured bandwidth in the interference term if those bytes travel over device memory and not the host link; the scheduler model uses separate link and device measurements in that case.
An economic variant compares $c_{\rm gpu}(2B/\mathrm{BW})$ (cost units) to $T f_{\rm rent}$, with $c_{\rm gpu}$ units per compute second and $f_{\rm rent}$ rent **for this allocation** in units/s.
If per-byte rent is quoted instead, multiply that rate by $B$. E.g., 0.08 compute s at 2 units/s versus 0.04 units/s allocation rent gives a 4 s break-even.
Re-estimate notice and link times from observed distributions; use high-percentile wake times for deadline protection and never charge the same overlap twice.

Soft-Hold survival $P_{\rm surv}\approx e^{-T r_{\rm alloc}/C_{\rm ahead}}$ estimates how many bytes arrive before the entry is evicted; $r_{\rm alloc}$ is bytes/s and $C_{\rm ahead}$ bytes ahead.
At 4 GB ahead, 0.5 GB/s and a 4 s wait, the estimate is 0.607. A practical background-backup trigger is survival under 0.85 when transfer is cheaper.
Threshold ~0.35 can separate likely near-term hits from proactive reclaim if headroom is tight. Values apply to empirically calibrated queues, not a proof of eviction time.
Windowed or tagged least-recently-used (T-LRU) scoring, or marginal token worth $w_i=(p_i-p_f)(h_i+1)/(\ell_i+2)$, can improve retention.
Here $p_i$ is current prefix tokens, $p_f$ deepest retained fallback tokens, $h_i$ useful hits and $\ell_i$ lookup opportunities. E.g., 2,048 versus 1,536 tokens and 3 of 10 lookups scores ~171 marginal tokens.
Keep that ranking separate from cross-pool saved compute seconds per byte. Magnitude has a device/host ledger and no native disk prefix serialization at audited `e78a15f9`.

### Hybrid checkpoints and templates

- Attention can read a retained shorter prefix, but Gated DeltaNet (GDN), Kimi Delta Attention (KDA), or Mamba2 recurrent state includes *all* updates through its checkpoint endpoint.
- Look up a joint endpoint valid in both attention and recurrent pools (`forkable_at`); align storage/checkpoint grids or perform an explicit state copy. Never truncate a pointer to "undo" a recurrent update.
- Emit `user_turn`, `pre_think`, and `post_tool` semantic checkpoints. `U+E000` synthetic renders probe last-message, last-user and next-turn divergence. Scan tokenizer boundaries; a literal sentinel is not a user-visible marker.
- Some chat templates strip previous reasoning markup or rewrite role markers; compare actual rendered tokens, not raw strings. Normalize volatile billing headers only if the harness contract identifies and removes them **before** tokenization.
- Basalt additionally captures system/tool root, media prefix, media end, and stable history before trailing reasoning directives. Strata adds geometric thinning and near-tail snapshots at existing chunks, avoiding extra chunk splits.
- For $L$ tokens, expected divergence probability $P_{\rm div}$ and uniform replay distance $\Delta/2$, extra costs are roughly $LS_{\rm rec}T_{\rm hold}\lambda/\Delta$ plus $P_{\rm div}\Delta/(2R_{\rm pf})$, where $\lambda$ charges compute seconds per byte-second.
- Minimizing gives $\Delta^*=\sqrt{2LS_{\rm rec}T_{\rm hold}\lambda R_{\rm pf}/P_{\rm div}}$. At 32,768 tokens, 8 MiB state, 5 s hold, $10^{-12}$ rent, 8,000 tok/s and 0.25 divergence, choose about 297 tokens before snapping to supported chunk boundaries.
- At zero divergence omit periodic checkpoints rather than divide by zero. Do not evict reachable semantic checkpoints to fit a nominal periodic grid.

## 3. Offload-first stability (Law 2)

Set $\rho_{\rm eff}=\rho_0(1+m\kappa)$, with $\rho_0$ base compute utilization, $m$ miss fraction, and $\kappa=C_{\rm miss}/C_{\rm turn}$, miss service time relative to one unmissed turn.
At 80% compute usage and 50% misses with replay as costly as the turn, $\rho_{\rm eff}=1.20$: backlog cannot clear. At 5% relative host-restore cost it drops to 0.82.
Fair interleaving grows paused contexts; if $N_{\rm prog}\bar B$ (workflow count times mean paused bytes) exceeds available HBM, $m$ can approach 1.
The reported `B16` collapse was 14× under a thrashing workload, not a prediction that every out-of-memory case has that speedup or slowdown.
Reduce miss penalty before increasing concurrency. Asynchronous host write-through can make restores 10–30× cheaper than replay on the cited class of links, but measure busy copy streams and pinned-page limits.
Backpressure new programs if either compute service or transfer queue becomes unstable. Prefill recurrence under pressure may amplify both.

## 4. Critical-path scheduling and monotonic swap (Law 3)

Program-Level Attained Service (PLAS) sums GPU service across one workflow; ATLAS-style service charges the longest ancestor path plus this call's own service.
Charge **actual execution**, not time waiting on a tool. For parent paths of 120 and 300 ms plus 50 ms local service, critical-path attained service is 350 ms.
Avoid per-call shortest-remaining-time: a short leaf beside a sibling blocked for 15 s can have no effect on workflow completion.

```text
on_model_quantum_done(call, elapsed_ms):
    call.self_service += elapsed_ms
    program[call.workflow_id].service += elapsed_ms
    call.critical_service = call.self_service + max(parent.critical_service, default=0)

pick_ready():
    if aged_ready(25 seconds): return oldest_aged_fifo()
    tier = lowest_nonempty_service_bucket()
    pool = oldest_eligible(tier, limit=64)
    return max_prefix_match(pool, ties="oldest first")
```

Use around four multilevel feedback queue (MLFQ) service buckets, e.g. doubling `250/500/1000 ms` boundaries, or calibrated `250/1000/4000 ms` boundaries. These are presets, not identical policies.
Do not preempt a GPU instruction stream mid-quantum; yield at a committed decode step or prefill chunk.
Longest-prefix matching is only a comparison **within** a bounded FIFO cohort, never a global scan. Promote old work at 20–30 s independently of prefix temperature.
`B17`: unbounded LPM caused roughly 7× higher cold p99 TTFT in the cited context; `B18`: leaf-first priority loses to program scheduling on dependency-heavy traces.
Basalt `preempt_for`: when a slot is refused on growth, evict the **youngest eligible** slot younger than the starved one; when capacity frees, restore the **oldest** swapped before admitting more.
Use admission `t0` for that comparison, not most recent token time. Preserve `t0` across a swap. If the only victim is older or not copy-safe, protect it and backpressure the new work.
Record swaps-to-restore progress; add hysteresis to watermarks and reserve enough for the oldest eligible restore. Reversing either ordering can create a swap oscillation (`B19`).
Use pinned slabs with bulk copies: Basalt's custom allocator avoids `construct` so contiguous trivial state copies use a bulk `memmove` (112 MiB in 4.4 ms versus 31 ms in the cited N1X measurement).
On Windows, account for locked page totals instead of setting an ever-growing process working-set floor; Basalt's ledger uses a 512 MiB slack band (`66240297`).

## 5. Decode-safe chunking and cooperative yield (Law 4)

Model hybrid batch step time as $B_{\rm dec}/\mathrm{BW}_{\rm mem}+2P_{\rm active}C/F$, with decode bytes $B_{\rm dec}$, measured memory bandwidth $\mathrm{BW}_{\rm mem}$, active parameters $P_{\rm active}$, prefill tokens $C$, and effective operations/s $F$.
For TPOT objective $T_{\rm SLO}$, $C^*=\lfloor F(T_{\rm SLO}-B_{\rm dec}/\mathrm{BW}_{\rm mem})/(2P_{\rm active})\rfloor$.
At 12 ms target, 4 ms decode floor, 800 TFLOP/s and 10 billion active parameters, cap at 320 tokens and choose 256 on a 256-token canonical grid.
If the floor already exceeds target, don't insert a prefill chunk; reduce decode contention or explicitly reserve a fairness quantum under a different service contract.
Use p99 floor rather than peak specs if a tail objective matters. Verify by stepping around each boundary with real disjoint and overlapping traces.
At a completed chunk, `BYIELD` parks committed partial KV and recurrent state before allowing a follow-up short request when $2L_{\rm short}\le L_{\rm long}$.
For 128 versus 512 remaining tokens, yield. For 300 versus 512, continue this chunk schedule. Reapply aging when a long job keeps yielding.

```python
from math import floor

def grid_chunk(objective_s, decode_floor_s, operations_per_s, parameters, grid):
    if min(objective_s, operations_per_s, parameters, grid) <= 0 or decode_floor_s < 0:
        raise ValueError("use a positive objective, throughput, parameter count and grid")
    available_s = max(0.0, objective_s - decode_floor_s)
    tokens = floor(available_s * operations_per_s / (2 * parameters))
    return tokens // grid * grid

assert grid_chunk(.012, .004, 800e12, 10_000_000_000, 256) == 256
assert grid_chunk(.012, .013, 800e12, 10_000_000_000, 256) == 0
```

In dispatch add measured launch and scheduler overhead to `decode_floor_s`. Pause only after recording `yielded_at` and publishing the endpoint fence.

## 6. Source map and acceptance

- vLLM V1 `db95b5286215`: `FreeKVCacheBlockQueue` retains hash after refcount hits zero; default recompute is not automatic host swap, connector must publish actual storage.
- SGLang `3092157af1f8`: `HiRadixCache` and `UnifiedRadixCache` span HBM, pinned host, and file/remote transports; `StateCost` scores recurrent checkpoint loss.
- vLLM `HybridKVCacheCoordinator` intersects cached attention blocks and `Mamba` snapshots; `#27098` aligns or inserts explicit copy at an unaligned chunk boundary. MLX-LM `PromptTrie` uses trim for causal state but preserves hybrid boundary snapshots.
- Basalt `67254b82` / `43e47bd0`: monotone swapping, cooperative yield, scoped SHA-256 disk entries with time-to-live and a no-store path.
- RustingStrata `fb3a3d35`: `.stratapc` stores typed geometry and scoped identity; reject records with wrong codec, shape, endpoint, or scope before allocation.
- Strata `7db50583`: 100K-token conversations swapped in 1.1 s versus 30 s replay in one fixture; preserving last-user checkpoint improved edit/regenerate latency by 33.1%.
- TensorRT-Edge-LLM `29c57ac9`: 6.4× on 20 sequential trajectories (1,007 turns) with tree multi-token prediction, quantization and prefix reuse; not a concurrent scheduler result.
- `G10` fixture: 64 workflows, 1–30 s tool waits, four-way fan-out, 128K context mix, 10% cold prefixes, 32 schemas and 12 skewed adapters under ~92% HBM utilization.
- Compare first-come first-served, unbounded prefix-first, program scheduling without backup, and the full offload-first design. Graph the miss penalty against $\rho_{\rm eff}$ and report workflow completion, not only tokens/s.
- Require $\rho_{\rm eff}<0.95$, cold-prefix and minority adapter p99 TTFT at most 2.5× median, decode p99 TPOT within 1.05× objective, grammar memory within 1.1× cap, and zero swap oscillations.
- Inject cancelled transfers, completions at eviction time, recurrent interior edits, disk checksum faults and slow host links. Preserve cold correctness and bounded host memory under every failure.
