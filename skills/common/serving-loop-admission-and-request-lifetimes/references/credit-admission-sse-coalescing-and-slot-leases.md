# Credit admission, SSE flush policy and slot leases

Use this playbook with the [serving loop skill](../SKILL.md).
The [wire checklist](../../../../docs/checklists/serving-api-semantics.md) owns the meaning of emitted events.
This reference owns resources, time and the transfer of ownership between actors.

## Instrument the boundaries first

| Stage | Owner | Timestamp and independent queue |
|---|---|---|
| Ingress | HTTP/gRPC event loop | First body byte, last body byte, parse completion |
| Preparation | Bounded CPU pool | Enqueue, dequeue, tokenize/template/media completion |
| Admission | Scheduler actor | Requested vector, refusal or grant, arrival age |
| Target step | Device submitter | Launch, completion, accepted-token count |
| Sendability | Incremental parser | Parser accepted bytes, complete sendable delta |
| Egress | Connection writer | Ring enqueue, frame ready, socket write completion |
| Observation | Client | First content event, subsequent gaps, terminal or EOF |
| Retirement | Lifetime owner | Cancel request, last fence, physical reclaim |

Use monotone clocks within each process.
Cross-process timestamps need a calibrated offset and uncertainty or matched span round trips.
Client measurements include network delays; never subtract an unsynchronized server timestamp.
For each queue record depth in its physical unit and remaining deadline slack.
Mark prefixes and media hits so a changing cache mix cannot counterfeit a host improvement.
Track normal finish and cancel populations separately.

## Resource budgets and Little's Law

Use capacities per device, backend and tenant, with global limits in the same transaction:

```text
available[i] = cap[i] - granted[i] - quarantined[i]
grant = every(need[i] <= available[i])
        and every(need[i] <= tenant_available[i])
        and expiry_is_feasible(request)
```

In this accounting `granted` excludes bytes moved to `quarantined`; never charge them twice.
An error before the transaction commits grants nothing.
Represent `queued_tokens` as estimated prompt work plus reserved output work until dispatched.
If you instead charge remaining work across execution, name that metric differently and update it at each commit.
`input_bytes` counts retained request bytes after the ingress limit; expansion has its own bounded charge.
`kv_bytes` includes reserved output growth, pages, cache groups and side state.
`pinned_bytes` includes input staging, output slabs and transfer registrations with live backing.

| Quantify | Calculation | What changes it |
|---|---|---|
| KV pages | `billable_tokens = page_tokens * ceil(reserved_tokens/page_tokens)` | Exact prefix leases, page rounding, sliding layer caps |
| KV bytes | `sum(group_billable_tokens * group_bytes_per_token) + recurrent_bytes` | Different per-group shapes and scale storage |
| Input bytes | `retained_payload + admitted decoded working set` | Streaming body, token/media expansion |
| Work tokens | `prompt_estimate + reserved_output - dispatched_or_discarded` | Credits returned by scheduler, not socket progress |
| Pinned bytes | `stage_in + stage_out + rounded_transport_buffers` | Double buffering, allocator and MR granularity |

For prefix sharing charge backing once to its owner and retain independent reference/tenant quotas.
Never use reclaimable unused reserve as available by reading two asynchronous snapshots.
Check budgets before enqueue, before growing buffers, and after re-estimating actual token count.
If an upgrade fails after a valid reservation, pause at a legal boundary or use the documented capacity termination policy.
Keep memory for cleanup and reporting outside data admission.

Little's Law relates steady-state mean occupancy `N = lambda * W` for a stable population.
Use **admitted**, not offered, arrivals per second if modeling leases.
`W` is mean time from admission until credit release for each resource.
For weighted resources, mean bytes are `lambda * E[integral of bytes(t) over residence]`.
At 50 requests/s, 120 ms of KV holding time and 64 MiB per held request, expect 6 requests or 384 MiB on average.
A further 30 ms of full-size drain adds 1.5 requests or 96 MiB on average.
For request-size/time correlation use the joint expectation, not the product of means.
Neither estimate sizes p99 bursts; replay measured arrivals and durations to choose headroom.

### Reject and recover before device work

| Condition | Status before headers | Required behavior |
|---|---|---|
| Invalid schema or unsupported feature combination | `400` | Give a stable field-level error; retry unchanged will not help |
| Static body/decoded payload or size limit | `413` | Explain the limit and dimension |
| Temporary tenant or healthy-service capacity limit | `429` | Return the limiting dimension where safe and an honest `Retry-After` |
| Unready model shard, failed dependency, quarantined worker pool | `503` | Do not accept work at a false readiness state |
| Deadline or failure after stream headers | Already committed | Emit documented error if possible, otherwise close and log |

When providing a delta-seconds retry hint, base it on replenishment and drain observations, rounding up.
Clients should jitter retries to avoid synchronized bursts.
Disallow queued data waiting forever for a lease; expire requests that cannot meet a bounded deadline.
Apply size prechecks before buffering large bodies and reserve upgrade space before expanding them.
Keep the scheduler available for the requests it has already promised to serve.

## SSE coalescing without first-token delay

The parser owns the text frontier, UTF-8 completeness and tool-call ordering.
The coalescer accepts only deltas the parser has committed as sendable.
Do not start a coalescing timer on a raw model token or reset it for each new delta.
The egress thread carries deadline, choice index, event type and byte count with each pending event.

```text
on_sendable(delta):
    if first_visible_for_stream(delta):
        publish_in_order_now(delta)
    else:
        append_with_existing_oldest_deadline(delta)
        flush_when(k_ready_tokens or oldest_age >= 10ms or terminal)
on_terminal:
    flush_ready_in_order()
    publish_terminal_once()
```

If ordered metadata precedes the first content, include it before that content without waiting for a token threshold.
Separate role, content, reasoning and tool deltas where the API requires it.
Combining socket writes is legal even when each logical SSE event must remain distinct.
The 10 ms timer is a scheduling budget, not a guarantee under backpressure.
Disable proxy buffering where supported, check HTTP/2 flow control and measure from the client.

For fixed cost `F` per write and variable cost `v` per emitted byte:
`CPU_seconds_per_second = writes_per_second * F + bytes_per_second * v + parse_cost`.
For steady 0.8 ms sendable gaps, `k=8` normally beats the 10 ms timer.
For 4 ms gaps, the timer wins before eight tokens are ready.
Use the [simulator](../scripts/serving_admission_and_lease_sim.py) to compare a modeled frame/write path with an arrival trace.
Actual SSE frames, `write` calls, transport syscalls and network packets are different counters.

### Slow-reader policy

1. Coalesce on a bounded per-client byte ring, not an unbounded async channel.
2. Reserve space or a dedicated bounded control lane for terminal/cancel operations.
3. Keep the writer independent from GPU submission and make notifications nonblocking.
4. On sustained high water, stop new output work at a safe checkpoint if supported.
5. If the grace window expires, cancel once and drive lease retirement independently of the connection.
6. Cap aggregate ring bytes and open streams, not just each stream.

Do not drop arbitrary frames, progress accounting or partial tool arguments to reduce ring usage.
A socket that cannot accept an error frame may only see truncation; treat that as a distinct client outcome.
Allow the writer to detach from hardware-owned storage by copying bounded sendable deltas into its ring.

## Five states and the drain table

| State | Owner and effect |
|---|---|
| `queued` | Bounded ingress/work credits; no accelerator lease |
| `admitted` | Reservation acquired; slot may exist before any work |
| `running` | Device/transport submissions have captured leases |
| `draining` | No new submit/publication; last-access proof still pending |
| `reclaimed` | Slot and credits have returned once; old generation invalid |

The scheduler serializes cancellation with submission.
A submit gate must either acquire a lease before enqueue or observe the closed gate.
On entry to draining, forbid new generation events; on normal completion permit the already assembled terminal group to drain to the writer independently.

| Trigger | Transition | What must happen before reclaim |
|---|---|---|
| Normal terminal | `running -> draining` | Preserve final wire group; join Graph/DMA/RDMA and any remaining parser or writer lease |
| Client TCP reset | `queued/admitted/running -> draining` | Stop publication; free unsent host frames once their owner drops them; join every submitted lease |
| Timeout | `queued/admitted/running -> draining` | Invalidate target work, send terminal error only if still possible, join hardware leases |
| Peer RDMA loss | `admitted/running/draining -> draining` | Stop new registrations, quarantine affected ranges, prove peer/local access impossible |

With no lease and no submit race, a queued cancellation may drain immediately.
Record graph completion on the replay stream after all graph nodes that touch the address.
For DMA across streams, use per-stream events or a dependency join that covers both the copy and compute users.
For RDMA, a peer notification is not a GPU visibility fence or proof of revocation.
On uncertainty keep the pool quarantined until the transport or context teardown provides the required guarantee.
Generations prevent stale notifications from mutating new metadata; they cannot prevent a stale physical write.
Free pinned and device bytes only after both ownership proofs and backend fences are satisfied.

## IPC serialization budgets

| Boundary | Useful payload | Price before choosing it |
|---|---|---|
| Same-process actor | Request handle, delta records | Queue contention, allocator cost, scheduler-wakeup jitter |
| Framed messages | Typed small metadata, bounded payload | Encoding/decoding, copies, wakeups and version checks |
| Shared-memory ring | Descriptors into leased buffers | Registration/mapping, atomic coordination, wrap and loss handling |

Set a per-message byte cap and a separate per-peer byte cap.
For each boundary, estimate `T = encode + copy/achieved_BW + wake + queue + decode`.
A 32 KiB frame copied twice at 5 GB/s costs about 13 microseconds of bandwidth alone.
If wakeups cost 60 microseconds total, halving copied bytes cannot eliminate the whole boundary.
Reserve a high-priority control lane so cancel and readiness messages cannot queue up behind large media.
Keep payload pointers process-local; use verified ranges, generations and explicit ownership for shared mappings.

## G19 overload and drain soak

1. Record a quiescent worker baseline, workload weights, physical caps and client SLOs.
2. Run open-loop offers below capacity, at the knee, and above it with synchronized bursts.
3. Independently saturate each admission resource, then combine short prompts, large blobs and long outputs.
4. Stall clients at handshake, at first visible content and during tool deltas; preserve independent healthy traffic.
5. Cancel between admission/submit, between submit/completion, and between completion/terminal publication.
6. Include duplicate callbacks, missing peer, withdrawn readiness and worker restart.
7. Drain offers and require expected credit/pool recovery or explicitly accounted quarantine.

Report p50/p99 TTFT, ITL, age, physical reclaim latency, writes and syscalls per useful token.
Record rejects/timeouts separately and report offered-load success, not just successful request throughput.
Keep a red control that returns a slot immediately on disconnect; delayed completion must flag reuse.
A change passes only if the healthy path meets SLO and no stale write, unbounded queue or leaked lease survives.
