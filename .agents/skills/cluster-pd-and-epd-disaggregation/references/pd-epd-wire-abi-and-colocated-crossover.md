# P/D and E/P/D wire ABI and colocated crossover

Start with the [cluster disaggregation skill](../SKILL.md).
This reference models cluster boundaries; it does not prescribe per-device encoder placement.
Use the [advisor](../scripts/pd_disaggregation_advisor.py) for deterministic pricing and the production trace for a release decision.

## Compare systems, not kernels

| Candidate | Include in capacity and latency |
|---|---|
| Colocated unchunked | Prompt and decode interference; useful as a diagnostic only |
| Tuned colocated chunked | Scheduling quantum, KV pressure, preemption and warm prefix behavior |
| P/D | Independent P and D queues, transfer registration/visibility, reserved or idle capacity |
| E plus colocated language | Encoder wait or projection staging, combined language queue |
| E/P/D | Two transfers, three independently loadable pools and encoder cache identity |

Use the same offered arrival trace, prompt/decode length distribution and output quality contract.
Charge all allocated GPUs, including spare capacity held for rollout or failure tolerance.
Label matching model placements and clock/driver/link conditions.
If encoder is on a different resource, report its absolute allocation as well as req/s/GPU.
Measure cold media separately from exact-repeat projected embedding hits.

Define `joint_goodput = count(success && TTFT <= A && TPOT <= B) / (seconds * total_GPUs)`.
Use one offered-load denominator for joint attainment; count rejection, timeouts and unserved offers as failures.
Compute each request's TPOT from first to last token over `N - 1`; label single-token responses separately (no gap).
Also report TTFT p99, TPOT p99 and client inter-token gaps, including the first after a handoff.
Avoid interpolation across two disjoint classes: choose the SLO-feasible operating point for each topology.

For role `r`, effective demand is `rho[r] = lambda[r] / capacity[r]`.
`capacity[r]` must come from the relevant batching, TP and workload, not sum of isolated peak kernels.
For stable queues, `avg_in_role = lambda[r] * mean_residence[r]`.
Peak demand and service variance still drive tails well below unit utilization.
For an illustrative rate bound, `lambda_PD <= min(C_P, C_wire, C_D)`.
With media fraction `f > 0`, `lambda_EPD <= min(C_P, C_KV_wire, C_D, C_E/f, C_embedding_wire/f)`.
If links are shared, use the combined NIC byte load instead of two independent `C_wire` ceilings.
The advisor uses supplied joint attainment and measured phase capacity inputs; it does not turn a queueing formula into a p99 prediction.

### Reservation and client timing

| Choice | Helps | Costs |
|---|---|---|
| Early D lease | Hide lookup, allocation and registration behind P | Ties up D KV before useful decode; stale admission when P stalls |
| Late D lease | Reduces idle D occupancy and speculative allocations | Retains P state longer; can expose D wait and transfer |
| Small revocable D credit | Makes capacity predictable without registering on every offer | Needs expiry, resize policy and accounting for its own queue |

If D renders the first visible token, its wait and needed handoff sit in TTFT.
If P emits the token, transfer may instead appear in the first inter-token gap.
Budget the longest dependency chain, not the sum of spans that overlap.
Use actual D page pressure and P state held time to select reservation timing.
Do not grant large D leases based on a stale global utilization histogram.

## Count the payload before buying a link

Let `h` be logical KV heads, `d` head width, `L` layers, and `n` missing tokens after exact radix reuse.
Dense GQA logical bytes are `n * L * h * d * (bytes_K + bytes_V)`.
For compressed MLA, `n * L * (latent_width + rotary_width) * element_bytes` if both fields use the same representation.
Example: 512 latent + 64 rotary BF16 is 1,152 bytes per token **per layer**, not per full model.
Add scales, page descriptors and transport alignment explicitly.
Apply separate wire replica factors per destination group; deduplicating on disk doesn't mean deduplication on the wire.

For mixed attention and recurrence, use `sum_r(tokens_r * KV_bytes_per_token_r) + sum_s(terminal_state_bytes_s)`.
For each sliding group use the missing intersection of its live logical window and unavailable destination coverage.
Represent wrapped ring order explicitly using absolute positions and valid lengths.
Never send evicted SWA history or truncate a recurrent state to repair a false prefix match.
For GDN (gated delta network) and Mamba, carry state per recurrent layer at the same committed endpoint as KV.
Include a convolution/history tail where that architecture requires it; ensure speculative snapshots have been finalized.

For E/P, count only the projected media rows consumed by P:
`B_E = kept_rows * projection_width * element_bytes + metadata_bytes`.
Send original time/height/width indices, mask and text offsets; positions need not be contiguous after pruning.
Record media hash, preprocessing/projector and layout revision in a scoped namespace.
Example: keeping 576 of 768 rows at 4,096 BF16 elements saves 1.5 MiB before metadata.
Do not count E output as language KV, or put raw media into the KV transport contract.

### Layer-pipelined transfer

For wire group `i`, set `ready[i]` to the actual producer-completion time relative to P start.
Given shared persistent registration/setup `S`, per-group fixed overhead `a[i]`, payload `b[i]`, and sustained rate `W`:

```text
done[-1] = S
start[i] = max(done[i-1], ready[i])
done[i] = start[i] + a[i] + b[i]/W
exposed = max(0, done[last] + visibility_cost - prefill_done)
```

The formula models one serialized lane with setup overlapping P; include any setup that cannot start early in `start[i]`.
Groups cannot transfer before their producers; the last group's copy remains even with a perfectly overlapped middle.
Example: four groups become ready at 4/8/12/16 ms, each needs 2 ms; the tail ends at 18 ms, plus visibility.
The same four groups at 6 ms per copy end at 28 ms, exposing 12 ms after P.
Combine groups if per-send overhead or CPU completion load dominates; avoid unbounded work requests.

Keep bounded byte credits per peer, a bounded bulk chunk quantum and an independent control budget.
Inspect mixed KV/embedding/collective flows: independent queues on a single NIC don't add bandwidth.
Measure achieved link utilization, registration and release time, checksum or copy costs, CPU completion backlog and p99 queue time.
Trace logical cache-miss bytes separately from replicated, retransmitted and padded wire bytes.

## Map logical shards before registering memory

TP shards model state across workers; TP rank is never a universal head index.
Construct a map from logical layer/head or latent range and token interval to source owners and destination consumers.
Choose a canonical source replica for each logical piece.
Prefer one transport copy per destination host and measured local fan-out when the path supports it.

| Source -> destination | GQA | MLA |
|---|---|---|
| Equal TP, equal layout | Validate rank and head map; direct ranges possible | Match latent and rotary layout and partition map |
| Wider P -> narrower D | Gather and reorder owned heads; skip source duplicates | Gather only actually split latent slices; use one canonical rotary replica |
| Narrower P -> wider D | Split head ranges; account for D head replication when TP exceeds heads | Fan out supported latent shards; budget replicated latent/rotary sends |
| Nondivisible or layout mismatch | Use explicit range map and verified conversion, otherwise reject | Can't infer compatibility from total bytes; require supported semantic transform |

Example: eight KV heads at `TP_P=2` and `TP_D=4` sends four heads out of each source rank to two D ranks.
With `TP_D=16` and one head per rank, there are two D consumers per head; unicast wire bytes double.
If a connector supports only integral uniform head tilings, reject widths such as 3 for eight heads.
Pipeline parallelism and cache groups introduce another layer-ownership dimension.
An explicit exchange needs authenticated peer negotiation and versioned layout conversion, not raw RDMA into a guessed offset.

## Wire header and publish rules

| Field group | Required data |
|---|---|
| Envelope | Magic, protocol version, message kind, header/payload lengths, bounded descriptor count |
| Identity | Tenant-scoped cookie, request ID, idempotency key, lease epoch, worker identity |
| ABI | `model_hash`, adapter/weight epoch, `kv_layout_ver`, `rope_abi`, `quant_scale_abi` |
| Geometry | Cache group, logical layers and shards, token start/count/valid tail, byte range and format |
| State | Committed endpoint, prefix identity, ring epoch, recurrent shape, first token and RNG state when needed |
| Media | Encoder/projector versions, input identity, ordering, modality and original positions |
| Integrity | Negotiated authenticated channel, chunk verification as needed, manifest identity |

Treat all lengths and spans as untrusted until checked; see the [loading checklist](../../../../docs/checklists/untrusted-model-and-loader-hardening.md).
Never allow an identity or digest match to substitute for valid geometry.
Use bounded messages and publish only ranges whose transport completion and device visibility are proven.
Validate full coverage of dependencies, tails and recurrent endpoint before publishing the decoder slot.
Do not publish partial transfers across a different request epoch, even if the request IDs match.

### Lifetime through success and loss

1. Source acquires a read lease before exporting a range after the producer event.
2. Destination reserves a write lease and validates the registration lifetime.
3. Submit moves only the bytes authorized by the manifest.
4. Validate completion, acquire visibility and commit the receiver manifest.
5. Drop sender read references after last transport use; hold receiver storage for D on its own fence.
6. On error, stop submitting, discard unpublished data, revoke remote access and drain or quarantine.

Completion messages can be duplicated or reordered; commit must be idempotent and epoch-bound.
If overlapping fallback recompute with a remote transfer, give each attempt its own destination or wait for drain.
An MR (memory registration) cannot be destroyed or reused until both local and remote last-access conditions are met.
Quarantined buffers remain charged until a transport/device teardown proves safety.
Record whether the first visible token was sent; a lost post-publication request cannot be transparently replayed.

## G21 failure-injection matrix

| Injected condition | Expected outcome | Evidence |
|---|---|---|
| Sender stops before first completion | No publish; scoped local recompute if eligible | Zero stale range ready bits |
| Peer loss after partial manifest | No D read of missing state; bounded quarantine | Wire/pool balance and recovered worker baseline |
| Old completion after retry | Old epoch ignored; old writes isolated by leases | No corruption of fresh attempt |
| Cancel during GPU copy | No new scheduling; completion still joined | Cancel-to-reclaim tail and zero reuse |
| Rolling ABI mismatch | Refuse before registration; correct fallback | Stable mismatch diagnosis and parity |
| Head replication or ragged tail | Exact parity or explicit incompatibility | Coverage, byte counts and layer checks |
| Mixed bulk and control traffic | Control progress under full data credits | Bounded peer queue and p99 control delay |
| Cross-tenant duplicate prefix/media | No shared hit or authorized descriptor | Scope-negative controls |
| Client loses link after first token | No silent stream replay | Ordered partial output and recorded reason |

At release, attach traces for feasible colocated and split knees, including failed operating points.
Record model/ABI, TP pair, codec, media mix, prompt/output distribution, link and clock conditions.
Show joint goodput, percentile latency, admission/timeout counts, bytes and visible handoff delay.
Do not ship the split solely because its aggregate tokens/s is higher.

### Detect a false win

If a split's mean improves while D p99 worsens, check early-allocation occupancy and first-handoff ITL.
If the endpoint rejects many long prompts, stratify attainment by prompt length before comparing qualified rates.
If startup/cold media dominates a short run, separate warm and cold cohorts without deleting either from the production mix.
When failure recovery reserves an extra worker, count that worker in the denominator under both serving and drain.
If two policies tie within uncertainty, keep the simpler colocated topology unless a separately measured capacity requirement justifies splitting.
