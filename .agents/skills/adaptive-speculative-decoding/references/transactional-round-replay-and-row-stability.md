# Transactional speculative round replay and row stability

Use this reference when an already-correct speculative path pays several
host waits per round or when a faster short-width verifier changes output.
For the broader choice of drafter and controller, see
[the drafter and controller matrix](drafter-and-controller-matrix.md).

## Split the correctness targets before fusing

- **Greedy parity:** a batched verify row must make the same decision as
  sequential decode at the same prefix, including the rule for ties.
- **Sampling-law parity:** proposal construction, acceptance and residual
  sampling must preserve the target distribution with its actual mask and filters.
- **Seeded replay:** a stronger promise also preserves the serial RNG draw
  order and next committed state. Specify this separately from sampling law.
- **State parity:** the next decode after commit must see precisely the cache,
  position, recurrent state, constraint state and emitted prefix chosen by the round.
- **Fault parity:** failed execution must not publish partial state or permit
  still-running work to access recycled backing.

A near-identical tensor can still flip argmax, change a top-p membership, or
move a uniform draw across a probability boundary. Every claim needs a
decision-level oracle in addition to an arithmetic comparison.

## Replay the round as a transaction

1. Freeze execution inputs and the generation of every writable allocation.
   Select depth and proposal source from the state available before the draw.
2. Run draft and verify over that immutable logical prefix. Copy-style
   proposals can skip model drafting, but target verification still applies.
3. Produce a decision, with enough information to select the verified state.
   A chain can encode a prefix compactly. A tree needs ordered accepted row
   IDs or an equivalent path through its actual verify layout.
4. Prepare every state leaf for that same path. Commit under one generation
   only after all required writes complete. Keep rendered output private
   until the decision is committed.
5. If a stage declines before execution, route the untouched request through
   the reference path. If work has started, check completion and restore
   before replaying. An unknown completion quarantines the allocation.

Suggested receipt fields:

| Field | Invariant |
|---|---|
| Request slot, generation, allocation identity | A late device result cannot commit after slot reuse or cache replacement. |
| Ordered accepted verify rows | Valid for this layout, under the same ancestor and mask rules used to evaluate the rows. |
| Consumed input count, emitted output count | Measured independently when the last emitted token is pending its target forward. |
| Accepted draft count, next pending token, stop reason | Account for a rejection correction, an all-accept bonus and stop inside a candidate prefix. |
| RNG advance and counter after commit | Advance only for draws committed according to the target mode. |
| State publication epoch | KV, recurrent, convolution, index and draft-history cursor refer to the same committed version. |
| Actual route and fallback reason | Separate admitted, attempted, committed and recovered native rounds in benchmark receipts. |

These are semantics, not an ABI template. For example, proving a common
epoch is insufficient without a completion fence and ownership agreement.
Record the producer and last possible writer of each tentative extent.

## Recover mixed state without copying the whole history

- Append-only KV can generally retain a shared immutable prefix. Stage
  writes in a fresh tail and expose the accepted rows after completion.
  Sliding or circular overwrite requires a saved overwritten span or a
  separate physical version. Moving a cursor alone cannot recover old bytes.
- For recurrent state, select the final captured state for an all-accept
  round. On a shorter prefix, restore its state from a captured version or
  replay the accepted transition tape from the input state. Pair it with
  the correct convolution tail at the same position.
- Draft history, auxiliary index state, masks, grammar state and position
  metadata can advance differently. Resolve each against the same accepted
  path and publish together.
- If a batched state update changes kernel choice with the number of rows,
  qualify every eligible keep count against a clean sequential replay.
  When needed, compute separate prefix-sized projections and select the
  accepted result. Account for that extra work in the end-to-end result.

[MTPLX recurrent commit and proof](https://github.com/youssofal/MTPLX/blob/3657ab9c106bcea5ec00a9b6b76f9f363c34407b/mtplx/round_program.py#L583)
and its [typed decision and epoch fields](https://github.com/youssofal/MTPLX/blob/3657ab9c106bcea5ec00a9b6b76f9f363c34407b/mtplx/engine/contracts.py#L1119)
are source examples.

## Admit short-width kernels by semantics and geometry

For strict same-seed or greedy parity, compare each batched row with the
serial kernel's work partition and arithmetic order. Row count, alignment,
quant group and target ISA can all change the reduction. Admit a specialized
kernel only after a representative proof for that hardware and signature.
Keep a safe fallback for unsupported shapes or failed exactness checks.

A shared activation cache can improve small-width affine-quantized products.
For weights encoded as `w = scale * code + bias`, the group contribution is
`scale * dot(code, x) + bias * sum(x)`. The second reduction does not
depend on the output row. Compute it once per activation row and group or
lane slice when a table wins against inline recomputation. Preserve
reduction order when comparing the two variants. The table adds scratch,
traffic and often a launch, so benchmark the full verify round at adjacent
widths and under cold-cache rotation.

Keep two gates. Compare the optimized variant with its inline counterpart
to validate the hoist itself. Compare both with the production reference to
find row-count-sensitive arithmetic. Use a perturbed positive control to
show the parity harness can detect the defect it claims to catch.

[MTPLX row-stable routing](https://github.com/youssofal/MTPLX/blob/3657ab9c106bcea5ec00a9b6b76f9f363c34407b/mtplx/row_stable_verify.py#L446)
and its [opt-in cross-row affine-4 experiment](https://github.com/youssofal/MTPLX/blob/3657ab9c106bcea5ec00a9b6b76f9f363c34407b/mtplx/verify_crossrow.py#L48)
show the two distinctions.

## Tune depth against full round cost

For depth `d` and conditional acceptance probabilities `a_i` measured only
when position `i` was actually tested, an uncapped chain with one
correction or bonus per round has

```text
expected_commits(d) = 1 + sum(j = 1..d, product(i = 1..j, a_i))
expected_rate(d) = expected_commits(d) / measured_round_time(d)
```

Clamp the numerator and candidates at remaining-token, stop, context and
verified-kernel limits. Include draft, verify, commit, control synchronization
and realistic fallback cost in the denominator. For a rejection after
position `k`, count the tested rejection and leave later observations
unchanged. Context buckets prevent short-context samples from making a
wide long-context verifier look artificially cheap.

Warm or reconfirm candidate widths before using a first-round cost to
reject them. Retest stale widths periodically and after phase changes.
Cross-request priors may share bounded statistics across compatible
hardware, model, tokenizer, sampler and backend configurations. Never
share a sampling stream or cache cursor through controller state.
Evaluate deterministic lookup as a point-mass proposal with exact target
correction, and include misses and backoff in its observed throughput.

[MTPLX finished-round observations](https://github.com/youssofal/MTPLX/blob/3657ab9c106bcea5ec00a9b6b76f9f363c34407b/mtplx/adaptive_ev_depth.py#L1526)
and [lookup-versus-MTP selection](https://github.com/youssofal/MTPLX/blob/3657ab9c106bcea5ec00a9b6b76f9f363c34407b/mtplx/adaptive_ev_depth.py#L1670)
are opt-in source examples.

## Verify and benchmark

- Use a plain target oracle with fixed prefixes at all-accept, every first
  rejection position, stop inside the draft, and a correction pending
  its input forward. Test tree siblings and wrong epoch or stale slots.
- Compare the chosen state with clean sequential replay, including the
  next step's output. Test a wrap or capacity boundary and an injected
  execution or completion failure before enabling reuse.
- For seeded replay, force probability boundaries that expose FP32 and
  FP64 differences. Ensure fallback uses the same random draws and
  advances the committed RNG only once.
- Report warmed, interleaved end-to-end token timing with the same
  checkpoint, sampler, precision and context. Include committed tokens
  per round, time per round, route coverage and decline reasons.
- Treat fewer host reads, GPU dispatches or KV bytes as intermediate
  evidence. Confirm that the same end-to-end workload improved with the
  controller enabled and with the expected mix of proposal sources.

## Negative results that change the build order

- **Fewer command buffers can lose on short turns.** MTPLX reported
  185.6 versus 185.7 tok/s on a physical M5 Max for one versus two
  buffers, with about 430 ms more recording and sealing per capacity
  bucket for a 256-token prompt. Keep the split route available until
  long-turn gains repay actual setup costs on the target. [Upstream ablation](https://github.com/youssofal/MTPLX/commit/a553d532)
- **Moving compute to a new seam can add a wait.** A dedicated Flash-Next
  recurrent commit replay passed the tested bitwise gate but was disabled
  after an upstream round-time regression of 0.3–0.6 ms. Inspect where
  evaluation now waits and which resources it holds before expecting a
  benefit from the lower launch count. [Upstream rollback of the default](https://github.com/youssofal/MTPLX/commit/9a40d11c)
- **Queue progress is local.** A faster queue's larger serial does not
  complete another queue's work; use explicit ordering or per-flight
  completion proofs. When an engine also uses a framework's queue,
  qualify error teardown and owner retention across both. [Upstream queue fix](https://github.com/youssofal/MTPLX/commit/49611f6f)
- **Passing singleton replay does not qualify multi-stream mutation.**
  Verify different accepted counts and ordered paths per slot using
  shared batches. Check that an inline operator does not desynchronize
  the outer cohort protocol. [Upstream batched replay correction](https://github.com/youssofal/MTPLX/commit/99138cb4)
