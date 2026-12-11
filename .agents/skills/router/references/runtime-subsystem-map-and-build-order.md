# Runtime subsystem map and build order

Starting a new runtime is different from optimizing an existing one.
First make one small, exact request observable; then add ownership,
concurrency and speed. Each stage below has a usable boundary and a negative
control. Advance only when the boundary is correct for the declared scope.
See the [capacity worksheet](capacity-and-roofline-feasibility-worksheet.md)
before committing to a target device or overlap schedule.

## First 20 minutes

**No runnable engine or parity witness:** start with a local, tiny fixture
with known tensors, a fixed vocabulary and a teacher-forced ID sequence.
Save rendered input and the first finite logits. Follow the
[Day-0 checklist](../../../../docs/checklists/new-model-bring-up.md) before
adopting a fast backend.

**Runnable engine:** save `baseline.json` with workload, model and build
identity, supported modes, target metric and numerical policy.
Record actual dispatch, phase, stream and device completion intervals;
union intervals on the same timeline before classifying a launch bubble.
Capture a fixed-ID parity trace and usable tier budgets. Read the
[capacity worksheet](capacity-and-roofline-feasibility-worksheet.md),
then route on evidence; mark missing counters `unmeasured`.
Do not choose a bandwidth symptom simply because decode is slow.

## One-page flow and ownership

```text
bytes -> loader -> checked tensor views
config -> parser -> immutable model plan --+
messages -> text input -> token IDs -------+--> forward <--> state arena
                                         batch plan ^          |
credits -> admission -> scheduler -----------------+          |
                                                logits -> sampler
                                committed IDs <----+        policy state
                                     |
                           frontier detok/stop -> client
```

Quantization changes the loader/forward representation, not the tokenizer or
client contract. Backend kernels implement the forward boundary without
owning request lifetime. A state owner may read staged values only under
the plan's visibility rules; a request's published output follows a commit.

## Stage 1 · Safe container loader (G20)

- **Input:** byte source and manifest with declared format, endianness and file size.
- **Output:** checked `TensorView` records with logical axes, dtype, range, stride, alignment, alias owner and release handle.
- Validate metadata lengths, arithmetic, offsets and supported container/format versions before materializing or allocating.
- Bound reads and allocations; disallow arbitrary object deserialization. Keep conversion and trust boundaries explicit.
- **Exit:** a tiny known tensor loads exactly; truncated, oversized and incompatible metadata are refused without partial activation.
- **Trap:** mapping a file can reserve an address range without making pages resident. Do not report mapping size as measured physical peak.

## Stage 2 · Strict config parser

- **Input:** model and generation config, tokenizer metadata, and import contract.
- **Output:** immutable `ModelPlan` with ordered layer/visit kinds, dimensions, type/layout rules, positional and norm parameters, alias mappings and capabilities.
- Resolve nested/legacy aliases or refuse incompatible values; do not substitute a different model's defaults.
- Require every source tensor to have a declared import outcome.
- **Exit:** canonical configuration is reproducible and conflicting aliases fail before device allocation.
- **Trap:** a successful file parse is not a correct architectural interpretation.

## Stage 3 · Tokenizer and template (G15)

- **Input:** message structures, controlled template settings and tokenizer revision.
- **Output:** exact rendered bytes, token IDs, special-ID ownership, end controls and index/position inputs.
- Check raw prompts and wrapped conversations with distinct beginning-of-sequence (BOS) owners.
- Treat user text as content rather than permission to mint role-control IDs.
- **Exit:** exact reference bytes/IDs across multilingual, whitespace, tools and thinking fixtures; raw fixed IDs are replayable.
- **Trap:** making a wrong token stream faster invalidates all downstream accuracy and performance comparisons.

## Stage 4 · Scalar golden forward (G16/G17)

- **Input:** `ModelPlan`, verified tensor views, fixed tokens, absolute positions and visibility mask.
- **Output:** shaped stage probes, logits, and append-only pending state updates.
- Start with embedding, root-mean-square norm, positional transform, attention or recurrence, feed-forward and readout, in architecture order.
- Run a real-size layer and a real-model teacher-forced cohort after the toy fixture.
- **Exit:** first-token logits and continuation probes agree; positional and numerical boundaries have red controls (G17).
- **Trap:** do not reuse an optimized operator as its sole reference.

## Stage 5 · KV and recurrent state arena

- **Input:** request and generation identity, cache/prefix key, position plan, and pool quota.
- **Output:** state leases with page/ring handles, valid ranges, visible positions, recurrent banks and last-use events.
- Keep staged and committed ranges distinct. Recurrent rollback needs a valid snapshot or replay, not an attention-cache offset decrement.
- Poison freed buffers in a test and require ordered invalidation/reset before reuse.
- **Exit:** cached continuation matches cold replay across wrap, chunking, cancellation and partial commit.
- **Route:** [radix KV and SWA](../../../../skills/common/radix-kv-prefix-and-swa-caching/SKILL.md) and [hybrid state](../../../../skills/common/hybrid-recurrent-and-sparse-attention/SKILL.md).

## Stage 6 · Continuous batching scheduler

- **Input:** admitted requests, token/state budgets, deadlines and capability groups.
- **Output:** explicit `BatchPlan` mapping each row to `(request,generation,position,visibility,output_owner)` and dependencies.
- First schedule a single sequence, then ragged prefill and decode, then optional verify trees.
- Mask inactive rows by validity; don't let a fused launch read freed slots.
- **Exit:** solo, batched and resumed execution preserve each request's declared results; long prompts cannot silently starve admitted decode.
- **Route:** [liveness and arenas](../../../../skills/common/liveness-safe-graph-fusion-and-arenas/SKILL.md) and [async pipeline](../../../../skills/common/zero-bubble-async-pipeline-and-sampling/SKILL.md).

## Stage 7 · Sampler and grammar mask

- **Input:** eligible logits, token history, per-request random state, grammar state, and ordered processor configuration.
- **Output:** chosen IDs and provisional policy state transitions, or an actionable no-legal-token error.
- Get deterministic greedy tie order first; mask illegality before sampling.
- Preserve request-keyed RNG and history independent of batch scheduling.
- **Exit:** exact tiny grammar/token-mask witnesses, repeatable seeded sampling, rollback of unselected branches.
- **Trap:** committing grammar or RNG from every verified draft branch changes behavior under speculation.

## Stage 8 · Frontier streaming detokenization and stops

- **Input:** ordered committed IDs plus the tokenizer and stop/think/tool policy.
- **Output:** safe-to-publish bytes and structured events with finish cause.
- Hold back incomplete UTF-8 bytes and possible stop prefixes. Process only new frontier input.
- Distinguish end token, stop string, max length, cancellation and parser error.
- **Exit:** stream and batch agree for arbitrary chunk boundaries, including a stop split across multiple tokens.
- **Trap:** emitting speculative IDs or rescanning the entire reply per chunk is not an efficient streaming contract.

## Stage 9 · Credit-admitted serving loop (G19)

- **Input:** parsed request, quota/credit bounds, cancellation, deadline and transport backpressure.
- **Output:** stable request lifecycle and ordered response events, with documented usage and terminal reasons.
- Budget credits before scheduling: KV, recurrent banks, media, staging and in-flight work.
- Drain accelerator ownership through completion fences on client disconnect; don't reclaim a still-live slot.
- **Exit:** open-loop overload keeps memory bounded; canceled slots recycle only after their last consumer; another request's bytes/IDs cannot leak.
- **Route:** [memory arbitration](../../../../skills/common/memory-arbitration-elastic-kv-and-expert-tiering/SKILL.md) and [agent scheduling](../../../../skills/common/multi-agent-program-scheduling-and-tool-wait-kv/SKILL.md).

## Stage 10 · Calibrated quantization (G18)

- **Input:** pinned full-precision weights, data/seed provenance, accuracy budget and backend format capabilities.
- **Output:** versioned packed tensors with scale/zero-point metadata, calibration receipt and applicable scalar decoder.
- Match optimized implementation to the same packed bytes before judging quality loss against a higher-precision reference.
- Validate partial blocks, rounding, saturation and long-context quality with the deployed layer mix.
- **Exit:** agreed G18 numerical/task thresholds at the requested capacity, not just a smaller container.
- **Route:** [matmul and quantization ladder](../../../../skills/common/m-regime-matmul-and-quant-ladders/SKILL.md).

## Stage 11 · Platform ISA kernels

- **Input:** validated operator descriptors, device/driver capability, physical strides, stage budgets and measured shape distribution.
- **Output:** eligible launch, completion event and kernel/binary receipt; unsupported contracts fall back explicitly.
- Change one observed bottleneck; preserve output type, aliasing and ordering.
- Verify neighbors, cold backend traffic and end-to-end latency; leave known-negative paths off.
- **Exit:** pass the [five gates](../../../../skills/common/five-gate-verification-and-negative-results/SKILL.md) on the intended shape and serving workload.
- **Route:** [kernel engineering lab](kernel-engineering-101.md), then the matching platform skill.

## Interface ABI (application binary/interface contract) checklist

| Boundary | Invariant that must cross it |
|---|---|
| Loader → plan/forward | Typed storage span, endian/codec policy, alias owner, physical stride and release fence. |
| Text → forward | Model/tokenizer identity, exact ID sequence, absolute positions and control-ID policy. |
| Scheduler → forward | Row ownership, visible keys, output owner and each state producer's readiness event. |
| Forward → sampler | Logit semantics, row/ID correspondence, type, completion event and model generation. |
| Sampler → state and readout | Commit ID, accepted ancestry, stop policy and staged-work retirement. |
| Arena → admission | Concrete credits, pending retirement, committed leases and physical high water. |
| Client → serving | Stable lifecycle, cancellation identity and bounded outstanding output. |

Put ownership and generation checks in the boundary, not in a comment on a
kernel. Empty or unsupported paths should not return success-shaped results.
Use generation tags to distinguish a reused slot from the request that
previously owned it. A fence establishes readiness or retirement, not identity.

## Integration order and evidence

Start with one fixed batch and one next token. Then keep a scalar cached
continuation and compare to cold replay, choose one serving workload,
and verify admitted concurrency. Add dynamic layers or quantized formats
as separate typed contracts before adding more launch specializations.
The [block atlas](model-architecture-to-engine-atlas.md) explains how to
derive a per-block plan rather than copying all the fields from one model.

TensorFold's `startup-receipt.md` motivates measuring each startup stage
through first completed work, not one loader timer.
llama.cpp `docs/development/HOWTO-add-model.md` emphasizes weight transforms
and configuration handoff. LiteRT-LM `runtime/components/` separates
tokenization, stopping, templates and constraints.
These support the boundaries here; they do not prescribe one layout or API.

When blocked, name the exact interface that lacks evidence. If a candidate
needs a reordered lifetime or new graph path, rerun the affected dependency
stages. A passing kernel microbenchmark never repairs an invalid earlier
contract.
