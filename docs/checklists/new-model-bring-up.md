# Day-0 new-model bring-up checklist

Use before tuning a new checkpoint, importer or execution backend.
The [bring-up skill](../../skills/common/new-model-bring-up-and-golden-parity/SKILL.md)
owns the B0–B9 order and the
[five-gate skill](../../skills/common/five-gate-verification-and-negative-results/SKILL.md)
owns numerical tolerance tiers. Here, `N5.2` means evidence item 2 under
bring-up stage B5, not a second optimization gate.

Work in order. A misrendered prompt can make every later tap diverge.
Use one tiny hand-checkable fixture to validate the instrumentation, then
repeat at **real model dimensions**. Do not equate exact toy results with
checkpoint parity. Record `pass`, `fail`, or `unsupported` for each required
mode. Required unsupported or unmeasured cells block the broader claim.

## N0 · Pin and repeat the reference

- [ ] **N0.1** Save repository and artifact revisions, per-shard digests, config, tokenizer and template digests.
- [ ] **N0.2** Record reference build, operating system, device, storage precision, accumulators, attention implementation, and relevant flags.
- [ ] **N0.3** Save one rendered prompt, fixed continuation IDs, absolute positions, masks and state policy.
- [ ] **N0.4** Run the trusted implementation at least twice with the exact same inputs; report observed spread, worst tap and finite counts.
- [ ] **N0.5** Define exact vs approximate probes and choose the owning quality tier before looking at candidate error.
- [ ] **N0.6** Record separate fresh, continuous and resumed policies; don't pool observations with different state.

**Exit:** a pinned oracle that is itself healthy. Reference drift above the
intended band or unexpected non-finite values is a stop, not an exemption.
Numerical noise is reported alongside the result; do not subtract arbitrary
noise from a candidate failure.

## N1 · Normalize checkpoint configuration or refuse

- [ ] **N1.1** Inventory all architecture fields, layer-type schedule, dimensions, and rotary, norm, attention and token rules.
- [ ] **N1.2** Resolve aliases and nested/legacy fields into one immutable canonical config.
- [ ] **N1.3** Test absent, explicit null, supported alias, conflicting alias and unsupported variant separately.
- [ ] **N1.4** Require positive dimensions, legal head mappings, valid layer indices and model-supported type/layout combinations.
- [ ] **N1.5** Record the source of each default: declared revision, conversion metadata or normative reference behavior.
- [ ] **N1.6** Verify unknown required variants and inconsistent aliases refuse before backend allocation.

**Exit:** the runtime ingests a normalized contract, not an open JSON map.
Use llama.cpp `53b9ff20f` and mlx-lm `29040de` / `d0aa560` as regressions
for silent RoPE base assumptions, nested parameters and null semantics.

## N2 · Establish G15 text-I/O parity

- [ ] **N2.1** Compare rendered bytes before comparing token IDs.
- [ ] **N2.2** Replay raw IDs to bypass tokenizer and rendering code during forward localization.
- [ ] **N2.3** Verify beginning-of-sequence (BOS) is inserted exactly once by the intended owner.
- [ ] **N2.4** Verify raw prompts, assistant marker placement, exact special-token IDs and the entire end-of-generation set.
- [ ] **N2.5** Include multilingual text, code indentation, whitespace, byte fallback and split multi-byte output.
- [ ] **N2.6** Compare stream versus batch detokenized bytes and stop reasons across token/chunk boundaries.

**Exit:** byte and ID parity is independent of model-forward parity.
When text differs but raw-ID replay matches, fix the frontend; do not search
for a math kernel that happens to compensate.

## N3 · Account for every source tensor

- [ ] **N3.1** Export an import table: source name, destination, logical axes, physical strides, type and transform order.
- [ ] **N3.2** Compare source and destination shapes before copying; document transposes, splits and concatenation with index witnesses.
- [ ] **N3.3** Distinguish one physical allocation with tied readout from duplicated copies; reject undeclared aliases.
- [ ] **N3.4** Document the Q/K order for rotary position embedding (RoPE) and assign any row permutation to exactly one owner.
- [ ] **N3.5** Fold `norm(1+w)` only if effective weight is the destination contract. Keep independent scaling as metadata when folding would distort quantization range.
- [ ] **N3.6** Confirm no unexplained or duplicate source consumption; list only schema-declared exclusions with rationale.
- [ ] **N3.7** Mutate the fixture with an unexpected tensor and prove load refusal. TensorFold `985e26ceb` is prior art.

**Exit:** a closed accounting ledger of physical tensor sources and consumers.
Missing required weights and unexplained leftovers are failures, even if a
test prompt completes without crashing.

## N4 · Prove embedding and indexing

- [ ] **N4.1** Gather two known asymmetric vocabulary rows from identical IDs.
- [ ] **N4.2** Compare the raw row, declared scale, rounding point and first residual; record logical position separately.
- [ ] **N4.3** Exercise tied readout and embedding scale independently.
- [ ] **N4.4** Test the drafting embedding path where present; use llama.cpp `2b36825cb` as the missing-scale regression class.
- [ ] **N4.5** Test token-ID bounds and left-padding treatment without converting a pad into a live position.

**Exit:** the first layer receives the right values, not just the right IDs.
A later norm can hide scalar drift, which is why the embedding probe is explicit.

## N5 · Find the first failing layer or op

- [ ] **N5.1** Export shape-preserving traces after each residual, final norm and logits, with loop visit and absolute position.
- [ ] **N5.2** Record logical axes, type, physical byte strides, validity and probe names. Never compare flattened tensors without identity.
- [ ] **N5.3** Scan in capture order; narrow dump size by bracketing, not by assuming numerical error is monotonic.
- [ ] **N5.4** For a failed layer, freeze its input and prior state; compare norm, raw projections, RoPE, head map, mask, softmax and writeback.
- [ ] **N5.5** For recurrence include gate order, convolution taps and banks; for experts include router margin, chosen IDs and combine order.
- [ ] **N5.6** Exercise one clean and one poisoned reuse case with guard bytes and dispatch proof.
- [ ] **N5.7** Record first failing coordinate, representative values, red control and next probe; run the local conformance harness on the changed op.

Use the [symptom matrix](../../skills/common/new-model-bring-up-and-golden-parity/references/divergence-symptom-to-cause-table.md)
for the trace schema and discriminating fixtures.

```text
python skills/common/new-model-bring-up-and-golden-parity/scripts/diff_inference_trace.py --self-test
python skills/common/new-model-bring-up-and-golden-parity/scripts/diff_inference_trace.py compare reference.jsonl candidate.jsonl
```

Default comparison is exact. Use explicit error thresholds only where the
declared test policy calls for them. An incomparable trace is not a pass.
Model-level loss and distribution checks remain a separate required step.

## N6 · Verify distribution at real dimensions

- [ ] **N6.1** Choose a named, reproducible corpus and pin the teacher-forced continuation IDs.
- [ ] **N6.2** Save teacher-forced negative log likelihood (NLL) delta, top-1 agreement and top-two margin.
- [ ] **N6.3** Compute Kullback–Leibler divergence (KL) from full normalized logits using the declared direction, log base and percentile cohort.
- [ ] **N6.4** Sample positions below, at and beyond `original_max_position_embeddings` where supported.
- [ ] **N6.5** Compare fresh, chunked and cached execution at equal logical positions and masks.
- [ ] **N6.6** Preserve worst layers and per-position tails; report free-run divergence separately.

**Exit:** model-level evidence within predeclared bands and reference noise
understood. If extended context is required and unsupported, fail G16 for
that scope. Do not pad a short-context corpus and call it a long-context test.

For example, if the original limit is 4,096 positions, use teacher-forced
witnesses at absolute positions `4094`, `4095`, `4096`, and beyond (assuming
zero-based positions and support for extension). Pin the sequence prefix and
the reference's positional scheme. A higher-precision reference run used to
diagnose stability does not replace the precision-matched comparison.
Report a separate percentile for long-position samples so a large short
cohort cannot obscure the boundary. For logits with equal maxima, record the
agreed tie order rather than asserting the task is insensitive to the difference.
If the scaling switch changes the effective mask or routing, capture that state as a separate probe.

## N7 · Cover feature and state transitions

| Item | Matrix cell | Expected witness |
|---|---|---|
| N7.1 | Sliding-window attention at `W-1`, `W`, `W+1` and after wrap | Visible logical keys and exact ring ownership. |
| N7.2 | Solo vs batch with uneven left padding | Same logical positions and readout; mlx-lm `72be8c9` is a prior offset fix. |
| N7.3 | Fresh vs resumed vs chunked prefill/decode | Matching state, positions and outputs. |
| N7.4 | Thinking on/off and a prior turn rewritten | Template and cache key reflect the actual persisted prefix. |
| N7.5 | Tools absent/present, parallel calls where supported | Payload and stream boundaries agree with batch. |
| N7.6 | Partial speculative keep, sibling rejection, early stop | Only selected ancestry updates state; no extra emitted token. |
| N7.7 | Required multimodal input and cache reuse | Correct preprocessing identity, original positions and fence-protected media lease. |

Change one axis at a time for diagnosis; add a realistic mixed case before
sign-off. The feature table must name precisely what is not supported.

## N8 · Bring up each quantized variant

- [ ] **N8.1** Inspect packed bytes, scale/zero-point blocks, tail packing, alignment and rounding.
- [ ] **N8.2** Compare scalar and accelerated decoding with the same serialized input, including a partial group.
- [ ] **N8.3** Compare the resulting forward against a higher-precision reference separately; record quantization quality loss.
- [ ] **N8.4** Exercise long-context, routed experts, and applicable feature cells again under the deployed format.
- [ ] **N8.5** Apply the approved model tolerance and G18 calibration contract when deploying a calibrated variant.

**Exit:** neither implementation mismatch nor unacceptable quantization loss.
Do not treat a failure in one axis as the inevitable effect of the other.

## N9 · Freeze the goldens

- [ ] **N9.1** Persist reference tokens, logits and selected shaped traces as immutable, versioned artifacts.
- [ ] **N9.2** Store model/tokenizer/build hashes and tolerance identifiers with the fixture.
- [ ] **N9.3** Run a compact reference-pinned CI fixture and a real-model suite at the appropriate cadence.
- [ ] **N9.4** Keep a fail-before test for each repaired class, including missing epsilon and layout permutation.
- [ ] **N9.5** Record explicit baseline refresh rationale and review old versus new reference before updating.
- [ ] **N9.6** Use llama.cpp `18f9f7bef` for offline goldens and TensorFold `6d07a0dc9` for executable red controls.

## G16 pass/fail contract

| Required receipt | Pass condition | Fail condition |
|---|---|---|
| Reference identity and noise | Pinned, reproducible; variation compatible with policy | Missing or unhealthy oracle, mismatched inputs |
| Load and text | Strict config, complete maps, G15 exact text/ID witnesses | Guesswork defaults, leftover tensors, wrong control IDs |
| Forward | Real dimensions; matched required stage probes and op controls | Unaligned, absent or unexpectedly non-finite required probes |
| Quality | Teacher-forced NLL, top-1 and KL within declared policy across required positions | Unexplained deviations or required long-context evidence absent |
| State and modes | Required N7 cells replay and failing controls are detected | Cross-state corruption or unsupported required mode |
| Frozen evidence | Versioned G16 receipt, baseline and fail-before fixtures | Reference regenerated from the candidate to hide drift |

Record a bounded claim: checkpoint revision, supported formats, backend,
modes, maximum tested context and precise gaps. Complete G16 before changing
dispatch for speed. If a binary, benchmark or serving change is also involved,
continue with the ordinary five gates; G16 does not certify performance.

```text
model/config digest:
reference backend and observed noise:
required modes and real dimensions:
first bad probe and negative control (if applicable):
model-level policy and distribution cohort:
unsupported cells (with scoped claim):
golden and CI receipt identifiers:
```
