# First divergent inference probe: symptom to cause

Use this playbook when a new port produces plausible but wrong prose, or when
a previously valid workload starts disagreeing after a backend change.
The first failing *captured* boundary is a witness, not a root-cause verdict.
Always replay it on matching inputs and isolate one producer.

## Establish a comparable run

1. Pin checkpoint shards, import revision, tokenizer, template and special IDs.
2. Save rendered bytes, raw token IDs, absolute positions and visible-key sets.
3. Use teacher forcing: both engines consume the same known continuation IDs.
4. Choose storage types, casts, accumulator, mask policy and tolerance up front.
5. Repeat the trusted run; store observed numerical variation, not a guessed floor.
6. Compare separately with empty state, resumed state and poisoned storage.
7. Walk embedding → residual after each visit → final norm → logits → readout.
8. Re-run the first bad visit from a saved matching input and state snapshot.
9. Walk exact op order inside it; export discriminator values, not just averages.
10. Measure the fix with the original failing workload and a known-good neighbor.

If frontend bytes differ, stop at the frontend.
If logical axis order differs, stop at the export or importer.
If reference live values are unexpectedly non-finite, establish a new oracle.
Coarse boundaries save I/O; a binary search assuming monotonic failure does not.
Two wrong transforms may cancel at a later residual.

## Symptom-to-witness matrix

| Earliest symptom | Likely contract to inspect | Discriminating evidence |
|---|---|---|
| Template bytes disagree | Whitespace, generation marker, tool wrappers | Diff bytes around the assistant boundary; replay fixed IDs to isolate text I/O. |
| Raw IDs start `[bos,bos,...]` | Template emits BOS and tokenizer adds another | Make one owner insert BOS, compare raw and templated one-turn replay. |
| IDs match, layer-zero residual does not | Embedding transpose, tied input, missing embed scale | Gather two asymmetric vocabulary rows; inspect raw and scaled output including draft. |
| Root-mean-square norm (RMSNorm) differs, direction matches | `1+w` offset missing or applied twice | Unit activation and weights `[0,0]` should keep nonzero unit-norm output under `1+w`. |
| Only near-zero inputs fail RMSNorm | Epsilon not initialized, wrong placement, wrong accumulation | Compare the epsilon metadata and denominator before reciprocal square root. |
| Raw Q/K match, rotated Q/K fail | `NORM` vs `NEOX`, double permutation, wrong partial range | Use asymmetric channels and distinct pair frequencies at position zero and a nonzero position. |
| Short matches; error spikes near long-context boundary | BF16 phase, wrong table or scaling regime | Export phase/table before the BF16 (bfloat16) store; compare both sides of the boundary. |
| Attention heads alternate unexpectedly | Grouped-query attention (GQA) head mapping | Distinct constant V per key/value (KV) head exposes grouped versus tiled ownership. |
| Recurrent slots differ but projection matches | Gated DeltaNet (GDN) mapping, transpose, wrong bank | Export `[value_head,value_channel,key_channel]` snapshot and actual mapping at the first update. |
| Only left-padded batches fail | Rotary offset taken from physical columns | Compare solo and padded copy with identical logical positions and visible pairs. |
| NaN only on invalid or reused rows | `0.0 * NaN`, premature reuse, invalid loads | Poison previous owner and compare real fill versus multiply-zero; inspect first producer. |
| Only chunk or ring wrap fails | Reset absolute positions or overwrite a live row | Walk `W-1`, `W`, `W+1`; compare stored positions and visible keys, not just ring indices. |
| Router scores match, selected experts differ | Tie ordering, cast before top-k, group mapping | Export selected IDs, stable order and margin between kth/next score. |
| First failure only in packed variant | Nibble order, endian scale, tail stride, zero point | Compare byte decode before dot and final scale; test a short last block. |
| Logits and selected IDs match, output loops or leaks stop | Wrong end-of-generation set or frontier | Compare finish reason and streamed bytes with batch parse across split stops. |

## Minimal witnesses

### A. Rotary layout and phases

For input channels `[1,2,3,4]`, rotate a pair `(x,y)` by `π/2` into `(-y,x)`.
Rotate only the first pair and leave the second pair's angle at zero:

| Layout | Pair list | Output in that layout for the given input |
|---|---|---|
| `NORM` (interleaved) | `(0,1)`, `(2,3)` | `[-2,1,3,4]` |
| `NEOX` (split half) | `(0,2)`, `(1,3)` | `[-3,2,1,4]` |

This fixture deliberately keeps the input order fixed to reveal a mismatch.
Equivalent rotated results require permuting the input **and** aligning the
output to a common layout. Inspect raw Q/K first to locate a converter-side
permutation versus a kernel choice; never reinterpret cached K in place.
llama.cpp `conversion/llama.py` can transform Hugging Face `rotate_half`
weights for its interleaved kernel. A second transform would undo the contract.
Check the declared rotary starting offset and untouched tail independently.

At angle `256` radians the BF16 spacing is `2` radians; computing the angle
in BF16 is not equivalent to computing the table in float32 and storing a
BF16 activation at the specified boundary. Compare the reference's float32
table, not a theoretically more precise but different table by default.
TensorFold `214f1dc90` is the case study for the storage/table distinction.

### B. Norm and embedding

For RMSNorm the scalar denominator is `sqrt(mean(x*x)+epsilon)`.
Weights multiply each normalized channel; an offset weight contract stores
`w` but multiplies by `1+w`. Declare whether conversion or runtime owns that
addition. With `x=[2,2]`, `w=[0,0]`, and epsilon negligible at that scale,
expect about `[1,1]`, not `[0,0]`. With `x=[0,0]` and positive epsilon,
expect zeros, not `0/0`; use a tiny nonzero neighbor to identify wrong epsilon.
Use epsilon sweep and poisoned metadata to separate loading from arithmetic.
llama.cpp `3b602ce5b` tracks a Qwen vision-language epsilon load fix.

For an embedding row `[1,-2]` with declared scale `2`, expect `[2,-4]`
before the next normalization. Test scale application on both main and draft
paths. A later norm may hide most of the discrepancy, so look at the gather
and first residual. llama.cpp `2b36825cb` is a concrete missing draft scale.

### C. Head map, padding and state

With four query/value heads and two KV/key groups, give group 0 value `10`
and group 1 value `20`. `Grouped [0,0,1,1]` produces `[10,10,20,20]`;
`Tiled [0,1,0,1]` produces `[10,20,10,20]`.
One is not universally correct: compare with the imported checkpoint contract.
Repeat with distinguishable matrix-state coordinates and one subsequent GDN
step to catch a transposition that single-step scalar outputs might hide.

With equal scores and values `[2,8]`, causal rows at positions `0,1` read
`[2,5]`. Put a left pad before those rows. The live results remain `[2,5]`
when the visible-key set and position scheme are preserved.
Record physical column and logical position separately: mlx-lm `72be8c9`
added offsets for left-padded sequences. At ring wrap, compare absolute key
identities instead of device slot addresses.

For stale state, fill a freed bank with NaNs before assigning it to a new
sequence. A true, ordered reset produces zeros where required.
`0.0 * NaN` produces NaN even if the lane is later multiplied by a mask.
Check quantized storage-domain zero separately; zero bytes are not a universal
representation of zero. For sibling branches, reject one and compare the
other's state against serial replay from the same committed parent.

## Comparator receipt format

Use the bundled `scripts/diff_inference_trace.py` on small local dumps.
Example version-1 JSONL (one header followed by records):

```jsonl
{"version":1,"identity":{"model":"sha256:checkpoint","inputs":"sha256:ids-positions-mask","contract":"sha256:stage-casts"}}
{"phase":"decode","token":42,"layer":3,"visit":0,"probe":"q_rope","shape":[2,2],"axes":["head","channel"],"strides":[8,4],"dtype":"f32","values":[1,2,3,4]}
```

For JSON, move the probe objects into the header's `records` array.
Capture probe order identically; use nonnegative absolute `token` and loop
`visit` (zero for ordinary blocks), and `layer=-1` for frontend taps.
Shape and named axes must match in order; a same-count reshape is not alignment.
Mismatched identities, missing probes and mismatched dtypes are incomparable.
Store independent backend/build/run metadata in the header outside `identity`.
Distinct physical layouts can match if the two exporters honor the same axes.

- Use `f32`, `f16`, `bf16`, or `i32`. Inline values are in logical row-major order; decimals round to the declared storage type (`bf16` via float32).
- Record strides in **bytes** per axis; zero denotes broadcast and negative strides are unsupported.
- Replace `values` with `"binary":{"path":"shard.bin","offset_bytes":0}` for a little-endian strided sidecar below the manifest directory.
- Use a positive-size shape (scalar as `[1]` with a named axis), with up to 1,000,000 items per probe.
- JSON sentinels are strings `"NaN"`, `"+Inf"`, `"-Inf"`. By default all fail, even if both dumps contain them.
- `nonfinite: "mask-negative-inf"` permits matched negative-infinity positions in a declared additive mask only.

From the owning skill folder:

```text
python scripts/diff_inference_trace.py --self-test
python scripts/diff_inference_trace.py compare reference.jsonl candidate.jsonl
```

Default limits are exact. For non-exact probes state the preapproved
`--max-abs`, `--rel-l2`, and reference norm `--zero-floor` policy with the run.
Both numerical thresholds must pass. Cosine is informational and null for a
zero vector. NMSE is relative L2 squared with the same reference norm floor.
Matching allowed mask sentinels are omitted from the numeric reduction.
Exit `0` means compared probes matched, `1` means divergence, `2` means
incomparable input or misuse. For comparable traces stdout holds a JSON receipt.
The coordinate is the first local violation in row-major order; if only the
relative aggregate fails it identifies the first changed coordinate, not a
per-element relative violation. Physical byte offsets follow each side's strides.

For a discontiguous capture, export an asymmetric two-by-two positive control
using both binary and inline values first. Validate offsets with a known guard
between rows, and deliberately swap two equal-size axes as the refusal case.
This tests the exporter rather than the model. The trace compares numeric
values, not NaN payload bits or signed zero encodings; use a byte-level guard
if those are part of the backend contract.

## What to do with the result

| Receipt | Next move |
|---|---|
| Shape or axes mismatch | Encode the intended alignment explicitly in the exporter; never flatten to force a pass. |
| First bad norm and earlier tap good | Replay norm on a frozen residual; compare epsilon, cast, and effective scale. |
| First bad RoPE after good raw Q/K | Check position zero and a nonzero position under both pair layouts. |
| Only wrap/resume failure | Freeze cache validity, absolute positions, and last-use events at the transition. |
| First captured divergence late | Add probes between the last good and first bad boundary. Before sign-off scan all required taps. |
| Healthy trace passes | Run the feature matrix, real-shape tests and full teacher-forced model-quality gate. |

Record a minimal negative example, the precise fix, and a passing neighbor.
Do not treat approximate top-k logits as full-distribution KL unless the
remaining probability mass is explicitly represented and the estimate labeled.
Do not use the script to choose tolerance or diagnose latency; it compares
only the supplied probes. Keep the first-divergence receipt with the frozen
reference revision so future engineers can reproduce the distinction.
