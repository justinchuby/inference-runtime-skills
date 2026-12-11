# New-backend operator conformance harness

Test a leaf operator before testing a model that composes it.
An accelerator can pass a final-logit check while reading outside a live
tile, falling back to CPU, or silently canceling one layout error with another.
A harness must demonstrate that the intended backend ran and that planted
errors fail observably before accepting a new leaf.

## Define a test case

| Field | Example | Reason |
|---|---|---|
| Operator and revision | `gqa_masked`, import ABI `3` | Same name can hide different masking or accumulation. |
| Shape and axis names | `[3,5,72]`, `[row,head,channel]` | Tails and non-square dimensions expose accidental permutations. |
| Physical layout | Byte strides, base offset, alignment, aliases | `numel` alone does not describe a view. |
| Precision | Bfloat16 inputs, float32 accumulation, named cast | The oracle must apply the actual storage/cast contract. |
| Validity | Causal, two invalid rows, one ring wrap | Stale bytes in invalid lanes may be poison, not zero. |
| Dispatch | Expected leaf, split count, capability gate | A scalar fallback is not proof of SIMD or GPU execution. |
| Evidence | Seed, build, flags, expected red/green, first bad element | A failure must be replayable by another engineer. |

Use a pinned pseudo-random seed plus asymmetric exact-valued sentinels.
For every view, record the backing allocation span and base offset.
Initialize padding with distinguishable poison, and guards with fixed bytes.
Capture the owning stream's completion event before host-side inspection.
If aliasing is legal, compare a frozen copy of the input with output and
document which bytes may change. Test forbidden overlap as a refusal.

## Deterministic reference

1. Decode serialized input and metadata with an explicit little-endian or format-defined reader.
2. Execute straight loops over logical axes and prove the reference index formula with tiny hand values.
3. Use CPU float64 (FP64) accumulation to bound arithmetic error where allowed.
4. Also provide a CPU float32 (FP32) oracle, or emulate required rounding at specified cast points.
5. For normalized or folded paths, match the reference's actual table, epsilon, scale, and cast ordering.
6. Quantized inputs compare first to scalar decoding of **the same bytes**, not pristine FP32 weights.
7. Use a separate comparison against unquantized inputs to meter quality cost.
8. Read device output only after its fence; do not time the host enqueue as completed computation.

FP64 is not always the normative forward. A requested FP32 rounding point
can be an observable part of the checkpoint contract. Use wide precision to
diagnose instability, and the specified precision path to decide parity.
Reference ordering must be deterministic and executable without the candidate.
For signed/unsigned dot products use sufficiently wide integers to avoid
overflow before scaling, including the zero-point compensation.

```text
for coord in logical_output_indices:
    contributions = [decode_x(i) * decode_w(coord, i) for i in valid_reduction_indices]
    accum = reference_sum(contributions, declared_accumulator_and_order)
    expected[coord] = apply_epilogue(accum, declared_cast_points)
```

## Case matrix: combine real shapes with knife-edge neighbors

| Dimension or mode | Required cells |
|---|---|
| Shape | Tiny exact fixture; actual model widths with non-power-of-two and irregular tails; tile minus/at/plus one. |
| Vectorization | Aligned dispatch path; subview with shifted base; short vector tail; unsupported alignment refusal or fallback. |
| Stride | Compact, padded row pitch, sliced, transposed-view if supported, explicit broadcast stride zero. |
| Reduction | Empty axis where defined, `K=1`, odd `K`, several split counts, cancellation and nonuniform magnitudes. |
| Attention | Unequal key/query lengths, head widths 40/72 or checkpoint values, causal mask, all-masked contract, window wrap. |
| Recurrent | All-zero new slot, poisoned reused slot, serial replay, two sibling branches and partial commit. |
| MoE | No rows for an expert, one row, skewed bins, stable top-k ties and deterministic combine order. |
| Packed formats | Partial group, scale bytes in both endian orders as red control, zero-point correction, storage-domain zero. |
| Async/lifetime | Independent streams, a delayed producer, hot reuse and guard validation after the final reader. |

For model dimensions use the actual pinned checkpoint metadata, not
the marketing family name. Tensor shapes like `K=65` (64+1) are useful
for proof; they do not substitute for the real `K`, head width or banding.
Pad once in the backing span and still compare only addressable logical
values. Follow with guard and padding checks to catch extra writes.

Example view: output shape `[2,3]` with axes `[row,channel]` and FP32 strides
`[20,4]` consumes byte offsets `0,4,8,20,24,28` from a given base.
A copy of six contiguous values writes nonexistent logical offsets `12,16`
and omits the last cells. Add a nonzero base offset to test the vector
alignment gate independently of row pitch.

## Metric policy: local op bands, not model-tier ownership

For finite values, `NMSE = sum((y-r)^2) / sum(r^2)`, where `r` is reference.
Record maximum absolute difference, relative L2, norm ratio, worst coordinate
and count of non-finite values. Negative infinity is valid only for the
declared mask case at the exact same positions. NaN in live values fails.
For zero reference use a declared absolute bound rather than dividing by zero.
Require exact integers, IDs, guards, shape and mask membership.

llama.cpp `examples/model-conversion/check-nmse.py` provides useful
illustrative bands: `<1e-6`, `<1e-4`, `<1e-3`. Use the narrowest justified
band for a particular operator/precision fixture and justify it with the
reference's measured variation; these numbers are not a universal allowance
to loosen a broken kernel or approve a quantized model.
For `[3,4]` versus `[6,8]`, cosine is `1` but NMSE is `1`.
Conversely, an aggregate NMSE can bury one wrong lane; assert sentinel
coordinates and report max-absolute error independently.

## Committed fail-before controls

Make fault injectors test-only, deterministic and keyed to a known case,
with an unmodified candidate alongside each mutated call.
Before accepting a fix, prove the harness rejected the pre-fix behavior at
the expected witness. After the fix, keep fault injection independently red.
Do not keep a production flag that permits silently returning corrupted results.

| Injected fault | Expected failed witness |
|---|---|
| Swap two declared axes with equal extents | Shape/axis contract refusal, even if the tensor has the same length. |
| Rotate Q/K with the wrong pair layout | Nonzero-position case fails before attention; position zero remains a control. |
| Drop a norm scale or add the offset twice | Norm bound and designated nonzero sentinel fail. |
| Drop the last reduction element | `K=tile+1` fails at known output location; exact tile stays green. |
| Apply multiply-zero to a poisoned reused bank | Non-finite guard fails; ordered fill and clean reuse pass. |
| Misorder a sign/nibble or use a narrowed accumulator | Byte-level decode or integer dot fails before epilogue. |
| Overwrite one padding/guard byte | Memory witness fails independently of numerical agreement. |
| Arrange a delayed producer without the required fence | Capture an ownership or stale-data failure in a deterministic harness. |
| Force a fallback when a device kernel is expected | Dispatch receipt fails even when candidate numbers are right. |

TensorFold `a9_kernel_controls.cu` at `6d07a0dc9` is a real-kernel example
of preserving fail-before controls. llama.cpp `tests/test-backend-ops.cpp`
illustrates comparing backend operations across shape and type cases;
`tests/test-rope.cpp` and commits `60caf033b` / `0379ee269` give leads for
testing RoPE and misalignment rather than relying on one fusion shape.
These are harness evidence, not proof that the same device path is valid here.

### Pair every negative with a passing neighbor

For the dropped-tail control, set all full-tile products to zero and the
first product in the tail to `3*7`. The reference at `K=tile+1` is `21`;
the truncated candidate is `0`. At `K=tile`, both paths should return `0`.
Repeat with two output rows using distinct signs and pad the physical row
pitch so the kernel cannot accidentally read the next row's witness.
Run the same inputs once via scalar fallback to verify the launcher isn't
mutating the fixture before dispatch.

## Running and tiering the suite

| Tier | Scope | Stop condition |
|---|---|---|
| CPU prerequisite | Replay exact hand cases and reference geometry with no downloads | No backend test until reference and input validator agree. |
| Per-change target | Changed operators × relevant dtype × shape/stride/red control | Missing intended device or dispatch is unsupported, not a pass. |
| Scheduled device matrix | More shapes, strides, repeated launches and poison runs | Archive reproducible failure seeds and CPU/backend feature state. |
| G16 model parity | Real checkpoint, fixed IDs and distribution/feature witnesses | No sign-off until model-level tolerance and mode contracts pass. |

`../scripts/diff_inference_trace.py` compares small shaped snapshots from
both paths; it is not an operator runner or a guard-memory checker.
Save a raw binary sidecar for strided dumps, or inline already-decoded values
in logical row-major order. Keep guards, backend dispatch receipts and expected
refusals alongside the comparator output.

```text
case: gqa.width72.leftpad.offset4
expected_leaf: backend_gqa_tail
reference: cpu-fp32-contract-v1
first_bad: decode/42/layer3/visible_mask/[0,3]
negative_control: padding_mask_omitted -> failed_at_mask
positive_control: correctly_masked_tail -> matched
```

## Pass/fail handoff

- Keep exact input metadata, seed, compiler mode, device and driver.
- Report tested and untested capabilities and explain fallbacks.
- Attach both a failing control and passing main path for the same shape.
- Preserve the first bad coordinate, raw source bytes where applicable, and the next discriminating probe.
- Require the same output layout, declared allocation span and ownership before measuring performance.
- Promote the leaf only after correctness precedes cold/warm timing and whole-model quality.

A passing local op suite clears the implementation to enter model bring-up.
It does not certify tenant isolation, long-context distributions, or service
throughput. Those require the model and serving receipts, not wider local error bars.
