# Numerical boundaries: phase, range, masks and readout

Work in operator order: split the first wrong result into input formation, accumulation, epilogue and storage.
Use the [positional skill](../SKILL.md) and [variant matrix](rope-variant-matrix.md) to choose the reference operator before increasing precision.

## Floating-point ledger

| Format | Sign / exponent / fraction bits | Significant bits incl. hidden 1 | Exponent bias | Smallest positive normal | Smallest positive subnormal | Max finite |
|---|---:|---:|---:|---|---|---|
| IEEE binary16 (FP16) | `1/5/10` | 11 | 15 | `2^-14` | `2^-24` | `65,504` |
| BF16 (truncated-binary32 format; rounding is a policy) | `1/8/7` | 8 | 127 | `2^-126` | `2^-133` | `(2-2^-7)*2^127` |
| IEEE binary32 (FP32) | `1/8/23` | 24 | 127 | `2^-126` | `2^-149` | `(2-2^-23)*2^127` |
| IEEE binary64 (FP64) | `1/11/52` | 53 | 1023 | `2^-1022` | `2^-1074` | `(2-2^-52)*2^1023` |

BF16 has FP32's normal exponent range, not its precision or exact largest finite number.
Flush-to-zero can remove representable subnormals; the table gives format limits, not compiler behavior.
FP8 is a family, not a precision switch: E4M3FN has max 448 and E5M2 has max 57,344; confirm the codec variant, scale and saturation separately.
Quantized `amax` scaling does not make an earlier FP16 accumulation safe.

### Phase spacing and error budget

For normal `a` in `[2^k,2^(k+1))`, the represented values are `2^k*(1+j*2^-f)` with `f` fraction bits.
Adjacent spacing is `2^(k-f)` radians. Round-to-nearest error is at most half a local spacing for one final cast inside the normal bin; an earlier frequency cast adds a term proportional to position.
If the exact inverse frequency is `omega`, frequency error `delta_omega` gives phase error `p*delta_omega` before the phase multiply rounds.
If positions themselves are rounded, add their error term too. Keep position IDs integer until the required product.
The numerical error bound and acceptable quality threshold are different: near 1 rad a coarse error can erase relative position entirely.

| Angle in radians | BF16 upward ULP | FP32 upward ULP | FP64 upward ULP |
|---:|---:|---:|---:|
| `256 = 2^8` | `2` | `2^-15` | `2^-44` |
| `4,096 = 2^12` | `32` | `2^-11` | `2^-40` |
| `65,536 = 2^16` | `512` | `0.0078125` | `2^-36` |
| `1,000,000` | `4,096` | `0.0625` | `2^-33` |
| `1,048,576 = 2^20` | `8,192` | `0.125` | `2^-32` |
| `4,194,304 = 2^22` | `32,768` | `0.5` | `2^-30` |

Spacing below a power-of-two boundary is half the upward spacing. A phase exactly equal to a power of two can be represented exactly despite its coarse ULP.
At position `4,194,303` with inverse frequency 1, BF16 phase rounds up to `4,194,304`; the error is 1 rad, not 32,768 rad.
The fastest rotary pair has phase roughly equal to the position; slower pairs require independent absolute and wrapped-error checks.
Since `sin` and `cos` are 1-Lipschitz in the angle, each coefficient's phase-only error is bounded by the absolute wrapped angular error (and also by 2).
For a pure 2D rotation, `||R(a+e)-R(a)||_2 = 2*abs(sin(e/2))`; multiply by input pair norm for a conservative vector bound.
Measure inverse-frequency rounding, formed phase, reduction remainder, trig approximation and final table narrowing as separate boundaries.

### FP64 Cody-Waite (split-constant reduction)

For a direct period reduction, let `n=round(a/(2*pi))`, and choose `C1+C2` approximating `2*pi` with trailing zeros in `C1`.
Evaluate `r=(a-n*C1)-n*C2` without contraction; `r` is near `[-pi,pi]`.
One binary64 split uses `C1=0x1.921fb54400000p+2` and `C2=0x1.0b4611a626331p-32`.
For faster small-interval polynomials, reduce by quadrants instead:

```python
import math

def coeffs(angle):
    n = round(angle * (2.0 / math.pi))  # nearest integer, ties to even
    c1 = float.fromhex("0x1.921fb54400000p+0")
    c2 = float.fromhex("0x1.0b4611a626331p-34")
    remainder = (angle - n * c1) - n * c2
    s, c = math.sin(remainder), math.cos(remainder)
    return ((s, c), (c, -s), (-s, -c), (-c, s))[n % 4]
```

Reducing by `pi/2` then restoring the quadrant is periodic modulo `2*pi`, with trig evaluated near `[-pi/4,pi/4]`.
`C1` has a short significand to keep `n*C1` exact over a bounded range. `C2` restores the missing low bits.
Test the largest supported phase and the neighboring quadrant/rounding boundaries, especially near zeros of sine or cosine; no finite Cody-Waite split solves arbitrary angles.
For wider domains use a proven high-precision reducer or reject unsupported contexts instead of extrapolating the small-angle contract.
TensorFold `engines/vulkan_tf/src/ergo_rope64.zig` uses uncontracted FP64 on host and SPIR-V, explicit Horner polynomials, quadrant choice, then FP32 coefficient narrowing.
Using `libm` in the illustrative code is not a claim of bitwise identity with those polynomials or other devices.
Match precision and operation order with the oracle: TensorFold `214f1dc90` used reference FP32 frequencies/tables at the relevant BF16 storage boundaries.
At 4 Mi positions the scout `scripts/rope_layout_probe.py` compares BF16/FP32/FP64 phase to a 70-digit decimal oracle, holding the FP64 reducer and trig otherwise fixed.
It measures absolute errors for each sample; no fixture gives a universal worst-case accuracy bound.

## FP16 overflow and normalization boundaries

1. Widen loads before multiplying the embedding by its model-defined scale or adding a residual. One narrow intermediate is enough to poison later layers.
2. Derive a range envelope for every narrow store. For embedding scale `s=sqrt(d_model)`, the safe input magnitude is at most `65,504/s` without clipping.
3. Decide between a wider stored dtype and a contractually specified saturating store. Do not silently clamp a model that did not clamp.
4. Validate small finite and overflow-provoking inputs at *each* cast boundary, not just final logits.

Example: `d_model=4096` yields scale 64 and an embedding input bound of `1023.5`; an input of 1,024 gives 65,536, outside FP16.
For `residual + update`, a conservative sufficient condition is `max_abs(residual)+max_abs(update)<=65,504`, using bounds for those exact operands.
Even two legal FP16 operands (40,000 and 30,000 in range) can sum outside range.
If clamping is required, apply `select`/min-max to **finite FP32** results before the cast and count saturation; clamping after the cast cannot recover lost magnitudes or determine how far past range they were.
For IEEE round-to-nearest, 65,520 is the transition midpoint to overflow; 65,504 is the safe format maximum, not a guarantee of implementation saturation above it.
Preserve model rounding at the embedding scale, for example when a reference casts `sqrt(d_model)` before applying it.
Folding embedding scale into already-quantized bytes changes the quantizer's scale/zero-point contract: refit or keep it as an FP32 epilogue.

Root mean square normalization (RMSNorm) commonly computes `x * rsqrt(mean(x*x)+eps) * gain`.
For offset-parameterized weights use `gain=1+w`; add once at import or in the kernel, never both.
With `w=0.25`, the gain is 1.25, not 0.25; a zero offset weight means unit gain, not a discarded channel.
Widen before squaring: `x=512` is representable in FP16 but `x*x` is not.
Use the reference's epsilon value, placement and casting order; `sqrt(mean+eps)` is not `sqrt(mean)+eps`.
Missing or uninitialized epsilon is a config/dispatch error, not permission to use a neighboring layer's value.
llama.cpp `3b602ce5b` is an uninitialized RMSNorm epsilon precedent.
Assert finite positive epsilon when the accepted model schema requires it, and test a near-zero vector where it dominates.

QK-norm is normalization applied to query and key projections.
Record per-head vs shared normalization, width and axes, affine/gain parameters, epsilon, and whether it happens before or after positional transform.
Pure orthogonal rotation preserves a pair norm, but a diagonal gain generally does not commute with the rotation.
YaRN amplitude and partial rotation can also change the norm; do not move QK-norm across them for fusion.
For example `x=(1,0)`, gain `diag(2,1)`, and 90-degree rotation give `(0,2)` for rotate-after-gain and `(0,1)` for gain-after-rotate (ignoring the common RMS factor).
Compare norm outputs and pre-mask scores before debugging softmax.

## Softcap, masking and reductions

Use `cap*tanh(x/cap)`, with positive finite `cap`, in FP32 before applying structural `-inf` masks.
Apply it to the exact reference domain (attention scores, final logits or both); match attention scale and any positional/ALiBi bias ordering.
If `x=-inf` is a masking sentinel, capping it gives `-cap`, which makes a forbidden key participate.
Example: with `cap=30`, capping a masked lane to -30 admits nonzero probability, or lets it win over very negative valid logits.
If the model has no softcap, use the identity rather than passing a zero cap into division.

A rational approximation can be a performance candidate only with a documented error and domain.
For example `x*(27+x*x)/(27+9*x*x)` on `[-3,3]` with an explicit sign clamp outside is not `tanh`: at `1` it produces about `0.7778` versus `0.7616`.
After an attention cap of 30 that dimensionless error moves a score by about 0.49.
Compare FP32 division, approximation or `tanhf` to a higher-precision reference on a dense grid, near zero, both saturation tails, and both mask states.
Test the production compiler image: `-ffast-math` can assume finite data or change association; `--use_fast_math` can change division, denormal handling, and effective approximation.
TensorFold `ea07e1482` specifically removed a softcap bit-exactness claim under fast math.
Use `docs/checklists/compiler-and-shader-flags.md` to isolate strict translation units; inspect binary/IR for conversions, contraction and late mask placement.

All-masked causal/SWA rows and empty splits need an explicit validity bit or mass check:

```text
if not any_visible_key:
    return zero_value, logsumexp=-inf, valid=false
m = max(visible_scores)         # require finite live scores
v = sum(exp(s - m) * load_value(k) for (k,s) in visible_pairs)
l = sum(exp(s - m) for s in visible_scores)
return v / l, logsumexp=m + log(l), valid=true
```

This example chooses zero output for invalid rows; match the caller's defined policy if it uses an explicit skip instead.
For online/split-KV merge, drop empty partials before evaluating `exp(m_old-m_new)`; two empty partials remain invalid.
Never evaluate `-inf-(-inf)` or `0/0`; causal/window sentinels are not errors until arithmetic wrongly consumes them.
`0.0 * NaN` does not sanitize a padded activation. Predicate the read or use a true select/fill before reduction, also for the PV (probability times value) product.
Poison pad data deliberately, then distinguish a dead-buffer NaN from a live value bug.

## NaN and argmax policy

NaN-propagating `maximum` exposes a poisoned operand; `fmax`-style operations can ignore one NaN and return the numeric peer.
A seeded parallel reduction mixing the two policies can report a plausible but wrong maximum or index.
Decide behavior by domain: expected `-inf` is valid only where the mask permits it, and non-finite *live* logits are explicit errors unless the model/sampler defines another policy.
If a stage intentionally ignores NaN, track valid count and fail the all-invalid case. Do not treat NaN as an ordinary low score.
TensorFold `3175e268b` fixed an argmax NaN guard; `[NaN,0]`, `[0,NaN]`, and `[NaN,NaN]` distinguish reductions from iteration-order accidents.
Apply a total order for finite ties (e.g. smaller token ID wins) and carry `(value,index,valid)` through merges.
For `[masked,2,2]`, select token 1 under that tie rule, not the mask sentinel or a nondeterministic subgroup winner.
Test signed zeros and infinities by the stage contract; do not merge deliberate masks with accidental overflow in a single count.

## G17 receipt

Capture pre/post-norm values, Q/K before and after RoPE, residual and embedding stores, scores before/after cap and mask, row mass, logits and selected ID.
Test `0,1,L0-1,L0,L0+1,max_position`, real head geometry, solo vs. left-padded batch, cold replay vs. cache reuse, and one empty/fully masked row.
Report max absolute and worst-ULP error where meaningful, relative error only with a declared near-zero guard, clip counts by layer, and non-finite counts separated into live and expected masked values.
Run logits and retrieval quality at the longest supported context with frozen teacher-forced tokens. Do not infer this quality from the scalar probe.
Require negative controls for early FP16 cast, BF16 phase, mask-before-cap, uninitialized epsilon and multiplicative pad cleanup.
Use the [five gates](../../../../skills/common/five-gate-verification-and-negative-results/SKILL.md) for admission thresholds and receipts; G17 adds cases and observables, not a replacement tolerance tier.

### A small precision ladder before a fused kernel

| Candidate | Keep fixed | Change | Readout |
|---|---|---|---|
| A: semantic oracle | Positions, weights, layout, masks | Strict FP64 or higher precision for the isolated operation | Expected sign, pair and magnitude |
| B: parity oracle | Same inputs, selected operator | Checkpoint's exact table and storage precision | Establish allowed rounding gap from A |
| C: isolated fast path | B's math and casts | Vectorization or fused implementation | Earliest mismatch and actual dispatch |
| D: alternative precision | Healthy C path | Only the intended approximation/cast | Improvement vs. measured errors and latency |

Compare A to B to distinguish a reference's intentional narrow store from a bug in C.
Test a near-zero result with an absolute tolerance, a normal finite value with absolute and relative metrics, and exceptional values with an explicit class match.
For reductions, pin tile/split order when testing bitwise parity. Mathematical equivalence does not imply the same rounded tree.
Check live row lengths before bias/activation kernels consume padded data; don't move a guard downstream just to enlarge a vector tile.
In an FP32-accumulated attention pipeline, separately log the dtype of the softmax probabilities consumed by PV.
TensorFold's M5 attention-precision recipe documents probability truncation in its default tensor path; treat different PV policies as separate cache identities if they affect cached state.
Measure any FP64 or strict-math cost at the real table-build and replay rates. A scalar microbenchmark doesn't establish an end-to-end bottleneck.
After a failure, keep the same physical format and remove only one suspected approximation at a time.
If the changed op is never dispatched at the failing shape, correct the witness instead of widening all precision.
Store the smallest failing input and one adjacent passing shape; make both reusable with poison and fresh buffers.
