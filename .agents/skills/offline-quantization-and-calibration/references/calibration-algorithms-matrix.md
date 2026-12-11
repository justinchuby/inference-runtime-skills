# Offline calibration algorithms: which error to optimize, and how

This is the checkpoint-production companion to [the skill](../SKILL.md).
The [calibration data and gates](calibration-data-and-accuracy-gates.md) define how to measure held-out losses and budget bytes.
Online dot, tile and activation-cast selection belong to [matmul and quantization ladders](../../../../skills/common/m-regime-matmul-and-quant-ladders/SKILL.md).

## Set up the experiment

Let `W` be `[out,in]`, `X` be `[in,tokens]`, and `Q` the decoded weights in the same orientation.
Layer reconstruction loss is `||(W-Q)X||_F^2`, or equivalently `tr((W-Q)XX^T(W-Q)^T)`.
This is an output reconstruction proxy, not the loss of the composed network.
Capture `X` at the actual quantized operator input; changing a preceding norm or rotation changes its statistics.
Set weight-group axis, row padding, rounding, saturation and encoding order before comparing algorithms.
Use three comparators: original weights, scalar dequantized/fake-quant replay, and the actual packed kernel.
An offline candidate is not valid if the kernel cannot read its code or requires an uncounted repack.

| Method | Calibration signal | Typical cost driver | Select when |
|---|---|---|---|
| RTN | None beyond `W` | One pass over weights, plus scale fitting | Baseline, robust tensors or a protected format |
| `imatrix` | Per-input energy | One reference forward pass plus `O(in)` stats per tensor | Diagonal weighting improves RTN at low tooling cost |
| AWQ | Per-channel activation magnitudes and held-out layer output | Repeated forward/reconstruction trials for each scale-grid point | Activation channels dominate and adjacent ops can absorb scaling |
| SmoothQuant | Per-channel activation and weight maxima/statistics | Forward statistics, pairwise folds and activation requalification | Moving activation range into weights helps a joint weight/activation target |
| GPTQ | Full input Gram/Hessian | `O(T*in^2)` accumulation, `O(in^3)` dense factorization, `O(in^2)` storage and feedback | Correlated layers benefit from second-order cross-column correction |
| QuaRot / SpinQuant | Exact change of basis, optional learned rotation | Transform/pairing work; repeated optimization for learned rotations | Outliers are concentrated and graph/format can express all compensated edges |
| DWQ | Teacher logits / student distillation | Repeated forward/backward passes; logit cache or teacher compute | Local loss understates end-to-end logit degradation |
| EXL3 | Hessian-aware error and trellis/codebook candidate search | Per-block state, paths and quantizer kernel throughput | Decoder accepts the extra format metadata and low-BPW gain survives G18 |
| SplitCal | Greedy vs. sampled trajectories | Two independent data captures and evaluation lanes | Draft-model activation/acceptance distributions differ by temperature |

Use measured wall time/device-hours, peak allocation and calibration token counts for the receipt; complexity is not a GPU-hours estimate.
For `in=4096`, one full FP32 Gram matrix spans 64 MiB. Holding Gram, inverse and factor can cost multiples of that plus workspace.
For 128 such experts, even one matrix per expert would be 8 GiB; batch collection and factorization with an explicit residency budget.

## RTN and diagonal importance

1. Split each logical output row into the runtime's stored input groups and recover representable value range and zero point.
2. Fit group scale; for symmetric uniform signed codes choose `scale=max_abs/qmax` as a baseline and handle an all-zero group explicitly.
3. Assign `q_i=clamp(round_to_nearest(w_i/scale)+zp, qmin, qmax)` and decode `scale*(q_i-zp)` for the loss proxy.
4. Repeat with weighted scale/code search using `I_i=mean_t(x_i^2)`, minimizing `sum_i I_i*(w_i-decode(q_i))^2` per row/group.
5. Compare against identical packing with uniform scale and one alternate robust format. Attribute gains to calibration only if metadata/packing footprint is comparable.

Channel energy is the diagonal of `XX^T/T`; correlation terms are ignored, even when two channels always coactivate.
Example: equal errors `0.5` in two channels with energies `[100,1]` cost 25 and 0.25. It can be better to preserve the first at the expense of the second.
Avoid dividing by zero for unobserved channels. Record effective sample counts; no observations are not grounds for zero-cost quantization.
For routed expert weights, collect input only on dispatch to that expert, including separate top-k slots and scales as needed.
Multi-token prediction heads need their own real inputs. llama.cpp `3f8af15a7` fixed the imatrix `nextn` crash; include a head-executed witness.

llama.cpp `050439614` (#14891) added activation-derived statistics to GGUF imatrices, including normalized energy entropy and adjacent-layer cosine/L2 diagnostics.
Also record zero density (ZD) with an exact-zero or explicitly declared threshold.
An optional effective-channel-sparsity (ECS) diagnostic can report `1 - (sum e)^2/(d*sum(e^2))` for nonnegative energies `e`; name that convention explicitly and report all-zero tensors separately.
Cosine is directional similarity; L2 includes magnitude. Neither of the adjacent-layer signals is a substitute for quantization error on identical inputs.
A high-energy or low-entropy layer is a candidate for protection, not proof that its higher bit width improves task quality.

## AWQ and SmoothQuant scaling identities

The diagonal transform `W*x = (W D)*(D^-1 x)` is exact before quantization if `D` is positive and all consumers see the intended basis.
For AWQ, take a statistic such as `a_i=mean(abs(x_i))`, sweep `D_i≈max(a_i,floor)^alpha` over a small bounded grid, and normalize scales to prevent an arbitrary overall gain.
For each trial, quantize `W D`, feed `D^-1 X`, and rank reconstruction error; clipping search, if used, is a separate fitted choice.
Fit on calibration rows and confirm on a separate validation tail; high `a_i` alone does not determine the winning scale.
For SmoothQuant, a common search uses `D_i=max_abs(X_i)^alpha/max_abs(W[:,i])^(1-alpha)` with positive floors, then calibrates **both** transformed activations and weights.
AWQ protects important channels in a weight-only grid; SmoothQuant transfers outlier burden for a joint activation/weight target.

When folding `D^-1` into a preceding affine linear output, multiply the matching output rows and bias by `D^-1`.
For a preceding RMSNorm, scale the actual gain by `D^-1`; if storing `1+w` parameterization, encode the new offset after folding.
If the gain is shared across consumers, update their matching input columns too, or retain an explicit scale at the selected edge.
Do not absorb the inverse into the inputs of a nonlinear activation or inside a residual sum unless the whole affected expression is equivalent.
Test transformed float outputs with an extreme scale, fan-out and nonzero biases before measuring low-bit accuracy.

## GPTQ: exact indexing for blocked Cholesky compensation

1. Accumulate `H=2XX^T` or the correctly normalized equivalent; preserve normalization if damping is specified in the same units.
2. Add positive diagonal damping `lambda*I`, often `lambda=eta*mean(diag(H))` for a swept `eta`, with a floor for zero energy.
3. Factor the damped matrix, solve for its inverse, then compute upper triangular `U` with `U^T U=(H+lambda*I)^-1`. Check pivots/conditioning and reject non-finite or failed factors.
4. Process input columns in a declared order. If activation-order sorting is used, permute `W` **and** both axes of `H`, then undo/serialize the order as the kernel expects.
5. For each column, quantize its current compensated weights, then distribute its error along the factor row.

```text
for [i,j) in blocks:                         # absolute column indices
    err = zeros([out, j-i])
    for k in range(i, j):
        scale = fitted_scale_for_format_group(k, current_W, group_state)
        q = decode(quantize(current_W[:,k], scale), scale)
        Q[:,k] = q
        e = (current_W[:,k] - q) / U[k,k]    # out-vector
        err[:,k-i] = e                       # local column; not err[:,k]
        W[:,k+1:j] -= outer(e, U[k,k+1:j])   # inside this block only
    W[:,j:] -= err @ U[i:j,j:]               # exactly once across blocks
```

Updating `[k:j)` including `k` is also valid when it writes the just-quantized value and that column is not consumed again.
`j` is the absolute exclusive end, not a length to add to `k`.
mlx-lm `9974d3f` (#1880) fixed both the global-vs-local error index and an update slice that could revisit future groups.
Processing-block boundaries and quantizer scale-group boundaries need not coincide. Preserve scale timing (static or fitted on the already-compensated group) in both reference and optimized code.
For a reference, quantize one column and update all remaining columns immediately; compare to the blocked implementation with off-diagonal `U`, at least three groups, and a short final group.
Compare current `W` before each fit and packed codes after it; a different reduction order can change a code near a tie even when indexing is correct.
Faults to plant: store `e` at global `k`, limit feedback to each block, or apply both immediate and deferred trailing updates.
At `N_e<in`, rank deficiency is guaranteed by count. Increasing damping makes the matrix invertible but may force a largely diagonal fallback; verify the result or protect the tensor.

## QuaRot and SpinQuant: pair every rotation

For orthogonal `R` with `R^T R=I` and `x'=R_in^T x`, a linear map in new coordinates is `W'=R_out^T W R_in`, `b'=R_out^T b`.
If input and output basis are the same, this reduces to `R^T W R`.
A normalized Walsh-Hadamard transform is orthogonal on supported dimensions; block padding or a learned orthogonal matrix requires a declared consumed layout, not a hidden change in head width.
For learned SpinQuant rotations, enforce orthogonality during optimization and validate the final matrix separately from quantization.
Apply compensated identities across the complete graph, not by concatenating unrelated tensors with equal width.

| Boundary | Required invariance |
|---|---|
| Residual add | Both summands and output are in the same basis; otherwise insert an explicit inverse/forward transform. |
| Embedding table | Rotate hidden outputs only (e.g. row storage `E'=E R`); vocabulary IDs and positions are unchanged. |
| Untied `lm_head` | Fold its own input factor independently: `W_head'=W_head R`, logits remain in the native vocabulary basis. |
| Tied table/readout | Confirm alias/layout and equality of the transformed table and head; do not break a tie or assume unrelated embedding scales tie as well. |
| RMSNorm | Scalar RMS denominator is invariant to orthogonal input rotation. A diagonal gain is not; fold the actual gain into downstream `W` before the basis change where all consumers permit it. |
| GQA | Same Q/K basis for every query head and its shared key, not unrelated rotations per Q head. For a rotated V basis use matching inverse in each associated output slice. |
| MLA | Compressed latent and explicit rotary segment have distinct roles. Compensate projections on the matching axes and keep basis changes that do not commute with positional rotation outside that operator. |
| Nonlinear or routed branch | Dense rotation does not commute with elementwise nonlinearity or routing top-k. Compensate their boundaries with explicit transforms or leave them untouched. |

For example `W_next*diag(gain)*R` consumes a rotated input after gain has been folded into the next projection in the original basis.
That fold applies to every consumer of the norm, including separate Q/K/V paths, and bias handling follows the graph.
A rotation across RoPE needs a proof of commutation with every supported pair phase or explicit compensation at the RoPE edge.
Do not conflate an offline hidden-state rotation with the online activation transform required by a packed fast Walsh-Hadamard kernel.
Compare a float converted graph against the unrotated teacher at multiple tokens and seeded positions before calibrating the changed activations.

## DWQ, EXL3 and SplitCal

**DWQ (distillation-based weight quantization).**
Start from a decoded/fake-quant student and a pinned float teacher.
Use identical token IDs, attention masks and positions; generate teacher logits once or query a frozen teacher.
For teacher `P=softmax(z_ref/T)` and student `Q=softmax(z_student/T)`, minimize `KL(P||Q)` over valid positions; optional `T^2` scales gradients if the recipe calls for it.
Temperature here is a distillation hyperparameter, not the drafter's runtime sampling temperature.
Optimize only documented quantizer/trainable parameters through supported fake quantization; record rounding and optimizer settings.
mlx-lm `mlx_lm/quant/dwq.py` computes KL on temperature-scaled logits and uses holdout validation. Repack and re-score, since training-mode fake quantization is not the final byte-level proof.
Store teacher logits only if needed; with compressed teacher distributions retain omitted-mass information or label the metric truncated.

**EXL3 (trellis-coded weight quantization).**
A trellis defines legal state transitions and decoded values. One code cannot generally be chosen independently of its neighbors.
Use calibration covariance and optionally an orthogonal preprocessing basis as required by the codec.
Score candidate transitions with the codec's weighted/compensated distortion; use dynamic programming or the format's search to retain best path states and traceback packed codes.
Validate the search objective against an exhaustive tiny trellis and decode the chosen path using the runtime's own code tables.
Export exact state width, bit order, strides, codebook and transforms; charge every sidecar byte.
TensorFold `4919351e4` added EXL3 tooling and `504962824` a native Metal quantizer; neither proves a different codec's layout or performance.

**SplitCal (drafter calibration by decode policy).**
Collect greedy continuations at `T=0` and sampled continuations at `T>0` separately under the intended proposer/verifier pairs.
Record seeds, sampler settings, draft depth and accepted/rejected positions. Do not mix rejected drafts into accepted-prefix stats unnoticed.
Build candidate scales/weights from appropriate traces and evaluate all enabled lanes, including iteration cost and accepted tokens per target step.
TensorFold `46da3e018` uses separate greedy/sampled drafter calibration; a single aggregate acceptance score can hide a regression in the traffic mix's minority policy.
Apply G18 to target quality and the drafter's accepted useful work, not only to reconstruction proxy loss.

## Compare offline candidates fairly

Match group sizes and formats when isolating a change in calibration objective.
When formats change, put exact packed bytes, scalar reconstruction error, worst-cohort quality and measured offline cost in separate columns.
Exclude offline compute from serving throughput, but include on-device repack and any new activation transform where they actually occur.
If a rotation or scale is learned jointly across layers, measure an unquantized version after folding to distinguish graph rewrites from coding error.
Keep an unmodified protected baseline in the catalog so failed calibration never forces a comparison between two broken exports.
Record the actual source of calibration for every packed decision group, including those skipped or populated from a fallback.
Use one quantizer revision and packing ABI per comparison unless their difference is the factor under test.

### A hand-worked GPTQ boundary witness

Use one row, a fixed nearest-integer grid, and two processing blocks `[0,2)` and `[2,3)`.
Take `W=[0.40,0.65,0.80]` and `U=[[1,0.25,0.50],[0,1,0.75],[0,0,1]]`.
The second block starts at absolute column 2, so the first location in its error array is still zero.

| Step | Quantized value | Error feedback | Expected next state |
|---|---:|---|---|
| Column 0 | `0` | `e0=0.40`; subtract `0.40*0.25` within block | Column 1 becomes `0.55`; column 2 stays `0.80` until the block ends |
| Column 1 | `1` | `e1=-0.45`; no further in-block column | Store errors `[0.40,-0.45]` locally |
| Block boundary | n/a | Subtract `0.40*0.50 - 0.45*0.75` once | Column 2 becomes `0.9375` |
| Column 2 | `1` | No trailing columns; store at local index `2-2=0` | Codes `[0,1,1]` |

Use a tolerance for intermediates because the decimal inputs shown are not generally exact floats.
A code-only assertion may miss a doubled update while both compensated values stay in the same quantization cell.
The first boundary assertion therefore compares the **unquantized** column 2 before its code is selected.
For a stronger test, change `W[2]` to `0.22`: correct feedback gives `0.3575` (code 0), while duplicate feedback gives `0.495`.
Choose `W[2]=0.24` instead to push the double update across the threshold (`0.515` versus correct `0.3775`).
