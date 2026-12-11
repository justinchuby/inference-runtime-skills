# Calibration data, packed budgets and Gate G18

Use the [calibration skill](../SKILL.md) and [algorithm matrix](calibration-algorithms-matrix.md) to generate legal checkpoints.
This guide covers how to measure support, allocate bytes and decide whether the resulting checkpoint is deployable.

## Dataset engineering and coverage

Start from intended serving cohorts, not an arbitrary number of short strings.
Pin the checkpoint, tokenizer, chat template, context policy, target sequence generator, and seed before making splits.
Separate calibration, selection/dev and qualification/test by source and duplicate cluster, not by random chunks of the same document.
Keep three ledgers: prompts per cohort, *valid* tokens at each operator, and worst-case activation or expert coverage.
Padding, truncation and teacher/draft role changes affect those denominators.

| Cohort | Capture | Holdout check |
|---|---|---|
| Multilingual prose/dialogue | Deployment languages, code-switching, multiple scripts and token densities | Report language-specific NLL, task accuracy and clipping |
| Code | Source and indentation, long files, mixed natural language and symbols | Frozen test harness, executable pass@1, not just syntax |
| Tool-call JSON | Real templates, escaped strings, nested arguments, identical tool schemas | Schema validity **and** argument/tool-choice correctness |
| Long context | RoPE positions below/at/above original length, chunked prefill, old and recent history | Retrieval by distance plus cached/cold teacher-forced logits |
| MoE | Natural routing of all expert inputs, including low-frequency domains | Per-expert row count, conditioning, router top-k and downstream task loss |
| MTP and draft lanes | Actual future-token head inputs; greedy vs. sampled continuations with seeds | Per-head loss and accepted tokens per target step |
| Multimodal (if shipped) | Representative encoder/talker languages, content and length/shape bins | Evaluate each exported component and end-to-end beyond the text path |

Use real language-balanced and request-family mixtures when fitting `amax` (max absolute activation) for static FP8/NVFP4.
TensorRT-Edge-LLM `tensorrt_edgellm/quantization/datasets/builtin.py` documents `zh_en_mixed`: alternating Chinese Wikipedia with English CNN/DailyMail because English-only coverage misses Chinese Qwen3-Omni Next Talker activations.
That is evidence for the tested Talker setup, not evidence that either corpus covers code or tool calls. Add those cohorts deliberately.
Likewise, `checkpoint/embedding_quantization.py` and `quantization/models/attention_scale.py` show why calibration belongs to the actual component, not a single global scale.
For max code magnitude `C`, the simple symmetric scale is `amax/C`; record whether this is at tensor, channel, block or another scope.
With global scaling even a few outliers can make small activation values unrecoverable; compare stronger local scales or protected precision before choosing percentile clipping.
Capture observed `amax`, selected scale, saturation fraction and percentile tails per layer/component/cohort, on both calibration and holdout.
Do not treat low average clipping as proof when a particular language, expert or head has repeated spikes.
For position coverage record *actual logical positions* and distance-to-key bins. Thousands of short prompts do not calibrate long-context attention paths.

### Practical collection policy

1. Make a deterministic round of every required cohort and store the natural per-layer dispatch/activation counts.
2. Expand undercovered strata and continue at longer lengths, using the exact production chat/tool wrappers.
3. Keep a weighted deployment mix for core objective estimates and an unweighted per-cohort ledger for acceptance. Oversampling rare cohorts is a fitting choice, not a claim about their traffic share.
4. Plot held-out saturation/loss and expert coverage as corpus size grows. Stop only when predeclared coverage and stability checks hold or a protected/unsupported case is documented.
5. Freeze manifests before fitting the final candidates; never tune on the qualification set and call its scores unbiased.

Record a digest of data IDs/order, rendered token IDs, model and adapter identity, precision, preprocessing, quantizer code and output recipe.
Report truncation counts, invalid records, excluded source categories and how dynamic branches were activated.
For held-out structured outputs, include the application-level accepted output (e.g. parsed argument object), not just raw token equality.

## MoE rare experts: quotas, rank and damping

Let `p_e` be the marginal probability that a token routes to expert `e` at an actual layer.
For top-k distinct experts, inclusion probabilities sum to `k`; they are not probabilities for one categorical sample unless `k=1`.
Use an empirical pilot and log probability/skew by cohort, layer and dispatch slot.
For independent tokens with stable `p_e`, miss probability after `N` inputs is `(1-p_e)^N`.
For confidence `c` of at least one route, solve `N >= ceil(ln(1-c)/ln(1-p_e))`; handle `p_e=0` as unreachable under that mix.
When `p_e=0.001`, the 95% first-hit forecast is 2,995 input tokens.
Covering *all* rare experts is stronger: with `E` experts and tolerated whole-model miss probability `delta`, a union-bound planning heuristic budgets each expert miss at most `delta/E`.
Autocorrelated prompts and domain shifts can invalidate the independent-hit forecast; use it for sample planning, then inspect measured counts.

If `X_e` holds `N_e` routed input columns of width `d_in`, then `rank(X_e X_e^T) <= min(d_in,N_e)`.
Repeated rows, quantizer clipping, and correlated activations can reduce empirical rank even after that count is met.
Choose an initial token quota `q_e=ceil(alpha*d_in)`, e.g. `alpha=2` as a planning knob, not a guarantee of rank.
For `d_in=4096` with only 24 routed tokens, target 8,192 leaves a deficit of 8,168; the undamped rank is at most 24.
At `p_e=0.001` the quota requires about 8.19 million total input tokens **in expectation**. A high-confidence quota needs a binomial lower-tail design under independence or an empirical resample.
Budget by observed expert coverage, not by identical corpus lengths across architectures.

| Observation | Action |
|---|---|
| No natural routes | Find a real cohort that activates the expert or retain protected precision; mark statistics missing. |
| `0<N_e<d_in` | Collect more rows; use positive damping if trying GPTQ and compare diagonal/RTN/higher-precision fallback. |
| `N_e>=d_in` but small pivots or narrow spectrum | Sweep conditioning-aware diagonal damping, avoid fragile inverse, and verify on fresh rows. |
| Adequate support and stable covariance | Measure candidate loss with holdout rows and deploy only when task/cohort gates pass. |

Use `lambda=eta*mean(diag(H))` with a positive floor and a logged `eta` grid; first fix a wrong H normalization rather than hiding it with damping.
Inspect eigenvalue estimates or Cholesky pivots, not just whether code returns an inverse.
Damping repairs matrix conditioning, not out-of-distribution coverage; a damped model with unknown expert quality remains unverified.
Do not override router selection and then call the altered hidden inputs natural calibration data.
Keep router-gate precision stable while measuring expert candidates so the support distribution itself does not move.

## Sensitivity, packing and target BPW

Compare candidate reconstruction losses on the same tokens, normalization, reference and fold order.
Calibrate comparable nonnegative losses for all tensors; a raw SSE on a large tensor and a mean SSE on a small one are not immediately addable.
When feasible, score one substitution at a time against the float teacher by downstream KL/NLL to catch protected tensors and redundant objectives.
Measure interactions by re-exporting finalists; one-at-a-time losses are not ground-truth joint losses.

| Protect first when uncertain | Why / evidence to inspect |
|---|---|
| Embedding and `lm_head` | Every path depends on them; inspect rare vocabulary, tied bytes, logit margin and rank flips. |
| MoE router `gate` | Small logit error can switch expert identity; inspect k-th to (k+1)-th margin and route changes. |
| `ssm_out`, `attn_v`, `down_proj` | Outputs feed residual paths and can amplify error; measure recurrent/attention parity and cross-layer spillover. |
| Independently shared/MTP branches | Shared storage or reused state magnifies semantics changes; validate tied owners and every served decoding mode. |
| Remaining dense projections | Start with measured Pareto choices and promote only where the holdout supports it. |

Sensitivity hierarchy is a search order, not a universal rule that these tensors must always be kept high precision.
One decision group represents one physical packed object or a set of coupled objects with explicitly enumerated compatible options.
For each tensor option `j`, record serialized byte cost `b_ij` and estimated loss `ell_ij`; include scales, codebooks, format tails, required alignment and padding.
Count fixed metadata and untouched resident/file objects once and check real serialized size. Do not mix file bytes with expanded runtime residency.
Use **unique logical weight count** `P` for BPW; tied tensors count once according to declared owner. Runtime replicas and state are separate budgets.

### Discrete optimization

Select one option `j_i` per tensor, minimize `sum_i ell_i,j_i` such that `fixed_bytes + sum_i b_i,j_i <= cap_bytes`.
Set `cap_bytes=floor(target_bpw*P/8)` or `floor(max_gib*2^30)` with exact decimal input.
An integer capacity is a hard ceiling, not a request for exact equality: some bytes may be unreachable.
Discard an option when another has no larger byte cost and no larger loss, with one strict inequality; handle ties deterministically.
For trial multiplier `mu>=0`, choose each option independently by `ell_ij + mu*b_ij`.
Subtract `mu*(cap_bytes-fixed_bytes)` from the relaxed sum to get a lower bound on feasible loss, even if those picks exceed the cap.
llama.cpp `30ec35ae2` (#15550) is the upstream per-tensor Pareto/Lagrange size-target precedent.
Discrete search can land between multiplier-supported points. To certify the optimum, accumulate a frontier of `(bytes,min_loss,predecessor)` after each tensor, dropping dominated prefixes.
Example: with 8 weights each, sizes `(3,6)` for A and `(3,5)` for B, losses `(7,0)` and `(4,0)`, one fixed byte, and a 9-byte cap, choose A-low/B-high (loss 7); uniform low costs 7 bytes for loss 11.
No single price picks that mix: buying B's upgrade needs `mu<=2`, but declining A's upgrade needs `mu>=7/3`.
At a tighter cap, return infeasible if even the cheapest mix cannot fit. If state limits are exceeded, do not report an approximate result as exact.

`scripts/bpw_budget_planner.py` accepts CSV with one line per `(tensor,format)`, exact packed bytes and comparable loss:

```csv
tensor,weights,format,bytes,loss
a,8,low,3,7
a,8,high,6,0
b,8,low,3,4
b,8,high,5,0
```

Give it `--catalog` with `--bpw` or `--max-gib`; the example uses `--bpw 4.5 --fixed-bytes 1`.
`--json` emits exact fractions as strings, including the Lagrange lower bound, loss and budget result, and compares the best uniform legal format when one fits.
Use `--max-states` for a resource guard, not a beam width; over-budget or aborted exact search yields no chosen plan.
For expert planning, pass `--experts` with columns `expert,d_in,observed_tokens` and optional `route_probability`; supply a unique layer/expert identity.
`--quota-multiplier` sets the routed quota, and `--confidence` prices one hit only. The reported rank is an upper bound, not a measured rank.

## G18: acceptance, not selection

1. Freeze float teacher, fake-quant reference, packed artifact, served backend, model/template identity, cohorts and their pass/fail thresholds before qualification.
2. Verify exact bytes and layout reconstruction, and then native vs. fake-quant output at the same shapes and positions. Unexplained implementation deviations are not calibration loss.
3. Score the packed model vs. the float teacher with identical next-token targets (teacher forcing). Record first failures by layer/token/cohort and report both strong and weak strata.
4. Run independent free-generation task tests: structured JSON schema/arguments, code pass@1, multilingual task slices and long-context retrieval at declared distances.
5. Apply the relevant [five-gate](../../../../skills/common/five-gate-verification-and-negative-results/SKILL.md) tier and all predeclared task/cohort limits. Ship only a measured mixed export that passes both.

For tokens with target `y`, use `NLL=-mean(log P(y))`, `PPL=exp(NLL)`; report both `PPL_quant-PPL_ref` and `exp(NLL_quant-NLL_ref)-1` (relative change).
Top-1 flip rate is disagreement on identical inputs, with an explicit tie policy and margin distribution. Record positions with the greatest teacher confidence or where tool/readout behavior depends on near ties.
For tail KL, compute teacher-to-candidate KL on stable log-softmax distributions, and report p99/max and affected cohorts.
If comparing only top-K logits, include a matched remainder-mass bucket and label it a coarsened lower bound; a tiny coarse KL does not establish fine-grained tail parity.
Retain log base, denominator (valid tokens), mask policy, quantile rule and sample count.

| Planted regression | Expected detection |
|---|---|
| Remove calibration language | Increased activation saturation and/or that language's held-out task or KL failures; if not, use a demonstrably discriminating fixture. |
| Drop rare expert stats | Quota/rank receipt marks the expert uncovered; no claim of validated low-bit quality for it. |
| Apply trailing GPTQ feedback twice | Post-block weights and codes disagree with the columnwise oracle. |
| Swap tool argument value but retain valid JSON | Semantic tool-call check fails despite syntactic acceptance. |
| Ignore tied bytes or hidden alignment overhead | Serialized cap or catalog-vs-file byte ledger fails. |

Receipt: record data/weight/export digests, method and fold order, packed formats and bytes, activation ranges, quotas and conditioning, device/kernel identity, fixed seeds, cohort metrics and negative controls.
Keep the reference checkpoints for failure localization; a winner by aggregate loss without a passing required cohort is not a deployable artifact.

### Decide when to recollect, refit or protect

- **Cohort clipping without format mismatch:** recollect the failing cohort on the original model and compare scales without changing the backend or graph.
- **Healthy per-tensor loss but composed model failure:** test protected-tensor substitutions on dev and recalibrate additive sensitivities before a larger sweep.
- **Native differs from fake-quant:** reduce to one stored group and inspect scales, signed codes, byte alignment and cast order before tuning calibration.
- **Quota shortfall without a route-producing cohort:** mark the expert unqualified for the aggressive format and model the size of protecting it.
- **Disk cap passes but runtime OOMs:** report residency and repack peaks separately; a checkpoint budget cannot certify served memory usage.

Retain paired prompt IDs and seeds so the effect of a recollection is attributable.
Use prompt-level pairing or resampling for uncertainty when a long document supplies many correlated tokens.
Keep tail samples large enough that the reported p99 is meaningful; report the count and largest individual failures for small cohorts.
After any refit or policy change, qualify the new artifact with a frozen independent set rather than merging old and new receipts.

### Minimal quality receipt by cohort

| Record | Example scope, not a threshold |
|---|---|
| Identity | Exact checkpoint/packed digests and tokenizer/template revisions |
| Coverage | Language/request type, valid token count, length/distance bins and number of independent prompts |
| Teacher forced | Relative PPL change, top-1 flips and the teacher margins, full-vocabulary KL p99/max |
| Free generation | Valid JSON / correct arguments separately, seeded code pass@1, multilingual task outcomes |
| Failures | First divergent stage, expert/layer if relevant, reproducing prompt ID and applicable cap/scale |
| Status | Pass, fail or unmeasured with a reason; no averaging away failed required cells |

Aggregate deployment-weighted performance only after required cells pass; use the cohort table to explain the remaining tradeoff.
Do not treat reconstructed logits computed on calibration prompts, generated examples from a single seed, or a guessed router probability as qualification.
