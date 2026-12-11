---
name: offline-quantization-and-calibration
description: Produce high-accuracy sub-8-bit checkpoints via activation-aware calibration, Cholesky cross-group GPTQ, paired orthogonal rotations, multilingual/MoE token quotas, and Lagrange target-BPW mixing.
surprise_score: 8.3
surprise_tier: 4
effectiveness_score: 8.5
effectiveness_tier: 4
---

# Offline quantization, calibration and target-BPW mixing

## When to Use
### Mental Model (First Principles)

Quantization replaces a dense range of weights with a few representable values. With a symmetric signed four-bit grid `[-7,7]`, a weight of magnitude 14 makes the step 2: weights below magnitude 1 round to zero even if their input channels carry most of the signal. Uniform round-to-nearest (RTN) cannot see that signal. Calibration runs representative tokens through the float model and measures which errors matter before allocating bits. Bits per weight (BPW) is total in-scope stored bits divided by unique logical weights, not the label on a codebook.

Use the [algorithm matrix](references/calibration-algorithms-matrix.md) to choose a conversion method and the [data and gates playbook](references/calibration-data-and-accuracy-gates.md) to qualify its output. This skill produces checkpoint bytes; use [matmul and quantization ladders](../../../skills/common/m-regime-matmul-and-quant-ladders/SKILL.md) to run them and the [KV precision skill](../../../skills/common/kv-quantization-and-tail-accuracy/SKILL.md) for state compression.

## Quantitative Crossovers & Equations

Let `X` be input activations `[d_in,tokens]`, `W` the float weights and `Q` the reconstruction. Layer output error is `||(W-Q)X||_F^2`. An importance matrix (`imatrix`) uses channel energy (a diagonal proxy for `XX^T`); GPTQ (post-training weight quantization) uses `H^-1 = (2XX^T + lambda*I)^-1` and a triangular Cholesky factor of that inverse to propagate error into not-yet-quantized columns. A 4,096-wide FP32 covariance alone costs 64 MiB per live tensor; do not retain all expert covariances concurrently by default.

Activation-aware weight quantization (AWQ) searches scales `D` in `W D` and `D^-1 X`, then absorbs the inverse into the preceding norm/linear where every consumer agrees. SpinQuant/QuaRot rotate paired bases; `W' = R^T W R` for a square map with the same orthogonal basis at both ends. Test equivalence in float first; then quantify rounding loss. For a rare mixture-of-experts (MoE) expert with routing probability `0.001`, roughly 3,000 independent input tokens give a 95% chance of **one** route, not a 4,096-wide full-rank Hessian.

Choose one Pareto option per tensor under an exact byte ceiling. Rank candidates by `loss_i + mu*bytes_i` for a trial Lagrange price `mu`, then resolve the discrete budget with a Pareto dynamic program where feasible. Example: two equally sized tensors with choices at 3 and 5 BPW can meet 4 BPW by giving 5 bits to the one with the larger measured loss reduction. A BPW cap may have unused bytes: never round up to force a target.

## Step-by-Step Optimization Recipe

### Naive (Slow/Broken) vs. Optimized (Fast/Exact)

```text
# Naive: one bit width, one English corpus, no held-out task cohorts.
export(round_every_weight(checkpoint, bits=4))

# Optimized: only compare legal packed variants on representative inputs.
stats = collect(reference, prompt_cohorts, expert_and_mtp_quotas)
variants = measure_pack_decode_and_loss(checkpoint, stats, supported_formats)
mix = select_under_byte_cap(variants, fixed_container_bytes)
export_and_verify(mix, untouched_teacher_forced_and_task_sets)
```

1. Freeze checkpoint/template versions and calibration/holdout splits. Cover multilingual text, code, tool-call JSON and long contexts. Count tokens per routed expert and multi-token prediction (MTP) head, not just prompts. For static FP8/NVFP4, measure `amax` (largest absolute activation) and clipping by cohort at the real scale granularity.
2. Establish RTN and `imatrix` baselines. Track layer entropy, cosine, L2, zero density (ZD) and effective channel sparsity (ECS) as diagnostics, not substitutes for held-out output loss.
3. Escalate sensitive layers: use AWQ scale search, GPTQ cross-group error feedback, or a paired rotation before quantization. In blocked GPTQ store errors at `k-i` within `[i,j)`; update `[k+1,j)` now and `[j,end)` once after the block.
4. Where cost warrants it, compare DWQ (teacher/student KL distillation) and Hessian-aware EXL3 trellis search over code sequences. For speculative drafters use SplitCal to capture greedy (`T=0`) and sampled (`T>0`) trajectories separately. Preserve deployment sampling policy in the receipt.
5. Measure bytes **after packing**, including scales, codebooks, alignment and fixed sections. Deduplicate tied storage; a legal candidate must decode on the target backend. Use `scripts/bpw_budget_planner.py` for exact small/medium frontiers and rank diagnostics. Treat additive sensitivity as a proxy; reevaluate the exported mixed model.

## Cross-Engine Evidence

| Runtime | What to reproduce |
|---|---|
| llama.cpp `050439614` (#14891), `3f8af15a7` | GGUF activation statistics and separate calibration coverage for MTP heads (the `nextn` crash fix). |
| llama.cpp `30ec35ae2` (#15550) | Per-tensor Pareto filtering and Lagrange size/BPW selection; remeasure packed bytes. |
| mlx-lm `9974d3f` (#1880), `mlx_lm/quant/` | GPTQ block-local error buffer versus columnwise reference; independent AWQ and DWQ paths. |
| TensorFold `4919351e4`, `504962824`, `46da3e018` | EXL3 offline conversion and native Metal quantizer; split greedy and sampled drafter calibration. |
| TensorRT-Edge-LLM `tensorrt_edgellm/quantization/datasets/builtin.py` | `zh_en_mixed` addresses an English-only activation envelope; extend cohort and clipping checks to code and JSON. |

## Anti-Patterns & Reverted Traps

- Never route a calibration token to a rare expert by overriding its model router and then treat its statistics as natural coverage.
- Never rotate across unpaired branches, rotary axes, tied embeddings or normalization gains by assumption. Retain the transform explicitly or refrain from folding.
- Do not invert a rank-deficient Hessian without damping; damping does not synthesize missing observations. Escalate sparse experts to protected formats when evidence is weak.
- Do not claim a tight BPW cap from nominal codes, or trade away structured output or language parity for unchanged aggregate perplexity.

## Verification Contract

**G18 — calibrated-quant acceptance:** Apply the relevant [five-gate tier](../../../skills/common/five-gate-verification-and-negative-results/SKILL.md) (normally quantized) and predeclare task/cohort budgets for teacher-forced perplexity change, top-1 flips, tail KL, code execution, structured JSON validity and semantics, multilingual tasks and long-context retrieval. Compare native packed execution to the exact same fake-quant model for implementation parity; compare to the float teacher separately for quality loss. Record per-tensor loss/bytes, scarce expert or head coverage, clipping and failures by cohort.

Require packed-byte cap conformance, scalar reconstruction checks, float rotation parity, and a multi-group GPTQ regression against a columnwise oracle. Red controls include an under-covered language, double cross-group propagation and a mixed export above budget. Do not promote the calibration proxy's winner if G18 fails on a required cohort.
