---
name: new-model-bring-up-and-golden-parity
description: Execute the B0-B9 new-model bring-up ladder, bisect layer-by-layer numerical divergence with shape-preserving golden traces, and enforce per-op backend conformance.
surprise_score: 8.4
surprise_tier: 4
effectiveness_score: 8.6
effectiveness_tier: 4
---

# New-model bring-up and golden parity

## When to Use
### Mental Model (First Principles)

A checkpoint is a set of learned tensors and the instructions for interpreting them. A runtime can read every byte and still attach it to the wrong head, position, or normalization. One duplicate beginning-of-sequence (BOS) token can shift every position while generated prose still sounds plausible. Instead of asking two engines to generate independently, feed both the same known token IDs at every step (teacher forcing). If layer 2's output matches and layer 3's normalization fails on the same saved input, investigate normalization before optimizing attention or sampling.

Use the [divergence matrix](references/divergence-symptom-to-cause-table.md) to choose the next probe and the [operator harness](references/op-conformance-harness.md) to check a new backend before a full forward. In a repository checkout, use `docs/checklists/new-model-bring-up.md` as the Day-0 receipt.

For packed models converted by different runtimes, use the [packed-weight provenance playbook](references/packed-weight-provenance-and-parity.md) to separate exact transport from quantization changes before comparing logits or speed.

## Quantitative Crossovers & Equations

For reference `r` and candidate `y`, normalized mean square error (NMSE) is `sum((y-r)^2) / sum(r^2)` for a nonzero reference. Relative L2 is its square root. Record max absolute error and the declared near-zero floor as well as cosine; `[6,8]` vs `[3,4]` has cosine `1` and NMSE `1`. Count non-finite elements separately; allow negative infinity only at declared mask positions.

For target ID `t`, negative log likelihood (NLL) is `logsumexp(z) - z[t]` for logits `z`. Compare per-token deltas and top-1 agreement; compute Kullback–Leibler divergence (KL) from full normalized distributions in the declared direction. Report the tail and stratify by position, including the first token past the checkpoint's declared original context.

## Step-by-Step Optimization Recipe
### Naive (Slow/Broken) vs. Optimized (Fast/Exact)

```text
# Naive: free-run two models, flatten logits, raise tolerance when text changes.
compare(sample(port(prompt)), sample(reference(prompt)))

# Optimized: rule out identity errors, then isolate the first failing boundary.
assert render_bytes_and_ids(port, fixture) == render_bytes_and_ids(reference, fixture)
gold, got = trace_teacher_forced(fixture.ids, fixture.positions, fresh_state)
probe = first_captured_failure(gold, got, declared_contract)
replay_with_same_saved_input_and_state(probe, isolate_operator=True)
```

| Step | Exit witness |
|---|---|
| **B0 Reference** | Pin checkpoint, build, tokenizer/template, device, attention path, storage/accumulator types and cast points. Repeat the trusted run; report its own spread and non-finite count before setting policy. |
| **B1 Config** | Normalize supported nested and legacy fields by checkpoint revision. Distinguish missing, explicit null, and incompatible aliases; refuse unknown required variants and conflicting values before allocating. |
| **B2 Text I/O** | G15: match rendered bytes, ID sequence, BOS ownership and end-of-generation ID set. Check raw ID replay independently of streaming readout. |
| **B3 Weight map** | Match every physical source tensor to one import rule: consumed, intentionally aliased, or schema-declared exclusion with reason. Refuse unexplained leftovers or duplicate loads. Fold `1+w` into a norm scale once if that is the supported representation; keep independent multiply scales as runtime metadata when folding harms quantization range. |
| **B4 Embedding** | Compare gathered rows before and after the documented scale/cast, including tied readout and draft-side embeddings the runtime will execute. |
| **B5 Layer/operator** | Compare block residuals, final norm and logits, then replay the first bad block on a saved matching input and state. Probe normalization, raw projections, rotary position embedding (RoPE), head map/mask, softmax, mix and writeback. For recurrent and routed blocks include gates, banks, router IDs, and combine order. Keep real dimensions and physical byte strides. |
| **B6 Distribution** | On named real-model fixtures, teacher-force NLL, full-distribution KL and top-1 at short and long positions, below/at/above `original_max_position_embeddings` where supported. Separate free-run observations. |
| **B7 Modes** | Compare fresh/resumed, prefill/decode, sliding-window attention (SWA) around wrap, left-padded multi-sequence batches, thinking toggles, tools and multi-turn history rewriting. Exercise partial speculative commits if supported. |
| **B8 Quantization** | Prove byte decode and compare against a scalar path with the same quantized semantics first; compare the quantized variant to the higher-precision reference separately for quality. |
| **B9 Frozen goldens** | Store immutable reference tokens, logits and selected shaped taps with provenance, declared tolerances and negative controls. Replay in continuous integration (CI); compare changes to the old artifact before explicitly approving a refreshed one. |

Coarse taps narrow the suspect region, but error cancellation can make a later tap match again. Scan captured taps in execution order; missing taps are unverified, not matches.

## Cross-Engine Evidence

- llama.cpp `53b9ff20f` fixed missing exported RoPE frequency base; `2b36825cb` fixed a missing Gemma draft embedding scale. `3b602ce5b` fixed an unloaded root-mean-square norm epsilon; `18f9f7bef` cached original-model tokens and logits for offline conversion checks.
- mlx-lm `29040de` and `d0aa560` cover nested `rope_parameters` and `rope_scaling: null`; `72be8c9` covers left-padded batch position offsets.
- TensorFold `985e26ceb` refuses leftover checkpoint tensors, `214f1dc90` preserves the reference's float32 RoPE table across bfloat16 storage boundaries, and `6d07a0dc9` records fail-before kernel controls.

## Anti-Patterns & Reverted Traps

- Never accept the same element count as semantic shape equality, or assume a checkpoint converter and kernel agree on Q/K permutation.
- Never infer whole-model parity from one toy shape, short prompt, aggregate cosine, or fluent continuation.
- Never reset poisoned state by multiplying it by zero: `0.0 * NaN` stays NaN (not a number). Order a real fill before the next reader.
- Never use candidate outputs to overwrite the oracle that identified the regression.

## Verification Contract

**G16** requires the applicable B0–B9 witnesses at real checkpoint dimensions, reference-repeat variation, per-layer evidence, teacher-forced distribution and top-token results, and the feature matrix. Any missing required probe, unexpected non-finite value or unresolved first divergence blocks parity. Mark an unsupported mode explicitly and do not claim it passed.

`../five-gate-verification-and-negative-results/SKILL.md` owns model-level tolerance tiers and general verification. Record the chosen policy before comparison. The operator harness uses local oracle bands to find broken implementations; passing it cannot waive model-level quality or serving gates.
