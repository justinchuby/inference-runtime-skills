---
name: positional-encoding-and-numerical-stability
description: Match NORM vs NEOX RoPE weight permutations, preserve long-context phase precision via FP32/FP64 range reduction, and guard FP16/BF16 overflow, softcapping, and QK-norm boundaries.
surprise_score: 8.9
surprise_tier: 4
effectiveness_score: 8.0
effectiveness_tier: 3
---

# Positional encoding and numerical stability

## When to Use
### Mental Model (First Principles)

Rotary position embedding (RoPE) turns pairs of query (Q) and key (K) channels like hands on a clock. Each pair turns at its own rate, so a Q/K dot product can distinguish relative positions. If you connect the wrong two channels, the tensor still has the right shape and a position-zero test still passes. If you use a coarse clock, adjacent tokens can share a phase. Check this path when short prompts work but long retrieval, mixed-length batches, or cached continuations fail, or when live activations go non-finite.

Start with the [RoPE variant matrix](references/rope-variant-matrix.md) for what the checkpoint means and the [numerics cookbook](references/numerics-overflow-and-precision-cookbook.md) for how to compute it. The bundled `scripts/rope_layout_probe.py` isolates layout, frequency and phase errors without weights or hardware.

## Quantitative Crossovers & Equations

For rotary width `d`, `NORM` pairs `(2i,2i+1)` and `NEOX` pairs `(i,i+d/2)`. Permute both Q and K projection output rows and biases offline when changing layouts; `R_norm P = P R_neox`, where `P` reorders the channels. Keep the corresponding Q/K norm weights, partial tail and cache representation consistent with the new basis. Never permute V to fix a Q/K layout bug.

Default inverse frequency `f_i = theta^(-2i/d)` gives angle `p*f_i` radians at absolute position `p`. One unit in the last place (ULP) at angle `2^k` is `2^(k-fraction_bits)`. BF16 spacing is 2 rad at 256; FP32 spacing is 0.125 rad at 1 Mi (1,048,576), versus 0.0625 at decimal 1,000,000. These are spacings, not measured error; round-to-nearest on one operation can lose half that spacing before trig.

YaRN blends the original and stretched frequencies across a ramp and commonly applies `mscale = 0.1*ln(s)+1` for stretch `s > 1`; `s=8` gives about 1.208, or about 1.459 on a dot product if both full heads are scaled. Llama 3 smoothly blends by **wavelength**, not pair index. LongRoPE switches short/long factors at `original_max_position_embeddings` under the checkpoint's table policy, not at every KV page.

## Step-by-Step Optimization Recipe

### Naive (Slow/Broken) vs. Optimized (Fast/Exact)

```text
# Naive: one position and theta for every layer, low-precision phase.
q, k = rope_bf16(q, k, batch_column, global_theta)
scores = softcap(q @ k.T + mask)

# Optimized: table identity and precision are explicit.
q, k = apply_model_qk_norm_and_rope(q, k, row_positions, layer_recipe)
scores = softcap_fp32(scaled_qk_fp32(q, k), cap)
out = guarded_attention(scores, visible_keys, values)
```

1. Normalize legacy/nested fields once and reject conflicts as `BadRopeConfig`. Resolve pairing, rotated width and tail, norm order, scaling and precision before allocating a table. Gemma 4 can use separate `theta_local`/`theta_global` plus a proportional partial `rotary_dim`; its exponent denominator can remain the full head width.
2. Derive positions from each row's starting KV (key/value) offset and valid tokens, not padded columns. For 3D `MROPE`/`IMROPE`, keep original time, row and column positions and use the exact axis-to-pair mapping. Do not collapse position gaps when pruning media.
3. Keep phase construction at least FP32, or use FP64 Cody-Waite (small-interval reduction with split constants) where measured phase error warrants it. Narrow sine/cosine once at the contracted storage boundary. Match a reference's FP32 table when testing reference parity; a mathematically better FP64 table is a different numerical policy.
4. Compute embedding scale and residual adds wide. Before an FP16 store, prevent overflow at magnitude 65,504 with a wider representation or the checkpoint's explicit clamp. Accumulate RMSNorm in FP32, initialize epsilon, and implement `(1+w)` only for offset-parameterized norm weights.
5. Apply `cap*tanh(x/cap)` in FP32 to model-defined score/logit terms **before** masking; then skip all-masked rows before subtraction or division. Reject non-finite live logits before argmax (index of maximum score); keep deterministic ties and never select from an all-invalid row.

## Cross-Engine Evidence

| Runtime | What to reproduce |
|---|---|
| llama.cpp `1fa7f1c48`, `6023692b1` | YaRN `truncate=false` preserves fractional ramp endpoints; per-model `build_rope` and shift tests catch wrong rerotation. |
| mlx-lm `36ecb26`, `72be8c9` | SuScaled/YaRN scale the input slice without in-place mutation; reuse layers require per-row left-pad offsets. Inspect `SuScaledRoPE` table policy, not just its name. |
| TensorRT-Edge-LLM `cpp/runtime/state/ropeCache.cpp` | Compare type, rotary width, maximum table length and the applicable common/variant fields; extend the key when adding new numerical policies. |
| TensorFold `engines/vulkan_tf/src/ergo_rope64.zig`, `ea07e1482`, `3175e268b` | Uncontracted FP64 reduction plus explicit trig narrowing; fast-math softcap is not bit-exact; guard argmax against NaN. |

## Anti-Patterns & Reverted Traps

- Never treat `theta`, scaling type or a layer class alone as the table or rotated-K cache key. Short/long table migration changes old keys too if the whole request moves to a new basis.
- Never apply a scale twice (coefficients plus post-dot temperature) or cap a masked `-inf` score into a finite value.
- Do not multiply padded rows by zero to clean poison: `0.0 * NaN` stays NaN. Skip reads or explicitly fill dead rows.
- Do not equate wider accumulation with a safe narrow store, or assume fusion preserves alignment and tails. See `docs/checklists/compiler-and-shader-flags.md` for finite-math and contraction controls.

## Verification Contract

**G17 — position and numerics:** Run identical teacher-forced IDs at positions `0, 1, L0-1, L0, L0+1, max_position` (`L0` is original context length), where supported. Compare Q/K before and after RoPE, untouched tails, table entries, masks/row validity and logits. Exercise actual model widths, left-padded batch versus solo, chunked versus monolithic prefill, KV reuse/shift versus cold replay, and multimodal axis gaps. At longest supported context require finite live activations, expected mask sentinels, and the declared phase/trig budget.

Plant missing permutation, wrong boundary, poisoned pad and softcap-after-mask red controls; prove fused-kernel dispatch and guard integrity. Set tolerances with the [five gates](../../../skills/common/five-gate-verification-and-negative-results/SKILL.md) and keep the reduction/rounding contract from [batch invariance](../../../skills/common/determinism-batch-invariance-and-autotuning/SKILL.md). The probe checks scalar witnesses, not model quality or GPU parity.
