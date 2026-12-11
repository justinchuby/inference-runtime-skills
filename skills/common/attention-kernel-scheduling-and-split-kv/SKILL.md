---
name: attention-kernel-scheduling-and-split-kv
description: Select vector and matrix attention paths, split KV work safely, and screen sparse index candidates with explicit error bounds.
surprise_score: 7.7
surprise_tier: 3
effectiveness_score: 8.1
effectiveness_tier: 3
---

# Attention scheduling, Split-KV and sparse selection

## When to Use
### Mental Model (First Principles)

Attention lets a token look back at earlier tokens by scoring their keys against its query and averaging their values. The key/value (KV) cache holds those past vectors, so during decode the hardware spends time reading them rather than rebuilding the prompt. A 32,768-token head with 128 numbers each in its key and value, stored as two-byte values, needs 16 MiB per full scan. During prefill, when the engine reads a whole prompt, saving every score is often even more costly than computing it. Look for low busy-core counts, repeated cache reads, or large temporary score allocations before rewriting the math.

[Read the complete dispatch and indexer playbook](references/attention-dispatch-indexers-and-mla.md) and the [modern attention and sparse indexers architecture guide](../../../docs/checklists/modern-attentions-and-sparse-indexers.md).

## Quantitative Crossovers & Equations

Online softmax computes a normalized exponential weighted average without a score matrix.
Keep `m` (largest score), `l` (sum of exponentials relative to `m`) and `o` (vector sum of similarly weighted values).
For score `s` and value vector `v`, set `m' = max(m,s)`, `a = exp(m-m')`, and `b = exp(s-m')`; update `l'=a*l+b`, `o'=a*o+b*v`.
Example: scores `0` and `ln(2)` (natural logarithm of two), values `3` and `9`, give `l=1.5`, `o=10.5`, output `o/l=7`.
An attention sink is a trained extra score `s_sink` with zero value: seed `m=s_sink, l=1, o=0` once, not once per split.

Grouped-query attention (GQA) shares one KV head across `g` query heads. Fold them into the effective matrix row count `M_eff=M*g`, where `M` counts query positions.
At `M=1`, a 16-row tile with `g=2` uses 2/16 rows; prefer vector (`VEC`) quantized dots if matrix multiply-accumulate (MMA) has to unpack and pad the remaining rows.
Use `g>4` as a measured NVIDIA heuristic (`fattn.cu:761`), not a portable operator law. Sweep head width `D` (elements) and context length `L` (tokens).

Split-KV partitions keys/values into `S` ranges and merges partial states, not normalized outputs.
Let `G` be unsplit thread blocks, `U` compute units, `a` desired blocks per unit, `C` minimum tokens per range.
Start from `S = min(max(1,floor(L/C)), max(1,ceil(a*U/G)))`, then cap by scratch and merge budget.
Example: `L=8192, C=512, U=80, a=2, G=16` starts at 10 ranges.

Sparse selection needs `L*(b_kv-b_idx) > k*b_kv + T_sel*W`, where `b_kv` and `b_idx` are bytes per token, `k` retained tokens, `T_sel` selection seconds and `W` sustained bytes/s.
Example: `b_kv=512`, `b_idx=32`, `k=2048` and `T_sel*W=480,000 B` put the break-even above 3,184 tokens before gather penalties.

## Step-by-Step Optimization Recipe

### Naive (Slow/Broken) vs. Optimized (Fast/Exact)

```text
# Naive: materialize every score and average independently normalized splits.
P = softmax(mask(Q @ transpose(K)))
return P @ V

# Optimized: load each tile, merge at a common exponent, divide once.
partials = parallel_map(canonical_kv_ranges, online_masked_state)
m = max_valid(partials.m, optional_sink_score)
l, o = optional_sink_mass_at(m), zeros(value_width)
for s in fixed_order(partials.valid):
    w = exp(s.m - m)
    l += w * s.l
    o += w * s.o
return o / l if l else zero_or_model_defined_empty_result
```

Fold siblings sharing keys into `M`, lay out the launch grid as `(rows, heads, slices)` for reuse, and parallelize merge across 16 subgroups where beneficial.
Use the `sdpa_split` mid-row bridge for speculative verify; store a 64-bit ancestor mask per row for at most 64 candidate nodes and validate shift bounds.
Pick fused causal masks, logit soft caps and output gates rather than separate score buffer passes.
Cache compiled attention plans by physical buffer capacity; pass live length separately to mask unused slots.
In absorbed multi-head latent attention (MLA), reuse the key latent prefix as values; visit key segments backward so the final shared-memory tile holds the prefix.
For query-sparse attention (QSA), screen with directed rounding and refine ambiguous cutoff cases; for Lightning sparse attention (LSA), sample, compact and radix-select without writing the full matrix.
Skip early prompt work only after proving which layers can affect committed state and final readout.

## Cross-Engine Evidence

- TensorFold `(rows, heads, slices)` and wider merge made their respective stages 23–33% and 40–42% faster in tested shapes.
- MLX #4723 and #4973 bridge the verify gap; `unslice_kv` #5061 cached capacity-keyed cuDNN (CUDA Deep Neural Network library) plans for a reported 106x replay-path gain.
- Basalt exact selection gained 30% above 770K tokens; Strata reduced one transient index scan from 40 GiB to about 250 MiB.
- uzu `RadixTopKSmall<sorted=false>` measured 4.7x selection and packs GQA heads with a shared sparse list.
- llama.cpp reverse-key traversal gives zero separate global value loads in the MLA alias case.

## Anti-Patterns & Reverted Traps

- Never add independently normalized partial averages; weight by their normalization mass.
- Do not sort sparse IDs by score unless the consumer requires it. Numerical order still matters for bitwise repeatability.
- Do not treat 3x tensor-float 32 (TF32; reduced-precision matrix input) as bit-exact FP32. Prove parity against the declared exhaustive selector.
- Never infer prompt skip solely from local window size: global readers, downstream layers and cache writes can carry earlier dependencies.

## Verification Contract

Sweep vector and matrix paths at `g={1,2,4,8}`, `D={128,256,576}`, `L={512,4096,8192,32768}` and short/medium verify rows.
Test empty and masked rows, nonzero sinks, ragged tails, delayed pages, `S={1,7,32}`, and ancestor masks at bits 0 and 63.
Require exact selected IDs and stable ties against exhaustive scoring; separately quantify approximation error of any deliberately approximate indexer.
Compare last-token and later decode state with and without prefill bypass.
