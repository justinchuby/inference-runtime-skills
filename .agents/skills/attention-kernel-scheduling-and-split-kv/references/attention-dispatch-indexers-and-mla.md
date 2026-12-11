# Attention dispatch, online softmax and indexer playbook

For exact checkpoint contracts across `MLA`, `DeepSeek V3.2 DSA`, `DeepSeek V4.1 CSA2/CED`, `Qwen 4 QSA` (`1×TF32->3×TF32`, `LSA`, `QSAROWS`, `AttnWinDev`), `MoBA` vs `NSA`, `Gemma 4 K==V` & shared-KV anchors, and `ERNIE-5.5 HCA`, pair this playbook with [Modern attention and sparse indexers](../../../../docs/checklists/modern-attentions-and-sparse-indexers.md).

Inputs are query rows `Q`, cached key rows `K` and value rows `V`. One score is `dot(q,k)/sqrt(D)`, where `D` is the number of key channels.
Apply causal and tree masks to the scores before exponentiation. A masked position affects neither the maximum nor the denominator.
Use full precision for the running maximum, denominator and weighted numerator unless the format explicitly defines an alternative.

## Exact online softmax structure

Read tiles, hold a stable exponent reference, and never write full attention probabilities to external memory.
An individual state `m,l,o` stores the maximum, sum of shifted exponentials and weighted value numerator.
The empty state is `(-infinity,0,zero_vector)`; handle it before subtracting `-infinity` from itself.

```python
from math import exp

def merge(a, b):
    ma, la, oa = a
    mb, lb, ob = b
    if not la:
        return b
    if not lb:
        return a
    m = max(ma, mb)
    wa, wb = exp(ma - m), exp(mb - m)
    return m, wa*la + wb*lb, [wa*x + wb*y for x, y in zip(oa, ob)]

def singleton(score, value):
    return score, 1.0, value
```

Within a tile, first get valid row maxima, exponentiate relative to them, and contract weights with values.
At merge, apply the exponent frame to both numerator and denominator. Normalize exactly once.
Example: partials `(0,1,[3])` and `(ln(2),1,[9])` give `(ln(2),1.5,[10.5])`, hence `[7]`.
Log-sum-exp (LSE) is `m+ln(l)` for a nonempty state; storing normalized output and LSE instead is equivalent in real arithmetic.
For an attention sink logit, add `(s_sink,1,zeros)` once in the merge, or initialize the sole no-split state with it.
Implement softcap (e.g. `c*tanh(score/c)`), head-wise output sigmoid and log-length query scaling at their model-defined points.
Do not treat mathematical associativity as floating-point bit parity. Fix split boundaries and order when the contract requires parity.

## Choose vector, small matrix or broad matrix

`M` counts query positions, `g=Hq/Hkv` is the grouped-query attention (GQA) ratio, `L` is KV length, and `D` is head width.
Pack `M*g` query rows over a tile that shares one KV head. For `M=1,g=8`, eight useful rows share one key/value fetch.
At short decode and small `g`, `VEC` or vector dot (`dp4a`, four byte products) avoids padded tiles and shared-memory dequantization.
llama.cpp `fattn.cu:761` uses a trained-by-measurement GQA crossover around `g>4`; Vulkan has separate conditions. Model width or long context can shift crossover.
Bench `M_eff>4` with `D>=256` or `L>=8192` as candidates, not a universal if-statement. Some kernels gate on `g`, some on effective rows.
Choose matrix multiply-accumulate (MMA), cooperative matrices or Apple's NAX matrix path only when tile fill and unpack savings beat VEC.
On speculative verify, `sdpa_split` bridges several query positions without forcing a 64-row prefill tile.
Example: five positions with GQA 8 give 40 rows; MLX #4723 reported 54 to 119 tokens/s versus the regressed path at 32K on M5 Max.
MLX #4973 lowered the folded-query crossover from `>32` to `>8` on older fixed-register M1/M2 paths; do not port that cutover blindly to M3+.
In sparse kernels, pack query heads of a **single** query position into tile rows when positions choose different block lists. uzu reduced register count from 126 to 110 this way.

## Split-KV: occupancy, locality, merge and scratch

Base grid `G = B*Hkv*ceil(M*g/BQ)` for `B` sequences and query tile height `BQ`.
Try `ceil(a*U/G)` splits to fill `a` blocks per compute unit `U`, capped by minimum keys per split, device memory and merge time.
Tiny split ranges pay extra launch and partial traffic. Uneven lengths require work-to-sequence offsets, not invalid empty threads that read past page bounds.
For float stats, scratch bytes are about `rows*heads*splits*(D_value+2)*4`.
Example: 16 rows, 8 heads, 32 splits and width 128 require `2,129,920 B` scratch.
Keep scratch at an address stable for captured graphs and mask unused splits. For bitwise tests use `fixed_split_size` independent of active batch.
uzu used a matrix-path seed about `round(sqrt(k_len/max(q_len,16)))`, promoted to `ceil(4*gpu_cores/base_groups)` only when the latter doubled the seed.
Its SIMD seed used `k_len/150` subject to fill bounds; its long-prefill path used 2,048-key segments and a 256 MiB scratch cap.
Take page length, head width, dtypes, candidate shape, active sequences, transitions, output layout and stream capacity as explicit tuning inputs.

In the launch mapping, place nearby rows and heads with overlapping data close in block order, then slices. TensorFold `(rows,heads,slices)` reported 23–33% benefits.
Use a wide pass-2 merge, e.g. 16 subgroups consuming `(slice, d)` strides with stable scalar statistics; results reported at 40–42% faster stage time.
For exact arithmetic scale 1, avoid unnecessary accumulator multiply; compare generated code and non-finite gate behavior.
MLX #5061 keys cuDNN (CUDA Deep Neural Network library) plans by backing KV capacity using `unslice_kv`, not by live sequence length.
Actual length and offsets still mask padding; capacity is an allocation/capture key, not an attention limit override.
Fail validation on unexpected capacities rather than silently slicing to stale bounds. The measured plan replay result (~106x) is not a request-wide speedup.

## Tree masks and positional contracts

For up to 64 candidate nodes, `uint64_t` per query row stores ancestry in 8 bytes, 512 bytes total at 64 queries.
Check committed-prefix visibility separately; do not use a bit shift by 64 to treat committed tokens as branches.

```text
if key_pos < tree_start:
    keep = key_pos < committed_end
else:
    bit = key_pos - tree_start
    keep = 0 <= bit < candidate_count and ((mask[query] >> bit) & 1)
```

For larger arbitrary trees, uzu uses depth-first traversal intervals: `k_start <= q_start <= k_end` in inclusive encoding.
Store true sequence positions for rotary embedding and causal masking; permutation of selected block IDs is not permission to change positions.
A ring sliding window computes visible spans before iterating blocks; a noncausal lookahead may partition behind and ahead separately.
One fused ancestor kernel can gather prefix and branch keys, write the candidate cache, and reduce softmax once; it must not overwrite committed state.

## Sparse and exact indexers

Compare dense bytes with index bytes plus selected KV loads and selection latency. Include missed coalescing, metadata and partial tail blocks.
A sparse path that saves KV bytes but launches a multi-pass indexer can lose below 4K–16K; measure the actual crossover.
An example query-sparse attention (QSA) indexer averages four to 64 keys before positional transform/rotation, uses small query heads and retains selected block IDs.
uzu uses positive-only per-head match contributions and always appends the incomplete trailing block outside the competition.
`RadixTopKSmall<sorted=false>` skips score sorting and emits IDs in natural column order (4.7x measured over a sorted path); retain deterministic tie rules.
TensorFold/Strata can use cluster distributed shared memory for a radix histogram; coalesce equal-bin atomics via lane match.
For float scores, radix requires an order-preserving key: canonicalize NaNs and signed zero per contract, then transform the sign bit and append inverse ID for lowest-ID ties.

### Conservative 1xTF32 to 3xTF32 filter

Tensor Float 32 (TF32) reduces input significant bits for matrix operations. Separate vectors into high and low TF32 pieces.
The exhaustive 3xTF32 reference forms `S3 = qh*kh + qh*kl + ql*kh` using its declared accumulation; it omits `ql*kl`.
Pass 1 computes `S1 = qh*kh` in 16 matrix operations per studied tile instead of 48.
Use `eps_b = ||qh||*||kl_b|| + ||ql||*||kh_b|| + mma_slack`, with block `b` and Euclidean norms rounded outward.
Record hardware rounding slack explicitly; Basalt used an additional 16-units-in-last-place term for its matrix path.
Use `__fadd_ru`, `__fmul_ru`, `__fsqrt_ru` for upper bounds and downward rounding for lower endpoints.
Let `T1` be the kth approximate score and `E=max(eps_b)`. The true threshold lies in `[T1-E,T1+E]`.
Discard scores whose upper bound is strictly below `T1-E`. Scores whose lower bound exceeds `T1+E` are guaranteed members, but refine if exact rank order is required.
Refine ambiguous intervals with 3xTF32 and use the exact tie break. Example: `T1=10,E=0.3`; a score `9.5±0.1` cannot enter, while `9.8±0.15` must be checked.
Basalt reported exact selected set parity and +30% decode beyond 770K tokens; Strata reported +5.2% for a 256K prefill case.
This proves equality to the exhaustive 3xTF32 selector under the rounding model, not to all FP32/FP64 references. Test hardware and adversarial near ties.

### Lightning sparse attention (LSA) without score materialization

1. Sample scores (e.g. stride 24) and use a 256-bin histogram with a Floyd–Rivest selection step to propose a conservative threshold per row.
2. Scan all keys in tiles (256 blocks batched over 64 queries in Strata), writing only `(score,id)` satisfying threshold minus safety margin.
3. Find the exact cutoff among compacted candidates via four byte-radix passes on the score/ID key.
4. Fall back to exhaustive selection if the cap overflows, retained count is too small, or the threshold guarantee cannot be established.

With 262,144 blocks and 40,960 query rows, full FP32 materialization is 40 GiB. Strata `916715005` reports about 250 MiB for candidates, about 160x lower.
Smaller 256-row streaming chunks can also bound allocation, at the cost of fewer rows per scheduling group.
Approximate centroid screening (e.g. Ward merging of nearby groups) must be labeled approximate unless exact upper envelopes justify exclusion.
When using graph buckets, compute the true padding cost of discrete capacity choices; masked tiles still issue work unless gated.

## Multi-head latent attention: reverse K and prompt bounds

Projection absorption moves the up-projection of keys into the query side and the value expansion into the output side.
Decode with a 576-channel K row split into a 512-element content latent and a 64-element rotary suffix; V is exactly the same content latent.
Visit the rotary suffix first, then all content segments, keeping the final content tile live for value use.
Use a synchronized shared SRAM (static RAM) alias and do not release the buffer until all value consumers read it.
If dtype, stride, base or representation differs between K prefix and V, dispatch the independent path. With the alias, separate global V loads are zero.
In prefill, expanded lower-dimensional query/key/value paths can win over latent width despite extra representation work.

For local windows in upper layers, propagate dependency intervals backward from retained final states and cache writes.
Basalt's DeepSeek-V4.1 shape has 20 steps with 127-token lookback and a 128-token tail: `20*127+128=2668`.
Earlier chunks may terminate at layer 20 only when later upper layers have no reachable dependencies besides the shared layer-20 cache.
uzu's `readout_steps` omit trailing state-free, KV-shared layers on the first `N-1` prompt rows; only final row runs readout plus head.
Reported reductions are roughly 30–50% of time-to-first-token computations in applicable models, not a blanket rule for windows or tied caches.

## Verify before claiming an attention win

### Cross-regime test matrix

| Stage | Sweep | Discriminator |
|---|---|---|
| Quantized decode | `{1,2}` rows, GQA `{1,2,4,8}`, head size `{128,256,576}` | VEC/MMA cutover, actual dequant cost and tile fill |
| Verify | 2–64 logical rows with shared and divergent ancestors | Branch mask semantics, folded rows and scheduler time |
| Long prefill | 4K–1M context when supported | Scratch bounds, fallback rate and selected-score traffic |
| Split merge | 1, 7, 16, 32 and padded captured splits | Max/stat layout, deterministic order and fully empty subtiles |
| Absorbed MLA | K prefix aliases and intentionally nonalias variants | No independent V loads only in the qualifying representation |

### Diagnose a selection cliff

If selection time spikes for nearly tied scores, inspect the fraction of intervals crossing the cutoff.
An exact filter that refines every score remains correct but should switch to the exhaustive path when extra passes are observably slower.
For a materialization strategy that must write candidates, track `rows * cap * record_bytes` before launch.
Example: 64 rows, 4,096 candidates per row, eight-byte `(score,id)` records require 2 MiB.
For sparse block lists, retain exact boundary masks if a block straddles the end of one active sequence, even though its physical allocation is complete.
If Split-KV gain vanishes under 16 independent requests, reduce split count or use fixed splits only for the batch-invariant variant.
If correctness differs only with sinks, count sink contributions; a sink mistakenly injected into 16 splits contributes 16 copies before normalization.

- Match masked, empty, all-equal, large-logit and nonfinite cases to the model contract; never let `0*NaN` bypass a mask.
- Sweep folded rows, split counts, ragged pages, sink effects and shared-prefix versus independent merging.
- Prove exact set and ordered tie parity for interval selection; measure approximate recall and downstream accuracy for approximate paths.
- Count actual external memory reads and writes for reverse-K aliases and indexer scan; separately time spectrum of kernel launches.
- Compare cold prefill, real decode, and full verify-plus-acceptance traces for the same host and format.
