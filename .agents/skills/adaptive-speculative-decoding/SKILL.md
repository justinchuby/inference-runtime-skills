---
name: adaptive-speculative-decoding
description: Select, compress, budget, graph-stitch, and circuit-break speculative decoding across EAGLE-3/4, 1-pass DFlash2/Domino block diffusion, GPU DDTree pruning, context- and batch-priced survival budgets, and closed-loop EMA gating.
surprise_score: 7.7
surprise_tier: 3
effectiveness_score: 8.9
effectiveness_tier: 4
---

# Adaptive Speculative Decoding (`CAPE-Spec`)

## When to Use
### Mental Model (First Principles)
A cheap drafter guesses future tokens, and the target model checks several guesses in one forward pass instead of running once per token.
This pays off when checking more rows barely changes the time to read the target weights from device memory.
A long conversation can reverse that logic: each row may reread the large attention history, and expert models can fetch different weights for sibling guesses.
Rejected rows still cost time; only tokens actually emitted repay the round, and the verifier must still produce the target's next-token law.
In a profiler, compare bytes and wall time per emitted token, and look for gaps between draft, verify, and cache update kernels.

- Use for device-bound small-batch decode, copy-heavy stretches, native Multi-Token Prediction (MTP), or grammar-constrained generation.
- Diagnose low acceptance, long-context or high-batch regressions, and graphics processing unit (GPU) to host synchronization separately.
- Read the [drafter and controller matrix](references/drafter-and-controller-matrix.md) for executable contracts, layouts, and fallback rules.
- For a [diffusion target](references/diffusion-llm-decoding.md), qualify its remasking schedule and commit only finalized, prefix-stable KV; it is not an autoregressive verifier.

For native round replay or a verifier that batches candidate rows, use the [transaction and row-stability playbook](references/transactional-round-replay-and-row-stability.md) to prove publication, RNG advancement, and single-row parity.

## Quantitative Crossovers & Equations

### Exactness before throughput
At a verified prefix, let `p(i)` and `q(i)` be the target and actual proposal probabilities (dimensionless) for token ID `i`, conditional on that same prefix. Use normalized vectors over the **entire target vocabulary**; preserve every ID with positive target mass, and represent excluded proposal IDs by zero. Apply the intended history, temperature, penalties, and filters before normalizing each law. The proposal does not need strictly positive mass on every target ID.

1. Draw `x ~ q`. Accept it with probability `min(1, p(x)/q(x))` using a fresh independent uniform draw.
2. At first rejection, draw from weights `[p(i) - q(i)]₊ = max(p(i) - q(i), 0)` normalized over the entire vocabulary, emit that token, and stop the round.
3. If all proposals pass, draw a bonus token from the target at the extended prefix, unless a stop condition already fired.

The accepted mass `min(p(i),q(i))` plus the unconditional residual mass `[p(i)-q(i)]₊` equals `p(i)`. Example: `p=(.50,.30,.20)`, `q=(.25,.75,0)` gives acceptance probabilities `1` and `.40` on the two proposed IDs. Rejection probability is `.45`; its residual weights `(.25,0,.20)` recover the missing mass including the omitted third ID. This is a distribution guarantee with correct scoring and sampling, not equal seeded trajectories across sampler designs.

Tree caveat: pruning or selecting branches changes the proposal law; a block marginal or a score from a tree ranker is not the conditional `q`. If you cannot account for selection, sample **the target** at each visited prefix, follow a matching child only, and emit the target draw even on a miss. For zero temperature use target argmax with a fixed tie rule. Never independently reject each sibling and choose any survivor.

### Price completed work, not acceptance alone
Let `AL` be mean emitted tokens per completed round (including a correction or bonus where emitted); record accepted draft count separately. Let `t_d`, `t_v`, and `t_o` be draft, verify, and other nonoverlapping round costs in milliseconds (ms), and `t_1` matched plain cost in ms/token. Approximate speedup as `AL × t_1 / (t_d + t_v + t_o)`. Measure round wall time directly when stages overlap.

- **Worked crossover:** on Thor, Qwen3.8-27B serial feature-fused EAGLE-4 code yielded `9.13 / (23.81+68.36) × 1000 ≈ 99 tok/s` (6.04× vs 16.39 tok/s). Twelve serial draft passes repeatedly read weights. On chat EAGLE-4 did 47.41 tok/s (`AL=4.37`); one-pass DFlash2 plus DDTree did `5.01 / (9.75+69.92) × 1000 ≈ 63 tok/s` (+33%). Acceptance length alone, including suggested `6.5`/`5.5` crossover bands, is a fixture heuristic.
- **Batch and context:** `M = B + sum(m_b)` verify rows, with `B` active lanes and `m_b` proposed rows for lane `b`; `L_kv` is live key/value (KV) history in tokens. Profile linear layers by `M` and attention by `L_kv`, row count, sharing, and dequantization. For a chain with `m` proposals and conditional acceptance fractions `c_j` at depth `j`, expected emissions before stop clipping are `1 + sum_{i=1..m} product_{j=1..i}(c_j)`. Three `.7` chances yield `2.533` tokens, not `3.1`. For trees use measured reach by depth, not independent sibling products.
- **Out-of-core mixture of experts (MoE):** `U(m) = E[1-(1-k/E)^m]` expected distinct experts per layer for `m` routed rows, `E` experts and `k` selected experts per row, assuming independent uniform routes. With `E=512,k=10`, one row touches `10`, 16 touch about `139`. Multiply by measured bytes per missed expert, or price exposed miss time, then compare against observed unions; skew, reuse and overlap break the model. At ~87% acceptance, a random-access memory (RAM)-spilled fixture still lost 11–13%. Start at width 0–2 on spill and expand only if measured tokens/ms improves.

## Step-by-Step Optimization Recipe

1. **Capture a baseline.** Fix model, precision, hardware, driver, workload, and sampling policy. Sweep graph buckets, batch, context, and residency. Log emitted tokens, accepted proposals, draft/verify time, KV and expert miss bytes, and graph seams. Include depth/width zero in every plan.
2. **Choose a proposal family.** Use feature-fused serial EAGLE-3/4 for predictable code. DFlash2 uses parallel masked rows, depthwise convolution, and a register-resident bilinear selector. Domino adds a gated recurrent unit (GRU) rollout to block-16. Compare DSpark, LiLiCorr, JetSpec, and native MTP; uzu chains DFlash → Weaver → ConfidenceHead. Diffusion-assisted MTP keeps `[A,T1,MASK*6]` (anchor, first proposal, six masks) in one graph. For copies, boot-check the 48-row N-gram path (no draft weights, some scratch).
3. **Reduce draft-only bytes.** Calibrate a group-32 four-bit affine head (`affine4`) and 64K draft vocabulary; add least-recently-used (LRU) context rows. Keep the full target head and freeze the ID map per round.
   Guard EAGLE feature fusion and DFlash's final layer in 16-bit floating point (FP16) or brain floating point (BF16). Recode MTP linears to microscaled FP8 (MXFP8) at load. For exact greedy target shortlisting, use safe bounds or full fallback.
4. **Prune and stitch on device.** DDTree log-normalizes and ranks candidates, then selects a prefix-closed tree. Pack `[T_exec,ceil(S/32)]` 32-bit words for `T_exec` verify rows and `S` addressable key positions; use self-attending dummies without persistent writes.
   Chain draft → verify → extend with device length, page and state fixups. Share draft matrix multiplies across greedy and sampled lanes, with independent request/position streams. Skip unread prefill outputs, never live state writes.
5. **Make grammar and stochastic matches explicit.** For XGrammar jump-forward, graft only tokens forced under the actual tokenizer and grammar state; snapshot/restore parser before branch traversal. In depth-first Euler order skip dead subtrees with `dead_until = node.trie_end + 1`; processing a rejected node is constant-time, excluding any clearing of its skipped slots. For `CoupledDraft`, share token-keyed Gumbel noise `(seed,pos,token_id)` and commit the actual target draw, reusing a branch only on a match; do not combine this with the independent rejection ratio.
6. **Commit with the correct counters.** Let `D` be proposals actually verified and `A` the accepted prefix of those proposals (counts, not emitted count). With one pending anchor, the target wrote `D+1` rows; the serial draft wrote `D`, ending just before its last proposal. Rewind target `D-A` and draft `max(D-A-1,0)`. With `D=4,A=1` trim 3 and 2, respectively. If `A=D`, the serial drafter must still absorb the final accepted proposal before the bonus; a committed-only block drafter or recurrent state uses a different contract.
7. **Close the loop.** `MtpGatingPolicy` uses exponential moving average (EMA) of warmed milliseconds divided by EMA of emitted tokens. Skip step 0; use a 32-round half-life and 16 samples as a starting point.
   Disable over `1.05×` plain cost and re-enable below `.95×` on four-step probes every `64 × 2^f ≤ 512` plain steps (`f` backoff exponent, capped at 3). Bootstrap plain cost first. `10 ms / 2 tokens = 5 ms/token` loses against a `4.5 × 1.05 = 4.725 ms/token` threshold.

### Naive (Slow/Broken) vs. Optimized (Fast/Exact)

```python
# Naive: fixed width; uses draw(p) on rejection, which double-counts overlap.
x = draw(q)
emit(x if uniform() < min(1, p[x] / q[x]) else draw(p))
```

```python
# Optimized inner step: p and q are full-vocabulary conditional probability rows.
x = draw(q)
if uniform() < min(1.0, p[x] / q[x]):
    emit(x)                         # Continue to next verified prefix.
else:
    emit(draw_weights([max(a-b, 0.0) for a, b in zip(p, q)]))
    end_round()                     # No later proposal is under the new prefix.
```

## Cross-Engine Evidence

| Runtime / evidence | Mechanism and measured fixture (not a guarantee) |
|---|---|
| TensorRT-Edge-LLM `471d34d6`, `23aa9e4d`, `f98267ff` | Thor: EAGLE-4 6.04× code; DFlash2 3.86× chat; Domino+DDTree 18.97× vs FP16 but 5.55× vs matched low-bit baseline. DDTree +3.5–36.8% end to end for +4–9% verify time. |
| TensorFold `a13efbe9`, `b43b10f`, `#2941` | 48-row copy +15.6–16.1%; affine4 +16.4% code; sampled MTP +15–24% at 4–5 streams; unread prompt tail −11.7% time to first token. At 121K context fixed width 15 lost 51% vs width 3; adaptive beat fixed 3 by 6.17%. |
| vLLM `#47808`, `#52228`, `#52816`; SGLang `#32219`, `#56601` | Survival times profiled graph cost avoids B300's −33% fixed-depth loss at 256 concurrent lanes. In-graph metadata removes ~0.5 ms/round host seam; B200 DFlash +34.4% at 32 lanes. |
| LiteRT-LM `952bf286`, `c31744fe`; mlx-lm `dfd2d3e` | Warmed probe breaker; split integer-eight-bit signatures 2.7–3× MTP speed, −415 MB resident memory; asymmetric rewind confirmed for serial draft. |

## Anti-Patterns & Reverted Traps

- **Faster kernel, slower engine:** TensorFold `#3305` sped 3–4 row verification by 5.9%, moved a time-based heuristic from 3.08 to 2.98 tokens/round, and lost 3.2% throughput at two streams. Refit the controller and re-run it end to end.
- **32K vocab cliff:** 64K draft-only was 1.04× at unchanged target quality; 32K was 0.97× as out-of-vocabulary misses cost acceptance. No universal vocab floor; test rare tokens, tools, and code.
- **Accidental law changes:** raw target logits are not draft log-softmax; never normalize both over the draft shortlist. Unordered FP16 MoE atomic sums can flip near-tie greedy results; sum in fixed routing order in 32-bit floating point.
- **Graph correctness by shape alone:** poison padding in tests, fence alias reuse, retain live parser state, and keep recurrent commits off rejected branches. Fix both compute cost and state traffic before widening a tree.

## Verification Contract

1. Use plain decode as oracle: exact greedy token hash and next-state parity on singleton, mixed, and batched lanes. Check all-accept, immediate rejection, residual-only IDs, stop tokens, tree siblings, and every rewind boundary.
2. At positive temperature, compare independently sampled conditionals against the full target using confidence intervals and Kullback–Leibler divergence (example budget `<.002` with adequate volume). Check seeded solo/batched identity only for the same sampler and counter policy.
3. Compare warmed, interleaved runs on 4K code, 32K chat, 128K context, high concurrency, and spilled experts. Inspect room for cache growth and tail latency, report plain fallback/probe overhead and worst-case speedup; `≥0.99×` is a test target, not a promise.
4. Verify no per-round host synchronization in device-resident paths; log trace and byte counters. Re-test bucket crossings, changed precision, grammar rollback and finite outputs after graph capture or driver changes.
