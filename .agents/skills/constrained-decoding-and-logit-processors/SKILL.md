---
name: constrained-decoding-and-logit-processors
description: Compile left-factored recursion-capped tool grammars, build partial-UTF-8 byte-token bitmasks, and apply speculative-ancestry logit penalties without corrupting distributions.
surprise_score: 8.1
surprise_tier: 3
effectiveness_score: 7.7
effectiveness_tier: 3
---

# Constrained decoding and logit processors

## When to Use
### Mental Model (First Principles)

A logit is a score for a possible next token. A grammar mask removes tokens that would make the output impossible to finish correctly: after opening a JSON object, an arbitrary sentence is not a valid continuation. Tokens do not line up neatly with grammar symbols. A single token can contain punctuation and part of a word, or only the first byte of a three-byte UTF-8 character. In speculative decoding, the verifier scores several possible continuations at once, but each row must see only the history of its own branch.

Use when structured or tool output is invalid, mask construction occupies the decode critical path, or greedy/stochastic behavior changes when speculative verification is enabled. Read the [grammar, UTF-8 mask and penalty reference](references/grammar-compilation-utf8-masks-and-speculative-penalties.md) and run the [grammar and penalty probe](scripts/grammar_and_penalty_probe.py).

## Quantitative Crossovers & Equations

Left factoring rewrites `A -> shared x | shared y` as `A -> shared tail`, `tail -> x | y`. For `K=32` alternatives sharing `L=12` bytes before distinct one-byte tails, unfactored prefix work is `K*L=384` byte tests to keep all candidates alive; a factored path handles 12 before branching. The tail still costs work, and the change does not guarantee a 32x service gain. Cap depth, active stacks, closure work and cache bytes independently: depth 8 alone does not bound the number of ambiguous stacks.

For vocabulary size `V`, a packed row is `ceil(V/32)` 32-bit words. `V=151936` consumes 18,992 bytes per row; 16 verify rows consume 303,872 bytes before alignment. Sharing identical construction results can save CPU work, but separate device rows or leases may still be necessary. Use the [async pipeline skill](../../../skills/common/zero-bubble-async-pipeline-and-sampling/SKILL.md) for pinned Unified Virtual Addressing (UVA) transport, buffer ownership and device overlap.

For repetition factor `r>1`, a repeated nonnegative score `x` becomes `x/r`; a repeated negative score becomes `x*r`. At `r=1.2`, `3` becomes `2.5` and `-3` becomes `-3.6`; the latter must not become more likely. Frequency and presence are subtractive: `x -= alpha*count + beta*(count>0)` under that contract.

## Step-by-Step Optimization Recipe

### Naive (Slow/Broken) vs. Optimized (Fast/Exact)

```text
# Naive: parse independently decoded Unicode and penalize all draft IDs.
mask = grammar.accepts(decode_tokens_individually(vocab))
sample(apply_penalty(logits, prompt + flat_tree), mask)

# Optimized: preserve raw token bytes and isolate per-row branch state.
state = state_after(committed_prefix, row.accepted_ancestors)
mask = legal_byte_tokens(grammar, state, utf8_state, token_trie)
scores = process_fp32(logits, mask, row_history(state))
sample_in_declared_order(scores, temperature, min_p, top_k, top_p)
```

1. **Compile a declared schema subset.** Lower supported JSON Schema to normalized extended Backus-Naur form (EBNF), then a bounded pushdown recognizer (finite control plus a stack). Keep JSON syntax, supported schema semantics and any post-validation separate. Left-factor shared prefixes, remove duplicate branches, and refuse unsupported keywords or bound violations explicitly. Cap rule count, depth, active stacks and epsilon (zero-byte) work.
2. **Construct masks from bytes.** Walk a trie of raw vocabulary pieces over cloned grammar × UTF-8 states; a trie arc consumes one byte, and a terminal marks a vocabulary ID. Keep valid unfinished scalars when some legal continuation remains. Mask malformed bytes, content-ineligible controls and EOG until a valid accepting state with no pending scalar. Cache immutable trie structure; key dynamic masks on complete state and grammar/tokenizer revisions.
3. **Scope tool activation to protocol state.** Recognize the checkpoint's trusted `<tool_call>` opener at a valid parser boundary (see [text I/O and channel syntax](../../../skills/common/tokenizer-template-and-streaming-text-io/SKILL.md)). Do not constrain `<think>` or ordinary answer text unless the request declares that policy. If one token completes the opener and begins JSON, replay the suffix into the grammar before committing that token. Release the grammar only at an accepting tool close.
4. **Build history in branch order.** Initialize counters from the committed prefix as configured, then incorporate only the row's accepted draft ancestry. Repetition and presence use membership, frequency uses counts, and DRY (a repeated-sequence penalty) uses the ordered suffix. Exclude the current candidate before scoring it, and exclude siblings and future/rejected nodes. Reconcile histories and RNG only for the chosen path.
5. **Apply a declared sampling chain.** Widen logits to FP32 before penalties and bias; keep forbidden IDs forbidden at every stage. For the TensorFold-style chain apply temperature, min-p (relative to max), top-k, then top-p (cumulative mass). Explicitly specify where optional processors such as XTC run. Refuse non-identity processing when the backend cannot honor it; report empty support rather than sampling from the unmasked distribution.

## Cross-Engine Evidence

| Runtime | Evidence and scope |
|---|---|
| llama.cpp | `108f73adf` left-factors grammar matching; `cbaadc929` reports about 1.5x for complex grammar fixtures; `48c9f08b7` requires a recursion limit. |
| LiteRT-LM | `llg_constraint_provider.cc:200-203` avoids a SentencePiece conversion that replaces invalid byte fragments with `U+FFFD`; masks need raw byte-token semantics. |
| TensorFold | `5f92dce77` uses a tokenizer-compat source for the grammar compiler; `glm-repetition-penalty.md` widens BF16, applies sign-aware repeat penalties and limits membership to committed history plus accepted ancestry. |
| mlx-lm | `9df9689` introduces XTC (exclude top choices); its stochastic application changes the sampler contract, not grammar legality. |

## Anti-Patterns & Reverted Traps

- Never mask a token because its standalone Unicode decode is incomplete. Refuse it only if the byte/grammar successor is dead, or if the protocol forbids that ID.
- Do not treat parsing JSON as equivalent to enforcing all JSON Schema keywords. Post-validate every completed object against the advertised schema if the compiler cannot enforce all constraints.
- Do not share masks across states with different UTF-8 continuation bytes, trailing grammar stacks, trigger modes or token-control maps.
- Do not apply penalties to a flat batch of siblings, apply BF16 arithmetic before widening, or reorder filters for convenience without distribution parity.
- Do not silently relax the grammar on resource exhaustion or an empty mask.

## Verification Contract

Compare supported-language acceptance with a scalar reference and verify exact token masks against raw bytes, including overlong or surrogate refusals, partial valid sequences, EOG and an opener crossing a token boundary. Test caps at the limit and one beyond it, measuring active stack count and mask-build p99 separately from device transport.

Build a two-sibling draft tree with different repeated IDs and one future token. Compare masks, ancestry counters and processed logits with one serial run per path, then check accepted IDs, RNG commits and stochastic distributions under the declared filter order. Deliberately use flat history once and require a mismatch. Log a diagnostic on all-masked rows identifying the grammar state and configured bounds without exposing request text.
