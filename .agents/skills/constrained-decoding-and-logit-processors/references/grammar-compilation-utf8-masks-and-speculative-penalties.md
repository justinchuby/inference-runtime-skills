# Grammar compilation, UTF-8 byte masks and speculative penalties

Build grammars on the CPU or equivalent control path, then pass immutable legal-token rows to the sampler.
Keep the recognizer's semantic state independent of bitmask memory addresses and batch slots.
Use the [text I/O skill](../../../../skills/common/tokenizer-template-and-streaming-text-io/SKILL.md) for exact template and family delimiter behavior.
Use the [async sampling skill](../../../../skills/common/zero-bubble-async-pipeline-and-sampling/SKILL.md) for mapped mask transport and read-completion fences.

## Compile a well-defined language

1. Validate the JSON Schema subset and resolve versioned local references with a bounded traversal.
2. Lower JSON lexical rules (escapes, numbers, whitespace) separately from structural rules (objects, arrays and required members).
3. Compile literals and enums as byte tries, and lower counted or nested productions to bounded recognizer states.
4. Normalize EBNF repetitions and optionals, reject unsupported constructs and calculate nullable rules.
5. Left-factor shared prefixes, then compile transitions with a bounded stack or an equivalent deterministic machine where possible.

A pushdown recognizer tracks a current state plus pending return positions (the stack).
It can remember that a nested object must close before its parent array.
A tokenizer mask asks whether a byte sequence can advance some current state to one that can still finish.
The recognizer must preserve the state across token boundaries and across partial UTF-8 scalars.
Use a scalar recognizer as a reference before merging equivalent item sets.

| Schema feature | Implementation choice |
|---|---|
| `enum`, `const` | Compile supported literal encodings; preserve JSON escape semantics |
| `required`, `properties` | Track required completion and constrain keys; distinguish missing from explicit null |
| Object property ordering | Choose a documented canonical allowed order or track recognized fields; never assume JSON objects inherently require one order |
| Arrays | Bound item count, nested depth and recursion independently |
| `oneOf`, `anyOf` | Preserve their different semantics; validate overlaps or refuse unsupported combinations |
| `pattern`, ranges, cross-field conditions | Use bounded implementations where supported; otherwise declare post-validation or reject |
| `$ref` | Bound expansion and resolved identities; do not fetch arbitrary external resources in the decode path |

Canonical serialization may define a valid subset rather than every valid JSON representation.
Document restrictions on whitespace, duplicate keys, numeric spelling and property order.
Do not represent unrestricted JSON as a fully constrained result when only syntax is enforced.
Retain schema ID and canonical compiler options in the mask cache key.

## Left factoring and resource limits

If `K` productions begin with the same `L` symbols, a direct frontier can hold `K` branches through those symbols.
On the shared prefix it does up to `K*L` symbol comparisons.
Factoring pays `L` comparisons and branches only at the distinguishing suffix.
For 32 alternatives with 12 common bytes and one distinct byte each, the linear alternative-list fixture does 384 shared-byte checks instead of 12.
A trie can combine the distinction into one outgoing-edge lookup.
Neither estimate covers stack merges, Unicode transformation or postfix ambiguity.

Use this rewrite only when branch meaning permits it:

```text
value = "shared" "x" | "shared" "y"
value = "shared" suffix
suffix = "x" | "y"
```

Keep acceptance, ordering-sensitive outcomes and diagnostics equivalent.
A schema may share a prefix and still have non-equivalent semantic side conditions.
Test factoring by comparing the before/after accepted language on pinned and generated short fixtures.
llama.cpp `108f73adf` factors matching; `cbaadc929` reports a 1.5x complex-grammar fixture gain, not a serving speedup for every schema.

### Bound ambiguous and zero-consumption work

Depth caps are mandatory for nested recognizers (`llama.cpp 48c9f08b7`).
A depth limit does not bound an ambiguous breadth of active states.
Track separate ceilings for rule count, references, depth, active stacks and transitions per byte or request.
Compute an epsilon closure with visited canonical configurations, not unbounded revisits of zero-byte transitions.
Analyze nullable cycles and reject any unsupported ones; a repeated stack growth without input is not a new token opportunity.
Deduplicate states only when the complete stack and semantic tracking fields match.
Cap compiled automata and cached masks by bytes and tenant scope.
Also bound tool argument bytes/items independent of token count.

Return an explicit compile/recognizer budget error with a schema ID, limit and observed count.
Distinguish a valid terminal state from an empty set of legal transitions at an unfinished state.
Release transient stack storage after every canceled request or branch.
Use synthetic small-limit boundary cases rather than expensive production-sized exhaustion tests.

## Byte-token trie and partial UTF-8

The vocabulary trie encodes raw byte payloads on edges and original token IDs at terminals.
Multiple IDs can share bytes but differ in protocol eligibility; preserve all IDs and their metadata.
Empty/control tokens follow explicit transitions outside the ordinary byte trie.
Walk the trie from the product of grammar state and UTF-8 state.
Prune a subtree only when no descendant can finish the current lexical/grammar unit legally.
Keep a terminal ID whose trailing scalar is incomplete but viable; test this even if that trie terminal has descendants.

| Byte state | First byte | Next-byte contract |
|---|---|---|
| ASCII complete | `00..7F` | Start a new scalar; JSON lexer still decides control-byte legality |
| One pending | `C2..DF` | `80..BF` |
| Two pending | `E0`, `ED`, others in `E1..EF` | `A0..BF`, `80..9F`, or `80..BF`, respectively, then normal continuation |
| Three pending | `F0`, `F4`, `F1..F3` | `90..BF`, `80..8F`, or `80..BF`, respectively, then normal continuations |
| Invalid lead/transition | `80..BF` as lead, `C0..C1`, `F5..FF` or illegal continuation | Refuse that transition |

For a grammar matching `"euro sign"` as one specific `U+20AC` scalar, bytes `E2 82 AC` are legal in sequence.
With tokens `E2`, `82`, `AC`, or `82 AC`, the initial mask keeps only viable leads.
After `E2`, the mask can keep `82` and `82 AC`, but not a fresh lead.
After `E2 82`, only compatible final continuation bytes count, and EOG remains masked.
Once `AC` completes the scalar and the grammar accepts, EOG can be eligible.
LiteRT-LM `llg_constraint_provider.cc:200-203` documents why a SentencePiece adapter must supply raw byte tokens rather than replacement text.
Do not reject a real encoded `U+FFFD` if the grammar accepts that scalar.

Keep the vocabulary trie, grammar program and statically forbidden IDs immutable and share them within their policy scope.
Memoize dynamic trie walks or masks only for exact grammar, stack, trigger and UTF-8 states at the same tokenizer revision.
Terminal bits `j%32` in word `j//32` denote legal token ID `j`; unused tail bits are zero.
With 151,936 IDs, one row is 4,748 words or 18,992 bytes.
Do not persist dynamic bitmasks whose lease describes mutable GPU-readable storage.
Time closure expansion, trie traversal and mask upload as separate intervals.

## Scope grammar activation with the protocol parser

Outside a tool window, preserve ordinary answer and reasoning generation.
Transition into grammar only when the selected family lexer recognizes an opener at an eligible state.
Inside a quoted argument, a text substring matching a close marker is not a close event unless defined by the family.
If a token completes the opener and carries body bytes, evaluate the whole transition on candidate state.
Likewise, a body-to-closer transition requires an accepting body and a valid family closing delimiter.
Carry parser state and grammar stack with each speculative row, not just the visible text prefix.
On branch rejection, discard tentative activations, parser state, and matching mask references.

## Verify branches with serial histories

Each verification row has a parent pointer to the input state it actually conditions on.
Let `C` be the ordered committed prefix and `A_i` the ordered ancestor tokens for row `i`, before the token whose score is being evaluated.
History is `H_i = C || A_i`; membership uses `set(H_i)` while frequency uses multiplicities and DRY uses order.
KV attention must expose the same ancestors, not a flat prefix in the tree's packed storage order.
If the engine indexes scores after the row's input token, explicitly include that input token and keep its predicted child outside.

| Row | Ancestor IDs added to `C=[1,2,2]` | Repeat membership | `count(2)` |
|---|---|---|---:|
| Root scoring a first token | `[]` | `{1,2}` | 2 |
| Score a child of A | `[3]` | `{1,2,3}` | 2 |
| Score a child of B | `[4]` | `{1,2,4}` | 2 |
| Score a child of A then A2 | `[3,2]` | `{1,2,3}` | 3 |

At A, token 4 must not be penalized merely because B exists.
At B, token 3 must not be penalized merely because A was laid out earlier.
At A2, a membership mask alone is insufficient if frequency or DRY is active.
The causal visibility matrix has columns for committed positions and tree nodes; each row enables only its legal committed positions and its ordered parent chain.
Grammar and penalty histories may use different windows by declared policy, but neither may include unrelated tree nodes.
Checkpoint counts and suffix state on branch, replay small ordered ancestry tails, or build row-local indexed deltas.
Do not permanently update the base counters before the target commits a path.

## Exact processor and sampler ordering

Pin a policy covering repetition, presence, frequency, DRY, no-repeat n-grams, logit biases and suppression.
First reject ineligible IDs and preserve that mask as a hard exclusion.
For the TensorFold repetition recipe, widen BF16 storage to FP32, then divide nonnegative repeated scores by `r` and multiply negative repeated scores by `r`.
If combining with additive penalties, specify their order relative to that sign test.
Define which prompt, reasoning and generated tokens are counted, the window, and whether `r<1` is supported or refused.
DRY may penalize completing a repeated sequence once its common suffix exceeds a configured length; specify boundaries, cap match/window work, and compare with ordered serial history.
Do not use a set when the policy depends on previous token order or counts.

| Stage in the declared chain | Reference behavior |
|---|---|
| Mask and FP32 processors | Legal support first; ordered biases and penalties never re-enable denied IDs |
| Temperature | Divide finite scores by positive `T`; handle the explicit greedy `T=0` path separately |
| `min_p` | Keep `x >= xmax + log(min_p)` on legal scaled scores, with the declared threshold equality |
| `top_k` | Retain up to `k` legal tokens using the reference rank/tie rule |
| `top_p` | Normalize over the current support, keep ranked tokens through the first threshold crossing |
| Draw | Renormalize retained support and sample using the request's declared RNG and tie policy |

mlx-lm `9df9689` adds XTC, a probabilistic filter that can remove high-probability choices under specific settings.
If supported, pin its insertion point, remaining-support floor, normalized reference set and RNG consumption.
Treat a sampler reordering as a distribution change until proved otherwise.
One seed's matching tokens do not prove equal categorical distributions.
Log deterministic empty-support or non-finite-score errors under the serving API contract.
Refuse non-identity penalties on backends that cannot carry row-conditioned history and FP32 processing.

## Gate receipt

Record compiler program size, peak stacks, bytes processed and p99 mask build time.
Verify accepting state, dynamic bitset, UTF-8 state and terminal cause against scalar cases.
At each split of a byte token, compare with full literal recognition and ensure forbidden controls stay masked.
Plant a sibling-history leak and a mask cache entry with the wrong UTF-8 state; require both to fail.
Compare FP32 logits and legal support before draws and measure categorical frequencies across many seeds.
Record sparse and dense grammar cases, warm and cold mask caches, and the row at which each budget was exercised.
