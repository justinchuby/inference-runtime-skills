# Masked diffusion and block-diffusion language decoding

This is for a diffusion **target** that generates text, not an autoregressive
target using a diffusion drafter. Use the [parent skill](../SKILL.md) for
proposal verification and its exactness contract. A masked denoising step
updates several positions at once and does not implement that verifier law.

## 1. Attest the model's visibility contract

LLaDA, Dream and RND1 illustrate masked text denoising. Implement the mask,
position IDs, mask token, score alignment and timestep interface of the
specific checkpoint and sampler. Do not select defaults by family name.
Prompt tokens are immutable conditioning; padding is not a mask token.
Some models use shifted logits or a schedule conditioning input; establish
which logit row predicts which position with a tiny reference.

| Contract | Visibility | Reusable state |
| --- | --- | --- |
| Full-sequence bidirectional | The intended prompt and all valid active positions may interact bidirectionally | None by default; cache only an isolated conditioning path proven invariant |
| Semi-autoregressive block-causal | Earlier committed blocks and the current block; no future blocks; current block is internally bidirectional | KV from committed blocks with invariant positions and visibility |
| Autoregressive verification | Earlier tokens only, or an exact ancestor mask for tree verification | Accepted prefix under the target's separate contract |

A sampler that unmasks blocks in order does **not** make a fully
bidirectional checkpoint block-causal. Changing a future token can change
old states in the full mask, even if an earlier block's token IDs are fixed.
Likewise, a globally changing timestep can invalidate committed-prefix KV
unless the architecture treats prefix KV as independent of that signal.

For four positions in two blocks (`1` means visible):

```text
full bidirectional         block-causal
1 1 1 1                    1 1 0 0
1 1 1 1                    1 1 0 0
1 1 1 1                    1 1 1 1
1 1 1 1                    1 1 1 1
```

Pad invalid keys and queries; preserve absolute position/window policies
at the active boundary. Make a future-block leak red control by replacing
future embeddings with sentinels. An off-by-one score alignment test should
have different expected tokens at adjacent positions.

## 2. Define remasking as a policy

At each step produce a candidate for each eligible masked position, compute
its confidence/uncertainty from the distribution required by the sampler,
and decide which candidates become visible next step. Some policies may
reopen already filled positions; distinguish them from absorbing schedules
where an unmasked position never becomes masked again. Never change the prompt.

| Policy | Typical selector; verify against the checkpoint/sampler |
| --- | --- |
| `ORIGIN` | Native time/noise schedule selects positions stochastically; not a confidence sort |
| `ENTROPY` | Prefer low entropy `-sum(p*log(p))` (equivalently rank by negative entropy descending) |
| `MARGIN` | Prefer a larger separation between the top two probabilities |
| `CONFIDENCE` | Prefer higher probability of the proposed token; equals top-1 probability only for a greedy proposal |
| `RANDOM` control | Rank eligible positions with independent random priorities under the selected count schedule |

Use stable FP32 normalization and the model's specified filtering order.
Whether confidence scores use pre- or post-temperature/top-p probabilities
changes the algorithm: record it alongside proposal temperature and RNG.
Mask ineligible scores before top-k; handle all-ineligible and tied rows.
Use per-request stable position/step RNG keys to avoid batch-order drift.
Don't reuse one noise sample for both token choice and unrelated schedule
decisions unless the native algorithm calls for that coupling.

```text
state = [immutable_prompt, masked_active_rows]
for s in schedule:
    logits = denoise(committed_prefix_readonly, state, s, intended_mask)
    candidates = propose(logits, request_rng, eligible_positions)
    selected = rank_and_choose(candidates, logits, policy, budget(s))
    state = next_noisy_state(state, candidates, selected)
    if valid_and_converged(state, history, stop_contract):
        break
finalize_or_fail_at_cap(state)
```

## 3. Publish only final, prefix-stable KV

1. Store provisional K/V in per-request scratch with explicit lifetime.
   Never write masked-step K/V into persistent prefix blocks, even when some
   candidate tokens will ultimately survive.
2. Resolve a full final token vector for the active block. If the last
   forward saw any earlier candidate, mask, or different conditioning,
   its K/V are not the finalized rows; recompute under the commit contract.
3. If the model proves earlier committed blocks independent of future
   rows and timestep changes, stage final KV and publish after the fence.
   Otherwise run with transient state and do not claim a prefix-cache hit.
4. Bind reusable cache entries to model revision, prefix identity, mask,
   positions, stable conditioning, precision and tenant. An incomplete
   block is not interchangeable with a full block or an autoregressive page.
5. On cancellation drop provisional state without advancing prefix length.
   Scope writes and completion callbacks to the active request generation.

The dangerous case is an unchanged token whose neighboring token changed:
its hidden state and KV may change via bidirectional attention even if its own
ID stayed fixed. Compare cached block transitions against cold full replay of
the **same block mask**, with final state and logits, not just output text.
Use poisoned scratch and two requests that reuse the same allocation to
expose provisional writes and stale completion.

## 4. Set work and stopping budgets

A fixed schedule is the baseline. Sweep steps and block length independently:
spreading one weight read over more rows can improve throughput, while long
blocks increase active attention and delay visible text.
Price latency per **committed** token, not per mask proposal. Include actual
steps, final-token replay, cache publication and first-block wait.
An illustrative 16-position block in 8 steps with 2 ms execution/step plus
2 ms commit costs 18 ms; if EOS leaves only six payload tokens, the useful rate
is six per 18 ms, not sixteen per 16 ms.

Dynamic convergence needs both validity and a measured threshold, for example
sufficient margin and unchanged IDs for consecutive steps after a minimum
step count. A hard step cap bounds latency; at the cap follow the checkpoint's
defined fill/finalize rule or return an explicit failure, never leak mask tokens.
Compare fixed and adaptive schedules at matched task quality and request mix.
Measure p99 blocks and long-tail tasks; early threshold crossings can freeze
the wrong choice. Track re-mask fraction and score drift in stopped blocks.

### Mid-block EOS

Use tokenizer/model EOS IDs, not matching decoded display text. A provisional
EOS does not stop or stream; it may be remasked. After finalization, choose the
earliest valid terminal ID in position order, emit only the preceding payload,
and never allocate/cache suffix candidates as future context.
If the terminal ID belongs in the state contract, retain it as metadata or
in state only under that contract. A retained prefix from a bidirectional
block may have attended a discarded suffix: don't publish that KV for any
continuation that omits the suffix. Recompute under the legal truncated mask
if supported; otherwise mark the final block terminal and non-reusable.
Apply analogous rules to request length limits and variable-size final blocks.

| Boundary witness | Expected result |
| --- | --- |
| Fixed token in a block with a changed bidirectional neighbor | Scratch state may change; a commit with the old neighbor must fail parity |
| Mutated future block under a legal block-causal mask | Previously committed KV and logits remain unchanged |
| EOS before a provisional suffix with poisoned KV | No suffix or poisoned row is reachable from reusable history |
| Stop threshold hit with masked positions remaining | Continue or use the declared cap behavior, never advertise a completed block |

## 5. Evidence and release gates

- [llama.cpp `4902eebe3` / #17433](https://github.com/ggml-org/llama.cpp/commit/4902eebe33ed2341ef9bd7c80195bbd9d24f4d5f)
  adds RND1; [the `d8794eecd` / #22590 refactor](https://github.com/ggml-org/llama.cpp/commit/d8794eecd582b35ab5540e748dba057fc48ebe8b)
  exposes diffusion generation policies in the example, not universal model defaults.
- Validate mask, logit alignment and selected positions on a tiny synthetic
  trace, including ties, nonzero padding and an all-masked start.
- Compare full-sequence and block-causal modes only to their own reference
  contracts. Report quality across model/task families before changing steps.
- Force provisional EOS that disappears, final EOS in first/middle/last
  position, and cancellation between final K/V production and publication.
- Record checkpoint, seed policy, step histogram, cache reuse, serving p50/p99
  first visible text, committed throughput, and final-output quality.
