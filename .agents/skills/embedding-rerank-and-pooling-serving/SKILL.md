---
name: embedding-rerank-and-pooling-serving
description: Execute zero-KV length-bucketed embedding and reranker prefill with padding-invariant pooling, Matryoshka crop-then-L2-renormalize, and FP32 log-odds scoring.
surprise_score: 7.6
surprise_tier: 3
effectiveness_score: 7.6
effectiveness_tier: 3
---

# Embedding, rerank and pooling serving

## When to Use
### Mental Model (First Principles)

An embedding is a vector used to compare one text with many candidates. A reranker scores a particular query and document together. Both usually run one model pass, called prefill, and read a few outputs instead of generating tokens. A model can return one vector per token or pool several rows into one. `LAST` on `[pad,pad,a,b]` selects index 3, while `LAST` on `[a,b,pad,pad]` selects index 1. Selecting the last *physical* row can return a believable but wrong vector.

Use when bringing up retrieval, changing padding or attention, adding shorter embeddings, or paying chat decode costs for a one-pass operation. Read [pooling and reranker contracts](references/pooling-padding-matryoshka-and-reranker-contracts.md) and run the [embedding and rerank probe](scripts/embedding_and_rerank_probe.py).

## Quantitative Crossovers & Equations

For sequence length `n>0` and left-pad count `p`, the last real row is `p+n-1`; for right padding it is `n-1`. With arbitrary validity masks use the greatest true index, not `sum(mask)-1`. For `MEAN`, sum only selected real rows in the prescribed order and divide by their count; the divisor is never padded width.

For Matryoshka representation learning (`MRL`), where the checkpoint trains useful prefixes, return `v[:d]/||v[:d]||_2` when shortened unit vectors are contracted. `[3,4,12]` has norm `13`; cutting its full normalized vector to two entries leaves norm `5/13`. Cropping first and normalizing yields `[0.6,0.8]`. A full-width normalization module does not remove the need to normalize the requested crop.

A retained key/value (KV) cache with `L` layers, `Hkv` key/value heads of width `D`, `S` live token positions and `b` bytes per element costs roughly `2*L*Hkv*D*S*b`. With `L=32`, `Hkv=8`, `D=128`, `S=4096` and `b=2`, bypassing it avoids up to 512 MiB of payload when the comparison path would retain all positions. Prefill still needs projected K/V and temporary activations. For eight requests of lengths `2048,256,...,256`, ragged batching processes 3,840 real rows rather than 16,384 padded rows; actual speed depends on kernel shape and queue delay.

## Step-by-Step Optimization Recipe

### Naive (Slow/Broken) vs. Optimized (Fast/Exact)

```text
# Naive: use chat decode plumbing and pool the final padded slot.
state = prefill_into_persistent_kv(padded_prompts)
vectors = normalize(state.hidden[:, -1])

# Optimized: preserve the checkpoint contract in one packed prefill.
items = prepare_inputs(checkpoint_contract, requests)
hidden = forward_prefill(items, positions=logical_positions(items),
                         attention=checkpoint_mask, persist_kv=False)
results = pool_or_score_model_rows(hidden, items.row_boundaries)
return restore_request_order(results)
```

1. **Prepare the model's exact input.** Preserve instruction prefixes, query/document formatting and mandatory `<|endoftext|>`/`EOS` where the checkpoint requires it. Count the whole formatted input; apply documented truncation or explicit refusal against `max_input_length`. For explicit token-ID requests, validate the terminal ID before batching.
2. **Dispatch attention per checkpoint.** Bidirectional attention can see all valid rows within the sequence; causal attention can see only valid rows at or before the query's logical position. Use position IDs matching the unpadded reference and never allow attention across packed requests. Select the corresponding FlashAttention mask and split the batch when contracts differ.
3. **Pool only declared rows.** `NONE` returns valid per-token rows, `MEAN` averages designated valid rows, `CLS` selects the classifier-anchor token, `LAST` selects the final valid row, and `RANK` uses the checkpoint's ranking head. Keep final-block feature normalization separate from the checkpoint's pooled-vector `Normalize` module. For an MRL width, crop the pooled representation then normalize using that crop's norm.
4. **Read only required score rows.** For a yes/no decoder reranker resolve the exact `lm_head` token rows and evaluate them at the trained answer position. Widen computation as required, use FP32 log-softmax for two-class log probabilities and return `yes-no` if the API requests log-odds. Do not materialize or sample a full vocabulary. For a cross-encoder classifier use its own head, not yes/no vocabulary rows.
5. **Schedule one-pass prefill.** Group by model/revision, attention mode, dtype, token-length bucket and output contract. Pack ragged rows when supported, cap capacity by validated token and scratch budgets, and restore input order on scatter. Use transient attention workspaces; allocate no persistent decode KV or sampler state on a pure one-pass path.

## Cross-Engine Evidence

| Runtime | Evidence and scope |
|---|---|
| llama.cpp | Pooling enums `NONE/MEAN/CLS/LAST/RANK`; embedding and retrieval examples use checkpoint-specific modes. |
| TensorFold | `qwen3-embedding-metal.md` selects the final normalized last-token row, requires a terminal token for explicit IDs and gives pooled-vector normalization ownership to the checkpoint `Normalize` module. Short MRL widths crop then normalize; the recipe caps a pass at 128 inputs, not a general model limit. |
| TensorFold | `qwen3-reranker-hip.md` extracts yes/no `lm_head` rows, checks pinned FP32/BF16 oracle scores and refuses FP16 builds for the cited path. Treat this as a capability contract, not a claim that every reranker fails in FP16. |
| LiteRT-LM | `22fbf148` enforces `EmbeddingEngine` `max_input_length`, independent of a decode token budget. |

## Anti-Patterns & Reverted Traps

- Never pool `[:, -1]` across arbitrary padding, or mask `NaN` padded rows by multiplying by zero.
- Do not substitute bidirectional attention to improve retrieval on a causal checkpoint, or feed a bidirectional model a chat-time causal mask.
- Do not treat head feature normalization as unit-vector normalization, or crop an already normalized vector without renormalizing the shortened output when contracted.
- Never infer yes/no token IDs from standalone spelling without checking the actual prompt seam and vocabulary row mapping.
- Do not drop required suffixes during truncation, silently switch precision, or count skipped output features as a speedup.

## Verification Contract

Use the [five-gate verification framework](../../../skills/common/five-gate-verification-and-negative-results/SKILL.md). Compare solo, left-padded, right-padded and ragged cases at fixed logical positions. Plant permuted rows, poisoned padding and a missing terminal ID. Require bit parity for a fixed reduction/lowering contract; otherwise compare measured ULP, norm and retrieval/rank quality against the pinned model oracle.

Compare supported MRL dimensions against direct crop/normalize and check unit norm, zero/nonfinite-vector policy and per-width retrieval quality. Test yes/no ordering and FP32 log-odds on extreme and near-tied finite scores; verify the unsupported FP16 path fails with a precision remedy. Measure padded vs real tokens, queue delay, transient high-water and persistent KV bytes under mixed lengths, reporting throughput and tail latency separately.
