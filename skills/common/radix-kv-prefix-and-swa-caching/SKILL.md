---
name: radix-kv-prefix-and-swa-caching
description: Manage multi-turn Radix KV prefix trees, 3-phase <think>/<thought> reasoning KV compaction, bounded SWA ring reclamation, Walsh-Hadamard TQ4/FP8 KV quantization, K=V/cross-layer KV sharing, and 3D-mRoPE-preserving VLM token pruning.
surprise_score: 6.2
surprise_tier: 2
effectiveness_score: 8.6
effectiveness_tier: 4
---

# Radix KV Prefix, `<think>` Compaction & SWA Caching

## When to Use
### Mental Model (First Principles)

A key/value (KV) cache is the attention memory a model writes while reading input tokens so it can continue without rereading them. A prefix tree shares storage for conversations with the same beginning, so starting a second branch can reuse the first branch's work. Keeping or copying that memory costs real bytes on the graphics processor, in host memory, or on disk; a sliding-window attention (SWA) layer only needs a recent slice, not all those bytes. Removing private reasoning between turns makes its rows useless and changes both the position and the history of the answer rows, so reusing those answer rows can quietly change the result. In a trace, look for repeated input processing, device-to-host copies that are never reused, or sliding-window allocations that keep growing long after the window fills.

Use for poor time to first token (TTFT) on edits, branched or tool-heavy chats, high cache traffic after `<think>`/`<thought>`, or long-context memory pressure.
Profile reused tokens, bytes by layer/tier, restore wait and cold/warm TTFT.
Implementation guide: [KV Lifecycle and TQ4 Matrix](references/kv-lifecycle-and-tq4-matrix.md).

## Quantitative Crossovers & Equations

**Reasoning bytes.** Let $P$ be stable prompt length, $R$ the stripped span including delimiters, and $A$ the retained answer length (all in tokens). With $b$ bytes per token, naive global storage costs $b(P+R+A)$; checkpoint plus rebuilt reply costs $b(P+A)$. For $P=512$, $R=2048$, $A=256$, $b=32$ KiB/token: 88 MiB becomes 24 MiB (73% less). Every stripped row is absent next turn (100% cache-dead); all **original** answer rows are also unusable. Rotary position embedding (RoPE) encodes token coordinates in keys, and deleting context changes activations producing keys and values.

**Sliding window.** Let $W$ be the model's visible window in tokens, $S$ spare token slots, $X$ the maximum tentative advances since the committed cursor (including tree slots), and $g$ tokens per physical page. Reserve $\lceil(W+S)/g\rceil g$ token slots with $S\ge X$ for a simple non-overwriting design; otherwise save overwritten live slots. With $W=512$, $X=S=64$, $g=128$, the ring reserves 640 slots instead of 32,768 for a full-length layer. Mask by logical position, not ring index.

**Price a cache hit.** Let $n$ be recoverable tokens, $r$ measured prompt replay in tokens/second, $C$ restore/setup/queue time in seconds, and $D$ useful restore bandwidth in bytes/second. Restore if $C+bn/D<n/r$. At 512 tokens, 32 KiB/token, 1 GiB/s, 2 ms setup, and 10,000 tokens/s replay, restore takes 17.6 ms vs 51.2 ms replay. Measure at realistic contention and charge only the delta not already local.

**Price a checkpoint.** In a quadratic `StateCost` fit, $t_0,t_1$ are fallback and endpoint positions in tokens, $\Delta n=t_1-t_0$ in tokens, $d$ is seconds/token, $e$ seconds/token², and $s$ a dimensionless fitted state/attention multiplier. Saved replay time is $d\Delta n+(e/2)(t_1^2-t_0^2)s$. With $t_0=1000$, $t_1=2000$, $d=20$ µs/token, $e=10$ ns/token², $s=2$, it is 50 ms; at positions 4000–5000 the same gap costs 110 ms. For bounded attention refit instead of assuming quadratic growth.

**Price retained reuse.** Magnitude uses Laplace smoothing: $w_i=(p_i-p_f)(h_i+1)/(\ell_i+2)$ expected saved tokens per eligible lookup, where $i$ is the entry, $p_i,p_f$ are its and the deepest retained fallback's endpoint lengths in tokens, and $h_i,\ell_i$ are hit and opportunity counts. At 2,000 vs 1,000 tokens and 3 hits out of 8, $w_i=400$ tokens/lookup. Separately compare measured seconds saved per incremental retained byte across pools, not just endpoint lengths.

**Quantization.** For row vectors $Q,K$ (unitless query/key coordinates), orthogonal Walsh–Hadamard matrix $H$ (unitless), and transpose $^\mathsf{T}$, $(QH)(KH)^\mathsf{T}=QK^\mathsf{T}$ before rounding. For $Q=[1,3]$, $K=[2,4]$, both score 14. A 128-coordinate 4-bit TurboQuant (TQ4) row plus 2-byte 16-bit floating-point (FP16) norm is 66 vs 256 bytes (3.88× before alignment), not an accuracy guarantee.

## Step-by-Step Optimization Recipe

1. **Inventory state before building a prefix cache.** Global key/value and multi-head latent attention (MLA) can rewind by cursor; a wrapped SWA ring can only fork if all required rows still exist; recurrent or draft-coupled state needs its exact saved endpoint (`forkable_at`). Store layout/dtype/positions and co-restore any drafter or sparse-index sidecar at the same committed epoch.
2. **Implement both directions of `PromptTrie` lookup.** Walk compressed token runs for the deepest legal shorter prefix or a longer exact superset. Only cursor trim is constant time per eligible layer; traversal and page reference cleanup are not. Fork immutable references, copy on first write to a shared tail, retain useful intermediate hybrid checkpoints, and coalesce concurrent identical prefix fills without parking duplicate slabs. Chain keys with tenant salt, model digest/reload epoch, tokenizer/template and numeric identity, stable low-rank adapter (LoRA) identity/version, token IDs, and positioned media digests.
3. **Tier only reusable state.** `HiRadixCache`: video random-access memory (VRAM) → non-uniform memory access (NUMA)-local pinned dynamic RAM (DRAM) → Non-Volatile Memory Express (NVMe) or distributed storage. NVIDIA Inference Transfer Library (NIXL) provides the data transport, e.g., via remote direct memory access (RDMA). Have decode advertise resident prefix hashes, move only missing suffix pages, and publish newly committed reusable decode deltas after their producer events. Make target/sidecar restoration atomic. Use expiry/recency (time-aware least-recently-used, TLRU), probation/protected segments (segmented LRU, SLRU) and measured replay value before competing for memory.
4. **Allocate and reclaim by layout.** Use raw byte pages; vLLM `CanonicalKVCaches` uses a least common multiple (LCM) of compatible group page sizes. Budget padding; `fill(0)` when recycling incompatible state. Snap intermediate prefill chunks to page boundaries where legal. Maintain transposed sequence-membership bitmaps → `kv_rows` instead of moving fragmented KV bytes. Reclaim a shared SWA cell only when *every* owner is past its legal window and all in-flight readers finish. Save a committed boundary with `keepInterruptedPrefill` before yielding background input work. For a supported coordinate-only context shift, `seq_add`/`seq_div` rephase keys via RoPE delta; never use it to erase causal dependencies.
5. **Install all eight reasoning controls.** Use actual rendered and tokenized history, not substring matching.
   1. Probe the Jinja template with three U+E000 renders (last message, last user, synthetic next turn); measure exact token divergence and test tool-only continuations.
   2. Capture the immutable pre-think checkpoint (`mlx-lm #911`), including live ring, recurrent state, and coupled draft state.
   3. Apply `NO_OFFLOAD` to proven dead decode ranges (`vLLM #43797`); block publication of mixed stable/ephemeral payloads.
   4. On end-of-sequence (EOS), signal completion immediately; re-render, rewind and asynchronously prefill only the retained suffix (`LiteRT-LM c3724b0d`), or lazily refill on the next turn.
   5. Track prompt end, reasoning open, reasoning close, and turn end as semantic events; separately retain Basalt's useful rendered root/media/turn prefix cuts.
   6. Switch `PhaseSampler` from `thinking_temp` to `answer_temp` on the complete close marker. Reserve answer room plus closure tokens.
   7. Latch soft-stop at a commit boundary and inject the exact `</think>` sequence into live decode without replay of reasoning. Use `OverlayTokenLogitMask` to preserve one allowed logit in constant *additional* work; a forced marker still needs a forced-token policy.
   8. Admit only stable checkpoints to geometry-verified scoped `.stratapc`/peer NVMe stores; reject incompatible, partial, or expired records.
6. **Quantize the cold global tail after memory layout is correct.** Keep bounded rings and a measured recent global window in FP16 or brain floating point (BF16); rotate post-RoPE query and key together, pair value rotation with a final inverse, and pack the cold tail to TQ4. Try 8-bit floating point (FP8) where fused dequantization or native hardware pays. Alias cross-layer donor pages or native `K=V` storage only where the model contract agrees; rotate on read if the shared representation is unrotated.
7. **Preserve multimodal geometry.** Batch the vision transformer (ViT) encoding, then release encoder leases before language model prefill peaks. Prune redundant embeddings before the compiled engine only with a quality gate; hash actual media plus the surviving original three-dimensional multimodal RoPE (3D mRoPE) coordinates, never compacted coordinates.

### Naive (Slow/Broken) vs. Optimized (Fast/Exact)

```python
# Naive: exact full-turn lookup, full-context windows, and invalid answer rows
state = prefill(full_render.ids, cache.get(full_render.hash))
trace, reply = decode(state)
cache.offload(state)  # all decode rows, even if next turn strips trace
emit_done(reply)
```

```python
# Optimized: guarded fork, live reasoning, then publish only verified state
plan = probe_and_tokenize(template, history)
prefix = trie.longest_legal_fork(plan.scoped_key, plan.ids)
live = prefill_suffix(prefix, plan.ids)
pre = snapshot_before_first_divergence(live, plan)
reply = decode_with_phase_budget(live, ephemeral_policy=plan.policy)
emit_done(reply)  # no cache I/O or executor lock on this path
def publish_retained():
    retained = tokenize(render_next_history(history, reply))
    base = longest_matching_checkpoint(retained, pre)
    clean = prefill_suffix(base, retained)  # canonical positions and causal history
    publish_if_current_and_complete(retained.scoped_key, clean)
enqueue_or_defer(publish_retained)
```

## Cross-Engine Evidence

| Runtime / source | Mechanism and observed result (fixtures, not guarantees) |
|---|---|
| mlx-lm `#625`, `#911` (`2105aaf`) | Superset cursor trim, stable pre-think pin; next turn reuses stable prompt, not the old answer KV. |
| SGLang `#19746`, `#30393`; Magnitude `#309` | Decode-local delta reuse and sidecars; tiered serving around 50% lower warm TTFT on a 4K-prefix case. Magnitude warm hit 11.54 → 0.194 s (59.4×); no Magnitude on-disk prefix format. |
| vLLM `#43797`, `#37853`, `#56492`; LiteRT-LM `c3724b0d` | 50–80% less host write traffic on stripping fixtures; byte pool and stable virtual addresses; zero added completion-path refill latency with 100% retained-prefix hits **if** refill finishes in time. |
| TensorRT-Edge-LLM bounded SWA; llama.cpp `#29510`, `#32309`; TensorFold `93a2e93ec` | Over 70% lower KV footprint on SWA-heavy Gemma 4; no physical defrag; multi-owner reclaim; yielded prefill resumes (2.576 → 0.163 s fixture). |
| ExecuTorch `#19866`; llama.cpp `#21038`; FlashInfer `#1924` | TQ4 Gemma 4 31B at 64K context; transform protects outlier tails; fused RoPE+FP8 0.178 → 0.031 ms on GB300. |
| TensorRT-Edge-LLM `2add2e29`; LiteRT-LM `d2dfe3aa` | 25%/50% visual pruning gave 1.32×/1.95× TTFT speedup on Thor; coordinates preserved, semantic parity must still be measured. |

## Anti-Patterns & Reverted Traps

- Never splice the original answer after trace deletion, even if you can unrotate/rephase its keys; the original answer attended to the missing trace.
- Raw markers in user content, split delimiters, tool-only retention, and rewritten template separators all defeat naive trim rules. Fall back to the exact common rendered prefix.
- Do not trim wrapped rings or recurrent checkpoints by changing their cursor. Do not evict an in-flight reader, reuse stale sidecars, or reclaim a multi-owner cell when only the fastest owner advances.
- A growing tensor slice inside a captured graph can compile again every token (`mlx-core #5061`, 39.4 → 0.37 ms after capacity keying). Use stable backing storage plus a valid-length cursor and masks.
- Never reset poisoned or retyped storage by multiplying by zero. Do not blindly quantize small rings; software FP8 unpack regressed RDNA4 by 17% and M5 Max by 12% on fixtures.

## Verification Contract

1. Compare three cold/warm turns, edits and tool loops against fresh prefill of the **exact** next render; test both retained and stripped traces. Require token and cache parity where promised; cosine above 0.999 is a diagnostic, not exactness. Compare expected probability tails for lossy paths.
2. At ring wrap, force zero, partial, and full speculative acceptance; combine two owners with different cursors and an in-flight lease. Assert live rows, sidecars and logits match serial replay; enforce the window allocation bound.
3. Randomize at least 1,000 branch/reclaim cycles. Audit page ownership, cross-tenant/model/adapter/media misses, byte geometry, and corrupted disk rejection. Test that a refill racing a new turn cannot publish stale state.
4. Report cold/warm TTFT, offload and restore bytes by tier, resume cost, completion delay and next-turn ready rate. With compression/pruning, sweep long-context needle retrieval, perplexity and visual geometry; roll back on task-tail regression despite aggregate gains.
