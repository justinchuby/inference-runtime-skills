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

Load this skill whenever optimizing KV cache footprint, multi-turn / multi-agent TTFT, reasoning-trace (`<think>` / `<thought>`) caching, Sliding-Window Attention (`SWA`), or multimodal VLM prefix reuse:

- **Multi-turn reasoning (`DeepSeek-R1`, `Qwen3`, `Gemma-4`) misses the prefix cache or wastes 50–80% PCIe/NVMe offload bandwidth** because stripped `<think>` blocks shift subsequent RoPE positions.
- **Edited prompts or shorter follow-up branches miss cached supersets** because the prefix store only matches exact forward hashes rather than trimming longer cached entries.
- **Sliding-Window Attention (`SWA`) allocates $O(L)$ KV pages** instead of reclaiming pages older than window $W$, or corrupts ring slots during speculative verification.
- **Sub-8-bit KV quantization (`INT4`/`FP4`) degrades needle-in-a-haystack retrieval** due to channel outliers in post-RoPE keys.

Deep-dive reference: [`references/kv-lifecycle-and-tq4-matrix.md`](references/kv-lifecycle-and-tq4-matrix.md), [`docs/cross-pollination/async-pipeline-kv-lifecycle-and-moe.md`](../../../docs/cross-pollination/async-pipeline-kv-lifecycle-and-moe.md), and [`docs/cross-pollination/cold-start-npu-disaggregation-and-sampling.md`](../../../docs/cross-pollination/cold-start-npu-disaggregation-and-sampling.md).

## Quantitative Crossovers & Equations

1. **Unified 3-Phase `<think>` / `<thought>` Reasoning KV Lifecycle**:
   Let $P$ be prompt end (immediately before `<think>`), $R$ be reasoning trace length, and $A$ be visible answer length:
   - **Naive storage / offload**: Stores $P + R + A$ tokens, yet turn $T+1$ sends `[Prompt, Answer]` at RoPE positions $[0 .. P + A)$, yielding **0% prefix hit past $P$** (`vLLM #43797`).
   - **3-Phase Optimal Cost**:
     $$\text{Offload Bytes} = \text{Bytes}(P + A) \;\; (-50\%\text{ to }-80\%), \qquad \text{Perceived Turn-End Stall} = 0\text{ ms}$$
     Achieves **100% prefix hit** on turn $T+1$ via checkpoint `C_pre` at $P$ + `NO_OFFLOAD` during `<think>` + background micro-prefill of `[Answer]` from `C_pre` (`mlx-lm 2105aaf` × `vLLM #43797` × `LiteRT-LM c3724b0d`).

2. **Bounded SWA Ring Sizing Under Speculative Decoding**:
   $$\text{RingCapacity}_{\text{SWA}} = W_{\text{window}} + M_{\text{spec\_slack}} \quad (M_{\text{spec\_slack}} \ge T_{\text{exec}})$$
   Without `+ M_spec_slack` (or saving/restoring overwritten ring slots), rejected speculative draft tokens overwrite live history at `(pos % W)` (`llama.cpp`, `LiteRT-LM 920b8452`).

3. **Deferred Walsh-Hadamard + `TQ4` Codebook KV Compression (`llama.cpp #21038` × `ExecuTorch #19866`)**:
   Keep the most recent $W_{\text{hot}} \in [128, 1024]$ global KV tokens in `BF16/FP16`, and rotate older blocks via fast butterfly Walsh-Hadamard $H$ (`(Q H)(K H)^T = Q K^T`) into **4-bit `TQ4` vector codebooks + FP16 L2 norm** $\implies$ **3.8×–4.0× KV compression** at `64K` context with `<3%` PPL delta.

## Step-by-Step Optimization Recipe

1. **Upgrade prefix lookup to a Cost-Aware, Chained-Key Bidirectional Radix Trie (`mlx-lm`, `SGLang`, `Magnitude`, `Opus B22–B24`)**:
   - Key nodes by a chained `BLAKE3`/`SHA-256` digest of `(tenant_cache_salt, model_weights_digest, weight_reload_epoch, canonical_adapter_uid, adapter_version, numerics_id, parent_hash, token_ids, positioned_mm_hashes)` (`vLLM #59335`, `TRT-Edge bb8a1d18`). Never key by mutable integer adapter slot IDs or unsalted prefixes (`Gate G9`, see [multi-agent-program-scheduling-and-tool-wait-kv](../../../skills/common/multi-agent-program-scheduling-and-tool-wait-kv/SKILL.md)).
   - Support **both** forward prefix extension **and** $O(1)$ backward superset trimming on trimmable KV/MLA layers; on hybrid recurrent models, guard match endpoints via `forkable_at(end_pos)` (`Magnitude`) and co-restore speculative sidecar KV (`SGLang #30393`).
   - **Cost-Aware Eviction & Scoped Disk KV (`Magnitude`, `SGLang`, `RustingStrata`)**: Score entries by two-level Laplace reuse worth $w_i$ × measured `s/B` (`Magnitude prefix_cache.rs`: **`11.54 s -> 0.194 s` = `59.4×` warm TTFT**) or quadratic `StateCost` (`pos * len`) + `SLRU`. Persist evicted cold prefixes to NVMe using geometry-verified `.stratapc` / scoped disk KV files (`RustingStrata`, `Basalt conversation_store.cpp`, `SGLang` L3 `UnifiedRadixCache`).
2. **Implement Template-Diff `<think>` Span Detection & Semantic Checkpoints (`Magnitude`, `Basalt`, `Opus B9`)**:
   - **Never match raw `"<think>"` strings blindly**: interleaved-thinking templates (`Qwen3.5`, `GLM-4.5`, `MiniMax-M2.5`) preserve reasoning on tool-only turns and strip it only after final user turns! Probe the active Jinja chat template at load time with 3 sentinel `"\u{E000}"` renders (`Magnitude thinking_preservation.rs`) to derive the exact template retention policy before compacting.
   - **4-Boundary Checkpoints + Live Soft-Stop Latch (`Basalt`)**: Checkpoint at `[prompt_end, reasoning_open, reasoning_close, turn_end]`, split reasoning vs answer sampling temperatures (`0.6` vs `0.2`), reserve `answer-room` budget (`min_answer = 256`), and support live zero-recompute reasoning soft-stop by latching `</think>\n` token injection directly into the active decode stream!
   - **Phase 1–3 Compaction**: Snapshot `C_pre` at $P$, tag `<think>` pages `ephemeral = NO_OFFLOAD` (`vLLM #43797`), emit answer with `0 ms` stall, and background-refill retained `[Answer]` tokens from `C_pre` (`mlx-lm 2105aaf`, `LiteRT-LM c3724b0d`).
3. **Snap mixed chunked prefill to KV page boundaries & reclaim SWA pages**:
   - Pack prefill chunks to exact multiples of `KV_PAGE_SIZE` (e.g., `128` tokens, `TRT-Edge 471d34d6`) so intermediate chunks never leave fragmented partial pages.
   - Reclaim physical SWA pages as soon as `page_end < pos - W - M_spec_slack`, and exploit model-native **cross-layer KV sharing** and **`K = V` value aliasing** (`Gemma-3n/4`, `mlx-lm`).
4. **Fuse RoPE + Hadamard Rotation + `FP8`/`TQ4` KV Quantization**:
   - Fuse RoPE with KV quantization (`FlashInfer #1924`: **5.7×** faster, `0.031 ms` on GB300). For 4-bit KV, apply block-64 orthogonal Walsh-Hadamard rotation to `Q` and `K` post-RoPE (and `V` paired with attention output inverse rotation) before `TQ4` codebook packing.
5. **Prune VLM visual tokens *outside* the LLM engine while preserving 3D `mRoPE` (`TRT-Edge 2add2e29`, `LiteRT-LM d2dfe3aa`)**:
   - Batch-encode images, **immediately evict/unwire ViT weights** before LLM prefill scratch activates, and drop `25–50%` redundant visual embeddings via `DART` while keeping each surviving token's original uncompacted `(t, h, w)` 3D `mRoPE` coordinates.

### Reference 3-Phase `<think>` KV Lifecycle

```python
def run_reasoning_turn_with_zero_stall_compaction(engine, radix_trie, prompt_ids):
    prefix_state, delta_ids = radix_trie.match_or_trim_superset(prompt_ids)
    state = engine.prefill(prefix_state, delta_ids)

    # Phase 1: Lightweight O(1) cursor + SWA/GDN boundary snapshot right before <think>
    c_pre = state.snapshot_boundary()
    state.set_allocation_tag(ephemeral_no_offload=True)  # Phase 2: skip PCIe/NVMe KV offload

    think_ids, answer_ids = engine.decode_until_eos_splitting_think(state)
    emit_to_caller_immediately(answer_ids)               # 0 ms turn-end latency!

    # Phase 3: Free ephemeral <think> pages & refill [Answer] at contiguous RoPE positions [P .. P+A)
    state.free_ephemeral_pages()
    engine.enqueue_low_priority_refill(
        base_snapshot=c_pre,
        tokens=answer_ids,
        on_done=lambda clean_state: radix_trie.insert(prompt_ids + answer_ids, clean_state),
    )
```

## Cross-Engine Evidence

| Runtime | Commit / PR | Mechanism | Measured Result |
| :--- | :--- | :--- | :--- |
| `vLLM` | `#43797`, `#56492` | Skip `<think>` KV offload + `cuMemMap` virtual KV pool | **-50% to -80%** PCIe offload writes; zero graph pointer invalidation |
| `LiteRT-LM` | `c3724b0d`, `d2dfe3aa` | Async post-turn `<thought>` refill + post-encode ViT eviction | **`0 ms`** user turn-end latency; **100%** next-turn prefix hit |
| `mlx-lm` | `#911` (`2105aaf`) | Bidirectional `PromptTrie` superset trim + `<think>` checkpoint | Instant multi-branch edit hits + bounded multi-turn reasoning KV |
| `SGLang` | `#19746`, `#30393` | `HiRadixCache` decode-side delta NIXL RDMA + sidecar co-restore | **-50% TTFT** on multi-turn agentic serving |
| `ExecuTorch` & `llama.cpp` | `#19866`, `#21038` | `TQ4` 4-bit codebook KV + online Walsh-Hadamard KV rotation | **`64K` context** on mobile RAM with `<3%` accuracy loss |

## Anti-Patterns & Reverted Traps

- **Compacting `<think>` tokens in-place without re-computing `[Answer]` RoPE (`vLLM #43797`)**: Simply concatenating KV blocks from $[0..P)$ and $[P+R .. P+R+A)$ leaves `[Answer]` keys encoded with RoPE angles shifted by $+R$, silently corrupting multi-turn attention; always refill `[Answer]` from `C_pre`.
- **Wrapping `KVCache` tensors in growing slice views inside compiled graphs (`mlx-core #5061`)**: Re-triggers graph/cuDNN compilation every token (`39.4 ms -> 0.37 ms`, **106×** speedup once unwrapped to capacity-padded buffers + scalar/device `offset`).
- **Compressing SWA ring buffers to 4-bit**: SWA rings are already tiny ($O(W)$); quantizing them adds dequant overhead for negligible RAM savings — compress only global $O(L)$ KV layers.

## Verification Contract

1. Multi-turn `<think>` test: run a 3-turn reasoning dialogue stripping `<think>` blocks between turns and assert **exact logit/token parity** (`cosine > 0.999`) against a fresh full-history prefill of `[Turn1_User, Turn1_Ans, Turn2_User, Turn2_Ans, Turn3_User]`.
2. Speculative SWA ring test: force `0` accepted draft tokens at `pos > W` and assert zero corruption of `(pos - W) .. pos` ring entries.
3. Verify zero unreferenced prefix-trie memory leaks after `1,000` randomized branch/evict cycles.
