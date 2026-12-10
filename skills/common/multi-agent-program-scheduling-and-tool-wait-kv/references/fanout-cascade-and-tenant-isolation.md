# Sub-Agent Fan-Out (`CoW` + `Cascade`), Mid-Context `CacheBlend`, Grammar Caching & `G9` Isolation

## 1. Three Stages of Sub-Agent Fan-Out Optimization

1. **Cold Concurrent Startup (`Zero-Slab In-Flight Coalescing`, `Magnitude #309`)**:
   - When $K$ sub-agents arrive simultaneously with identical unsalted/same-tenant prefix tokens `[0..P)` not yet in cache, elect 1 leader request to run prefill and park $K-1$ followers in a zero-allocation waiter list (`shared_with_prompt_of`). On prefill completion, attach all $K$ branches via CoW reference counts (`ref_cnt += K`) or 64-bit per-cell ownership bitmasks (`ExecuTorch CellCache::seq_clone`).
2. **Decode Shared-Prefix Bandwidth Deduplication (`CascadeAttention`, `FlashInfer cascade.py:303`)**:
   - Flat paged attention with CoW saves **HBM capacity** (`1×` stored prefix) but still pays **$K\times$ HBM bandwidth** on older architectures or when requests land in separate wave tiles.
   - 2-Stage `CascadeAttention` computes:
     - **Stage A**: Packed GQA/MQA attention of all $K$ query rows `[K * H_q, D]` against the shared prefix `[P, H_kv, D]` once, outputting `(O_prefix, lse_prefix_base2)`.
     - **Stage B**: Per-branch paged attention against unique suffixes `[S_k, H_kv, D]`, outputting `(O_suffix, lse_suffix_base2)`.
     - **Merge**: `merge_states` combines `(O_prefix, lse_prefix)` and `(O_suffix, lse_suffix)` in exact base-2 log-sum-exp.
   - **Enable Gate**: Activate iff $K \ge 2$ and $P > P^* = \frac{L_{\text{layers}} \cdot t_{\text{ovh}} \cdot \text{BW}_{\text{mem}}}{(K - 1) \cdot b}$. Below $P^*$, launch + workspace merge tax exceeds saved KV reads.
3. **Mid-Prompt Non-Prefix Reuse (`CacheBlend` Selective KV-Deviation Recompute + Key Re-RoPE)**:
   - When agent turns inject varying tool outputs or re-ranked RAG chunks `[Sys][Chunk_B][Chunk_A][Query]`, prefix hashing misses at `[Chunk_B]`.
   - Store recurring chunks position-independently (unrotated or with recorded source positions $p_{\text{src}}$). On assembly at target position $p_{\text{dst}}$:
     - Rotate cached keys by $R(p_{\text{dst}} - p_{\text{src}})$ (`FP32`/`FP64` exact angle delta).
     - Run full layer-0/1 attention, rank tokens by $\|K_1^{\text{fresh}} - K_1^{\text{cached}}\|_2 + \|V_1^{\text{fresh}} - V_1^{\text{cached}}\|_2$, and selectively recompute QKV + cross-attention **only on the top $r \approx 15\%$ high-deviation boundary tokens** across layers `2..L`, cutting mid-prompt TTFT by `2.2–3.5×` with `KL p99 <= 5e-3`.

---

## 2. Structured-Output Grammar Lifecycle & `Gate G9` Cryptographic Key Schema

### Bounded Compiled-Grammar Cache (`vLLM #45087`, `uzu` Trie Skip)
- Key compiled FSMs (`XGrammar` / `llguidance`) by `SHA256(tokenizer_vocab_digest || canonical_json_schema || whitespace_mode)` inside a **byte-bounded (`1 GiB`) LRU cache** (tracking exact `GetMemorySize()` per compiled artifact, never entry count alone).
- Keep per-request state strictly to cursor stacks (`< 8 KiB`) and advance matchers on background CPU threads overlapped with GPU forward passes, writing `[batch_rows, ceil(vocab_size / 32)]` pinned int32 UVA bitmasks consumed by a single in-graph Triton/CUDA bitmask kernel. For tree speculation, store Euler-tour subtree ranges `[trie_start, trie_end]` and jump `idx = node.trie_end + 1` on any grammar-invalid draft token (`uzu`).

### Canonical Chained Cache Key (`Opus B22–B24`, `Gate G9`)
Every cache lookup and coalescer table in the engine must derive keys from:
```text
RootSeed = SHA256(
    "runtime-kv-v2\0"
    || len_prefixed(tenant_cache_salt)      # empty only in explicit single-tenant mode
    || model_weights_digest                 # immutable base checkpoint hash
    || uint64_le(weight_reload_epoch)       # incremented on every sleep/wake weight reload!
    || len_prefixed(canonical_adapter_uid)  # immutable adapter digest/URI, NEVER slot int!
    || uint64_le(adapter_version)
    || len_prefixed(kv_and_kernel_numerics) # KV codec + TP size + deterministic mode
)
BlockHash[i] = SHA256(
    (RootSeed if i == 0 else BlockHash[i - 1])
    || raw_token_ids[i]
    || mrope_3d_coords[i]                   # 3D [t, h, w] deltas for VLM spans
    || positioned_mm_content_hashes[i]      # media digest + token span offset
)
```
**Mandatory Side-Cache Coverage**:
- Multimodal `EncoderCache`: key by `SHA256(tenant_cache_salt || model_weights_digest || uint64_le(weight_reload_epoch) || mm_content_hash)` (`Opus B22`).
- In-flight prompt coalescer (`shared_with_prompt_of`): match on `BlockHash`, never raw token arrays.
- Speculative `ngram` / suffix-tree / `EAGLE` proposers: scope session history to request/tenant; zero scratch via `fill(0)` on slot recycle.
