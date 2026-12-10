# `ml-explore/mlx-lm` Deep-Dive Optimization Study: Commit History, Runtime Architecture & Actionable Inference Skills

- **Repository Analyzed**: `ml-explore/mlx-lm` (`origin/main` @ `3c5fda5c25b7a0822fbd5db7d4b9a23a6f9a18ca`, 1,006 commits; pre-split PR references `< #500` from `ml-explore/mlx-examples` where noted, post-split PRs `#1`–`#2046` in `ml-explore/mlx-lm`)
- **Scope**: Runtime orchestration, zero-bubble lazy/async pipelining, KV/hybrid/trie cache hierarchy, MoE/MLA/DSA/GDN/SSM kernels & model fusions, continuous batching (`BatchGenerator` & `server_v2`), speculative decoding, quantization (`affine`, `mxfp4`, `nvfp4`, `mxfp8`, `QQLinear`, DWQ, GPTQ, AWQ, dynamic mixed-bit), distributed TP/PP (`jaccl`, reverse-rank PP), and lazy-graph/memory failure postmortems.

---

## 1. Executive Architectural Philosophy

Unlike eager CUDA runtimes that fight PCIe host-device transfer latency and rely on CUDA Graphs to hide per-op launch overhead, `mlx-lm` co-designs its Python runtime around three properties of Apple Silicon + MLX:

1. **Lazy Computation Graphs + Double-Buffered `mx.async_eval`**: Python builds the entire next-token forward + sampling graph symbolically while the GPU executes the *current* token's Metal command buffers. A single `.item()` or `.tolist()` on token $t$ occurs *only after* token $t+1$ has been queued via `mx.async_eval`, achieving zero host-induced GPU bubbles without static graph capture constraints.
2. **Unified Memory Discipline (Wired Pages + Buffer-Pool Hygiene)**: Because CPU and GPU share physical DRAM, `mlx-lm` pins the Metal working set (`mx.set_wired_limit`) up to `max_recommended_working_set_size` to prevent macOS pager thrash, peels off intermediate prefill logits (`h[:, -1:, :]`), bounds lazy block evaluation (`mx.depends`), breaks slice-view retention (`mx.contiguous`), and periodically returns cached allocator blocks (`mx.clear_cache()`).
3. **Selective Custom Metal Kernels + `@mx.compile` for Bandwidth-Bound Bottlenecks**: Pointwise/reduction chains (`swiglu`, `rmsnorm`, `group_expert_select`, samplers, indexer `head_sum`) use `@mx.compile(shapeless=True)`, while state-heavy recurrent/sparse operations with high SRAM reuse (DeepSeek Sparse MLA prefill, Gated DeltaNet `Dk=128` butterfly state update, GLA, Mamba2, BitNet, DWQ KL-divergence) use inline `mx.fast.metal_kernel` templates targeting SIMD-group shuffles, `simdgroup_matrix`, and M5 Metal 4 NAX tensor ops (`matmul2d`).

---

## 2. Master Quantitative Benchmark Catalog (Commit-Verified)

| Optimization / Commit / PR | Workload & Hardware | Measured Speedup (`tok/s` / `ms`) | Memory Delta | Core Mechanism |
|---|---|---|---|---|
| **Silent `fp32` Promotion Fix** (`3833c20`, #577) | Kimi Linear decode | **`2.0 -> 70.0 tok/s` (35.0x)** | Halved activation & KV bandwidth | Cast RoPE/recurrent intermediates back to activation `dtype` (`bf16`) instead of letting `fp32` constants infect downstream GEMMs/SDPA. |
| **Recurrent GLA Metal Kernel** (`8eb6c70`, #1227) | Gated Linear Attention (`T=512`) | **`12.2 ms -> 0.9 ms` (13.5x kernel)** | Eliminated per-step graph nodes | Fused recurrent state update over time steps inside one threadgroup register loop (inference-only path). |
| **DSA Absorbed Sparse Prefill + `blocked_topk`** (`1f7057c`, #2013) | DeepSeek-V3.2-4bit on M3 Ultra (512 GB), `pp1024` @ 16K–128K | **16K: 1.45x, 32K: 2.07x, 64K: 2.94x, 128K: `11.1 -> 40.9 tok/s` (3.69x)** | **`453.0 -> 402.0 GB` (-51.0 GB)** @ 128K | Block-wise 4096-key indexer top-$k$ (no `[B,H,L,N]` matrix) + MQA absorbed latent sparse prefill (`[L, K, 576]`) instead of dense unpacked `[N, 128, 192]`. |
| **Continuous Batching (`BatchGenerator`)** (`55bb947`, #443) | MMLU-Pro full eval suite | **`53m 06s -> 11m 47s` (4.51x end-to-end)** | Bounded by `prefill_batch_size=8`, `completion_batch_size=32` | Decoupled chunked `PromptProcessingBatch` + left-padded `GenerationBatch` with uniform cache primitives (`prepare`/`finalize`/`filter`/`extend`). |
| **DeepSeek MLA Latent KV Cache + Dual-Path Absorption** (`f18526f`, #839) | DeepSeek-V2.5 / V3 @ 8K & 16K context | **8K: `9.75 -> 18.85 tok/s` (1.93x)**<br>**16K: `6.52 -> 16.77 tok/s` (2.57x)**<br>Prefill: `139.0 -> 147.9 tok/s` | **8K: -35.9 GB**<br>**16K: `469.9 -> 398.6 GB` (-71.3 GB)** | Cache compressed single-head `[B, 1, T, 512]` latent + `[B, 1, T, 64]` RoPE (~28x smaller than 128 heads); absorb `W_UK` for `L==1` decode, uncompress for `L>1` prefill. |
| **Mamba1 `einsum` + Fused Projections** (`485b308`, #1213) | Mamba1 decode | **`41.29 -> 85.85 tok/s` (2.08x)** | Lower temp buffer churn | Fused `delta, B, C` linear projections, precomputed `A = -exp(A_log)`, and replaced broadcast multiply/sum with `einsum`. |
| **Packed `Dk=128` Gated DeltaNet Metal Kernel** (`e9308d7`, #1559) | Qwen3.6-35B-A3B on M5 Max | **`2.55 -> 1.36 ms` (1.88x kernel)**, **+6.4% e2e prefill** | Same (`fp32` state in registers) | Packed 8 value rows per 32-lane SIMD-group (`4 lanes/row`, 32 state regs/lane) with 3 in-register + 2 `simd_shuffle_xor` butterfly reductions. |
| **Compiled Indexer `head_sum` + `mx.depends` Block Ordering** (`1bf8da0`, #2046) | DeepSeek-V3.2 & GLM-5.3 on M5 Ultra @ 128K `pp2048` | **DS-V3.2: `87.3 -> 150.8 tok/s` (1.73x)**<br>**GLM-5.3: `292.1 -> 393.8 tok/s` (1.35x)** | **`414.6 -> 394.8 GB` (-19.8 GB)** | `@mx.compile(shapeless=True)` sequential head accumulation + `kb = mx.depends(kb, best_v)` preventing parallel evaluation of 4096-key blocks. |
| **Fused Sparse MLA Metal Kernel (`NAX` / `simdgroup_matrix`)** (`56230fa`, #2027) | GLM-5.3 & DeepSeek-V3.2 on M5 Ultra @ 16K prefill | **GLM-5.3: `371.5 -> 583.3 tok/s` (1.57x)**<br>**DS-V3.2: `250.0 -> 338.1 tok/s` (1.35x)** | **Up to -4.4 GB** (no `[L, topk, 576]` gather tensor) | Custom Metal kernel loading each indexed latent+rope row once into threadgroup SRAM and reusing it across 16 query heads via `matmul2d` / `simdgroup_matrix` + online softmax. |
| **BitNet 1.58-bit Ternary Metal Kernel** (`5fa62eb`, #219) | BitNet b1.58 decode on M3 Max | **+43.85% decode tok/s** | 2-bit packed ternary weights | Custom Metal GEMV unpacking 2-bit ternary weights (`{-1, 0, +1}`) on the fly without intermediate dequantization buffers. |

---

## 3. Deep Dive by Optimization Dimension

### Dimension 1: Zero-Bubble Generation Loop, Async Command Pipelining, Streams, Wired Memory & Compiled Samplers

#### 1.1 Double-Buffered `mx.async_eval` Decode Loop (`mlx_lm/generate.py:471-489`, `1487-1511`)
- **Commits**: `b43194c` (mlx-examples #670), `adb9214` (mlx-examples #1040), `55bb947` (#443).
- **Mechanism**:
  ```python
  # Kick off token 0 asynchronously after prefill
  y, logprobs = _step(y)
  mx.async_eval(y, logprobs)
  n = 0
  while True:
      if n != max_tokens:
          next_y, next_logprobs = _step(y)
          mx.async_eval(next_y, next_logprobs)  # Enqueue token t+1 to Metal BEFORE blocking!
      if n == 0:
          mx.eval(y)                            # Mark prompt-processing boundary
          prompt_tps = prompt_tokens / (time.perf_counter() - tic)
      if n == max_tokens or y.item() in eos_token_ids:  # .item() waits ONLY on token t
          break
      yield y.item(), logprobs
      y, logprobs = next_y, next_logprobs
      n += 1
  ```
- **Why it achieves zero bubbles**: When `y.item()` blocks the Python host thread on token $t$, Metal's command queue already holds all command buffers for token $t+1$. While the GPU executes token $t+1$, Python detokenizes token $t$, advances stop-sequence state machines (`TextStateMachine`), formats JSON SSE chunks, and builds the lazy graph for token $t+2$.
- **Batched equivalent (`GenerationBatch._step`, `generate.py:1487-1511`)**: Rotates `_current_tokens = self._next_tokens`, builds the batched forward + sampler graph into `self._next_tokens`, calls `mx.async_eval(self._next_tokens, self._next_logprobs, token_context)`, and *only afterward* calls `mx.eval(inputs, self._current_logprobs)` + `inputs.tolist()`.
- **CPU Stream Offload for Host Post-Processing (`adb9214`)**: Top-logprob slicing/formatting runs under `with mx.stream(mx.cpu):` so auxiliary host-side reductions do not contend with or fragment Metal command encoding on `generation_stream`.

#### 1.2 1-Token Prefill Peel & Last-Token-Only `lm_head` (`generate.py:412, 444-470`, `24fefe3` #406, `c614cb4` #1324)
- Prefill loops process `while y.size > n_keep:` (`n_keep = 1` normally, or `prompt_checkpoint` when saving a turn boundary), advancing the KV cache in `prefill_step_size = 2048` chunks without computing `lm_head` over intermediate prompt tokens.
- For a 152K-vocab model (`Qwen`, `DeepSeek`), avoiding `[1, 2048, 152064]` `bfloat16` logits saves **~623 MB per chunk** (and **~2.5 GB in fp32**) plus a massive `2048 x D x V` GEMM on every prefill step.

#### 1.3 Dedicated Thread-Local Generation Streams & Cross-Thread Safety (`generate.py:217, 250`)
- **Commits**: `1c8418c` (mlx-examples #1122), `ed1fca4` (mlx-examples #1090), `74e7cf9` (#1775), `d081513` (#1840), `142cdf9` (#1839).
- `generation_stream = mx.new_thread_local_stream(mx.default_device())` isolates generation work from background tokenization or HTTP threads.
- **Critical Stream Invariants**:
  1. Prefill, decode, cache removal (`batch_generator.remove`), and distributed control collectives (`all_sum` in `TimeBudget` / `_share_object`) **must execute on the same stream** (`1c8418c`, `ed1fca4`, `d081513`); mixing streams causes race conditions on in-place KV cache writes or deadlocks Metal/RDMA synchronization.
  2. Multi-threaded engines (`74e7cf9` #1775, `142cdf9` #1839) must use `mx.new_thread_local_stream` and close/destroy `BatchGenerator` on the *worker thread that created it*.
  3. Before starting a worker thread (`server_v2/engine/core.py:121`), call `mx.eval(model.state)` — **not** just `mx.eval(model.parameters())` — because non-parameter module state (such as lazily initialized RoPE frequency buffers) cannot be safely evaluated concurrently across threads.

#### 1.4 Wired Memory Context Manager & Synchronized Teardown (`generate.py:220-265`)
- **Commits**: `5bae9a7` (mlx-examples #1069), `b92c8f3` (#53), `0fbff35` (#652), `c316a43` (#1815).
- `wired_limit(model, streams=[generation_stream])` queries `mx.device_info()["max_recommended_working_set_size"]` and calls `mx.set_wired_limit(max_rec_size)` if total model parameter bytes fit within 90% of the recommended limit (warning the user about `sysctl iogpu.wired_limit_mb` if weights exceed it). Without this (`0fbff35` #652), macOS pages out unified-memory weight pages under KV growth, collapsing `BatchGenerator` throughput.
- **Synchronized Teardown Rule**: In `finally:`, `mx.synchronize(s)` **must** run on every active stream *before* restoring `mx.set_wired_limit(old_limit)`. Because `generate_step` exits while `next_y` is still in flight via `mx.async_eval`, lowering the wired limit before synchronizing causes Metal command buffer race/fault errors.

#### 1.5 Periodic Buffer-Pool Hygiene (`generate.py:469, 486, 1857`)
- **Commits**: `42e71b0` (mlx-examples #1027), `531491c` (mlx-examples #1081), `f2b0c47` (#1837).
- Because KV caches grow in 256-token steps and prefill chunks allocate transient shapes, MLX's caching allocator retains freed intermediate blocks of varying sizes. `mlx-lm` calls `mx.clear_cache()`:
  - After **every prefill chunk** (`generate.py:469`, `1307`),
  - Every **256 decode tokens** in single-stream generation (`if n % 256 == 0: mx.clear_cache()`, `generate.py:486`),
  - Every **512 batch steps** in `BatchGenerator` (`if self._next_count % 512 == 0: mx.clear_cache()`, `generate.py:1857`),
  - Immediately when `server_v2` goes idle (`mx.synchronize(); mx.clear_cache()`, `core.py:372`), and after `gc.collect()` on model unload (`f2b0c47` #1837).

#### 1.6 Compiled Samplers & $O(V \log V)$ Sort Elimination (`mlx_lm/sample_utils.py`)
- **Commits**: `2b8d1b7` (mlx-examples #937), `71e8e57` (#187), `f79dba7` (#1083), `7ace4ae` (#1825).
- **Stateful PRNG Compilation**: `@partial(mx.compile, inputs=mx.random.state, outputs=mx.random.state)` fuses temperature scaling (`logits * (1 / temp)`), `mx.random.categorical`, and PRNG key advancement into a single kernel.
- **Eliminating Full-Vocab Sorts**:
  - **`apply_min_p` (`f79dba7` #1083)**: Originally sorted all $V \approx 152,000$ logits (`mx.argsort`) just to find `logprobs_max` and scatter back. Replaced with a 3-line $O(V)$ compiled elementwise reduction:
    ```python
    @mx.compile
    def apply_min_p(logprobs: mx.array, min_p: float) -> mx.array:
         scaled_min_p = mx.max(logprobs, axis=-1, keepdims=True) + math.log(min_p)
        return mx.where(logprobs < scaled_min_p, -mx.inf, logprobs)
    ```
  - **`apply_top_p` / `apply_top_k` / `apply_xtc` (`71e8e57` #187, `7ace4ae` #1825)**: Eliminated the *second* `mx.argsort(sorted_indices)` used to invert the sort permutation, replacing it with an $O(V)$ `mx.put_along_axis(..., indices, mask, axis=-1)` scatter (and `mx.argpartition` for `top_k`).

---

### Dimension 2: KV Cache Hierarchy, Hybrid Caches, Bidirectional `PromptTrie` & Prefill Chunking

#### 2.1 Step-Allocated In-Place `KVCache` (`mlx_lm/models/cache.py:331-410`)
- **Commits**: `6cd2780` (mlx-examples #643), `8b9c1b8` (mlx-examples #766).
- Pre-allocates `[B, n_kv_heads, S, head_dim]` in multiples of `KVCache.step = 256` (`expand = ((step + num_steps - 1) // step) * step`).
- Decode tokens (`prev % step != 0`) perform an **$O(1)$ in-place slice write** (`self.keys[..., prev:self.offset, :] = keys`) and return a zero-copy view `self.keys[..., :self.offset, :]`. Reallocation via `mx.concatenate` happens only once every 256 tokens (cutting allocation/copy traffic 256x vs naive `torch.cat` per step).

#### 2.2 `RotatingKVCache` for Sliding-Window + Attention Sinks (`cache.py:413-595`)
- **Commits**: `0c8e78` (mlx-examples #1015), `0347b6a` (mlx-examples #1093), `89c430a` (#960).
- Supports sliding-window attention (`max_size`) while pinning the first `keep` sink tokens (`[0:keep]`).
- **Dual Update Strategy**:
  - **Single-token decode (`S == 1`)**: Writes in-place into ring index `self._idx` (`keep`..`max_size-1` wrapping around) with zero buffer copies; `make_mask` shifts causal masks via `mx.roll` to match ring order.
  - **Multi-token prefill (`S > 1`)**: Unrolls existing cache into `_temporal_order()`, concatenates the new chunk, and trims older middle tokens while keeping `[0:keep]` and the trailing `max_size + S - 1` tokens so every token in the prefill chunk attends to its exact `max_size` window before `_trim` compacts back to `max_size`.

#### 2.3 Deferred `QuantizedKVCache` (`cache.py:254-329`, `generate.py:316-321`)
- **Commits**: `60358be` (mlx-examples #1075), `36963ee` (#495).
- Stores keys/values as packed tuples `(q_weight, scales, biases)` (`bits=4` or `8`, `group_size=64`) allocated in `step=256` chunks and consumed directly by `quantized_scaled_dot_product_attention` without full-sequence dequantization.
- **Deferred Activation Threshold (`quantized_kv_start = 5000`)**: `maybe_quantize_kv_cache` keeps standard bf16 `KVCache` for short prompts/generations (`offset < 5000`) where SDPA is compute/launch-bound and quantized SDPA adds dequantization overhead, converting via `c.to_quantized(bits=..., group_size=...)` only once context crosses 5,000 tokens (while safely skipping non-attention `ArraysCache` layers via `hasattr(c, "to_quantized")`).

#### 2.4 Uniform Batch & Hybrid Cache Algebra (`cache.py:18-1595`, `55bb947` #443)
Every cache class implements a uniform algebraic protocol (`state`, `meta_state`, `is_trimmable()`, `trim(n)`, `make_mask()`, `prepare(lengths, right_padding)`, `finalize()`, `filter(keep)`, `extend(other)`, `extract(idx)`):
- **`BatchKVCache`**: Left-pads ragged sequences during decode so new tokens append cleanly at the right edge (`[..., prev:offset, :]`). Tracks per-row `self.offset = mx.array([-l for l in left_padding])` so RoPE receives exact per-sequence token positions despite left padding!
  - **Dynamic Left-Pad Compaction**: When short-pad sequences finish and `filter(keep)` removes them, if `min_left_pad = min(self.left_padding) > 0`, `BatchKVCache` slices off `[:, :, min_left_pad:, :]` across the entire batch (`cache.py:828-833`), reclaiming dead padding columns on the fly!
  - **Ragged Prefill Extension (`prepare` / `finalize`)**: Temporarily right-pads incoming chunks, runs chunked prefill with 4D masks, and uses `dynamic_roll` (`cache.py:600-630`) in `finalize()` to shift each row's valid KV rightwards by its `right_padding[i]`, restoring pure left-padded alignment for decode!
- **Hybrid Model Composition**:
  - `ArraysCache`: Fixed-size state slots (`conv_state`, `ssm_state` / `delta_state`) with `left_padding` zeroing (`advance()`), returning `is_trimmable() == False` because recurrent states cannot run in reverse.
  - `CacheList`: Composite per-layer tuple of caches (e.g., `[KVCache, IndexerKVCache]` in DeepSeek-V3.2 DSA, or `[KVCache, ArraysCache]` in hybrid layers), delegating `filter`/`extend`/`extract`/`trim` across sub-caches.
  - `ChunkedKVCache`: Enforces Llama-4 chunked local attention boundaries (`chunk_size`).

#### 2.5 `PromptTrie` + `LRUPromptCache`: Bidirectional Prefix Reuse, Prefix Subsumption & `<think>` Checkpoints (`cache.py:1625-1745`)
- **Commits**: `34cbb8b` (#625), `2105aaf` (#911), `4d3af3c`, `9dc023b`, `83ff9c9`.
- **Radix Token Trie + Role-Tiered LRU (`CacheOrder`)**: Sequences are stored in a per-model token trie (`PromptTrie`) and evicted under dual `max_size` (entry count) and `max_bytes` (`sum(c.nbytes)`) caps. `CacheOrder` maintains role-priority queues (`["assistant", "user", "system"]`) so shared `system` prompts survive eviction longer than ephemeral `assistant` completions.
- **Bidirectional Prefix Matching (`fetch_nearest_cache`)**:
  1. **Exact match**: Deep-copies cached state (`rest = []`).
  2. **Shorter prefix (`result.shorter`)**: Reuses longest cached ancestor (`tokens[short_length:]`).
  3. **Longer superset (`result.longer`)**: If a *longer* cached conversation shares `common_prefix > short_length` AND `can_trim_prompt_cache(cache)` is `True`, `LRUPromptCache` deep-copies the longer cache and **trims it backward in $O(1)$** (`trim_prompt_cache(cache, len(result.longer) - prefix)`)!
- **Automatic Prefix Subsumption on Insert**: When inserting a trimmable KV cache of length $N$, `PromptTrie.pop_prefixes` **deletes all cached strict prefixes** along that path (`tokens[:i]`) and reclaims their `nbytes`, because the single length-$N$ entry can serve *any* shorter prefix via `trim()`! Conversely, for **non-trimmable** hybrid Mamba/GDN models (`is_trimmable == False`), intermediate checkpoints at `system` / `user` boundaries are *preserved* in the trie so multi-turn chats still get prefix hits without reverse-running SSMs!
- **Reasoning `<think>` Pre-Checkpoint (`2105aaf` #911, `server.py:739-757`, `server_v2`)**: Chat templates for reasoning models (`Qwen3`, `DeepSeek-R1`) strip prior assistant `<think>...</think>` blocks on turn $k+1$, breaking naive full-turn KV caching. `mlx-lm` detects `tokenizer.think_start_id` near the end of the user prompt and checkpoints the KV cache *immediately before* `<think>`, guaranteeing 100% prefix cache hit on the next user turn!

---

### Dimension 3: MoE, DeepSeek MLA & DSA, Gated DeltaNet, SSM & Modern Architectures

#### 3.1 MoE `SwitchGLU` & The `indices.size >= 64` Token-Sorting Heuristic (`mlx_lm/layers/moe.py:16-30, 178-199`)
- **Commits**: `37398a0` (mlx-examples #782), `d506005` (mlx-examples #793), `2e96d07` (#52), `ba83487` (#100), `7a393da` (#1257), `4781244` (#550).
- **Mechanism**: Uses MLX's block-sparse `mx.gather_mm` / `mx.gather_qmm` rather than Python loops over experts.
- **When Sorting Helps vs. Hurts (`do_sort = indices.size >= 64`)**:
  ```python
  x = mx.expand_dims(x, (-2, -3))
  do_sort = indices.size >= 64
  idx = indices
  if do_sort:
      x, idx, inv_order = _gather_sort(x, indices)  # flatten + argsort(expert_id) + argsort(order)
  ...
  # Gate -> Up -> compiled SwiGLU -> Down with sorted_indices=do_sort
  if do_sort:
      x = _scatter_unsort(x, inv_order, indices.shape)
  ```
  - **Decode (`B=1, L=1, top_k=8 -> indices.size = 8 < 64`)**: Each selected expert runs on 1 token anyway; launching two `argsort` kernels plus gather/scatter permutations costs more GPU latency than `gather_qmm` saves. Skipping sort (`sorted_indices=False`) wins at low batch size.
  - **Prefill / High-Concurrency Decode (`B * L * top_k >= 64`)**: Multiple tokens map to the same expert. Sorting tokens by expert ID (`sorted_indices=True`) enables Metal threadgroups to coalesce expert weight tile reads across tokens sharing an expert, dramatically improving DRAM bandwidth utilization.
- **Training-Mode Leak Guard**: When `self.training` is False, `mx.eval(x)` runs between `up_proj`/`gate_proj` and `down_proj` inside sorted `SwitchGLU` (`moe.py:190`) so intermediate `[N_routed, hidden_dim]` expert activations are freed immediately rather than held simultaneously across all 3 projections.
- **Compiled MoE Routing (`7a393da` #1257)**: `@mx.compile def group_expert_select(...)` in DeepSeek-V3/Qwen3-MoE replaces dynamic `mx.arange` indexing with `mx.unflatten` -> `mx.topk` -> `mx.argpartition` -> `mx.put_along_axis` -> `mx.stop_gradient`, fusing group-limited top-$k$ expert routing + bias/norm scaling into one compiled graph.

#### 3.2 DeepSeek MLA Latent KV Cache & Dual-Path Weight Absorption (`deepseek_v32/layers.py:194-286`)
- **Commits**: `f18526f` (mlx-examples #839), `1423702` (#780), `ca0d1c9` (#868).
- **Latent Cache Representation**: Instead of caching unpacked `k` (`[B, 128, T, 192]`) and `v` (`[B, 128, T, 128]`) = **65,536 elements/token/layer**, `mlx-lm` caches only compressed `kv_latent` (`[B, 1, T, 512]`) + `k_pe` (`[B, 1, T, 64]`) = **576 elements/token/layer** (**~113x raw / ~28x vs GQA memory reduction**).
- **Dual-Path `L == 1` vs. `L > 1` Execution**:
  - **Decode / Absorbed Sparse Path (`L == 1`)**: Absorbs `embed_q` (`W_UK`) into `q_nope` (`[B, 128, 1, 128] -> [B, 128, 1, 512]`), executes MQA `scaled_dot_product_attention` with 128 query heads sharing **1 latent KV head** (`kv_latent`, `k_pe`), and projects the result out via `unembed_out` (`W_UV`, `[B, 128, 1, 512] -> [B, 128, 1, 128]`). Measured **2.57x decode speedup (`6.52 -> 16.77 tok/s`)** and **-71.3 GB memory** at 16K context (#839).
  - **Short Dense Prefill (`L > 1` below sparse threshold)**: Uncompresses `kv_latent` via `embed_q(..., transpose=False)` and `unembed_out(..., transpose=True)` into multi-head `k, v`, because at large $L$ the $O(L \cdot d_c \cdot H \cdot d_h)$ decompression FLOPs are smaller than running 512-dim SDPA across all query pairs.

#### 3.3 DeepSeek Sparse Attention (DSA): 4-Stage Evolution to 150+ tok/s @ 128K (`layers/attention.py`, `kernels/sparse_attention.py`)
1. **Stage 1 — Decode `take_along_axis` Gather (`7e67225` #885)**: Replaced dense `[B, 1, 1, T]` `-inf` masking over 128K tokens during `L == 1` decode with `mx.take_along_axis` gathering only `index_topk = 2048` latent rows (`mask = None`).
2. **Stage 2 — `blocked_topk` + Absorbed Sparse Prefill (`1f7057c` #2013)**: When `N >= sparse_prefill_min_context` (16,384), `blocked_topk` scores keys in `block = 4096` chunks (`q @ k_block.T`) and maintains a running top-$k$ buffer via `mx.argpartition(..., kth=k-1)`, never materializing the quadratic `[B, H_idx, L, N]` indexer matrix. Prefill then runs in absorbed latent space (`512 + 64`) in `SPARSE_QUERY_BLOCK = 1024` tiles -> **3.69x prefill speedup (`11.1 -> 40.9 tok/s`)** and **-51.0 GB** at 128K on M3 Ultra.
3. **Stage 3 — Custom Fused Sparse MLA Metal Kernel (`56230fa` #2027, `kernels/sparse_attention.py`)**: Gathering `[L_block, topk=2048, 576]` explicitly still cost GBs of HBM traffic. `sparse_mla_attend` launches 1 threadgroup (256 threads = 8 simdgroups) per `(query_pos, group_of_16_heads)`. Because all 16 query heads share the **exact same `topk` latent key indices**, the threadgroup cooperatively loads a `[BK=32, 576]` tile of indexed `kv_latent` + `k_pe` **once into threadgroup SRAM**, computes `[16, 32]` scores + `[16, 512]` value accumulation across all 16 heads using **Metal 4 `matmul2d` NAX tensor ops** on M5+ (`__METAL_VERSION__ >= 400`, `has_nax`) or `simdgroup_matrix` on M1–M4, and merges online float32 softmax across the 8 simdgroups -> **1.57x additional speedup on GLM-5.3** and **1.35x on DeepSeek-V3.2**.
4. **Stage 4 — Compiled Sequential `head_sum` + `mx.depends` Serialization (`1bf8da0` #2046)**:
   - Fused the indexer's `[B, H_idx=64, L, block=4096]` ReLU + head-weight scaling + reduction via `@partial(mx.compile, shapeless=True)` using a sequential loop over `H` (`total = total + mx.maximum(scores[:, h], 0) * weights[:, h]`) so the compiler never materializes a giant weighted copy of all 64 heads.
   - Added `kb = mx.depends(kb, best_v)` inside `blocked_topk` so MLX's lazy graph scheduler is *forced* to finish merging block $b$'s top-$k$ before computing block $b+1$'s `[B, 64, 2048, 4096]` score tensor -> **1.73x further prefill speedup (`87.3 -> 150.8 tok/s`)** and **-19.8 GB** at 128K!

#### 3.4 Gated DeltaNet, GLA & Mamba Recurrent Metal Kernels (`mlx_lm/kernels/gated_delta.py`, `ssm.py`)
- **Mixed-Precision State Invariant (`735a43b` #997)**: Recurrent `state` (`[B, Hv, Dv, Dk]`) is maintained in **`float32`** to prevent multi-thousand-token decay drift, while `q, k, v` stay in `bfloat16`.
- **Packed `Dk=128` Gated DeltaNet Metal Kernel (`e9308d7` #1559)**: Previously, `Dk=128` exceeded the 32-lane SIMD-group width, requiring `n_per_t = 4` lanes per row and leaving only 8 rows/simdgroup (`32/4`). Commit `e9308d7` **packed 8 value rows per SIMD-group** (`4 lanes/row`, `32 state registers/lane`): each lane reduces 8 elements locally (3 butterfly stages in registers) and completes the 128-wide dot product (`state @ k`, `state @ q`) in just **2 `simd_shuffle_xor(val, 1)` / `simd_shuffle_xor(val, 2)` instructions** with zero threadgroup shared memory! Achieved **1.88x kernel speedup (`2.55 -> 1.36 ms`)** while remaining bitwise-identical.
- **GLA (`8eb6c70` #1227, 13.5x)** & **Mamba1/2 (`485b308` #1213, 2.08x; `80c217f` #451; `44c74e1` #525)**: Uses custom SIMD-group Metal kernels when `not self.training` (falling back to differentiable MLX ops during LoRA/DWQ training since `metal_kernel` lacks automatic VJP unless defined), and chunks Mamba2 SSD prefill in `step = 256` blocks (`44c74e1`) to cap surrogate-attention memory.

#### 3.5 Cross-Layer KV Sharing, `K=V` Attention & Native Sinks (`gemma4_text`, `gemma3n`, `gpt_oss`)
- **Gemma 4 / 3n (`4f5cbd2` #1158, `df1d3f3` #1240, `36de496` #1886)**: Top `num_kv_shared_layers` set `has_kv = False` (instantiating **no** `k_proj, v_proj, k_norm, v_norm` or KV cache memory) and read `(keys, values)` directly from designated anchor layers (`shared_kv[layer_idx]`). Full-attention layers in Gemma 4 26B/31B additionally set `use_k_eq_v = True` (`values = keys`, omitting `v_proj`). Commit `36de496` fixed a subtle chunked-prefill bug by capturing `offset` *once* at the start of the forward pass before anchor layers mutate their cache offsets.
- **Native SDPA Attention Sinks & `bool_` Masks (`319c453` #418, `5846de6` #1319)**: Passes `sinks=self.sinks` and 1-byte `mx.bool_` masks directly into `mx.fast.scaled_dot_product_attention`, eliminating dummy zero-KV concatenation and 4x larger float additive masks.

---

### Dimension 4: Continuous Batching (`BatchGenerator` vs. `server_v2`) & Speculative Decoding

#### 4.1 `BatchGenerator`: Decode-Priority Continuous Batching (`generate.py:1170-1965`)
- **Commits**: `55bb947` (#443 — **4.51x** MMLU-Pro speedup), `3f9d179` (#1072), `2105aaf` (#911).
- **Two-Stage Architecture**:
  - `PromptProcessingBatch`: Processes up to `prefill_batch_size` (default `8`) prompts sorted by ascending length (`unprocessed_prompts` min-heap on `(len(prompt), uid)`) so similar-length prompts batch together with minimal padding!
  - `GenerationBatch`: Decodes up to `completion_batch_size` (default `32`) active sequences in left-padded `BatchKVCache`s.
- **Decode-First Scheduling (`BatchGenerator._next`, `generate.py:1853-1915`)**:
  1. Always executes **one decode step** on `_generation_batch` first so active streams maintain steady low inter-token latency (ITL).
  2. If `len(_generation_batch) >= completion_batch_size`, **returns immediately** without admitting or prefilling new prompts (backpressure against KV OOM).
  3. Otherwise, pulls queued prompts into `_prompt_batch` up to `min(prefill_batch_size, free_decode_slots)`, splits any prompts with $\le 1$ remaining token via `PromptProcessingBatch.generate()` -> `_generation_batch.extend(...)`, and runs **one chunk** (`prefill_step_size = 2048`) on the remaining prompt batch before returning to decode!
- **Shared-Sampler Fast Path (`GenerationBatch._step`, `generate.py:1480-1486`)**: When all sequences in the batch use the same sampler (`all(s is samplers[0] for s in samplers)`), executes a single batched `[B, V]` compiled sampler call instead of $B$ per-row launches.

#### 4.2 `server_v2` Architecture: Asyncio Loop + Single MLX Worker Thread + Serialized Prefill (`mlx_lm/server_v2/engine/`)
- **Design Evolution**: `server_v2` separates HTTP/SSE `asyncio` concurrency from a dedicated single-thread `ThreadPoolExecutor(1, "mlx-lm-engine")` owning `_Worker` (zero lock contention, deterministic stream ordering, clean distributed rank synchronization).
- **Serialized Chunked Prefill + Batched Decode (`core.py:456-530`, `generations.py:124-226`)**:
  - Instead of batching disparate-length prompts with right-padding + `dynamic_roll`, `_Worker` prefills **one waiting request at a time** (up to `prefill_step_size` budget per engine tick, stopping cleanly at multi-turn `checkpoints`), looks up `LRUPromptCache` immediately *after* `remove_dropped()` stores newly finished caches (maximizing back-to-back turn cache hits!), and hands only the **last prompt token + prefilled cache** into `Decoding` (`BatchGenerator` running pure `[B, 1]` decode).
  - **Batched Selective Logprobs (`generations.py:206-226`)**: `_read_logprobs` skips GPU->CPU logprob transfer completely for requests with `logprobs=None`, and coalesces all requests asking for top-$k$ logprobs into **one** `mx.eval(list(arrays.values()))` per step.
  - **Batched Row Removal + Eager Slice Materialization (`generations.py:178-190`)**: Collects all finished/cancelled handles in `self._dropped` and calls `self._generator.remove(self._dropped, return_prompt_caches=True)` **once per step** (avoiding $O(K)$ full-batch gathers), followed immediately by `mx.eval([c.state for c in prompt_cache])` so extracted single-row slices do not lazily retain the entire `[B, H, T, D]` batch KV tensor!

#### 4.3 Speculative Decoding & $O(1)$ Cache Rewind (`generate.py:492-680`)
- **Commits**: `dfd2d3e` (mlx-examples #1155), `2922cb4` (mlx-examples #1162), `f56d997` (mlx-examples #1109), `91d0a05` (mlx-examples #1291), `f39c4aa` (#2014).
- **Draft/Verify Pipeline**:
  1. Validates `can_trim_prompt_cache(prompt_cache)` up front (rejecting non-trimmable hybrid SSM caches unless checkpointed).
  2. `_draft_generate` runs `ntoks = min(num_draft_tokens, max_tokens - n - 1)` steps with double-buffered `mx.async_eval(y)` inside the draft loop.
  3. Target model verifies `[last_accepted_token, *draft_tokens]` (`ntoks + 1` tokens) in **one** parallel forward pass, evaluating rejection sampling (`r < mx.minimum(1.0, mx.exp(target_lp - draft_lp))`) across all `ntoks` positions.
  4. **$O(1)$ Asymmetric Cache Rewind (`_rewind_cache`)**:
     - Target model processed `num_draft + 1` tokens -> rewinds `num_draft - num_accept` tokens via `trim_prompt_cache` (decrementing `cache.offset` in $O(1)$ with zero memory copies).
     - Draft model processed `num_draft` tokens (it never ran forward on the *last* drafted token!) -> rewinds `max(num_draft - num_accept - 1, 0)`. Conversely, when `num_accept == num_draft` (100% acceptance), the next step feeds `[draft_tokens[-1], bonus_token]` (2 tokens) into the draft model so its KV cache catches up!
  5. Note on MTP (`f39c4aa` #2014, `sharded_load` in `utils.py:798`): Native checkpoint MTP heads past `num_hidden_layers` are currently stripped during `sanitize()` / `sharded_load` rather than executed in-loop; speculative acceleration uses separate lightweight MLX draft models (`--draft-model`).

---

### Dimension 5: Quantization Modes, Learned Calibration & Distributed TP/PP Inference

#### 5.1 Four Hardware-Accelerated Quantization Modes + `QQLinear` (`mlx_lm/utils.py:338-630`, `layers/moe.py`)
- **Commits**: `1cd6045` (#385 `mxfp4`), `7973b8c` (#709 `mxfp8` & `nvfp4`), `e98f427` (#155), `09c5785` (#152).
- `mlx-lm` maps checkpoints directly to MLX's packed integer/microscaling kernels (`infer_quant_config`, `utils.py:415-439`):

| Mode | Bits | Group Size | Scale Dtype & Semantics | Zero-Dequant Checkpoint Interop & Notes |
|---|---|---|---|---|
| **`affine`** | `2, 3, 4, 5, 6, 8` | `32, 64` (default), `128` | `bf16`/`fp16` `scales` + `biases` (`s*q + b`) | Default MLX mode; supports learned `scales`/`biases` tuning in DWQ; converts AutoAWQ/AutoGPTQ packed weights via `_transform_awq_weights`. |
| **`mxfp4`** | `4` (E2M1) | `32` | `uint8` (`ue8m0` power-of-two shared exponent), no bias | Zero-copy conversion of OpenAI `gpt-oss` `_blocks`/`_scales` via `v.view(mx.uint32).flatten(-2)` (`1cd6045`); `compressed-tensors` `mxfp4-pack-quantized`. |
| **`nvfp4`** | `4` (E2M1) | `16` | `uint8` (FP8 E4M3 block scale) + optional `global_scale` | Native loading of NVIDIA ModelOpt `NVFP4` (`hf_quant_config.json`) & `compressed-tensors` `nvfp4-pack-quantized`; supports W4A4 `QQLinear`. |
| **`mxfp8`** | `8` (E4M3) | `32` | `uint8` (`ue8m0` shared exponent), no bias | Automatically keeps `[32, 32]` `ue8m0` FP8 checkpoints packed (`utils.py:559-568`) instead of dequantizing to bf16; supports W8A8 `QQLinear`. |

- **Activation Quantization (`QQLinear`, `utils.py:594-614`)**: Setting `"quantize_activations": true` upgrades bias-free `QuantizedLinear` layers in `nvfp4` or `mxfp8` mode to `nn.QQLinear`, quantizing activations on the fly for true W4A4 / W8A8 matrix multiplication.

#### 5.2 Calibration-Driven & Mixed-Precision Quantization (`mlx_lm/quant/`)
1. **Mixed-Bit Predicates & Sensitivity-Guided `dynamic_quant.py` (`e98f427` #155, `b1cfe43` #280)**:
   - Built-in recipes (`mixed_2_6`, `mixed_3_4`, `mixed_3_6`, `mixed_4_6`) and model `quant_predicate`s keep high-leverage layers (`v_proj`, `down_proj`, `lm_head`, MoE `router`, first/last blocks) at 6–8 bits while compressing bulk FFN weights to 2–4 bits.
   - `dynamic_quant.py` runs **one calibration pass** (`value_and_grad` over KL loss) to score every layer's quantization Taylor sensitivity $\mathbb{E}[|\nabla_W \mathcal{L}_{\text{KL}} \odot (W_{\text{low}} - W)|]$ and greedily upgrades layers from `(low_bits, low_group_size)` to `(high_bits, high_group_size)` until hitting the exact target `--bits-per-weight` budget.
2. **DWQ — Distilled Weight Quantization (`quant/dwq.py`, `tuner/losses.py`, `b1cfe43` #280, `d5bdab1`)**:
   - Freezes packed `uint32` weight nibbles in an `affine`-quantized student, unfreezes `scales`, `biases`, norms, and embeddings (master weights accumulated in `float32`, cast to `bfloat16` per forward), and distills from the full-precision teacher via temperature-scaled KL divergence.
   - **Fused Online-Logsumexp KL Metal Kernel (`tuner/losses.py`)**: Custom forward + VJP Metal kernels compute `kl_div_loss(logits_q, logits_p)` directly from raw bf16 logits in a single pass per token row using SIMD reductions (`M=4` elements/thread), avoiding materializing two `[B, L=2048, V=152064]` `float32` log-softmax tensors (**~2.5 GB saved per microbatch**).
   - **Sparse Top-1024 Offline Teacher Targets (`d5bdab1`)**: `compute_dwq_targets` extracts top-1024 teacher logits via `mx.argpartition(..., kth=-1024)` to `.safetensors` and deletes the teacher (`del model`) before student training, enabling DWQ of frontier models that wouldn't fit alongside the student in memory.
3. **AWQ (`quant/awq.py`, `69195f8` #88)** & **GPTQ (`quant/gptq.py`, `7f7c7b9` #279, `9974d3f` #1880)**:
   - AWQ searches per-channel activation scaling `x_max ** ratio` across `SwitchLinear` MoE and dense blocks, folding scales into preceding `RMSNorm`/`up_proj` and skipping clipping on attention `q_proj`/`k_proj`.
   - GPTQ accumulates $H = X^T X$, runs damped Cholesky inversion on `mx.cpu` (`damp = 1e-2 * mean(diag(H))`), and applies lazy block error updates (`W[..., k:j]` within each `group_size` block, then one GEMM `W[..., j:] -= err @ Hinv[i:j, j:]` across remaining columns).

#### 5.3 Distributed Inference: Tensor Parallelism, Reverse-Rank Pipeline Parallelism & JACCL RDMA
- **Commits**: `eaddd96` (mlx-examples #1191), `67c9ee5` (mlx-examples #1240), `0c0b722` (#483), `79a0721` (#676), `1fe1b3c` (#741), `044474b` (#957).
- **Tensor Parallelism (`model.shard(group)`, `79a0721` #676, `044474b` #957)**:
  - Column-shards `q_proj, k_proj, v_proj, gate_proj, up_proj` (`"all-to-sharded"`) and row-shards `o_proj, down_proj` (`"sharded-to-all"` -> `all_sum` per sublayer, 2 all-reduces per transformer block).
  - **GQA Head Replication when `world_size > num_kv_heads` (`044474b` #957)**: Automatically repeats `k_proj`/`v_proj` weights `N // num_kv_heads` times before sharding so 8-way TP works on 2- or 4-KV-head models.
  - **Hybrid GatedDeltaNet Sharding (`044474b` #957)**: Segment-shards fused `in_proj_qkv` (`segments=[kd, 2*kd]`) and depthwise `conv1d` (`groups //= N`) alongside `dt_bias` and `A_log`, requiring only 1 `all_sum` after `out_proj`.
  - **Low-Latency Thunderbolt RDMA (`79a0721` #676)**: Launched via `mlx.launch --backend jaccl --env MLX_METAL_FAST_SYNCH=1` so small decode all-reduces bypass TCP/IP stack latency.
- **Reverse-Rank Pipeline Parallelism (`PipelineMixin`, `layers/distributed.py`, `eaddd96` #1191, `0c0b722` #483)**:
  - **Reverse Layer Assignment**: Rank `P - 1` runs layers `[0 : split]` and **Rank `0` runs the final layers `[L - split_0 : L]`**! Why? Because Rank `0` is the HTTP/CLI coordinator and output publisher — placing the final layers on Rank `0` means Rank `0` already holds the final hidden states when the pipeline pass completes (`all_gather` broadcasts to other ranks so every rank steps synchronously without extra hop latency back to Rank `0`).
  - **Selective Local Shard Download (`sharded_load`, `utils.py:772-807`, `67c9ee5` #1240)**: Downloads *only* JSON/tokenizer metadata first, instantiates the model with `lazy=True, strict=False`, calls `model.model.pipeline(group)` to compute `[start_idx, end_idx)`, parses `model.safetensors.index.json` via regex `layers\.(\d+)\.`, and downloads **only the `.safetensors` files belonging to that rank's layers** (cutting disk + download footprint by $\approx P\times$ on multi-Mac clusters!).
  - **Distributed Server Coordination (`1fe1b3c` #741, `server_v2/engine/distributed.py`)**: Rank 0 accepts HTTP requests and broadcasts command batches (`_Submit`, `_Cancel`, `_Close`) + synchronized RNG seeds (`sync_seed`); `TimeBudget` synchronizes iteration counts across ranks via `all_sum` every 10 loops (`sync_frequency=10`) instead of calling `time.time()` independently (which would desynchronize ranks and deadlock collective ops!).

---

### Dimension 6: Subtle Bugs, Lazy-Graph Memory Leaks & Performance Regressions (8 Production Postmortems)

1. **Orphaned Mutated Cache Tensors Building Infinite Lazy Graphs (OOM / Progressive Slowdown)**
   - **Commits**: `96830a6` (#1790 DeepSeek Indexer), `b84de40` (#1958 MiniMax-M3), `11a6ce7` (#1632 `ArraysCache`), `89c430a` (#960 `BatchRotatingKVCache`), `720f236` (#924 `BatchGenerator`).
   - **Root Cause**: In a lazy framework, `mx.eval(y)` evaluates **only tensors reachable from `y`'s ancestor graph**. If a layer mutates a side-effect cache buffer that `y` does not algebraically depend on — e.g., DeepSeek's `Indexer` writing `k` to `cache.keys` and `k_pe` to `cache.values` where `y` didn't read one slot on short prompts (`96830a6`), or `BatchRotatingKVCache` writing an in-place slice without linking output (`89c430a`), or `ArraysCache.state` omitting `self.lengths` / `self.left_padding` (`11a6ce7`) — that unevaluated tensor accumulates an **unbounded chain of lazy `slice_update` / `add` nodes across thousands of tokens**, leaking gigabytes and tanking tok/s!
   - **Fix**: Wire side-effect tensors into the live return value via `mx.depends(output, mutated_state)` (zero runtime compute cost) AND ensure `cache.state` exposes **every** `mx.array` attribute mutated per step so `mx.eval([c.state for c in cache])` flushes them all.

2. **Lazy Scheduler Over-Eager Parallel Block Materialization (-19.8 GB Fix)**
   - **Commit**: `1bf8da0` (#2046 `blocked_topk`).
   - **Root Cause**: Looping over 32 blocks of 4,096 keys in Python built 32 independent `q @ k_block.T` subgraphs merged only at the end of each iteration. MLX's graph scheduler evaluated multiple `[B, 64, 2048, 4096]` score blocks concurrently, spiking peak memory by **+19.8 GB** at 128K context!
   - **Fix**: `kb = mx.depends(kb, best_v)` forces topological serialization: block $b+1$'s key slice cannot enter `matmul` until block $b$'s `best_v` top-$k$ reduction has completed and freed block $b$'s score buffer.

3. **Zero-Copy Slice Views Pinning Multi-GB Prefill Activations (OOM)**
   - **Commits**: `9dcefa5` (#1077 GatedDeltaNet `conv_state`), `server_v2/engine/generations.py:187`.
   - **Root Cause**: Saving `cache[0] = conv_input[:, -3:]` after a 2,048-token prefill creates a tiny 3-token *strided view* backed by the full 2,048-token `conv_input` Metal buffer, preventing the allocator from freeing hundreds of MBs across all layers! Similarly, `BatchKVCache.extract(i)` creates a lazy `mx.contiguous` over the `[B=32, ...]` batch tensor that pins the whole batch until `mx.eval` runs.
   - **Fix**: Always call `mx.contiguous(tensor_slice)` when persisting a small tail/row slice into a long-lived cache, and `mx.eval` extracted caches when dropping batch buffers.

4. **Lazy `mx.distributed.send` Pruning / Deadlock in Pipeline Parallelism**
   - **Commit**: `0c0b722` (#483).
   - **Root Cause**: Non-zero pipeline ranks called `h = mx.distributed.send(h, dst)` and then participated in `mx.distributed.all_gather(h)[:B]`. Because `[:B]` only depended on Rank 0's slice of `all_gather`, lazy evaluation could reorder or fail to anchor `h` to the local rank's KV cache evaluation!
   - **Fix**: `cache[-1].keys = mx.depends(cache[-1].keys, h)` anchors the `send` op directly to the rank's evaluated KV state.

5. **Accidental Per-Token `.item()` Synchronization Killing Async Pipelining**
   - **Commit**: `3c5fda5` (#1950).
   - **Root Cause**: `server.py` computed `r.logprobs[r.token].item()` unconditionally when constructing `Response`, forcing a synchronous CPU-GPU stall on every token even when the client did not request `logprobs`.
   - **Fix**: Never call `.item()`, `.tolist()`, or `np.array()` on GPU tensors in hot response loops unless requested, and only *after* `mx.async_eval` has queued step $t+1$.

6. **Silent `float32` Type Promotion Destroying Bandwidth (35x Regression!)**
   - **Commits**: `3833c20` (#577 Kimi Linear **2 -> 70 tok/s**), `1fd521c` (#902 `compute_g`), `f4f3b57` (#1491 `BatchKVCache.extend`), `cff7273` (#951 `_precise_swiglu`).
   - **Root Cause**: Multiplying a `bfloat16` activation by a `float32` parameter (`A_log.exp()` in `1fd521c`), concatenating with an untyped empty `mx.array([])` (which defaults to `float32` in `f4f3b57`!), or forgetting to cast compiled fp32 upcast ops (`_precise_swiglu` in `cff7273`) back to `x.dtype` silently promotes `k, v` or hidden states to `float32`. That doubles KV cache memory, halves GEMM/SDPA throughput, or triggers slow fallback kernels.
   - **Fix**: Explicitly cast mixed-precision intermediates (`compute_g` returns `.astype(a.dtype)`, `_precise_swiglu` casts `.astype(x.dtype)`) and construct empty tensors with explicit `dtype=keys.dtype`.

7. **Per-Token Constant Allocation Exhausting Metal Resource Descriptors & Breaking `@mx.compile`**
   - **Commits**: `254d153` (#1656 Falcon-Mamba `mx.ones`), `9b0063e` (#1848 in-place `self.offset += S`).
   - **Root Cause**: Passing `mx.ones((dim,), dtype=x.dtype)` into `mx.fast.rms_norm` on every forward call allocated thousands of tiny live constant buffers over long generations until Metal exhausted its ~500K resource descriptor table (`254d153`; fixed by passing `weight=None`). Separately, `self.offset += S` mutated an `mx.array` in place (`9b0063e`), corrupting previously captured references used by RoPE in shared-offset layers (fixed with out-of-place `self.offset = self.offset + S`).

8. **Custom Metal Kernel Missing `threadgroup_barrier` on Reused Shared Memory + Server GIL Spin**
   - **Commits**: `bffc083` (#2010 KL/JS loss kernel — up to **34% numerical error**), `7744d0f` (#674) & `1e0c0f3` (#706) (`server.py` GIL starvation).
   - **Root Cause**: Reusing `threadgroup float shared[]` across two consecutive SIMD reductions without an intervening `threadgroup_barrier(mem_flags::mem_threadgroup)` allowed fast warps in reduction #2 to overwrite `shared[]` before slow warps finished reading reduction #1 (`bffc083`). In `server.py`, keeping a non-`None` `batch_generator` after `batch_results` emptied caused `get_nowait()` to busy-spin at 100% CPU holding the Python GIL and starving HTTP request threads (`1e0c0f3`).

---

## 4. Candidate Actionable Optimization Skills (For Phase 2 Cross-Pollination)

Below are 16 concrete, portable optimization skills distilled from `mlx-lm`'s commit history for inclusion in `inference-runtime-skills`:

### Skill 1: Double-Buffered Async Step Pipelining (Zero-Bubble Host/Device Overlap)
- **When to apply**: Any autoregressive decode or draft loop where host work (detokenization, grammar/stop-string FSMs, SSE streaming, Python dispatch) sits on the critical path.
- **Pattern**: Enqueue step $t+1$'s forward + sampler execution to the device command queue (`async_eval` / non-blocking stream launch) **before** synchronizing/reading token $t$'s scalar ID on the host. Audit every `.item()` / `cudaStreamSynchronize` / `logprobs` read in server wrappers to ensure unrequested telemetry never triggers an early sync barrier (`3c5fda5`).
- **Portability**: Directly mirrors double-buffered CUDA Graph / async host-callback ping-ponging in TensorRT-LLM, llama.cpp (`ggml_backend_sched_eval_async`), and LiteRT-LM.

### Skill 2: 1-Token Prefill Peel & Last-Position-Only Logit Projection
- **When to apply**: All prompt prefill, chunked prefill, and multi-turn cache extension paths when full prompt logprobs are not requested.
- **Pattern**: Advance KV caches on `prompt[:-1]` in `prefill_step_size` chunks, slice hidden states `h[:, -1:, :]` *before* `lm_head`, and process `prompt[-1:]` through the standard single-token decode path. Saves `O(chunk_size * vocab_size)` memory (0.6–2.5 GB/chunk at 150K vocab) and massive `lm_head` GEMM FLOPs (`24fefe3`, `c614cb4`).

### Skill 3: Unified/Pinned Working-Set Locking with Synchronized Teardown
- **When to apply**: Unified-memory SoCs (Apple Silicon, Jetson Thor/Orin, AMD Strix Halo, mobile NPUs/GPUs) running near RAM capacity.
- **Pattern**: Lock/wire device working-set pages up to hardware recommended limits (`set_wired_limit` / `mlock` / `cudaHostRegister`) before batching or long-context prefill (`0fbff35`), and **always synchronize active async streams before lowering/releasing limits** (`c316a43`). Pair with periodic caching-allocator pool flushes (`clear_cache` every 256–512 decode steps and after prefill chunks) when dynamic sequence lengths cause block-size fragmentation (`42e71b0`).

### Skill 4: $O(V)$ Threshold Masking & Scatter Over Full-Vocab `argsort` in Samplers
- **When to apply**: Vocabulary sampling (`min_p`, `top_k`, `top_p`, `xtc`) on modern large-vocabulary LLMs ($V \in [128\text{K}, 256\text{K}]$).
- **Pattern**: Never sort logits when an associative reduction suffices (`min_p`: `max(logprobs) + log(min_p)` -> `where`, `f79dba7`); use partial selection (`argpartition` / radix top-$k$) for `top_k`; and when sorting is required (`top_p`), invert permutations via $O(V)$ scatter (`put_along_axis`, `71e8e57`) rather than a second `argsort(sorted_indices)`. Fuse sampling + PRNG state update into one compiled kernel (`2b8d1b7`).

### Skill 5: Step-Quantized In-Place KV Allocation + Deferred KV Quantization Threshold
- **When to apply**: Autoregressive KV cache growth across short and long contexts.
- **Pattern**: Pre-allocate KV buffers in fixed `step = 256` token increments for $O(1)$ in-place decode writes (`6cd2780`). When using 4/8-bit KV quantization, **defer quantization until context exceeds an empirical crossover (`quantized_kv_start ~ 4K–5K tokens`, `60358be`)** so short-context requests avoid quantization/dequantization kernel overhead while long-context requests still gain 2–4x memory bandwidth reduction.

### Skill 6: Bidirectional Radix Prompt Caching with Prefix Subsumption & `<think>` Pre-Checkpointing
- **When to apply**: Multi-turn chat/agentic servers serving both pure-attention and hybrid recurrent+attention models, especially reasoning models.
- **Pattern**:
  1. For trimmable KV caches, support **backward trimming of longer cached supersets** (`fetch_nearest_cache -> result.longer -> trim`) AND **evict strict shorter prefixes on insert** (`pop_prefixes`) to eliminate redundant prefix copies (`34cbb8b`, `2105aaf`).
  2. For non-trimmable hybrid (Mamba/GDN) models, retain discrete role-boundary checkpoints (`system`, `user`) with role-prioritized LRU eviction.
  3. For reasoning models (`<think>...</think>`), checkpoint the KV cache **immediately before `<think>`** on user turns because chat templates strip prior reasoning traces on subsequent turns (`2105aaf`).

### Skill 7: Dynamic Left-Pad Compaction & Per-Row Negative RoPE Offsets in Batched KV Caches
- **When to apply**: Continuous batching with ragged prompt lengths.
- **Pattern**: Keep decode batches left-padded with per-row signed position offsets (`offset = -left_padding`) fed into RoPE. Whenever sequences exit the batch (`filter(keep)`), check `min(left_padding) > 0` and slice away shared leading pad columns (`[:, :, min_left_pad:, :]`) in zero-copy/compacted views (`55bb947`). Always `mx.contiguous()` + eagerly evaluate extracted single-row caches so finished cached conversations never pin live `[B, H, T, D]` batch allocations (`server_v2`).

### Skill 8: Batch-Size-Gated MoE Token Sorting (`N_routed >= 64` Crossover)
- **When to apply**: Mixture-of-Experts (`SwitchGLU` / grouped GEMM / `gather_mm` / `gather_qmm`) across both single-stream decode and batched prefill.
- **Pattern**: Gate token-by-expert sorting (`argsort` + permute + `sorted_indices=True` + unpermute) on total routed token-expert pairs **`B * L * top_k >= 64`** (`d506005`). Below 64 (e.g., `B=1` decode), run unsorted gather-GEMV to avoid launch/permutation latency; at or above 64, sort by expert ID to maximize weight-tile L2/SRAM reuse. Compile group-limited top-$k$ router logic into a single static-shape kernel (`7a393da`).

### Skill 9: Dual-Path MLA Weight Absorption (Absorb for `L=1` Decode, Uncompress for Short Dense Prefill)
- **When to apply**: Multi-head Latent Attention (DeepSeek-V2/V3/R1, GLM-5, Kimi).
- **Pattern**: Store only compressed single-head `[B, 1, T, d_latent]` + `[B, 1, T, d_rope]` in KV cache (~28x smaller). Branch on query length: for `L == 1` decode (and sparse top-$k$ prefill), absorb `W_UK` into Q and `W_UV` into O to execute MQA over the single latent head (**2.57x speedup, -71 GB @ 16K**, `f18526f`); for dense prefill (`L > 1`), uncompress `kv_latent` into multi-head `K, V` to avoid inflating SDPA inner dimension across $L^2$ pairs.

### Skill 10: Block-Tiled Sparse Indexer + Shared-Latent Threadgroup Kernel (DSA Pattern)
- **When to apply**: Native sparse / top-$k$ attention architectures (DeepSeek-V3.2 DSA, GLM-5, Lightning Indexer) at 16K–128K+ contexts.
- **Pattern**:
  1. Tile indexer key scoring in `block = 4096` chunks with running `argpartition` top-$k$ merges — never materialize `[B, H_idx, L, N]` (`1f7057c`, **3.69x @ 128K, -51 GB**).
  2. Explicitly serialize consecutive score blocks (`mx.depends` / stream dependency, `1bf8da0`, **1.73x, -19.8 GB**) in lazy/graph runtimes so multiple `[B, H_idx, L_q, 4096]` blocks aren't materialized simultaneously.
  3. Fuse gathered MLA attention into one kernel where all query heads sharing the same top-$k$ indices load each `[d_latent + d_rope]` row **once into shared memory/SRAM** and multiply across all heads via tensor cores (`matmul2d` / `mma`) with online softmax (`56230fa`, **1.57x**).

### Skill 11: Multi-Row SIMD-Packed Recurrent Kernels with `fp32` State & `bf16` I/O
- **When to apply**: Linear attention / Gated DeltaNet / Mamba2 / GLA layers (`Qwen3.5/3.6`, `Kimi Linear`, `MiniMax`, `Nemotron-H`, `LFM2`).
- **Pattern**: Keep recurrent matrix state `[Dv, Dk]` in `float32` inside registers while keeping `q, k, v` in `bfloat16` (`735a43b`). When `Dk` exceeds warp/SIMD width (e.g., `Dk=128` on 32-lane SIMD), partition each `Dk` row across 4 lanes (`32 state regs/lane`) to pack **8 value rows per warp**, reducing in registers first and finishing with 2 `simd_shuffle_xor` butterfly steps — zero shared memory, **1.88x–13.5x kernel speedups** (`e9308d7`, `8eb6c70`). Always `contiguous`-copy narrow conv-state tail slices (`conv_input[:, -3:]`, `9dcefa5`) so prefill buffers aren't pinned.

### Skill 12: Cross-Layer Shared KV & `K=V` Structural Elision with Snapshot Offsets
- **When to apply**: Architectures with KV sharing or tied K/V projections (`Gemma 3n`, `Gemma 4`, `YOCO`-style models).
- **Pattern**: Omit `k_proj, v_proj, k_norm, v_norm` modules and KV cache allocations entirely on consumer layers (`has_kv = False`), passing anchor-layer `(K, V)` tensors directly, and elide `v_proj` when `K=V` (`df1d3f3`). Snapshot positional `offset` *before* anchor layers mutate their caches so consumer layers apply identical RoPE positions during chunked prefill (`36de496`).

### Skill 13: Asymmetric $O(1)$ KV Rewind in Speculative Decoding
- **When to apply**: Draft-verify speculative decoding and tree/MTP verification loops.
- **Pattern**: Roll back rejected tokens via $O(1)$ cache offset metadata decrements (`trim_prompt_cache`), accounting for the 1-token phase offset between target (`num_draft - num_accept`) and draft (`max(num_draft - num_accept - 1, 0)`), and feed `[last_draft_token, bonus_token]` on 100% draft acceptance (`dfd2d3e`, `91d0a05`).

### Skill 14: Microscaling (`MXFP4`/`NVFP4`/`MXFP8`) Zero-Dequant Loading + Sparse-Teacher Distilled Quantization (DWQ)
- **When to apply**: Deploying 4-bit/8-bit weights across hardware with microscaling support or recovering 2–4 bit accuracy loss.
- **Pattern**:
  1. Preserve packed `[32, 32]` `ue8m0` (`mxfp4`/`mxfp8`, `group_size=32`) and `nvfp4` (`group_size=16` + `global_scale`) blocks directly from checkpoint safetensors into quantized GEMM/MoE kernels (`QQLinear` for W4A4/W8A8 when bias-free) without dequantizing to bf16 (`1cd6045`, `7973b8c`).
  2. Use single-backward KL Taylor sensitivity (`dynamic_quant.py`) to assign 6/8-bit budgets to `router`, `v_proj`, `down_proj`, and `lm_head`, then fine-tune affine `scales`/`biases` via fused online-logsumexp KL distillation against cached top-1024 teacher logits (`dwq.py`, `b1cfe43`, `d5bdab1`).

### Skill 15: Reverse-Rank Pipeline Parallelism + Lazy Selective Shard Download
- **When to apply**: Multi-node pipeline parallelism where Rank 0 hosts the API server/coordinator and model checkpoints span dozens of multi-GB `.safetensors` files.
- **Pattern**: Assign layers in **reverse rank order** (Rank `P-1` = layers `0..k`, Rank `0` = final layers `..L`) so Rank `0` finishes each step holding the output hidden states directly (`eaddd96`). Instantiate the model lazily from `config.json` + `model.safetensors.index.json`, apply sharding/pipelining, and fetch/mmap **only the shard files containing that rank's assigned layers** (`67c9ee5`, `sharded_load`). Synchronize server loop budgets via periodic collective `all_sum` iteration counts rather than local wall-clock timers (`1fe1b3c`).

### Skill 16: Lazy-Graph & Mixed-Precision Audit Checklist
- **When to apply**: Mandatory pre-merge verification for any new model, cache, or custom kernel in lazy or graph-compiled runtimes.
- **Checklist**:
  1. Every in-place cache write or `distributed.send` side effect not on the output tensor's dataflow path **must** be anchored with `mx.depends` and listed in `cache.state` (`96830a6`, `b84de40`, `0c0b722`).
  2. Check output `dtype` of RoPE, decay gates (`exp(fp32)`), compiled activations (`_precise_swiglu`), and empty fallback arrays (`mx.array([], dtype=...)`) — one accidental `fp32` promotion can cause a **35x decode regression** (`3833c20`, `f4f3b57`).
  3. Never allocate constant `ones`/`arange` tensors per token step when an optional `None` kernel fast-path exists (`254d153`), and never use in-place `+=` on shared offset arrays (`9b0063e`).
  4. Audit every reused `threadgroup` / `__shared__` memory array in custom GPU kernels for a barrier *between* the final read of pass 1 and the first write of pass 2 (`bffc083`).
