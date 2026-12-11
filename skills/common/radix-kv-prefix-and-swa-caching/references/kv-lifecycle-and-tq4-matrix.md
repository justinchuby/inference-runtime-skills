# Radix Prefix, Reasoning Lifecycle & TQ4 Engineering Playbook

Install in this order: exact prefix reuse → bounded local state → tiering and reasoning lifecycle → compression and media pruning. Keep a cold, no-reuse path as the correctness oracle.
All latency, compression and quality numbers below are fixture receipts or starting heuristics, not universal targets. Exactness claims require the same rendered tokens, positions, state, model, and numerical contract.

## 1. Inventory, types, and ownership

| State domain | Representative physical layout | Reuse contract |
|---|---|---|
| Global causal key/value (KV) | Separate `K`/`V` pages `[page, token, kv_head, head_dim]` | Immutable history; any matched interior cursor if all backing rows are live |
| Multi-head latent attention (MLA) | Compressed content `c_KV[512]` + positional `k_pe[64]` per token in a DeepSeek-style example | Cursor-trimmable; restore the actual latent layout; decode can absorb key/value expansion into query/output projections |
| Sliding-window attention (SWA) | Ring or bounded page table; absolute positions alongside physical indices | Cannot rewind through overwritten rows; checkpoint window or replay from a legal boundary |
| Recurrent and short convolution | Gated DeltaNet (GDN) `[slot, value_head, value_dim, key_dim]` plus convolution history, or model-specific Mamba state | Destructive update; immutable checkpoint or exact replay, never a cursor-only trim |
| Pooled/index history | Sparse-attention index rows at model-defined pooling rate | Endpoint and pool alignment; retain exact selected history and pooling state |
| Shared layers/native key equals value | Donor page handles, or one canonical unrotated value tensor | No duplicate physical copies; derive keys as specified by the model; alias lifetime includes every consumer |
| Draft-coupled state | Draft KV, EAGLE feature tensors, sparse index sidecars such as DeepSeek Sparse Attention (DSA) | Seal and restore as one committed generation or explicitly re-prime the missing drafter before using it |

- Define `Snapshot { scope_key, end_pos, tokens_digest, geometries[], tables[], state_refs[], sidecars[], epoch, ready_event }`; `end_pos` is the exclusive committed token cursor.
- Define `Page { id, generation, dtype_id, token_interval, owner_refs, reader_leases, tier, validity }`; use generation tags so recycled IDs cannot satisfy stale lookup messages.
- A page is unpublished until the producer fence, shape checks and all required state writes complete. Never make a partial-tail or tentative page a durable addressable hit.
- Freeze handles at checkpoint creation; fork references. Copy only the written tail of a shared global page, or obtain new pages. A checkpoint needs old ring bytes, not just old head/tail indices.
- `forkable_at(end_pos)` must intersect the predicates of **all** domains. Magnitude allows interior forks for plain causal states, endpoint-only for recurrent or draft-coupled states; don't relabel a hybrid cache `Plain`.
- Recurrent replay can keep one read-only base and replay only the accepted speculative path (`llama.cpp #31669` pending `(k,v,gate,beta)` tape); checkpoint convolution and active recurrent bank together.
- TensorFold `d3e06e76` omits dead ping-pong banks only when the next operation overwrites them completely; 68 MiB/rank/turn and 22% smaller recurrent cache on the fixture.
- A contiguous contraction/key dimension in `[slot, value_head, value_dim, key_dim]` avoids narrow loads (`SGLang #20283`): 256 BF16 components (512 bytes) rather than 8 (16 bytes) on the cited path. BF16 is the 16-bit bfloat format.

## 2. Radix implementation: both directions, one scope

1. Tokenize the **same render** used for execution. A radix node represents a *run* of token IDs; its children diverge at the next differing token, not on textual substrings.
2. Use a collision-resistant chained digest per block: `H(domain, scope_salt, model_digest, reload_epoch, tokenizer/template_id, adapter_uid/version, numerics_id, parent, token_run, media_spans_with_positions)`. `H` is a hash such as BLAKE3 or SHA-256; verify domain, geometry and precise matching tokens/version at lookup.
3. Keep stable adapter identities (not mutable integer slots); low-rank adapters (LoRA), rescales, rotary embedding configuration, media contents or coordinates can change KV despite identical text. Include geometry/quant format in `numerics_id` or separately authenticated metadata.
4. Walk runs, recording deepest compatible ready checkpoint and optional descendant whose token path covers the full query. Reject incompatible scope/sidecars, missing pages or unavailable required rows even if the run matches.
5. If the descendant is genuinely trimmable, fork its page references, set each cursor to the query end, mask its tail, and prefill only any prompt row still needed to get output logits. Otherwise fork the deepest legal shorter checkpoint and replay the suffix.
6. Cursor trim is `O(1)` per eligible layer once a view is obtained; hashing, walking token runs, reference handling and freeing pages have separate costs. `mlx-lm PromptTrie #625` handles both forward extension and backward superset extraction.
7. With a cached 4,000-token global-only prompt and 2,500-token exact prefix query, trim the logical view to 2,500. An edited token at index 2,490 means reuse at most 2,490, even when total length is 2,500.
8. A 4,000-token endpoint in a recurrent model cannot synthesize state at 2,500. If an exact 2,048-token checkpoint matches and is restorable, replay 452 tokens.
9. Drop dominated shorter entries only under full trimmability and retention policy; otherwise prioritize model/system, stable user, and assistant checkpoints by replay cost. Coalesce concurrent same-scope work on its leader's future; followers hold zero KV slabs until published (Magnitude `#309`).
10. Use a generation check at commit; release all leases for losing forks, cancellations, and races. Persist only `sealed` publication units. If a partial last page must be shared, designate valid row bounds and force copy-on-write.

## 3. Bounded rings, physical allocation, and position shifts

- For window $W$ tokens, maximum tentative advance $X$ token slots (all live tree nodes, not just accepted depth), slack $S\ge X$ slots and page size $g$ tokens, reserve $g\lceil(W+S)/g\rceil$ slots. Example: $W=512$, $S=X=64$, $g=128$ gives 640 slots rounded to five pages.
- Reserve additional slack or block producers when concurrent reader leases or captured graph views pin overwritten slots. Alternatives: snapshot exactly the overwritten live rows or verify into separate overlay storage (`LiteRT-LM 920b8452`).
- Store `absolute_pos`, `generation`, sequence/window membership per cell. `pos % capacity` chooses storage only; logical visibility comes from absolute positions and model rules, including special attention sinks.
- Begin each draft round with `{commit_cursor, active_rows, recurrence_ref, page_gen}`. Tentative writes go into non-overlapping space; publish accepted path only, discard rejected cells/metadata, and release pages after completion.
- When `keepInterruptedPrefill` (TensorFold `93a2e93ec`) sees foreground demand between chunks, publish the **last completed** legal cursor (`f.at`) and return without launching another chunk. On resume, match the checkpoint and prefill only the suffix.
- Choose page-snapped intermediate prefill chunks (e.g. 128-token multiples, TRT-Edge `471d34d6`) when it saves split pages without harming latency or exceeding scratch limits. Final/pinned semantic boundaries may be partial.
- `llama.cpp #29510`: transpose `uint64_t` membership bitsets for cache-friendly scanning; intersect requested sequence, causality and window masks; enumerate set bits into compact `kv_rows` for row-indexed attention (`flash_attn_ext_rows`).
- Reclaim cell interval `[start,end)` only when `end <= min(window_floor(owner))` over **all** current owners, with no protected sink or reader lease. With equal windows, use the minimum committed position across owners, not the maximum.
- Example: 512-token window, owners at cursors 900 and 600, and a cell at position 120. It is outside the first owner's recent slice but inside the second's; reclaim only after the second's floor passes 120 (`llama.cpp #32309`).
- `vLLM #37853` `CanonicalKVCaches`: groups get typed views into one raw `int8` byte arena (`int8` here is a byte backing store, not a KV codec). Common page bytes can be the least common multiple (LCM) of compatible group page bytes: 48 KiB and 64 KiB require 192 KiB; check internal padding before pooling.
- `SGLang #14792` `ChainAllocator`: logical free updates reference counters immediately; physical reuse waits for the in-flight forward ledger. Tensor-parallel ranks choose addresses by logical state, not asynchronous `cudaEventQuery` timing.
- `vLLM #56492`: reserve stable virtual addresses via `cuMemAddressReserve` before graph capture; measure workspace; physically back with `cuMemMap`. Synchronize relevant leases before unmap and never launch a graph on an unmapped page.
- `vLLM #35219`: when retyping a recurrent FP32 (32-bit floating-point) page as FP8/FP16 attention storage, zero-fill first; otherwise stale bits may be not-a-number (NaN) and `0 * NaN` stays NaN. Skip redundant clears on same-type unexposed tails only if kernels provably never read them.
- RoPE (rotary position embedding) is a rotation of query/key pairs. For each rotary pair let $\theta_o,\theta_n$ be old and new phase angles in radians; rephase an already rotated key by $\theta_n-\theta_o$. A change from 0.6 to 0.2 rad requires −0.4 rad.
- `llama.cpp seq_add`/`seq_div`: shift supported positions in-place with that rotation; copy shared pages first, update indices and positions together, and respect model scaling, partial rotary dimensions and quantization. This applies when preserving the underlying feature/history representation, not when deleting causal context.

## 4. Admission, tier negotiation, and eviction

| Tier | Place / transport | Admission and lifetime |
|---|---|---|
| L1 | Device video random-access memory (VRAM) | Active leases, hottest stable prefixes; prefer immutable shared pages |
| L2 | Non-uniform memory access (NUMA)-local pinned dynamic RAM (DRAM) | Asynchronous page copying, bounded staging pool on the accelerator's host NUMA node |
| L3 | NVMe (Non-Volatile Memory Express) or distributed stores (Mooncake/HF3FS); NIXL transport | Cold reusable pages only; validate geometry before publication; choose restore over replay by measured latency |

1. In `HiRadixCache`, have the decode worker report scoped committed prefix hashes during bootstrap. The prefill worker transfers only missing suffix ranges by layer once ready (`SGLang #19746`, NIXL/RDMA, remote direct memory access); do not resend pages the decode worker validates locally.
2. On the decode side, publish newly completed stable KV pages to the local radix tree and asynchronously write only the eligible delta to L2/L3; do not re-export the prompt every turn. Wait for producer readiness and scope checks, and publish the nonlocal manifest only when its copy and sidecars complete. Bound the queue and drop unprofitable writes instead of backpressuring hot decode.
3. Include target KV and all required draft/recurrent/index sidecars in the same logical manifest (`#30393`); wait for all ready events before making it hittable. On failure replay or explicitly cold-prime a legal drafter state.
4. Measure device ↔ RAM ↔ disk queue/setup plus useful bandwidth. For $n$ reusable tokens, $b$ bytes/token, $D$ effective bytes/second, $C$ setup/queue seconds and $r$ prompt tokens/second, restore if $C+bn/D<n/r$. At 512 × 32 KiB, 1 GiB/s and 2 ms setup, 17.6 ms beats 51.2 ms replay at 10K tokens/s.
5. Don't wait for old tool calls with hard pins. Renew on hits; detach idle session leases while keeping eligible cache entries; use bounded expiry/recency (time-aware least-recently-used, TLRU; SGLang `#34012`) and a segmented least-recently-used (SLRU) probation/protected policy to avoid promoting one-shot scans.
6. `MambaRadixCache` `StateCost` (`SGLang #50122`): estimate marginal replay over the fallback gap, not total prefix time. A portable quadratic fit is $d\Delta n+(e/2)(t_1^2-t_0^2)s$, with endpoints $t_0,t_1$ and gap $\Delta n=t_1-t_0$ in tokens, coefficients $d$ seconds/token and $e$ seconds/token², and dimensionless fitted layer/state factor $s$. This is a fit, not a universal model of recurrent cost.
7. Example: 1,000→2,000 tokens, $d=20$ µs/token, $e=10$ ns/token², $s=2$ gives 50 ms; at 4,000→5,000 the same gap gives 110 ms. Fall back to measured piecewise costs when bounded attention, recurrent balance, tiling, or storage changes the curve.
8. Magnitude's Laplace-smoothed within-cache score $w_i=(p_i-p_f)(h_i+1)/(\ell_i+2)$ is expected marginal tokens per lookup: positions $p_i,p_f$ in tokens for entry $i$ and deepest retained fallback, hit count $h_i$, eligible lookup count $\ell_i$. Example: positions 2,000 and 1,000 and 3 of 8 hits give 400 saved tokens per lookup.
9. Separately, compare cross-pool `ServingHeap` marginal value in seconds/byte: `(saved_rows / prefill_rows_per_second) * max(observed_hits, 1) / incremental_bytes`. For 1,000 rows, 10K rows/s, 3 hits, 16 MiB, value is about 18 ms/MiB. Use the same observation horizon for draft/expert competitors; don't count aliased bytes twice.
10. Evidence: Magnitude's RAM/VRAM warm receipt was 11.54→0.194 s (59.4×); SGLang's tiered 4K-prefix case was around 50% lower first-token latency. Neither is a cold-miss acceleration guarantee. Magnitude does **not** implement a `.magblk` disk prefix format.

## 5. Eight-part `<think>` / `<thought>` lifecycle

1. **Three-probe template divergence (Magnitude).** Render synthetic unique U+E000 (Unicode private-use) content through the active compiled Jinja template; probe the last message boundary, latest user boundary, and synthetic appended assistant+user next-turn boundary.
   - Use `added_token_ends` or a tokenizer offset map to locate stable cuts; compare the actual token streams, not character length or raw markup.
   - Identify prompt-open, user-branch and terminal checkpoints. Use a fixture with assistant→tool→assistant→tool: some templates retain reasoning on tool-only turns and strip it only when a new user message arrives.
   - Escape accidental sentinel content; treat duplicate/missing/transformed markers as probe failure. Key probes by template and tokenizer; recompute divergence on the actual next render if boundaries are ambiguous.
2. **Pre-think checkpoint (`mlx-lm #911`, `2105aaf`).** Snapshot immediately before the first provably divergent token while retaining stable prompt pages, live SWA rows, current recurrent bank/short convolution, and any coupled drafter.
   - If the runtime later computes an earlier divergence than the snapshot, fall back to an earlier matching checkpoint. A marker may be opened by the prompt; store its exact token boundary.
3. **`NO_OFFLOAD` during ephemeral decode (`vLLM #43797`).** Use a lease/tag on proven-dead material, not the whole turn by default. Keep it device-resident while live and necessary for attention. Stable blocks before divergence can still be reused.
   - In a stripping turn, the chain `[prompt, reasoning, answer]` diverges from `[prompt, answer]` at reasoning start. Every reasoning row (100%) is absent next turn; original answer rows also have shifted positions and wrong causal features.
   - Example: prompt 512, reasoning 2,048, visible reply 256 tokens; original reply positions are 2,560–2,815, compact reply positions 512–767. At 32 KiB/token, 88 MiB old payload vs 24 MiB rebuilt payload (73% fewer bytes), ignoring sharing. vLLM observed 50–80% lower host write traffic on its fixtures.
4. **Immediate EOS completion and refill (`LiteRT-LM c3724b0d`, `ff537252`).** End-of-sequence (EOS) invokes the completion callback without waiting for cache work. Release inner executor locks first; no reentrancy deadlock.
   - Snapshot/store the exact committed reply tokens or rerender and retokenize the retained suffix if role separators/join tokenization differ. Rewind to legal base and micro-prefill the *rendered* retained suffix under correct positions.
   - Enqueue on a bounded low-priority worker or defer to the next-turn prefill when continuation probability is low or power/thermal budget is tight. Deduplicate eager and lazy refill; a new turn can join the work or replay from the stable prefix. Stale epochs cannot publish.
   - “0 ms” means **zero added completion-path refill wait**, not zero compute. A 100% hit refers to ready, identical **retained history**, not new user tokens or a race with in-flight refill.
5. **Four semantic lifecycle boundaries.** Track `prompt_end`, `reasoning_open`, `reasoning_close`, `turn_end` events to seal, tag, change sampler phase and publish; derive tags from committed tokens, not speculation. Retain the pre-open checkpoint even if open coincides with prompt end.
   - Basalt's distinct four persisted *prefill cuts* (`request_prefill.cpp`) are `root_at` (system/tools), `media_prefix_at`, `media_at` (media artifacts/batch end), `turn_at` (clean history before reasoning effort/tail). Adopt these reusable cuts in addition to the decode event machine, not instead of it.
6. **Phase sampler and answer budget.** Recognize the complete tokenized close sequence (Basalt 1–4 tokens), then switch `PhaseSampler` (`thinking_temperature` → `temperature`, e.g. 0.6 → 0.2 or greedy 0). Checkpoint phase and delimiters alongside grammar and random state.
   - Reserve answer space and enough tokens to complete closure. Basalt's starting heuristic `min(max(512, budget//4), budget//2)` uses total token budget; at 2,048 tokens reserve 512, then leave room for the delimiter before spending the rest on thought. A fixed `min_answer=256` can be a different measured policy, not the Basalt default.
7. **Soft-stop without replay and constant-size overlay.** At a safe commit boundary, finish the active verify window, discard rejected tokens, and inject the exact token IDs for `</think>\n` (or model-specific close) into live decode. Run forward for injected tokens only, not for prior reasoning. Apply the same mechanism to repeat/fence breakers.
   - `OverlayTokenLogitMask`: save `logits[extra_token]`, apply base mask in place, restore that one value; `OverlayTokenBitmap` can test `i==extra || base[i]` without copying. Constant extra work/memory, **not** a constant-time dense base mask. An allowed token is not automatically forced.
   - Keep finite-state transitions across multi-token close; allow or force only the intended token per step. Do not blindly override unrelated grammar, tenant isolation, or explicit stop semantics.
8. **Persist scoped .stratapc or peer checkpoints.** After refill and validation, serialize only stable state. RustingStrata uses `<stem>-<hash>.stratapc` (geometry-checked); Basalt scopes `.bcs` (`conversation_store.cpp`, scope `43e47bd0`); SGLang `UnifiedRadixCache` provides L3, and TensorFold can content-address `.blk` and recurrent `.st` independently for rewind deduplication.

## 6. Disk restore contract

- Port the concept, not another runtime's binary layout. Put a bounded format/version, scoped namespace digest, model/tokenizer/template/adapter/quant identity, position and media hashes, end cursor, page/head geometry, state/sidecar manifest, lengths, and checksum in a validated header.
- Check scope and expiry before exposing a hit. Reject unknown versions, excessive counts, multiplication overflow, misaligned offsets, truncated sections, invalid positions/geometry, or checksum failures before mapping pages into the live pool.
- Write the complete record out of band and publish its index atomically, then lease it until restore finishes; deduplicate in the same scope only. Files from incompatible workers are misses. Apply retention and delete stale checkpoints as policy requires.
- Use bounded aligned reads and measured queue limits; on macOS, where appropriate, use cache-bypassing `F_NOCACHE` and backup exclusion for regenerable checkpoints. A disk hit is not inherently faster than replay.
- If all pages are valid but the drafter's layout/epoch changed, don't silently feed stale sidecars; discard membership and re-prime or retry a compatible checkpoint.

## 7. Quantize, share, and prune without hiding accuracy changes

| Choice | Layout and execution | What to measure |
|---|---|---|
| FP16 or BF16 rings, hot global tail | Native short/tentative rows, hot window initially 128–1,024 tokens | Ring bytes, rollback frequency, short-request latency; skip conversion if it doesn't amortize |
| 4-bit TurboQuant (TQ4) cold global | Packed codebook nibbles `[page,token,head,ceil(head_dim/2)]` plus half-precision per-vector L2 (Euclidean) norms, with format-defined padding | Actual packed bytes, decode cost, long-context retrieval and probability tails |
| FP8 (e.g. E4M3, 4 exponent and 3 mantissa bits) | Fused RoPE+KV conversion with recorded scale granularity and usable tensor-core kernel | Kernel, memory and dequant time by architecture; no blanket enable |
| Shared donor pages or native `K=V` | Immutable donor leases; if storing unrotated value only, derive/rotate positional keys as the model defines | Parity against explicit model-native implementation; distinct learned projections cannot be aliased |

1. Append hot rows in full precision. Seal only cold committed pages outside the rollback horizon, then atomically replace the page descriptor. Keep the old representation until every reader lease drains.
2. Use an orthonormal fast Walsh–Hadamard transform (FWHT) on query and keys after RoPE. For query, key, value row vectors $Q,K,V$ and normalized orthogonal matrix $H$ (unitless), $(QH)(KH)^\mathsf{T}=QK^\mathsf{T}$. Use matching transforms for all query/key splits; it is exact algebra, not bitwise equivalence after rounding.
3. If storing $VH$ using block-64 transforms, invert once after merging weighted value outputs (`llama.cpp #21038`, `#22631`, `#31073`); never mix differently rotated values in the same reduction without decoding to a common domain.
4. Separate codec from transforms: `ExecuTorch #19866` uses `tq_norm`, `tq4_compress` nibble packing and `tq_dequant` centroid gather/scale; FWHT is a composable optimization, not a guarantee of upstream byte compatibility.
5. At 128 coordinates a half row costs 256 bytes per vector; 64 packed bytes plus 2 norm bytes gives 66 bytes, 3.88× ideal packed saving before alignment. Two vectors cost 132 vs 512 bytes per token/head. Include norms, directory/scale traffic and mixed hot pages in system-level figures.
6. The 64K Gemma 4 31B ExecuTorch fixture fit a 64 GB MacBook Pro; its cited speed cost was 17.4 → 16.9 tokens/s at 2K decode. Upstream notes ~3.8–4× packed compression and less than 3% perplexity change on its reported cases; don't infer retrieval or exact greedy parity from those results.
7. FlashInfer `#1924` fused RoPE+FP8 takes 0.031 vs 0.178 ms on GB300 (5.7× kernel). Separate Strata cases saw native CUDA FP8 ~2.5× at 32K but software unpack −17% on RDNA4 or −12% on M5 Max. Use half precision or benchmark an in-domain randomized Hadamard transform (RHT) with INT8 integer dot products instead.
8. On a fused integer probability-times-value path, a base-2 log of the value scale can be folded into the numerator logits before `exp2` (uzu). Divide back out the value scale in the **denominator**; otherwise it changes attention weights. Treat 8-bit probability codes as quantized and gate tails.
9. For prefill/attention with no valid keys, skip/mask empty rows explicitly. Do not compute `exp(-inf-(-inf))`; use a defined empty-row policy and FP32 accumulation for low-precision values.
10. For image/video input, batch the vision transformer (ViT) encoding while hot; after encoder output readiness, release unused encoder weights/arenas before language model prefill peaks (`LiteRT-LM d2dfe3aa`).
11. DART visual pruning (`TRT-Edge 2add2e29`) chooses high absolute-sum-norm pivots then retains diverse visual embeddings using cosine similarity, before the compiled engine. Gather matching original three-dimensional multimodal RoPE (3D mRoPE) coordinates `(time,height,width)`; do not re-index space or time to compacted IDs.
12. Hash media content, span placements, surviving coordinates and prune recipe. Thor fixtures with 25%/50% pruning saw 1.32×/1.95× first-token speedups; geometry preservation is an invariant, retained accuracy is empirical (test small text, charts, repeated images and temporal order).

## 8. Bring-up tests and negative controls

- First make cold and warm explicit-preload runs agree on logits/tokens and state where exactness is required; run multiple independent continuations, edits in the middle of a cached node and shorter supersets.
- Inject cross-tenant same tokens, adapter slot reuse, model reload, changed image with identical placeholder IDs, changed positions and quant/storage format. All incompatible checkpoints miss before any reuse.
- Force ring wrap with two readers and one writer, zero/partial/full acceptance, rewind past retained rows, pressure from multiple sharing sequences, and repeated turn cancellation. Compare page provenance and recurrence against serial replay.
- Seed recycled raw byte pages with `0xff` (NaN poison for relevant formats), inject stale generations, and plant a missing reader fence; the harness must detect the broken path, not merely pass the good one.
- Diff rendered tokens for three turns, marker splits, quote/literal markers, role rewriting, empty answer, and preserved tool-loop traces. Assert dead bytes stay unexported, next-turn parity with fresh render, and immediate completion even if refill is delayed/fails.
- Corrupt manifest geometry, scope and checksum independently; simulate partial writes, cancellation and races during disk restore/refill. Never publish an endpoint with partially restored sidecars.
- Run 1,000 random branch/eviction cycles and count live refs, physical bytes and leaked leases; collect cold/warm first-token p50/p95, tier restore wait, copied bytes and yielded-prefix reuse.
- Before enabling compression or pruning, measure retrieval at first/middle/last positions, long-context perplexity and log-probability tails, and multimodal geometry task quality. A cosine score above 0.999 or a short greedy run is not proof of exactness.
- Compare reuse against no-cache, window sizing against the actual legal window, and disk restore under contended I/O. Keep the cold/local/full-precision fallback when a tuning assumption fails.

## 9. Evidence map and portability checks

| Receipt | What transfers; what does not |
|---|---|
| `mlx-lm #625`, `#911`; `mlx-core #5061` | Trie/snapshot rules transfer. Variable tensor-view graphs recompiled; stable capacity example 39.4→0.37 ms, not a guaranteed speedup. |
| `SGLang #19746`, `#30393`; `vLLM #37853`, `#56492` | Layer-wise delta, atomic restore and stable byte backing transfer; transport and virtual mapping depend on backend. |
| `llama.cpp #29510`, `#32309`; TensorRT-Edge bounded SWA | Bitmap indirection and all-owner watermark transfer; Gemma 4 has five local layers per six in the cited model, saving over 70% KV in the fixture. |
| TensorFold `93a2e93ec`; Basalt `request_prefill.cpp` | Safe chunk-boundary yield and semantic checkpoint cuts transfer; TensorFold fixture 2.576→0.163 s on warm continuation. |
| Magnitude `prefix_cache.rs`/`serving_heap.rs`; RustingStrata `.stratapc` | Two valuations versus separate disk implementation. Do not attribute persistence to Magnitude. |
| Basalt `phase_sampler.hpp`; LiteRT-LM `thinking_budget_constraint.cc`, `c3724b0d` | Committed marker FSM, constant-extra-space overlays and deferred clean refill are separate mechanisms; all must honor actual template retention. |

## 10. Transaction skeleton: restore and publish without stale hits

The scheduler owns the lookup reservation, the transfer engine owns a transfer lease, and the radix index owns only completed immutable references. A generation change cancels publication, not hardware completion.

```text
begin(request, rendered):
    key = scoped_chained_key(rendered, request.identity)
    hit = index.deepest_ready_match(key, rendered, state_contract)
    if hit exists and hit.forkable_at(chosen_end):
        trial = hit.pin_and_fork(chosen_end)
    else:
        trial = empty_legal_state()
    if trial.needs_restore:
        plan = diff_manifest(trial.manifest, local_ready_pages)
        if prefer_replay(plan.estimated_wait, trial.replay_cost):
            trial.release_leases()
            trial = best_local_fallback(rendered)
        else:
            receipt = restore_into_unpublished_pages(plan, trial.transfer_lease)
            if not receipt.valid or not receipt.sidecars_ready:
                discard_after_event(receipt)
                trial = best_local_fallback(rendered)
            else:
                trial.attach_verified_pages(receipt)
    return prefill_from(trial.end_pos, rendered, trial)
publish_delta(state, epoch):
    delta = stable_sealed_pages_since(state.last_published_cursor)
    lease = retain(delta, state.required_sidecars)
    enqueue_copy_after(lease.last_write_event)
    on_copy_complete: validate_scope_geometry_and_epoch(); index.atomic_install()
    release_after_every_reader(lease)
```

- In a 4,096-token prompt with 3,072 local tokens, 128 tokens/page and compatible layout, transfer eight pages, not 32. The 24 local pages still need to remain leased during the launch.
- If an interrupted refill rewrites positions before the last published cursor, create a new branch key; never append that delta to the old chain.
- If cancellation arrives after read submission, wait for the transfer's completion before freeing pinned buffers. If the read fails, release losing leases after its event as well.
- Plan log schema: `scope_hash, generation, matched_tokens, forkable_tokens, remote_bytes, replay_ms, restore_ms, refusal_reason`. Use scoped hashes and aggregate counts, not plaintext private history.

## 11. Debug mismatches by their first failing operation

| Observable | First probe | Typical fix |
|---|---|---|
| Near-zero hit after stripping | Inspect longest-common-token count against rerender; test if return separators changed tokenization | Move checkpoint earlier; rebuild canonical retained suffix |
| High logical hits, large physical bytes | Compare candidate key matches with legal-enough backing rows and pinned tier footprint | Drop dominated entries only when legal, split pooled layouts by page geometry |
| Stable prefix hits, first draft round collapses | Compare sidecar presence, generation and last committed cursor | Atomic co-restore or explicit drafter re-prime |
| Busy copy engine, worse cold TTFT | Count duplicated bytes sent and pending host/disk writes | Delta-only writes, cap in-flight copies, skip poor reuse bets |
| Rare wrong token at ring wrap | Capture absolute tags, sink masks, lease count and slowest owner floor | Reserve tentative space, reject stale tags, gate reclaim on all owners |
| Random NaNs just after tenant or layer reuse | Poison new/retyped slots and watch uninitialized reads | Demand full write or explicit zero-fill before visibility |
| Low-bit aggregate good but distant facts fail | Sweep first/middle/last positions and rare-feature cohorts | Widen sensitive heads/keys, grow hot tail, or disable format |
| Images identical in cache but answers wrong | Compare original time/height/width and media span placement in key | Hash content and retained geometry, not placeholder IDs or dense indices |
