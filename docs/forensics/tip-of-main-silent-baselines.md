# Tip-of-`main` Silent Baseline & Hidden-Invariant Surveys (14 Runtimes)

Commit-history forensics miss foundational kernel headers, initial architectural drops, and undocumented driver/OS workarounds that never carried standalone `perf:` commit messages. This unified volume combines five independent tip-of-`main` source-tree audits across all 14 reference runtimes.

---

## Part I — Core & SOTA Ecosystem Silent Baselines

# Tip-of-main source and kernel blind-spot audit

**Highest-value gaps for a runtime optimization catalog:** index layouts by the consumer's register fragment; express attention parallelism in packed query-head rows, not query tokens alone; record identity checks and empty-state semantics with softmax shortcuts; make prefix ownership and the minimum safe overwrite unit explicit; record dispatch thresholds together with dtype, topology and fallback.

This is a targeted source audit of ten upstream default-branch tips observed on 2026-12-10, not a commit-title survey, a claim of historical novelty, or a benchmark. `[Common]` means the idea or invariant transfers, not that every runtime implements it. A `[Platform-Specific]` entry identifies the demonstrated route; it does not assert portability of a threshold, instruction or memory layout. Units use KiB/MiB. Line citations refer to the commit in the table, not a moving branch.

| Citation label | Branch | Pinned commit | Source read |
|---|---|---|---|
| TensorRT-Edge-LLM | `main` | [`29c57ac906e0fa58fdba28bc2e820681e79bd488`](https://github.com/NVIDIA/TensorRT-Edge-LLM/commit/29c57ac906e0fa58fdba28bc2e820681e79bd488) | GitHub; local object absent |
| TensorFold | `main` | [`274773d58103de8091b38d9906e7d58b76f1734a`](https://github.com/ashhart/TensorFold/commit/274773d58103de8091b38d9906e7d58b76f1734a) | GitHub; local object absent |
| llama.cpp | `master` | [`cb25b1e173f3cb6f34ec160d5ed9d92b30bc56bc`](https://github.com/ggml-org/llama.cpp/commit/cb25b1e173f3cb6f34ec160d5ed9d92b30bc56bc) | GitHub; local object absent |
| mlx | `main` | [`c22548bf973e23634217f5d3c0be425e8ea2091a`](https://github.com/ml-explore/mlx/commit/c22548bf973e23634217f5d3c0be425e8ea2091a) | Local `git show` at pinned tip |
| mlx-lm | `main` | [`3c5fda5c25b7a0822fbd5db7d4b9223a6f9a18ca`](https://github.com/ml-explore/mlx-lm/commit/3c5fda5c25b7a0822fbd5db7d4b9223a6f9a18ca) | Local `git show` at pinned tip |
| LiteRT-LM | `main` | [`71edb0efa27e4b372647ee3b8c7f31263dbfc9d7`](https://github.com/google-ai-edge/LiteRT-LM/commit/71edb0efa27e4b372647ee3b8c7f31263dbfc9d7) | Local `git show` at pinned tip |
| flashinfer | `main` | [`c1f3e300cac5ea9f12eb469456a1c2704713a2c8`](https://github.com/flashinfer-ai/flashinfer/commit/c1f3e300cac5ea9f12eb469456a1c2704713a2c8) | GitHub tree and source API |
| sglang | `main` | [`ad696e4279abf49308c0c580cc832230f4d7e9d0`](https://github.com/sgl-project/sglang/commit/ad696e4279abf49308c0c580cc832230f4d7e9d0) | GitHub tree and source API |
| vllm | `main` | [`53d09200ea09e82918fae07557484f9a5b70d421`](https://github.com/vllm-project/vllm/commit/53d09200ea09e82918fae07557484f9a5b70d421) | GitHub tree and source API |
| executorch | `main` | [`495f750a1a46d162912c0a79b77a37164d911b12`](https://github.com/pytorch/executorch/commit/495f750a1a46d162912c0a79b77a37164d911b12) | GitHub tree and source API |

## TensorRT-Edge-LLM

- **[Platform-Specific] `cuda-nvidia` | LUT-free NVFP4 without native FP4 hardware.** On the Marlin-permuted word `q`, map `f(x) = (x & 0x80008000) | ((x & 0x70007000) >> s)` to two packed float fragments: `frag[1]=f(q)`, `frag[0]=f(q<<4)`. `s=3` for FP16, `s=6` for BF16. The fast path deliberately leaves an exponent-bias deficit: multiply externally by `2^14` (FP16) or `2^126` (BF16, documented as block `2^7` times global `2^119`). The non-skipping path explicitly restores the bias with packed multiplication. The packing and scale contracts, not just the bit operations, make this portable to older NVIDIA hardware. `TensorRT-Edge-LLM/cpp/kernels/moe/moe_marlin/marlin/nvfp4_dequant.cuh:28-98`
- **[Platform-Specific] `cuda-nvidia` | XQA grows the grid along KV only when needed.** With workspace, `seqs=batch*kv_heads*head_splits`, `tile=256*cta_dim_x/128`, and `splits=min(32, ceil(kv_len/tile), ceil(64/seqs))`. `kv_len` is cache capacity, capped by the active sliding window on SWA kernels. Without workspace it stays at `1`; workspace eligibility excludes capacities `<=256`, among other shape and dtype gates. Spec-decode instead puts `ceil(q_seq_len*head_group_size/m_tile)` token blocks per KV head in grid Y. `TensorRT-Edge-LLM/cpp/kernels/decodeAttentionKernels/decoderXQARunner.cpp:51-55` `TensorRT-Edge-LLM/cpp/kernels/decodeAttentionKernels/decoderXQARunner.cpp:651-670` `TensorRT-Edge-LLM/cpp/kernels/decodeAttentionKernels/decoderXQARunner.cpp:707-730` `TensorRT-Edge-LLM/cpp/kernels/decodeAttentionKernels/decoderXQARunner.cpp:755-762`
- **[Common] | Separate resident, publishable and replayable SWA state.** With endpoint `E`, page size `P`, window `W`, resident pages are `[floor(max(0,E-W)/P), ceil(E/P))`. The live retained range starts one page before the active start of the page-aligned common endpoint `C-C%P` (clamped at zero); the full-input-rewind mode uses the active range directly. An append to an existing partial page must find a private binding; publication is page-aligned. This avoids conflating the exact endpoint with a safe shared prefix. `TensorRT-Edge-LLM/cpp/runtime/state/boundedSwaKVPageManager.cpp:45-64` `TensorRT-Edge-LLM/cpp/runtime/state/boundedSwaKVPageManager.cpp:403-420` `TensorRT-Edge-LLM/cpp/common/pagedKvTypes.h:44-47`
- **[Platform-Specific] `cuda-nvidia` | Size MoE tiles by routed-row padding.** Blackwell NVFP4-A16 auto-dispatch uses the decode backend for `T<=1`. Prefill tile selection is `8/16/32/64/128` for token cutoffs `<=16/32/256/2048/otherwise`. Worst-case permuted activation capacity is `round_up(T*topK + E*(tile-1), tile)`, allowing padding per expert instead of assuming balanced routing. `TensorRT-Edge-LLM/cpp/kernels/moe/nvfp4A16BlackwellMoe/nvfp4A16BlackwellMoeDispatchPolicy.h:65-73` `TensorRT-Edge-LLM/cpp/kernels/moe/nvfp4A16BlackwellMoe/nvfp4A16BlackwellMoeDispatchPolicy.h:103-143`

## TensorFold

- **[Platform-Specific] `vulkan-intel-xpu-webgpu` | Sparse virtual KV with partial-page CoW.** Pages hold `256` tokens; physical backing grows in slabs of `16` pages. A stripe's virtual byte address is `(stripe*virtual_pages+logical_page)*stripe_bytes`; a physical slab offset is `(id%16)*physical_page_bytes+(buffer*stripes+stripe)*stripe_bytes`. Snapshot increments references on page IDs. Writes take fresh backing for absent/shared pages in the write range; if the first page changes and `pos%256!=0`, only `(pos%256)*(stripe_bytes/256)` committed bytes per stripe are copied before rebinding. Entire prefix pages need not move. `TensorFold/engines/vulkan_tf/src/paged_kv.zig:6-11` `TensorFold/engines/vulkan_tf/src/paged_kv.zig:82-114` `TensorFold/engines/vulkan_tf/src/paged_kv.zig:162-213`
- **[Platform-Specific] `vulkan-intel-xpu-webgpu` | Slab tail sizing accounts for imported weights.** Vulkan weight allocations use `need=align64(max(bytes,16))` and `cap=min(64 MiB,max(16 MiB,max_alloc/2))` (`max_alloc` defaults to `64 MiB`). For known remainder `R`, next slab is `min(cap,max(need,align64(R+floor(R/16)+512 KiB)))` with saturating additions. Without a hint, floor is `256 KiB` if external host memory was used, `4 MiB` otherwise. A slice contained in an imported shard returns a buffer view instead of an upload. `TensorFold/engines/vulkan_tf/src/weights_arena.zig:219-231` `TensorFold/engines/vulkan_tf/src/weights_arena.zig:285-336`
- **[Platform-Specific] `vulkan-intel-xpu-webgpu` | Hoist input-domain transforms in TFQ5 GEMV.** The shader emitter accepts pre-rotated activations; `su` is applied only on `has_su && !x_pre_rotated`, and LDS FWHT-128 runs only on `!x_pre_rotated`. It still decodes weight lanes through a LUT, so this is not a LUT-free FP4 path. Eight column tiles use `tile_idx=(tc8<<3)+warp`. `TensorFold/engines/vulkan_tf/src/kernels_tfq5_emit.zig:248-263` `TensorFold/engines/vulkan_tf/src/kernels_tfq5_emit.zig:294-326`
- **[Platform-Specific] `apple-silicon-metal` | Keep PV barriers off the inner 8-column tile.** The `HD=128` prefill uses 16 query rows, 16 key rows and two SIMD groups with `8x8` matrices. Four lanes per score row exchange XOR `1,2`; an all-masked tile leaves `alpha=1` and zeroes probabilities. In the PV pass, issue four 8-column MMA pairs before the SIMD-group barrier; update 32 output columns with `O=fma(O,alpha,PV)` and normalize by `1/l` only if `l>0`. Decode separately assigns one KV writer per GQA group with `head%gqa==0`. `TensorFold/engines/mlx_tf/kernels/attention_decode_prefill.metal:25-29` `TensorFold/engines/mlx_tf/kernels/attention_decode_prefill.metal:208-224` `TensorFold/engines/mlx_tf/kernels/attention_decode_prefill.metal:297-326` `TensorFold/engines/mlx_tf/kernels/attention_decode_prefill.metal:342-371`

## llama.cpp

- **[Common] | Cheap hole reuse without moving live KV.** Reset the allocation search head to zero if `head > used_cells + 2*n_tokens`. Wrap before a contiguous allocation would cross the end (`n_test=n_tokens` versus `1` for scattered placement). An empty cell can be reused; a shared occupied cell can only be reused if SWA masks it for **every** owner at that owner's `seq_pos_max+1`. The causal same-sequence overwrite idea in the comments is disabled, not part of the active rule. `llama.cpp/src/llama-kv-cache.cpp:1037-1114`
- **[Common] | Six-bit affines packed separately from four-bit values.** Q4_K scale/min pairs use `d=q[j]&63`, `m=q[j+4]&63` for `j<4`, otherwise `d=(q[j+4]&15)|((q[j-4]>>6)<<4)`, `m=(q[j+4]>>4)|((q[j]>>6)<<4)`. During dequant, 32 low then 32 high nibbles share a 32-byte payload; each subgroup uses `d_block*d_group*nibble - min_block*m_group`. This is a useful scalar format reference before SIMD implementations. `llama.cpp/ggml/src/ggml-quants.c:889-895` `llama.cpp/ggml/src/ggml-quants.c:1541-1558`
- **[Platform-Specific] `cuda-nvidia`, `amd-rocm-hip` | One GQA tile rule is not enough.** This launcher folds Q heads only with a shared-head mask, no max bias, KV length divisible by `256`, and a 16-byte stride guard for nonquantized tensors. The `ncols2` cap is `32` for head dim `320`, `16` for `576/192`, otherwise `8`. Volta and the even-ratio AMD WMMA route double while `ratio%(2*ncols2)==0`; other eligible paths round upward toward the ratio up to the cap. `llama.cpp/ggml/src/ggml-cuda/fattn.cu:275-318` `llama.cpp/ggml/src/ggml-cuda/fattn-common.cuh:11`
- **[Platform-Specific] `vulkan-intel-xpu-webgpu` | Quantize Q inside the Vulkan attention tile.** MMQ lanes load four scaled values each and do an eight-lane clustered max (`32` values), `qd=amax/127`, `round(Q/qd)`, with zero inverse if `qd==0`. Pack four int8 values per word; compute/store the scaled Q row sum only for K formats that use it, not Q8_0. The Vulkan split-K reducer separately uses `scale=1` for `old_max==merged_max`, avoiding both exponentiation and `-inf-(-inf)`. `llama.cpp/ggml/src/ggml-vulkan/vulkan-shaders/flash_attn.comp:114-147` `llama.cpp/ggml/src/ggml-vulkan/vulkan-shaders/flash_attn_split_k_reduce.comp:29-37`
- **[Platform-Specific] `vulkan-intel-xpu-webgpu` | Xe2 attention uses signed s4 DPAS directly.** SYCL calls inline vISA `dpas.s4.s8.8.8` with SIMD16 because `joint_matrix` lacks s4 here; Q8 has a separate `dpas.s8.s8.8.8` path. Tiling branches on `q_tokens*G<=16`; for Q8_0 at `D=128`, staging is gated by 4-byte alignment so the 136-byte K/V rows can use coalesced dword loads. `llama.cpp/ggml/src/ggml-sycl/fattn-dpas.cpp:106-133` `llama.cpp/ggml/src/ggml-sycl/fattn-dpas.cpp:666-686`

## MLX and MLX LM

- **[Platform-Specific] `apple-silicon-metal` | Switch to split SDPA by packed row count.** `rows=Q_len*(Q_heads/KV_heads)`; require `Q_len<=8`, `K_len>=128`, `rows<=128` and `rows>8` before arch generation `15` or `rows>32` otherwise, with head-dim and feature guards. Split kernel starts with `bq=16` and target `320` groups for NAX, `bq=32` and `160` otherwise; the `"g"`/`"p"` targets halve the target. For non-NAX 256-dim non-FP32 with `rows<=48`, `K_len>=8192`, use `bq=48`. Split count is driven by `current=B*KV_heads*ceil(rows/bq)` and `blocks=max(1,floor(target/current))`, then normalized through `ceil(ceil(K_len/bk)/blocks)` tiles per block. `mlx/mlx/backend/metal/scaled_dot_product_attention.cpp:38-67` `mlx/mlx/backend/metal/scaled_dot_product_attention.cpp:1013-1060`
- **[Common] | Best-fit cache with two reuse ceilings and a purge crossover.** `lower_bound(size)` is accepted only if `buffer_size < min(2*size,size+2*page_size)`. Reclaim walks the LRU tail unless requested reclaim is `>=0.9*pool_size`, then it clears the pool. The absolute cap matters for large allocations; a relative cap alone allows excessive slack. `mlx/mlx/backend/common/buffer_cache.h:31-46` `mlx/mlx/backend/common/buffer_cache.h:49-93`
- **[Platform-Specific] `apple-silicon-metal` | Separate memory-pressure and allocation limits.** Above one VM page, requests round up to page size. Initial `block_limit=min(1.5*recommended,0.95*physical)` and `gc_limit=min(0.95*recommended,block_limit)`; on a cache miss the allocator considers `active+cached+request` and Metal resource count before allocation. `mlx/mlx/backend/metal/allocator.cpp:51-68` `mlx/mlx/backend/metal/allocator.cpp:129-153`
- **[Common] | Bound fusion by live graph shape.** A compile group is accepted when its internal depth is `<=11` and the number of input plus output arrays is `<=24`; there is a separate `MLX_MAX_FUSE_DISTANCE` setting defaulting to `0`. Track boundary arrays as well as operator count; the current code lives in `mlx/compile/fuse.cpp`, not the old flat `mlx/compile.cpp`. `mlx/mlx/compile/fuse.cpp:15-20` `mlx/mlx/compile/fuse.cpp:282-305`
- **[Common] | Preserve sinks and distinguish a multi-token context view from a one-token ring.** `RotatingKVCache` grows by `min(256,max_size-offset)`. Single-token writes reset `_idx=max_size` to `keep`; multi-token updates first reorder `[0:keep] + [_idx:end] + [keep:_idx]` if wrapped, then trim `idx-max_size+1` before appending `S` rows, allowing up to `max_size+S-1` rows for that call. Ordinary KV grows by `256*ceil(S/256)` on capacity misses; delayed quantization checks `offset>=quantized_kv_start` and a supported `to_quantized` method. `mlx-lm/mlx_lm/models/cache.py:339-369` `mlx-lm/mlx_lm/models/cache.py:423-525` `mlx-lm/mlx_lm/generate.py:316-321`
- **[Common] | A divergent cached continuation can beat a shorter exact prefix.** After exact-match lookup, if the longer candidate's common prefix exceeds the best shorter match and all layer states can trim, deep-copy the longer state, use `p=min(len(new_tokens)-1, common_prefix)` and trim `len(longer)-p`. Replay `new_tokens[p:]`, leaving at least one token on this branch. Nontrimmable states fall back to the shorter entry. `mlx-lm/mlx_lm/models/cache.py:115-119` `mlx-lm/mlx_lm/models/cache.py:1652-1672`

## LiteRT-LM

- **[Platform-Specific] `mobile-npu-arm-cpu` | Signature buckets trade padding against launches.** The executor takes full chunks bounded by both `floor(input/current)` and `floor(capacity/current)`. Non-greedy remainder `r` is rounded up to another current signature when `2*r>=current` and capacity allows, unless `2*next>=current && r<=next`. CPU-style greedy mode cascades to smaller runners; compiled signature capacity, not just valid-token count, determines fit. `LiteRT-LM/runtime/executor/litert_compiled_model_executor_utils.cc:576-586` `LiteRT-LM/runtime/executor/litert_compiled_model_executor_utils.cc:617-690`
- **[Common] | Two-bank execution need not duplicate the inactive bank.** `GetStateBuffers` chooses opposing input/output banks and flips the selector; `CopyContentsFrom` preserves the destination's parity because the next execution overwrites the inactive bank. Separate bank identity from logical state identity when reusing bindings. `LiteRT-LM/runtime/executor/litert/state.cc:448-464` `LiteRT-LM/runtime/executor/litert/state.cc:534-549`
- **[Platform-Specific] `mobile-npu-arm-cpu` | Ring write is at most two contiguous copies on the compatible layout.** For sequence-major cache and a sequence-major or one-row output slice, use `n1=min(real_len,cache_seq-write_pos)`, `n2=real_len-n1` and `hidden_dim*element_size` bytes per row; the second copy starts at ring offset zero. For causal SWA masking, map column `c` to `last_cached_step-wrap(last_cached_step mod ring_size-c)` and check nonnegative, pre-chunk, causal, and `>=query_step-window_size+1`; no cache reorder is required to build the mask. `LiteRT-LM/runtime/executor/npu/llm_litert_npu_kv_cache.cc:405-431` `LiteRT-LM/runtime/executor/litert_compiled_model_executor_utils.cc:254-275`
- **[Platform-Specific] `apple-silicon-metal` | Sampler consumes device logits with dependency transfer.** Bind compatible Metal buffer/texture logits without a CPU roundtrip; encode the producer event wait in the sampling command buffer if present. Otherwise use host repack and asynchronous upload ahead of sampling on the same persistent FIFO command queue. Zero copy removes materialization, not synchronization. `LiteRT-LM/runtime/components/top_k_metal_sampler.mm:599-615` `LiteRT-LM/runtime/components/top_k_metal_sampler.mm:650-665`

## FlashInfer

- **[Common] | Merge normalized attention states, with an explicit empty identity.** For `(v_a,s_a),(v_b,s_b)` where `s` is log2 sum-exp, set `m=max(s_a,s_b)`, `w_i=exp2(max(s_i-m,-inf))`, `d=w_a+w_b`; merge `v=(w_a*v_a+w_b*v_b)/d`, `s=m+log2(d)`. The CUDA implementation guards `d>0` and uses zero weights otherwise; ragged `num_parts=indptr[pos+1]-indptr[pos]` takes `{zero,-inf}` for zero parts and returns the input unchanged for one. `flashinfer/include/flashinfer/attention/cascade.cuh:53-73` `flashinfer/include/flashinfer/attention/cascade.cuh:398-425`
- **[Platform-Specific] `cuda-nvidia` | XOR in 16-byte vector coordinates, not element coordinates.** Shared address is `i*stride+(j^(i%8))` in 128B mode; 64B mode uses `i*stride+(j^((i/2)%4))`, with stride `4` in the wrapper. For two-vector column steps, 128B mode updates `offset=(offset^(2+4*(step%2==1)))+8*(step%4==3)`; 64B mode uses `(offset^2)+4*(step%2==1)`. Consumers advance directly in permuted offsets rather than rederiving logical addresses. `flashinfer/include/flashinfer/permuted_smem.cuh:60-103`
- **[Platform-Specific] `cuda-nvidia` | FA2 tiles GQA heads into query rows and sizes split-KV from actual occupancy.** `packed_qo_len=Q_len*g`; a packed row is divided by `g` to recover token quotient and in-group head remainder for strided Q loads. Decode uses `grid=num_SMs*active_blocks_per_SM`; it binary-searches the smallest chunk `p` with `sum(ceil(pages_i/p))*grid_Y<=grid`, starting at `max(floor(128/page_size),1)` pages. The final count treats empty sequences as one effective page. Prefill counts `sum(ceil(packedQ_i/Q_tile)*ceil(max(KV_i,1)/KV_chunk))` instead. `flashinfer/include/flashinfer/attention/scheduler.cuh:74-129` `flashinfer/include/flashinfer/attention/scheduler.cuh:180-212` `flashinfer/include/flashinfer/attention/scheduler.cuh:571-574` `flashinfer/include/flashinfer/attention/prefill.cuh:1245-1273`
- **[Platform-Specific] `cuda-nvidia` | SM90 and SM100 use different work-list builders.** Hopper FA3 assigns each tile to the cheapest CTA in a CPU min-heap at cost `2*Q_tile+effective_KV`; it iterates heads separately, but uses one shared head schedule if `ceil(total_rows/Q_tile)+batch-1>4096`. Blackwell FMHA's GPU planner uses up to 256 buckets, walks descending Q tile indices and increments the cheapest bucket by `KV_len-(nQ-1-Q_tile_idx)*Q_tile_size` for causal work (`KV_len` otherwise); it exclusive-scans counts before writing the work list. `flashinfer/include/flashinfer/attention/scheduler.cuh:993` `flashinfer/include/flashinfer/attention/scheduler.cuh:1104-1139` `flashinfer/include/flashinfer/attention/blackwell/plan.cuh:65-109`
- **[Platform-Specific] `cuda-nvidia` | SM100 skips tensor-memory correction on exact float identity.** `alpha=exp2(scale_softmax_log2*(old_max-new_max))`; rescale TMEM O only if `__any_sync(0xffffffff, alpha!=1.0f)` in the warp. Both O banks use the guard; waits/releases stay in place. This is exact equality on computed `alpha`, **not** an approximate drop-tile epsilon. `flashinfer/include/flashinfer/attention/blackwell/collective/sm100_fmha_fwd_mainloop_tma_warpspecialized.hpp:954-995`
- **[Platform-Specific] `cuda-nvidia` | Fuse Q/K RMSNorm and RoPE; sample with two pivots per scan.** The norm kernel accumulates BF16 pairs in FP32, warp-XOR-reduces, shares one subtotal per warp, and computes `rsqrt(sum_sq/hidden_dim+eps)` before RoPE in the same kernel. Separately, probability-domain top-k rejection sampling counts values strictly greater than both the sampled probability `p` and `(p+high)*0.5` in one vocabulary pass, using non-FTZ IEEE arithmetic for the midpoint. It is an alternative to materializing a sorted top-k list. `flashinfer/include/flashinfer/norm/fused_qk_rmsnorm_rope.cuh:412-447` `flashinfer/include/flashinfer/norm/fused_qk_rmsnorm_rope.cuh:490-537` `flashinfer/include/flashinfer/sampling.cuh:864-879` `flashinfer/include/flashinfer/sampling.cuh:932-980`

## SGLang

- **[Common] | Radix eviction pins the path, not just a leaf.** Walk up to (excluding) the root on lock changes; only `0->1` and `1->0` transfer `len(key)` between evictable and protected accounting. A split inherits the original child's lock count. Candidate leaves have no live child and are not pinned or evicted. Eviction frees a page-exact segment, then adds a newly childless, unpinned parent to the heap. This maintains correct shared-prefix lifetime without scanning every node on eviction. `sglang/python/sglang/srt/mem_cache/radix_cache.py:643-700` `sglang/python/sglang/srt/mem_cache/radix_cache.py:767-787` `sglang/python/sglang/srt/mem_cache/radix_cache.py:880-893`
- **[Common] | Build allocation indices in three phases; defer free-list sorting until demand.** With page size `P`, fill up to `ceil(prefix/P)*P` in the old tail, allocate whole pages to `floor(new_len/P)*P`, then at most one final fragment. CSR-style `owner=searchsorted(cumsum(extend_lens),flat_index,right=True)` maps packed slots to requests. The whole-page address is `page_id*P+(local-phase1_len)%P`; inactive gather indices are clamped because both `where` branches are evaluated. Under `need_sort`, stage frees; if requested pages exceed the ready pool, wait for the reuse event if present, merge and sort. The context-parallel FlashInfer metadata path separately builds int32 query and KV prefix sums and packs the two halves using the original request rows. `sglang/python/sglang/srt/mem_cache/allocator/paged.py:48-110` `sglang/python/sglang/srt/mem_cache/allocator/paged.py:173-207` `sglang/python/sglang/srt/mem_cache/allocator/paged.py:413-419` `sglang/python/sglang/srt/layers/attention/flashinfer_backend.py:696-733`
- **[Platform-Specific] `cuda-nvidia` | Legacy AOT allreduce crossovers are topology-gated.** Two ranks use one stage; full NVLink uses one stage below `512 KiB` for up to four ranks or below `256 KiB` for up to eight, otherwise two stages (strict comparisons, absent overrides). This corroborates the vLLM legacy policy, not every SGLang V2 table. The AOT CUDA source now lives under `python/sglang/kernels/aot/csrc/`, not the old `sgl-kernel/csrc/` prefix. `sglang/python/sglang/kernels/aot/csrc/allreduce/custom_all_reduce.cuh:32-36` `sglang/python/sglang/kernels/aot/csrc/allreduce/custom_all_reduce.cuh:735-751`
- **[Platform-Specific] `amd-rocm-hip` | QuickReduce floors depend on dtype, world size and wire precision.** The ordered `[FP,INT8,INT6,INT4]` floors for FP16 are `[1,2,2,1]`, `[1,16,4,2]`, `[16,4,4,2]` MiB at 2/4/8 ranks; for BF16, `[2,8,8,8]`, `[8,64,64,16]`, `[16,2048,2048,2048]` MiB. Eligibility also checks supported dtype, weak contiguity, `bytes%16==0`, and `min<=bytes<=max`; FP16-kernel mode uses the FP16 row. `sglang/python/sglang/srt/distributed/device_communicators/quick_all_reduce.py:49-64` `sglang/python/sglang/srt/distributed/device_communicators/quick_all_reduce.py:222-243`

## vLLM

- **[Common] | Reconcile hybrid prefix hits by a decreasing fixed point.** Start at the maximum candidate; each cacheable group can reduce it, and repeat until stable. Circular-buffer scratch groups can opt out. Put full attention first and look it up once (downward-closed); one full plus one other group needs only a single pass. Alignment is `hash_block_size` if partial hashes are enabled, else `scheduler_block_size`, not an unconditional LCM. Trim full-attention blocks to `ceil(hit_length/group_block_size)` where the manager permits; partial CoW needs a materialized block. `vllm/vllm/v1/core/kv_cache_coordinator.py:685-723` `vllm/vllm/v1/core/kv_cache_coordinator.py:737-845`
- **[Platform-Specific] `cuda-nvidia` | Marlin INT4 dequant folds zero point into half2 constants.** `lop3` immediate `0xEA` implements `(q&mask)|0x64006400`; masks `0x000F000F` and `0x00F000F0` target the low/high nibble of each half. Reinterpret as half2, subtract `0x64086408` for the low half, and FMA `(0x2C002C00,0xD480D480)` for the high half (respectively `1/16` and `-72` per lane): both yield `nibble-8`. The GPTQ repacker arranges eight nibbles in order `[0,2,4,6,1,3,5,7]` at shifts `4*i`. The pack ordering and register arithmetic are one contract. `vllm/csrc/quantization/marlin/dequant.h:122-142` `vllm/csrc/quantization/marlin/gptq_marlin_repack.cu:115-140`
- **[Platform-Specific] `cuda-nvidia` | Machete packs B to the consuming MMA thread rather than global row order.** The atom is `128x64` in N/K. A cooperative tile with 256 threads supplies `128*64*4/256=128` bits per thread for 4-bit weights; thread values are made contiguous for wide shared loads. Interleaving is enabled for weights `<=4` bits unless the conversion target is E4M3 or int8, for which the code prefers a noninterleaved `prmt`-LUT path. Not every `prmt` conversion is LUT-free. `vllm/csrc/quantization/machete/machete_prepacked_layout.cuh:29-80` `vllm/csrc/quantization/machete/machete_prepacked_layout.cuh:113-149`
- **[Platform-Specific] `cuda-nvidia`, `amd-rocm-hip` | One-stage versus two-stage P2P reduction preserves rank and thread ordering.** This kernel's selectable fully-connected path (NVLink/xGMI) uses one stage for two ranks; for other supported ranks it uses one stage below `512 KiB` (up to four) or `256 KiB` (up to eight), else reduce-scatter plus allgather. Stage one splits packed words by `part=floor(size/ngpus)`, last rank gets the remainder; the same logical `tid` produces and gathers each shard offset for cross-device visibility. Absolute peer order for accumulation is preserved across algorithms. `vllm/csrc/custom_all_reduce.cuh:7-22` `vllm/csrc/custom_all_reduce.cuh:30-75` `vllm/csrc/custom_all_reduce.cuh:87-88` `vllm/csrc/custom_all_reduce.cuh:268-309`

## ExecuTorch

- **[Common] | Static graph reuse allows temporal overlap only at disjoint offsets.** The first-fit greedy pass visits tensors in descending allocated size, realigns them, and groups by memory ID. Reuse starts at zero if no existing allocation has an overlapping inclusive lifetime; otherwise, when overlap allocation is enabled, place after `max(offset_i+size_i)` over **only** the live-overlap allocations and require the new end to fit the bucket. Storage-base aliases are deferred and resolved against placed objects. This is not arbitrary gap search and does not grow buckets. `executorch/exir/memory_planning.py:685-708` `executorch/exir/memory_planning.py:767-802` `executorch/exir/memory_planning.py:997-1058`
- **[Common] | Clone a KV prefix by adding ownership bits, not copying tensors.** A cell has a 64-bit owner set (`64` sequence IDs). Clone scans live extent and ORs the destination bit into source-owned cells with `pos<upto` when a bound is given. Rewind/removal clears one bit; only `owners==0` frees the cell, and the high-water extent shrinks across trailing holes. `executorch/extension/llm/cache/cell_cache.h:66-80` `executorch/extension/llm/cache/cell_cache.cpp:103-121` `executorch/extension/llm/cache/cell_cache.cpp:134-166`
- **[Platform-Specific] `mobile-npu-arm-cpu` | Pack to the ARM microkernel's bias and data ABI.** KleidiAI NEON packs RHS as blocks of `nr`, writes `nr*sizeof(float)` zero bias bytes, then stores BF16 in nested `K-block -> row -> k-in-block` order with zero padding. Scratch is thread-local and sized with `round_up(M,mr)`/`round_up(N,nr)` and the selected kernel's packing offsets. SME2 can reuse an x16 packer despite the consumer expecting an FP32 bias prefix: zero `4*nr` bytes and pass its destination at `base+2*nr`, so the 16-bit bias writes land in the second half and the payload starts at `base+4*nr`. `executorch/kernels/optimized/blas/KleidiBlas.cpp:104-132` `executorch/kernels/optimized/blas/KleidiBlas.cpp:151-170` `executorch/kernels/optimized/blas/KleidiBlas.cpp:194-226`
- **[Platform-Specific] `mobile-npu-arm-cpu` | Reuse already packed XNNPACK constants across delegates.** File-backed cache identity is an explicit path; delegates sharing it use the same cache and lock during compilation, and hold the shared cache through executor lifetime. The existing cache packs can be mapped via `mmap(PROT_READ,MAP_SHARED)`. This is a deployment/cache-key optimization separate from the microkernel's data layout. `executorch/backends/xnnpack/runtime/XNNPACKBackend.cpp:93-119` `executorch/backends/xnnpack/runtime/XNNPACKBackend.cpp:128-153` `executorch/backends/xnnpack/runtime/XNNWeightsCache.cpp:869-870`

## How to index these discoveries

Index the producer and consumer together: checkpoint layout -> packed layout -> register interpretation -> scale correction; logical KV endpoint -> publication boundary -> writable tail -> reclamation event; tile rows -> hardware occupancy -> scratch/merge -> crossover. These relationships are often split across dispatch, packing and kernel files. In particular, keep the exact-identity softmax guards separate from any approximate pruning recipe, and treat measured rank/dtype thresholds as backend-specific defaults rather than general performance laws.

---

## Part II — Wave 3 Engines (`uzu`, `Basalt`, `Strata`, `Magnitude`) Silent Baselines

# Tip-of-`main` Source-Tree & Kernel Pattern Survey — Wave 3 Inference Engines

**Survey Date:** 2026-12-10  
**Inspected `HEAD` Revisions:**
- `trymirai/uzu`: `ae8c876aa18baf8b2d1d58aa95ef4cdd2b60abce` (`main`)
- `trymirai/lalamo`: `93abd76a9a7587946d33170e83f8d725e7da4b78` (`main`)
- `jesdga95/basalt`: `ae0c8f7045769ea9cd9bbf39bd93af0f98afb966` (`main`)
- `aesoteric-labs/basalt`: `00bbcac46512ce267253fc621eed3a7e13778ba6` (`main`)
- `Niko1221/Strata`: `7db50583baa0cb355bcb156cd51651260c771546` (`main`)
- `RustingStudio/RustingStrata`: `fb3a3d3527eac8fa6e8b3368494475f0dae5ef15` (`main`)
- `magnitudedev/magnitude`: `e78a15f94189dd8b2b092d03c3859a7ec7ac93c2` (`main`)

**Platform Tag Taxonomy:**
- `[Common]` — portable algorithm, layout, or runtime mechanism independent of vendor ISA
- `[Platform-Specific: cuda-nvidia]` — NVIDIA CUDA / PTX / Driver VMM / Tensor Core (`mma.sync`, NVFP4, TMA)
- `[Platform-Specific: apple-silicon-metal]` — Apple Silicon Metal / Metal 4 / Apple10–Apple11 NAX (MXU)
- `[Platform-Specific: amd-rocm-hip]` — AMD ROCm / HIP / `hipMemCreate` VMM
- `[Platform-Specific: vulkan-intel-xpu-webgpu]` — Vulkan / SPIR-V / Slang / Intel SYCL-Arc / WebGPU / Qualcomm QCOM Vulkan extensions
- `[Platform-Specific: mobile-npu-arm-cpu]` — Host CPU SIMD (`AVX2`/`BMI2`/`AVX-512`/Cranelift) & mobile/OS direct-I/O primitives

---

## Executive Summary: Silent `HEAD` Findings Commit Searches Overlook

1. **`trymirai/uzu` + `trymirai/lalamo` is no longer Metal-only and hides hardware-gen-ahead kernels:**
   - Ships **four GPU/CPU backend trees** (`metal/`, `vulkan/` via `.slang`, shared `slang/`, `cpu/`, `webgpu/`), including **Apple M5 (`Apple10`) & M6 (`Apple11`) NAX/MXU single-instruction matrix intrinsics** (`fgemm16x16x16`, narrow 2×-issue `fgemm8x16x16`, integer `igemm16x16x16`, and fused `I32->F32` `igemm16x16x16_fp`) and **Qualcomm Adreno inline SPIR-V `SPV_QCOM_cooperative_matrix_conversion`**.
   - **FlashAttention-4 lazy rescaling (`RESCALE_THRESHOLD = 8.0f` in $\log_2$)** + **`u8` quantized attention probability matrix `P`** (`p_code = rint(255 * exp2(scores - block_max))`) running **both `Q@K^T` and `P@V` on integer `igemm16x16x16` units** over Hadamard-rotated INT8 KV caches.
   - **Procedural codebook-free QTIP Gaussian Trellis (`MiraiS`)** with **variable per-expert bitrates (`transition_bits` $\in [3, 10]$, i.e., `1.5–5.0 bpw` per expert)** decoded in registers via LCG+Murmur bit-hashing and **IEEE BF16 exponent-mantissa bit-OR (`| 0x43004300u`)** zero-instruction int-to-float conversion.
   - **Three-stage stacked speculation (`DFlash` $\to$ `Weaver` $\to$ `ConfidenceHead`)** plus single-kernel **Gated DeltaNet tree verification** using SIMD-shuffle parent pointer chasing (`ConvAncestors`).

2. **`jesdga95/basalt` & `aesoteric-labs/basalt` clarify critical architectural realities vs README folklore:**
   - **`PooledKv` cell-strided granules** pack heterogeneous layer KV/state into a single per-position stride (`16 B`-aligned per-layer slices: `addr(i, p) = base + at[i] + p * stride`) backed by `ElasticArray` VMM pages.
   - **`K8V5` is NOT a custom 5-bit float:** it pairs 256-pt Hadamard-rotated `block_q8_0` (`34 B` per 32 K vals) with `block_q5_1` (`24 B` per 32 V vals: FP16 `d`, FP16 `m`, `4 B` high bits `qh`, `16 B` nibbles `qs`).
   - **`BYIELD` is a `serve` protocol/scheduler chunk-boundary yield command** (yielding long prefills at `kGridChunk = 4096` boundaries while retaining slot KV), **not** a CUDA PTX instruction.
   - **`aesoteric-labs/basalt` diverges from `jesdga95/basalt`** primarily by adding `sm_90a` (H200) and `sm_100a` (B200) CMake targets (`90;100;120;121` vs `120;121`) and **tenant-scoped prefix-cache isolation** (`scope` equality enforcement in `conversation_cache.hpp`), while `jesdga95/basalt` `HEAD` adds `MappedTable`, `DFlash 2` vocab mapping, and `PhaseSampler` thinking$\to$answer dual-temperature switching.

3. **`Niko1221/Strata` & `RustingStudio/RustingStrata` are completely distinct engines (C++/CUDA/HIP/SYCL vs Pure-Rust/CUDA/Vulkan):**
   - **`Niko1221/Strata`**: Implements GPU-managed **CLOCK/second-chance `kv_stream` page caching** (`resolve<<<1, 1024>>>` over 4-cell = `4,224 B` pages in pinned host RAM), **live VMM physical page lending (`--kv-grow`)** that compacts hot MoE experts into cold resident slots via D2D copy before unmapping 2 MiB+ VMM chunks from the expert cache and remapping them into growing KV pools, and **zero-memcpy `STRATA_EXCHANGE_ROTATE` slot-ID ownership swapping**.
   - **`RustingStudio/RustingStrata`**: Pure-Rust GGUF engine with **TurboQuant `kv_turbo.rs`** (`D(s_2) H_{128} D(s_1)` bi-signed WHT + 2/3/4-bit Lloyd–Max centroids), **three-way cold-expert execution** (VRAM hot cache + `--host-share` PCIe zero-copy GPU blocks capped at `HOST_BLOCKS = 8` SMs + concurrent CPU worker via lock-free GPU `mb_wait.glsl` bounded spin-wait `SPINS = 1 << 19`), **runtime SPIR-V shared-memory abstract interpretation (`spv_smem.rs`)**, and **`PTQ1_0` 1.75-bpw ternary multi-row GEMV (`gemv_rows_q`)**.

4. **`magnitudedev/magnitude` (`inference/`) separates exact FD solving from continuous hardware-calibrated placement & slack-priced prefetch:**
   - **Important Architectural Clarification:** `inference/solver` (`magnitude-solver`) is a standalone exact AND/OR branch-and-bound finite-domain solver **not called by the engine**; actual device/tier placement is solved by `magnitude_cost_model::solve_placement` minimizing workload-weighted normalized step time $w_{\text{dec}}\frac{T_{\text{dec,eff}}}{T_{\text{dec,ref}}} + w_{\text{pre}}\frac{T_{\text{pre,eff}}}{T_{\text{pre,ref}}}$ across measured `LinkCurve` topologies.
   - **Runtime lookahead expert prefetch (`experts/watcher/prefetch.rs`)** prices **Drive (`NVMe -> RAM`)** and **Link (`RAM/peer -> VRAM`)** transfers against idle compute slack $w_{\text{net}} = \max(b / P_{\text{peak}} - I, 0)$ (accounting for shared host DDR contention `B_host`) and admits prefetches iff $p \cdot s_{\text{demand}} \ge w_{\text{net}}$, partitioning its numbered staging pool to protect `0..demand` slots for draft/demand reads while allocating top-down from high indices for speculative hints.
   - **Seismic compiler + AMD Vulkan direct tile landing (`land.glsl`)**: Lowers typed kernel IR to CUDA PTX/CUBIN, Metal MSL, Vulkan SPIR-V 1.6, and CPU Cranelift JIT; avoids AMD RADV/AMDVLK `InlineExhaustive` shader bloat by streaming 16-row packed tiles directly without a 20 KiB LDS staging window.

---

## 1. `trymirai/uzu` & `trymirai/lalamo`

### 1.1 Metal 4 Single-Encoder Execution, Hazard RangeSets, and Sparse VMM KV Buffers
- **[Platform-Specific: apple-silicon-metal] Metal 4 Single-Compute-Encoder Architecture with Range-Tracked Barriers:**
  - `MetalCommandBufferEncoding` uses Metal 4 APIs (`MTL4CommandAllocator`, `MTL4CommandBuffer`, `MTL4ComputeCommandEncoder`, `MTL4ArgumentTable` with `max_buffer_bind_count = 31` and a `256 KiB` constant bump allocator).
  - Instead of ending/reopening encoders for copies or fills—or inserting blind dispatch barriers—it maintains two `rangemap::RangeSet<u64>` sets (`reads` and `writes`) over GPU virtual addresses and emits `barrier_after_encoder_stages_before_encoder_stages(MTLStages::Dispatch, MTLStages::Dispatch, MTL4VisibilityOptions::Device)` **only** when a new dispatch's buffer byte ranges overlap a prior write (RAW/WAW) or write-overlap a prior read (WAR).
  - `encode_copy` and `encode_fill` dispatch custom compute shaders (`BlitCopyMetalKernel` specialized for `16 B`, `4 B`, or `1 B` address alignment; `BlitFillMetalKernel` broadcasting `u32::from(value) * 0x0101_0101`) to keep a **single open `MTL4ComputeCommandEncoder`** across the entire forward pass.
  - **Citations:** `trymirai/uzu/crates/uzu-engine/src/backends/metal/command_buffer.rs:46-195`.

- **[Platform-Specific: apple-silicon-metal] On-Demand Placement Sparse Buffers & Min-Free-Page Heap Allocator for KV Growth:**
  - When `DeviceCapabilities::SPARSE_BUFFERS` is supported, `AttentionState::create_empty` allocates `k_codes`, `v_codes`, `k_scales`, and `v_scales` as `MetalSparseBuffer` up to `max_prefix_elements + ATTENTION_SUFFIX_CAPACITY` (`ATTENTION_SUFFIX_CAPACITY = 4096`), reserving virtual address range via `new_buffer_with_placement_sparse_page_size(..., MTLResourceOptions::STORAGE_MODE_PRIVATE, page_size)` and registering with `MTLResidencySet`.
  - `MetalSparseBuffer::map(until)` maps only newly crossed sparse pages (`until.div_ceil(page_size) - length.div_ceil(page_size)`) via `sparse_queue.update_buffer_mappings(..., MTL4UpdateSparseBufferMappingOperation::new(MTLSparseTextureMappingMode::Map, ...))`.
  - `MetalHeaps` packs pages best-fit into partially full `MTLHeapType::PLACEMENT` heaps using a min-heap ordered by `num_free_pages` (`BinaryHeap<MetalHeapsInnerNonfull>`), freeing whole empty heaps back to the OS. On `Drop`, `MetalSparseBuffer` unmaps pages asynchronously and retains `(buffer, pages, event)` inside an `MTLSharedEventNotificationBlock` until GPU completion.
  - **Citations:** `trymirai/uzu/crates/uzu-engine/src/encodable_block/mixer/attention/state.rs:17-18,189-240`; `trymirai/uzu/crates/uzu-engine/src/backends/metal/buffer/sparse.rs:17-120`; `trymirai/uzu/crates/uzu-engine/src/backends/metal/heaps.rs:19-195`.

### 1.2 Apple M5/M6 NAX (MXU) Intrinsics & Qualcomm Adreno `SPV_QCOM` Vulkan Backend
- **[Platform-Specific: apple-silicon-metal] Native Apple10 (M5) & Apple11 (M6) GPU NAX Matrix Intrinsics:**
  - `nax.h` declares single-instruction convergent hardware MMA intrinsics with exact lane-to-coordinate swizzles:
    - **M5 / Apple10:** `fgemm16x16x16` (`{F16, BF16, F32->TF32} × {F16, BF16, F32->TF32} -> F32x8`) and `igemm16x16x16` (`{i8, u8} × {i8, u8} -> I32x8`, optional `Saturate`).
    - **M6 / Apple11:** Narrow half-tiles at **2× issue rate** (`fgemm8x16x16`, `fgemm16x8x16`, `igemm8x16x16`, `igemm16x8x16`) plus **fused `I32 -> F32` output conversion** (`igemm16x16x16_fp`, `igemm8x16x16_fp`, `igemm16x8x16_fp`).
    - **16×16×16 Register Swizzle:** For `lane` $\in [0, 31]$ and `element` $\in [0, 7]$:
      $$\text{row} = ((lane \ \& \ 16) \gg 2) + ((lane \gg 1) \ \& \ 3) + \lfloor element / 4 \rfloor \cdot 8, \quad \text{col} = (lane \ \& \ 8) + (lane \ \& \ 1) \cdot 4 + (element \bmod 4)$$
  - **Citations:** `trymirai/uzu/crates/uzu-engine/src/backends/metal/kernel/common/nax.h:1-118`.

- **[Platform-Specific: vulkan-intel-xpu-webgpu] Qualcomm Adreno Cooperative Matrix Inline SPIR-V (`qcom.slang`):**
  - `uzu-engine` includes complete Vulkan (`.slang`), shared Slang, and WebGPU backends alongside Metal.
  - `backends/vulkan/kernel/matmul/qcom.slang` emits inline SPIR-V assembly (`SPV_QCOM_cooperative_matrix_conversion`: `OpBitCastArrayQCOM`, `OpCompositeConstructCoopMatQCOM`, `OpCompositeExtractCoopMatQCOM`) to build `CoopMat<half, Subgroup, 64, 16, MatrixA>` directly from 8 subgroup-private `uint32` registers (`w_u32[0..7]`) on 64-wide Adreno subgroups without shared-memory staging of weights, using branchless `select(c0 < end, ...)` tail loads so the Adreno shader compiler unrolls the loop instead of spilling indexed arrays to scratch memory.
  - **Citations:** `trymirai/uzu/crates/uzu-engine/src/backends/vulkan/kernel/matmul/qcom.slang:16-195`.

### 1.3 FlashAttention-4 Lazy Rescaling, `u8` Probability `igemm`, Rotated INT8 KV, and Sparse Indexer
- **[Platform-Specific: apple-silicon-metal] Rotated INT8 QKV + FlashAttention-4 Lazy Rescale + `u8` Probability Matrix:**
  - `AttentionPrepareKernel` rotates Q, K, and V with Hadamard + random sign bits (`ROTATION_SIGN_BITS`) and symmetrically quantizes rows to `int8_t` (`INT8_MAX = 127.0f`, per-head BF16 scale via `simd_max`).
  - `KVLayout::MxuTiled` (`kv_layout.h`) swizzles K and V codes directly into NAX MMA register-fragment layouts (`lane_row(lane) = ((lane >> 4) << 2) | (((lane >> 2) & 1) << 1) | ((lane >> 1) & 1)`, `lane_group(lane) = (((lane >> 3) & 1) << 1) | (lane & 1)`), storing K as `[block][head][key_block][fragment][channel_group][key][channel]` and V in paired-key panels so `uint4` 128-bit vector loads feed `igemm16x16x16` without transpose shuffles.
  - `AttentionMatrixSoftmax` (`matrix_mxu.h`) implements **FlashAttention-4 lazy rescaling** in base-2 log space with `RESCALE_THRESHOLD = 8.0f` ($2^8 = 256\times$): `running_max` and `output` accumulators are rescaled by `fast::exp2(running_max - next_max)` **only** when `step_max > running_max + 8.0f`.
  - Attention probabilities $P$ are quantized in-register to unsigned 8-bit `uchar` (`p_code = rint(255 * exp2(scores - block_max))`, `PROBABILITY_CODE_MAX = 255.0f`) so **`P @ V` also executes on integer `igemm16x16x16`** (accumulating `value_bias` for unsigned V offset). At epilogue (`rotated_output.h`), the kernel folds attention sink `exp2(sink * log2(e) - row_max)` into a single reciprocal divide, applies in-register `hadamard::simdgroup_transform` + `rotation_sign(channel)` to unrotate V, and applies optional sigmoid output gating.
  - **Citations:** `trymirai/uzu/crates/uzu-engine/src/backends/metal/kernel/attention/int8_quantization.h:6-22`; `trymirai/uzu/crates/uzu-engine/src/backends/metal/kernel/attention/kv_layout.h:8-98`; `trymirai/uzu/crates/uzu-engine/src/backends/metal/kernel/attention/matrix_mxu.h:50-185`; `trymirai/uzu/crates/uzu-engine/src/backends/metal/kernel/attention/rotated_output.h:10-49`.

- **[Common] Fused Sparse-Attention `Indexer` with Short-Prefix Bypass (`indexer.rs` + `block_score.metal`):**
  - `Attention` fuses `Indexer` Q/K projections directly onto `qkvg_projection` (`projection_dim = qkvg_head_count * head_dim + (idx_heads + 1) * idx_head_dim`).
  - When `(prefix + suffix) / compression_ratio <= block_budget` (`requires_block_ranking == false`), `Indexer::encode` skips quantizing/normalizing all `skipped_query_bytes` of indexer query heads (`query_heads = 0`) and only updates `IndexerCache` (`unpooled_keys` $\to$ compressed INT8 `block_codes` + BF16 `block_scales`).
  - When active, `AttentionBlockScore` scores candidate key blocks via INT8 `fragment_mma` across heads using **rectified dot-product pooling** `head_sum = fma(scale, max(float(dot), 0.0f), head_sum)` (`factor * relu(dot)`), followed by `RadixTopKSmall` (`MAX_K`) block selection.
  - **Citations:** `trymirai/uzu/crates/uzu-engine/src/encodable_block/mixer/attention/mod.rs:95-120`; `trymirai/uzu/crates/uzu-engine/src/encodable_block/mixer/attention/indexer.rs:93-200`; `trymirai/uzu/crates/uzu-engine/src/backends/metal/kernel/attention/block_score.metal:16-148`.

### 1.4 Mirai Quantization Formats (`lalamo/compressed/` + `uzu` Trellis & MoE Kernels)
- **[Common] Procedural Codebook-Free QTIP Gaussian Trellis (`QtipGaussianSpec` / `MiraiS`):**
  - Instead of storing a lookup table in shared memory, `states_to_levels(states)` synthesizes 4 signed `int8` Gaussian-distributed levels directly from each 16-bit trellis state (`STATE_BITS = 16`, `tape = 2` LSB-first reversed per row) using a 4-op Murmur3-style avalanche + bit-pair popcount + dither:
    ```python
    hashes = states * uint32(3486300223) + uint32(1481329315)
    hashes ^= hashes >> 16; hashes *= uint32(0x85EBCA6B); hashes ^= hashes >> 16
    pairs = (hashes & 0x33333333) + ((hashes >> 2) & 0x33333333)
    pairs = (pairs & 0x0F0F0F0F) + ((pairs >> 4) & 0x0F0F0F0F)
    dither = (3 * (hashes & 0x0F0F0F0F)) & 0x0F0F0F0F
    levels_i8x4 = bitcast_int8(((pairs << 3) + dither + 0x4A4A4A4A) ^ 0x80808080)
    ```
    Decoded weight: $W_{r, c} = s_r \cdot (\text{codebook.scale} \cdot \text{level}_{r, c} + \text{offsets}[c \bmod 4])$.
  - Supports `(vector_width=2, transition_bits={4,6,8}, restart=0)` (`2–4 bpw`), `(4, 8, 0)` (`2 bpw`), and `(4, {6,7,8}, {64,128})` (`1.5–2 bpw` with 16B-aligned block restarts).
  - **Variable-Bitrate Per-Expert MoE (`MiraiS` / `QtipGaussianExpertsSpec`):** Each expert $e$ in an MoE layer has its **own** `transition_bits[e]` $\in [3, 10]$ (`1.5 bpw` to `5.0 bpw` at `vector_width = 2`) packed into one concatenated `codes` buffer indexed by `(byte_offset, transition_bits)` in `zero_points`, while sharing one `KroneckerSpec(Input)` sign vector and `TrellisCodebook` so the input vector is rotated **once** before expert dispatch.
  - **Citations:** `trymirai/lalamo/lalamo/compressed/qtip_gaussian.py:30-165`; `trymirai/uzu/crates/uzu-engine/src/encodable_block/mlp/moe.rs:193-250`.

- **[Platform-Specific: apple-silicon-metal] Zero-Instruction BF16 Bit-OR Dequantization & Constant-Bit-Offset Reverse-Tape Cursor (`moe_trellis.h`):**
  - Biased trellis levels (`0..111`) shifted by `+128.0f` (`TRELLIS_MXU_LEVEL_OFFSET = 128.0f`) land in $[128, 239]$, where BF16 (`0x4300 = 128.0`) has exponent $2^7$ and 7-bit mantissa unit spacing `1.0`. `TrellisSlice::levels` converts **8 bytes into `BF16x8` in two integer ops**:
    ```cpp
    as_type<BF16x8>((uint4(low, low >> 8, high, high >> 8) & 0x00FF00FFu) | 0x43004300u)
    ```
    and subtracts the shift once per row via `dot(bias - level_offset, float4(column_sums[input_row]))`. (FP16 path uses `(even_odd | 0x64006400u) - 1024.0h`.)
  - Because `tape = 2` reverses bit order per row, stepping 16 columns (8 states = $8T$ bits = $T$ bytes) decrements `byte` by $T$, keeping `bit_off` invariant across group steps when $T \equiv 0 \pmod 4$.
  - `MoeMega` (`moe_mega.metal`) runs persistent work-stealing MoE for `batch <= 32` across 64-byte-aligned device atomics (`BatchSync`, `sizeof == 512`), sharing `H32` input Hadamard signs (`key = 42`) between the BF16 router and `MiraiM` 4-bit experts so one RHT feeds both.
  - **Citations:** `trymirai/uzu/crates/uzu-engine/src/backends/metal/kernel/moe/moe_trellis.h:9-215`; `trymirai/uzu/crates/uzu-engine/src/backends/metal/kernel/moe/moe_mega.metal:1-215`; `trymirai/uzu/crates/uzu-engine/src/encodable_block/mlp/moe.rs:64-112`; `trymirai/lalamo/lalamo/compressed/hybrid.py:48-51`.

- **[Common] Additional Mirai Compression Codecs in `lalamo`:**
  - **`I3S4` (`3.0625 bpw`):** Odd 3-bit levels $2 u_3 - 7 \in \{-7, -5, -3, -1, +1, +3, +5, +7\}$ (`3*cols/8` bytes) × 4-bit 16-entry FP16 `ladder` index per 64 columns × per-row scale (`trymirai/lalamo/lalamo/compressed/i3_s4.py:27-98`).
  - **`D4S4` / `LatticeMatrix` (`2.0625 bpw`):** 8-bit index into a `256 × 4` `int8` $D_4$ checkerboard root-lattice codebook (`4` weights/byte) × 4-bit 16-entry FP16 `ladder` per 64 columns × per-row scale (`trymirai/lalamo/lalamo/compressed/lattice.py:26-125`).
  - **`KroneckerProcessor` (`incoherence.py`):** Factors arbitrary non-power-of-two channel widths $C = 2^k \cdot m$ (`width = C & -C`, `order = C // width`) into normalized radix-2 Hadamard $H_{2^k}$ + small dense orthogonal $Q_{m \times m}$ (`kron(H, Q)` without materializing the $C \times C$ matrix) (`trymirai/lalamo/lalamo/compressed/incoherence.py:224-305`).
  - **`MicrofloatSpec` (`MXFP4` & `NVFP4`) & `LloydMaxSpec` (+ `yaqa`):** Supports E2M1 `{0, 0.5, 1, 1.5, 2, 3, 4, 6}` with E8M0 (`MXFP4`) or E4M3 + tensor `global_scale = matrix_absmax / (448 * 6)` (`NVFP4`), plus Hessian/preconditioner-aware `yaqa` rounding (`trymirai/lalamo/lalamo/compressed/microfloat.py:44-112`; `trymirai/lalamo/lalamo/compressed/lloyd_max.py:38-115`).

### 1.5 Speculative Stack (`DFlash` $\to$ `Weaver` $\to$ `ConfidenceHead`), `DeltaNet` Tree Verify, Residuals, PLE, Disk N-Grams & Sampling
- **[Common] Stacked `DFlash` $\to$ `Weaver` $\to$ `ConfidenceHead` + Single-Walk Grammar `Trie`:**
  - **`DFlash` (`dflash.rs`):** Parallel block drafter (`[target_output_token, mask_token_id, ...]`) conditioned on concatenated multi-layer target features projected into all draft layers' KV caches via `state_kv_projection`. Silently **skips** feature gather/projection/KV-write during prefill whenever `context_length + attention_window <= prefill_end` (`attention_state.skip(num_tokens)`).
  - **`Weaver` (`weaver.rs`, `weaver_layer.rs`):** Secondary multi-round tree-expansion drafter seeded by `[target_hidden[0], dflash_draft_hidden[1..depth]]`; runs `ancestor_attention` attending jointly over `prefix_kv` and each candidate node's tree-ancestor `node_kv` in `packed_tree`, fusing frontier selection (`expand_select` with 1024 threads) when `expand_per_round <= 4`.
  - **`ConfidenceHead` (`confidence_head/head.rs`):** Learned on-GPU tree verifier/pruner (`pools` $\to$ `nodes` $\to$ `edges` $\to$ `tree_attention`) scoring draft tree branches before target verification.
  - **`trie::fill_bitmasks` (`trie.rs`):** Computes vocabulary grammar bitmasks over a speculative token tree in one linear DFS pass using `grammar.rollback(last_token_height - height + 1)` on branch ascent and **O(1) dead-subtree skipping** (`dead_until = node.trie_end as usize + 1`) whenever a node rejects.
  - **Citations:** `trymirai/uzu/crates/uzu-engine/src/encodable_block/dflash.rs:270-480`; `trymirai/uzu/crates/uzu-engine/src/encodable_block/weaver.rs:42-95,344-525`; `trymirai/uzu/crates/uzu-engine/src/encodable_block/weaver_layer.rs:165-235`; `trymirai/uzu/crates/uzu-engine/src/encodable_block/confidence_head/head.rs:38-245`; `trymirai/uzu/crates/uzu-engine/src/trie.rs:15-105`.

- **[Platform-Specific: apple-silicon-metal] Fused Gated DeltaNet Speculative Tree Verification (`gdn/tree_verify/tree_verify.metal`):**
  - Verifies an 8- or 16-node speculative token tree (`TOKENS` $\in \{8, 16\}$, `HEAD_K_DIM = HEAD_V_DIM = 128`, `SIMDGROUPS = 17` = 1 control/Gram-inversion SG + 16 value SGs) through Gated DeltaNet causal short-conv + recurrent state in **one kernel**.
  - `ConvAncestors` resolves each tree node's `CONV_STATE_TAPS` parent history in registers via **SIMD shuffle pointer chasing** (`simd_shuffle(parent, ushort(max(row, 0)))`), mapping negative indices `-1, -2, -3` to committed `base_state` taps, and pads threadgroup tiles (`QK_STRIDE = 136`, `OUT_STRIDE = 129`) to eliminate bank conflicts.
  - **Citations:** `trymirai/uzu/crates/uzu-engine/src/backends/metal/kernel/gdn/tree_verify/tree_verify.metal:20-215`.

- **[Common] Block Attention Residuals, PLE Epsilon Absorption, Speculative-Deduplicated Disk N-Gram Tables & Sort-Free Sampling:**
  - **`AttnResRead` & `AttnResMessageGate` (`attention_residual.metal`):** Folds per-source RMSNorm scale $\text{rsqrt}(\frac{1}{D}\sum x^2 + \epsilon)$ directly into softmax cross-layer weights `query_weights[s] *= scales[s] / total` so the mix pass reads raw BF16 residual streams once without normalized scratch buffers; pairs with rank-$r$ `tanh` forget/gain gates `(1 - tanh(forget)) * input + tanh(gain) * message`.
  - **`PerLayerEmbedding` (`per_layer_embedding.rs`):** Absorbs `model_projection_scale` ($s$) into `projection_norm` via `adjusted.epsilon /= s * s` ($\text{RMSNorm}(s x, \epsilon) = \text{RMSNorm}(x, \epsilon / s^2)$), saving a full `[batch, num_layers, ple_dim]` scale pass.
  - **`EmbeddingTableDisk` (`embedding_table_disk.rs` + `ngram_injection.rs`):** Keeps giant multi-head N-gram hash tables on disk; `start_lookup(query, ahead)` deduplicates `(file_ptr, byte_offset)` across all layers and **reuses in-flight speculative `ahead: Option<PendingLookup>` reads** so already-prefetched n-gram rows are never re-read.
  - **`UnifiedSampling` (`unified_sampling.metal`):** Sort-free O(1)-shared-memory Gumbel-max iterative rejection sampler (`MAX_ITERS = 64`) supporting simultaneous `bitmask + temperature + top_k + top_p + min_p` via stateless re-seeded `PhiloxState`.
  - **Citations:** `trymirai/uzu/crates/uzu-engine/src/backends/metal/kernel/attention_residual/attention_residual.metal:14-126`; `trymirai/uzu/crates/uzu-engine/src/encodable_block/per_layer_embedding.rs:64-142`; `trymirai/uzu/crates/uzu-engine/src/encodable_block/embedding_table_disk.rs:95-177`; `trymirai/uzu/crates/uzu-engine/src/encodable_block/stream_op/ngram_injection.rs:39-165`; `trymirai/uzu/crates/uzu-engine/src/backends/metal/kernel/sampling/unified_sampling.metal:17-180`.

---

## 2. `jesdga95/basalt` & `aesoteric-labs/basalt`

### 2.1 Repository Divergence Snapshot (`jesdga95` vs `aesoteric-labs`)
- **[Platform-Specific: cuda-nvidia] Datacenter Hopper/Blackwell (`sm_90a`/`sm_100a`) & Tenant Prefix Isolation vs Consumer Blackwell (`sm_120`/`sm_121`) Bleeding-Edge Decode:**
  - `jesdga95/basalt` (`804` `src/` files, `310` `include/` files) compiles exclusively for consumer/workstation Blackwell `BASALT_CUDA_CC` $\in \{120, 121\}$ (`sm_120a`/`sm_121a`) and adds `MappedTable` (pinned-host with VRAM fallback), `DFlash 2` async int8 top-$k$ vocab staging (`dflash2_vocab_map.hpp`), and `PhaseSampler` (`phase_sampler.hpp`).
  - `aesoteric-labs/basalt` (`795` `src/` files, `305` `include/` files) widens `cmake/target_arch.cmake` to `90;100;120;121` (`${BASALT_CUDA_CC}a-real`, enabling H200 `sm_90a` and B200 `sm_100a` builds), refactors `qwen4exp/serve/qfn_*`, and adds **multi-tenant prefix-cache isolation** via `scope` string matching on checkpoints and prefix merges in `conversation_cache.hpp`.
  - **Reality Check:** DeepSeek-V4.1 kernels in `aesoteric-labs/basalt` (`src/models/deepseek41/kernels/attn_index.cu`, `mqa_tc_helpers.cuh`) use `mma.sync.aligned.m16n8k16` and WMMA rather than Hopper `wgmma` or datacenter Blackwell `tcgen05`.
  - **Citations:** `aesoteric-labs/basalt/cmake/target_arch.cmake:5,24-34`; `jesdga95/basalt/cmake/target_arch.cmake:5,24-34`; `aesoteric-labs/basalt/include/basalt/core/conversation_cache.hpp:269,447-449,565-576`; `aesoteric-labs/basalt/src/models/deepseek41/kernels/attn_index.cu:439`; `aesoteric-labs/basalt/src/models/deepseek41/kernels/mqa_tc_helpers.cuh:45`.

### 2.2 `PooledKv` Cell-Strided Granules, `add_fixed`, `set_unmapped`, and Swap Preemption
- **[Common] Cell-Strided Heterogeneous KV Packing (`PooledKv`):**
  - `PooledKv::add_cells` rounds every per-layer cache slice's bytes-per-position up to a **16-byte boundary**, sums them into a single session `stride`, and assigns each layer an offset `at[i]` inside the cell so layer $i$ at token position $p$ resides at `base + at[i] + p * stride`. Heterogeneous layers (full GQA, SWA rings capped at ring capacity, K8V5, NVFP4, FP16, and MTP draft KV pairs) share one linear position-strided VMM backing range.
  - `add_fixed(bytes)` allocates a non-growing `ElasticArray` (`0` per-cell bytes, full fixed bytes counted while active) for recurrent/SSM/conv states (`gemma4`, dense sessions).
  - `set_unmapped(bytes)` attributes non-pool GPU memory owned by an active slot (such as CUDA window graphs) against the shared VRAM pool budget on first `back()`, returning that allowance only when `trim()` drops backed positions to `0`.
  - **Citations:** `jesdga95/basalt/include/basalt/core/pooled_kv.hpp:30-63`; `jesdga95/basalt/src/core/pooled_kv.cpp:39-109`; `jesdga95/basalt/src/dense/session.cpp:113-127,206`; `aesoteric-labs/basalt/src/models/gemma4/session.cpp:246`.

- **[Common] `BYIELD` Chunked-Prefill Yielding & Newest-First Swap Preemption:**
  - **Reality Check on `BYIELD`:** `BYIELD` is a `serve` command/scheduler primitive (`commands.cpp:235`), **not** a CUDA PTX instruction. Long prompt reads execute on canonical `kGridChunk = 4096` boundaries and yield between chunks while keeping partial KV in their slot so active decode slots maintain low ITL.
  - **Swap Preemption (`session_engine.cpp`):** `preempt_for` triggers only when a request's needed positions exceed the longest running conversation, evicting **newest-first** (`swap_out` copies backed KV cells + recurrent `running_state` bytes to host RAM and calls `trim(0)` to release physical VRAM granules) and resuming swapped slots **oldest-first**.
  - **Citations:** `aesoteric-labs/basalt/src/program/serve/commands.cpp:235`; `aesoteric-labs/basalt/src/program/serve/session_engine.cpp:1795-1865,1900-1901,2361-2369`; `jesdga95/basalt/src/models/deepseek41/prefill_plan.hpp:17`; `aesoteric-labs/basalt/docs/architecture/continuous.md:51-61,135-138,153`.

### 2.3 `K8V5`, `KvInt8`, NVFP4 (`sm_120`), `STQ-Trellis`, Row-Invariance, and Multi-Tier MoE
- **[Platform-Specific: cuda-nvidia] `K8V5` Rotated Asymmetric KV & `KvInt8` Polymorphic Descriptor:**
  - **`K8V5` (`kv_k8v5.cuh`):** Applies a normalized 256-pt Hadamard rotation to K and V (one CUDA warp per 32-element block, 1 element/lane), then packs:
    - **K (`34 B` / 32 vals = `block_q8_0`):** FP16 `d = fp16(amax / 127)` + 32 signed `int8` codes `round(x / d)`.
    - **V (`24 B` / 32 vals = `block_q5_1`):** FP16 `d = fp16((max - min) / 31)`, FP16 `m = fp16(min)`, `qh[4]` (bit $e$ of 32-bit word stores the 5th bit of element $e$), and `qs[16]` (low nibble for $e < 16$, high nibble for $e \ge 16$); decoded via `fp16(d) * code + fp16(m)`.
  - **`KvInt8` (`gqa_attn.hpp`):** Tagged union descriptor (`cs` cell byte stride) addressing INT8+FP16 scales, NVFP4 (`128 B` E2M1 codes + `16 B` E4M3 scales per 256 values = 1 scale per 16 values), or `K8V5` (`k8v5 = true`, null external scales).
  - **Citations:** `aesoteric-labs/basalt/include/basalt/kernels/kv_k8v5.cuh:1-113`; `aesoteric-labs/basalt/include/basalt/kernels/gqa_attn.hpp:35-48`.

- **[Platform-Specific: cuda-nvidia] Blackwell NVFP4 Tensor Cores, Conditional Bitwise Row-Invariance, and `STQ` / Tiered MoE:**
  - **NVFP4 Prefill & Grouped-Expert Tiles:** `fp4_dense.cu` uses Blackwell `mma` `m16n8k64` with `e2m1` operands, `ue4m3` block scales, `scale_vec::4X`, 64-byte-aligned `TmaDesc` (`sizeof == sizeof(CUtensorMap) == 128`), and hardware `cvt.rn.f16x2.e2m1x2` (`fp4_cvt.cuh`, `sm_120` 99 KiB shared-memory budget).
  - **Bitwise Row-Invariance (`expert_tile.cuh` + `continuous.md`):** `expert_tile.cuh` tiles `ROWS` ($\equiv 0 \pmod{16}$) × `TT` ($\equiv 0 \pmod 8$) with $K$ streamed in fixed chunks of `128` so **FP32 MMA reduction order along $K$ is invariant to `TT` and batch size**. Combined with canonical `kGridChunk = 4096` prompt grids, outputs are bitwise batch-invariant *except* when MoE experts dynamically split across GPU VRAM and CPU RAM (`continuous.md:51-60`).
  - **`STQ-Trellis` (`exl3_kernels.cu`) & Multi-GPU / System-RAM MoE (`prefill_ffn.cpp`, `glm5next/forward.cpp`):** `STQ` implements variable-rate EXL3/PAIR1 trellis quantization (`pair_step_end(n, t) = ((t + 1) * n) >> 4`, fused grouped kernel for `<= kStqFusedRows = 24` rows to avoid a 70 MiB FP16 buffer, chunked at `kStqChunkRows = 2048` above). DeepSeek-V4.1 / GLM5 MoE stages cold experts from VRAM, pinned RAM, or file, delegates `<= kCpuRows = 8` row RAM experts to host CPU threads, and routes peer consumer-GPU MoE results through **host-pinned bounce buffers** when P2P BAR1 peer access is disabled on consumer GeForce cards, plus `MappedTable` (`mapped_table.hpp`) for zero-copy pinned tables with automatic VRAM fallback.
  - **Citations:** `jesdga95/basalt/src/prefill/fp4_dense.cu:115-133`; `jesdga95/basalt/src/kernels/cuda/expert_tile.cuh:4-19,42-54,67-77,315-322`; `jesdga95/basalt/src/kernels/cuda/fp4_cvt.cuh:7-16`; `aesoteric-labs/basalt/src/kernels/cuda/exl3_kernels.cu:85-92,427`; `aesoteric-labs/basalt/src/models/deepseek41/prefill_ffn.cpp:1-8,50-53,621`; `jesdga95/basalt/src/models/glm5next/forward.cpp:1422-1436`; `jesdga95/basalt/include/basalt/core/mapped_table.hpp:16-58`.

- **[Common] Drafter Zoo (`MTP`, `DFlash 2`, `DFly2`, `DSpark`) & `PhaseSampler`:**
  - Supports tree-window verification (`pos + depth[t] + rope_delta` RoPE offsets + accepted-path compaction in `dense/session.cpp`), `DFlash 2` async 128-aligned int8 top-$k$ context/vocab maps (`dflash2_vocab_map.hpp`), `DFly2` absorb/expand/gather/gate-add kernels (`hy4flash/dfly_kernels.hpp`), `DSpark` Markov draft-head selection with deterministic lowest-index tie-break (`inkling2/dspark_kernels.hpp`), and per-reply `PhaseSampler` switching from thinking temperature to answer temperature upon matching a 1–4 token closing sequence (`phase_sampler.hpp`).
  - **Citations:** `aesoteric-labs/basalt/src/dense/session.cpp:296-322,590-600,655-656,691-696`; `jesdga95/basalt/include/basalt/models/qwen4exp/decode/dflash2_vocab_map.hpp:18-20,44-59,89-120`; `jesdga95/basalt/include/basalt/models/qwen4exp/decode/phase_sampler.hpp:15-54`; `jesdga95/basalt/include/basalt/models/hy4flash/dfly_kernels.hpp:1-32`; `jesdga95/basalt/include/basalt/models/inkling2/dspark_kernels.hpp:48-68,103-121,147-177`.

---

## 3. `Niko1221/Strata` & `RustingStudio/RustingStrata`

> **Lineage Note:** `Niko1221/Strata` (C++/CUDA/HIP/SYCL/Metal) and `RustingStudio/RustingStrata` (78-file pure-Rust + NVRTC CUDA + 85 GLSL Vulkan compute shaders, zero C++/ggml) are **completely separate codebases** tackling consumer >VRAM MoE and quantized long-context KV with distinct designs.

### 3.1 `Niko1221/Strata` (C++ Engine)
- **[Platform-Specific: cuda-nvidia] Orthonormal 256-pt FWHT `q4_0` & Asymmetric `--kv k8v4` (`kv_q4.cu`):**
  - One CUDA warp processes one 256-dim head row (8 values/lane): 5 low-bit butterfly stages via `__shfl_xor_sync` + 3 high-bit register stages scaled by $1/16$ ($H_{256}^T = H_{256}$, preserving $\langle Hq, Hk \rangle = \langle q, k \rangle$).
  - Quantizes 32-element groups to `18 B` (`fp16` signed scale $d = \text{signed\_amax} / -8$ with deterministic equal-magnitude tie-break + `16 B` nibbles packing `t` in low nibble and `t + 16` in high nibble via `clamp(trunc(x / d + 8.5), 0, 15)`), shrinking a 256-dim head cell to `144 B` (`1,056 B` $\to$ `288 B` across 2 KV heads). `--kv k8v4` keeps unrotated/INT8 K for long-context retrieval fidelity while applying 256-pt FWHT Q4 to V (saving 23% vs INT8 KV) and unrotating attention output.
  - **Citations:** `Niko1221/Strata/engine/include/strata/kernels/kv_q4.hpp:1-44`; `Niko1221/Strata/engine/src/kernels/cuda/kv_q4.cu:20-145`; `Niko1221/Strata/docs/DETAILS.md:251-254`.

- **[Platform-Specific: cuda-nvidia] `--kv-streaming` GPU-Managed CLOCK Page Cache (`kv_stream.hpp`, `kv_stream.cu`):**
  - **Reality Check:** Rather than splitting attention across GPU and CPU softmax, Strata keeps authoritative per-layer KV in pinned, device-mapped host RAM (`~13.7 KB/token`) and manages a VRAM cache of `n_slots` ($\ge 1024$) 4-cell pages (`4,224 B`/page in INT8 mode) **entirely on the GPU** inside CUDA-graph-capturable launches!
  - `resolve<<<1, 1024>>>` skips duplicate ascending page IDs, refreshes epoch + reference bit on hits, atomically claims misses (`-1 -> -2`), sweeps up to `3 * n_slots` with a second-chance CLOCK hand (protecting current-call pages) to pick victims, updates `page_table` and 16-int control telemetry, and launches `copy<<<96, 128>>>` to pull missed pages over PCIe using 16-byte `uint4` loads. MTP drafters bypass CLOCK via a static `block % n_slots` ring.
  - **Citations:** `Niko1221/Strata/engine/include/strata/kernels/kv_stream.hpp:1-105`; `Niko1221/Strata/engine/src/kernels/cuda/kv_stream.cu:89-166,202-230,268-355`.

- **[Platform-Specific: cuda-nvidia] [Platform-Specific: amd-rocm-hip] Live Expert$\leftrightarrow$KV VMM Page Lending (`--kv-grow`, `STRATA_HIP_VMM`), Stage Lend Reservation, and Zero-Copy `STRATA_EXCHANGE_ROTATE`:**
  - **`--kv-grow` (`generate.cpp`, `q4_elastic.cu`, `vmm.cpp`):** Grows KV in `8,192`-cell steps (`STRATA_KV_GROW_STEP`) down to an expert-cache floor of `128` slots (or $\max(128, \text{initial}/4)$ for Q4S; `STRATA_KV_GROW_FLOOR`). Before unmapping a releasable expert slot's VMM chunks (`cuMemUnmap` $\to$ spare handle list $\to$ `cuMemMap` into KV), if that physical slot holds a hot expert, Strata **D2D-copies the hot expert into a colder resident expert's retained slot** so hot-tier hit rate is preserved!
  - **`STRATA_HIP_VMM` (`vmm.cpp:155-269`):** Wraps ROCm 6+ `hipMemCreate`/`hipMemMap`/`hipMemSetAccess`, explicitly clamping chunk granularity to $\ge 2\text{ MiB}$ even when RDNA4 `gfx1201` reports `4 KiB` minimum granularity to avoid page-table thrashing.
  - **`STRATA_SPLIT_LEND_RESERVE` (`expert_source.cpp:4145-4340`):** Reserves `100%` (or `1–99%`) of multi-GPU layer-split prompt stage-lend RAM slots before filling cold RAM expert complements so borrowed prompt staging never evicts hot experts back to SSD.
  - **`STRATA_EXCHANGE_ROTATE` (`expert_source.cpp:4885-4945,5190-5250`, `exchange_storage.hpp`):** Eliminates bounce-buffer `memcpy` on expert cache replacement by **rotating integer slot ownership IDs** between pre-pinned/device-mapped spare slots and evicted resident slots (`commit_copies()` becomes a zero-copy metadata swap).
  - **Citations:** `Niko1221/Strata/engine/src/program/generate.cpp:12545-12745`; `Niko1221/Strata/engine/src/q4lite/q4_elastic.cu:315-420,577-715`; `Niko1221/Strata/engine/src/core/vmm.cpp:155-269`; `Niko1221/Strata/engine/src/core/expert_source.cpp:4145-4340,4885-4945,5190-5250`; `Niko1221/Strata/engine/include/strata/core/exchange_storage.hpp:14-20,76-153`.

- **[Platform-Specific: mobile-npu-arm-cpu] [Platform-Specific: vulkan-intel-xpu-webgpu] Multi-Tier SYCL/CPU `S1.25` BMI2 `PDEP` Experts & Unbuffered `--ple-io direct` SSD Tables:**
  - **`hy4s_cpuexp.cpp` & `sy_graph.h`:** Implements 4-tier MoE (`VRAM -> Peer GPU -> CPU RAM AVX-512 VBMI/VNNI or AVX2 -> SSD`); `hy4s_cpuexp.cpp` runs ultra-low-bit `S1.25` (1.25-bit) cold experts on CPU using **BMI2 `PDEP` + AVX2 `PSHUFB` nibble LUTs** across `4 rows × up to 16 tokens` with exact integer accumulation and deterministic float reduction order.
  - **`DirectFile` (`direct_file.cpp`):** Implements unbuffered per-layer embedding SSD reads via `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS` (Windows), `O_DIRECT` + pooled `pread` workers (Linux), and `F_NOCACHE` (macOS), benchmarking throughput at startup and warning below `15K rows/s`.
  - **Citations:** `Niko1221/Strata/engine/src/hy4flash/sycl/hy4s_cpuexp.cpp:1-15,77-140`; `Niko1221/Strata/engine/src/hy4flash/sycl/sy_graph.h:1-12,100-140`; `Niko1221/Strata/engine/src/platform/direct_file.cpp:182-211,301-323,347-373`.

### 3.2 `RustingStudio/RustingStrata` (Pure-Rust CUDA + Vulkan Engine)
- **[Common] [Platform-Specific: vulkan-intel-xpu-webgpu] [Platform-Specific: cuda-nvidia] Three-Way Hybrid MoE (`VRAM` + `--host-share` PCIe + Lock-Free `mb_wait.glsl` CPU Worker):**
  - Budgets VRAM expert slots by size class, seeded and adaptively updated via exponentially decayed routing counts normalized to $(n_{\text{used}} \times 8)/(1 - \text{KEEP})$.
  - **Slot `-1` (CPU Worker) + GPU `mb_wait.glsl` Spin-Handshake:** GPU writes missed expert IDs, weights, and activations into a host-mapped mailbox; CPU worker threads compute cold experts while the GPU executes hot VRAM experts. Instead of splitting Vulkan/CUDA command buffers, `mb_wait.glsl` acquire-spins on mailbox `DONE` (word 16) up to `SPINS = 1u << 19` (`524,288` iterations) and CAS-es verdict word 8—gracefully bailing out to host wait + re-dispatch if exceeded so slow CPU steps never trigger OS TDR/GPU resets!
  - **Slot `-2` (`--host-share` Zero-Copy PCIe GPU Experts, `host_share.rs`):** Concurrently lets the GPU read a subset of cold experts directly from pinned host-mapped GGUF arenas over PCIe, capping launch grid at `HOST_BLOCKS = 8` CTAs to saturate PCIe read bandwidth while leaving remaining SMs free.
  - **Citations:** `RustingStudio/RustingStrata/src/expert_cache.rs:1-12,145-200,260-365,730-750`; `RustingStudio/RustingStrata/src/cpu_worker.rs:1-20,85-110,138-245`; `RustingStudio/RustingStrata/src/vulkan/shaders/mb_wait.glsl:1-28`; `RustingStudio/RustingStrata/src/gpu_model/host_share.rs:1-120`.

- **[Common] [Platform-Specific: cuda-nvidia] [Platform-Specific: vulkan-intel-xpu-webgpu] `kv_turbo.rs` Lloyd–Max Rotated KV, True GPU+CPU Split `host_attn.rs`, `PTQ1_0` Multi-Row GEMV, `spv_smem.rs`, and Adaptive MTP:**
  - **`kv_turbo.rs`:** Bi-signed 128-pt WHT $D(s_2) H_{128} D(s_1)$ (`seed = 42`, scale $1/\sqrt{128}$) + **2/3/4-bit Lloyd–Max centroid KV quantization** with reconstruction-corrected norm; Q is rotated online so attention stays in the rotated domain until output unrotation.
  - **`host_attn.rs` + `attn_merge.comp`:** Copies Q to mapped pinned memory, runs CPU attention over host-resident cold KV via stream callback concurrently with GPU hot-KV attention, and merges partial $(O, M, L)$ states in `attn_merge.comp` via exact log-sum-exp rescaling + optional fused sigmoid gate.
  - **`PTQ1_0` Ternary (`28 B` / 128 vals = `1.75 bpw`) & `gemv_rows_q` (`kernels.cu`):** Packs 5 trits/byte in `qs[24]` + 4 trits in `qh[2]` + FP16 scale at byte `26`; CUDA `gemv_rows_q<..., NR>` (`NR = 2` or `4` rows/warp) issues superblock loads across all `NR` rows *before* base-3 decode to hide DRAM latency on short MoE rows (`23.9 -> 25.0 tok/s` on RTX 3060).
  - **`spv_smem.rs`:** Pure-Rust SPIR-V static analyzer evaluating `OpSpecConstantOp` trees over compiled `.spv` binaries to compute exact `Workgroup` shared-memory byte usage per specialization tuple prior to pipeline creation.
  - **Gated DeltaNet (`kernels.cu`, `deltanet.comp`) & Adaptive MTP (`gpu_model.rs`):** Stores $d_k \times d_v$ DeltaNet state at $L = d_k / 16$ lanes/row ($16$ floats/lane, $R = 32/L$ rows/warp), using shared-memory chunking to cut CUDA register pressure from `119` to `48` regs/thread (`5 blocks/SM`) with strided rollback snapshots. `spec_step` tracks a 12-step sliding acceptance bitmask (`hits12`), dynamically throttling or pausing MTP draft depth on partially resident MoE when `hits12 < 11/12` (MTP) or `< 7/12` (EAGLE) because rejected draft tokens amplify CPU/PCIe cold-expert traffic.
  - **Citations:** `RustingStudio/RustingStrata/src/kv_turbo.rs:1-140`; `RustingStudio/RustingStrata/src/host_attn.rs:1-6,70-92`; `RustingStudio/RustingStrata/src/vulkan/shaders/attn_merge.comp:1-40`; `RustingStudio/RustingStrata/src/cuda/kernels.cu:275-300,1038-1075,1226-1228,4300-4410`; `RustingStudio/RustingStrata/src/cpu_moe.rs:919-945`; `RustingStudio/RustingStrata/src/vulkan/spv_smem.rs:1-120`; `RustingStudio/RustingStrata/src/vulkan/shaders/deltanet.comp:1-80`; `RustingStudio/RustingStrata/src/gpu_model.rs:614-630,4170-4255`.

---

## 4. `magnitudedev/magnitude` (`inference/`)

### 4.1 Placement Solver (`magnitude_cost_model::solve_placement`) vs `inference/solver` & Slack-Priced 3-Tier Prefetch
- **[Common] Architectural Split Between `magnitude-solver` and `magnitude_cost_model::solve_placement`:**
  - `inference/solver` (`magnitude-solver`) is a standalone exact finite-domain integer branch-and-bound library (`AND/OR` search over disjoint domain partitions with context caching) and is **not invoked by `inference/engine`**.
  - Instead, `inference/engine/src/planning.rs` constructs `PlacementInput` (per-device VRAM/compute profiles, measured multi-GPU `LinkCurve` tables, mandatory dense weights, `target_kv_budget_bytes` split as $\lceil B_{\text{KV}} / R \rceil$ across $R$ ranks, and MoE bank geometry) and calls `magnitude_cost_model::solve_placement`.
  - `solve_placement` rejects any topology where aligned mandatory weights + KV exceed available VRAM, prices Tier-0 VRAM elastic-bank MoE misses into effective decode/prefill step times, debits spare VRAM (`remaining_spare`) without double-counting when evaluating full-model overlap, and minimizes the workload-weighted normalized step-time objective:
    $$\text{score} = w_{\text{dec}} \frac{T_{\text{dec,eff}}}{T_{\text{dec,ref}}} + w_{\text{pre}} \frac{T_{\text{pre,eff}}}{T_{\text{pre,ref}}}$$
  - **Citations:** `magnitudedev/magnitude/inference/solver/README.md:3-5,100-126`; `magnitudedev/magnitude/inference/engine/src/planning.rs:2200-2272,2479-2551`; `magnitudedev/magnitude/inference/engine/cost-model/src/placement.rs:1639-1653,2522-2679,3110-3175,3790-3878,4108-4200`.

- **[Common] Slack-Priced 3-Tier (`NVMe Drive` $\leftrightarrow$ `Host RAM` $\leftrightarrow$ `VRAM Link`) Admission & Split-Band Staging Pool:**
  - `regime.rs` models step duration as $T = \max(T_{\text{compute}}, T_{\text{drive}}, T_{\text{link}}, T_{\text{cpu}}, T_{\text{mem}})$, explicitly pricing **shared host DDR memory-bus contention (`bytes / B_host`)** across simultaneous NVMe DMA (`Drive`) and PCIe H2D (`Link`) transfers.
  - For an expert of size $b$ bytes on path peak rate $P_{\text{peak}}$ (`t_bw = b / P_peak`) with non-binding idle compute overlap $I = \max(T - \text{path\_term}, 0)$, exposed net transfer stall is $w_{\text{net}} = \max(t_{\text{bw}} - I, 0)$, byte budget is $B_{\text{budget}} = \lfloor I / \text{sec\_per\_byte} \rfloor$, and speculative prefetch of an expert with activation probability $p$ and demand-miss stall $s_{\text{demand}}$ is admitted iff:
    $$p \cdot s_{\text{demand}} \ge w_{\text{net}} \iff p \ge \min\!\left(\frac{w_{\text{net}}}{s_{\text{demand}}}, 1\right)$$
  - `experts/watcher/prefetch.rs` consumes lookahead router hints `(layer, expert, rank, row)`, upgrades in-flight prefetches into demand waits on hit, schedules active bursts **earliest-next-visit first** (tie-broken by descending `p_next`), and allocates from `staging.rs` **top-down (highest record index first)** so lower indices `0..demand` (e.g., 24 draft records out of a 121-record pool) remain guaranteed free for demand/MTP draft bursts.
  - Direct NVMe scatter/gather I/O (`seismic/io/src/disk/`) lands directly into caller staging sinks without bounce copies via Linux `O_DIRECT` + `io_uring`, macOS `F_NOCACHE` (readahead disabled), and Windows overlapped `ReadFile` (chunked at `1 GiB` aligned to sector boundaries).
  - **Citations:** `magnitudedev/magnitude/inference/engine/cost-model/src/regime.rs:880-892,933-1006,1918-1920,1987`; `magnitudedev/magnitude/inference/engine/executor/src/experts/watcher/prefetch.rs:1-49,706-713,1308-1313,1839-1940,2287-2494`; `magnitudedev/magnitude/inference/engine/executor/src/experts/staging.rs:1-12,21-79,111-130`; `magnitudedev/magnitude/inference/seismic/io/src/disk/file.rs:50-56,146-149,210-212,278-282`; `magnitudedev/magnitude/inference/seismic/io/src/disk/platform.rs:156-202,535-547,586-594`.

### 4.2 Concurrent-Agent Shared Prefix Cache & Cost-Aware Victim Eviction
- **[Common] Expected-Saved-Prefill-Token Eviction & Hybrid/Recurrent Fork Safety (`prefix_cache.rs`):**
  - Stores resumable multi-agent states at exact input-path boundaries (`MIN_PREFIX_HIT = 64` tokens, `MIN_BRANCH_GAIN = 128` tokens, dynamically calibrated to $\lceil t_{\text{overhead}} \cdot \text{prefill\_tok/s} \rceil$).
  - Explicitly distinguishes **endpoint forks** vs **interior forks**: pure-KV transformer states allow interior truncation forks, whereas recurrent/GatedDeltaNet or drafter-coupled states restrict forks to exact endpoints where recurrent state snapshots exist (`prefix_cache.rs:127-140`).
  - Rather than pure LRU, victim selection evicts the unpinned entry minimizing **Laplace-smoothed expected saved prefill tokens**:
    $$\text{value}(e) = \text{saved\_tokens}(e) \times \frac{\text{hits}(e) + 1}{\text{lookups\_since\_retain}(e) + 2}$$
  - **Citations:** `magnitudedev/magnitude/inference/engine/scheduler/src/prefix_cache.rs:1-20,32-75,127-140,832-855,910-930`.

### 4.3 `Seismic` Multi-Backend Lowering, AMD Vulkan Direct Tile Landing, and Quarter-Rate-Free Affine `K8V4` History
- **[Common] [Platform-Specific: cuda-nvidia] [Platform-Specific: apple-silicon-metal] [Platform-Specific: vulkan-intel-xpu-webgpu] [Platform-Specific: mobile-npu-arm-cpu] `Seismic` Typed Kernel IR & 4-Target Compiler:**
  - `seismic/ir` defines a closed `Op` set with structured control-flow and portable subgroup/workgroup **cohort gates** (`portable/cohort.rs`) where stopped lanes still execute both barriers to satisfy Vulkan/Metal uniform control-flow invariants.
  - Lowers to: (1) **CUDA** (`PTX` $\to$ `CUBIN` with automatic max dynamic shared-memory reflection), (2) **Metal** (`MSL` + `metal.matrix.matmul_add` compiler-managed fragments), (3) **Vulkan** (`GLSL` $\to$ `SPIR-V 1.6` via `glslang` + SPIRV-Tools validation + 60s forward-progress-resetting bounded timeline waits in `device.rs` that exclude host-gate park time), and (4) **CPU** (`Cranelift` JIT functions taking explicit workgroup/participant/register scratch frames).
  - **Citations:** `magnitudedev/magnitude/inference/seismic/ir/src/kernel/ops.rs:506-565`; `magnitudedev/magnitude/inference/seismic/compiler/src/portable/cohort.rs:105-175`; `magnitudedev/magnitude/inference/seismic/backends/cuda/src/compile.rs:1-66`; `magnitudedev/magnitude/inference/seismic/backends/metal/src/compile.rs:1-52`; `magnitudedev/magnitude/inference/seismic/backends/vulkan/src/formation.rs:1-24,67-95`; `magnitudedev/magnitude/inference/seismic/backends/vulkan/src/device.rs:773-818`; `magnitudedev/magnitude/inference/seismic/backends/cpu/src/emit.rs:212-275`.

- **[Platform-Specific: vulkan-intel-xpu-webgpu] Direct Streaming Tile Landing & Shared-Memory Route Visibility (`land.glsl`, `streamed.glsl`):**
  - `land.glsl` lands streamed 16-row packed expert tiles directly to device memory **without** a `20 KiB` LDS staging window or inner barriers, preventing AMD Vulkan shader compiler `InlineExhaustive` instruction explosion while avoiding indirect `NumWorkgroups` dispatches.
  - `streamed.glsl` stages selected MoE routes through `shared` workgroup memory before resolve (working around Vulkan's memory model where plain device buffer stores are not visible across invocations in the same workgroup even after `barrier()`), and emits `(row, expert)` routing keys for the watcher's placement ranking.
  - **Citations:** `magnitudedev/magnitude/inference/engine/kernels/kernels/vulkan/lib/streaming/land.glsl:1-18,33-40,70-108`; `magnitudedev/magnitude/inference/engine/kernels/kernels/vulkan/lib/routed/streamed.glsl:1-12,29-55`.

- **[Common] Unrounded Fresh Suffix `attention_append`, Private-Row `delta_step`, and Quarter-Rate-Free Affine `K8/V4` History (`attention.seismic`, `delta_step.seismic`, `history.glsl`):**
  - **`attention.seismic`:** Traverses `vt` history-major with FMA so each history value row is read once in storage order; `attention_append` attends over resident compressed history spans first and then causally across fresh suffix rows `0..rows+1` **in full precision before history-codec quantization** so fresh prompt/draft tokens never suffer premature K8/V4 rounding on their first consumption.
  - **`delta_step.seismic`:** Keeps each Gated DeltaNet state row private in registers across all $M$ steps (`remembered = row · k`, `residual = (v - remembered) * beta`, `row[j] = fma(residual, k[j], row[j] * decay)`), writing successor state once after step $M$.
  - **`history.glsl`:** Packs affine K8 (`8-bit`) and V4 (`4-bit`) KV history with `f16 (scale, zero)` per `HISTORY_GROUP` (`x_hat = fma(code, scale, zero)`), using bit-manipulation float reconstruction to avoid hardware int-to-float (`I2F`) quarter-rate throughput bottlenecks on NVIDIA GPUs.
  - **Citations:** `magnitudedev/magnitude/inference/seismic-std/lib/kernels/attention.seismic:4-35,69-88`; `magnitudedev/magnitude/inference/seismic-std/lib/kernels/delta_step.seismic:1-30`; `magnitudedev/magnitude/inference/engine/kernels/kernels/vulkan/lib/attention/history.glsl:1-18,92-172`.

---

## 5. Cross-Engine Technique Matrix (Tip-of-`main` `HEAD`)

| Dimension | `trymirai/uzu` + `lalamo` | `jesdga95` & `aesoteric-labs/basalt` | `Niko1221/Strata` & `RustingStrata` | `magnitudedev/magnitude` |
|---|---|---|---|---|
| **KV Quantization & Rotation** | Hadamard-rotated symmetric INT8 Q/K/V (`KVLayout::MxuTiled`) + `u8` softmax `P` on `igemm16x16x16` + FA-4 lazy rescale (`8.0` $\log_2$) | `KvInt8` (INT8, NVFP4 E2M1/E4M3-g16, or 256-pt Hadamard `K8V5` = `q8_0` K + `q5_1` V) | **Strata:** 256-pt FWHT `q4_0` (`18 B`/32) & asymmetric `k8v4`. **RustingStrata:** `kv_turbo` 128-pt bi-signed WHT + 2/3/4-bit Lloyd–Max | Affine `K8/V4` (`scale, zero` per group, `I2F`-free bit decode); fresh suffix attended unquantized before history append |
| **KV Virtual Memory & Host Tiering** | Metal 4 `MTL4UpdateSparseBufferMappingOperation` + best-fit min-free-page `MTLHeap` | `PooledKv` 16B-aligned heterogeneous cell stride + `set_unmapped` + newest-first RAM swap preemption | **Strata:** GPU CLOCK `resolve<<<1,1024>>>` over pinned host KV + `--kv-grow` VMM expert$\to$KV lending. **RustingStrata:** GPU+CPU `host_attn` LSE merge | Multi-agent boundary `prefix_cache` with Laplace-smoothed `saved_tokens * (h+1)/(l+2)` eviction & recurrent fork guards |
| **Weight / MoE Quantization** | Procedural LCG/Murmur QTIP Gaussian Trellis (`MiraiS` variable `1.5–5.0 bpw`/expert, BF16 `\| 0x43004300u` decode), `I3S4`, `D4S4` lattice, `Kronecker(H,Q)` | Blackwell NVFP4 (`m16n8k64`, `scale_vec::4X`, row-invariant `K=128` tiles) + `STQ` EXL3/PAIR1 trellis (`kStqFusedRows=24`) | **Strata:** Q4S elastic + CPU `S1.25` (`PDEP`+`PSHUFB`). **RustingStrata:** GGUF/IQ + `PTQ1_0` (`28B`/128 ternary, 2–4 rows/warp `gemv_rows_q`) | GGUF / packed 16-row streaming tiles landed directly without LDS (`land.glsl` avoiding AMD inline bloat) |
| **>VRAM MoE Offload & Prefetch** | Unified-memory persistent work-stealing `MoeMega` (`BatchSync` 64B atomics); disk `EmbeddingTableDisk` with speculative read dedup | VRAM + pinned RAM + file staging; `<=8`-row CPU fallback; consumer multi-GPU host-pinned bounce; `MappedTable` | **Strata:** Zero-memcpy `STRATA_EXCHANGE_ROTATE` slot-ID swap + `--ple-io direct`. **RustingStrata:** VRAM + `HOST_BLOCKS=8` PCIe + `mb_wait.glsl` CPU worker | `solve_placement` (`LinkCurve` weighted step time) + slack-priced `p * s_demand >= max(t_bw - I, 0)` lookahead watcher + split-band staging |
| **Speculative & Hybrid SSM/GDN** | `DFlash` (prefill window skip) $\to$ `Weaver` $\to$ `ConfidenceHead`; single-kernel `gdn` `TreeVerify` (`simd_shuffle` conv ancestors); `Trie` O(1) dead-subtree | `MTP`, `DFlash 2` (async int8 vocab map), `DFly2`, `DSpark`, `PhaseSampler` thinking$\to$answer temp switch | **Strata:** Static-ring MTP KV. **RustingStrata:** 48-reg chunked `DeltaNet` w/ rollback snapshots + 12-step hit-rate adaptive MTP throttling | Target-feature `mtp.rs` drafter + private-register multi-step `delta_step.seismic` |

---

## Part III — CUDA (`TensorRT-Edge-LLM`, `FlashInfer`) & `TensorFold` Tip-of-`main` Survey

# Tip-of-`main` Source-Tree Blind-Spot Survey: `NVIDIA/TensorRT-Edge-LLM` & `ashhart/TensorFold`

**Scope:** Direct read-only source inspection of tip-of-`main` across:
1. **`NVIDIA/TensorRT-Edge-LLM`** (`e2ade51c` — `cpp/kernels/`, `kernelSrcs/`, `cpp/sampler/`, `cpp/plugins/`, `cpp/runtime/`, `cpp/multimodal/`, `cpp/tokenizer/`, `cpp/common/`, `tensorrt_edgellm/builder/`)
2. **`ashhart/TensorFold`** (`bc3a21ed7` — `zig/kernels/{cuda,hip,metal,vulkan,xpu,hexagon}/`, `zig/src/{core,cuda,metal,xpu}/`)

**Strict Deduplication Guarantee:** Every pattern below was cross-checked against `tensorrt-edge-llm-findings.md`, `tensorfold-findings.md`, and `cross-pollination-trt-edge.md`. All previously reported items (e.g., SM100/110 vs SM120 NVFP4 split, W2A16 `IQ2_XXS` 66B plane split, INT4 4-`lop3`, Skip-Softmax LUT/advisor, CuTe `SymInt` AOT, `PluginJitKernels`, `stepPlanner`, `boundedSwaKVPageManager`, `pleGatherPlugin`, `ddtreeKernels`, `O_DIRECT`/`io_uring`, `scale_pairs.zig`, `affine4`/`mxfp8` MTP, `TF_GLM_KV_LIVE_HALF`, `TF_GLM_INDEX_SHARE`, PDL `__restrict__` trap, Vulkan 128-dispatch batching, Xe2 SIMD16 `exp`, HIP `iu8` WMMA, 5-Gate overview) are **excluded**. Only **net-new, previously overlooked tip-of-`main` patterns** are cataloged here.

**Portability Taxonomy Tags:**
- **`[Common]`** — Hardware-agnostic algorithmic, mathematical, memory-lifecycle, or scheduling invariant transferable across runtimes.
- **`[Platform-Specific: cuda-nvidia]`** — NVIDIA PTX/SASS, warp shuffle, DSMEM cluster, `%globaltimer`, TMA, Tensor Core MMA, CUDA Graph, or TensorRT mechanics.
- **`[Platform-Specific: amd-rocm-hip]`** — AMD CDNA/RDNA wave32/wave64, LDS staging, and HIP kernel fusion patterns.
- **`[Platform-Specific: apple-silicon-metal]`** — Apple Metal 4 MPP `tensor_inline`, MSL build-time normalization, unified memory, and `IOSurface`/ANE mechanics.
- **`[Platform-Specific: vulkan-intel-xpu-webgpu]`** — Vulkan SPIR-V/GLSL SWAR compute, OpenCL/SYCL Xe2 subgroup kernels, and Level Zero USM host-staging lifecycles.
- **`[Platform-Specific: mobile-npu-arm-cpu]`** — Qualcomm Hexagon CDSP scalar/HVX register-blocking and strict IEEE binary32 ABI guards.

---

## Why Commit-Log & Receipt Scans Missed These Optimizations

1. **Squashed Initial / Mega-Release Drops (`TensorRT-Edge-LLM`):** Public GitHub history begins at `v0.4.0` (`4e97b81f`) and lands multi-hundred-file release squashes. Foundational workhorse implementations—such as fused QK-RMSNorm+RoPE+KV kernels, Top-K/Top-P GPU workspace pipelines, Mamba2 input-stash speculative replay, BPE linked-span priority queues, and CUDA Graph scope-filtering—were either present from day zero or buried inside release drops without standalone release-note callouts.
2. **Receipt-Bias Toward Recent Delta Experiments (`TensorFold`):** Phase 1 receipt/ledger scans captured optimizations that had standalone ABBA benchmark folders in `docs/receipts/`, systematically overlooking **foundational multi-backend kernel architectures** living directly in `zig/kernels/` and `zig/src/`—including lossless `ByteHinge` BF16 compression, CUDA-Graph-resident `ld.acquire.sys` host/SSD gates, `%globaltimer`-paced L2 bulk prefetching, Hopper/Blackwell DSMEM cluster radix selection, `x16_qreg` asymmetric MLA register spilling, procedural SHA-trellis `TFQ6` Vulkan shaders, Metal 4 `tensor_inline` paged KV views, and FSR victim-restoration (`giveBack`).

---

## Part I — `NVIDIA/TensorRT-Edge-LLM` Tip-of-`main` Blind Spots (13 Net-New Patterns)

### 1.1 Kernel Fusion, Quantized Lookup & Speculative Rollout Micro-Mechanics

#### [TRTE-01] Non-Power-of-Two Ghost-Lane QK-RMSNorm + Packed XOR-Shuffle RoPE + Reciprocal Halfway-Bin Guard
- **Tags:** `[Common]` (pre/post-RoPE norm ordering, padding-position clamp, FP8 reciprocal halfway-bin hazard) + `[Platform-Specific: cuda-nvidia]` (power-of-two ghost-lane butterfly, `uint32` `half2` XOR shuffle)
- **Source:** `cpp/kernels/posEncoding/applyRopeWriteKV.cu:75-104, 157-204, 233-259, 279-302, 304-350, 860-875`
- **Mechanism:**
  1. **Arbitrary Head-Dim Warp Butterfly (`:75-104`):** Rounds participating lanes per head up to the next power of two; "ghost lanes" beyond `headDim` contribute `0.0f` to the sum-of-squares while participating in `__shfl_xor_sync` butterflies so non-power-of-two head dimensions (e.g., partial/custom heads) normalize in registers without shared memory.
  2. **Zero-Reload Partner Exchange (`:157-204`):** Shares the computed head RMS statistic across the warp and exchanges the RoPE rotation partner slice directly in registers via 32-bit XOR shuffles packing two `fp16`/`bf16` values per word whenever full-rotation alignment permits, falling back to global reload only on incompatible partial-rotary layouts.
  3. **Exact Pre- vs Post-RoPE Norm Ordering (`:157-176` vs `:233-259`):** Separate fused paths implement `RMSNorm -> RoPE` vs `RoPE -> RMSNorm` (leaving channels `>= rotaryDim` unrotated) without splitting kernels, while clamping speculative/padded token positions (`:304-350, :860-875`) so padding rows never trigger OOB rotary/KV page writes.
  4. **FP8 Reciprocal Bin-Boundary Trap (`:279-302`):** Explicitly guards against fast-math approximate reciprocals (`rcp.approx`) when scaling K/V into E4M3 FP8 cache bins, because `x * approx_inv_scale` shifts exact halfway values into adjacent FP8 bins compared to `x / scale`.
- **Why It Matters:** Eliminates 3–4 memory-bound glue launches per layer while preventing silent accuracy drift on hybrid rotary-norm architectures and FP8 KV boundaries.

#### [TRTE-02] Single-Warp (`topK <= 32`) `LiLiCorr` Speculative Chain Walk with Endpoint Clamping
- **Tags:** `[Platform-Specific: cuda-nvidia]` (zero-SMEM single-warp shuffle scan) + `[Common]` (`T < 1e-3` greedy switch & `u <= 0.99999994f` CDF guard)
- **Source:** `cpp/kernels/speculative/lilicorrChainWalk.cu:35-108`
- **Mechanism:** Enforces `topK <= 32` (`:35-44`) so an entire speculative chain step maps **one candidate per warp lane** (`:59-108`). Max-logit reduction, softmax normalization, and cumulative-probability prefix selection execute purely via warp shuffles with zero `__syncthreads()` or shared memory. Switches deterministically to greedy argmax below `temperature < 1e-3f` (`:37-39`) and clamps uniform random draws to `0.99999994f` (`1.0f - FLT_EPSILON/2`, `:51-53`) so FP32 sum-of-probabilities `< 1.0f` never fails to select a token.
- **Why It Matters:** Keeps lightweight linear-correlated residual drafting (`LiLiCorr`) sub-microsecond per step without CTA synchronization overhead or rare NaN/out-of-range sampling tail bugs.

#### [TRTE-03] `Domino` Staged Rollout & Orderable-Float + Inverted-Index Deterministic Winner Packing
- **Tags:** `[Common]` (packed 64-bit score+inverted-index deterministic tie-breaking) + `[Platform-Specific: cuda-nvidia]` (8-warp × 4-row `half2` pool scoring grid)
- **Source:** `cpp/kernels/speculative/dominoRolloutKernels.cu:36-75, 83-128, 164-280`
- **Mechanism:**
  - Rather than a monolithic megakernel, Domino stages recurrent update, residual correction, pool dot-product scoring, winner reduction, and token remapping (`:83-280`).
  - During parallel candidate-pool scoring (`:36-59, :164-227`), 8 warps/CTA score 4 pool rows/warp using aligned `half2` vector dot products + warp-shuffle reductions (sizing e.g. a 2,048-row candidate pool into exactly 64 CTAs/sequence to saturate SMs at `BS=1`).
  - To guarantee **100% deterministic tie-breaking across parallel reductions** (`:64-75`), each candidate's float score is converted to a monotonic orderable integer and packed into the upper bits alongside the **bitwise-inverted pool index** in the lower bits—so a standard unsigned `max` reduction automatically selects the **lowest pool index** on exact score ties.
- **Why It Matters:** Prevents non-deterministic draft token jitter across runs/ranks while turning small-batch pool drafting into high-occupancy `half2` parallel reductions.

#### [TRTE-04] Two-Stage Iterative Candidate-Narrowing Top-K, Segmented Top-P Early-Exit & `1 - eps` Mass Fallback
- **Tags:** `[Platform-Specific: cuda-nvidia]` (CUB segmented radix sort + two-stage Top-K) + `[Common]` (pre-carved scratch arena & cumulative-mass rounding fallback)
- **Source:** `cpp/sampler/sampling.cu:101-149, 623-758, 1218-1220, 1292-1324`
- **Mechanism:**
  - **Workspace Carving (`:101-149`):** Pre-partitions one contiguous scratch allocation across Top-K candidate buffers and Top-P CUB temp storage, probability arrays, sorted value/ID buffers, and segment offsets—zero per-step allocations.
  - **Iterative Narrowing Top-K (`:623-758`):** Stage 1 applies temperature and extracts only the `K` surviving candidates; Stage 2 sorts, computes softmax, and samples strictly over `K` elements rather than sorting `128K–256K` vocabulary logits.
  - **Segmented Top-P with Early Exit & Rounding Guard (`:1218-1220, :1292-1324`):** Runs full-vocab softmax -> segment init -> **1-token early-exit check** (when the single top token already exceeds `top_p`, skipping full sort/scan!) -> descending CUB segmented sort -> block prefix sampling, with an explicit near-1.0 fallback (`:1218-1220`) that retains full scanned mass if FP32 summation undershoots `top_p ≈ 1.0`.
- **Why It Matters:** Avoids sorting 256K-token vocabularies on Top-K and greedy-dominant Top-P steps while eliminating cumulative-FP32 boundary hangs.

#### [TRTE-05] Requested-Row-Only Sub-Byte NVFP4/FP8 Embedding Decode + `(32, 4)` Warp-Per-Token 64-Bit Multimodal Merge
- **Tags:** `[Common]` (on-demand sub-byte row lookup without dense materialization) + `[Platform-Specific: cuda-nvidia]` (`(32, 4)` CTA warp-per-token vectorized multimodal scatter)
- **Source:** `cpp/kernels/embeddingKernels/embeddingKernels.cu:52-86, 118-146, 190-277`
- **Mechanism:** Dequantizes per-group FP8 or packed 4-bit NVFP4+scale embedding rows strictly for the active token IDs in registers (`:52-86, :193-277`), never materializing an FP16 table. For VLMs/omni models (`:118-146, :190-245`), launches `(32, 4)` threadblocks (1 warp per token row) that branchlessly select between text vocabulary rows and **64-bit-indexed** multimodal visual/audio embedding reservations in a single pass.
- **Why It Matters:** Saves `0.5–1.5 GB` of persistent memory on 128K–256K vocab edge models (e.g., Qwen3/4, Gemma 4) and eliminates separate multimodal scatter/splice kernels.

#### [TRTE-06] Source-Batch `64-Row` (`kSwigluInterleaveRows = 64`) Gate/Up Weight Interleave Contract
- **Tags:** `[Platform-Specific: cuda-nvidia]`
- **Source:** `cpp/kernels/weightsTransform/nvfp4MoeWeightTransform.cu:31, 72-108`
- **Mechanism:** Defines an explicit `kSwigluInterleaveRows = 64` hardware layout contract where startup GPU transform kernels interleave `gate_proj` and `up_proj` expert rows at 64-row granularity from source batches directly into the persistent arena so downstream Blackwell/Thor UMMA/TMA tiles fetch paired SwiGLU operands in contiguous 2–4 KB bursts.
- **Why It Matters:** Bridges HuggingFace split `gate`/`up` safetensors checkpoints to fused single-activation-read SwiGLU Tensor Core tiles with zero runtime transpose cost.

---

### 1.2 Runtime Execution, State Replay, Multimodal Caching & Tokenizer Blind Spots

#### [TRTE-07] Compact Input-Stash `Mamba2` Speculative Commit (`(dA/dt, u, B)` Replay vs Full Recurrent Snapshots)
- **Tags:** `[Common]`
- **Source:** `cpp/runtime/commitPolicy/mamba2CommitPolicy.cpp:44-72, 126-140, 160-180`
- **Mechanism:** Unlike GDN (`[H, 128, 128]`), Mamba2 SSD recurrent states can be large per token if snapshotted across all `W` speculative tree nodes. `mamba2CommitPolicy` sets the generic snapshot scatter pointer to `nullptr` (`:44-72`) and instead stashes **compact per-token inputs**: FP32 `dA/dt [B, S, H]`, `u [B, S, H, dim]`, and `B [B, S, groups, state]`. Upon verification (`:126-180`), both linear chain commit and tree commit (`acceptedNodeIds`) deterministically **reconstruct the exact post-accept recurrent state** from the prior committed state in one replay pass (while committing the tiny `conv1d` state separately via scatter).
- **Why It Matters:** Reduces speculative tree recurrent-memory traffic and scratch footprint by an order of magnitude on hybrid Mamba2 models (Nemotron-H / Nemotron-3-Super) without sacrificing tree verification.

#### [TRTE-08] Two-Tier Context-Scoped CUDA Graph Lookup (`mGraphScopes`) + Full Binding-Snapshot Equality + Warmup-Fallback
- **Tags:** `[Platform-Specific: cuda-nvidia]` (TensorRT `enqueueV3` warmup + `cudaGraphLaunch` fallback) + `[Common]` (two-tier scope filter + hash-collision snapshot verification)
- **Source:** `cpp/runtime/exec/trtEngineExecutor.cpp:311-325, 558-615, 714-732`
- **Mechanism:**
  1. **Zero-Overhead Scope Bypass (`:311-325, :558-560`):** Tracks `(context, profile)` pairs that actually own captured graphs in `mGraphScopes`; prefill or uncaptured profiles skip binding-snapshot construction and hashing entirely.
  2. **Collision-Proof Replay (`:714-732`):** Combines a fast hash (`graphKey()` over engine, profile, context, and every I/O tensor address + shape) with full `snapshotBindings()` byte/shape equality before launching, preventing silent memory corruption on 64-bit hash collisions or reallocated buffers.
  3. **Warmup-Before-Capture & Resilient Fallback (`:558-615`):** Forces one eager `enqueueV3` + stream sync to settle lazy TensorRT/plugin initializations before `cudaStreamBeginCapture`, and falls back cleanly to `enqueueV3` if capture or `cudaGraphLaunch` ever fails.
- **Why It Matters:** Eliminates graph-lookup overhead on non-graphed prefill steps while making CUDA Graph replay immune to pointer/shape aliasing bugs.

#### [TRTE-09] Pitch-Aware Valid-Byte GPU Image Digest + Pre-Encoder Deferred Media Admission (`skipEncoderWork=true`)
- **Tags:** `[Common]` (pre-preprocess digest + encoder bypass) + `[Platform-Specific: cuda-nvidia]` (device-mapped page-locked row-digest scratch)
- **Source:** `cpp/runtime/imageUtils.cpp:650-700`, `cpp/runtime/llmRankRuntime.cpp:2200-2230, 2260-2290, 2320-2340`
- **Mechanism:**
  - `imageUtils.cpp:650-700` hashes **only valid pixel bytes per row** (`width` vs `rowPitch` across planes/frames), writing per-row digest components into `cudaMallocHost` page-locked scratch mapped into device space—so hardware-decoded video/camera frames with arbitrary row-pitch padding produce identical cache keys for identical visual content.
  - `llmRankRuntime.cpp:2200-2340` computes image/audio digests **before** heavy preprocessing, runs token/layout setup with `skipEncoderWork=true` on a `mediaArtifactCache` hit, and restores cached ViT/audio embeddings directly via D2D copy.
- **Why It Matters:** Completely bypasses ViT/audio encoder execution and image-tensor staging on repeated multi-turn agent/video frames, even when camera/decoder row pitches carry uninitialized padding bytes.

#### [TRTE-10] Highwater-Capacity Reusable Audio GPU Tensor (`2 × n_window`) & Default Page-Locked CPU `rt::Tensor`
- **Tags:** `[Common]` (highwater capacity reuse without shrink reallocs) + `[Platform-Specific: cuda-nvidia]` (`cudaMallocHost` default CPU tensor backing)
- **Source:** `cpp/multimodal/common/audioUtils.cpp:170-255`, `cpp/common/tensor.cpp:146-148`
- **Mechanism:** Every `DeviceType::kCPU` `rt::Tensor` allocates via `cudaMallocHost` (`tensor.cpp:146-148`) so no H2D/D2H transfer ever hits CUDA's hidden pageable staging fallback. In Qwen3-Omni audio chunking (`audioUtils.cpp:170-255`), chunks clamp to `2 × n_window` and reuse a persistent GPU tensor across variable-length utterances—reallocating **only** when incoming capacity exceeds the highwater mark, otherwise reshaping, async-zeroing tail padding, and D2D-filling in place.
- **Why It Matters:** Eliminates `cudaMalloc`/`cudaFree` jitter and synchronous pageable-memory stalls across variable-length streaming audio turns.

#### [TRTE-11] Linked-Span + Stale-Generation Priority-Queue BPE ($O(N \log N)$) & Dual Byte/UTF-8 Initial Segmentation
- **Tags:** `[Common]`
- **Source:** `cpp/tokenizer/tokenEncoder.cpp:36-98, 278-314`
- **Mechanism:** Represents input text as a doubly-linked span array paired with a min-heap priority queue ordered by `(merge_rank, original_offset)` (`:36-98`). Each merge increments per-span **generation counters** on the two merged neighbors rather than deleting stale heap entries or rescanning the sequence ($O(N^2)$ trap on long code/JSON tokens); popped heap candidates with mismatched generations are discarded in $O(1)$. Initializes spans at raw bytes for tiktoken-style BPE vs UTF-8 codepoint boundaries for SentencePiece BPE (`:278-314`).
- **Why It Matters:** Prevents pathological quadratic CPU tokenization spikes on long unsplit strings (base64, minified code, logs) in C++ cold-launch servers.

#### [TRTE-12] Stateful `pendingBytes` Incremental UTF-8 Streaming Detokenizer
- **Tags:** `[Common]`
- **Source:** `cpp/tokenizer/tokenizer.cpp:887-892, 945-965`
- **Mechanism:** Buffers trailing incomplete UTF-8 byte sequences in `pendingBytes` across token/speculative-chunk boundaries, emitting valid codepoints immediately while holding split multi-byte characters (emoji, CJK, byte-fallback tokens) until completion or final stream flush.
- **Why It Matters:** Prevents `U+FFFD` replacement corruption during SSE token streaming without delaying complete ASCII/UTF-8 prefixes.

#### [TRTE-13] Pre-`lm_head` Ragged `logits_indices` Hidden-State Gather in Direct TRT Network Definitions
- **Tags:** `[Common]`
- **Source:** `tensorrt_edgellm/builder/models/cosmos3/modeling_cosmos3_reasoner_text.py:96-106`
- **Mechanism:** In the ONNX-less direct TensorRT `INetworkDefinition` frontend, gathers `selected = gather(hidden_states, ragged.logits_indices)` **before** `lm_head(selected)` so the `[hidden_size, vocab_size]` projection executes strictly on the $B_{\text{emit}}$ final prompt tokens + $T_{\text{verify}}$ speculative tokens rather than all $S_{\text{chunk}}$ prefill tokens.
- **Why It Matters:** On a 128-token chunked prefill with a 152K–248K vocabulary, projecting only the needed token(s) cuts `lm_head` FLOPs by up to **128×**.

---

## Part II — `ashhart/TensorFold` Tip-of-`main` Blind Spots (19 Net-New Patterns)

### 2.1 Lossless Compression, Procedural Quantization & Sub-4-Bit Tensor Core Pipelines

#### [TFOLD-01] `ByteHinge` Lossless Bit-Exact BF16 Embedding Compression (`0`-Bit-Error Exponent Window + Sparse Patch Heap)
- **Tags:** `[Common]` (lossless floating-point exponent-window + sparse exception coding) + `[Platform-Specific: cuda-nvidia]` (register bit-plane unpack + `Tiles=5` short-batch CTA split)
- **Source:** `zig/kernels/cuda/qwen_bytehinge.cuh:12-104`
- **Mechanism:**
  - Compresses massive BF16 token embedding tables (`width = 5120`, e.g., Qwen3/4 250K vocab = `2.56 GB`) with **zero bit loss** (`bh_embed_equal` asserts `(x ^ y) == 0` across all `uint4` words, `:97-103`).
  - Splits each BF16 word `w` into: (1) an 8-bit `sign + 7-bit mantissa` byte `(w & 127u) | ((w >> 8) & 128u)`, and (2) a narrow **3-bit (`base=115`) or 4-bit (`base=108`) relative exponent plane** (`((w >> 7) & 255u) - base(tag)`, `:35-44`).
  - Any element whose exponent falls outside `[base, base + 2^n - 1]` (including `0.0` zeros/subnormals or extreme outliers) is written to a compact trailing **32-bit exception patch list** `((col << 16) | raw_bf16)` at the end of the 16-byte-aligned heap row (`:38-41, :74-81`).
  - Provides `bh_embed_lookup_short` (`unpack<5>`, `:89-92`) which partitions a single embedding row across `5` Y-dimension CTAs (`blockIdx.y`) when batch `M` is tiny so small decode steps still utilize multi-CTA memory parallelism.
- **Why It Matters:** Achieves **~27–31% lossless RAM and DRAM-bandwidth compression** (`11–12 bits/weight` + tiny patch tail) on sensitive embedding tables where lossy 4-bit/8-bit quantization causes perplexity drift, while guaranteeing **bit-for-bit BF16 identity**.

#### [TFOLD-02] Polyglot `EXLR8 v4` Bit-Exact IEEE-754 Exponent-Shift Scaling & 4-XOR Popcount-Parity Walsh-Hadamard
- **Tags:** `[Common]` (shared single-source C/CUDA/Metal numerical spec, division-free IEEE-754 exponent scaling, LUT-free Walsh-Hadamard)
- **Source:** `zig/kernels/metal/core/exlr8_dense_v4.h:1-73`
- **Mechanism:**
  1. **Single-Header Cross-Backend Parity (`:3-13`):** One C/CUDA/Metal polyglot header (`TF_E8_FMA` mapped to `fma` / `fmaf` / `__builtin_fmaf`) defines the exact 128-term FMA accumulation order shared by CUDA, Metal, and the host contract verifier.
  2. **Exact Subnormal-Safe Exponent-Bit Scaling (`tf_e8_scaled`, `:17-26`):** Scales E4M3/E2M1 values by an 8-bit block exponent `e` via pure integer bit manipulation (`int(a >> 23) + int(e) - 127`), handling subnormal underflow via `((a & 0x7FFFFFu) | 0x800000u) >> unsigned(1 - exponent)`—provably lossless because E4M3/E2M1 carry `<= 4` significand bits so right-shifting by `<= 10` drops only zero bits!
  3. **4-Instruction LUT-Free Hadamard Entry (`:66-69`):** Computes entry `(k, i)` of a $128 \times 128$ Walsh-Hadamard matrix on-the-fly in 4 bitwise ops (`parity = k & (i % 128u); parity ^= parity >> 4; parity ^= parity >> 2; parity ^= parity >> 1; had = parity & 1u ? -0x1.6A09E6p-4f : 0x1.6A09E6p-4f` where `0x1.6A09E6p-4f` is exact hex-float $2^{-3.5} = 1/\sqrt{128}$).
- **Why It Matters:** Guarantees 0-ULP cross-vendor parity across Apple Silicon, NVIDIA, and CPU qualification without shared-memory Hadamard tables or float-to-float scale multiplications.

#### [TFOLD-03] Hadamard-Rotated Dynamic `A8` + Procedural SHA-Constant SWAR Trellis (`TFQ6`, `3.5–6.0 bpw`) on Vulkan 1.2
- **Tags:** `[Platform-Specific: vulkan-intel-xpu-webgpu]` (`GLSL` `precise float` + SWAR `0x01010101u` integer dot product) + `[Common]` (procedural hash-trellis decompression + dynamic Hadamard `A8` quantization)
- **Source:** `zig/kernels/vulkan/tfq6_a8_prepare.comp:38-79`, `zig/kernels/vulkan/tfq6_a8_project.comp:40-120`
- **Mechanism:**
  - `tfq6_a8_prepare.comp` applies calibration diagonal `su`, runs a 128-wide shared-memory Fast Walsh-Hadamard Transform (`tfq6_transform`), computes exact max-abs scale (`tfq6_divide_rte(magnitudes[0], 127.0)`), quantizes activations to `INT8` (`roundEven`, mapping `NaN -> -127` for Gate-1 non-finite safety), and packs 4 signed bytes per `uint32`.
  - `tfq6_a8_project.comp` (`decodeFour`, `:40-77`) decodes arbitrary half-bit rates (`rate_x2 = 7..12`, i.e., **3.5, 4.0, 4.5, 5.0, 5.5, 6.0 bits/weight**) in registers with **zero lookup tables**: a sliding 18-bit coarse trellis state is multiplied by SHA-256 fractional constants (`0x6a09e667u`, `0xbb67ae85u`, ...) and combined with bit-sliced `fine_bits` using 4-way SIMD-Within-A-Register (`0x01010101u`, `0x0f0f0f0fu`, `^ 0x80808080u`) to emit 4 signed INT8 weights per `uint32`, accumulating exact `int32` dot products against `A8` activations (`precise float` blocking SPIR-V fast-math reassociation).
- **Why It Matters:** Brings sub-4-bit to 6-bit trellis quantization to baseline Vulkan 1.2 GPUs (including Linux Mesa Honeykrisp on Apple M1/M2 and consumer iGPUs) without requiring hardware tensor-core or cooperative-matrix extensions, and without shared-memory LUT bank conflicts.

#### [TFOLD-04] Unified 3/4/5-Bit (`HeatAlloc`) Routed MoE Tensor Core MMA with `24-Half` Bank-Pad, Post-MMA FP32 Scale & 1-Pass Gate+Up
- **Tags:** `[Platform-Specific: cuda-nvidia]` (`24-half` SMEM stride + 3/5-bit warp-coalesced bit-slicing) + `[Common]` (sensitivity-allocated per-layer/expert 3/4/5-bit `HeatAlloc` + post-MMA FP32 super-block scale)
- **Source:** `zig/kernels/cuda/tfq3_moe_mma.cuh:6-136`
- **Mechanism:**
  - Supports **mixed 3-bit, 4-bit, and 5-bit experts (`BITS = 3, 4, 5`)** through one templated FP16 `16×16×16` MMA pipeline (`tfq3_moe_bc_mma`, `:39-111`): for `3-bit`, 32 warp lanes issue three coalesced 128-byte `__ldg` loads (`a0, a1, a2`) and slice four 24-bit payloads in registers (`:69-74`); for `5-bit`, five `__ldg` words split into `hv[4]` + `lv[4]` (`:84-88`)—zero unaligned byte loads.
  - Stages unpacked `half2` weights through a tiny warp-local shared tile `sm_b_warp` with **row stride `24` halves (`48 B`)** (`tfq3_moe_stage_b24`, `:6-18`) so `g = lane >> 2` reads (`g * 24 + t`) are 100% bank-conflict-free.
  - Accumulates unscaled MMA products across all `MS` token tiles in `b0[ms][8]` first, then **applies the FP16 super-block scale `fsv` once in FP32 (`fmaf(b0, fsv, acc)`, `:105-110`)**, and fuses `gate` + `up` into a single pass (`tfq3_moe_gu_mma_1pass_bits`, `:129-136`) reading rotated activations `X_rot` once.
- **Why It Matters:** Independently converges on the exact post-MMA FP32 scale law we saw in `TensorRT-Edge-LLM` W2A16, generalized here to `HeatAlloc` 3/4/5-bit mixed-precision MoEs.

---

### 2.2 Attention, Sparse Selection & Hybrid Recurrent Kernel Blind Spots

#### [TFOLD-05] Hopper/Blackwell `DSMEM` Cluster 4-Pass Radix Top-K (`fn_qsa_select_cl`) with `__match_any_sync` Leader Histograms
- **Tags:** `[Platform-Specific: cuda-nvidia]` (`cooperative_groups::cluster_group`, `cl.map_shared_rank` DSMEM, `__match_any_sync` atomic coalescing)
- **Source:** `zig/kernels/cuda/flashnext_qsa_select_cl.cuh:4-125`
- **Mechanism:** Selects exact `top` KV blocks per query row across tens of thousands of QSA score blocks with **zero global-memory intermediate buffers**:
  1. **Cluster-Coherent Dense Bypass (`:46-52`):** When `complete <= top`, all `CL <= 8` CTAs in the cluster exit together before any `cl.sync()`, avoiding cluster barrier hangs while flagging dense mode (`spr[r] = 0`).
  2. **Warp-Coalesced Shared Histogram (`fn_qsa_hist_slice`, `:7-31`):** During each of the 4 MSB-to-LSB 8-bit radix passes (`shift = 24 - 8*p`), threads match equal bin digits across the warp via `__match_any_sync(act, d)` and **only the lowest matching lane (`lane == __ffs(peers) - 1`) issues a single `atomicAdd(&hist[d], __popc(peers))`**, cutting shared-memory atomic contention by up to **32×** on skewed attention score distributions!
  3. **DSMEM Cross-CTA Reduction & Deterministic Tie-Break (`:62-112`):** Each CTA reads peer histograms directly across **Distributed Shared Memory (`cl.map_shared_rank(h, x)[i]`)** and computes exact cross-CTA prefix offsets (`ex[0..1]`) for boundary ties (`k == cut`), emitting identical indices regardless of CTA scheduling.
- **Why It Matters:** Turns long-context sparse page selection from a multi-launch global radix sort bottleneck into a single cluster-resident kernel with deterministic tie-breaking.

#### [TFOLD-06] Asymmetric Query Register/SMEM Spill Split (`x16_qreg`: `7/9` in Regs, `2/9` in `4 KB` SMEM) + XOR-Swizzled Paged-FP8 Latent MLA
- **Tags:** `[Platform-Specific: cuda-nvidia]` (exact 2-CTA/SM `48,896 B` SMEM & register budget carving, `ldmatrix.x4` XOR swizzle, `PAGED8` latent-only FP8)
- **Source:** `zig/kernels/cuda/hy4_flash/mla_attn_x16_qreg.cuh:1-130`, `zig/kernels/cuda/common/mla.cuh:34-118`
- **Mechanism:**
  - **Surgical Partial Register Residency (`mla_attn_x16_qreg.cuh:45-79`):** In absorbed MLA (`576` total cols = `9` `k16` MMA steps per warp-pair), keeping both `qf[9][4]` and `qfl[9][4]` in registers crosses the register-per-thread cliff for **2 CTAs/SM** and triggers local-memory spills. Instead of spilling to HBM or dropping to 1 CTA/SM, `x16_qreg_body` holds all `9` steps of `qf` + **`7` of `9` steps of `qfl[7][4]` in registers**, and stages **only steps `s = 7, 8`** (`4,096 B`) in swizzled shared memory `qlo_sm`—hitting **`48,896 B` SMEM and 2 CTAs/SM with zero local-memory spills**!
  - **Latent-Only `PAGED8` + Bank-Free `ldmatrix` Swizzle (`common/mla.cuh:34-109`):** Enforces `static_assert(!(FP8 && RW != 0))`—storing the 512-dim compressed latent in E4M3 FP8 (`512`-token pages, `s >> 9` shift) while keeping decoupled RoPE columns unquantized, and swizzling both 512-col latent rows (`wide = row*KW + ((u ^ (row & 7)) << 3)`) and `32×32` `P` tiles (`narrow = row*KT + ((u ^ ((row >> 1) & 3)) << 3)`) so `ldmatrix.x4` / `ldmatrix.x4.trans` incur zero bank conflicts.
- **Why It Matters:** Manual partial register-to-SMEM spilling beats compiler register allocation cliffs on wide-head (`512–576` dim) MLA decode, doubling CTA occupancy while preserving exact FP32 accumulation.

#### [TFOLD-07] Register-Resident `[128×128]` KDA Multi-Row State + Idle-Thread Pre-Recurrence Specialization
- **Tags:** `[Common]` (heterogeneous idle-thread specialization across `conv1d`/`gate`/`beta`) + `[Platform-Specific: cuda-nvidia]` (1024-thread `4×4` register state layout)
- **Source:** `zig/kernels/cuda/common/kda.cuh:19-128`
- **Mechanism:**
  - Partitions the entire `[DV=128, DK=128]` (`16,384` FP32 elements) Key-Driven Attention recurrent state across a 1024-thread CTA (`32 warps × 32 lanes`) as a **`float s[4][4]` register tile per thread** (`:47-51`), advancing across all `rows` in registers and writing `state_out` to HBM **once** at the end (`:124-128`).
  - **Idle-Thread Specialization (`:55-74`):** Because 4-tap `causal_conv1d + SiLU` over `Q|K|V` (`3 * 128 = 384` channels) only occupies threads `0..383`, **threads `512..639` simultaneously compute channel decay `gs[i] = expf(lower * sigmoid(decay_rate * (A + dt_bias)))` and thread `1023` computes `beta_s`**, collapsing three sequential pre-recurrence stages behind one `__syncthreads()`.
- **Why It Matters:** Zero HBM recurrent-state traffic across multi-row speculative/chunked steps plus free overlap of gate transcendentals inside conv1d latency.

#### [TFOLD-08] Zero-Copy Speculative/Chunked Short-Conv (`liquid_conv`) with In-Round BF16 Tap Parity & `SNAP0` Partial Commit
- **Tags:** `[Common]`
- **Source:** `zig/kernels/cuda/liquid_conv.cuh:14-67`
- **Mechanism:**
  1. **Stateless In-Round Tap Routing (`:29-41`):** For `LFM2.5` (3-tap) and `LFM3` (7-tap) gated short convolutions, multi-row chunks/speculative verify batches read history taps `o >= back` directly from earlier rows in the same batch (`P[(r - back) * D3 ...]`) and older taps `o < back` from `STATE`—zero ring-buffer mutation during verification.
  2. **Explicit `bf16` Intermediate Tap Rounding (`:34-36` vs `CTL==1`):** Explicitly rounds `bx[j] = __float2bfloat16_rn(B * x)` **before** the tap dot product even on in-round rows so multi-row prefill/speculative execution matches 1-row cached decode (where `STATE` holds `bf16`) down to **0 bit diffs** (`CTL == 1` is the planted negative-control kernel proving that omitting this rounding breaks `resumed == cold` parity!).
  3. **`SNAP0` Partial State Materialization & Single-Grid Commit (`:45-64`):** Only rows `r >= SNAP0` (the speculative verify tail) write candidate `[TAPS-1][D]` conv snapshots; `liquid_commit` updates all `(layer, stream)` slots in **one** grid launch after acceptance.
- **Why It Matters:** Solves a classic subtle bug where multi-token fused conv kernels drift by 1–2 ULPs from single-token decode due to unrounded register intermediates, while eliminating unnecessary conv snapshots on prompt rows.

#### [TFOLD-09] Ancestor-Indexed Shared-Memory Tree Causal Conv1D + Split + QK-RMSNorm + Tail-CTA Gate Fusion
- **Tags:** `[Common]` (ancestor-indexed SMEM tree conv + appended heterogeneous gate CTAs) + `[Platform-Specific: amd-rocm-hip]` (wave32 implementation)
- **Source:** `zig/kernels/hip/flashnext/tree_gdn.hpp:38-118`
- **Mechanism:**
  - Stages the `kept <= 7` prior history taps (`init_hist[7][128]`) and all `c.rows` speculative tree node inputs (`s_in[kFnTreeMaxRows][128]`) in LDS once (`:62-68`).
  - Each speculative tree node `r` gathers its causal `conv1d` taps directly from **its tree ancestors in LDS** via `s_in[c.tree_tab[r * kFnTreeStride + kFnTreeAnc + pos]][lane]` (`:74-80`), applies `SiLU`, fuses 128-dim head `RMSNorm` on `Q` and `K` (`:83-96`), writes split `qn, kn, v` + per-node candidate states, AND **schedules extra CTAs (`blockIdx.x >= conv_blocks`, `:44-53`) in the same kernel launch** to compute GDN `beta` and `softplus` decay `gate` concurrently!
- **Why It Matters:** Eliminates per-branch conv-state cloning before tree verification and fuses 4 separate launches (`tree_conv1d`, `split`, `qk_rmsnorm`, `gdn_gates`) into 1 launch on ROCm/HIP.

#### [TFOLD-10] 16-Bit LDS Key/Value Reuse & Inline Tree-Index Remapping in HIP Sparse GQA (`sparse_lanes`)
- **Tags:** `[Platform-Specific: amd-rocm-hip]`
- **Source:** `zig/kernels/hip/flashnext/sparse_lanes.hpp:19-115`
- **Mechanism:** Stages gathered sparse `fp16`/`bf16` KV tiles in 16-bit LDS (`uint16_t kv[kLanesTiles][kSparseTile][kSparseMostDims + 8]`, padded by `+8` `uint16_t` = `16 B` against LDS bank conflicts, `:13, :27`) rather than widening to FP32 in LDS—halving LDS footprint so V tiles overwrite K tiles in place (`:112`). When `kTree == true`, remaps speculative tree indices inline (`if (kj >= tb) kj = tb + tree_tab[...]`, `:73-76`) during the cooperative `uint4` gather without a separate index-rewrite pass.
- **Why It Matters:** Doubles GQA head-group capacity in RDNA3/RDNA4 LDS while preserving exact tile-ordered FP32 softmax reduction.

---

### 2.3 Host-Device Sync, Paced Prefetch, CUDA Graphs & Multi-Backend Runtime Blind Spots

#### [TFOLD-11] CUDA-Graph-Resident Host/SSD Engram Gate (`ld.acquire.sys.s64` + `%globaltimer` Watchdog + `__ldcv`)
- **Tags:** `[Platform-Specific: cuda-nvidia]`
- **Source:** `zig/kernels/cuda/deepseek_v41/engram_gate.cu:6-49`
- **Mechanism:** In DeepSeek V4.1's Engram layers, N-gram conditional memory rows are fetched asynchronously by CPU/NVMe workers per round. Instead of splitting the CUDA Graph for a host sync, `gate_copy_kernel` executes **inside the captured CUDA Graph**:
  - `threadIdx.x == 0` reads the armed round counter `want = ld.acquire.sys.s64(ctl)` from pinned system-mapped memory and spins on `ld.acquire.sys.s64(ctl + ready) < want` using `256 ns` `__nanosleep(256)` backoff (`:25-35`).
  - Guards against host-worker hangs with a hardware `mov.u64 %0, %globaltimer` `timeout_ns` watchdog (`:29-33`) that writes `ctl[err_slot]` + `__threadfence_system()` and breaks cleanly instead of wedging the GPU context!
  - Once ready, copies from double-buffered host slot `(want_s & 1) * stride` using `uint4` **`__ldcv` (cache-volatile bypass)** so L2 never serves stale host lines (`:44-47`).
- **Why It Matters:** Keeps hybrid CPU/NVMe-assisted architectures (Engram, SSD-streamed embeddings/tables) inside a **single unbroken CUDA Graph** with deadlock protection.

#### [TFOLD-12] Hardware `%globaltimer`-Paced `cp.async.bulk.prefetch.L2` Bandwidth Throttling Alongside RoCE Collectives
- **Tags:** `[Platform-Specific: cuda-nvidia]` (`%globaltimer` + `cp.async.bulk.prefetch.L2.global` + `__nanosleep`) + `[Common]` (rate-paced prefetching to avoid collective/DRAM starvation)
- **Source:** `zig/kernels/cuda/deepseek_v41/l2pace.cu:5-62`
- **Mechanism:** Solves why naive side-stream L2 weight prefetching regressed throughput (`#2014`) and starved concurrent RoCE RDMA exchanges: `paced_kernel` (`__launch_bounds__(32)`, 1 active thread/CTA) reads hardware `%globaltimer`, sleeps via adaptive `__nanosleep` (`1000 ns` -> `left/2` -> `32 ns`, `:28-36`) until `t0 + delay_ns + k * ns_per_piece`, and issues Hopper/Blackwell `cp.async.bulk.prefetch.L2.global` chunks at an **explicit GB/s ceiling (`TF_DSV41_L2PF_PACE_GBPS`)**, keeping only `~rate × latency` bytes in flight!
- **Why It Matters:** Directly unlocks free L2 weight warming *during* multi-node TP RoCE/NVLink/PCIe communication windows without starving NIC DMA or main-stream memory bandwidth.

#### [TFOLD-13] Two-Hash (`fixed` Topology vs `values` + Zero-Flag) Second-Sight CUDA Graph Cache with `cuGraphExecUpdate` & Device Upload
- **Tags:** `[Platform-Specific: cuda-nvidia]` (`cuGraphExecUpdate`, `cuGraphUpload`, fail-closed PDL/cluster node check) + `[Common]` (second-sight lazy capture & topology-vs-argument hash split)
- **Source:** `zig/src/cuda/keyed_graph.zig:7-132`, `zig/src/cuda/graph.zig:27-50, 121-193`
- **Mechanism:**
  1. **Topology vs Moving-Value Split (`keyed_graph.zig:7-29`):** Hashes static graph topology (`Hash.fixed`) separately from moving scalar/pointer values (`Hash.values`, notably also recording **whether each value is zero** in the fixed/nullity signature because `nullptr` vs non-null pointers often toggle optional kernel branches!). `slotOf` indexes by `fixed` hash only.
  2. **Second-Sight Capture (`:31-81`):** First execution of an unseen topology slot runs eagerly; graph capture triggers **only on the second sighting**, avoiding costly capture/instantiation for transient prefill/tail shapes.
  3. **Three-Path Execution (`:55-68, :103-132`, `graph.zig:121-147`):** Exact `(fixed, values)` match -> instant `launchOn`; same `fixed` slot with changed `values` -> recaptures and calls **`cuGraphExecUpdate`** in-place (re-instantiating + calling `cuGraphUpload(stream)` only if update rejects); `graph.zig:27-50` fails closed if a manual kernel node uses cluster, PDL, or cooperative launch flags.
- **Why It Matters:** Allows CUDA Graphs to survive changing KV positions/pointers via cheap in-place `cuGraphExecUpdate` while never paying capture overhead on one-off shapes.

#### [TFOLD-14] Metal 4 MPP `tensor_inline` Zero-Copy Paged KV Views Clamped to Page Boundaries
- **Tags:** `[Platform-Specific: apple-silicon-metal]`
- **Source:** `zig/kernels/metal/core/kv_page_tensor.h:1-8`
- **Mechanism:** `tf_page_tensor<D>` wraps a paged KV head slice directly as a Metal Performance Primitives 2D `tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(p, dextents(D, rows), strides={1, D})` with `rows = min(TF_PAGE_TOKENS - kt % TF_PAGE_TOKENS, L - kt)`.
- **Why It Matters:** Feeds Apple Silicon M5 NAX / MPP hardware tensor operations directly from non-contiguous paged KV memory without an intermediate de-paging copy buffer.

#### [TFOLD-15] Zig `comptime` Metal Source Attribute Deduplicator & Build-Time Threadgroup Conflict Gate
- **Tags:** `[Platform-Specific: apple-silicon-metal]` + `[Common]` (compile-time shader concatenation verification)
- **Source:** `zig/kernels/metal/threadgroup_source.zig:1-116`
- **Mechanism:** `normalize(comptime source)` runs inside the Zig compiler (`@setEvalBranchQuota(20_000_000)`, `:107-115`) across assembled `.metal` translation units, lexer-skipping comments and string literals (`:6-50`) to inspect every `[[max_total_threads_per_threadgroup(N)]]` attribute: identical duplicate reservations across forward declarations and definitions are stripped cleanly, while **disagreeing reservations fail the Zig build immediately via `@compileError`** before `xcrun metal` or runtime `newLibraryWithSource` ever runs!
- **Why It Matters:** Eliminates silent runtime Metal shader compilation failures and occupancy regressions when composing hundreds of modular `.h`/`.metal` kernel fragments.

#### [TFOLD-16] 16 KiB-Aligned Untracked `IOSurface` Zero-Copy GPU/ANE Shared Buffers & Cached QoS-21 MIL Programs
- **Tags:** `[Platform-Specific: apple-silicon-metal]`
- **Source:** `zig/src/metal/ane.zig:54-70, 188-260`
- **Mechanism:** `Surface.init` (`:54-70`) page-aligns lengths to `16 KiB`, allocates an `IOSurface`, and wraps its base address into a Metal buffer with `MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked`—eliminating both CPU memcpy and Metal's implicit command-buffer hazard-tracking lock overhead between GPU and ANE. `Program.init` (`:188-229`) checks on-disk `compiledModelExists` before writing MIL/weights, loads at `QoS 21`, and reuses persistent `_ANERequest` bindings (`:236-260`).
- **Why It Matters:** Even where ANE MLP column-splitting lost for BF16 LLMs, this exact zero-copy untracked `IOSurface` + cached `_ANERequest` pattern is the minimum-overhead foundation for Apple Silicon ViT/audio/draft encoder offload.

#### [TFOLD-17] Single-Launch Heterogeneous `Q + KV + Indexer` QSA Prep, `<=512`-Block Scoring Bypass & 256 MiB USM Host Staging on Intel XPU
- **Tags:** `[Platform-Specific: vulkan-intel-xpu-webgpu]`
- **Source:** `zig/kernels/xpu/flashnext/fn_qsa.cl:18-115`, `zig/src/xpu/dev.zig:1-4, 84, 124-125, 149-224`
- **Mechanism:**
  - **Heterogeneous 1-Launch QSA Prep (`fn_qsa.cl:18-63`):** Dispatches one grid `(R, NQ + NKV + 5)` that simultaneously RMSNorms+RoPEs `Q` (`HD=256`), `K` (`HD=256`, writing `KC` + `VC`), and 4 Indexer queries `IQ` (`IHD=128`), while the final workgroup slice writes raw `IKC`! `fn_qsa_scores` (`:85-115`) skips block scoring completely when `complete_max <= 512` (`<= 2048` tokens) and reuses each pooled key load across up to `16` query rows (`m_rows = min(16, R - r0)`).
  - **Level Zero USM Staging & Fail-Fast Lifetime Contract (`xpu/dev.zig:84, 149-224`):** Appends kernels asynchronously into an open Level Zero command list without per-launch sync (draining profiling events only every `4,096` launches), streams arbitrary/mmap host weights through a single reusable `256 MiB` USM host staging buffer, and calls `exitLost` immediately if `zeCommandListHostSynchronize` ever fails so in-flight DMA engines can never read freed host pages.
- **Why It Matters:** Slashes Level Zero kernel-launch count by 4× on QSA prefill/decode while preventing catastrophic DMA use-after-free bugs on Intel Arc GPUs.

#### [TFOLD-18] Symmetric `dot_pair` Register Reuse (`rows==2` Weight Share vs `rows==1` Activation Share) & Binary32 ABI Guards on Hexagon CDSP
- **Tags:** `[Platform-Specific: mobile-npu-arm-cpu]`
- **Source:** `zig/kernels/hexagon/qproj_kernel.c:6-116`
- **Mechanism:** Guards CDSP compilation with `_Static_assert` on IEEE-754 binary32 layout and Hexagon's `FLT_EVAL_METHOD == -1` quirk (`:6-13`), pre-validates block FP16 scales for non-finites (`tf_qproj_weights_finite`, `:45-50`), and switches `dot_pair` (`:76-112`) symmetrically: at `rows == 2`, unpacks each `Q4_0` nibble + software FP16->FP32 scale **once** across 2 input rows (`shared_weights = 1`); at `rows == 1`, loads each input activation **once** across 2 adjacent weight columns (`shared_weights = 0`), maintaining identical ascending FP32 summation order.
- **Why It Matters:** Halves either expensive software scale/nibble unpacking (`M=2`) or activation loads (`M=1`) on scalar/DSP cores without altering a single FP32 rounding bit.

#### [TFOLD-19] Fluid Subgraph Residency (`FSR`) Cancelled-Forecast Victim Restoration (`giveBack`), Demand-Distance Heat Eviction & Ticket Generation Guards
- **Tags:** `[Common]`
- **Source:** `zig/src/core/fsr/arena.zig:112-164, 198-286`, `zig/src/core/fsr/cache.zig:3-15, 86-107, 150-214`
- **Mechanism:** Reveals three critical systems invariants inside FSR's out-of-core MoE SSD streamer not described in high-level receipts:
  1. **Speculative Victim Restoration (`giveBack`, `arena.zig:138-153`, `cache.zig:6-15, 205-214`):** When a `C3` forecast reserves a cache slot, the ticket records the **displaced resident key**; if actual router demand arrives before the background worker starts that forecast read (`stopAhead`), `giveBack` **restores the displaced expert's mapping in $O(1)$** as long as the slot hasn't moved—preventing unstarted speculative prefetches from polluting the expert cache!
  2. **Selective In-Flight Join (`arena.zig:224-244`):** `demand()` only waits on an already-running background forecast read if its key intersects the demanded expert union; non-overlapping in-flight forecast reads continue asynchronously alongside demand reads.
  3. **Belady-Like Group-Distance + Heat Scoring & Generation Tickets (`cache.zig:86-107, 150-202`):** Beyond plain CLOCK, the heat policy scores eviction candidates by combining **per-key demand heat** with **forward layer-group distance to next possible demand**, and stamps every async read ticket with a **monotonic generation counter** so aborted/stale I/O completions can never publish partial expert bytes as resident.
- **Why It Matters:** Naive speculative SSD prefetching thrushes cache residency whenever mispredictions evict hot experts before I/O even starts; `giveBack` + selective in-flight join + generation-stamped publication make speculative SSD streaming strictly non-destructive.

---

## Part III — Summary Matrix & Upgrades for `inference-runtime-skills`

| Proposed Skill / Upgrade Target | `[Common]` Core Invariant | `[Platform-Specific]` Backend Specializations | Source Proof |
|---|---|---|---|
| **1. `lossless-and-procedural-weight-compression`** *(New Skill)* | Compress outlier-sensitive BF16 embedding/head tables **losslessly** via per-row exponent-window bit-planes + trailing `(col, raw_bf16)` exception patches (`~27–31%` BW/RAM cut, `0` bit error); apply group/super-block scales **after** FP32 inner-loop accumulation; keep polyglot single-header FMA/Hadamard reference specs (`4-XOR` parity Hadamard + bit-shift `tf_e8_scaled`). | **`cuda-nvidia`**: `ByteHinge` `Tiles=5` short-M CTA split (`qwen_bytehinge.cuh`); `24-half` bank-padded `HeatAlloc` 3/4/5-bit MMA (`tfq3_moe_mma.cuh`); requested-row-only NVFP4/FP8 embed + `(32,4)` 64-bit multimodal merge (`embeddingKernels.cu`).<br>**`vulkan-intel-xpu-webgpu`**: Procedural SHA-constant SWAR `0x01010101u` `TFQ6` (`3.5–6.0 bpw`) + Hadamard `A8` `int32` dot (`tfq6_a8_*.comp`).<br>**`mobile-npu-arm-cpu`**: Symmetric `dot_pair` (`M=2` shared weight unpack vs `M=1` shared input load, `qproj_kernel.c`). | `qwen_bytehinge.cuh:12-104`, `exlr8_dense_v4.h:17-72`, `tfq6_a8_project.comp:40-120`, `tfq3_moe_mma.cuh:6-136`, `embeddingKernels.cu:52-277`, `qproj_kernel.c:76-116` |
| **2. `graph-resident-gates-and-paced-prefetch`** *(Upgrades CUDA Graph & TP Collectives Skills)* | Rate-limit background weight prefetches to `rate × latency` bytes in flight so they never starve concurrent NIC/RDMA or main-stream DRAM; split graph cache keys into `(fixed_topology_plus_nullity, moving_values)` with **second-sight** lazy capture and collision-checked binding snapshots. | **`cuda-nvidia`**: In-graph `ld.acquire.sys.s64` + `%globaltimer` timeout + `__ldcv` host/SSD gate (`engram_gate.cu`); `%globaltimer` + `__nanosleep` paced `cp.async.bulk.prefetch.L2` (`l2pace.cu`); `cuGraphExecUpdate` + `cuGraphUpload` (`keyed_graph.zig`); `mGraphScopes` prefill bypass (`trtEngineExecutor.cpp`).<br>**`apple-silicon-metal`**: `comptime` `[[max_total_threads_per_threadgroup]]` conflict gate (`threadgroup_source.zig`) + untracked 16 KiB `IOSurface` (`ane.zig`).<br>**`vulkan-intel-xpu-webgpu`**: Open Level-Zero cmdlist + `256 MiB` USM host staging + fail-fast `exitLost` (`xpu/dev.zig`). | `engram_gate.cu:12-49`, `l2pace.cu:15-62`, `keyed_graph.zig:7-132`, `trtEngineExecutor.cpp:311-732`, `threadgroup_source.zig:29-116`, `ane.zig:54-260`, `xpu/dev.zig:84-224` |
| **3. `hybrid-recurrent-and-sparse-state-surgery`** *(Upgrades Phase 2 Hybrid Skill)* | Choose between **read-only state snapshots** (compact `[128×128]` GDN) vs **compact input-stash replay** (`(dA/dt, u, B)` for large-state Mamba2 SSD); round in-batch short-conv taps to `bf16` before tap dot-products so chunked/tree execution matches 1-token `bf16` state byte-for-byte; use ancestor-indexed SMEM for tree `conv1d` and idle CTA threads/tail-CTAs to overlap gate transcendentals. | **`cuda-nvidia`**: DSMEM 8-CTA cluster 4-pass radix Top-K with `__match_any_sync` leader histograms (`fn_qsa_select_cl`); `x16_qreg` `7/9`-reg + `2/9`-SMEM partial spill MLA (`mla_attn_x16_qreg.cuh`); 1024-thread `[4×4]` register KDA + idle-thread decay/beta (`kda.cuh`).<br>**`amd-rocm-hip`**: Ancestor-table LDS tree `conv1d` + QK-norm + appended gate CTAs (`tree_gdn.hpp`); 16-bit `+8`-padded LDS sparse GQA with inline tree-index remap (`sparse_lanes.hpp`).<br>**`apple-silicon-metal`**: Metal 4 MPP `tensor_inline` zero-copy page-clamped KV views (`kv_page_tensor.h`).<br>**`vulkan-intel-xpu-webgpu`**: 1-launch `(Q+KV+IQ+IKC)` QSA prep + `<=512`-block score bypass (`fn_qsa.cl`). | `mamba2CommitPolicy.cpp:44-180`, `liquid_conv.cuh:14-67`, `flashnext_qsa_select_cl.cuh:7-125`, `mla_attn_x16_qreg.cuh:10-79`, `kda.cuh:19-128`, `tree_gdn.hpp:38-118`, `sparse_lanes.hpp:19-115`, `kv_page_tensor.h:1-8`, `fn_qsa.cl:18-115` |
| **4. `fused-qk-rope-sampling-and-drafter-microkernels`** *(New/Upgraded Glue & Sampling Skill)* | Preserve exact model pre/post-RoPE RMSNorm order; avoid `rcp.approx` on FP8 KV bin boundaries; encode deterministic tie-breaking via `(orderable_score << K) | ~index`; add `T < 1e-3` greedy and `u <= 0.99999994f` / `1 - eps` Top-P rounding guards; gather `logits_indices` **before** `lm_head`. | **`cuda-nvidia`**: Power-of-two ghost-lane QK-RMSNorm + packed `uint32` XOR-shuffle RoPE (`applyRopeWriteKV.cu`); 1-warp `topK<=32` `LiLiCorr` walk (`lilicorrChainWalk.cu`); 8-warp×4-row `half2` `Domino` rollout (`dominoRolloutKernels.cu`); 2-stage candidate-narrowing Top-K & 1-token early-exit CUB segmented Top-P (`sampling.cu`). | `applyRopeWriteKV.cu:75-302`, `lilicorrChainWalk.cu:35-108`, `dominoRolloutKernels.cu:36-280`, `sampling.cu:101-1324`, `modeling_cosmos3_reasoner_text.py:96-106` |
| **5. `non-destructive-speculative-residency-and-io`** *(Upgrades FSR, Multimodal & Tokenizer Skills)* | On cancelled speculative SSD forecasts, restore displaced victim keys (`giveBack`) and join only overlapping in-flight reads stamped with generation tickets; hash valid pixel widths (ignoring row-pitch padding) **before** preprocessing to skip ViT/audio encoders; use generation-counted linked-span heaps for $O(N \log N)$ BPE and `pendingBytes` for split UTF-8 streaming. | **`Common` across all serving runtimes** + **`cuda-nvidia`** device-mapped `cudaMallocHost` row-digest scratch & highwater audio GPU tensor reuse (`imageUtils.cpp`, `audioUtils.cpp`). | `fsr/arena.zig:112-286`, `fsr/cache.zig:3-214`, `imageUtils.cpp:650-700`, `llmRankRuntime.cpp:2200-2340`, `audioUtils.cpp:170-255`, `tokenEncoder.cpp:36-314`, `tokenizer.cpp:887-965` |

---

## Part IV — `MLX`, `mlx-lm`, `SGLang`, and `vLLM` Tip-of-`main` Survey

# Tip-of-`main` Source-Tree Blind-Spot Survey: `mlx`, `mlx-lm`, `flashinfer`, `sglang`, and `vllm`

**Repositories & Immutable Tip-of-`main` Commits Surveyed**
- `ml-explore/mlx` (`c22548bf9`) — C++ core engine, `mlx.compile`, Metal `steel` GEMM/SDPA/NAX kernels, CUDA kernels, allocator, and `fence.metal`
- `ml-explore/mlx-lm` (`3c5fda5`) — KV/SSM cache hierarchy, `PromptTrie` / `LRUPromptCache`, `generate_step`, multimodal prefix hashing
- `flashinfer-ai/flashinfer` (`c1f3e300ca`) — Occupancy-exact split-KV planners, Blackwell PDL barriers, XOR-walked SMEM, sort-free `AIR Top-P`, fused QK-Norm+RoPE
- `sgl-project/sglang` (`ab7b96e111`) — `KvVmmArena` (`cuMemMap` / GB300), `MambaCheckpointPool` (`INT8` CoW radix store), `MLAHostDedupBroadcaster`, `SWAKVPool`
- `vllm-project/vllm` (`53d09200ea`) — NVFP4 `4-over-6` KV-cache quantization, `-0.0` Lamport MNNVL all-reduce, 4-way fused `qknorm_rope_cache_kernel`, hybrid `KVCacheCoordinator`

**Deduplication Guarantee**: Every mechanism, formula, threshold, and hardware/compiler hazard in this document was verified absent from `mlx-core-findings.md`, `mlx-lm-findings.md`, `sota-ecosystem-findings.md`, and `cross-pollination-mlx-core.md`. Why commit-history searches missed them: they either landed inside baseline architecture drops (`steel`, `v1/core`, initial NAX / Blackwell file additions) or use domain-internal naming (`has_backing_rows`, `dynamic_roll`, `4over6`, `cake_softmax_ld_ordered`, `negZero`) invisible to standard keyword queries.

**Taxonomy Key**
- **`[Common]`**: Hardware-agnostic optimization law, data structure, or numerical/graph algorithm portable across runtimes.
- **`[Platform-Specific: <target>]`**: Tied to hardware ISA, memory model, compiler, or driver behavior on `cuda-nvidia`, `apple-silicon-metal`, `amd-rocm-hip`, `vulkan-intel-xpu-webgpu`, or `mobile-npu-arm-cpu`.

---

## Summary Matrix of 24 Net-New Tip-of-`main` Blind Spots

| # | Optimization / Hazard | Source Citation | Scope | Primary Win / Failure Prevented |
|---|---|---|---|---|
| 1 | Zero-SMEM Direct-Device NAX GEMM + Overlapping Edge-Tile Shift + 4-Step Lockstep Barrier + Intra-TG `KS` Split-K | `mlx` `steel_gemm_thin_nax.h:16-180` | `[Platform-Specific: apple-silicon-metal]` + `[Common]` | `0 B` SMEM for `KS=1`, full aligned TensorOps on unaligned `M/N` tails, L1/SLC lockstep coherence, single-launch `<=16 KB` split-K |
| 2 | Flattened 1D K-Partition-Major Split-K Grid + Classic Split-K Partition Formula | `mlx` `matmul.cpp:515-560, 789-794` | `[Common]` + `[Platform-Specific: apple-silicon-metal]` | Defeats opaque GPU driver 2D/3D rasterization order that destroys software L2 swizzling |
| 3 | Apple Die-Suffix (`p`/`g`/`s`/`c`/`d`) Tile/Swizzle Routing + Clamped `src[valid ? off : 0]` Loader + `simdgroup_matrix` Quad Ownership | `mlx` `matmul.cpp:84-305`, `loader.h:73-117`, `mma.h:47-52` | `[Platform-Specific: apple-silicon-metal]` + `[Common]` | Per-die SLC aspect matching; branchless OOB vector loads without faults; zero-SMEM epilogues |
| 4 | Intra-Threadgroup Split-`D` (`WN=2`, `D=256/512`) via 3-Way `KV_smem` Union + Base-2 `exp2` Pre-Scaling + 4-Zone SWA/Causal Loop + Partial `TD` Unroll | `mlx` `steel_attention.h:112-420`, `steel_attention_nax.h:117-295` | `[Common]` + `[Platform-Specific: apple-silicon-metal]` | Solves `D=256/512` SRAM/register cliff inside 1 TG (`0 B` extra SMEM); 1-cycle `exp2`; branch-free interior KV tiles; interleaved load/MMA scheduling |
| 5 | Chunked KV-Cache Backing-Pitch Widening (`has_backing_rows`: `kL -> kLp`) | `mlx` `scaled_dot_product_attention.cpp:269-292` | `[Common]` + `[Platform-Specific: apple-silicon-metal]` | Turns unaligned causal KV slices into `align_K = true` hardware vector/NAX loads using pre-allocated cache slack |
| 6 | Non-Power-of-Two Head-Dim Zero-Padding (`D = 72, 80 -> 96`) Retaining Unpadded Scale | `mlx` `scaled_dot_product_attention.cpp:443-507` | `[Common]` + `[Platform-Specific: apple-silicon-metal]` | Unlocks hardware matrix engines (NAX/TensorCore) for `D=72/80` encoders while keeping exact softmax math |
| 7 | Blocked `D = 512` Absorbed-MLA Self-Attention Prefill (`block_rows = 256` + Causal Column Truncation + GQA-Folded GEMM + Triangle-Only Mask) | `mlx` `scaled_dot_product_attention.cpp:24-36, 101-235`, `sdpa_blocked.h:1-46` | `[Common]` + `[Platform-Specific: apple-silicon-metal]` | Prevents catastrophic `D=512` register spills on 32 KiB SRAM GPUs while saving ~50% causal GEMM FLOPs and reusing 3 scratch buffers |
| 8 | Dinic Max-Flow / Min-Cut Activation Checkpointing (`bytes` vs `2*bytes`, View Ban, Per-Reader Clone) + Compiled Buffer Donation | `mlx` `compile/recompute.cpp:15-315`, `compiled.cpp:104-160` | `[Common]` | Bandwidth-optimal forward/backward cut; prevents view-fusion breaks; zero-malloc elementwise buffer reuse |
| 9 | Userspace Unified-Memory Spin-Fences (`MLX_METAL_FAST_SYNCH=1`) via `#pragma METAL internals : enable` (`thread_scope_system`) | `mlx` `fence.cpp:12-139`, `fence.metal:1-48` | `[Platform-Specific: apple-silicon-metal]` | Bypasses kernel `MTLEvent` latency for CPU/`jaccl`-RDMA <-> GPU handoffs with true system-coherent visibility |
| 10 | Metal Allocator `0.95x` vs `1.5x` Dual Working-Set Hysteresis, Resource-Cap GC & Paravirtual VM `MTLHeap` Disable | `mlx` `allocator.cpp:56-75, 134-140` | `[Platform-Specific: apple-silicon-metal]` | Prevents OS page-thrashing before hard cap; avoids macOS VM `Apple Paravirtual device` heap bugs |
| 11 | Multimodal Prefix-Cache Collision Immunity via Negative 60-Bit SHA-256 Token-ID Substitution (`_make_vision`) | `mlx-lm` `server.py:187-205` | `[Common]` | Prevents silent VLM KV-cache poisoning when distinct same-resolution images produce identical `<image_pad>` token runs |
| 12 | `LRUPromptCache` Bidirectional `PromptTrie` (`longer` $O(1)$-Trim Hit + Subsumed Ancestor Pruning + 3-Tier Role Eviction) | `mlx-lm` `models/cache.py:1530-1735` | `[Common]` | Turns branch edits/regenerations into $O(1)$ trim hits; eliminates redundant prefix copies; shields `system` prompts from `assistant` churn |
| 13 | `BatchKVCache` / `BatchRotatingKVCache` Right-to-Left Padding Roll (`dynamic_roll`) + `mx.depends` Metadata Pinning | `mlx-lm` `models/cache.py:905-965, 1170-1248` | `[Common]` + `[Platform-Specific: apple-silicon-metal]` | Prevents right-pad tokens from evicting valid SWA history during batched chunked prefill; bounds lazy metadata graphs |
| 14 | `generate_step` 1-Token Prefill Tail Handoff (`remaining - 1`) + 1-Step-Ahead `mx.async_eval` Pipeline + `n % 256` GC | `mlx-lm` `generate.py:424-472` | `[Common]` + `[Platform-Specific: apple-silicon-metal]` | Avoids `[B, step, V]` prefill logit materialization; hides Python/CPU dispatch latency behind GPU decode |
| 15 | Occupancy-Exact Binary-Search Split-KV Planner + Static CUDAGraph Split-KV Invariant | `flashinfer` `attention/scheduler.cuh:73-348`, `heap.h:30-63` | `[Platform-Specific: cuda-nvidia]` + `[Common]` | Queries exact active CTAs/SM and binary-searches minimum KV chunk to fill 1 GPU wave with zero tail; keeps CUDAGraph topology static |
| 16 | Blackwell Programmatic Dependent Launch (`PDL`) `ld.global.nc` Hoisting Hazard Above `griddepcontrol.wait` | `flashinfer` `cake_blackwell_softmax_pdl.cuh:18-36` | `[Platform-Specific: cuda-nvidia]` | Prevents silent data corruption on `sm_90+`/`sm_103a` when `nvcc` hoists `__restrict__` read-only loads above PDL wait |
| 17 | Stateful XOR-Increment Shared-Memory Pointer Walking (`advance_offset_by_column` / `advance_offset_by_row`) | `flashinfer` `permuted_smem.cuh:47-115` | `[Platform-Specific: cuda-nvidia]` + `[Common]` | Replaces per-step `i*stride + (j ^ (i%8))` address math with 1-instruction XOR toggles inside Tensor Core loops |
| 18 | Sort-Free `AIR Top-P` (11-Bit Radix-Twiddled Ping-Pong Filter + `uint64_t` Fixed-Point Deterministic Accumulator) | `flashinfer` `air_top_p.cuh:16-160` | `[Common]` + `[Platform-Specific: cuda-nvidia]` | Finds exact top-$p$ threshold in 2–3 histogram passes without $O(V \log V)$ sort or rejection-loop variance; bit-exact deterministic mode |
| 19 | Decoupled Copy-on-Write `INT8` Per-`(Head, K-Channel)` Radix Store for Linear Attention (`MambaCheckpointPool`) | `sglang` `mamba_checkpoint_pool.py:15-140` | `[Common]` | $2\times$ Mamba/GDN/KDA Radix cache capacity with higher fidelity than `FP8 E4M3` via decay-aligned `INT8` single-round quantization |
| 20 | TP Rank-0 Host-RAM Deduplication + Dedicated NCCL Layerwise Broadcast for Replicated MLA/DSA Caches | `sglang` `mla_host_dedup.py:1-130` | `[Common]` + `[Platform-Specific: cuda-nvidia]` | Cuts host DRAM footprint and PCIe traffic by `TP_size` ($8\times$) for replicated MLA latents & DSA indexer keys |
| 21 | `KvVmmArena` (`256 GiB` VA + `no_split=True` `MemPool` + `32 MiB` VA Slack + GB300 Full-Handle Quirk) & RL-Safe `SWAKVPool` | `sglang` `kv_vmm_backing.py:24-150`, `swa_memory_pool.py:53-150` | `[Platform-Specific: cuda-nvidia]` | Absorbs PyTorch `~20 MiB` allocator rounding in free VA; prevents `cuMemMap` failure on GB300; enables full SWA unmap for colocated RL |
| 22 | NVFP4 `4-over-6` (`FOUR_OVER_SIX`) Dual-Scale MSE Search + Pre-Swizzled Contiguous TMA Page Layout | `vllm` `nvfp4_kv_cache_kernels.cu:4-142` | `[Platform-Specific: cuda-nvidia]` + `[Common]` | Tests `vecMax/6` vs `vecMax/4` in registers to stop single outliers from crushing 15 interior `E2M1` KV lanes; zero-permute `SM100` TMA loads |
| 23 | Triple-Buffered IEEE-754 `-0.0` Sentinel Lamport All-Reduce + FTZ Subnormal Deadlock Guard | `vllm` `mnnvl_lamport.cuh:17-160` | `[Platform-Specific: cuda-nvidia]` + `[Common]` | Eliminates pre-all-reduce NVLink barrier; avoids infinite poll deadlock caused by FTZ matching negative subnormals to `-0.0f` |
| 24 | 4-Way Fused `qknorm_rope_cache_kernel` (Quotient-Reuse Modulo, Bit-Shift Paging) + `KVCacheCoordinator` LCM & Sparse Retention | `vllm` `fused_qknorm_rope_cache_kernel.cu:28-160`, `kv_cache_coordinator.py:29-154` | `[Common]` + `[Platform-Specific: cuda-nvidia]` | Collapses 4 decode ops into 1 kernel with zero `int64` `%`/`/`; unifies Full+SWA+Mamba block pools with semantic-boundary checkpointing |

---

## Part I: `ml-explore/mlx` (`c22548bf9`) — Core Kernel, Compiler & Runtime Blind Spots

### 1. `steel_gemm_thin_nax.h`: Zero-SMEM Direct-Device TensorOps, Overlapping Edge-Tile Shift, 4-Step Cache Lockstep & Intra-TG Split-K
- **Citation**: `mlx/backend/metal/kernels/steel/gemm/kernels/steel_gemm_thin_nax.h:16-180`
- **Taxonomy**: `[Platform-Specific: apple-silicon-metal]` (direct-device `mpp::tensor_ops::matmul2d` & `mem_none` lockstep barrier) + `[Common]` (overlapping boundary tile shift & intra-CTA split-K)
- **Mechanism**:
  1. **Zero-SMEM Direct-Device `B` Streaming (`:72-122`)**: Holds a `TSM x BK` (`BK = 64`) slice of `A` in cooperative registers (`op.get_left_input_cooperative_tensor<T, T, AccumType>()`) and passes a `metal::tensor_inline` view over **device memory `B` directly into `op.run(Areg, b, Dacc)`**—using **0 bytes of threadgroup memory** when `KS == 1`.
  2. **Overlapping Boundary Tile Shift ("Move-Back-Inside", `:54-62`)** `[Common]`:
     ```cpp
     if (!align_M && m_off + TSM > M && M >= TSM) { m_off = M - TSM; }
     if (!align_N && n_off + TSN > N && N >= TSN) { n_off = N - TSN; }
     const bool inside = (align_M || m_off + TSM <= M) && (align_N || n_off + TSN <= N);
     ```
     Whenever `M >= TSM` and `N >= TSN`, unaligned tail tiles shift their start coordinate backward so `[m_off, m_off + TSM)` stays 100% in-bounds (`inside == true`), avoiding slow masked `slice` TensorOps (`vA`/`vB`) completely! Overlapping elements in `D` (`beta == 0`) are deterministically overwritten with identical values (`KS == 1` writes directly from registers).
  3. **4-Step Execution-Only Cache-Coherence Lockstep Barrier (`:117-120`)** `[Platform-Specific: apple-silicon-metal]`:
     ```cpp
     if ((it & 3) == 0) { threadgroup_barrier(mem_flags::mem_none); }
     ```
     Because `B` streams directly from device memory without threadgroup staging barriers, simdgroups could drift tens of `K`-iterations apart and thrash L1/SLC cache lines. Issuing a **zero-fence execution barrier (`mem_flags::mem_none`) every 4 `K` steps** keeps simdgroups temporally locked in `K` at near-zero synchronization cost.
  4. **Single-Launch Intra-Threadgroup `KS` Split-K (`:131-180`)** `[Common]`: When `KS > 1`, `KS` groups of `SM x SN` simdgroups split `K` *inside one threadgroup* and tree-reduce FP32 partials in `<= 16 KB` (`4096` floats) of threadgroup memory—eliminating global `C_split` workspace allocation and the second reduction kernel launch.

### 2. Flattened 1D K-Partition-Major Split-K Grid to Defeat Hardware 2D Rasterizers + Classic Split-K Formula
- **Citation**: `mlx/backend/metal/matmul.cpp:515-560, 789-794`
- **Taxonomy**: `[Common]` (1D grid flattening against driver 2D rasterizers) + `[Platform-Specific: apple-silicon-metal]` (tile/partition formulas)
- **Mechanism**:
  - In `steel_gemm_splitk_axpby_nax` (`matmul.cpp:789-794`), instead of launching a 3D `(tn, tm, split_k_partitions)` grid, MLX flattens the grid to **strictly 1D**:
    `MTL::Size(tn_swizzled * tm_swizzled * split_k_partitions, 1, 1)` in `[Partition0: MxN tiles][Partition1: MxN tiles]...` order. As the inline comment warns, a 2D/3D `MTL::Size` triggers opaque GPU hardware/driver 2D locality rasterization that scrambles software `swizzle_log` tile ordering and degrades SLC hit rates.
  - Classic non-NAX Split-K formula (`matmul.cpp:544-557`): shrinks `bm` or `bn` from `32 -> 16` when `M < 40` or `N < 40`, and sets:
    `split_k_partitions = min(max(2, next_power_of_2((K / 16) / (ceil(M / 32) * ceil(N / 32)))), 32)`.

### 3. Apple Die-Suffix (`p`/`g`/`s`/`c`/`d`) GEMM Dispatch, Branchless `src[valid ? off : 0]` Tile Clamping & `simdgroup_matrix` Quad Layout
- **Citation**: `mlx/backend/metal/matmul.cpp:84-225, 297-305`, `steel/gemm/gemm.h:145-148`, `steel/gemm/loader.h:73-117`, `steel/gemm/mma.h:47-52`
- **Taxonomy**: `[Platform-Specific: apple-silicon-metal]` + `[Common]` (branchless clamped safe load)
- **Mechanism**:
  1. **Die-Tier Suffix Specialization (`matmul.cpp:84-225, 297-305`)**: Reads the trailing character of `d.get_architecture()` (`'p'` = iPhone, `'g'` = Base M-series, `'s'` = Pro, `'c'` = Max, `'d'` = Ultra). On NAX, Pro/Max use `128x128` (`bk = 64` when `K >= 8192 && K > M + N`, else `bk = 256`), whereas Ultra (`'d'`) switches to **asymmetric `128x64` (`N > M`) vs `64x128` (`M >= N`)** (`64x64` when `M, N <= 2048`) to double threadgroup count across dual-die Ultra GPUs, paired with 2D Morton/slab swizzling (`swizzle_log = 2` on Pro/Max/Ultra when `N >= M`, `gemm.h:145-148`).
  2. **Branchless Safe Boundary Loader via `src[0]` Clamping (`loader.h:73-117`)** `[Common]`: In `BlockLoader::load_safe`, if an entire thread lies outside `(src_tile_dim.x <= 0 || src_tile_dim.y <= 0)` it early-zeros SMEM; otherwise, instead of per-element divergent `if` branches, every lane executes an unconditional load `tmp_val[j] = src[tmp_idx[j] ? i * src_ld + j : 0]`—clamping OOB lanes to `src[0]` (guaranteed mapped and L1-hot!)—followed by predicated selection `tmp_idx[j] ? tmp_val[j] : T(0)`.
  3. **Exact `simdgroup_matrix<T, 8, 8>` Quad-Lane Ownership (`mma.h:47-52`)**: Documents undocumented Apple `simdgroup_matrix` register coordinates (`qid = simd_lane_id / 4; fm = (qid & 4) + ((simd_lane_id / 2) % 4); fn = (qid & 2) * 2 + (simd_lane_id % 2) * 2` — 2 contiguous columns per thread), enabling zero-SMEM elementwise epilogues and in-register online softmax.

### 4. Prefill `steel_attention` & `steel_attention_nax`: Intra-Threadgroup Split-`D` (`WN=2`) via 3-Way `KV_smem` Union, Base-2 `exp2` Scaling, 4-Zone Mask Skipping & Partial `TD` Unroll
- **Citation**: `mlx/backend/metal/kernels/steel/attn/kernels/steel_attention.h:112-420`, `steel_attention_nax.h:117-295`, `scaled_dot_product_attention.cpp:255-265`
- **Taxonomy**: `[Common]` (intra-CTA Split-`D` SMEM score aliasing, base-2 `exp2` pre-scaling, 4-zone SWA/causal bounds) + `[Platform-Specific: apple-silicon-metal]` (`unroll_count(4)`)
- **Mechanism**:
  1. **Intra-Threadgroup Split-`D` (`WN = 2` on `D = 256`, `WN = 4` on `D = 512` NAX) via 3-Way `KV_smem` Aliasing (`steel_attention.h:168-174, 233-264, 319-363`, `scaled_dot_product_attention.cpp:259-260`)** `[Common]`:
     - Cross-CTA Split-`D` fails (as seen in TensorFold `8b915810`) because global score reduction requires inter-workgroup barriers. MLX solves `D = 256 / 512` **inside a single threadgroup**: each simdgroup along `WN` (`d_half = simd_group_id % 2`) pins **only `BD / WN` (`128` dims) of `Q` permanently in registers** (`q_in_registers = true`, shrinking `Q_smem` to `[1]` dummy element!).
     - `Ks`, `Vs`, and the cross-simdgroup FP32 partial-score reduction buffer (`threadgroup AccumType* s_xchg = reinterpret_cast<threadgroup AccumType*>(KV_smem)`) **union-alias the exact same `KV_smem` allocation** across non-overlapping barriers (`load Ks` $\rightarrow$ compute half-$QK^T$ $\rightarrow$ sum across `WN` in `s_xchg` (`KV_smem`) $\rightarrow$ online softmax $\rightarrow$ `load Vs` into `KV_smem` $\rightarrow$ accumulate half-$O$). Zero extra threadgroup bytes!
  2. **Base-2 `exp2` Softmax, Sink, and Additive-Mask Pre-Scaling (`steel_attention.h:204, 307, 405`, `steel_attention_nax.h:118, 158, 366`)** `[Common]`: Pre-multiplies `scale`, `sinks[q_head]` (and additive float `mask` values) by `M_LOG2E_F` (`1.44269504089f`, stored in scalar `metal::uniform<float>` on NAX) so all online-softmax exponentials execute as single-cycle hardware SFU `fast::exp2(score - max_score)`.
  3. **Analytical 4-Zone Causal + Sliding-Window Loop Partitioning (`steel_attention.h:112-160, 368-395`)** `[Common]`: Analytically computes `kb_start`, `kb_win_lo`, `kb_min_causal`, `kb_win_hi`, and `kb_lim` before the KV loop, advancing `K` and `V` pointers directly to `kb_start` and executing **zero per-element mask predicates** on interior blocks `kb in [kb_win_lo, min(kb_min_causal, kb_win_hi))`.
  4. **Compiler-Guided Partial Head-Dim Unroll (`steel_attention_nax.h:254-258`)** `[Platform-Specific: apple-silicon-metal]`: Uses `#pragma clang loop unroll_count(4)` on the `id < TD` loop instead of full unrolling, preventing the Metal LLVM backend from hoisting all `TD` NAX loads ahead of the MMA chain at `BD = 128` (reducing register live-ranges and overlapping loads with MMAs).

### 5. Chunked KV-Cache Backing-Pitch Widening (`has_backing_rows`: `kL -> kLp`)
- **Citation**: `mlx/backend/metal/scaled_dot_product_attention.cpp:269-292`
- **Taxonomy**: `[Common]` (over-allocated KV buffer stride/capacity inspection) + `[Platform-Specific: apple-silicon-metal]`
- **Mechanism**:
  - `mlx-lm`'s `KVCache` allocates KV storage in `step = 256` chunks and passes sliced views `keys[..., :offset, :]` where `kL = offset` is rarely a multiple of `bk = 32`—normally forcing `align_K = false` (predicated `load_rows` + tail-column masking).
  - When `split_d && do_causal && !mask && (kL % bk != 0)`, `sdpa_full_self_attention_nax` saves the true causal diagonal offset `qL_off = kL - qL`, computes `kLp = 32 * ceil(kL / 32)`, and checks `has_backing_rows(k, kLp) && has_backing_rows(v, kLp)` by verifying that `row0 + kLp <= st[1] / st[2]` (stays within the head's row pitch) and `offset + end * itemsize <= buffer_size()`.
  - If backed, it **widens `kL = kLp` (`align_K = true`)**! Because `qL_off` still anchors the true diagonal (`r < c`), causal masking automatically zeroes out the uninitialized slack rows `[kL_orig, kLp)` while hardware NAX loads run 100% aligned!

### 6. Non-Power-of-Two Head-Dim Zero-Padding (`D = 72, 80 -> 96`) Retaining Unpadded Scale
- **Citation**: `mlx/backend/metal/scaled_dot_product_attention.cpp:443-507`
- **Taxonomy**: `[Common]` + `[Platform-Specific: apple-silicon-metal]`
- **Mechanism**:
  - Hardware matrix attention kernels only instantiate `D in {64, 96, 128, 256, 512}`, stranding `D = 72` or `D = 80` models (common in multimodal vision encoders and hybrid architectures) on slow fallback paths.
  - Controlled by `MLX_SDPA_PAD_HEAD_DIM` (enabled by default when `qL >= 512 && kL >= 512 && !do_causal && !mask && !sinks && lse == nullptr`), MLX zero-fills temporary `[..., 96]` buffers, copies `Q, K, V` via `CopyType::GeneralGeneral`, invokes `sdpa_full_self_attention_nax` at `D = 96` **retaining the caller's original `1 / sqrt(72)` or `1 / sqrt(80)` scale** (zeroed lanes contribute `0` to $QK^T$ and $PV$), and slices `[..., :D]` back into `o`.

### 7. Blocked `D = 512` Absorbed-MLA Self-Attention Prefill (`sdpa_full_self_attention_blocked`)
- **Citation**: `mlx/backend/metal/scaled_dot_product_attention.cpp:24-36, 101-235`, `mlx/backend/metal/kernels/sdpa_blocked.h:1-46`
- **Taxonomy**: `[Common]` (ring-buffered causal-truncated blocked GEMM attention) + `[Platform-Specific: apple-silicon-metal]`
- **Mechanism**:
  - On pre-NAX Apple GPUs (`!is_nax_available()`, M1–M4) with 32 KiB threadgroup memory, `D_qk = 512, D_v = 512` (DeepSeek absorbed MLA prefill!) overflows FlashAttention SRAM/registers when `qL >= 1024 && do_causal`.
  - Instead of spilling or materializing an $O(qL \cdot kL)$ score matrix, `sdpa_full_self_attention_blocked` allocates **three fixed-size ring buffers once** (`q_buffer[B, H, 256, 512]`, `score_buffer[B, H, 256, kL]`, `out_buffer[B, H, 256, 512]`), aliases sub-views per iteration via zero-malloc `copy_shared_buffer`, and steps `q_offset += 256`:
    1. **Causal Column Truncation (`:152`)**: `columns = min(kL, kL - qL + q_offset + rows)`—truncates `K` and `V` columns right of the block's causal diagonal inside `steel_matmul`, cutting GEMM FLOPs and softmax bandwidth by **~50%** across causal prefill!
    2. **GQA-Folded Dense GEMM (`:160-177`)**: Folds GQA ratio (`gqa = 128` in MLA!) into GEMM `M = gqa * rows` (`B * kvH` batches), hitting peak large-`M` Steel GEMM efficiency.
    3. **Diagonal-Triangle-Only Mask Kernel (`sdpa_blocked.h:15-43`)**: Launches a tiny `[rows, total_rows]` grid (`256` wide, not `kL` wide!) writing `-inf` only to the trailing `256 x 256` diagonal triangle (`columns - tile_rows + column`), followed by in-place `block_softmax_precise` (`columns <= 4096`) or `looped_softmax_precise`.

### 8. Dinic Max-Flow / Min-Cut Activation Checkpointing (`compile_recompute`) & Compiled Buffer Donation
- **Citation**: `mlx/compile/recompute.cpp:15-315`, `mlx/backend/common/compiled.cpp:104-160`
- **Taxonomy**: `[Common]`
- **Mechanism**:
  1. **Bandwidth-Weighted Dinic Min-Cut (`recompute.cpp:15-315`)**: `mlx.compile` includes a built-in iterative (non-recursive, stack-safe for deep graphs) **Dinic max-flow solver (`MaxFlow`)** splitting each forward node `i` into `(in = 2*i, out = 2*i + 1)`:
     - Edge capacity `in -> out` is **`bytes`** if `written_anyway == true` (non-fusable op like `matmul`, or read by a non-fusable forward consumer, so forward DRAM write already happens and keeping it only costs 1 backward read) vs **`2 * bytes`** if purely fusable (keeping it forces both a forward DRAM write and a backward DRAM read!).
     - **View-Boundary Prohibition (`fuses_into_backward`, `:205-213`)**: Forbids recomputing nodes read across `is_view` (transpose, reshape, broadcast) in backward because post-transpose copies break elementwise fusion and post-broadcast copies redundantly recompute scalars/vectors once per broadcast element!
     - **Per-Consumer Private Subgraph Cloning (`:297`)**: Clears `copies.clear()` before rewriting each backward consumer so *every* backward fused kernel gets its own private copy of recomputed elementwise ops rather than creating a shared multi-reader node that `compile_fuse` would materialize back to DRAM!
  2. **Zero-Malloc Compiled Buffer Donation (`compiled.cpp:104-160`)**: `compiled_allocate_outputs` checks `in.itemsize() == outputs[o].itemsize() && !is_scalar(in) && in.is_donatable() && !is_constant(i)` (plus `in.flags().row_contiguous` on strided paths) and aliases output storage directly onto dead input buffers via `copy_shared_buffer`.

### 9. Userspace Unified-Memory Spin-Fences (`MLX_METAL_FAST_SYNCH=1`) via `#pragma METAL internals : enable` (`thread_scope_system`)
- **Citation**: `mlx/backend/metal/fence.cpp:12-139`, `mlx/backend/metal/kernels/fence.metal:1-48`
- **Taxonomy**: `[Platform-Specific: apple-silicon-metal]`
- **Mechanism**:
  - Standard `Fence` uses `MTLSharedEvent` (`MTLEvent`), incurring macOS XPC/IOKit kernel wakeups on every CPU (`jaccl` Thunderbolt RDMA!) $\leftrightarrow$ GPU stream handoff.
  - When `MLX_METAL_FAST_SYNCH=1` (on Metal 3+ / macOS 15+), `FenceImpl` allocates a 4-byte unified-memory `uint32_t` buffer: CPU streams busy-spin (`while (f.cpu_value()[0] < value) {}`) while GPU streams launch 1-thread `fence_wait` / `fence_update` kernels.
  - **Critical Hardware Coherence Discovery (`fence.metal:3-48`)**: Public Metal Shading Language only exposes `thread_scope_device` (GPU-internal coherence), which **fails to flush/invalidate GPU L2/SLC lines consistently with CPU/RDMA reads**! MLX enables Apple's private `#pragma METAL internals : enable` to unlock `thread_scope_system = 3` and `volatile coherent(system) device uint*`, and runs an `input_coherent` kernel (`input[index] = input[index]` + `atomic_thread_fence(mem_device, memory_order_seq_cst, thread_scope_system)`) over cross-stream tensors before signaling CPU consumers.

### 10. Metal Allocator `0.95x` vs `1.5x` Dual Working-Set Hysteresis, Resource-Count GC & Paravirtual VM Heap Disable
- **Citation**: `mlx/backend/metal/allocator.cpp:56-75, 134-140`
- **Taxonomy**: `[Platform-Specific: apple-silicon-metal]`
- **Mechanism**:
  - Sets two distinct memory thresholds: `block_limit_ = min(1.5 * max_rec_size, 0.95 * memsize)` (hard allocation ceiling) vs `gc_limit_ = min(0.95 * max_rec_size, block_limit_)` (proactive `BufferCache` eviction watermark), plus a descriptor-table guard (`num_resources_ >= resource_limit_ = 500,000`) so thousands of tiny cached buffers trigger cache GC before exhausting Metal's kernel resource table.
  - Explicitly detects `"Apple Paravirtual device"` (`d->name()`, macOS `Virtualization.framework` guest VMs) and disables `MTLHeap` small-buffer sub-allocation (`use_heaps = false`, `:65-69`) to avoid guest-VM Metal heap corruption/stalls.

---

## Part II: `ml-explore/mlx-lm` (`3c5fda5`) — Serving, Prefix-Trie & Batching Blind Spots

### 11. Multimodal Prefix-Cache Collision Immunity via Negative 60-Bit SHA-256 Token-ID Substitution (`_make_vision`)
- **Citation**: `mlx_lm/server.py:187-205`
- **Taxonomy**: `[Common]`
- **Mechanism**:
  - In VLMs, any two distinct images of the same resolution expand to the **exact same sequence of `<image_pad>` placeholder token IDs**. Keying a prefix/Radix cache solely by `prompt: List[int]` causes catastrophic cross-image KV cache collisions (Image B reuses Image A's visual KV states!).
  - `_make_vision` computes `-1 - int(hashlib.sha256(url.encode()).hexdigest()[:15], 16)` (a deterministic negative 60-bit integer strictly disjoint from non-negative tokenizer IDs `[0, V)`) for each image URL/base64 payload and overwrites every `<image_pad>` slot in `cache_key` with that negative hash ID—giving standard integer-token `PromptTrie` / Radix trees exact multimodal collision resistance with zero structural changes.

### 12. `LRUPromptCache` Bidirectional `PromptTrie`: `longer` $O(1)$-Trim Hits, Subsumed Ancestor Pruning & 3-Tier Role Eviction
- **Citation**: `mlx_lm/models/cache.py:1530-1735`
- **Taxonomy**: `[Common]`
- **Mechanism**:
  1. **Descendant-to-Prefix $O(1)$ Trim Hit (`PromptTrie.search` & `fetch_nearest_cache`, `:1576-1645`)**: Standard prefix caches only match cached sequences *shorter* than the query (`shorter`). `PromptTrie.search` also finds `longer`—the shortest cached descendant extending *beyond* the divergence point! If `common_prefix > len(shorter)` and `can_trim_prompt_cache` holds, `fetch_nearest_cache` copies `longer` and calls `trim_prompt_cache(cache, len(longer) - prefix)` (`offset -= n`, $O(1)$ pointer rewind!), turning user message edits, regenerations, and sibling tree branches into cache hits!
  2. **Subsumed Strict-Prefix Pruning (`insert_cache`, `:1676-1682`)**: Because any trimmable cache can serve all of its own prefixes via $O(1)$ `trim()`, inserting a trimmable sequence immediately executes `self._trie.pop_prefixes(model, tokens)` to evict every strict ancestor cache along its path—eliminating the $O(\text{turns}^2)$ KV memory duplication of multi-turn chat!
  3. **3-Tier Role-Segregated Eviction (`CacheOrder`, `:1598-1616`)**: Segregates LRU queues by `["assistant", "user", "system"]` and pops from tier `i` whenever `len(lru[i]) >= len(lru[i+1])`, preventing rapid `assistant` generation churn from evicting shared `system` prompts.

### 13. `BatchKVCache` & `BatchRotatingKVCache`: Deferred Right-to-Left Padding Roll (`dynamic_roll`) & `mx.depends` Metadata Pinning
- **Citation**: `mlx_lm/models/cache.py:905-965, 1170-1248`
- **Taxonomy**: `[Common]` (`dynamic_roll` ragged-chunk normalization) + `[Platform-Specific: apple-silicon-metal]` (`mx.depends` lazy-graph bounding)
- **Mechanism**:
  - When prefilling ragged batches in chunks, sequences are left-aligned at the start (`left_padding`) but shorter prompts carry trailing `right_padding` in their final chunk. Leaving `right_padding` at the right edge breaks uniform `S = 1` batched decode (`_idx` misalignment) and, in `BatchRotatingKVCache`, causes padding tokens to **evict valid sliding-window tokens**!
  - `finalize()` (`:956-963, 1261-1267`) runs `dynamic_roll(keys, roll[:, None], axis=2)` (`idx = (arange(n) - shifts) % n; take_along_axis`), cyclically rolling each sequence's valid tokens right to align flush against `_idx` while transferring `right_padding` into `self.left_padding += roll; self.offset -= roll`.
  - **Lazy Metadata Graph Bounding (`:1197, 1244`)**: Calls `self.keys = mx.depends(self.keys, (self.left_padding, self.offset))` so evaluating `self.keys` forces MLX's lazy evaluator to materialize `left_padding` and `offset` in the same command buffer, preventing thousands of unevaluated `offset + 1` nodes from accumulating across long decode runs.

### 14. `generate_step`: Single-Token Prefill Tail Handoff (`remaining - 1`), 1-Step-Ahead `mx.async_eval` Pipeline & `n % 256` Cache GC
- **Citation**: `mlx_lm/generate.py:424-472`
- **Taxonomy**: `[Common]` (tail-token logit avoidance) + `[Platform-Specific: apple-silicon-metal]` (`async_eval` + `256`-step `clear_cache`)
- **Mechanism**:
  - **Prefill Tail Reservation (`:425-427`)**: Loops `while total_prompt_tokens - prompt_processed_tokens > 1:` with `remaining = (total_prompt_tokens - prompt_processed_tokens) - 1`, evaluating only `[c.state for c in prompt_cache]` (`mx.clear_cache()` per chunk) and **never computing vocab logits/logsumexp on prefill chunks**; the final prompt token flows into `_step()` to produce the first sampled token cleanly.
  - **1-Step-Ahead `mx.async_eval` + `256`-Step GC (`:454-471`)**: Queues `next_y, next_logprobs = _step(y); mx.async_eval(next_y, next_logprobs)` *before* `yield y.item()` (which blocks on the *previous* step's `y`), overlapping Python/tokenizer/HTTP streaming with the next full GPU forward pass, and calls `mx.clear_cache()` every `n % 256 == 0` tokens—exact lockstep with `KVCache.step = 256` reallocation boundaries so orphaned `256`-step buffers are reclaimed immediately.

---

## Part III: `flashinfer` (`c1f3e300ca`), `sglang` (`ab7b96e111`) & `vllm` (`53d09200ea`) — SOTA Ecosystem Blind Spots

### 15. FlashInfer: Occupancy-Exact Binary-Search Split-KV Planner & Static CUDAGraph Split-KV Invariant
- **Citation**: `flashinfer-ai/flashinfer` `include/flashinfer/attention/scheduler.cuh:73-348`, `include/flashinfer/attention/heap.h:30-63`
- **Taxonomy**: `[Platform-Specific: cuda-nvidia]` (`cudaOccupancyMaxActiveBlocksPerMultiprocessor` & CUDAGraph invariant) + `[Common]` (binary-search wave-packing + `MinHeap` CTA balancer)
- **Mechanism**:
  - Fixed split-K heuristics (`split_k = 32` or `block_kv = 256`) suffer severe wave quantization on ragged batches. `BatchDecodeWithPagedKVCacheWorkEstimationDispatched` (`scheduler.cuh:150-289`) queries **exact runtime CTA capacity** `max_grid_size = num_blocks_per_sm * num_sm` via `cudaOccupancyMaxActiveBlocksPerMultiprocessor`:
    1. If `batch_size * gdy >= max_grid_size`, sets `split_kv = false` immediately (1-wave saturated without split-KV overhead).
    2. Otherwise runs **`PartitionPagedKVCacheBinarySearchMinNumPagePerBatch` (`:74-99`)** with lower bound `max(128 / page_size, 1)` to binary-search the *smallest* `max_num_pages_per_batch` where $\sum_i \lceil \text{pages}_i / \text{chunk} \rceil \cdot g_{dy} \le \text{max\_grid\_size}$, packing ragged KV lengths into **exactly 1 full GPU wave** (and using `MinHeap` in `heap.h:30-63` to greedily assign ragged tiles onto persistent CTAs by minimum accumulated cost).
  - **CUDA Graph Topology Invariant (`:278-284, 338-344`)**: When `!enable_cuda_graph && new_batch_size == batch_size`, sets `split_kv = false` to skip the merge kernel; when `enable_cuda_graph == true`, **unconditionally forces `split_kv = true`** so captured graph nodes remain invariant across dynamic KV lengths! Also documents a critical CUDA API trap (`:316-318`): for max-SMEM MLA Cute SM80 kernels, `cudaOccupancyMaxActiveBlocksPerMultiprocessor` can spuriously return `0` before `cudaFuncSetAttribute`, requiring a manual `num_blocks_per_sm = 1` override.

### 16. FlashInfer: Blackwell Programmatic Dependent Launch (`PDL`) `ld.global.nc` Hoisting Hazard
- **Citation**: `flashinfer-ai/flashinfer` `include/flashinfer/cake_blackwell_softmax_pdl.cuh:18-36`
- **Taxonomy**: `[Platform-Specific: cuda-nvidia]` (`sm_90+` / `sm_103a` / `sm_107a` PDL)
- **Mechanism / Trap**:
  - Hopper/Blackwell Programmatic Dependent Launch (`PDL`) launches a consumer grid before the producer grid finishes, synchronizing producer memory writes at `griddepcontrol.wait`.
  - **Silent Corruption Trap**: If the consumer kernel reads a producer-written buffer through a `const float* __restrict__` pointer that the consumer never writes, `nvcc` compiles the access to **`ld.global.nc` (non-coherent read-only cache) and hoists the load ABOVE `griddepcontrol.wait`** into the overlapped preamble—reading uninitialized/stale producer data!
  - **Fix (`cake_softmax_ld_ordered`, `:32-36`)**: Wrap producer-dependent loads in `asm volatile("ld.global.f32 %0, [%1];" : "=f"(value) : "l"(address) : "memory");` so `nvcc` neither emits `.nc` nor hoists across `griddepcontrol.wait`.

### 17. FlashInfer: Stateful XOR-Increment Shared-Memory Pointer Walking
- **Citation**: `flashinfer-ai/flashinfer` `include/flashinfer/permuted_smem.cuh:47-115`
- **Taxonomy**: `[Platform-Specific: cuda-nvidia]` + `[Common]` (XOR-swizzled SRAM traversal)
- **Mechanism**:
  - Bank-conflict-free 128B/64B swizzled SMEM (`i * stride + (j ^ (i % 8))` in `uint4` units) normally costs shifts, masks, XORs, and fused multiply-adds on every `ldmatrix` / MMA step.
  - `smem_t::advance_offset_by_column` and `advance_offset_by_row` (`:85-115`) compute `get_permuted_offset` **once** at tile entry, then walk across columns and rows using **stateful constant-XOR increments**:
    - `k128B`, `step_size == 4`: `(offset ^ 0x4) + (step_idx % 2 == 1) * 8`
    - `k128B`, `step_size == 2`: `(offset ^ (0x2 + 0x4 * (step_idx % 2 == 1))) + (step_idx % 4 == 3) * 8`
    - `k128B` row step `step_size == 4`: `(offset ^ 0x4) + 4 * row_stride`
    Since `step_idx` is `#pragma unroll`ed at compile time, every step compiles to a **single immediate `XOR` (plus constant add on wrap)**—cutting integer address-generation pressure inside Tensor Core mainloops.

### 18. FlashInfer: Sort-Free `AIR Top-P` (11-Bit Radix-Twiddled Ping-Pong Histogram + Bit-Exact Deterministic Mode)
- **Citation**: `flashinfer-ai/flashinfer` `include/flashinfer/air_top_p.cuh:16-160`
- **Taxonomy**: `[Common]` (multi-pass radix-bucket top-$p$ selection) + `[Platform-Specific: cuda-nvidia]`
- **Mechanism**:
  - Complements iterative rejection sampling with **AIR Top-P** (adapted standalone from TRT-LLM): finds the exact top-$p$ cutoff threshold and renormalizes in **`NUM_PASSES = ceil(8 * sizeof(T) / 11)` passes** (`2` passes for FP16/BF16, `3` passes for FP32) over `NUM_BUCKETS = 2048` (`BITS_PER_PASS = 11`) radix buckets via `cub::Traits<T>::TwiddleIn`.
  - Pass 0 scans `in` in-place (`outBuf = nullptr`); Pass 1 compacts only the surviving boundary bucket into a tiny ping-pong buffer `buf1 <-> buf2` of size `alignTo(V / (8 * ratio), 256)` (`<3%` of vocab size!), using `alignas(128)` cacheline-isolated atomic counters (`filterCnt`, `finishedBlockCnt`) to prevent L2 atomic false sharing.
  - **`IsDeterministic` Mode (`:45-49, 137-150`)**: Replaces non-associative `float` `atomicAdd` bucket sums with **`uint64_t` / `uint32_t` fixed-point mantissa-shifted integer accumulation (`HisT`)**, guaranteeing 100% bit-identical top-$p$ thresholds across parallel CTA scheduling orders.

### 19. SGLang: Decoupled Copy-on-Write `INT8` Per-`(Head, K-Channel)` Radix Store for Linear Attention (`MambaCheckpointPool`)
- **Citation**: `sgl-project/sglang` `python/sglang/srt/mem_cache/mamba_checkpoint_pool.py:15-140`
- **Taxonomy**: `[Common]`
- **Mechanism**:
  - Recurrent linear-attention states (`[H, d_v, d_k]` in Mamba2, Gated DeltaNet / GDN, Kimi Linear / KDA) are large (~hundreds of KB per layer per cached Radix node), bottlenecking prefix caching on hybrid models.
  - `MambaCheckpointPool` decouples **active running slots** (`MambaPool`, kept at full BF16/FP32 precision) from **idle Radix-tree checkpoints** (`Int8CheckpointStore`, compressed 2x in `INT8`, dequantized copy-on-write into a fresh active slot on cache hit—**never** inside the token-by-token recurrence loop!).
  - **Why `INT8` Beats `FP8 E4M3` + Decay-Aligned Axis + Pre-Division Scale Rounding (`:31-40, 119-135`)**:
    1. Unlike outlier-heavy attention activations, SSM temporal state `S` is roughly uniformly distributed; `INT8` (`QMAX = 127`, 7 mantissa-like bits) beats `FP8 E4M3` (only 3 mantissa bits, wasting 4 bits on exponent) at the identical 1 byte/element!
    2. Reduces `amax` over `d_v` (`dim = -2`, `scale` shape `[L, num_slots, H, 1, d_k]`), aligning per-channel scales with the SSM's per-`k`-channel decay $\text{diag}(\alpha)$.
    3. Rounds `scale = (amax / 127).to(state.dtype)` to storage precision **before** computing `round(state_fp32 / scale.to(float32))`, ensuring quantize and dequantize use the bit-exact same divisor.

### 20. SGLang: TP Rank-0 Host-RAM Deduplication + Dedicated NCCL Layerwise Broadcast for Replicated MLA / DSA Caches
- **Citation**: `sgl-project/sglang` `python/sglang/srt/mem_cache/mla_host_dedup.py:1-130`
- **Taxonomy**: `[Common]` (replicated-KV host deduplication) + `[Platform-Specific: cuda-nvidia]` (NCCL NVLink broadcast)
- **Mechanism**:
  - Under Tensor Parallelism (`tp_size = 8`), DeepSeek MLA compressed KV latents ($c_t^{KV}$) and DSA sparse-indexer keys (`index_k_with_scale_buffer`) are **identically replicated across all attention-TP ranks**. Naive hierarchical host caching writes 8 identical copies over PCIe into CPU RAM!
  - `MLAHostDedupBroadcaster` allocates host KV backing **only on `attn_tp_rank == 0`** (non-source ranks run buffer-less host pools, cutting host RAM and PCIe load by $8\times$), stages `layer_num * chunk_tokens` into a pre-allocated GPU buffer on rank 0, and broadcasts across a dedicated pre-warmed NCCL group over NVLink (`900 GB/s` NVLink $\gg$ `64 GB/s` contested PCIe). Explicitly excludes `MLATokenToKVPoolFP4` (`:49`) because per-rank FP4 scale buffers diverge.

### 21. SGLang: `KvVmmArena` (`256 GiB` VA + `no_split=True` + `32 MiB` Slack + GB300 Full-Handle Quirk) & RL-Safe `SWAKVPool`
- **Citation**: `sgl-project/sglang` `python/sglang/srt/mem_cache/kv_vmm_backing.py:24-150`, `swa_memory_pool.py:53-150`
- **Taxonomy**: `[Platform-Specific: cuda-nvidia]`
- **Mechanism**:
  1. **`KvVmmArena` (`kv_vmm_backing.py:24-123`)**: Reserves `256 GiB` of contiguous virtual address space (`_DEFAULT_RESERVE_BYTES`, free until physically backed) and exposes a `BumpArenaStub` via `torch.cuda.MemPool(..., no_split=True)` so PyTorch hands bump pointers back verbatim. Adds `_PER_BUFFER_VA_SLACK = 32 MiB` per tensor because PyTorch's caching allocator rounds pluggable large-pool requests up by `~20 MiB`—absorbing the rounding entirely in free virtual space (`0 B` physical HBM wasted!).
  2. **NVIDIA GB300 VMM Driver Quirk (`:70-73, 91-95`)**: Explicitly maps one full physical handle per `commit_range` extension (`retain_handle=True`) because **Blackwell GB300 rejects partial-handle `cuMemMap` calls**!
  3. **Colocated RL `SWAKVPool` Unmap Invariant (`swa_memory_pool.py:103-142`)**: Physically separates `full_kv_pool` (`size`) and `swa_kv_pool` (`size_swa`), forcing **both** sub-pools to allocate inside `torch_memory_saver` so `release_memory_occupation(kv_cache)` unmaps 100% of SWA + Full KV memory during colocated RL training phases.

### 22. vLLM: NVFP4 `4-over-6` (`FOUR_OVER_SIX`) Dual-Scale MSE Search & Pre-Swizzled Contiguous TMA Page Layout
- **Citation**: `vllm-project/vllm` `csrc/nvfp4_kv_cache_kernels.cu:4-142`
- **Taxonomy**: `[Platform-Specific: cuda-nvidia]` (`SM100` TMA swizzle & `E2M1`/`E4M3` intrinsics) + `[Common]` (dual-candidate clipping MSE microscaling)
- **Mechanism**:
  1. **`FOUR_OVER_SIX` Store-Time Scale Search (`:74-142`)** `[Common]`: Standard NVFP4 (`E2M1` grid `{0, 0.5, 1, 1.5, 2, 3, 4, 6}`) sets each 16-element block's FP8-E4M3 scale factor to `vecMax / 6.0f`. A single outlier in the `[4, 6]` jump forces a wide scale that quantizes the other 15 normal KV values coarsely! `cvt_warp_fp16_to_fp4_4over6` tests **both `vecMax / 6.0f` and `vecMax / 4.0f`** (round-tripped through `__nv_fp8_e4m3`), computes exact 16-element `round_to_nearest_e2m1` squared reconstruction error across the 2 threads (`__shfl_xor_sync(..., 1)`), and picks the lower-MSE scale—dramatically boosting 4-bit KV attention accuracy at identical decode speed!
  2. **Contiguous TMA Page Layout + Store-Time SM100 Scale Swizzle (`:8-10, 34-48`)** `[Platform-Specific: cuda-nvidia]`: Packs each page as `[K_data | K_scale | V_data | V_scale]` contiguously per head for direct hardware TMA descriptor loads, and pre-permutes scale indices `[T//4, 4, 4, S//4] -> permute(0, 2, 3, 1)` (`swizzle_scale_offset`) on write so Blackwell `SM100` `trtllm-gen` MHA consumes scales directly into Tensor Cores with zero runtime unswizzling.

### 23. vLLM: Triple-Buffered IEEE-754 Negative-Zero (`-0.0`) Lamport All-Reduce & FTZ Subnormal Deadlock Trap
- **Citation**: `vllm-project/vllm` `csrc/mnnvl_lamport.cuh:17-160`
- **Taxonomy**: `[Platform-Specific: cuda-nvidia]` (NVLink / MNNVL multicast) + `[Common]` (in-band sentinel barrier-free all-reduce & FTZ hazard)
- **Mechanism & Critical Trap**:
  - Eliminates the pre-all-reduce cross-GPU barrier on small-token decode (`TP <= 8` NVLink / multi-node MNNVL) by rotating across **3 Lamport workspace buffers pre-filled with IEEE-754 Negative Zero** (`0x80000000U` for FP32, `0x8000U` for FP16/BF16). Senders canonicalize legitimate `-0.0` values to `+0.0` before writing; receivers poll payload words directly until `!isNegZero(val)` while clearing the previous stage's dirty bytes in the background.
  - **FTZ Deadlock Trap (`:128-141`)**: Never test `val == -0.0f` in floating-point! Under GPU Flush-To-Zero (`-ftz=true`), **any negative subnormal activation flushes to `-0.0f`**, matching the sentinel and **permanently deadlocking the spin-poll loop**! Always compare raw integer bit patterns (`__float_as_uint(val) == 0x80000000U` / `uint16_t == 0x8000U`).

### 24. vLLM: 4-Way Fused `qknorm_rope_cache_kernel` (Integer-Division Elimination) & Hybrid `KVCacheCoordinator` LCM + Sparse Retention
- **Citation**: `vllm-project/vllm` `csrc/fused_qknorm_rope_cache_kernel.cu:28-160`, `vllm/v1/core/kv_cache_coordinator.py:29-154` (plus `mlx` `mlx/backend/cuda/gemms/block_mask.cu:16-65`)
- **Taxonomy**: `[Common]` + `[Platform-Specific: cuda-nvidia]`
- **Mechanism**:
  1. **Single-Kernel QKV Split + Per-Head QK-RMSNorm + RoPE + Paged-KV Scatter (+ Optional FP8 Quant) (`fused_qknorm_rope_cache_kernel.cu:28-160`)**: Maps heterogeneous `num_q_heads + 2 * num_kv_heads` across uniform `kThreadsPerHead in {8, 16, 32}` sub-warps (`V` heads bypass norm/RoPE and stream straight into paged `k_cache`/`v_cache`). Eliminates two notorious GPU integer-ALU bottlenecks:
     - **Quotient-Reused Modulo (`:91-97`)**: Computes `token = global_head / total_heads` and `local_head = global_head - token * total_heads` because writing `global_head % total_heads` causes `nvcc` to emit a second slow `int64` software division sequence!
     - **Power-of-Two Slot Shift (`:135-141`)**: Passes `block_size_shift` so production power-of-2 KV blocks compute `block = slot >> block_size_shift; page = slot & (block_size - 1)` instead of `int64` `slot / block_size`! (Compare also `mlx/backend/cuda/gemms/block_mask.cu:16-65`, which passes `Shape`/`Strides` by `__grid_constant__` value and `Contiguous` template specialization to eliminate global descriptor loads and stride math on contiguous block-masked GEMMs.)
  2. **Hybrid `KVCacheCoordinator` LCM Block Alignment & Semantic-Boundary Retention (`kv_cache_coordinator.py:29-154`)** `[Common]`: Unifies `FullAttentionManager`, `SlidingWindowManager`, `MambaManager`, and `CrossAttentionManager` over a single physical `BlockPool` by enforcing `scheduler_block_size = LCM(hash_block_size, group.block_size...)`. Introduces `prefix_cache_retention_interval = 0` (**semantic-boundary retention** via `replay_boundaries`), retaining Mamba/SWA prefix checkpoints **only** at `resend` (`num_prompt_tokens - max(1, lookahead)`) and `num_prompt_tokens` (turn-extension boundary) rather than wasting HBM on unreachable mid-prompt recurrent states!

---

## Net-New Skill Additions Distilled from Tip-of-`main` Survey

1. **`boundary-alignment-without-predication` (`[Common]`)**: Combine **Overlapping Edge-Tile Backward Shift** (`m_off = M - TSM` on write-only outputs, `steel_gemm_thin_nax.h:54-62`), **Over-Allocated KV Backing-Pitch Widening** (`kL -> kLp` keeping true `qL_off`, `scaled_dot_product_attention.cpp:270-291`), **Head-Dim Zero-Padding with Original Scale** (`D=72/80 -> 96`, `:443-507`), and **`src[valid ? off : 0]` Clamped Loads** (`loader.h:101`) to keep TensorOps on 100% aligned fast paths.
2. **`extreme-headdim-attention-hierarchy` (`[Common]` + `[Platform-Specific: apple-silicon-metal, cuda-nvidia]`)**: Two complementary escapes when `D = 256 / 512` (MLA/Gemma) overflows SRAM: (a) **Intra-CTA Split-`D`** (`WN=2/4`) pinning `Q[BD/WN]` in registers and union-aliasing cross-warp FP32 score exchange onto `KV_smem` (`0 B` extra SRAM), and (b) **Ring-Buffered Causal-Truncated Blocked GEMM Attention** (`block_rows = 256`, `columns = min(kL, kL - qL + q_off + rows)`, GQA folded into `M`) when hardware lacks large-tile TensorOps.
3. **`hybrid-and-multimodal-prefix-cache-laws` (`[Common]`)**: Combine **Negative SHA-256 Token Substitution** for VLM `<image_pad>` collision immunity, **Bidirectional Trie $O(1)$-Trim Descendant Reuse + Subsumed-Prefix Pruning**, **Decay-Aligned `INT8` CoW Radix Checkpoints** for Mamba/GDN/KDA states, **Semantic-Boundary (`0`) Retention**, and **TP Rank-0 Host Deduplication + NVLink Broadcast** for replicated MLA/DSA caches.
4. **`gpu-synchronization-and-compiler-ordering-hazards` (`[Platform-Specific: cuda-nvidia, apple-silicon-metal]`)**: Guard against three silent hardware/compiler bugs: (a) `nvcc` hoisting `__restrict__` `ld.global.nc` loads above Blackwell `griddepcontrol.wait` (`PDL`), (b) FTZ flushing negative subnormals to `-0.0f` and deadlocking Lamport sentinel spin-polls, and (c) Metal `thread_scope_device` failing CPU/RDMA unified-memory coherence without `thread_scope_system` (`coherent(system)`).
5. **`microscaled-kv-mse-scale-search` (`[Common]` + `[Platform-Specific: cuda-nvidia]`)**: Use store-time **`4-over-6` dual-candidate (`vecMax/6` vs `vecMax/4`) MSE scale selection** with pre-swizzled `[K_data|K_scale|V_data|V_scale]` TMA page layouts to eliminate outlier dynamic-range collapse in 4-bit (`NVFP4` / `MXFP4`) KV caches.

---

## Part V — `llama.cpp` (`ggml`) & `LiteRT-LM` Tip-of-`main` Survey

# Tip-of-`main` Source-Tree Blind-Spot Survey: `ggml-org/llama.cpp` & `google-ai-edge/LiteRT-LM`

## Scope, Methodology & Deduplication Guarantee

Commit-history mining systematically biases toward **recent deltas** (newly landed kernels, bug fixes, benchmarked PRs) while overlooking **foundational architectural invariants, longstanding bit-tricks, scheduler heuristics, and OS/hardware workarounds** that have quietly anchored tip-of-`main` for months or years—or landed inside large subsystem files without performance keywords in the commit subject.

This document reports **strictly net-new tip-of-`main` source-code optimizations** across:
- **`ggml-org/llama.cpp`** (`origin/master` @ `39e0748777`): `src/llama-*.cpp`, `ggml/src/ggml-alloc.c`, `ggml/src/ggml-backend.cpp`, `ggml/src/ggml-quants.c`, `ggml/src/ggml-cpu/`, `ggml/src/ggml-cuda/`, `ggml/src/ggml-metal/`, `ggml/src/ggml-vulkan/`, `ggml/src/ggml-sycl/`
- **`google-ai-edge/LiteRT-LM`** (`C:\Users\justinchu\.copilot\repos\LiteRT-LM\runtime\`): `framework/resource_management/`, `core/`, `components/`, `executor/`, `executor/npu/`

**Deduplication Baseline**: Every pattern already covered in `llama-cpp-findings.md` (e.g., `bsums` `q8_K`, KleidiAI/SME repacking, CUDA `MMVQ -> MMQ -> cuBLAS` top-level crossovers, 2-phase `STRUCTURAL` + `alloc_dep` graph fusion, PCIe 64B AllReduce, unified recurrent GDN/Mamba2 state cells, `fit-params`), `litert-lm-findings.md` (e.g., `magic_number` prefill bucket rewrite, `PrepareFirst` async double-buffered prefill, NPU double-buffered rotary cache, GPU OpenCL/WebGPU basic pipeline), and `cross-pollination-llama-cpp.md` has been **excluded**. Every finding below is **100% net-new**, carries exact `file:line` citations and code-level quantitative thresholds/formulas, and is tagged `[Common]` vs `[Platform-Specific]` (`[cuda-nvidia]`, `[apple-silicon-metal]`, `[amd-rocm-hip]`, `[vulkan-intel-xpu-webgpu]`, `[mobile-npu-arm-cpu]`).

---

## Summary Matrix of 18 Net-New Tip-of-`main` Blind Spots

| ID | Category Tag | Source Repo | Subsystem & File | Core Mechanism Overlooked by Commit Mining | Key Quantitative Constant / Crossover / Delta |
|---|---|---|---|---|---|
| **BS-01** | `[Common]` | `llama.cpp` | `src/llama-context.cpp`, `ggml-alloc.c` | Dual worst-case `no_alloc` (`PP` + `TG`) graph reservation + split interior best-fit vs expandable tail `reuse_factor` allocator + zero-offset view in-place aliasing | **0 mid-run reallocs**; `reuse_factor = max_size - offset - size`; `n_views == 1 && view_offs == 0` |
| **BS-02** | `[Common]` | `llama.cpp` | `src/llama-batch.cpp` | 3-mode microbatch splitter (`split_simple`, `split_equal`, `split_seq`) with `n_keep_tail` remainder guard & `out_ids` logit permutation tracking | `n_tokens % n_seqs == 0` invariant for SSM/TP/GQA; monotonic `seq_id` check |
| **BS-03** | `[Common]` | `llama.cpp` | `src/llama-kv-cache.cpp` | Persistent ring cursor `head` with free-hole rewind, `n_pad = 256` active-KV quantization, and FA-conditional V-cache layout (`!v_trans` vs `v_trans`) | **`n_pad = 256`** cuts KV view/descriptor updates **256x**; `O(1)` amortized slot search |
| **BS-04** | `[Common]` | `llama.cpp` | `ggml/src/ggml-backend.cpp` | Weight->view->input backend affinity propagation + lookahead cross-split async input prefetch & event pipeline | Overlaps split `s+1` H2D/P2P copy with split `s` device execution |
| **BS-05** | `[Common]` | `llama.cpp` | `src/llama-sampler.cpp` | Maximal-prefix in-graph GPU sampling (`128K` probe), branchless `cumsum->sub->step->sum` inverse-CDF, transactional speculative RNG, single-pass CPU roulette & optimistic `k=256` `top_p` partial sort | **~3x faster** CPU `dist` on 200K vocab; `size > 1024 -> partial_sort(k=256)` avoids $O(V \log V)$ |
| **BS-06** | `[Common]` | `LiteRT-LM` | `resource_manager.cc`, `cached_session.cc` | `LockedLlmExecutor` Copy-on-Write multi-session context sharing + prefix token stripping + multimodal dynamic-patch (`positions_xy`) prefix cache | `ceil(num_patches / shrink_factor)` ViT token accounting; CoW clone only when `step != LongestHandlerTimeStep` |
| **BS-07** | `[Common]` | `LiteRT-LM` | `nvidia_token_table_support.cc`, `lora.cc`, `resource_manager.cc` | Out-of-core `pread` INT2/INT4 disk embedding table (4-hop `Reshape->Mul` scale folding) + cross-signature zero-copy LoRA `TensorBuffer` sharing & inode dedup | **0 B VRAM/RAM** resident vocab table; zero-fill unmatched LoRA inputs avoids recompilation |
| **BS-08** | `[Common]` | `LiteRT-LM` | `thinking_budget_constraint.cc` | Composable $O(1)$-memory `OverlayTokenBitmap` & save-and-restore `OverlayTokenLogitMask` reasoning-budget FSM (`</think>`) | **0 mask copies** across $128\text{K}-256\text{K}$ vocab (`saved = logits[extra_id]`) |
| **BS-09** | `[cuda-nvidia]` | `llama.cpp` | `ggml/src/ggml-cuda/ggml-cuda.cu` | Elastic **32 GiB** CUDA Virtual Memory Management (`cuMemAddressReserve` + monotonic `cuMemMap`) scratch pool | **32 GiB** VA reserve (`128 B` pitch), **0 pointer invalidations / realloc copies** |
| **BS-10** | `[cuda-nvidia]` `[amd-rocm-hip]` | `llama.cpp` | `fattn.cu`, `fattn-mma-f16.cuh`, `fattn-common.cuh` | `VEC` overrides Tensor Cores at $M=1..2$; reverse-`K` loop aliases `tile_K == tile_V` for DeepSeek MLA; `DK >= 320` spill guard; occupancy-queried `<75%` wave Stream-K | `M == 1` (or `M <= 2` quant KV) -> `VEC` unless `GQA > 4 && (DK >= 256 \|\| n_kv >= 8192)`; `<75%` wave -> Stream-K |
| **BS-11** | `[cuda-nvidia]` `[amd-rocm-hip]` | `llama.cpp` | `ggml/src/ggml-cuda/mmq-load-tiles.cuh` | Register-only `__byte_perm` (`prmt.b32`) / `v_perm_b32` 4-byte crossbar LUT for `Q1_0`/`Q2_0` + `dp4a` `+1` stride & `i/(QI8_0/2)` scale skew | **0 B shared-mem LUT**, 4-6 ALU ops per 32 weights, 0 bank conflicts |
| **BS-12** | `[cuda-nvidia]` | `LiteRT-LM` | `nvidia_mtp_drafter_support.cc` | Cross-model target<->MTP zero-copy shared KV + read-only 4D transposed V-cache stride check + multi-row `[1, rows, vocab]` GPU Top-K (`K <= 1024`) | **`K <= 1024`** device candidate extraction across all MTP verify rows simultaneously |
| **BS-13** | `[apple-silicon-metal]` | `LiteRT-LM` | `components/top_k_metal_sampler.mm` | ARM64 hardware exclusive monitor `LDAXR` + `WFE` / `SEV` Metal `CompletionWaiter` + zero-copy `MTLTexture2D` / `kMetalBufferPacked` logits binding | Prevents **15-25% decode regression** on iPhone 15 Pro from iOS XNU P-core -> E-core demotion without spin-throttling |
| **BS-14** | `[apple-silicon-metal]` | `llama.cpp` | `ggml-metal/ggml-metal-common.cpp` | Fuse-first **64-node lookahead** barrier-minimizing DAG re-scheduler (`ggml_metal_graph_optimize_reorder`), M3-Ultra per-type `mul_mv_mma` (`M=2..16`) & zero-SRAM register `FWHT` | `N_FORWARD = 64` lookahead; `mul_mv_mma` at **`M >= 2..6`** (`mul_mm` at `M > 8`); **0 B SRAM** `FWHT` for $N \le 512$ |
| **BS-15** | `[vulkan-intel-xpu-webgpu]` | `llama.cpp` | `ggml-sycl/esimd.hpp`, `dmmv.hpp`, `fattn-common.hpp` | Plane-disjoint SOA weight reordering + dynamic `128/256` GRF toggle + dual-`dpas` pure-`int8` `Q2_K` (`scl*q <= 45` & synthetic `mc` weight matrix) | **0 FP16 weight expansion** on Intel Xe2 16-wide `xmx::dpas<8, RC, int>`; `256` GRFs when fused/wide |
| **BS-16** | `[vulkan-intel-xpu-webgpu]` | `llama.cpp` + `LiteRT-LM` | `ggml-vulkan.cpp`, `top_k_webgpu_sampler.cc` | Vulkan `N==1 -> FA_SCALAR` override, `coopmat2` (`M=5..32`) vs `coopmat1` (`M=9..32`) narrow-tile crossover, GDN `gmem_mirror` shmem spill & WebGPU `EM_ASYNC_JS` `mapAsync` | Eliminates **~4 ms/token** browser nested `setTimeout` clamp in WASM/WebGPU decode |
| **BS-17** | `[mobile-npu-arm-cpu]` | `LiteRT-LM` | `npu/llm_litert_npu_kv_cache.cc`, `llm_litert_npu_dynamism.cc` | Quantized KV asymmetric `kv_cache_init_value` fill, MTP `num_valid_tokens` SWA ring-buffer overwrite clamp, uncached-DMA write-coalesced `TransposeCopy` + NEON scatter & dynamic K(`dim[2]`)/V(`dim[3]`) resize | Prevents SWA ring-buffer corruption on rejected MTP drafts + coalesces uncached NPU ION/DMA writes |
| **BS-18** | `[mobile-npu-arm-cpu]` `[Common]` | `llama.cpp` | `ggml-quants.c`, `arch/x86/quants.c`, `arch/arm/quants.c`, `ggml-cpu.c` | 12-byte 6-bit K-quant bitplane packing, x86 AVX2 2-op `_mm256_sign_epi8` unsigned-signed `maddubs` trick, ARM NEON 16B `vqtbl1q_s8` `IQ4_NL` LUT & 64B generation spin-barrier + chunk stealing | Signed `s8*s8` dot in **2 instructions** pre-VNNI without `int16` saturation; **32 weights / 2 ops** NEON LUT |

---

## Part I: `[Common]` Cross-Platform Architectural, Memory, Scheduling & Sampling Blind Spots

### BS-01 `[Common]` — Dual Worst-Case `no_alloc` Graph Probing & Split Best-Fit / `reuse_factor` Dynamic Arena
- **Citations**:
  - `llama.cpp`: `src/llama-context.cpp:840-924`, `ggml/src/ggml-alloc.c:203-269, 643-665`
- **Mechanism**:
  1. **Dual-Shape Startup Reservation (`llama-context.cpp:840-924`)**: Activation lifetimes differ structurally between prompt prefill (large `[dim, n_ubatch]` intermediates, small output logits) and multi-sequence decode/speculative verification (small `n_seqs` intermediates, multiple output rows or recurrent state paths). At context initialization, `llama_context` builds **two allocation-free (`no_alloc = true`) dummy compute graphs**—`gf_pp` (`n_tokens = min(n_batch, n_ubatch)`) and `gf_tg` (`n_tokens = n_seqs`)—and feeds their peak per-buffer requirements into `ggml_gallocr_reserve_n_size`, guaranteeing **zero mid-inference `malloc` / `cudaMalloc` reallocations** across arbitrary prefill/decode transitions.
  2. **Interior Best-Fit vs Expandable Tail `reuse_factor` (`ggml-alloc.c:203-269`)**: Static liveness allocators often fragment memory when one large short-lived buffer (e.g., MLP expansion or non-FA score matrix) sits at a low offset and gets carved into tiny pieces. `ggml_dyn_tallocr_alloc` maintains up to `MAX_FREE_BLOCKS = 256` free intervals and bifurcates its scoring:
     - **Interior bounded holes (`i < n_free_blocks - 1`, `209-222`)**: Pure **best-fit** (smallest `block->size >= size`).
     - **Unbounded virtual tail block (`i == n_free_blocks - 1`, `224-245`)**: Scored by `reuse_factor = max_size - block->offset - size` (`max_size` = high-water mark allocated so far). If a tensor exceeds `max_size`, it prefers placing large transient tensors near the top of the arena rather than fragmenting reusable low-offset holes.
  3. **Zero-Offset Single-Child View In-Place Aliasing (`ggml-alloc.c:643-665`)**: Before allocating a new tensor, `ggml_gallocr` checks whether its source is a view parent with `n_views == 1 && n_children == 0 && view_offs == 0` whose lifetime ends at this node, reusing the parent's exact buffer address with zero copy and zero extra memory.

---

### BS-02 `[Common]` — 3-Mode Microbatch Partitioning (`split_simple`, `split_equal`, `split_seq`) & `n_keep_tail` Remainder Guard
- **Citations**:
  - `llama.cpp`: `src/llama-batch.cpp:690-1071`
- **Mechanism**:
  - Heterogeneous continuous batches break recurrent/hybrid state updates (Mamba2/GDN), Tensor Parallelism, and GQA/FA batch reshaping if sequences within a microbatch (`ubatch`) have ragged token counts or coupled prefix/fork sequence IDs.
  - `llama_batch_allocr` implements three explicit compilation-shape splitters while tracking caller logit indices via `out_ids` (`ubatch_add`, `974-1071`) so reordering tokens inside `ubatch` never scrambles output logits:
    - `split_simple` (`690-721`): Flat greedy slicing up to `n_ubatch` tokens (fast path for pure unified-KV Transformer layers).
    - `split_equal` (`724-892`): Groups disjoint sequence-ID sets into balanced rectangular microbatches satisfying **`n_tokens % n_seqs == 0`**, enforcing sorted sequence IDs (`725-727`) and applying **`n_keep_tail`** (`788-846`) to hold back sequence sets when greedy emission would leave behind an inefficient tiny remainder launch.
    - `split_seq` (`895-934`): Strictly isolates single-sequence (or subset-coupled) contiguous runs (`ubatch_add(..., 1, true)`), providing a guaranteed fallback for arbitrary multi-sequence prefix forks.

---

### BS-03 `[Common]` — Unified KV Ring-Cursor `head`, `n_pad = 256` Graph-Update Amortization & FA-Conditional V-Transpose
- **Citations**:
  - `llama.cpp`: `src/llama-kv-cache.cpp:193-204, 454-486, 935-1472`
- **Mechanism**:
  1. **Persistent Ring Cursor with Backward Hole Rewind (`454-486, 935-1240`)**: Instead of scanning cell `0..size` on every `find_slot` call ($O(N_{\text{ctx}})$) or maintaining a heap of free blocks, each KV stream keeps a persistent `head` cursor (`1236-1240`). Sequential decode advances `head` in $O(1)$; when `seq_rm` frees an earlier range `[c0, c1)` before `head`, `llama-kv-cache` rewinds `head` backward (`454-486`) to reclaim low-index holes immediately.
  2. **`n_pad = 256` Active-KV Step Quantization (`1319-1326, 1402-1422`)**: Rather than resizing KV tensor views on every generated token (`used_max_p1`), the active KV slice is quantized to:
     $$N_{\text{kv,active}} = \min\!\Big(N_{\text{ctx}},\ \max\big(256,\ \text{GGML\_PAD}(\text{used\_max\_p1},\ 256)\big)\Big)$$
     Unused padded cells `[used_max_p1, N_kv,active)` are masked with `-INFINITY`. This **reduces KV view shape changes, descriptor rewrites, and CUDA/HIP/Metal graph-parameter updates by 256x** while guaranteeing alignment with `FATTN_KQ_STRIDE = 256`.
  3. **FA-Conditional Value Cache Layout (`1437-1472`) & Per-Layer Heterogeneous Head Dims (`193-204`)**:
     - When `flash_attn` is enabled, `v_trans = false`: V is stored non-transposed as `[n_embd_v_gqa, n_kv, n_stream]` (`1460-1464`) so every new token appends a contiguous vector per stream with zero strided scatter.
     - When `flash_attn` is disabled, `v_trans = true`: V is stored transposed as `[n_kv, n_stream, n_embd_v_gqa]` (`1469-1472`) so $P \cdot V$ reduction reads contiguous rows along `n_kv`.
     - Per-layer K/V dimensions use sentinel `-1` (`193-204`) when layers differ (e.g., DeepSeek MLA / Gemma3n / hybrid architectures), allocating exact per-layer byte footprints instead of padding all layers to max head dim.

---

### BS-04 `[Common]` — Multi-Backend Affinity Propagation & Lookahead Cross-Split Async Prefetch
- **Citations**:
  - `llama.cpp`: `ggml/src/ggml-backend.cpp:1274-1283, 1384-1444, 1532-1569`
- **Mechanism**:
  - `ggml_backend_sched` assigns node backends in multi-pass topological/reverse propagation (weights -> views -> consumers/inputs, `1274-1283`) so cheap view/reshape/index ops stay co-located with heavy matmul backends instead of bouncing through CPU.
  - During `ggml_backend_sched_graph_compute_async` (`1532-1569`), cross-device tensor copies for **split `s + 1` are enqueued onto a parallel copy stream and synchronized via `ggml_backend_event_t` while split `s` is still computing**, hiding PCIe/inter-backend transfer latency without custom model-level pipeline code.

---

### BS-05 `[Common]` — Maximal-Prefix Device Sampling, Branchless `cumsum+step` Inverse-CDF, Transactional Speculative RNG & Optimistic `k=256` `top_p`
- **Citations**:
  - `llama.cpp`: `src/llama-sampler.cpp:490-650, 1082-1102, 1174-1385, 1455-1560`
- **Mechanism**:
  1. **Probe-Driven Maximal-Prefix GPU Sampling (`490-650`)**: At chain init, `llama_sampler_backend_probe_graph` builds a `no_alloc` test graph with `n_candidates = 128 * 1024` (`581`) and queries `ggml_backend_dev_supports_op` on every node. During `llama_sampler_chain_apply` (`619-637`), the maximal supported prefix of samplers (`+top_k`, `+top_p`, `+min_p`, `+temp`, `+dist`, `+greedy`) runs **inside the device compute graph**, avoiding copying `128K–256K` FP32 logits (`0.5–1.0 MB/tok`) over PCIe; if a custom CPU sampler follows `+top_k(k=64)`, only the `64` filtered `(logit, candidate_id)` pairs cross to host!
  2. **Branchless Pure-Graph Inverse-CDF Multinomial Sampling (`1264-1340`)**: `llama_sampler_dist_backend_apply` avoids serial loops or custom GPU RNG kernels by expressing categorical sampling in 6 standard `ggml` ops:
     $$\text{probs} = \text{softmax}(\text{logits}),\quad c = \text{cumsum}(\text{probs}),\quad m = \text{step}(c - u),\quad \text{idx} = \text{int32}\!\Big(N - \text{clamp}\big(\textstyle\sum m,\ 1,\ N\big)\Big)$$
     where $u \in (0, 1)$ is drawn on host in `double` precision (matching `std::uniform_real_distribution<double>` sequence determinism between CPU and GPU!).
  3. **Transactional Speculative RNG (`1124-1143, 1343-1385, 1412-1427`)**: When `n_outputs_max_per_seq > 1` (MTP / speculative verification), `backend_set_input` advances a scratch copy `rng_backend` (`n_backend_draws_generated++`), while `llama_sampler_dist_accept` advances the authoritative `rng` **only for accepted tokens** (`n_backend_draws_committed++`), preventing rejected draft verifications from desynchronizing deterministic seeded generation!
  4. **Single-Pass CPU Roulette + Normalize (`1174-1205`) & Optimistic `k=256` `top_p` Partial Sort (`1505-1535`)**:
     - CPU `dist` computes `sum_cum = sum(exp(logit - max_l))`, sets `sum_tgt = sum_cum * rnd`, and performs **both cumulative threshold selection and `p /= sum_cum` normalization in one loop**—measured **~3x faster** on Apple Silicon with 200K-vocab `gpt-oss`.
     - CPU `top_p` checks `if (!cur_p->sorted && cur_p->size > 1024)` and runs `partial_sort` on **only `k = 256` candidates first** (`1507-1510`); it falls back to full sort (`k = cur_p->size`, `1528-1532`) *only* if cumulative probability has not yet reached `p` at index `255`—turning $O(V \log V)$ into $O(V + 256 \log 256)$ for >99% of LLM steps.

---

### BS-06 `[Common]` — Copy-on-Write Multi-Session Executor Sharing (`LockedLlmExecutor`) & Dynamic-Patch Multimodal Prefix Cache
- **Citations**:
  - `LiteRT-LM`: `runtime/framework/resource_management/resource_manager.cc:88-115, 227-445`, `runtime/core/cached_session.cc:43-237`
- **Mechanism**:
  1. **Zero-Copy Multi-Session Sharing + Lazy Copy-on-Write (`resource_manager.cc:88-115, 248-445`)**: Edge devices only have enough RAM/VRAM for **one** hardware `LlmExecutor` instance, yet apps run concurrent/branching chat sessions (system prompt + tool branches + user turns). `LockedLlmExecutor` wraps the singleton executor with two transparent optimizations:
     - **Prefix Token Stripping (`276-331`)**: Compares incoming `input_ids_vec` against `llm_executor_->GetProcessedTokens()` at `current_step` via `RemoveMatchingTokens` (explicitly bypassed when `uses_ringbuffers == true` on `GPU_ARTISAN` or `NPU`, since SWA ring buffers overwrite history past the window!). If all tokens match, `Prefill` becomes an $O(1)$ `SetCurrentStep` pointer update (`328-331`).
     - **Lazy Copy-on-Write (`364-377, 421-428`)**: Multiple `ContextHandler`s share one `SharedProcessedContext` without cloning KV memory until a shorter/diverging handler triggers `Prefill` while `largest_time_step != current_step` (or rewinds via `SetCurrentStep(new_step < current_step)`), at which point `SaveProcessedContextAndSeparateLoadedHandler` snapshots the previous longest handler via `CloneContext()` before mutating hardware state.
  2. **Multimodal Dynamic-Patch Prefix Cache (`cached_session.cc:43-237`)**: `CachedSession` unifies text tokens (`int`) and media (`MediaHash`) into a single `CacheElement` stream:
     - Deterministic media hashing across raw image bytes, single `TensorBuffer`, or sorted-key `TensorBuffer` maps (`165-197`), returning a zero-overhead `NoOpTaskController` (`57-65`) on 100% cache hits.
     - Dynamic ViT spatial token accounting (`209-236`): inspects `positions_xy` shape `dims[1]` (`num_patches_from_input`) and computes exact LLM token consumption `ceil(num_patches / patch_num_shrink_factor)` so prefix offsets stay exact across variable-aspect-ratio images, slicing partial suffix text tokens via `SliceInputContents` (`82-152`).

---

### BS-07 `[Common]` — Out-of-Core `pread` INT2/INT4 Embedding Table & Cross-Signature Zero-Copy LoRA Sharing
- **Citations**:
  - `LiteRT-LM`: `runtime/executor/nvidia_token_table_support.cc:50-368`, `runtime/components/lora_manager.cc:42-83`, `runtime/components/lora.cc:52-220`, `runtime/framework/resource_management/resource_manager.cc:60-80`
- **Mechanism**:
  1. **Out-of-Core Disk `pread` Embedding Table (`nvidia_token_table_support.cc:50-368`)**: Modern multilingual/omni models carry huge vocabularies ($128\text{K}-256\text{K} \times 4096$), consuming 0.25–1.0 GB of scarce edge RAM/VRAM just to look up 1 row per decode step. `DescribeNvidiaTokenTable` + `FindExternalTable` locates `[vocab, dim]` symmetric `INT4` or `INT2` embedding tables (per-row FP32 or blockwise FP16 scales, zero-points verified `== 0`) stored in unmapped external flatbuffer sections on disk (`offset = section.offset + external->offset()`), traces up to **4 graph hops** (`TflReshape -> TflMul(scalar_f32)`, `127-167`) to fold post-lookup embedding multipliers (like Gemma's $\sqrt{d_{\text{model}}}$), duplicates the OS file handle (`DuplicateHandle` + `_open_osfhandle` on Win32 so CRT `_close` doesn't invalidate `ScopedFile`), and serves token rows via direct OS page-cache `pread`!
  2. **Zero-Recompile LoRA Zero-Fill, Cross-Signature Buffer Reuse & Inode Dedup (`lora.cc:65-220`, `resource_manager.cc:60-80`)**:
     - `GetScopedLoraKey` keys loaded LoRA adapters by OS `(st_dev, st_ino, st_size, st_mtime)` on POSIX or `(dwVolumeSerialNumber, nFileIndex, nFileSize)` on Windows—deduplicating adapters safely across symlinks/re-opens without hashing multi-MB files.
     - `LoRA::Init` zero-fills any model LoRA input absent from a sparse adapter (`memset(..., 0)`, `97-102`) so partial-layer LoRAs run on a single AOT-compiled graph without recompilation (while failing fast with an actionable tensor-name diff if *100%* of inputs miss, `139-151`).
     - Across `prefill` and `decode` signatures (`164-220`), `LoRA::Init` queries `compiled_model_.GetInputBufferRequirements(sig, name)->SupportedTypes()` and **aliases the exact same `TensorBuffer`** whenever buffer types intersect (only allocating a secondary host/GPU buffer when a signature leaves a LoRA input unconsumed on host).

---

### BS-08 `[Common]` — $O(1)$-Memory `OverlayTokenBitmap` & Save-and-Restore `OverlayTokenLogitMask` Reasoning Budget FSM
- **Citations**:
  - `LiteRT-LM`: `runtime/components/constrained_decoding/thinking_budget_constraint.cc:33-200`
- **Mechanism**:
  - Reasoning models (`<think>...</think>`) combined with structured output (JSON Schema / regex / `llguidance`) normally require intersecting two grammar masks or cloning a $256\text{K}$-float logit mask at step 0 (when either `<think>` or a valid JSON start token is legal).
  - `ThinkingBudgetConstraint` implements a 3-phase immutable-state FSM (`matching_start -> in_thinking -> forced_end -> user_constraint`) using two **zero-allocation decorators**:
    - `OverlayTokenBitmap` (`35-49`): Evaluates `index == extra_token_id_ || base_->Get(index)` on the fly without copying the underlying bitset.
    - `OverlayTokenLogitMask` (`53-77`): Saves `const T saved = logits[extra_token_id_];`, applies `base_->Apply(logits)` in-place (`FP32` or `FP16`), and restores `logits[extra_token_id_] = saved;`—achieving **zero heap allocation and $O(1)$ extra work** per decode step, while seamlessly forcing multi-token `</think>\n` emission the instant `thinking_token_count` hits the budget.

---

## Part II: Platform-Specific Kernel, Synchronization & Hardware Blind Spots

### BS-09 `[cuda-nvidia]` — Elastic 32 GiB Virtual Memory Management (`cuMemAddressReserve`) Scratch Pool
- **Citations**:
  - `llama.cpp`: `ggml/src/ggml-cuda/ggml-cuda.cu:396, 670-744, 807-826`
- **Mechanism**:
  - Standard `cudaMalloc` caching allocators either pre-reserve worst-case VRAM (wasting GBs) or free-and-reallocate when scratch/workspace demand grows (invalidating base pointers, breaking captured CUDA Graphs, and risking OOM when old + new buffers briefly coexist).
  - `ggml_cuda_pool_vmm` reserves **`MAX_SIZE = 1ULL << 35` (32 GiB)** of virtual address space per device via `cuMemAddressReserve` (halving gracefully if driver VA space is constrained) with zero physical VRAM cost. When `alloc(size)` exceeds mapped physical pages, it rounds the delta up to `cuMemGetAllocationGranularity`, allocates physical chunks via `cuMemCreate`, and maps them contiguously at `pool_addr + pool_size` via `cuMemMap` + `cuMemSetAccess` (`128 B` sub-allocation alignment)—providing an **infinitely growable contiguous GPU arena with stable pointers and zero reallocation copy overhead**.

---

### BS-10 `[cuda-nvidia]` & `[amd-rocm-hip]` — FlashAttention `VEC`-over-MMA Decode Law, Reverse-`K` MLA Shared-Memory Aliasing & Occupancy-Queried Stream-K
- **Citations**:
  - `llama.cpp`: `ggml/src/ggml-cuda/fattn.cu:644-860`, `ggml/src/ggml-cuda/fattn-mma-f16.cuh:80-195, 520-660`, `ggml/src/ggml-cuda/fattn-common.cuh:1511-1693`
- **Mechanism**:
  1. **`VEC` Intentionally Beats Tensor Cores (`MMA_F16`) at $M = 1..2$ (`fattn.cu:755-825`)**:
     - Even on Ada Lovelace and Blackwell (`cc >= GGML_CUDA_CC_ADA_LOVELACE`), Tensor Core `m16n8k16` pads `Q` rows to 8/16, wasting 87.5–93.75% of MMA lanes at `Q->ne[1] == 1`. `ggml_cuda_get_best_fattn_kernel` explicitly routes **`Q->ne[1] == 1` (and `Q->ne[1] <= 2` when K or V is quantized!) to `BEST_FATTN_KERNEL_VEC`**, *unless* `gqa_ratio > 4 && (DKQ >= 256 || n_kv >= 8192)` or `sparse_decode` folds multiple GQA heads into the MMA M-dimension!
     - **Critical `kv_rows` Trap (`757-767`)**: When `kv_rows` indirection is active with quantized/BF16/FP8 KV at `Q->ne[1] == 1`, `MMA_F16` would trigger a full-cache FP16 conversion kernel, whereas `VEC` dot-products quantized KV blocks (`q4_0, q4_1, q5_0, q5_1, q8_0, f8_e4m3`) directly in-place!
     - **AMD CDNA MFMA Head-Dim Batch Gates (`682-699`)**: On Instinct MI200/MI300 (`AMD_MFMA_AVAILABLE`), `MMA_F16` is gated on `eff_batch = Q->ne[1] * ncols2` exceeding **`> 8` (`DK <= 64`), `> 16` (`DK <= 128`), `> 64` (`DK <= 256`), or `> 128` (`DK > 256`)**, falling back to `TILE` below those thresholds.
  2. **Reverse-`K` Loop Shared-Memory Aliasing for DeepSeek MLA (`fattn-mma-f16.cuh:582-648`)**:
     - In Multi-head Latent Attention (`MLA`), $V$ (`DV = 512`) is a prefix slice view of $K$ (`DKQ = 576`, `V_is_K_view == true`). `flash_attn_ext_f16_iter` iterates `k0_start` **backward** from `(DKQp/2 - 1) - (DKQp/2 - 1) % nbatch_K2` down to `0` (`585`)! By the time the `K * Q` loop finishes at `k0_start == 0`, **`tile_K` in shared memory already holds the exact `V` tile (`tile_K == tile_V`)**, eliminating global memory $V$ loads completely!
  3. **Large-Head (`DK >= 320`) Register-Spill Flip (`fattn-mma-f16.cuh:82-96, 130-185`)**:
     - Keeping $Q$ in registers (`Q_in_reg = true`) with 2-stage `cp.async` (`nstages = 2`) wins for $D \le 256$, but at $D \in \{320, 512, 576\}$ register pressure spills to local memory; `fattn-mma-f16.cuh` flips to **`Q_in_reg = false, nstages_target = 1`** (streaming `Q_B[0]` via `ldmatrix` from `tile_Q` each K-chunk), while AMD RDNA enforces `nstages_target = 1, Q_in_reg = true` across all head sizes.
  4. **Occupancy-Queried Stream-K & `<5%` Occupancy-Loss Snapping (`fattn-common.cuh:1511-1693`)**:
     - Dynamically queries `cudaOccupancyMaxActiveBlocksPerMultiprocessor`, forces Stream-K whenever wave efficiency `< 75%` (and unconditionally on Ada+ and RDNA WMMA `DKQ==64`), stops adding `parallel_blocks` once wave efficiency hits `>= 95%`, and rounds grid size down to an exact multiple of destination tiles if the resulting occupancy drop is `< 5%` (minimizing tail `dstk_fixup` overhead).

---

### BS-11 `[cuda-nvidia]` & `[amd-rocm-hip]` — Register-Only `__byte_perm` / `v_perm_b32` Sub-Byte LUT Unpacking & `dp4a` Skew Padding
- **Citations**:
  - `llama.cpp`: `ggml/src/ggml-cuda/mmq-load-tiles.cuh:48-178, 500-715`
- **Mechanism**:
  - Unpacking 1-bit (`Q1_0` / `TQ1_0`) and 2-bit (`Q2_0` / `Q2_K`) weights into `int8x4` words for `dp4a` / `mma.s8` normally uses bit-shifts + branches or shared-memory LUTs (causing bank conflicts).
  - `mmq-load-tiles.cuh` treats **two 32-bit GPRs as a 4-entry hardware crossbar LUT** using NVIDIA PTX `prmt.b32` (`__byte_perm`) or AMD GCN/RDNA `v_perm_b32` (`ggml_hip_perm`):
    - **`Q1_0` (`62-72`)**: `0x01FF` holds `{-1 (0xFF), +1 (0x01)}`. Two cascading `__byte_perm` instructions expand 8 packed bits into two `int8x4` words in 4 ALU ops with **0 branches and 0 SRAM accesses**.
    - **`Q2_0` (`159-164`)**: `constexpr uint32_t lut = 0x020100FF;` holds `{-1, 0, +1, +2}` in 4 bytes of a single register; `ggml_cuda_byte_perm(lut, 0, sel_lo)` decodes 4 2-bit crumbs into signed `int8x4` in **1 instruction** after selector bit-spreading!
  - **Dual Shared-Memory Bank-Conflict Elimination (`535-565, 610-632`)**: On `dp4a` paths, `x_qs` rows are padded to `2 * MMQ_TILE_NE_K + 1` ints (`+1` odd stride), while `x_df` FP32 scale arrays apply a **periodic row-dependent skew** `i * (2 * MMQ_TILE_NE_K / QI8_0) + i / (QI8_0 / 2) + kbxd` (`562`, and `i / 8` for `Q3_K` scales at `708`) so threads across a warp never hit the same 32-bit SRAM bank when striding across super-blocks.

---

### BS-12 `[cuda-nvidia]` — Cross-Model MTP Zero-Copy Shared KV Stride Validation & Multi-Row (`K <= 1024`) GPU Candidate Sampling
- **Citations**:
  - `LiteRT-LM`: `runtime/executor/nvidia_mtp_drafter_support.cc:115-315`
- **Mechanism**:
  - When pairing a compiled NVIDIA TensorRT/dispatch target LLM with a separate Multi-Token Prediction (`MTP`) drafter model (`AddNvidiaSharedValueCacheOptions`, `166-226`), `LiteRT-LM` binds `kv_cache_*` outputs of `base_model` directly as zero-copy shared inputs (`LITERT_NVIDIA_SHARED_CACHE_INPUTS_ID`) to `drafter_model`, inspecting compiled 4D buffer strides via `UsesNvidiaTransposedValueCache` (`115-151`) and attaching `LITERT_NVIDIA_READ_ONLY_VALUE_CACHE_OPTIONS_ID` when the producer uses non-contiguous transposed V-cache strides.
  - For both drafter steps and multi-token verification (`[1, rows, vocab]` dense FP16/FP32 CUDA logits, `234-305`), it runs **device-side CUDA `greedy_sampler` (`k == 1, p == 0`) or `topk_candidates` (`k <= 1024`) across all `rows` in one kernel**, transferring at most `rows * 1024` candidate pairs instead of `rows * vocab` (`rows * 256K`) logits to host.

---

### BS-13 `[apple-silicon-metal]` — ARM64 `LDAXR` + `WFE`/`SEV` `CompletionWaiter` (Eliminates 15–25% iOS E-Core Demotion!) & Zero-Copy Texture/Buffer Logits
- **Citations**:
  - `LiteRT-LM`: `runtime/components/top_k_metal_sampler.mm:250-407`
- **Mechanism**:
  - **The Hidden iOS / Apple Silicon Scheduler Trap (`359-372`)**: When waiting on the GPU at the end of each decode step, any kernel-blocking wait (`-[MTLCommandBuffer waitUntilCompleted]`, `pthread_cond_wait`, or `std::atomic::wait`) puts the decode thread to sleep in XNU for most of every token's duration. **iOS interprets low CPU duty-cycle + frequent sleeps as background/low-QoS work and migrates the decode thread from Performance (P) cores to Efficiency (E) cores**—making inter-token CPU graph/dispatch prep several times slower while the GPU sits idle, causing a measured **15–25% decode tok/s regression on iPhone 15 Pro**! Conversely, busy-spinning (`while (!atomic.load())`) pins the thread to P-cores **but burns CPU power and triggers thermal throttling early**.
  - **Hardware Exclusive-Monitor `WFE`/`SEV` Solution (`373-407`)**:
    1. Before committing `MTLCommandBuffer`, `CompletionWaiter` registers an `addCompletedHandler` block that executes `__atomic_store_n(completed, 1, __ATOMIC_RELEASE); __builtin_arm_sev();`.
    2. The decode thread waits in user space via:
       ```cpp
       while (__builtin_arm_ldaex(completed_.get()) == 0) {
           __builtin_arm_wfe();
       }
       __builtin_arm_clrex();
       ```
       `__builtin_arm_ldaex` (`LDAXR`, *not* `std::atomic::load` `LDAR`!) arms the ARM64 core's hardware exclusive monitor on `completed_`'s cache line. `WFE` puts the P-core execution pipeline into architectural low-power clock-gated sleep **without yielding to the OS kernel scheduler**; the instant the Metal completion handler writes `1` (clearing the exclusive monitor) and fires `SEV`, the P-core wakes in nanoseconds!
  - **Zero-Copy Dual-Layout Logits Binding (`250-357`)**: `TryBindZeroCopyLogits` + `PrepareSharedMetalTensor` wraps LiteRT Metal delegate outputs directly as `MetalSpatialTensor` with zero copies across **both** `MTLTextureType2D` (`RGBA` 4-channel slices `DivideRoundUp(C, 4)`) and `kMetalBufferPacked` (`PHWC4` flat buffers when `B == H == W == 1`).

---

### BS-14 `[apple-silicon-metal]` — 64-Node Lookahead Barrier-Minimizing DAG Re-Scheduler, Calibrated Few-Row `mul_mv_mma` (`M=2..16`) & Zero-SRAM `FWHT`
- **Citations**:
  - `llama.cpp`: `ggml/src/ggml-metal/ggml-metal-common.cpp:12-55, 128-155, 172-595`
- **Mechanism**:
  1. **Fuse-First 64-Node Lookahead Topological Reordering (`172-595`)**: Metal 3 concurrent command encoding (`MTLDispatchTypeConcurrent`) requires inserting an expensive `memoryBarrierWithScope:MTLBarrierScopeBuffers` whenever a node's source/destination byte range `[p0, p1)` on root `view_src` buffer `pb` has a `RAW`, `WAR`, or `WAW` overlap with the active concurrent wave (`ggml_mem_ranges_check`; `SRC-SRC` overlaps allowed, `287-318`).
     - `ggml_graph_optimize` (`545-595`) **first packs all fusible op chains** via `ggml_metal_fusion_max` so reordering never breaks kernel fusion.
     - Then `ggml_metal_graph_optimize_reorder` (`360-543`) maintains two byte-range sets: `mrs0` (currently executing concurrent wave) and `mrs1` (unscheduled intermediate nodes). Whenever `node[i0]` conflicts with `mrs0` (which would force a barrier), it scans **up to `N_FORWARD = 64` nodes ahead (`484`)** across 27 safe op types (`h_safe`, `412-445`), hoisting any `node[i1]` that has zero byte-range hazard with **both** `mrs0` and `mrs1` into the current wave before emitting the barrier!
  2. **M3-Ultra-Calibrated Few-Row `mul_mv_mma` (`128-155`)**: Between pure vector `mul_mv` ($M=1$) and full tiled `mul_mm` ($M > 8$, `ne00 >= 32`, `35-42`), Metal dispatches a dedicated `8x8` `simdgroup_matrix` few-row kernel (`mul_mv_mma`, up to `GGML_METAL_MMA_ROWS_MAX = 16`) with **exact per-dtype `rows_min` crossovers**:
     - **`M >= 2`**: `Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q3_K, Q5_K, Q6_K, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, F8_E4M3`
     - **`M >= 3`**: `F16, Q2_K, Q4_K, IQ4_NL, IQ4_XS, MXFP4, NVFP4`
     - **`M >= 4`**: `BF16` | **`M >= 5`**: `TQ2_0` | **`M >= 6`**: `F32`
     - Routed MoE `mul_mat_id` switches to matrix `mul_mm_id` iff `ne00 >= 64 && n_experts <= 1024 && M_routed >= 32` (`44-50`).
  3. **Register-Only Simdgroup `FWHT` (`12-21`)**: Fast Walsh-Hadamard Transform sizes `64, 128, 256, 512` execute **100% in `simdgroup` registers (`0 B` threadgroup SRAM)** via `simd_shuffle_xor`, switching to `n * sizeof(float)` threadgroup SRAM only for $N \in \{1024, 2048, 4096, 8192\}$.

---

### BS-15 `[vulkan-intel-xpu-webgpu]` — Intel SYCL Plane-Disjoint SOA Reordering, Dynamic `128/256` GRF Selection & Dual-`dpas` Pure-`int8` `Q2_K`
- **Citations**:
  - `llama.cpp`: `ggml/src/ggml-sycl/esimd.hpp:71-595, 706-1195`, `ggml/src/ggml-sycl/dmmv.hpp:27-38`, `ggml/src/ggml-sycl/fattn-common.hpp:858-925`
- **Mechanism**:
  1. **Load-Time AoS -> Plane-Disjoint SOA Weight Reordering (`esimd.hpp:706-985`, `dequantize.hpp:861-1920`)**: Interleaved AoS `block_q*_K` structs defeat Intel Xe 2D block loads (`lsc_load_2d`) because scales (`2–16 B`) sit between every `64–128 B` of quants. `ggml-sycl` repacks weights at load time into **contiguous SOA planes across the entire tensor**—e.g., `Q6_K -> [ql: nb*128][qh: nb*64][scales: nb*16][d: nb*2]`; `Q4_K/Q5_K -> [qs: nb*128]{[qh: nb*32]}[scales: nb*12][dm: nb*4]`; `Q8_0 -> [qs: nrows*K][d: halfs]`—unlocking hardware 2D block loads and single-read fused `dequantize_mul_mat_vec_glu_reorder_esimd` (`dmmv.hpp:27-38`).
  2. **Dynamic `128` vs `256` GRF Register-File Mode (`esimd.hpp:1035-1037`, `fattn-common.hpp:858`)**: Intel Xe/Arc GPUs allow trading thread occupancy for double register capacity (`large_grf`). `xmx_grf<T, NC, FUSED>()` compiles kernels with **`256` GRFs iff `FUSED || NC >= T::nc_wide`, and `128` GRFs otherwise**, preventing register spills on wide/fused Gate+Up tiles while keeping 2x EU thread occupancy on narrow $M$!
  3. **Dual-`dpas` Pure-`int8` Asymmetric `Q2_K` Decomposition (`esimd.hpp:1076-1122`)**: Instead of dequantizing `Q2_K` (`w = d * scl * q - dmin * mc`) to FP16 before XMX, `esimd.hpp` exploits the bound `scl <= 15, q <= 3 => scl * q <= 45 < 127`! It multiplies 4 packed bytes simultaneously in `uint32` (`ws = x * sl.replicate<4>()`, zero byte overflow!), broadcasts the 4-bit min codes `mc` into a synthetic `int8` matrix `Bm` (`mc * 0x01010101u`), and executes **two native `int8` `xmx::dpas<8, RC, int>` systolic instructions**:
     $$z = d \cdot \text{DPAS}_{s8}(B_s,\ A) - d_{\min} \cdot \text{DPAS}_{s8}(B_m,\ A)$$
     Similarly, uniform-min types (`T::has_min`) compute the activation sum via `xmx_term(Ol, A, rm)` where `Ol` is an all-ones `int8` vector—keeping 100% of K-quant arithmetic on the `int8` XMX engines!

---

### BS-16 `[vulkan-intel-xpu-webgpu]` — Vulkan `N==1 -> FA_SCALAR` Law, `coopmat2` (`M=5`) vs `coopmat1` (`M=9`) Crossover, GDN `gmem_mirror` Spill & WebGPU `EM_ASYNC_JS` `mapAsync`
- **Citations**:
  - `llama.cpp`: `ggml/src/ggml-vulkan/ggml-vulkan.cpp:1446-1530, 1764-1810`
  - `LiteRT-LM`: `runtime/components/top_k_webgpu_sampler.cc:68-127`
- **Mechanism**:
  1. **Vulkan 3-Tier FA & Narrow-Tile Crossovers (`ggml-vulkan.cpp:1446-1525, 1764-1766`)**:
     - Independently confirms CUDA's `VEC` law: `if (n_rows == 1 && (path == FA_COOPMAT1 || path == FA_COOPMAT2)) path = FA_SCALAR;` (`1510-1512`)—plus downgrades `FA_COOPMAT1 -> FA_SCALAR` on Turing due to a driver compiler bug (`1484-1487`) and retries `allow_flip = false` before dropping to scalar if `coopmat1` exceeds `maxComputeSharedMemorySize` (`1493-1505`).
     - `coopmat2` (`VK_NV_cooperative_matrix2`) switches from vector mat-vec to narrow cooperative-matrix tiles at **`5 <= M <= 32`** (`max_cols = 4`), whereas `coopmat1` (`VK_KHR_cooperative_matrix`) waits until **`9 <= M <= 32`** (`1763-1766`).
  2. **Vulkan GDN State `gmem_mirror` Shared-Memory Spill (`1768-1782`)**: Portable Vulkan devices often cap workgroup shared memory at 32–48 KB. In `ggml_vk_gated_delta_net_shmem_size`, when `!coopmat2 && v == 128`, the kernel sets **`gmem_mirror = true` (`state = 0` shmem bytes)**, mirroring the $128 \times 128$ recurrent state in global VRAM (cached in L2) while keeping `qk`, `p_inv`, and `delta_solved` in SRAM; with `coopmat2`, it packs only the strict lower triangle `C * (C - 1) / 2` (`120` vs `256` floats) plus `GGML_VK_GDN_CM_PAD` bank-conflict padding.
  3. **WebGPU/WASM `EM_ASYNC_JS` `mapAsync` Microtask Resume (`top_k_webgpu_sampler.cc:68-127`)**: In browser/WASM runtimes, polling `WGPUBuffer` readback via `emscripten_sleep()` routes through nested JS `setTimeout()` callbacks, which the HTML5 spec clamps to **$\ge 4\text{ ms}$**, injecting **up to ~4 ms of idle latency on every single decode token**! `ReadMappableBufferJs` uses Emscripten JSPI/Asyncify (`EM_ASYNC_JS`) to `await buffer.mapAsync(GPUMapMode.READ)` directly on the JS Promise microtask queue (with UTF-8-safe boundary truncation and `try/catch` guards across `-fno-exceptions` WASM frames), resuming C++ decode with sub-millisecond latency.

---

### BS-17 `[mobile-npu-arm-cpu]` — NPU Quantized KV Zero-Point Clear, MTP Ring-Buffer Draft Clamp, Write-Coalesced `TransposeCopy` + NEON Scatter & Dynamic KV/Mask Resizing
- **Citations**:
  - `LiteRT-LM`: `runtime/executor/npu/llm_litert_npu_kv_cache.cc:52-185, 329-344, 415-515`, `runtime/executor/npu/llm_litert_npu_dynamism.cc:47-189`
- **Mechanism**:
  1. **Quantized KV Asymmetric Zero-Point Initialization (`kv_cache_init_value`, `86-185`)**: Clearing float KV buffers uses zero-copy hardware `buffer.Clear()` (`0x00`), **but `0x00` in an asymmetric `UInt8/Int8/UInt16/Int16` NPU KV cache dequantizes to $(0 - z) \cdot s \ne 0$**, corrupting attention/conv norms if unvisited slots leak! `FillKVCacheBuffer` inspects `LlmMetadata::kv_cache_init_value()` and fills integer KV buffers with the exact storage-domain zero-point `z` (`std::fill_n` typed to `int8/uint8/int16/uint16`).
  2. **MTP Speculative Verification Ring-Buffer Overwrite Guard (`329-344`)**: During an NPU MTP verify step (`slice_seq > 1` tokens evaluated at once), rejected draft tokens appear at the tail of the output KV slice. On a full linear KV cache, writing rejected drafts is harmless because the next step overwrites those future positions—**but on a sliding-window ring buffer (`wp = start_pos % cache_seq`), writing rejected drafts overwrites live historical tokens at the oldest end of the window**! `HWKVCacheUpdate` clamps `real_len = clamp(num_valid_tokens - pos_offset, 0, slice_seq)` so *only* the input token + accepted drafts touch the ring buffer.
  3. **Uncached-DMA Write-Coalesced `TransposeCopy` + ARM64 NEON Scatter (`52-77, 456-515`)**: NPU `TensorBuffer` locks (`ION` / `DMA-BUF` / FastRPC memory) are frequently write-combined or uncached; strided writes destroy memory throughput. `TransposeCopy` flips outer loop order (`for h` when `cache_transposed` vs `for s_idx` when non-transposed) so **destination `d[...]` writes are always unit-stride sequential**, while single-token decode (`real_len == 1`) into `[hidden, seq]` uses manual unrolled ARM64 NEON `vld1q_u8` (16x) / `vld1q_u16` (8x) vector loads + register lane scatters (`460-501`).
  4. **Coordinated Dynamic Context Resizing (`llm_litert_npu_dynamism.cc:47-189`)**: When an NPU model exports dynamic `-1` context dims (`HasDynamicKVCache`), `NpuDynamismHelper` resizes **dimension 2 on K caches** (`[B, H, seq, D]`) and **dimension 3 on transposed V caches** (`[B, H, D, seq]`), calls `GetOutputTensorLayouts(..., /*update_allocation=*/true)`, queries back the NPU compiler's aligned `resolved_context_size`, and resizes the auxiliary mask model's `kMaskLocalContextLength` / `kMaskGlobalContextLength` inputs to match!

---

### BS-18 `[mobile-npu-arm-cpu]` & `[Common]` — x86 AVX2 2-Op `sign_epi8` Unsigned-Signed `maddubs` Trick, ARM NEON 16-Byte `vqtbl1q` `IQ4_NL` Crossbar & 64B Generation Spin-Barrier
- **Citations**:
  - `llama.cpp`: `ggml/src/ggml-quants.c:889-899, 1260-1281`, `ggml/src/ggml-common.h:316-356, 1119-1122`, `ggml/src/ggml-cpu/arch/x86/quants.c:30-38, 70-74`, `ggml/src/ggml-cpu/arch/arm/quants.c:4447-4527`, `ggml/src/ggml-cpu/ggml-cpu.c:61-65, 497-501, 592-618, 1532-1561`
- **Mechanism**:
  1. **x86 AVX2 Unsigned-Signed `vpmaddubsw` Sign-Transfer Trick (`arch/x86/quants.c:30-38, 70-74`)**: Pre-AVX-VNNI x86 CPUs lack a signed `s8 * s8 -> s32` instruction; `_mm256_maddubs_epi16` computes **unsigned `u8` $\times$ signed `s8` -> saturated `s16`**. Converting `s8` to `u8` by adding `+128` requires costly bias-correction sums. Instead, `mul_sum_i8_pairs_float` executes two 1-cycle instructions:
     ```c
     const __m256i ax = _mm256_sign_epi8(x, x); // |x| in [0..127] (unsigned-compatible!)
     const __m256i sy = _mm256_sign_epi8(y, x); // y * sign(x) (maps y -> 0 if x == 0; safe when x != -128)
     const __m256i dot16 = _mm256_maddubs_epi16(ax, sy);
     ```
     Because shifted 4-bit/6-bit weights never take `-128` (`q4 - 8 in [-8, +7]`), `|x| <= 8`, so adjacent pair sums `|x0*y0 + x1*y1| <= 8*128 + 8*128 = 2048 << 32767`, **simultaneously solving both the unsigned operand requirement and `int16` saturation** before `_mm256_madd_epi16(ones, dot16)` widens to `int32`!
  2. **ARM NEON Single-Register `vqtbl1q_s8` Non-Linear `IQ4_NL` Crossbar (`arch/arm/quants.c:4447-4527`)**: The 16-entry non-linear Gaussian quantile table `kvalues_iq4nl = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113}` fits in **one 128-bit NEON register (`int8x16_t lut`)**. Hardware `ggml_vqtbl1q_s8(lut, idx)` decodes **32 non-linear 4-bit weights into `int8` in 2 single-cycle table-lookup instructions** with zero L1 cache traffic—giving non-linear normal-distribution quantization accuracy at the exact same speed as uniform `Q4_0`!
  3. **12-Byte 6-Bit K-Quant Bitplane Packing (`ggml-quants.c:889-899, 1260-1281`)**: Packs eight 6-bit scales + eight 6-bit mins (`96 bits = 12 bytes`) in `block_q4_K`/`block_q5_K` by storing low 6 bits of `[0..3]` in `scales[0..3]`, low 6 bits of mins `[0..3]` in `scales[4..7]`, and packing the upper 2 bits of `[4..7]` into `scales[8..11]` alongside their low 4 nibbles—extractable in 4 bitwise SIMD ops (`0x3f` mask + `>> 6` / `>> 4`).
  4. **64B Cache-Line Generation Spin-Barrier + Static-Then-Steal `mul_mat` (`ggml-cpu.c:61-65, 497-501, 592-618, 1532-1561`)**: `n_threads_cur` and `n_barriers` are each isolated in their own `GGML_CACHE_ALIGN` (64-byte) structs to prevent false sharing during `_mm_pause` / `YIELD` spin-waits; in `ggml_compute_forward_mul_mat`, each thread `ith` first claims its deterministic L2-warmed chunk `ith` (`1532-1540`) before switching to `atomic_fetch_add(&current_chunk, 1)` dynamic work-stealing (`1545-1561`) to absorb P/E-core or OS jitter.

---

## Actionable Delta for `inference-runtime-skills` Repository Architecture

These 18 blind-spot patterns plug directly into our Common vs Platform-Specific skill taxonomy without adding bloat, adding **6 high-leverage rules** that commit-history analysis alone missed:

1. **`[common]/in-graph-and-optimistic-sampling` (New Skill / Module)**:
   - Offload maximal supported sampler prefixes onto device (`K <= 1024` GPU Top-K candidate filter when custom host constraints follow); use branchless `cumsum -> sub(u) -> step -> sum` for pure-graph categorical sampling; use transactional `rng_backend` (`generated` vs `committed`) under speculative/MTP verification; use `k = 256` optimistic partial sort for CPU `top_p`; use $O(1)$ `OverlayTokenLogitMask` save/restore instead of mask cloning for reasoning budgets.
2. **`[common]/arena-kv-and-cow-session-management` (Enriches KV & Allocator Skills)**:
   - Dual worst-case `no_alloc` (`PP` + `TG`) startup graph sizing; split interior best-fit vs tail `reuse_factor` dynamic arena; `n_pad = 256` active-KV step quantization; FA-conditional `v_trans` toggle; `LockedLlmExecutor` lazy Copy-on-Write multi-session context sharing (with explicit ring-buffer prefix-strip bypass); out-of-core `pread` INT2/INT4 disk embedding tables.
3. **`[apple-silicon-metal]/wfe-sev-pcore-retention-and-dag-reorder` (Critical Addition)**:
   - Never block a decode loop on `waitUntilCompleted` / `condvar` / `atomic::wait` on iOS/macOS ARM64 (15–25% E-core demotion penalty!) nor pure busy-spin (thermal throttle)—use **`__builtin_arm_ldaex` + `__builtin_arm_wfe` + completion-handler `__builtin_arm_sev`**; run fuse-first **64-node lookahead** byte-range topological reordering (`ggml_metal_graph_optimize_reorder`) to coalesce `MTLBarrierScopeBuffers`; calibrate `mul_mv_mma` `rows_min` (`2..6`) per dtype.
4. **`[cuda-nvidia]` & `[amd-rocm-hip]/fa-vec-override-mla-reverse-k-and-prmt-lut` (Critical Addition)**:
   - Override Tensor Core FA with vector FA (`VEC`) at $M=1$ (and $M \le 2$ for quantized KV unless `GQA > 4 && (DK >= 256 || n_kv >= 8192)`); iterate `K` chunks in reverse (`DK -> 0`) so MLA (`V_is_K_view`) reuses `tile_K` in SRAM with zero global `V` loads; use `cuMemAddressReserve` 32 GiB VMM pools for zero-relocation scratch growth; use `__byte_perm` / `v_perm_b32` register crossbars for 1-bit/2-bit LUT unpacking.
5. **`[vulkan-intel-xpu-webgpu]/sycl-soa-dual-dpas-and-webgpu-jspi` (Critical Addition)**:
   - Repack quantized blocks into plane-disjoint SOA tensors for Intel Xe 2D block loads; toggle `128/256` GRFs dynamically (`FUSED || wide_NC`); decompose asymmetric `Q2_K` (`scl*q <= 45`) into two pure-`int8` `dpas` passes; spill large-head GDN state via `gmem_mirror` when `!coopmat2`; use `EM_ASYNC_JS` `await buffer.mapAsync()` instead of `emscripten_sleep()` to eliminate the 4 ms/tok browser `setTimeout` clamp.
6. **`[mobile-npu-arm-cpu]/npu-zeropoint-kv-mtp-ringguard-and-simd-tricks` (Critical Addition)**:
   - Initialize integer NPU KV caches with storage-domain zero-point `kv_cache_init_value` (never raw `0x00`); clamp MTP verification KV writes to `num_valid_tokens` on SWA ring buffers; invert transpose loops for sequential uncached-DMA writes; use AVX2 2-op `_mm256_sign_epi8` sign-transfer and ARM NEON 1-register `vqtbl1q_s8` non-linear LUTs.
