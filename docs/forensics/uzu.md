# Forensic Kernel, Commit-History & Cross-Pollination Analysis of `trymirai/uzu`

> **Repository Analyzed**: [`trymirai/uzu`](https://github.com/trymirai/uzu) (1,228 commits through tip of `main`, PRs `#875`–`#1425`, full source & shader tree across `crates/uzu-engine` and `crates/uzu-engine-macros`)
> **Baseline Comparison Corpus**: 10-Runtime Synthesis (`vLLM`, `SGLang`, `FlashInfer`, `llama.cpp`, `TensorFold`, `TensorRT-Edge-LLM`, `mlx`, `mlx-lm`, `LiteRT-LM`, `ExecuTorch`)
> **Taxonomy Tags Used Throughout**:
> - **`[Common]`** — Hardware-agnostic algorithmic, mathematical, memory-management, or host-device scheduling laws portable across all accelerators.
> - **`[Platform-Specific: apple-silicon-metal]`** — Apple GPU (M1–M6 / AGX2–AGX3 / Metal 4 / NAX / UMA / SLC) specific mechanisms.
> - **`[Platform-Specific: cuda-nvidia]`** — NVIDIA Hopper/Blackwell/Ampere Tensor Core (`wgmma`/`tcgen05`/`mma.sync`), TMA, PDL, and CUDA Graph mechanisms.
> - **`[Platform-Specific: amd-rocm-hip]`** — AMD CDNA/RDNA MFMA/WMMA, Wave32 vs Wave64, LDS, and HIP mechanisms.
> - **`[Platform-Specific: vulkan-intel-xpu-webgpu]`** — Cross-vendor Vulkan 1.3+, SPIR-V `KHR_cooperative_matrix` / `NV_cooperative_matrix2`, Slang, XMX, and WebGPU mechanisms.
> - **`[Platform-Specific: mobile-npu-arm-cpu]`** — Qualcomm Adreno (`QCOM_cooperative_matrix_conversion`) / Hexagon, MediaTek/LiteRT NPU, ARM SVE2/SME2/NEON, and mobile SoC mechanisms.

---

## Executive Summary: Why `trymirai/uzu` Matters

`trymirai/uzu` is a clean-slate Rust multi-backend inference engine (`Metal 4`, `Vulkan 1.3 + Slang`, `WebGPU`, `CPU`) designed by Mirai for frontier dense, MoE, hybrid Gated DeltaNet (`GDN` + Attention), KV-shared, looped-transformer, Block-Attention-Residual (`AttnRes`), Multi-Stream Gated Residual (`GR`, distinct from Sinkhorn `mHC`), and NVMe-streamed N-gram (`Engram`) models. Pairing commit-history forensics with a full tip-of-`main` source survey reveals **12 breakthrough techniques**—several absent from all 10 previously analyzed runtimes:

1. **End-to-End Orthogonal RHT INT8 Attention with M5/M6 NAX `UINT8×UINT8` Log2 Value-Scale Absorption**: Rotates $Q$, $K$, *and* $V$ online via a Randomized Hadamard Transform ($R = \frac{1}{\sqrt{d}} H D$), stores 1-byte KV codes in hardware NAX-pre-swizzled tiles (`KVLayout::MxuTiled`), absorbs per-token `log2(value_scale)` directly into base-2 attention logits prior to `exp2` so `uchar P × uchar V` executes on integer Tensor/NAX units without dequantizing $V$, applies **FlashAttention-4 lazy rescaling** (`RESCALE_THRESHOLD = 8.0` log2 units = $256\times$), and runs a **single inverse Hadamard transform** at final output store with fused Attention Sinks and Sigmoid Output Gate.
2. **Query-Sparse / Block-Sparse Attention (`QSA`) with Unsorted Radix Top-K & Speculative Tree Indexing**: Compresses keys via pre-norm/pre-RoPE mean pooling, scores blocks via ReLU-gated multi-head INT8 dot products (`AttentionBlockScore`), selects top-$k$ blocks in unsorted column order via 8-way bank-replicated `RadixTopKSmall` (**4.7×** faster than sorted top-$k$), and natively indexes mid-draft speculative tree blocks.
3. **Hardware Placement-Sparse Virtual KV Buffers (`MTLHeapType::PLACEMENT`)**: Eliminates software PagedAttention block-table indirection by mapping physical DRAM pages lazily from best-fit `BinaryHeap` placement heaps into contiguous GPU virtual buffers via `MTL4CommandQueue::update_buffer_mappings`, with non-blocking `MTLSharedEvent` page reclamation.
4. **O(1)-State Single-Dispatch Subtree-Masked WY Gated DeltaNet (`GDN`) Speculative Tree Verification**: Verifies arbitrary 8- or 16-node speculative trees on recurrent linear-attention layers **without cloning or mutating `ssm_state` or `conv_state`**, using Euler-tour `[trie_start, trie_end]` subtree masking of the chunked WY matrix $(I + A_{\text{tree}})^{-1}$ and asymmetric SIMD-vs-NAX warp specialization, followed by single-path `StateAdvance`.
5. **KV-Shared Trailing-Layer Prefill Bypass (`LayerSchedule::readout_steps`)**: Automatically partitions models whose trailing layers read shared KV caches (YOCO / Gemma 3n / Gemma 4 style) into `cache_steps` and `readout_steps`, **skipping all trailing layers, final RMSNorm, and LM Head on $N - 1$ prefill tokens** and executing them only on the final prompt token.
6. **Three-Stage `DFlash` + `Weaver` + `ConfidenceHead` Speculative Pipeline with GPU `LinearizeTree`**: Combines block-parallel masked-token non-causal SWA drafting (`DFlash`), fast tree expansion (`Weaver` with dedicated 4-simdgroup `AncestorAttention` and `OutputBasis::Rotated` readout alignment), calibrated survival scoring (`ConfidenceHead`), and single-threadgroup GPU best-first Euler-tour tree linearization (`LinearizeTree`).
7. **Single-Kernel Sorting-Free Exact Gumbel-Rejection Sampler (`UnifiedSampling`)**: Performs exact conditional sampling from `top_k ∩ top_p ∩ min_p ∩ grammar_bitmask` in **~1.0–1.2 streaming passes** with **zero radix/bitonic sort, zero CDF prefix sum, and zero global scratch memory** by re-seeding Philox and monotonically tightening the Gumbel-max candidate threshold.
8. **Build-Time Undocumented Apple `llvm.agx3.*` Intrinsic Injection & `COMPRESSION_LZMESH`**: Synthesizes mangled C++ probes (`xcrun metal -S -emit-llvm`) and links raw LLVM IR `.ll` wrappers to unlock Apple M5/M6 single-instruction `igemm16x16x16` / `igemm8x16x16` (2× issue rate) / `.sat.fp` fused I32→F32 MMA, AGX3 per-load/store `BypassL1L2` SLC cache hints, and M6 hardware `yield_simdgroup(1)`, then compresses `.metallib` payloads with `COMPRESSION_LZMESH` (`0xE05`).
9. **Reversed-Tape ALU-Only Hash-Dithered Trellis Quantization (`QtipGaussian` & Per-Expert `QtipGaussianExpertsSpec`)**: Decodes 17 ultra-low-bit (`2.0`–`8.0` bpw) trellis formats from a single reversed LSB-first bitstream using 2–3 unconditional `uint` loads and pure-ALU multiplicative-hash Irwin-Hall/dither reconstruction (**zero LUTs, zero shared-memory bank conflicts**), supporting heterogeneous per-expert bitwidths within a single MoE layer.
10. **Persistent Single-Dispatch `MoeMega` Megakernel (`batch <= 32`)**: Fuses the entire MoE sublayer (router K-split GEMM, top-$k$ routing, dynamic token grouping, shared/gated-shared experts, gate/up GEMM, SwiGLU/clipping, optional inter-projection RHT, down GEMM, and weighted reduction) into **one persistent kernel** coordinated via 64B-aligned `coherent(device)` barriers, work-stealing queues, lane-0 spin (M1–M5), and `yield_simdgroup(1)` (M6).
11. **Native Metal 4 Single-Encoder `RangeSet<u64>` Automatic Hazard Graph**: Replaces legacy `MTLCommandBuffer` + `MTLBlitCommandEncoder` switching with pooled `MTL4CommandAllocator`s, a single `MTL4ComputeCommandEncoder` (using compute `BlitCopy`/`BlitFill` kernels), and automatic virtual-address `RangeSet<u64>` RAW/WAR/WAW tracking that runs independent dispatches concurrently and emits intra-encoder barriers *only* on true overlap.
12. **4-Way Zero-Bubble Host/GPU/NVMe Stream Overlap**: Overlaps (a) geometric `2.2×` NVMe N-gram SSD reads (`plan_ngram_prefill_chunks`) and speculative `draft.guess()` NVMe read-ahead (`ngram_ahead`) with pre-N-gram GPU layers (`encode_pre_ngram`), (b) target state compaction (`encode_accept`) *behind* the next round's speculator launch, and (c) Euler-tour subtree-pruned `llguidance` grammar bitmask generation behind the target verifier forward pass.

---

## 1. Attention Variants & Kernel Forensics

### 1.1 End-to-End Orthogonal RHT INT8 Attention (`prepare.metal`, `rotated_output.h`, `kv_layout.h`)

Standard INT8 KV caches suffer severe accuracy degradation on outlier channels (especially pre-RoPE K channels and attention-sink V spikes), forcing other engines (`vLLM`, `FlashInfer`, `llama.cpp`, `mlx`) to either stay in FP8/BF16, store per-channel/sub-channel group scales, or dequantize INT8/INT4 KV back to FP16 before MMA.

`uzu` solves outlier suppression and integer MMA compatibility simultaneously via **End-to-End Orthogonal Randomized Hadamard Rotation**:

- **Mathematical Invariance**: Let $R = \frac{1}{\sqrt{d}} H_d D_{\text{sign}}$, where $H_d$ is the Walsh-Hadamard matrix (`HEAD_DIM` $\in \{64, 128, 256\}$) and $D_{\text{sign}} = \text{diag}(\pm 1)$ is a deterministic pseudorandom sign diagonal generated in registers (`kv_layout::rotation_sign`, `kv_layout.h:16-24`). Because $R$ is orthogonal ($R R^T = I$):
  $$(Q R)(K R)^T = Q (R R^T) K^T = Q K^T, \qquad P (V R) = (P V) R$$
- **Fused Single-Kernel `AttentionPrepare` (`prepare.metal:445-645`)**:
  1. Loads raw packed `qkv` (`bf16`/`fp16`/`fp32`) for each `(token, head)`.
  2. Applies either **per-head Q/K/V RMSNorm** or **L2 Clipping** (`QKVL2Op::Clip`: multiplies by $\min(1, \tau / (\sqrt{\sum x_i^2} + \epsilon))$, commit `b1f823ee` / `#1242` for Inkling/Gemma-family stability).
  3. Applies **1D RoPE** (including YaRN/LongRoPE/Llama scaling) or **3D Multimodal RoPE (`mRoPE`)** supporting both `ContiguousGrid` and `InterleavedGrid` spatial/temporal coordinates (`prepare.metal:108-197`) for `BatchKind::Image` (`CellGrid`) and `BatchKind::Trie` (`node.height` offset).
  4. Multiplies Q, K, *and* V by `rotation_sign(dim)` and executes an **in-register butterfly `hadamard::simdgroup_transform`** (`prepare.metal:320-385`) across the simdgroup—zero global memory round-trip.
  5. Symmetrically quantizes rotated Q, K, and V per `(token, head)` (`int8_quantization.h`):
     - `q_codes`: `int8_t` (`[-127, 127]`), `q_scales`: `bfloat` ($\max |x| / 127$).
     - `k_codes`: `int8_t` (`[-127, 127]`), `k_scales`: `bfloat`.
     - `v_codes`: **unsigned `uchar` (`uint8_t`)** shifted by `V_CODE_BIAS = 128` (`clamp(rint(v / scale), -127, 127) + 128`), `v_scales`: `bfloat`.
- **Single Inverse Rotation + Fused Epilogue (`rotated_output.h:18-105`)**:
  - Attention partial splits (`split_count > 1`) stay in the **rotated Hadamard basis** so split-KV reduction pays zero rotation overhead.
  - Only the final output writer (`store_output_row`) folds **Attention Sinks** (`denom += exp2(sinks[q_head] * M_LOG2E_F - row_max)`), normalizes by `1 / denom`, executes **one inverse `hadamard::simdgroup_transform` + `rotation_sign` flip**, and optionally multiplies by a **fused Sigmoid Output Gate** (`1 / (1 + exp(-gate))`, commit `15457249` / `#930`, saving `~0.4 ms` per verify pass).

### 1.2 M5/M6 NAX Integer `INT8×INT8` $QK^T$ + `UINT8×UINT8` $PV$ with Log2 Value-Scale Absorption (`matrix_mxu.h`)

On Apple M5 (`Apple10`) and M6 (`Apple11`) GPUs, `uzu` executes **both** $Q K^T$ and $P V$ on Apple's Neural Accelerator / Matrix Execution Unit (`NAX`) using 8-bit integer `igemm16x16x16` instructions (`matrix_mxu.h`, commits `7e1c4dc5` `#1003`, `99eb721a` `#1049`, `5e210772` `#1248`, `9942a21b` `#1390`):

- **Hardware-Pre-Swizzled `KVLayout::MxuTiled` (`kv_layout.h:40-130`)**:
  - Instead of storing KV rows linearly and transposing $K$ or $V$ in `threadgroup` memory on every decode step, `AttentionPrepare` writes `k_codes` and `v_codes` directly into **16-key × `HEAD_DIM` NAX hardware panels** (`panel`, `lane`, `pair`, `word` coordinates matching `igemm16x16x16` register ownership), and writes `k_scales` / `v_scales` in **NAX MMA column order** (`mxu_col = (lane % 4) * 2 + (lane / 16) * 8 + elem`).
  - During dense attention, `load_code_words` issues **one contiguous 16-byte `uint4` global load per lane** directly into NAX operand registers—**zero shared-memory KV staging and zero transpose**.
- **The Log2 Value-Scale Absorption Trick (`matrix_mxu.h:355-430`)**:
  - **The Fundamental Problem**: In $P \times V$, $P$ has shape `[Q_TILE, K_TILE]` and $V$ has shape `[K_TILE, HEAD_DIM]`. Because `v_scales[k]` varies per token $k$ along the **contraction dimension** of $P \times V$, standard integer MMA cannot multiply `uchar P` by `uchar V` without first dequantizing $V$ to FP16/BF16!
  - **`uzu`'s Exact Solution**: Absorb $\log_2(\text{v\_scale}[k])$ into the base-2 attention score **before** `exp2`:
    ```metal
    // query_score_scale[r] = q_scale[r] * (attn_scale * log2(e))
    float scaled_logit = fma(float(qk_int32) * float(k_scale[k]), query_score_scale[r], log2(max(float(v_scale[k]), 1e-38f)));
    ```
    Because $2^{\text{logit}_{r,k} + \log_2(\text{v\_scale}_k) - m_r} = \text{v\_scale}_k \cdot 2^{\text{logit}_{r,k} - m_r}$, quantizing the shifted probability to `uchar`:
    ```metal
    uchar p_code = uchar(rint(255.0f * exp2(scaled_logit - block_max[r])));
    ```
    bakes `v_scale[k]` into `p_code`! Then `igemm16x16x16<false, false>(p_packed, v_packed, acc)` computes `UINT8 × UINT8 -> INT32` directly on NAX!
  - **True Softmax Denominator & Bias Cancellation**:
    - To keep the softmax denominator uncorrupted by `v_scale[k]`, the simdgroup recovers true unscaled `exp2(logit - block_max)` via `prob_with_vscale * (1.0f / v_scale[k])` in a single scalar FMA per score element (`matrix_mxu.h:392-405`).
    - Because `v_codes = v_int8 + 128`, the unsigned bias `128 * sum_k(p_code[r, k])` is tracked in scalar `value_bias[r]` (`block_weight * 128.0f * float(p_row_sum)`) and subtracted once from every output channel at epilogue (`output[r, d] - value_bias[r]`).
- **FlashAttention-4 Lazy Rescaling (`RESCALE_THRESHOLD = 8.0f`, `matrix_mxu.h:51, 445-472`)**:
  - Each 16-key block already scales its `INT32` $P V$ tile into FP32 `output` by `block_weight = exp2(block_max - running_max) * (1.0f / 255.0f)`.
  - If a new key block increases the max by less than `8.0` log2 units ($2^8 = 256\times$), `running_max` is **left unchanged** and `block_weight > 1/255` absorbs the growth in FP32 without touching the `[HEAD_DIM]` output accumulators! `output`, `denominator`, and `value_bias` are rescaled **only** when `step_max > running_max + 8.0f`, eliminating ~85–95% of online-softmax vector rescales.
- **Cooperative Depth-Slice Scoring + Ping-Pong Shared Probabilities (1 Barrier/Step, `matrix_mxu.h:335-510`)**:
  - A threadgroup launches `DEPTH_SLICES` simdgroups (`HEAD_DIM / 32`, e.g., 4 simdgroups for `HEAD_DIM=128` or 8 for `HEAD_DIM=256`).
  - In Phase 1, each simdgroup independently scores **one distinct 16-key block** across the *entire* `HEAD_DIM` (`blocks_in_step = DEPTH_SLICES` keys scored in parallel!) and writes 256 bytes of `uchar` `p_codes` + `block_max` to `shared.slots[slot_offset]`.
  - **Single `threadgroup_barrier`**: All `DEPTH_SLICES` simdgroups read those `blocks_in_step` 1-byte `p_code` tiles and accumulate `igemm16x16x16` $P \times V$ for their own 32-channel slice of `HEAD_DIM`. By double-buffering `slot_offset ^= DEPTH_SLICES`, the post-PV barrier is completely eliminated (**1 barrier per `16 * DEPTH_SLICES` keys**).

### 1.3 Pre-M5 SIMD Attention (`matrix_simd.h`)

On Apple M1–M4 (`Apple7`–`Apple9`), which have `simdgroup_half8x8` FP16 matrix units instead of integer NAX:
- Uses `KVLayout::RowMajor` (`int8` K, `uchar` V).
- **Pre-Scaled `half2` Query Fragments (`#1059` `59f87283`, `#1069` `1132b0cd`)**: Folds `query_scale * attn_scale * M_LOG2E_F` directly into `half2` query registers once before the KV loop, eliminating per-tile FP32 score multiplications (**-15% to -17% attention latency on M1/M2, -8% to -12% on M3/M4**).
- **Bitwise INT8→FP16 Unpacking + Bank-Conflict-Free Staging**: Converts packed `int8x4` / `uchar4` codes via `v ^= 0x80808080u` + `half` conversion into `threadgroup` tiles padded by `HEAD_DIM + 8` (`matrix_simd.h:42`).
- **Register-Prefetched V Loads Across $QK^T$ (`matrix_simd.h:340-385`)**: Issues `gather_vectors` global loads of `v_codes` into thread registers **before** executing the `simdgroup_multiply_accumulate` $Q \times K^T$ loop and softmax, hiding DRAM read latency behind compute before staging $V$ into shared memory.

### 1.4 Query-Sparse / Block-Sparse Attention (`QSA`, `indexer.rs`, `block_score.metal`, `mask.h`)

For ultra-long-context / sparse-attention models (`SparseAttentionConfig`, commits `b1c48fe2` `#1070`, `622e730d` `#1102`, `9942a21b` `#1390`, `9968a517` `#1391`):
- **Pre-Norm / Pre-RoPE Mean-Pooled Key Index (`prepare.metal:204-280`, `indexer.rs`)**: Every `compression_ratio` tokens (e.g., 16 or 64), `AttentionPrepare` computes the arithmetic mean of raw key vectors (`pooled_key`), then applies RMSNorm/Clip + RoPE/mRoPE (at block representative position) + RHT + INT8 quantization into a compact 1-head `indexer` cache.
- **Zero-Cost Short-Context Bypass (`indexer.rs:205-225`)**: When `total_blocks <= block_budget`, `requires_block_ranking` is `false`—query indexer projection, `AttentionBlockScore`, and `RadixTopKSmall` are **completely skipped** and attention dispatches dense!
- **ReLU-Gated Multi-Head INT8 Block Scoring (`block_score.metal`)**: Scores `NUM_HEADS = 4` query indexer heads against the 1 pooled key head via `head_sum = fma(q_scale, max(float(dot), 0.0f), head_sum)` (only positive head alignments contribute!), with compile-time `USE_MXU` specialization: NAX streams 1 head at a time (`16` queries × `16` blocks) to prevent register spill, while SIMD keeps all 4 query heads resident in registers.
- **Unsorted Column-Order Top-K (`RadixTopKSmall`, `#1102` `622e730d`)**: Attention is permutation-invariant over selected key blocks (as long as causal/tree masks use true token positions). Setting `sorted = false` in `RadixTopKSmall` emits winning block IDs directly in natural ascending column order during the 2nd histogram pass—**4.7× faster** than bitonic-sorted top-$k$! The incomplete trailing `PartialBlock` (including mid-draft speculative tree tokens via `prepare_draft_blocks`) is unconditionally appended outside the top-$k$ competition so recent suffix tokens are never dropped.
- **GQA-Packed Sparse Tile Layout (`matrix_mxu.h`, `#1390` `9942a21b`)**: Because each query token selects its *own* sparse block list (`block_indices`), packing multiple query positions into one 16-row NAX tile would force the union of their selected blocks. Instead, for `IS_SPARSE = true`, `uzu` sets `query_row_step = q_len`, packing **all GQA query heads of a single query token** into the 16-row NAX tile so all 16 rows share the **exact same `block_indices` list**, and adds `skip_padding` to skip unused GQA rows (`126 -> 110` GPRs, eliminating register spill).

### 1.5 Causal/Non-Causal Ring SWA, Euler-Tour Tree Masking, & `AncestorAttention` (`mask.h`, `ancestor_attention.metal`)

- **Unified Causal & Non-Causal Sliding Window (`mask.h:35-110`)**: Parameterizes window bounds as `behind = is_causal ? window - 1 : window / 2` and `ahead = is_causal ? 0 : window / 2`. `VisibleKeyBlocks` computes exact start/end block ranges (accounting for ring-buffer wraparound `(ring_offset + pos) % capacity`) so masked-out SWA prefix blocks are **never iterated**, while `DFlash` uses the non-causal `ahead = window / 2` path for bidirectional block lookahead!
- **2-Comparison Euler-Tour Speculative Tree Masking (`mask.h:20-34`)**: Every speculative tree node carries `{trie_start, trie_end, height, parent}` from DFS pre-order linearization. Node `q` is a descendant of node `k` iff:
  ```metal
  q_start >= k_node.trie_start && q_start <= k_node.trie_end
  ```
  Evaluating arbitrary tree causality requires **two `uint` comparisons**—no bitmatrix `[64, 64]` mask upload!
- **Fused `AncestorAttention` for Draft Tree Expansion (`ancestor_attention.metal`, `#1232` `0c898301`)**: During `Weaver` iterative tree growth, each candidate node only attends to a short prefix (`depth <= 16`) plus `1..max_depth` sparse tree ancestors. Instead of launching `AttentionPrepare` + general tiled `Attention`, `AncestorAttention` launches 4 simdgroups (128 threads) per `(node, head)` to **fuse RoPE + RHT + INT8 Q/K/V quantization + node KV cache write + strided prefix attention (`TILE_KEYS=4`) + gathered `ancestor_indices` attention + self-token dot product + cross-simdgroup softmax reduction + inverse RHT** in a single kernel (**+8% Weaver draft speed** on M5 Max).

### 1.6 Attention Dispatch & Split-KV Heuristics (`attention/policy.rs`)

- **Prefill Query Tile Sizing (`#1248` `5e210772`)**: `PREFILL_TILE_ROWS = 32` (`2 * TILE_QUERIES`, reduced from 64). Halving threadgroup query rows cut register pressure and doubled occupancy on moderate prompt lengths (**+6% prefill/verify on Inkling, +2–3% on Qwen**).
- **Segmented Long-Context Prefill (`#875` `a4fc08ab`, `policy.rs:95-135`)**: When `q_len > 64` and `k_len >= 16384`, `uzu` splits the KV dimension into `2048`-key segments (capped so partial `float` accumulators + `float2` stats stay under `MAX_SPLIT_SCRATCH_BYTES = 256 MiB`), preventing GPU core starvation when `q_tiles * heads` is small relative to long context (**+9.0% @ 16K, +12.6% @ 61K, +16.4% @ 102K**).
- **Decode Split-KV Laws (`policy.rs:140-210`)**:
  - **NAX (`matrix_mxu`, `q_len <= 64`)**: Base split count `splits = round(sqrt(k_len / max(q_len, 16)))`. Computes GPU occupancy fill `fill_splits = div_ceil(gpu_cores * 4, base_threadgroups)` and overrides `splits = fill_splits` **only if `fill_splits >= 2 * splits`** (avoiding split-reduction dispatch overhead for marginal occupancy gains).
  - **SIMD (`matrix_simd`)**: `splits = clamp(k_len / 150, min_fill_1x, max_fill_8x)` when `head_dim <= 128 && simdgroups <= 4`.

---

## 2. KV Cache & Hybrid State Management Forensics

### 2.1 Hardware Placement-Sparse Virtual KV Buffers (`metal/buffer/sparse.rs`, `heaps.rs`, `mixer/attention/state.rs`)

Every other runtime faces an ugly tradeoff:
- **Contiguous pre-allocation** (`llama.cpp`, `TensorFold`, `LiteRT-LM`) wastes gigabytes of unified/VRAM memory for `max_context_length` upfront (`TensorFold` reserves 6.5 GiB unconditionally in `benchman`!).
- **Software PagedAttention** (`vLLM`, `SGLang`, `FlashInfer`, `mlx-lm` paged KV) requires block-table lookup indirection inside inner attention loops and complicates pre-swizzled tensor layouts like `KVLayout::MxuTiled`.

`uzu` achieves **both zero indirection AND lazy page-granular memory growth** using **Metal 4 Placement Sparse Buffers**:
- **Virtual Contiguity (`sparse.rs:35-145`)**: Allocates `k_codes`, `v_codes`, `k_scales`, `v_scales` via `device.new_buffer_with_placement_sparse_page_size(max_bytes, MTLResourceOptions::StorageModePrivate, sparse_page_size)`. To every Metal shader, `k_codes` is a **100% contiguous flat pointer**—`KVLayout::MxuTiled` indexing works with zero page-table math!
- **Best-Fit `BinaryHeap` Placement Heap Pool (`heaps.rs:25-190`)**: Physical backing comes from pooled `MTLHeap` chunks (`MTLHeapType::Placement`), tracked in a Rust `BinaryHeap` ordered by **fewest free pages first** (best-fit bin-packing minimizes fragmentation across multi-layer caches!) with `rangemap::RangeSet<usize>` coalescing adjacent freed page ranges.
- **Lazy Mapping & Non-Blocking Async Unmapping**: Before each step, `AttentionState::prepare(context_length, suffix_length)` computes the high-water byte mark for `k_codes`, `v_codes`, and scales, and maps only newly touched sparse pages via `MTL4CommandQueue::update_buffer_mappings` + `MTLResidencySet`. On `Drop`, `MetalSparseBuffer` attaches an `MTLSharedEventNotificationBlock` to the command queue's latest signal value so physical heap pages return to `Heaps` **asynchronously after in-flight GPU work finishes—zero CPU `waitUntilCompleted` stall!**
- *(Fallback)*: On CPU and WebGPU (or when `sliding_window_size < max_context_length` fits cleanly in a bounded ring), `uzu` transparently falls back to dense ring buffers.

### 2.2 Ring KV Compaction & Write-Aliasing Dead-Copy Elimination (`mixer/attention/state.rs:210-315`)

- **Suffix Staging + Single-Dispatch Compaction**: During speculative tree verification (`suffix_length <= ATTENTION_SUFFIX_CAPACITY = 64`), new tree tokens are written at logical positions `[context_length .. context_length + suffix_length]` (ring-wrapped). Once `accepted_indices` (`[0, c_1, c_2, ...]`) is resolved, `KVCacheUpdate` compacts `accepted_indices[i]` into `context_length + i` in a single GPU dispatch.
- **Dead-Copy Elimination**: In a ring buffer of capacity $W$, if `accepted_indices.len() > W` (e.g., prefill chunk or large accepted batch wrapping around $W$), copying token $i$ where `i + W < count` would alias the same ring slot `(context_length + i) % W` as a later token $i + W$ in the **same parallel GPU kernel**, causing a data race! `uzu` explicitly marks `is_dead = index + capacity < count` (`state.rs:268`) and filters dead copies out before `KVCacheUpdate`.

### 2.3 KV-Shared Trailing Layer Prefill Bypass (`transformer.rs:205-245`, `stream.rs:437-452`)

Modern edge/hybrid models (Gemma 3n, Gemma 4, YOCO, Cla) configure upper transformer layers with `kv_source_layer_index = Some(src)`—they read KV caches owned by earlier layers and own no stateful cache or N-gram state of their own.
- **`LayerSchedule` Partitioning (`transformer.rs:226-243`)**: `LayerSchedule::new` finds `last_stateful` (the highest step that either owns a `StepState::Owned` KV/GDN state or has N-gram state) and splits all subsequent layers into `readout_steps: Box<[ReadoutStep]>`.
- **`N - 1` Prompt Token Bypass (`stream.rs:437`, `transformer.rs:582`)**: During prefill, `prefill_tokens(..., need_logits = false)` passes `output_range = None`. When `!has_readout_hiddens && output_range.is_none()`, `encode_steps` sets `readout_step_count = 0`! And on `final_chunk` (`len > 1`), `stream.rs` splits `(prefix_n_minus_1, last_1_token)`: **all $N - 1$ prompt tokens across the entire prompt skip `readout_steps` + final RMSNorm + LM Head completely**, and only the **single final token (`len = 1`)** executes `readout_steps` to produce logits! For models with 33%–50% KV-shared upper layers, this cuts TTFT FLOPs by **30%–50%** losslessly.

### 2.4 Gated DeltaNet (`GDN`) O(1)-State Subtree-Masked WY Tree Verification & MXU Chunked Prefill (`gdn/tree_verify/*`, `gdn/chunked/*`)

Hybrid Attention + Gated DeltaNet models (Qwen3.5, Qwen3.6, Qwen3.8, Qwen4) break conventional speculative tree decoding in `vLLM`, `SGLang`, `llama.cpp`, and `mlx-lm`: cloning a `[num_v_heads, head_k_dim, head_v_dim]` FP32 recurrent state (e.g., `64 × 128 × 128 × 4 B = 4 MiB/layer`, `>120 MiB` across 30 GDN layers) across 16–64 tree branches blows out memory bandwidth.

`uzu` solves recurrent tree verification in **O(1) state memory and ONE single Metal kernel dispatch (`TreeVerify`, `tree_verify.metal`)**:

1. **Zero-Clone Read-Only Verification (`tree_verify.metal`, `TOKENS = 8` or `16`)**: `ssm_state` (`h0`) and `conv_state` are bound `const device` (read-only!). Neither is cloned or mutated during verification.
2. **In-Register `simd_shuffle` Causal Conv Tree Ancestors (`ConvAncestors`, `tree_verify.metal:44-86`)**: For depthwise `kernel_size = 4` causal conv1d over a tree of $\le 16$ tokens, lanes `0..TOKENS` hold `parent[lane]` and resolve their 3 tree ancestors (`anc1, anc2, anc3`) in 3 `simd_shuffle` hops—fetching from `conv_state` when an ancestor walks past the tree root (`parent < 0`)!
3. **Subtree-Masked Chunked WY Representation (`tree_verify.metal:145-245`)**:
   - Exploits Euler-tour DFS intervals `[trie_start[col], trie_end[col]]`:
     - **Tree-Path Cumulative Decay**: `in_sub = (row >= trie_start[col] && row <= trie_end[col])`; summing `g[col]` over `col > 0 && in_sub` via `simd_sum` gives exact root-to-node cumulative log-decay `row_prefix` in 1 warp reduction!
     - **Tree-Masked WY Matrix $A_{\text{tree}}$**: Off-diagonal entries `(row, col)` with `col < row` are nonzero **iff `row` is in `col`'s Euler-tour subtree (`in_subtree`)**, scaled by `beta[row] * exp(row_prefix - col_prefix)`.
     - Inverting the `16×16` unit-lower-triangular matrix $(I + A_{\text{tree}})^{-1}$ via `invert_lower_triangular_block` yields exact parallel recurrent outputs for **all 16 tree branches simultaneously** against a single read of `h0`!
4. **Asymmetric SIMD-vs-NAX Warp Specialization (`1 + 16 = 17` Simdgroups, `#1389` `3ee8782d`)**:
   - **Simdgroup 0** computes the `16×16` Gram matrices $K K^T$, $Q K^T$, and $(I + A_{\text{tree}})^{-1}$ using **scalar/SIMD shuffles only** (commits `ef6b7412` / `3ee8782d` proved NAX `fgemm` was **up to 41% slower** on small `8×8` / `16×16` triangular inversions due to tile/register marshaling!).
   - **Simdgroups 1..16** (one per `8`-channel V-tile of `HEAD_V_DIM = 128`) **concurrently prefetch `h0` from DRAM into registers**, compute `conv.value` for V, and contract $K^T H_0$ and $Q^T H_0$ on NAX (`USE_MXU`) or SIMD, meeting Simdgroup 0 at a single barrier!
5. **Fused RMSNorm + `z_gate` + RHT + INT8 Dynamic Activation Quantization (`#1388` `c7651153`)**: Instead of writing BF16 GDN outputs and launching `ActivationTransform` before `out_proj`, `TreeVerify` applies gated RMSNorm, multiplies by `rht_signs`, runs `hadamard::simdgroup_transform`, and writes `int8` quantized activations + `out_scales` directly into `out_proj` GEMM inputs!
6. **Single-Dispatch Winning-Path `StateAdvance` (`state_advance.metal`, `#1387` `4c6e3b12`)**: Once `accepted_indices` (`len <= 16`) is known, `StateAdvance` keeps `h0` in registers and steps sequentially *only* along the accepted path (`1..=accept_len` tokens), updating `ssm_state` and `conv_state` in place in a single kernel (`-50%` GDN state-commit time vs multi-step update).
7. **MXU Chunked Prefill (`gdn/chunked/*`, `#1402` `22b3e30c`)**:
   - Crosses over from sequential update to `CHUNK_SIZE = 64` chunked WY prefill at **`MXU_MIN_T = 96`** (`96` rows: `349 -> 260 µs`; `128` rows: `464 -> 261 µs`).
   - `precompute.metal` fuses `cumsum + dual_gram + diag_inv + block_forward_substitution` (`6 -> 3` dispatches), stores `t_mat` in `bf16` (`2×` bandwidth cut), and `output_and_state.metal` stages recurrent state transposed `[HEAD_K_DIM, VT=32]` in shared memory for conflict-free NAX `fgemm16x16x16` loads.

---

## 3. Speculative Decoding, Sampling & Constrained Decoding

### 3.1 Three-Stage `DFlash` + `Weaver` + `ConfidenceHead` + GPU `LinearizeTree` Pipeline

`uzu` pairs target models with Mirai's **TFM (`DFlashTfmSpeculator`)** speculative architecture (`dflash.rs`, `weaver.rs`, `confidence_head/head.rs`, `dflash_tfm.rs`, `linearize_tree.metal`):

1. **Stage 1 — `DFlash` Block-Parallel Masked-Token Non-Causal SWA Drafter (`dflash.rs`)**:
   - Captures `target_layer_count` intermediate hidden states from the target verifier, projects & normalizes accepted rows, and projects **all draft layers' K and V in a single GEMM** (`state_kv_projection: model_dim -> num_layers * layer_kv_dim`), slicing rows into each draft layer's KV cache (`append_projected_kv`).
   - **Window-Skipped Prefill Acceptance (`dflash.rs:281-291`)**: During long prefill, any chunk whose end satisfies `context_length + attention_window <= prefill_end` **completely skips feature projection and KV projection** (`AttentionState::skip(num_tokens)`), saving 100% of draft prefill compute outside the sliding window!
   - **Parallel Masked Drafting (`encode_draft`)**: Constructs `[target_output_token, mask_token_id, ..., mask_token_id]` (`batch_size = dflash_depth`), runs all draft layers in **one flat parallel pass** with **non-causal SWA** (`ahead = window / 2`), and reads out `batch_size - 1` lookahead distributions via the target's tied embedding readout.
2. **Stage 2 — `Weaver` Iterative Tree Adapter (`weaver.rs`, `weaver_selection.metal`, `#1231` `03ef61ea`)**:
   - Extracts top `candidate_pool_size <= 256` tokens per lookahead depth via `RadixTopKSmall`.
   - **`OutputBasis::Rotated` Readout Alignment (`weaver.rs:265-296`)**: When the target model's tied LM head expects RHT-rotated inputs (`readout_input_hadamard_factors`), `Weaver`'s `readout_query_projection` is pre-rotated offline (`OutputBasis::Rotated`) to emit queries directly in the rotated Hadamard basis, eliminating runtime query RHT, while `prefix_unrotation` unrotates the short `depth` prefix in place once.
   - **Final-Layer Prefix Bypass (`weaver.rs:344-386`)**: `layers.split_last()` skips self-attention and MLP on the final Weaver layer's prefix tokens, computing *only* `kv_cache` for candidate tree nodes to attend via `AncestorAttention`.
   - **Fused Selection (`fuse_select`)**: When `expand_per_round <= 4 && prune_noise_scale.is_none() && head.is_none()`, fuses child expansion and frontier selection into a single 1024-thread `WeaverSelectKernel` (`WeaverSelectionMode::Fused`).
3. **Stage 3 — `ConfidenceHead` Calibrated Tree Survival Scoring (`confidence_head/head.rs`, `#1267` `8b715250`)**:
   - Runs a lightweight relational tree transformer (`TreeRelationsKernel` encoding parent/ancestor/sibling/depth bias + `TreeAttention` + `ConfidenceHeadPoolSlotsKernel`) to predict calibrated log-acceptance probabilities per candidate edge, collapsed from `35` dispatches down to **`6` dispatches (`-73%` GPU time)** in `#1267`.
4. **Stage 4 — Single-Kernel GPU `LinearizeTree` (`linearize_tree.metal`)**:
   - Runs in one 256-thread (`8`-simdgroup) threadgroup with zero CPU round-trip:
   - Greedily selects up to `tree_budget` nodes maximizing cumulative root-to-node logprob (`open_mask` bitset in registers), computes exact Euler-tour intervals `[trie_start, trie_end]` (`linearize_range`) via parallel lowest-common-ancestor walks in `threadgroup` memory, and derives **depth-indexed SplitMix64 PRNG seeds** (`prng_derive(seed, root_position + depth)`) so sibling branches at identical sequence positions experience **identical Gumbel realizations**, guaranteeing mathematically lossless speculative verification under stochastic sampling!
   - Hardware-specific tree budgets/shapes (`tree_budget`, `max_tree_depth`, `rounds`, `expand_per_round`, `expand_width`) are resolved per Apple Silicon / GPU SKU via `shapes.json` (`context.device_name()`).

### 3.2 Sorting-Free Exact Gumbel-Rejection `UnifiedSampling` (`unified_sampling.metal`) & `RadixTopKSmall`

- **Exact Sorting-Free `UnifiedSampling` (`unified_sampling.metal:16-197`)**:
  - Instead of sorting $V = 128\text{K}..256\text{K}$ logits (`vLLM` radix sort) or maintaining multi-pass global histograms (`FlashInfer`), `UnifiedSampling` runs in **one 1024-thread threadgroup with zero global scratch buffers**:
    1. **Pass 0**: Streams `logits` once, applies `bitmask` (`u32` bitfield) and `1/temperature`, accumulates online softmax `(pre_filter_logit_max, pre_filter_logit_norm)`, adds counter-based `Philox` Gumbel noise $-\ln(-\ln U)$, and reduces the global winner `candidate_logit_post_gumbel`.
    2. **Unfiltered Fast Exit**: If `!has_top_k && !has_top_p && !has_min_p` (pure temperature/greedy + optional grammar bitmask), **writes `*output = candidate.index` and exits immediately after 1 streaming read of `logits`!**
    3. **Exact Iterative Gumbel-Max Truncation (`MAX_ITERS = 64`)**: Re-initializes `Philox` with the identical `(rng_seed, rng_offset)` and streams `logits` again: for all tokens strictly beating the current candidate's *pre-Gumbel* logit (`logit > candidate_logit_pre_filter`), counts `num_above_candidate` (`top_k`), sums probability `mass_above_candidate` (`top_p`), AND simultaneously reduces `next_candidate_logit_post_gumbel` (the Gumbel-max winner restricted to the strictly higher-logit set!).
    4. Because the Gumbel-max trick satisfies **independence of irrelevant alternatives (IIA)**—the argmax of $l_i + G_i$ conditioned on $i \in S$ has the exact softmax distribution restricted to $S$—the first candidate in the sequence that satisfies `num_above < top_k && mass_above < top_p && val >= max + log(min_p)` is an **exact sample from the truncated distribution**! Because high-probability tokens win Pass 0 ~85–99% of the time, expected verification passes $\approx 1.0\text{–}1.2$ with **zero sorting**.
- **8-Way Bank-Replicated `RadixTopKSmall` (`radix_top_k_small.metal`, `#1102`)**:
  - Maps `bf16`/`fp16` scores to order-preserving 16-bit `uint` keys (`top_k_16bit_key`), uses **`HISTOGRAM_REPLICAS = 8` (`simd_lane_id % 8`)** across 256 buckets (`2 * 2048` `atomic_uint`s) to eliminate shared-memory atomic serialization on skewed score distributions, finds the exact `k`-th 16-bit threshold in **two 8-bit passes**, packs `(above_count | (tie_count << 16))` into a single `uint` prefix sum, and either emits unsorted winners in column order (`4.7×` faster) or bitonic-sorts `MAX_K <= 512` winners (`1 uint/thread`) using `simd_shuffle_xor` for `stride < 32` and double-buffered shared memory for `stride >= 32`.

### 3.3 Euler-Tour Subtree-Pruned Constrained Decoding (`trie.rs`, `grammar.rs`, `stream.rs`)

- **Euler-Tour Dead-Subtree Skipping (`trie.rs:14-66`)**: Walks the DFS-ordered `GpuTrieNode` slice, calling `grammar.rollback(last_height - height + 1)` whenever climbing up a branch. If `grammar.is_terminated()` or `grammar.accept_token(tok)` rejects a speculative node, **all descendants in `token_index ..= node.trie_end` (`dead_until = node.trie_end + 1`) immediately bypass `llguidance` and fill `u32::MAX`**, cutting CPU mask generation cost by 2×–5× on constrained JSON/schema trees, then rolls back `pushed` steps to leave `Grammar` pristine until `trie::accept`.
- **Zero-Bubble Overlap (`stream.rs:815-860`)**: Submits the entire target model forward pass command buffer *before* resolving `last_job` and calling `trie::fill_bitmasks`, completely hiding CPU grammar evaluation behind 30–80 layers of GPU compute, then submits a tiny `sample and accept` command buffer. Also enforces explicit `ParserLimits` (`#1366` `2cc09131`) to cap `llguidance` lexer/Earley memory growth.

---

## 4. Quantization, Matmul/`MegaMoE` Kernels, Intrinsics & Runtime Execution

### 4.1 Build-Time Undocumented Apple `llvm.agx3.*` Intrinsic Injection & `COMPRESSION_LZMESH`

Apple's public Metal Shading Language (`<metal_stdlib>`) does **not** expose direct single-instruction NAX MMA intrinsics (only high-level `mpp::tensor_ops::matmul2d`, which forces rigid threadgroup/descriptor overhead), per-instruction SLC cache-bypass hints, or M6 hardware simdgroup yield. `uzu` unlocks all three via a brilliant build-time compiler bypass (`crates/uzu-engine/build/metal/`):

1. **Mangled-Symbol Probe + Raw LLVM IR `.ll` Synthesis (`intrinsics/nax.rs`, `intrinsics/cache_control.rs`)**:
   - Compiles synthetic C++ template instantiations from `nax.h` and `cache_control.h` with `xcrun metal -S -emit-llvm` (`emit_probe_ir`) to harvest Apple clang's exact mangled symbol names.
   - Generates a raw `.ll` LLVM IR module defining those mangled symbols as `alwaysinline convergent nounwind` wrappers around undocumented Apple GPU intrinsics and links the compiled `.air` bitcode into every shader module:
     - **M5 (`Apple10`) & M6 (`Apple11`) NAX (`nax.h`, `nax.rs`)**:
       - `@llvm.agx3.igemm16x16x16[.sat][.fp]` (`I8/U8 × I8/U8 -> I32` or **`.fp` direct hardware fused `I32 -> F32` output conversion**!).
       - `@llvm.agx3.fgemm16x16x16.v8{f16,bf16,f32}.v8{f16,bf16,f32}` (`-> <8 x float>`).
       - **M6 (`Apple11`) Half-Tile 2×-Throughput Shapes**: `@llvm.agx3.igemm8x16x16`, `@llvm.agx3.igemm16x8x16`, `@llvm.agx3.fgemm8x16x16`, `@llvm.agx3.fgemm16x8x16`—issuing at **2× the rate** of `16×16×16` for `M <= 8` decode/tree batches with half the accumulator registers!
     - **AGX3 Cache Hierarchy Control (`cache_control.h`, `cache_control.rs`)**:
       - `@llvm.agx3.load.with.cachectl.global.*` and `@llvm.agx3.store.with.cachectl.global.*` with policies `Cached = 0`, `BypassL1 = 1`, and **`BypassL1L2 = 3`** (streams cold weights directly from Apple's huge SoC **System Level Cache (SLC)** without evicting hot activations/accumulators from GPU L1/L2!).
       - **Documented M5 Max 64-Byte LSU Sector Law (`cache_control.h`)**: AGX3's Load/Store Unit fetches **64-byte cache sectors**. `BypassL1L2` wins on contiguous $\ge 64\text{ B}$ simdgroup weight streams (`uint4` × 32 lanes = 512 B), **but causes 2×–4× bandwidth amplification on strided sub-64B loads** because bypassed uncoalesced sectors are never cached in L1 for neighboring lanes!
     - **M6 Hardware Simdgroup Yield (`mega.h`)**: `@llvm.air.yield.simdgroup(i32 1)` (`__asm("llvm.air.yield.simdgroup")` on `__METAL_MACOS__ >= 260400 && GPU_ARCH >= 1700001`), yielding execution resources during persistent megakernel spin-waits without burning ALU issue slots!
2. **Undocumented `COMPRESSION_LZMESH` (`0xE05`) Binary Compression (`build/metal/compression.rs`, `metal/decompression.rs`)**:
   - Compresses compiled `.metallib` archives at build time via Apple `libcompression` algorithm `0xE05` (`COMPRESSION_LZMESH`) and decompresses lazily on load, shrinking binary footprint dramatically despite hundreds of specialized kernel variants.

### 4.2 Mirai Reversed-Tape Hash-Dithered Trellis (`QtipGaussian`), `D4S4`, `Microfloat`, & `OutputStack`

- **Reversed-Tape ALU-Only Trellis Quantization (`trellis.h`, `qtip_gaussian.rs`, commits `da4b53c6` `#1250`, `2a78f986` `#1374`)**:
  - Supports **17 combinations** of vector width `V ∈ {2, 4}`, state transition bits `T ∈ {4, 5, 6, 7, 8}` (`T/V` = **`2.0` to `4.0` bpw** for `V=2`/`V=4` up to `8.0` bpw), and state restart intervals `R ∈ {0, 40, 48, 64, 128}` columns, with `IrwinHall` (sum-of-uniforms Gaussian approximation) or `Uniform` codebooks.
  - **Why Traditional QTIP / Trellis Kernels Bottleneck on GPUs**: Standard trellis/VQ quantizers use shared-memory 256-entry FP16 codebooks (causing 32-way shared-memory bank conflicts!) and variable-offset bitstreams requiring divergent byte loads.
  - **`uzu`'s Two Innovations**:
    1. **Reversed LSB-First Tape**: Encodes trellis state transitions backward so `read_trellis_window` loads a fixed unconditional `2` (`<=33` bits) or `3` (`<=65` bits) `uint` words per lane and shifts by `bit_offset & 31`—**zero divergent loads**.
    2. **Pure-ALU Multiplicative-Hash Codebook (`trellis.h:95-190`)**: Reconstructs Gaussian/Uniform lattice points directly in integer/FP registers using 32-bit golden-ratio multiplicative hashing + Irwin-Hall quadratic/piecewise polynomial evaluation with positive `WEIGHT_BIAS = 54` (`uchar` unsigned output!)—**zero LUT, zero shared-memory reads, zero bank conflicts**, feeding directly into NAX `igemm` (with bias canceled analytically via `rotated_input_sums`!).
- **Per-Expert Heterogeneous Bitwidth MoE (`QtipGaussianExpertsSpec`, `qtip_gaussian.rs:15-24`)**: Stores `transition_bits: Box<[u32]>` **per individual expert**, allowing hot/sensitive MoE experts to run at higher bpw (e.g., `V2T7` = 3.5 bpw) and cold experts at ultra-low bpw (e.g., `V2T4` = 2.0 bpw) inside the same concatenated buffer!
- **`D4S4` Root-Lattice & `Microfloat` (`d4s4_spec.rs`, `microfloat_spec.rs`)**: Supports $D_4$ 4D sphere-packing lattice codes (1 code / 4 cols + ladder scale / 64 cols) and `Nvfp4` / `Mxfp4` microfloats.
- **`OutputStack` Heterogeneous Row Stacking (`output_stack.rs`)**: Allows a single `Linear` matrix (e.g., fused QKV or LM head) to concatenate row slices quantized with *different* specs/bitwidths while sharing **one** upfront input RHT (`InputRhtParameters`) or Kronecker (`TrellisPreparation`) transform!
- **GEMM Dispatch & Dynamic INT8 Activation Crossover (`matmul/gemm/policy.rs`, `#1299` `929e7037`)**:
  - Tile `BM` selection: `M <= 32 -> BM = 16`, `33 <= M <= 64 -> BM = 32`, `M > 64 -> BM = 64` (`BN = 64`, `BK = 32` FP / `64` INT8).
  - On M5+ (`Apple10+`), dynamically quantizes RHT-rotated activations to `INT8` (`MatmulA::Int8`) so `4-bit / 8-bit / Trellis` weights execute on integer NAX `igemm` (**+12%–28% prefill & speculative batch GEMM throughput**).

### 4.3 Persistent Single-Dispatch `MoeMega` Megakernel (`moe_mega.metal`, `mega.rs`, `#1292`, `#1350`, `#1358`)

Conventional MoE execution (`vLLM`, `SGLang`, `llama.cpp`, `mlx-lm`) launches **8–12 separate kernels** per MoE layer (router GEMM → top-$k$ softmax/sigmoid → histogram → prefix sum → token scatter/gather → gate/up grouped GEMM → SwiGLU → optional RHT → down grouped GEMM → weighted scatter-add), losing `50–120 µs/layer` in dispatch/barrier latency at decode/tree batch sizes (`batch = 1..32`).

`uzu`'s **`MoeMega` (`moe_mega.metal`, `batch <= 32`)** fuses the **entire MoE sublayer into ONE persistent GPU dispatch**:
- Launches up to `min(gpu_cores * max_tg_per_core, 256)` persistent threadgroups (`4` simdgroups = `128` threads/TG).
- **Cross-Threadgroup Device Barrier (`BatchSync` in `mega.h`)**: Uses 64-byte cacheline-padded `atomic_uint` arrival/generation counters over Metal `coherent(device)` workspace buffers:
  - **M1–M5**: Only `simd_lane_id == 0` polls `atomic_load_explicit(..., memory_order_acquire)` (cutting L2 coherence polling traffic by **32×**!).
  - **M6 (`Apple11`)**: Calls hardware `yield_simdgroup(1)` inside the spin loop so waiting simdgroups yield ALU resources to active warps!
- **6 In-Kernel Persistent Phases (`moe_mega.metal`)**:
  1. **Router K-Split + Reduction**: Threadgroups split `model_dim` across router columns, write partial sums to `coherent(device)` scratch, sync, and TG 0 runs top-$k$ routing (`Softmax` or `Sigmoid` + normalization + `renormalize`) + builds `expert_offsets` & `token_expert_map` in one pass!
  2. **Work-Stealing Gate/Up + Shared Experts (`steal_threadgroup_work`)**: Threadgroups atomically claim `(expert_tile, token_group)` tiles from a global `atomic_uint` counter—**concurrently executing both routed experts AND dense shared / gated-shared experts in the same work-stealing pool** (eliminating separate shared-expert dispatches)!
  3. **In-Place SwiGLU / GELU + Clipping / Soft-Cap + Optional Inter-Projection RHT**: Applies gated activation (including Gemma/GPT-OSS up/gate clipping) and, when `down_proj` is RHT-quantized, performs **in-kernel Hadamard rotation + dynamic INT8 quantization** into `coherent(device)` intermediate memory.
  4. **Work-Stealing Down GEMM + Weighted Atomic Accumulation**: Dynamically steals `down_proj` tiles, multiplies by `expert_weight` (and sigmoid `shared_gate` for gated-shared experts), and accumulates into final outputs (`#1292`: `+8–15%` end-to-end MoE decode on Qwen4-35B-A3B).
- For `batch > 32` (large prefill), automatically switches to **`MoeStaged`** (`staged.rs`) with high-throughput `BM = 64` grouped GEMMs.

### 4.4 Metal 4 Single-Encoder `RangeSet<u64>` Hazard Graph, `PoolAllocator`, & 4-Way Stream Overlap

- **Metal 4 Single-Encoder Automatic Hazard Graph (`metal/command_buffer.rs`)**:
  - Recycles `MTL4CommandAllocator` via `.reset()`, binds buffers via `MTL4ArgumentTable` (`max_buffer_bind_count(31)`), and keeps **one single `MTL4ComputeCommandEncoder` open across the entire pass**—implementing `encode_copy` (`16B/4B/1B` aligned `BlitCopyMetalKernel`) and `encode_fill` (`BlitFillMetalKernel`) as compute kernels so `MTLBlitCommandEncoder` transitions never occur!
  - Every generated Rust kernel wrapper reports its exact `[Access { range: gpu_addr..gpu_addr+size, write }]` list to `command_buffer.access(...)`. `MetalCommandBufferEncoding` tracks active `reads: RangeSet<u64>` and `writes: RangeSet<u64>` and inserts `barrier_after_encoder_stages_before_encoder_stages(Dispatch, Dispatch, Device)` **only when a RAW, WAR, or WAW virtual-address collision occurs**, automatically unlocking concurrent execution of independent projections (e.g., Q/K/V parts, parallel residual streams, speculator branches) with zero manual graph-coloring code!
- **O(1) Bit-Width `PoolAllocator` (`common/allocator/pool.rs`)**: `[Mutex<VecDeque<T>>; 32]` indexed by `(size - 1).bit_width()`, recycling power-of-two GPU scratch buffers immediately on Rust `Drop` (sound because `RangeSet<u64>` automatically inserts a WAR/WAW barrier if the next kernel reuses that GPU virtual address!).
- **Geometric `2.2×` NVMe-GPU Prefill Ramp & Speculative `draft.guess()` NVMe Read-Ahead (`stream.rs:235-272, 745-812`, `embedding_table_disk.rs`)**:
  - For models with multi-gigabyte on-disk `NGramInjection` (`Engram`) tables (`EmbeddingTableDisk`), GPU prefill (`~125 µs/tok`) is `~2.2×` (`11/5`) slower than QD=64 random NVMe SSD reads (`~55 µs/tok`). `plan_ngram_prefill_chunks` starts with a tiny `FIRST_CHUNK = 256` tokens and **scales each subsequent chunk by `11/5` (`256 -> 563 -> 1239 -> max_batch`)** so chunk $c+1$'s NVMe fetch is 100% hidden behind chunk $c$'s GPU execution!
  - During speculative decode, as soon as `DFlash` finishes (`draft_pending`), the CPU extracts top `[3, 2, 1, 1]` lookahead tokens (`draft.guess()`) and fires **speculative NVMe reads (`ngram_ahead`) while `Weaver` + `ConfidenceHead` + `LinearizeTree` are still running on the GPU**; when the final tree arrives, `start_lookup(..., ngram_ahead)` deduplicates `(file_addr, offset)` and fetches *only* the delta rows, while `encode_pre_ngram` runs layers `0 .. first_ngram_step` on the GPU concurrently with the remaining SSD wait!
- **Novel Residual & Embedding Fusions (`per_layer_embedding.rs`, `block_attention.rs`, `gated.rs`)**:
  - **`PerLayerEmbedding` (Gemma 3n / MatFormer)**: Batches all `num_layers * ple_dim` projections into one upfront GEMM + RMSNorm and **absorbs `model_projection_scale^2` into `norm_config.epsilon /= scale_squared`**, saving an entire scaling kernel.
  - **`BlockAttnResConnection` (`block_attention.rs`) & `GatedResidualConnection` (`gated.rs`)**: Native support for Kimi/Moonshot Block Attention Residuals (including looped-transformer low-rank `MessageGates`) and Multi-Stream Gated Residuals (`GR`, distinct from Sinkhorn `mHC`), **fusing RHT input sign multiplication directly into `GatedResidualMixKernel`**.

### 4.5 Cross-Platform Vulkan 1.3 + Slang Backend (`backends/vulkan/*`, `qcom.slang`)

- Compiles a single Slang shader codebase (`build/slang/`) to SPIR-V (`Vulkan 1.3`) across NVIDIA (`VK_NV_cooperative_matrix2`), AMD RDNA/CDNA (`VK_KHR_cooperative_matrix`), Intel XPU, ARM Mali, and Qualcomm Adreno (`#1377`, `#1378`, `#1397`, `#1423`).
- **AMD RDNA Wave32 Auto-Forcing (`physical_device.rs:172-183`)**: Automatically compiles unannotated kernels with subgroup size `32` on RDNA GPUs (where driver default is Wave64), doubling subgroup occupancy and matching 32-lane warp algorithms.
- **Qualcomm Adreno Inline SPIR-V Cooperative Matrix (`qcom.slang`)**: Emits inline `spirv_asm` (`OpBitCastArrayQCOM`, `OpCompositeConstructCoopMatQCOM`, `OpCompositeExtractCoopMatQCOM`) to construct `CoopMat<half, Subgroup, 64, 16, MatrixA>` directly from 8 GPR `uint` words (`GemmBLayout::Tiled64`), using bitwise `bf16_word_to_f16` conversion and **branch-free `select(...)` clamped boundary loads** to prevent Adreno's shader compiler from spilling indexed loops to scratch memory!

---

## 5. Quantitative Commit & PR Forensics Ledger

| Commit / PR | Subsystem | Concrete Mechanism | Hardware Target | Quantitative Impact / Threshold |
| :--- | :--- | :--- | :--- | :--- |
| `a4fc08ab` (`#875`) | Attention Prefill | Segmented `2048`-key split-KV prefill for `q_len > 64, k_len >= 16384` (`<= 256 MiB` scratch) | Apple Silicon Metal | **+9.0% @ 16K, +12.6% @ 61K, +16.4% @ 102K** prefill tok/s |
| `15457249` (`#930`) | Attention Epilogue | Fused sigmoid output gate (`1 / (1 + exp(-gate))`) into `store_output_row` after inverse RHT | Metal / Vulkan | **-0.4 ms / verify pass**; eliminates `[Q, H*D]` read/write |
| `7e1c4dc5` (`#1003`) & `99eb721a` (`#1049`) | NAX RHT-INT8 Attention | End-to-end RHT INT8 Q/K + UINT8 V attention on M5 NAX with `log2(v_scale)` logit absorption & FA-4 lazy rescaling (`8.0` log2 threshold) | Apple M5/M6 (`Apple10+`) | **~2× KV memory compression** vs BF16 + full integer `igemm16x16x16` $QK^T$ & $PV$ |
| `59f87283` (`#1059`) & `1132b0cd` (`#1069`) | Pre-M5 SIMD Attention | Fold `q_scale * attn_scale * log2(e)` into `half2` query fragments + prefetch `v_codes` registers before $QK^T$ | Apple M1–M4 (`Apple7–9`) | **-15% to -17% attention latency on M1/M2; -8% to -12% on M3/M4** |
| `b1c48fe2` (`#1070`) | QSA Block-Sparse | Pre-norm mean-pooled INT8 key indexer + ReLU-gated 4-head `AttentionBlockScore` + budget bypass | Metal / Vulkan / CPU | Sub-linear long-context decode; zero overhead when `blocks <= budget` |
| `622e730d` (`#1102`) | `RadixTopKSmall` | 8-way bank-replicated 2-pass 8-bit radix top-$k$ with `sorted = false` column-order emit for QSA | Metal / Vulkan | **4.7× faster** top-$k$ block selection vs bitonic-sorted top-$k$ |
| `03ef61ea` (`#1231`) & `0c898301` (`#1232`) | `Weaver` + `AncestorAttention` | Dedicated 4-simdgroup `AncestorAttention` fusing RoPE + RHT + INT8 KV write + prefix/ancestor attention | Apple M5 Max | **+8% Weaver draft speed**; eliminates `AttentionPrepare` per tree round |
| `b1f823ee` (`#1242`) | Attention Prepare | Fused `QKVL2Op::Clip` (`min(1, threshold / (l2 + eps))`) into `AttentionPrepare` | Metal / Vulkan / CPU | Zero-dispatch QKV norm clipping for Inkling/Gemma-class models |
| `5e210772` (`#1248`) | NAX Attention Tile | Shrink `PREFILL_TILE_ROWS` from `64` (`4 * TILE_QUERIES`) to `32` (`2 * TILE_QUERIES`) | Apple M5 Max | **+6% Inkling, +2–3% Qwen** prefill/verify throughput via higher occupancy |
| `da4b53c6` (`#1250`) & `2a78f986` (`#1374`) | Mirai Trellis (`trellis.h`) | Reversed-tape unconditional `uint` bitstream + pure-ALU multiplicative-hash Irwin-Hall/dither reconstruction | Metal / Vulkan | **Zero shared-memory LUT bank conflicts** across 17 `2.0–8.0` bpw formats |
| `8b715250` (`#1267`) | `ConfidenceHead` | Fuse tree-relation encoding, slot pooling, and attention projections in `ConfidenceHead` | Metal | **`35 -> 6` dispatches; -73% `ConfidenceHead` GPU time** |
| `ef6b7412` & `3ee8782d` (`#1389`) | GDN `TreeVerify` | Single-dispatch subtree-masked WY `TreeVerify`; keep `16×16` Gram/inverse on SIMD (never MXU) while 16 V-simdgroups prefetch `h0` in parallel | Apple M5 Max | **Avoids -41% MXU penalty** on small triangular inverse; O(1) recurrent tree state |
| `d82a9114` (`#1292`), `#1350`, `#1358` | `MoeMega` | Single-dispatch persistent MoE megakernel (`batch <= 32`) with `coherent(device)` `BatchSync`, work-stealing, shared-expert co-scheduling, & M6 `yield_simdgroup(1)` | Apple M1–M6 | **+8%–15% end-to-end MoE decode** (`8–12 -> 1` kernel launch/layer) |
| `929e7037` (`#1299`) | Dynamic INT8 GEMM | Fuse RHT + dynamic per-row INT8 activation quantization into pre-norms / GDN output for M5 NAX `igemm` | Apple M5/M6 (`Apple10+`) | **+12%–28% prefill & tree-verify GEMM throughput** |
| `2cc09131` (`#1366`) | Grammar Limits | Bounded `llguidance` `ParserLimits` + Euler-tour dead-subtree skipping (`trie.rs`) + forward-pass overlap | All Backends | **Zero grammar CPU bubble** during constrained speculative decoding |
| `4c6e3b12` (`#1387`) & `c7651153` (`#1388`) | GDN `StateAdvance` + RHT | Single-dispatch register-resident `StateAdvance` along winning path + fused RHT-INT8 quant in `TreeVerify` | Apple Silicon Metal | **~50% faster GDN state commit**; eliminates standalone `ActivationTransform` |
| `9942a21b` (`#1390`) & `9968a517` (`#1391`) | QSA Sparse Tiles | Pack GQA heads of 1 query token per NAX tile (`query_row_step = q_len`) + `skip_padding` | Apple M5 Max | **`126 -> 110` GPRs** (eliminates register spilling in sparse attention) |
| `22b3e30c` (`#1402`) | GDN Chunked Prefill | Fuse `precompute` (`6 -> 3` dispatches), `bf16` `t_mat`, transposed shared state, lower `MXU_MIN_T` to `96` | Apple M5 Max | **`349 -> 260 µs` @ T=96 (-25.5%); `464 -> 261 µs` @ T=128 (-43.8%)** |
| `#1377`, `#1378`, `#1397`, `#1423` | Vulkan 1.3 + Slang | `VK_NV_cooperative_matrix2`, `VK_QCOM_cooperative_matrix_conversion` (`qcom.slang`), RDNA Wave32 auto-select | NVIDIA / AMD / Qualcomm Adreno | Native cooperative-matrix GEMM, GDN, and QSA across desktop & mobile Vulkan |

---

## 6. Distilled Optimization Laws, Crossover Thresholds & Anti-Patterns

### 6.1 Optimization Laws & Quantitative Crossover Thresholds

1. **`[Common]` Orthogonal Basis Persistence Law (RHT Q/K/V + Log2 Scale Absorption)**:
   - *Law*: Applying an identical orthogonal transform $R = \frac{1}{\sqrt{d}} H D$ to $Q$, $K$, *and* $V$ preserves both $Q K^T$ and $P V$ up to output basis $R$. Furthermore, any positive per-key multiplicative scale $s_k^V$ on $V$ can be moved across the $P \times V$ contraction into the base-2 softmax exponent as $+\log_2(s_k^V)$ before quantizing $P$ to `UINT8`, provided the softmax denominator accumulates $p_{r,k} / s_k^V$.
   - *Payoff*: Unlocks **true 8-bit integer MMA (`INT8×INT8` $QK^T$ AND `UINT8×UINT8` $PV$)** with 1-byte KV storage, near-FP16 perplexity, and only **one** inverse Hadamard per final attention output row.
2. **`[Common]` FlashAttention-4 Lazy Rescaling Threshold (`RESCALE_THRESHOLD = 8.0` log2 units = $256\times$)**:
   - *Law*: When accumulating quantized 8-bit probability tiles (`uchar` `/ 255.0f`) into FP32 output accumulators via per-block `block_weight = exp2(block_max - running_max) / 255.0f`, FP32 has 8 bits of exponent headroom and 24 bits of mantissa—deferring accumulator rescaling until `step_max > running_max + 8.0f` eliminates ~90% of vector rescales with zero precision loss.
3. **`[Common]` Subtree-Masked WY Linear-Attention Speculative Verification Law**:
   - *Law*: Any gated linear recurrence $H_t = e^{g_t} H_{t-1} + \beta_t k_t v_t^T$ over an Euler-tour linearized speculative tree (`[trie_start, trie_end]`) reduces to a single read-only matrix contraction against $H_0$ plus inversion of a `B×B` unit-lower-triangular matrix $I + A_{\text{tree}}$ masked by `row ∈ [trie_start[col], trie_end[col]]`.
   - *Crossover*: Eliminates $O(B \cdot d_k d_v)$ state cloning (`>120 MiB` saved on 30-layer GDN models); chunked WY prefill beats sequential recurrence at **`T >= 96` (`MXU_MIN_T = 96`)**.
4. **`[Common]` Sorting-Free Gumbel-Rejection Sampling Law**:
   - *Law*: By Gumbel-max IIA, drawing $i^* = \arg\max_i (l_i / T + G_i)$ with reproducible counter-based PRNG (`Philox`) and iteratively restricting to $\{i : l_i > l_{i^*}\}$ until `count_above < top_k && mass_above < top_p && l_{i^*} >= max + ln(min_p)` produces an **exact** truncated sample in `~1.0–1.2` streaming reads with `0 bytes` of global scratch and `0` sorts.
5. **`[Common]` KV-Shared Trailing-Layer Prefill Slicing Law**:
   - *Law*: In any architecture whose top $L_{\text{tail}}$ layers read shared KV caches from earlier layers and own no recurrent/N-gram state, prefill of $N$ prompt tokens requires running those $L_{\text{tail}}$ layers + final Norm + LM Head on **only 1 token** (token $N-1$), saving $\frac{N-1}{N} \cdot \frac{L_{\text{tail}}}{L_{\text{total}}}$ of prefill FLOPs.
6. **`[Common]` Geometric NVMe-to-Accelerator Prefill Ramp Law (`r = T_gpu / T_io = 2.2×`)**:
   - *Law*: When per-token GPU compute time $T_{\text{gpu}}$ exceeds async SSD lookup time $T_{\text{io}}$ by ratio $r = T_{\text{gpu}} / T_{\text{io}}$ (`125 µs / 55 µs ≈ 2.2` at QD=64), sizing prefill chunks geometrically as $C_0 = 256, \; C_{k+1} = \min(\lfloor r \cdot C_k \rfloor, C_{\max})$ exposes only $C_0 \cdot T_{\text{io}} \approx 14\text{ ms}$ of cold I/O and hides 100% of remaining SSD reads behind GPU compute.
7. **`[Common]` Unsorted Column-Order Block-Sparse Top-K Law**:
   - *Law*: Block-sparse attention is invariant to block visitation order when causal/SWA/tree masks check true token coordinates; omitting final top-$k$ sorting (`RadixTopKSmall<sorted=false>`) yields a **4.7×** speedup and preserves monotonic memory traversal.
8. **`[Common]` Pure-ALU Hash-Dithered Reversed-Tape Trellis Law**:
   - *Law*: Replacing shared-memory VQ/trellis lookup tables with a reversed LSB-first bitstream + multiplicative-hash Irwin-Hall polynomial evaluation eliminates all shared-memory bank conflicts and divergent byte loads for `2.0–4.0` bpw weights.
9. **`[Platform-Specific: apple-silicon-metal]` AGX3 64-Byte LSU Cache-Bypass Sector Law**:
   - *Threshold*: Use `llvm.agx3.load.with.cachectl(..., BypassL1L2=3)` **only** when per-simdgroup global access is contiguous $\ge 64\text{ B}$ per sector (e.g., streaming quantized GEMM/MoE weights directly from Apple's SoC SLC while keeping activations hot in L1/L2). Never apply `BypassL1L2` to strided $< 64\text{ B}$ gather loads (causes **2×–4× sector amplification**).
10. **`[Platform-Specific: apple-silicon-metal]` Persistent `MoeMega` vs `MoeStaged` & Split-KV Thresholds**:
    - *`MoeMega` Crossover*: Persistent single-dispatch MoE wins for **`batch <= 32`** (`8–12 -> 1` kernel); switch to `MoeStaged` (`BM = 64`) at **`batch > 32`**.
    - *GEMM `BM` Thresholds*: `M <= 32 -> BM = 16` (or M6 `8×16×16` at 2× issue rate for `M <= 8`), `33..=64 -> BM = 32`, `M > 64 -> BM = 64`.
    - *Attention Long-Prefill Split*: `q_len > 64 && k_len >= 16384 -> 2048`-key segments (`<= 256 MiB` scratch).
    - *NAX Decode Split-KV*: `round(sqrt(k_len / max(q_len, 16)))`, overridden by `div_ceil(gpu_cores * 4, base_tgs)` iff `fill_splits >= 2 * splits`.
11. **`[Platform-Specific: apple-silicon-metal]` Metal 4 Placement-Sparse KV + Single-Encoder `RangeSet<u64>` Law**:
    - *Law*: Mapping `MTLHeapType::Placement` physical pages into `StorageModePrivate` placement-sparse buffers eliminates PagedAttention block-table indirection while keeping physical memory proportional to actual sequence length; pairing a single `MTL4ComputeCommandEncoder` (compute-based copies/fills) with virtual-address `RangeSet<u64>` hazard tracking eliminates encoder-switch bubbles.
12. **`[Platform-Specific: amd-rocm-hip]` & `[Platform-Specific: vulkan-intel-xpu-webgpu]` RDNA Wave32 Subgroup Override**:
    - *Law*: Explicitly request `subgroupSize = 32` (`VK_EXT_subgroup_size_control` / `-mno-wave64`) on AMD RDNA architectures whenever workgroup X-dimension is a multiple of 32 so 32-lane warp reductions/shuffles run without half-empty Wave64 lanes or extra LDS barriers.
13. **`[Platform-Specific: mobile-npu-arm-cpu]` Adreno `SPV_QCOM_cooperative_matrix_conversion` Branch-Free Tail Law**:
    - *Law*: On Qualcomm Adreno GPUs, construct `64×16` FP16 cooperative matrices directly from 8 GPR `uint` words (`Tiled64` layout) via `OpBitCastArrayQCOM` + `OpCompositeConstructCoopMatQCOM`, and replace predicated/indexed boundary loops with clamped reads + `select(...)` bitmasks so the compiler never spills loop-indexed arrays to Adreno private scratch memory.

### 6.2 Anti-Patterns & Traps Uncovered in `uzu`

1. **`[Common]` Anti-Pattern: Packing Distinct Query Tokens into One Sparse-Attention MMA Tile (`#1390`)**:
   - *Trap*: Packing 16 different query positions into one `16×16` MMA tile during per-token block-sparse attention (`QSA` / `DSA`) forces the tile to iterate over the *union* of 16 sparse block sets, destroying sparsity and spilling GPRs (`126` regs).
   - *Fix*: Pack **all GQA query heads of a single query position** into one MMA tile (`query_row_step = q_len`) so all rows share one identical `block_indices` list (`126 -> 110` GPRs).
2. **`[Common]` / `[Platform-Specific: apple-silicon-metal | cuda-nvidia | amd-rocm-hip]` Anti-Pattern: Forcing Small `8×8` / `16×16` Triangular Inversions onto Matrix/Tensor Units (`#1389`)**:
   - *Trap*: Using NAX/Tensor Cores for the `16×16` Gram matrix and unit-lower-triangular $(I + A)^{-1}$ forward substitution in GDN `TreeVerify` was **up to 41% slower** than warp-shuffle SIMD on Simdgroup 0, while leaving the remaining simdgroups idle!
   - *Fix*: Dedicate Warp/Simdgroup 0 to register-resident SIMD triangular inversion while Warps 1..16 concurrently prefetch `H_0` and compute `K^T H_0` on matrix units.
3. **`[Common]` Anti-Pattern: Ring-Buffer Parallel Compaction Without Dead-Copy Filtering (`state.rs:268`)**:
   - *Trap*: Dispatching a parallel KV compaction kernel over `accepted_indices` when `accepted_len > sliding_window_capacity` causes two threads (`i` and `i + capacity`) to write to the same modulo slot `(offset + i) % capacity`, corrupting the SWA cache!
   - *Fix*: Filter out `i + capacity < count` (`is_dead`) on the host before launching compaction.
4. **`[Platform-Specific: apple-silicon-metal | cuda-nvidia | amd-rocm-hip]` Anti-Pattern: All-Lane Atomic Polling in Persistent Megakernels (`mega.h`)**:
   - *Trap*: Having all 32 lanes of every waiting warp spin-poll `atomic_load_explicit(acquire)` floods the L2 atomic/coherence fabric and starves active compute warps writing to DRAM/L2.
   - *Fix*: Restrict spin-loads to `lane_id == 0` + `simd_broadcast_first`, and invoke hardware warp yield (`yield_simdgroup(1)` on Apple M6, `__nanosleep` on CUDA Hopper/Blackwell, `s_sleep` on AMD CDNA/RDNA).
5. **`[Platform-Specific: apple-silicon-metal]` Anti-Pattern: Mixing `MTLComputeCommandEncoder` and `MTLBlitCommandEncoder` Mid-Pass**:
   - *Trap*: Using Metal's blit encoder for small buffer copies/zero-fills splits the compute encoder and drains GPU pipelines on every copy (`DFlash` feature gather, residual slice, KV state copy).
   - *Fix*: Dispatch specialized 16B/4B/1B compute copy/fill kernels inside a single persistent `MTL4ComputeCommandEncoder` guarded by virtual-address `RangeSet<u64>` barriers.

---

## 7. 11-Runtime Compare-and-Contrast & Beyond-SOTA Cross-Pollination Blueprint

### 7.1 Architectural Comparison: `uzu` vs the 10-Runtime Synthesis (+ `Magnitude` & `TensorFold` Notes)

| Capability / Axis | `trymirai/uzu` | Best Prior Runtimes (`vLLM` / `SGLang` / `FlashInfer` / `mlx` / `TensorFold` / `llama.cpp` / `TRT-Edge` / `LiteRT-LM` / `ExecuTorch`) | Who Wins & Why |
| :--- | :--- | :--- | :--- |
| **KV Cache Compression & Attention MMA** | Online RHT on Q, K, **and** V (`1 B/elem` + `bf16` scale) + M5 NAX `INT8×INT8` $QK^T$ & **`UINT8×UINT8` $PV$ via `log2(v_scale)` logit absorption** + FA-4 lazy rescaling | `vLLM`/`FlashInfer`: FP8 KV (no online RHT; FP8 Tensor Core). `mlx`: TurboQuant Walsh-Hadamard 2–3 bit K (dequantizes in registers; FP16 MMA). `TRT-Edge`: INT4-GPTQ/FP8 KV | **`uzu` wins at 8-bit integer hardware utilization & accuracy** (`log2(v_scale)` absorption enables true integer $PV$ without dequantizing $V$); `mlx` TurboQuant wins at `<3.5` bpw extreme compression. |
| **KV Virtual Memory Layout** | **Metal 4 Placement-Sparse Buffers** (`MTLHeapType::Placement`): 100% contiguous virtual address + NAX-tiled layout + lazy physical page mapping | `vLLM`/`SGLang`/`FlashInfer`: Software PagedAttention block tables. `llama.cpp`/`TensorFold`: Contiguous upfront reservation (`TensorFold` reserves 6.5 GiB upfront) | **`uzu` wins single-stream / edge memory efficiency & kernel simplicity** (zero block-table indirection + lazy growth); `vLLM`/`SGLang` win multi-tenant prefix-tree sharing (`RadixCache`). |
| **Hybrid GDN / SSM Speculative Tree Verify** | **Single-dispatch read-only `TreeVerify`** (`O(1)` state memory, subtree-masked WY $(I+A_{\text{tree}})^{-1}$, `simd_shuffle` conv ancestors) + `StateAdvance` | `SGLang`/`vLLM`: Multi-slot Mamba/GDN state pool cloning per tree node/branch. `mlx-lm`/`llama.cpp`: Sequential fallback or full state snapshot | **`uzu` wins decisively**—zero `ssm_state` cloning (`>120 MiB` saved) and single-dispatch parallel verification for arbitrary 16-node trees. |
| **Speculative Drafter Stack** | **3-stage `DFlash` (block-parallel non-causal SWA) + `Weaver` (`AncestorAttention`) + `ConfidenceHead` + GPU `LinearizeTree`** | `SGLang`/`vLLM`: EAGLE-3 / MTP. `TensorRT-Edge-LLM`: EAGLE-3 tree. `LiteRT-LM`: MTP Drafter | **`uzu` sets the edge SOTA** by combining parallel masked SWA drafting (`DFlash`) with lightweight relational tree calibration (`ConfidenceHead`) and 100% GPU-resident tree pruning. |
| **Stochastic `top_k + top_p + min_p` Sampling** | **Single-kernel sorting-free `UnifiedSampling`** (Philox Gumbel-max iterative threshold tightening, ~1.0–1.2 passes, 0 scratch) | `FlashInfer`: AirTopP multi-pass radix/rejection. `vLLM`: Full radix sort. `mlx`/`llama.cpp`: Host/multi-kernel sort+cumsum | **`uzu` wins**—simplest, zero-scratch, exact conditional sampler with fused `u32` grammar bitmasking in 1 kernel. |
| **Ultra-Low-Bit Weight Quantization** | **Reversed-tape ALU-only hash-dithered Trellis (`QtipGaussian`, 2–4 bpw)** + **per-expert bitwidth `QtipGaussianExpertsSpec`** + `D4S4` | `llama.cpp`: `IQ2_XXS`/`IQ3_S` importance-matrix LUT grids. `mlx`: Affine/MXFP4/NVFP4. `ExecuTorch`/`LiteRT-LM`: 2–4 bit LUT/block | **`uzu` wins GPU compute scalability at 2–3.5 bpw** by eliminating shared-memory codebook bank conflicts via pure-ALU hash reconstruction + per-expert bit allocation. |
| **MoE Decode Execution** | **Single-dispatch persistent `MoeMega` (`batch <= 32`)** fusing router + routing + shared experts + gate/up + SwiGLU + RHT + down + reduction | `SGLang`/`vLLM`: DeepEP / FlashInfer fused MoE (still 4–6 kernels/layer). `mlx`/`TensorFold`: Multi-dispatch gather-mm / switch-GLU | **`uzu` wins low-batch (`<=32`) single-node MoE latency** (`8–12 -> 1` kernel launch per layer). |
| **Disk-Streamed N-Gram (`Engram`) Offload** | **Geometric `2.2×` NVMe ramp** + **`draft.guess()` speculative SSD read-ahead** + `encode_pre_ngram` GPU overlap | None of the 10 baseline runtimes implement overlapped NVMe N-gram (`Engram`) speculative streaming | **`uzu` uniquely solves NVMe-streamed Engram latency** on unified-memory laptops/desktops. |

---

### 7.2 Ten Beyond-SOTA Cross-Pollination Upgrades

#### Direction A — Porting `uzu` Breakthroughs INTO Our 10-Runtime Ecosystem

1. **`[Common]` + `[Platform-Specific: cuda-nvidia | amd-rocm-hip | apple-silicon-metal]` Port End-to-End RHT + `log2(v_scale)` Integer $PV$ + FA-4 Lazy Rescaling to `FlashInfer`, `vLLM`, `mlx`, and `llama.cpp`**:
   - *Mechanism*: Fuse simdgroup/warp Walsh-Hadamard + sign flip into RoPE/KV-append (`FlashInfer` `append_paged_kv_cache`, `mlx` `rope`+quantized `sdpa`, `llama.cpp` `flash_attn_ext`), store `INT8` K and biased `UINT8` V, add `log2(v_scale[k])` into base-2 attention logits before `exp2`, and execute `PV` on Hopper/Blackwell `wgmma.mma_async.sync.aligned.m64n128k32.s32.u8.u8` / CDNA3 `v_mfma_i32_16x16x32_i8` / M5 NAX `igemm16x16x16` with `RESCALE_THRESHOLD = 8.0f`.
   - *Expected Gain*: **1.35×–1.7× faster attention decode/prefill** vs FP16-dequantized INT8 KV and **near-zero perplexity loss** vs FP8 KV on outlier-heavy Qwen/Llama/Gemma models.

2. **`[Common]` Port Single-Dispatch Read-Only Subtree-Masked WY `TreeVerify` to `vLLM`, `SGLang`, `mlx-lm`, and `TensorRT-Edge-LLM` for Qwen3.5 / Hybrid GDN Models**:
   - *Mechanism*: Replace per-branch Mamba/GDN `ssm_state` cloning in `SGLang`/`vLLM` EAGLE-3 verification and `mlx-lm` speculative decoding with `uzu`'s Euler-tour `[trie_start, trie_end]` subtree-masked `16×16` WY inversion (`tree_verify.metal` algorithm: Warp 0 SIMD triangular inverse + Warps 1..N `H_0` prefetch & MMA) + post-verify `StateAdvance`.
   - *Expected Gain*: Eliminates **100% of speculative recurrent-state memory amplification** (`120–500 MiB/request` saved) and unlocks **2.2×–3.0× speculative tree speedup** on hybrid linear-attention models.

3. **`[Common]` Port Zero-Scratch Sorting-Free Gumbel-Rejection `UnifiedSampling` to `vLLM`, `FlashInfer`, `mlx`, `llama.cpp`, and `LiteRT-LM`**:
   - *Mechanism*: Replace multi-pass radix-sort / CDF `top_k + top_p + min_p` samplers (`vLLM` `TopKTopPSampler`, `mlx-lm` `top_p_sampling`, `llama.cpp` CPU sampler chain) with `uzu`'s single-threadgroup counter-PRNG Gumbel-max iterative rejection kernel (`unified_sampling.metal`) with inline `u32` grammar bitmasking.
   - *Expected Gain*: Cuts sampling latency for $V = 152\text{K}..262\text{K}$ from `80–350 µs` (sort + temp buffers) to **`15–30 µs` in 1 kernel with 0 B scratch**.

4. **`[Common]` Port KV-Shared Trailing-Layer Prefill Slicing (`ReadoutStep`) to `mlx-lm`, `LiteRT-LM`, `ExecuTorch`, `llama.cpp`, and `vLLM`**:
   - *Mechanism*: Detect trailing layers whose KV caches alias earlier layers (`kv_source_layer_index`, e.g., Gemma 3n / Gemma 4 / YOCO) at model load; run prompt tokens `0 .. N-2` only up to `last_stateful` and run trailing `readout_steps` + final RMSNorm + LM Head **only on token `N-1`**.
   - *Expected Gain*: **30%–50% TTFT reduction** on KV-shared edge/server architectures with zero accuracy change.

5. **`[Platform-Specific: cuda-nvidia | amd-rocm-hip | apple-silicon-metal]` Port Persistent Single-Dispatch `MoeMega` (`batch <= 32`) to `mlx`, `TensorFold`, `llama.cpp`, and `TensorRT-Edge-LLM`**:
   - *Mechanism*: Fuse router K-split + top-$k$ routing + shared-expert co-scheduling + work-stealing gate/up + SwiGLU + down + weighted reduction into one persistent cooperative/device-coherent kernel (`cudaLaunchCooperativeKernel` + Hopper/Blackwell `__nanosleep` + L2-persisting workspace on CUDA; `s_sleep` on ROCm; `llvm.agx3` / Metal 4 `coherent(device)` on `mlx` / `TensorFold`).
   - *Expected Gain*: **+10%–22% MoE decode/speculative-verify tok/s** by collapsing `8–12` launches/barriers per layer into `1`.

6. **`[Platform-Specific: apple-silicon-metal]` Port Build-Time `llvm.agx3.*` NAX / SLC `BypassL1L2` Intrinsics & Metal 4 Placement-Sparse KV Buffers to `mlx`, `llama.cpp` (`ggml-metal`), and `TensorFold`**:
   - *Mechanism*: Adopt `uzu`'s mangled-symbol `.ll` AIR bitcode linker to emit direct `igemm16x16x16` / M6 `igemm8x16x16` (`.fp` fused I32→F32) and `BypassL1L2 = 3` SLC streaming loads (respecting the $\ge 64\text{ B}$ sector coalescing rule!) in `mlx` and `ggml-metal` quantized GEMV/GEMM kernels, and back `mlx-lm`/`TensorFold` KV caches with `MTLHeapType::Placement` sparse buffers (eliminating `TensorFold`'s 6.5 GiB upfront KV reservation!).
   - *Expected Gain*: **+15%–30% M5/M6 quantized matmul/attention throughput** and **60%–85% lower idle/short-context KV RAM** vs static pre-allocation.

7. **`[Common]` Port Reversed-Tape ALU-Only Hash-Dithered Trellis (`QtipGaussian` + Per-Expert Bitwidths) to `llama.cpp`, `mlx`, and `vLLM`**:
   - *Mechanism*: Replace shared-memory codebook LUTs in `llama.cpp` `IQ2`/`IQ3` and `vLLM` AQLM/VPTQ kernels with `uzu`'s reversed LSB-first tape + multiplicative-hash Irwin-Hall polynomial reconstruction (`WEIGHT_BIAS = 54` unsigned output for integer Tensor Cores/dp4a/NAX) and allow per-expert heterogeneous `transition_bits` in MoE models.
   - *Expected Gain*: **1.4×–1.9× higher 2–3 bpw GEMM/GEMV throughput** (zero shared-memory bank conflicts) and superior Pareto perplexity per GiB on MoE models.

8. **`[Platform-Specific: mobile-npu-arm-cpu | vulkan-intel-xpu-webgpu]` Port `qcom.slang` Inline `SPV_QCOM_cooperative_matrix_conversion` & RDNA Wave32 Auto-Selection to `llama.cpp` (`ggml-vulkan`), `LiteRT-LM`, and `ExecuTorch`**:
   - *Mechanism*: Use `OpBitCastArrayQCOM` + `OpCompositeConstructCoopMatQCOM` over `Tiled64` weights with branch-free `select(...)` tail clamping on Snapdragon X Elite / 8 Elite Adreno GPUs, and auto-force `subgroupSize = 32` on RDNA Vulkan devices.
   - *Expected Gain*: **1.5×–2.5× faster Vulkan prefill/decode** on Qualcomm Adreno and **+15%–25%** on AMD RDNA iGPUs/dGPUs.

#### Direction B — Porting 10-Runtime Synthesis Breakthroughs BACK INTO `uzu`

9. **`[Common]` + `[Platform-Specific: apple-silicon-metal]` Port `mlx` TurboQuant 2-Bit/3-Bit Polar/Lloyd-Max Sub-Byte KV Compression onto `uzu`'s Online RHT Pipeline**:
   - *Gap in `uzu`*: `uzu`'s KV cache is currently fixed at 8-bit (`INT8` K / `UINT8` V = `1.03` bytes/elem with scale). Because `uzu` *already* computes online RHT on Q, K, and V in `AttentionPrepare`, the rotated coordinates follow an exact zero-mean Gaussian $\mathcal{N}(0, 1/d)$!
   - *Upgrade*: Pack 2-bit or 4-bit Lloyd-Max / uniform quantiles into `KVLayout::MxuTiled` for ultra-long `128K–1M` contexts and unpack to `int8`/`uchar` via 4-instruction bitwise shifts immediately before `igemm16x16x16`, cutting KV footprint by another **2×–4×** while keeping `uzu`'s NAX integer $PV$ pipeline intact!

10. **`[Common]` + `[Platform-Specific: apple-silicon-metal | vulkan-intel-xpu-webgpu]` Port `SGLang` RadixCache Prefix Reuse (Over Placement-Sparse Pages) & Dynamic Suffix Attention**:
    - *Gaps in `uzu`*: (1) `benchman` notes *"Nothing is cached between requests"*, and (2) `stream.rs:348` explicitly flags a `TODO`: `ATTENTION_SUFFIX_CAPACITY = 64` currently forces prefill batching at `<= 64` tokens/chunk (`prefill_token_chunks`) when suffix staging is active!
    - *Upgrade*: Decouple prefill suffix length from `ATTENTION_SUFFIX_CAPACITY = 64` (allowing `512–2048` token prefill batches to write directly into placement-sparse KV pages for **1.5×–2.2× faster dense/MoE prefill**), and retain physical `MTLHeapType::Placement` KV pages in an LRU `RadixCache` across multi-turn chat turns so shared system prompts/prefixes map instantaneously via virtual-to-physical `update_buffer_mappings` in **`O(num_pages)` with zero KV copy**!
