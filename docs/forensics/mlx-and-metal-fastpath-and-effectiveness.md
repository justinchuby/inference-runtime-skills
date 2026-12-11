# MLX (`mlx` + `mlx-lm` + `mlx-vlm`) & 14-Runtime Apple Silicon Metal Effectiveness Audit

**Pinned Primary Sources**:
- `ml-explore/mlx` @ `c22548bf973e` (`v0.31.1`), `ml-explore/mlx-lm` @ `3c5fda5c25b7`, `Neywa-Labs/mlx-vlm` @ `b62c1b58fcec`
- Cross-Engine Apple Silicon Peers: `ggml-org/llama.cpp` @ `4f70dda5` (`#34226`, `#33533`), `ashhart/TensorFold` @ `daa4094` / `bc3a21ed7`, `trymirai/uzu` @ `c359fa0`, `magnitudedev/magnitude` @ `d21dd16` / `bc9db91`, `Niko1221/Strata` @ `a370af7`, `vllm-project/vllm-metal` @ `7c93bc0`, `pytorch/executorch` @ `9dc0cc9` (`220c642`), `google-ai-edge/LiteRT-LM` @ `71edb0ef` (`39889f6f`), `sgl-project/sglang` @ `49ae377`

Companion synthesis & router: [`../cross-pollination/mlx-metal-moe-and-multimodal-synthesis.md`](../cross-pollination/mlx-metal-moe-and-multimodal-synthesis.md) · [`../diagrams/apple-silicon-mlx-metal-router.mmd`](../diagrams/apple-silicon-mlx-metal-router.mmd)

---

## 1. Master 41-Mechanism Effectiveness Ranking (`mlx` + `mlx-lm` + `mlx-vlm`, Tiers `S` / `A` / `B` / `Guard`)

| # | Tier | Mechanism | Repo & Exact `path:line` | Commit / PR | Measured Gain (`before -> after`) | Hardware & Workload | Active / Regime |
|---:|:---:|---|---|---|---|---|---|
| 1 | **S** | Sharded `MTLResidencySet` heap allocator (`<=32` sets, `5%` working-set target, dynamic-only) | `mlx`: [`resident.cpp:20-43`][residentcap], [`115-145`][residentplace], [`resident.h:77-88`][residentcount] | `#4211` / `#4883` | **56.3×** decode (`0.39 -> 21.96 tok/s`) | M3 Ultra 512 GB, >300 GB LLM | Default (`macOS >=15`); excludes `mmap` |
| 2 | **S** | Metal 4 NAX Steel GEMM + quantized `qmm_nax` / `gather_qmm_nax` (`16x16` coop tensor) | `mlx`: [`matmul.cpp:89-166`][naxgemm], [`quantized.cpp:810-960`][qnax] | `#2840`, `#2864` | **3.3–4.5×** prefill; **8.25–11.09×** NVFP4/MXFP4 `gather_qmm` | M5 / M5 Max (`g17`, `has_nax`) | Default on `g17+`, `macOS >=26.2`, `M>=32` |
| 3 | **S** | `qmv_mma` (`g13–g16`) & `qmv_nax` (`g17+`) small-batch quantized matvec-via-MMA | `mlx`: [`quantized.cpp:640-745`][qmvmma], [`2467`][qmvcall], [`quantized_nax.h:901`][qmvnax] | `#4787`, `#4712`, `#4781` | **2.89×** batch-8 (`70.0 -> 202.1 tok/s`; `2.47×` vs `qmv_wide`); **2.0–2.1×** FP4 B16 | M2 Pro (Gemma4-E4B B8); M5 Max (B16) | Default non-batched `M in [3..16]` (`min_rows=3/4/6`, `K%128==0`) |
| 4 | **S** | Multi-pass `sdpa_vector_2pass` (`N_BLOCKS=32`, `k_len>=1024`) + `gqa_factor` Q-in-register | `mlx`: [`scaled_dot_product_attention.cpp:240-335`][sdpa2pass], [`sdpa_vector.h:35-120`][sdpavec] | `#945` | **2.2–6.5×** long-KV decode; **+45%** at 64K KV | M1–M5, `qL<=4`, `kL>=1024`, GQA `4–8×` | Default (`qL<=4`, `(B*Hq)<32` on Ultra / `<8` base) |
| 5 | **S** | `sdpa_split` tiled FlashAttention (`BQ=32`, `BK=16/32`) + NAX SDPA (`BQ=64`) | `mlx`: [`scaled_dot_product_attention.cpp:74-239`][sdpasplit] | `#1248`, `#2875` | **2.20–6.5×** prefill vs unfused; **2–3×** NAX SDPA on M5 | M1–M5, `qL > 4` (`d in {64,80,128}` or `64/128` NAX) | Default when `do_flash` |
| 6 | **S** | MLA `L==1` weight-absorbed MQA decode (`embed_q` + `unembed_out`) vs `L>1` uncompressed SDPA | `mlx-lm`: [`deepseek_v3/model.py:165-238`][mla], [`deepseek_v2.py:168-242`][mlav2] | `mlx-lm` MLA | **2.57×** decode (`14 -> 36 tok/s`), **-71.3 GB** KV @ 128K (`576 vs 32,768` elem/tok) | M2/M3 Ultra, DeepSeek-V2/V3/R1 | Default `L==1` (pure decode; `L>1` Verify falls back!) |
| 7 | **S** | Persistent concurrent `MTLComputeCommandEncoder` + hazard-only `memoryBarrierWithResources` | `mlx`: [`device.cpp:413-469`][hazard], [`534-566`][fence], [`709-725`][encoder] | `#1509` | **+15–35%** small-model / MoE decode (collapses ~300 encoders/tok to 1–6 CBs) | M1–M5, `20–50` ops/CB | Default |
| 8 | **S** | VLM LRU `VisionFeatureCache` (content-hash post-projector feature reuse across turns) | `mlx-vlm`: [`vision_cache.py:19-76`][visioncache], [`dispatch.py:914-940`][visiondispatch] | `mlx-vlm` bench | **6.1×** E2E (`1.74s -> 0.28s`), **~0 ms** vision encode on Turn 2+ ([README][vlmcachebench]) | Apple Silicon, Qwen3.5-0.8B 1024px multi-turn | Opt-in (`VisionFeatureCache`) |
| 9 | **S** | Gemma 4 multi-token prediction (`gemma4_assistant` native MTP speculative drafter) | `mlx-vlm`: [`gemma4_assistant/README.md:93-108`][mtpbench], [`gemma4_assistant.py:176-246`][mtproute] | `mlx-vlm` MTP | **1.62–2.20×** decode (`1.82×` mean; `2.15×` E4B `78->168 tok/s`; `1.62×` 26B MoE) | M-Max, Gemma 4 E2B / E4B / 26B-A4B / 31B | Opt-in (`--draft-kind gemma4_assistant`) |
| 10 | **S** | `jaccl` Thunderbolt 5 RDMA (`ibverbs` UC QPs, dual-cable striping, 2-stage allreduce) | `mlx`: [`jaccl.cpp:580-760`][jaccl], `mlx-lm`: [`pipeline.py`][pp] | `#2808`, `#3094`, `#3900` | **`8.9 µs`** all-sum vs ~`250 µs` TCP; **1.8×** 64K TTFT; `15.74 -> 24.99 -> 36.73 tok/s` (2-PP -> 2-TP -> 4-TP on 816B-A42B) | 2–4× M3 Ultra / M4 Max TB5 mesh | Opt-in (`--backend jaccl`) |
| 11 | **A** | `qmm_int_nax` public MPP INT8 tensor GEMM (`matmul2d` `int8 x int8 -> int32`) | `mlx`: [`quantized.cpp:1130-1154`][qmmint], [`quantized_nax.h:596-830`][qmmintmsl] | `#3118` | **1.3–1.9×** quantized prefill over FP16 dequant+MMA | M5 (`g17+`) & A19 (`g18+`), `macOS >=26.2` | Default (`affine`, `4/6/8b`, `gs>=64`, `M>=32`, `K,N%64==0`, `2*tiles>=3*cores`) |
| 12 | **A** | `splitk_nax` intermediate-M quantized Split-K (`M < 32`, `split_k = 2..16`) | `mlx`: [`quantized.cpp:1098-1128`][splitknax], [`quantized_nax.h:470-594`][splitkmsl] | `#3012` | **1.25–1.8×** in `M = 17..31` / `M <= 16` non-`qmv_nax` shapes | M5 (`g17+`), `tiles < 3*cores`, `K>=1024` | Default |
| 13 | **A** | Sorted `gather_qmm_rhs` + narrow `BM=32, BN=64` Metal NAX MoE tiles (note: `#4853` `2.3–3.8×` was CUDA!) | `mlx`: [`quantized.cpp:962-1190`][gatherqmm], [`2710-2750`][gatherswitch]; `mlx-lm`: [`moe.py:194-262`][moesort] | `#4023`, `#4572` | **1.17–1.46×** sorted MoE prefill (`gather_qmm_rhs_nax_32_64_64`) | M1–M5, MoE prefill `R >= max(16, 4*E)` | Default when `indices.size >= 64` & `R // E >= 4` |
| 14 | **A** | Fused `GatedDeltaUpdate` Metal + NAX kernel (`S` in registers, `32`-step chunked prefill) | `mlx`: [`gated_delta_update.cpp:18-26`][gdnchunk], [`130-169`][gdndispatch], [`gated_delta_update_nax.h:135`][gdnmsl] | `#3450`, `#3812` | **3–6×** GDN step & prefill vs Python scan | M1–M5 (`NAX` on `g17` when `T>=32, dk%64==0`) | Default (`Qwen3-Next` / `Qwen3.5` / `Kimi-Linear`) |
| 15 | **A** | DSA `blocked_topk` + `sparse_mla_attend` (`TK=64` threadgroup gather) | `mlx-lm`: [`sparse_attention.py:465-579`][dsakernel], [`attention.py:241-283`][dsafused], [`deepseek_v32/layers.py:216`][dsacall] | `mlx-lm` DSA | Collapses $O(S^2)$ MLA to $O(S \cdot k_{\text{top}})$ (**3–8×** >32K KV) | M2/M3/M4 Max/Ultra, DeepSeek-V3.2 | Default on DeepSeek-V3.2 |
| 16 | **A** | Symbolic 1-step-ahead `mx.async_eval(next_y, next_logprobs)` pipelined decode loop | `mlx-lm`: [`generate.py:416-489`][async] | `mlx-lm` core | **+8–22%** decode tok/s (eliminates Python/Metal inter-token gap) | M1–M5, BS=1..8 decode | Default in `generate_step` & `BatchGenerator` |
| 17 | **A** | `prompt[:-1]` non-output logit peel before `o_proj`/`lm_head` in chunked prefill | `mlx-lm`: [`generate.py:420-445`][async] | `mlx-lm` core | Saves `(C-1)*d*V` FLOPs (**15–35%** TTFT on large-vocab 128K–256K models) | All Apple Silicon, `V >= 128K` | Default in `prefill_step_size` |
| 18 | **A** | Bidirectional `PromptTrie` exact/shorter/longer prefix reuse (`trim_prompt_cache`) | `mlx-lm`: [`cache.py:1554-1680`][trie], [`server.py:743-760`][think] | `mlx-lm` server | Near-zero TTFT on multi-turn edits, regeneration & `<think>` strip | M1–M5 (`is_trimmable()` KV/SWA layers) | Default in `mlx_lm.server` (`LRUPromptCache`) |
| 19 | **A** | Metal allocator `BufferCache` (`page-size + pow2` bins, zero `newBufferWithLength` steady-state) | `mlx`: [`buffer_cache.h:31-96`][bufcache], [`allocator.cpp:128-223`][alloccache] | `mlx` core | Eliminates `100–500 µs` XNU page-zeroing / `MTLBuffer` alloc per step | All Apple Silicon | Default |
| 20 | **A** | `mx.compile` JIT kernel fusion (broadcast/cast/stride-aware DAG codegen; `arity<=24`) | `mlx`: [`compiled.cpp:106-136`][jitel], [`257-453`][jit] | `mlx` core | **1.5–4×** on SwiGLU / GeGLU / GDN gating / RoPE wrappers (collapses 5–9 ops to 1) | All Apple Silicon | `@mx.compile` in `activations.py` / `sample_utils.py` |
| 21 | **A** | Fused `fast::rms_norm`, `fast::layer_norm`, `fast::rope` (`single` decode vs `general`) | `mlx`: [`normalization.cpp`][norm], [`rope.cpp:14-126`][ropecore] | `mlx` core | **2–5×** elementwise/norm BW reduction (`~120–180` fused launches/tok) | All Apple Silicon | Default |
| 22 | **A** | `QQLinear` shared-weight `W4` (`nvfp4`/`mxfp4`) training/prefill + dynamic activation quant | `mlx`: [`qqmm.cpp`][qqmm], `mlx-lm`: [`quantize.py`][qqlinear] | `#3310` | **1.6–2.4×** large-M prefill / LoRA forward vs FP16 | M5 (`NAX` FP4) & CUDA | Opt-in (`QQLinear`) |
| 23 | **A** | `get_qmv_batch_limit` per-arch (`g13..g18` + Ultra `'d'`) `qmv -> qmm` threshold tuning | `mlx`: [`quantized.cpp:89-147`][batchlimit] | `#2915`, `#4712` | **+15–40%** in `M = 6..32` by delaying high-overhead `qmm` launch on wide `g17` / Ultra | M1–M5 + Ultra (`g13d..g17d`) | Default |
| 24 | **B** | Pre-softmax $O(V)$ `min_p` (`max + log(min_p)`) + `argpartition` Top-K sampling | `mlx-lm`: [`sample_utils.py:162-208`][minp] | `mlx-lm` | **1.5–3×** sampler step on `V=152K–262K` (avoids full `argsort(V)`) | All Apple Silicon, `temp > 0` | Default when `min_p` or `top_k` active |
| 25 | **B** | `BatchGenerator` dynamic ragged batching (`left-padded` KV + per-slot `RotatingKVCache`) | `mlx-lm`: [`generate.py:920-1350`][batchgen], [`server.py:1133-1147`][skipread] | `mlx-lm` batch | **2–5×** aggregate multi-stream throughput (caveat: dense left-padding loses `3.02×` vs `vllm-metal` varlen!) | M1–M5 concurrent serving | Default in `BatchGenerator` / `server` |
| 26 | **B** | `RotatingKVCache` in-place ring overwrite (`idx = offset % max_size`) for SWA layers | `mlx-lm`: [`cache.py:420-560`][rotkv] | `mlx-lm` | Caps Gemma 3/4 & Mistral SWA KV at `O(W)` (`512–4096` tok) instead of `O(S)` | Hybrid SWA + Full models | Default on SWA layers |
| 27 | **B** | `QuantizedKVCache` (`4/8-bit`, `gs=64`) — **capacity win, unfused SDPA decode regression!** | `mlx-lm`: [`cache.py:210-315`][qkv], [`attention.py:48-64`][qkvsdpa] | `mlx-lm` | **2–4×** KV RAM reduction, **but -15% to -45% decode** at long KV (3 unfused ops: `quantized_matmul` QK -> `softmax` -> `quantized_matmul` PV!) | Long-context / RAM-constrained Macs | Opt-in (`--kv-bits 4/8`); **avoid when FP16 KV fits** |
| 28 | **B** | Speculative `draft_model` loop + `can_trim_prompt_cache` guard + asymmetric `N_t - N_d - 1` rewind | `mlx-lm`: [`generate.py:549-650`][trimgate] | `mlx-lm` | **1.4–2.1×** code/JSON decode on pure-KV models (**blocked on hybrid GDN/Mamba** due to `is_trimmable()==False`!) | Pure-KV models with small draft | Opt-in (`--draft-model`) |
| 29 | **B** | Metal Winograd / Implicit GEMM `conv2d` & `conv1d` (`channels_last` NHWC / NLC native) | `mlx`: [`conv.cpp:1420-1492`][conv] | `mlx` core | **1.8–3.5×** vision patch stem (`Conv2d`/`Conv3d`) & Whisper/Conformer `Conv1d` | All Apple Silicon VLM/Audio | Default (zero NCHW<->NHWC transpose) |
| 30 | **B** | VLM patchify-as-linear (`reshape + nn.Linear` without bias) replacing strided `Conv2d`/`Conv3d` | `mlx-vlm`: [`qwen3_vl/vision.py:65-91`][patch], [`gemma4/vision.py:276-329`][gempatch] | `mlx-vlm` | Routes patch stem directly into `Steel GEMM` / `qmm_nax` (**1.3–2.2×** patch embed) | Qwen2.5/3-VL, Gemma 4 Vision | Default in those models |
| 31 | **B** | Vectorized `3D-mRoPE` (`T/H/W` section split + `mx.fast.rope` where contiguous) | `mlx-vlm`: [`qwen3_vl/vision.py:30-46`][visionrope], [`language.py:287-485`][mrope], [`gemma4/vision.py:98-151`][gemrope] | `mlx-vlm` | Eliminates Python token loops on high-res images/video; note multi-axis cosine/sine still un-fused | Qwen2.5/3-VL, Gemma 4 | Default |
| 32 | **B** | Vision & Audio encoder dispatch through `mx.fast.scaled_dot_product_attention` | `mlx-vlm`: [`gemma4/vision.py:211-224`][gemsdpa], [`muse_spark/vision.py:121-156`][musesdpa], [`gemma4/audio.py:32-114`][gemaudio] | `mlx-vlm` | **2–4×** ViT/Conformer encoder speed & eliminates $O(N_{\text{patches}}^2)$ attention score tensor | All VLMs (`N_patches = 256..4096`, `mask=None` -> `sdpa_split`/`sdpa_nax`) | Default (except explicit float bias masks) |
| 33 | **B** | Batch-stacked homogeneous multi-image ViT forward (`mx.concatenate` / `mx.stack` across images) | `mlx-vlm`: [`muse_spark.py:51-130`][musestack], [`gemma4.py:112-175`][gemstack] | `mlx-vlm` | **1.3–1.9×** multi-image vision encode (saturates GPU SMs instead of per-image Python loop) | Multi-image / video frames | Default when resolutions/aspect bucket match |
| 34 | **B** | Gemma 4 Per-Layer Input (`embed_tokens_per_layer` / PLE) once-per-step compute & `[B,L,num_layers,D_ple]` slice | `mlx-vlm`: [`gemma4/language.py:386-399`][gempligate], [`441-491`][gempli], [`609-684`][gemplislice] | `mlx-vlm` | Computes `262K x (35*256)` PLE table once before layer loop (**caveat**: keeps ~4.5–9 GB table in wired Metal RAM; no SSD/mmap offload!) | Gemma 4 E2B / E4B | Default |
| 35 | **B** | Gemma 4 shared KV (`is_kv_shared_layer` reusing anchor layer's K/V cache tensor) | `mlx-vlm`: [`gemma4/language.py:295-345`][gempli] | `mlx-vlm` | Cuts KV footprint & KV-projection compute by **25–50%** on upper layers | Gemma 4 | Default |
| 36 | **B** | Audio Mel/Conformer chunked conv + subsampling (`4×` stride reduction before conformer attention) | `mlx-vlm`: [`muse_spark/audio.py:28-116`][museaudio], [`gemma4/audio.py:32-114`][gemaudio] | `mlx-vlm` | Shrinks audio sequence `16×` before $O(T^2)$ attention (`30s` audio -> `~188–750` tokens) | Gemma 4 Audio, Muse-Spark, Qwen2-Audio | Default |
| 37 | **Guard** | Zero-copy `mmap` safetensors exclusion from `MTLResidencySet` (`allocator.cpp:233-258`) | `mlx`: [`allocator.cpp:233-258`][nowrap], [`device.cpp:598-609`][attach] | `#4883` | Prevents **kernel wire panic / 50× swap stall** when `mmap` file backs weights near RAM cap | macOS UMA (`load(..., memory_map=True)`) | Mandatory safety guard |
| 38 | **Guard** | `MTLResourceHazardTrackingModeUntracked` on all `MLX` `MTLBuffer`s | `mlx`: [`allocator.cpp:14-18`][untracked] | `#1509` | Eliminates driver-side O(buffers) spinlocks per dispatch; relies on explicit `Encoder` read/write sets | All Apple Silicon | Mandatory invariant |
| 39 | **Guard** | Command-buffer auto-commit (`ops_per_cb=20..50`) + `max_mb_per_cb` backpressure (`fence.cpp`) | `mlx`: [`device.cpp:413-469`][hazard] | `mlx` core | Keeps GPU fed without hitting Metal's `500,000` resource-binding cliff or starving latency | All Apple Silicon | Default |
| 40 | **Guard** | Hybrid MoE CPU expert offload (`SwitchGLU` `cpu_experts` stream split in `mlx-vlm`) | `mlx-vlm`: [`switch_layers.py:473-494`][offload], [`640-690`][offloadsort] | `mlx-vlm` | **TRAP on Apple UMA (<=1.0×)**: CPU and GPU contend for the *same* LPDDR5X fabric (`0.99×` measured on M4 Pro; only useful on discrete PCIe GPUs!) | `mlx-vlm` MoE offload | Off by default (do **not** enable on Mac UMA!) |
| 41 | **Guard** | `<think>` / `<thought>` post-turn reasoning block stripping + `PromptTrie` checkpoint | `mlx-lm`: [`server.py:743-760`][think] | `mlx-lm` | Cuts multi-turn KV growth **2–6×** on DeepSeek-R1 / Qwen3 / Gemma 4 reasoning chats | Pure-KV reasoning models (`is_trimmable`) | Default when template strips thoughts |

---

## 2. Exact `mlx` Metal Dispatch Thresholds (`c22548bf9`)

### 2.1 `get_qmv_batch_limit(K, N, d)` (`mlx/backend/metal/quantized.cpp:89–147`)

Rows `M` below this limit use streamed quantized matvec (`qmv` / `qmv_quad` / `qmv_wide`), **except** non-batched shapes intercepted first by `use_qmv_mma` (`M in [min_rows..16]`). Above this limit, `mlx` transitions to `splitk_nax` (`M < 32` on NAX) or full `qmm` / `qmm_nax` / `qmm_int_nax`:

| Apple GPU Architecture (`gen` + tier) | `max(K, N) <= 2048` | `2048 < max(K, N) <= 4096` | `max(K, N) > 4096` | Notes |
|---|:---:|:---:|:---:|---|
| **Ultra (`tier == 'd'`, all `g13d..g17d`)** | `32` | `18` | `12` | Dual-die Ultra delays `qmm` launch at small `(K,N)` |
| **`g17+` (`M5` / `A19` / `M6`, non-Ultra)** | `33` | `25` | `13` | Wide NAX GPU stays on `qmv`/`qmv_nax` longer |
| **`g15–g16` (`M3` / `M4`, non-Ultra)** | `13` | `15` | `13` | Dynamic-Caching generation |
| **`g13–g14` (`M1` / `M2`, non-Ultra)** | `14` | `10` | `7` (`g13s`) / `6` | Fixed static register file |

### 2.2 `use_qmv_mma` / `qmv_nax` (`quantized.cpp:640–745, 2467`)
- **Hard upper bound**: Non-batched (`w.ndim == 2`) and **`M <= 16` across all generations** (never `8` or `32` — `8` and `32` are `sdpa_vector` GQA row caps!).
- **Minimum rows (`min_rows`)**:
  - `3`: `g13/g14` non-Ultra affine (`4/8-bit`)
  - `4`: Ultra (`'d'`), `g15+` affine, or NAX 4-bit affine
  - `6`: FP quant modes (`nvfp4`, `mxfp4`, `mxfp8`) or non-4-bit affine on NAX
- **Alignment & size gates**: `K % 128 == 0`, 8-element activation offset alignment, 16-byte weight alignment; non-NAX requires `N * K >= 2^21` (`g13/g14` affine), `2^20` (`g15+` affine), or `2^22` (FP), and Ultra on `g15+` or FP requires both `N >= 4096` and `K >= 4096`.

---

## 3. High-Impact Bottlenecks & Unimplemented Fast Paths in `MLX` Today

1. **MoE `[64, 4E)` Sort-Without-Grouped-GEMM Dead Zone (`mlx-lm` vs `mlx-core`)**:
   - `mlx-lm` sorts expert assignments whenever `R = B * L * k >= 64` ([`moe.py:203, 243`][moesort]), paying `argsort` + gather + unsort launches (`3×` per MoE layer).
   - Yet `SwitchGLU` expands `x` to `[:, None, :]` (`M = 1`), so `mlx-core` stays on vector `gather_qmv` until `R >= 16` **AND** `R // E >= 4` ([`quantized.cpp:2723–2729`][gatherswitch]).
   - On `E = 128..256` models (`Qwen3-30B-A3B`, `Qwen3.5-122B`, `DeepSeek-V3`), `R in [64, 512)` or `[64, 1024)` pays the full sort tax while **never entering `gather_qmm_rhs`**! And for `B = 1..8` decode (`R = 8..64`), `mlx-lm` launches 3 separate kernels (`gate_proj`, `up_proj`, `down_proj`) per layer instead of a single-launch fused `MoeMega` kernel (`uzu`).
2. **Unfused `QuantizedKVCache` SDPA (`attention.py:48–64`)**:
   - Enabling 4/8-bit KV in `mlx-lm` bypasses `mx.fast.scaled_dot_product_attention` completely and executes 3 separate kernels (`quantized_matmul` for $QK^\top$, `softmax`, `quantized_matmul` for $PV$), materializing the full `[B, H_q, qL, kL]` attention matrix in unified memory.
3. **Out-of-Core MoE & PLE on macOS UMA**:
   - Neither `mlx` nor `mlx-lm` implements `F_NOCACHE=1` + `F_RDAHEAD=0` `pread` expert/PLE streaming into fixed reusable `MTLBuffer` slots (`llama.cpp #34226` `5.07–7.43×`, `Strata` `2.37×`, `TensorFold` `+84.8%` FSR / `+38.7%` SSD PLE). Relying on `mmap` hits `QD=1` 16 KiB page faults (`~21×` slower than `QD >= 8` 1 MiB `pread`), and `mlx-vlm`'s CPU expert offload (`#40`) achieves `<= 1.0×` on shared-bus UMA.
4. **Default-Off Residency Keep-Alive (`resident.cpp:52`)**:
   - `MLX` ships a background residency refresh thread (`resident.cpp:52`) but defaults its interval to `0` (disabled). After seconds of display-on user think time between chat turns on models >50% of RAM, macOS `WindowServer` / Spotlight steals wired GPU pages, causing `1.95–2.61 s` page-in TTFT spikes (`TensorFold` `15×` fix) and `78.9%` decode-time stalls (`Magnitude #318`, fixed by `d21dd16` `100 ms` worker).
5. **Hybrid Recurrent Speculative Verification & Ragged Batching**:
   - `mlx-lm` disables speculative decoding whenever any layer has `is_trimmable() == False` (`GatedDeltaNet` / `Mamba2`), lacking read-only ancestor-masked tree verification (`TensorRT-Edge-LLM`, `uzu`, `llama.cpp rs_replay`).
   - `BatchGenerator` left-pads uneven requests into a dense tensor rather than packing varlen tokens + paged KV (`vLLM Metal` `3.02×` faster on 8 ragged requests).

---

## 4. Cross-Engine 14-Runtime Apple Silicon & Metal Effectiveness Matrix

| Runtime | Pinned Ref | Key Apple Silicon / Metal Mechanisms & Verified Speedups | Gaps vs `MLX` / Peers |
|---|---|---|---|
| **`ml-explore/mlx` + `mlx-lm` + `mlx-vlm`** | `c22548bf9`, `3c5fda5c25`, `b62c1b58fc` | `<=32` sharded `MTLResidencySet` (**56.3×**), NAX Steel/quant (**3.3–11.09×**), `qmv_mma`/`qmv_nax` (**2.89×**), `sdpa_2pass`/`sdpa_split` (**2.2–6.5×**), MLA `L==1` (**2.57×**), Gemma4 MTP (**1.62–2.20×**), VLM feature cache (**6.1×**), TB5 `jaccl` (**8.9 µs**) | `[64, 4E)` MoE sort trap; unfused quantized-KV SDPA; default-off residency keepalive; no `F_NOCACHE` `pread` MoE/PLE pool; padded batching |
| **`ggml-org/llama.cpp`** | `4f70dda5` (`#34226`, `#33533`) | `#34226` macOS `F_NOCACHE` `pread` + CLOCK MoE cache (**5.07×** M2 Pro, **7.43×** M4 Max decode; **5.25–12.50×** PP); `#33533` mixed-quant GPU coverage (**75.6×** PP `4.5->340 tok/s` by cutting `290->2` CPU splits) + isolated `512B` `F8_E4M3` TG LUT (`8fe6fb6`: **+30.8%** M2 Ultra, **+5.2%** M5 Max); default-on `5 ms` `requestResidency` (`3 min`) + 1B dummy blit; 64-node byte-range DAG reorder (`ggml-metal-common.cpp:384`) | No TB5 RDMA (`jaccl`); `MTL4Tensor` path requires `macOS 26` |
| **`ashhart/TensorFold`** | `daa4094`, `bc3a21ed7` | Default-on idle residency keepalive (**15×** post-idle TTFT `1.95–2.61s -> 0.13–0.15s` on M3 Ultra); M6 32 GiB FSR SSD streaming (**+84.8%** decode `3.29->6.08 tok/s`); `#1462` batched Darwin SSD PLE reader (**+38.7%** M5 Max decode `75.8->105.1 tok/s`, **3.2×** cold 2K TTFT); multimodal encode reuse (**-41%** vision, **10.4×** audio); proved M1 Ultra ANE+GPU MLP column-split loses (`-0.01%` decode, `-75%` TTFT @ 5.6K, FP16 flips greedy tokens) | Narrower model breadth than `mlx-lm`/`mlx-vlm` |
| **`trymirai/uzu`** | `c359fa0` | Build-time `.ll` AIR (`llvm.agx3.igemm16x16x16` + `_fp` fused `I32->F32`, M6 `8x16x16` `2×` issue); `BypassL1L2=3` (`Apple9/M3+`, `>=64B` sector & `>=320 KiB` rules); fused `RHT-INT8` KV + `log2(v_scale)` unsigned `UINT8` `igemm` $PV$ (fixes NAX 10-bit TF32 truncation bias!); single-launch persistent `MoeMega` (`batch<=32`); `MTL4ComputeCommandEncoder` `RangeSet<u64>`; `256 * 11/5` n-gram **token** ramp; **8×** phone ANE ViT (`61.8 vs 487.8 ms` A18 Pro) | Undocumented AIR intrinsics require OS/driver version pinning + MPP fallback |
| **`magnitudedev/magnitude`** | `d21dd16`, `bc9db91` | `d21dd16` **`100 ms` background `MTLResidencySet` keepalive worker** (`device.rs:180–210`, fixes `#318` `78.9%` display-on paused decode time on M5 Max 128 GiB); `#383` uncapped `recommendedMaxWorkingSetSize` wired ExpertBank (**+69.9%** decode `17.3->29.4 tok/s`); 64 MiB `s/B` arbiter (**22.7×** Turn-7 TTFT `#389`); `Mixed(1+K+F)` foresight | Rust `.seismic` AOT contract required per model family |
| **`Niko1221/Strata`** | `a370af7` | Fixed-slot `pread` MoE arena (**2.37×** decode `7.31->17.3 tok/s`, **3.5×** PP `35.8->125 tok/s` on M4 Pro 64 GB); measured software `E4M3` KV tradeoff on Metal (**-10% to -12%** M5 Max decode for `2×` KV capacity, `#6983`); `Cache Bridge` $A\cdot S\cdot B$ | Uses `q4_k`/`q8_0` KV rather than `uzu` `log2(v_scale)` NAX INT8 $PV$ |
| **`vllm-project/vllm-metal`** | `7c93bc0` | Packed varlen ragged attention + paged KV cache (**3.02×** faster `10.99s -> 3.64s` vs left-padded `mlx-lm` on 8 ragged Qwen3.6-35B-A3B requests) | Newer plugin ecosystem than standalone `mlx-lm` |
| **`pytorch/executorch`** | `9dc0cc9` (`220c642`) | `#26183` Metal INT4 `simdgroup` matmul (**+26.3% / +31.6%** decode on M2 Ultra); off-graph DFlash2 block diffusion (**2.61×** `50.8->132.4 tok/s` Qwen3-4B); `TQ4` Walsh-Hadamard 4-bit KV (**enables 64K** on RAM-capped edge, costs **-30.4%** @ 8K vs BF16); CoreML ANE delegate | Static AOT `.pte` export flow |
| **`google-ai-edge/LiteRT-LM`** | `71edb0ef` (`39889f6f`) | ARM64 `LDAXR/WFE` + `__sev()` Metal completion wait (`top_k_metal_sampler.mm:375–422`, avoids **15–25% decode loss** from E-core migration on iPhone 15 Pro `A17 Pro`) | Mobile/iOS focus rather than 128–512 GB Mac Studio MoE |
| **`sgl-project/sglang`** | `49ae377` | Experimental `mlx` / PyTorch `mps` backend integration (`srt/hardware_backend/`) inheriting RadixAttention scheduler | Production focus is CUDA/ROCm/Xeon (`kt-kernel`) |
| **`RustingStrata`, `Basalt`, `FlashInfer`, `TRT-Edge-LLM`** | Tip-of-`main` | Zero native Apple Metal backends (`CUDA`/`ROCm`/`Vulkan`/`CPU` only); contribute transferable algorithms (`PooledKv`, `DFlash2+DDTree`, $r=m/s<0.3$ Skip-Softmax) | N/A on Metal |

[naxgemm]: https://github.com/ml-explore/mlx/blob/c22548bf973e23634217f5d3c0be425e8ea2091a/mlx/backend/metal/matmul.cpp#L89-L166
[qnax]: https://github.com/ml-explore/mlx/blob/c22548bf973e23634217f5d3c0be425e8ea2091a/mlx/backend/metal/quantized.cpp#L810-L960
[qmvmma]: https://github.com/ml-explore/mlx/blob/c22548bf973e23634217f5d3c0be425e8ea2091a/mlx/backend/metal/quantized.cpp#L640-L745
[qmvcall]: https://github.com/ml-explore/mlx/blob/c22548bf973e23634217f5d3c0be425e8ea2091a/mlx/backend/metal/quantized.cpp#L2467
[qmvnax]: https://github.com/ml-explore/mlx/blob/c22548bf973e23634217f5d3c0be425e8ea2091a/mlx/backend/metal/kernels/quantized_nax.h#L901
[sdpa2pass]: https://github.com/ml-explore/mlx/blob/c22548bf973e23634217f5d3c0be425e8ea2091a/mlx/backend/metal/scaled_dot_product_attention.cpp#L240-L335
[sdpavec]: https://github.com/ml-explore/mlx/blob/c22548bf973e23634217f5d3c0be425e8ea2091a/mlx/backend/metal/kernels/sdpa_vector.h#L35-L120
[sdpasplit]: https://github.com/ml-explore/mlx/blob/c22548bf973e23634217f5d3c0be425e8ea2091a/mlx/backend/metal/scaled_dot_product_attention.cpp#L74-L239
[mla]: https://github.com/ml-explore/mlx-lm/blob/3c5fda5c25b7a0822fbd5db7d4b9223a6f9a18ca/mlx_lm/models/deepseek_v3/model.py#L165-L238
[mlav2]: https://github.com/ml-explore/mlx-lm/blob/3c5fda5c25b7a0822fbd5db7d4b9223a6f9a18ca/mlx_lm/models/deepseek_v2.py#L168-L242
[hazard]: https://github.com/ml-explore/mlx/blob/c22548bf973e23634217f5d3c0be425e8ea2091a/mlx/backend/metal/device.cpp#L413-L469
[jaccl]: https://github.com/ml-explore/mlx/blob/c22548bf973e23634217f5d3c0be425e8ea2091a/mlx/distributed/jaccl/jaccl.cpp#L580-L760
[pp]: https://github.com/ml-explore/mlx-lm/blob/3c5fda5c25b7a0822fbd5db7d4b9223a6f9a18ca/mlx_lm/models/pipeline.py#L1-L85
[qmmint]: https://github.com/ml-explore/mlx/blob/c22548bf973e23634217f5d3c0be425e8ea2091a/mlx/backend/metal/quantized.cpp#L1130-L1154
[qmmintmsl]: https://github.com/ml-explore/mlx/blob/c22548bf973e23634217f5d3c0be425e8ea2091a/mlx/backend/metal/kernels/quantized_nax.h#L596-L830
[splitknax]: https://github.com/ml-explore/mlx/blob/c22548bf973e23634217f5d3c0be425e8ea2091a/mlx/backend/metal/quantized.cpp#L1098-L1128
[splitkmsl]: https://github.com/ml-explore/mlx/blob/c22548bf973e23634217f5d3c0be425e8ea2091a/mlx/backend/metal/kernels/quantized_nax.h#L470-L594
[gatherqmm]: https://github.com/ml-explore/mlx/blob/c22548bf973e23634217f5d3c0be425e8ea2091a/mlx/backend/metal/quantized.cpp#L962-L1190
[gatherswitch]: https://github.com/ml-explore/mlx/blob/c22548bf973e23634217f5d3c0be425e8ea2091a/mlx/backend/metal/quantized.cpp#L2710-L2750
[moesort]: https://github.com/ml-explore/mlx-lm/blob/3c5fda5c25b7a0822fbd5db7d4b9223a6f9a18ca/mlx_lm/models/switch_layers.py#L194-L262
[norm]: https://github.com/ml-explore/mlx/blob/c22548bf973e23634217f5d3c0be425e8ea2091a/mlx/backend/metal/normalization.cpp#L1-L160
[qqmm]: https://github.com/ml-explore/mlx/blob/c22548bf973e23634217f5d3c0be425e8ea2091a/mlx/backend/metal/qqmm.cpp#L1-L140
[qqlinear]: https://github.com/ml-explore/mlx-lm/blob/3c5fda5c25b7a0822fbd5db7d4b9223a6f9a18ca/mlx_lm/quant/qqq.py#L1-L120
[batchlimit]: https://github.com/ml-explore/mlx/blob/c22548bf973e23634217f5d3c0be425e8ea2091a/mlx/backend/metal/quantized.cpp#L89-L147
[batchgen]: https://github.com/ml-explore/mlx-lm/blob/3c5fda5c25b7a0822fbd5db7d4b9223a6f9a18ca/mlx_lm/generate.py#L920-L1350
[rotkv]: https://github.com/ml-explore/mlx-lm/blob/3c5fda5c25b7a0822fbd5db7d4b9223a6f9a18ca/mlx_lm/models/cache.py#L420-L560
[qkv]: https://github.com/ml-explore/mlx-lm/blob/3c5fda5c25b7a0822fbd5db7d4b9223a6f9a18ca/mlx_lm/models/cache.py#L210-L315
[qkvsdpa]: https://github.com/ml-explore/mlx-lm/blob/3c5fda5c25b7a0822fbd5db7d4b9223a6f9a18ca/mlx_lm/models/base.py#L95-L135
[dsakernel]: https://github.com/ml-explore/mlx-lm/blob/3c5fda5c25b7a0822fbd5db7d4b9223a6f9a18ca/mlx_lm/kernels/sparse_attention.py#L465-L579
[dsafused]: https://github.com/ml-explore/mlx-lm/blob/3c5fda5c25b7a0822fbd5db7d4b9223a6f9a18ca/mlx_lm/layers/attention.py#L241-L283
[dsacall]: https://github.com/ml-explore/mlx-lm/blob/3c5fda5c25b7a0822fbd5db7d4b9223a6f9a18ca/mlx_lm/models/deepseek_v32/layers.py#L216-L269
[gdnchunk]: https://github.com/ml-explore/mlx/blob/c22548bf973e23634217f5d3c0be425e8ea2091a/mlx/backend/metal/gated_delta_update.cpp#L18-L26
[gdndispatch]: https://github.com/ml-explore/mlx/blob/c22548bf973e23634217f5d3c0be425e8ea2091a/mlx/backend/metal/gated_delta_update.cpp#L130-L169
[gdnmsl]: https://github.com/ml-explore/mlx/blob/c22548bf973e23634217f5d3c0be425e8ea2091a/mlx/backend/metal/kernels/gated_delta_update_nax.h#L135-L216
[trie]: https://github.com/ml-explore/mlx-lm/blob/3c5fda5c25b7a0822fbd5db7d4b9223a6f9a18ca/mlx_lm/models/cache.py#L1554-L1680
[think]: https://github.com/ml-explore/mlx-lm/blob/3c5fda5c25b7a0822fbd5db7d4b9223a6f9a18ca/mlx_lm/server.py#L743-L760
[trimgate]: https://github.com/ml-explore/mlx-lm/blob/3c5fda5c25b7a0822fbd5db7d4b9223a6f9a18ca/mlx_lm/generate.py#L549-L650
[residentcap]: https://github.com/ml-explore/mlx/blob/c22548bf973e23634217f5d3c0be425e8ea2091a/mlx/backend/metal/resident.cpp#L20-L43
[residentplace]: https://github.com/ml-explore/mlx/blob/c22548bf973e23634217f5d3c0be425e8ea2091a/mlx/backend/metal/resident.cpp#L115-L145
[residentcount]: https://github.com/ml-explore/mlx/blob/c22548bf973e23634217f5d3c0be425e8ea2091a/mlx/backend/metal/resident.h#L77-L88
[attach]: https://github.com/ml-explore/mlx/blob/c22548bf973e23634217f5d3c0be425e8ea2091a/mlx/backend/metal/device.cpp#L598-L609
[nowrap]: https://github.com/ml-explore/mlx/blob/c22548bf973e23634217f5d3c0be425e8ea2091a/mlx/backend/metal/allocator.cpp#L233-L258
[untracked]: https://github.com/ml-explore/mlx/blob/c22548bf973e23634217f5d3c0be425e8ea2091a/mlx/backend/metal/allocator.cpp#L14-L18
[fence]: https://github.com/ml-explore/mlx/blob/c22548bf973e23634217f5d3c0be425e8ea2091a/mlx/backend/metal/device.cpp#L534-L566
[encoder]: https://github.com/ml-explore/mlx/blob/c22548bf973e23634217f5d3c0be425e8ea2091a/mlx/backend/metal/device.cpp#L709-L725
[bufcache]: https://github.com/ml-explore/mlx/blob/c22548bf973e23634217f5d3c0be425e8ea2091a/mlx/backend/metal/allocator.cpp#L31-L96
[alloccache]: https://github.com/ml-explore/mlx/blob/c22548bf973e23634217f5d3c0be425e8ea2091a/mlx/backend/metal/allocator.cpp#L128-L223
[jitel]: https://github.com/ml-explore/mlx/blob/c22548bf973e23634217f5d3c0be425e8ea2091a/mlx/backend/metal/compiled.cpp#L106-L136
[jit]: https://github.com/ml-explore/mlx/blob/c22548bf973e23634217f5d3c0be425e8ea2091a/mlx/backend/metal/compiled.cpp#L257-L453
[ropecore]: https://github.com/ml-explore/mlx/blob/c22548bf973e23634217f5d3c0be425e8ea2091a/mlx/backend/metal/rope.cpp#L14-L126
[async]: https://github.com/ml-explore/mlx-lm/blob/3c5fda5c25b7a0822fbd5db7d4b9223a6f9a18ca/mlx_lm/generate.py#L416-L489
[skipread]: https://github.com/ml-explore/mlx-lm/blob/3c5fda5c25b7a0822fbd5db7d4b9223a6f9a18ca/mlx_lm/server.py#L1133-L1147
[minp]: https://github.com/ml-explore/mlx-lm/blob/3c5fda5c25b7a0822fbd5db7d4b9223a6f9a18ca/mlx_lm/sample_utils.py#L162-L208
[conv]: https://github.com/ml-explore/mlx/blob/c22548bf973e23634217f5d3c0be425e8ea2091a/mlx/backend/metal/conv.cpp#L1420-L1492
[patch]: https://github.com/Neywa-Labs/mlx-vlm/blob/b62c1b58fcec9f091ac49991f11f14b5bc6d8704/mlx_vlm/models/qwen3_vl/vision.py#L65-L91
[gempatch]: https://github.com/Neywa-Labs/mlx-vlm/blob/b62c1b58fcec9f091ac49991f11f14b5bc6d8704/mlx_vlm/models/gemma4/vision.py#L276-L329
[visionrope]: https://github.com/Neywa-Labs/mlx-vlm/blob/b62c1b58fcec9f091ac49991f11f14b5bc6d8704/mlx_vlm/models/qwen3_vl/vision.py#L30-L46
[mrope]: https://github.com/Neywa-Labs/mlx-vlm/blob/b62c1b58fcec9f091ac49991f11f14b5bc6d8704/mlx_vlm/models/qwen3_vl/language.py#L287-L485
[gemrope]: https://github.com/Neywa-Labs/mlx-vlm/blob/b62c1b58fcec9f091ac49991f11f14b5bc6d8704/mlx_vlm/models/gemma4/vision.py#L98-L151
[gemsdpa]: https://github.com/Neywa-Labs/mlx-vlm/blob/b62c1b58fcec9f091ac49991f11f14b5bc6d8704/mlx_vlm/models/gemma4/vision.py#L211-L224
[musesdpa]: https://github.com/Neywa-Labs/mlx-vlm/blob/b62c1b58fcec9f091ac49991f11f14b5bc6d8704/mlx_vlm/models/muse_spark/vision.py#L121-L156
[visioncache]: https://github.com/Neywa-Labs/mlx-vlm/blob/b62c1b58fcec9f091ac49991f11f14b5bc6d8704/mlx_vlm/vision_cache.py#L19-L76
[vlmcachebench]: https://github.com/Neywa-Labs/mlx-vlm/blob/b62c1b58fcec9f091ac49991f11f14b5bc6d8704/README.md#L1956-L1966
[visiondispatch]: https://github.com/Neywa-Labs/mlx-vlm/blob/b62c1b58fcec9f091ac49991f11f14b5bc6d8704/mlx_vlm/generate/dispatch.py#L914-L940
[musestack]: https://github.com/Neywa-Labs/mlx-vlm/blob/b62c1b58fcec9f091ac49991f11f14b5bc6d8704/mlx_vlm/models/muse_spark/muse_spark.py#L51-L130
[museaudio]: https://github.com/Neywa-Labs/mlx-vlm/blob/b62c1b58fcec9f091ac49991f11f14b5bc6d8704/mlx_vlm/models/muse_spark/audio.py#L28-L116
[gemaudio]: https://github.com/Neywa-Labs/mlx-vlm/blob/b62c1b58fcec9f091ac49991f11f14b5bc6d8704/mlx_vlm/models/gemma4/audio.py#L32-L114
[gemstack]: https://github.com/Neywa-Labs/mlx-vlm/blob/b62c1b58fcec9f091ac49991f11f14b5bc6d8704/mlx_vlm/models/gemma4/gemma4.py#L112-L175
[gempligate]: https://github.com/Neywa-Labs/mlx-vlm/blob/b62c1b58fcec9f091ac49991f11f14b5bc6d8704/mlx_vlm/models/gemma4/language.py#L386-L399
[gempli]: https://github.com/Neywa-Labs/mlx-vlm/blob/b62c1b58fcec9f091ac49991f11f14b5bc6d8704/mlx_vlm/models/gemma4/language.py#L441-L491
[gemplislice]: https://github.com/Neywa-Labs/mlx-vlm/blob/b62c1b58fcec9f091ac49991f11f14b5bc6d8704/mlx_vlm/models/gemma4/language.py#L609-L684
[mtpbench]: https://github.com/Neywa-Labs/mlx-vlm/blob/b62c1b58fcec9f091ac49991f11f14b5bc6d8704/mlx_vlm/speculative/drafters/gemma4_assistant/README.md#L93-L108
[mtproute]: https://github.com/Neywa-Labs/mlx-vlm/blob/b62c1b58fcec9f091ac49991f11f14b5bc6d8704/mlx_vlm/speculative/drafters/gemma4_assistant/gemma4_assistant.py#L176-L246
[offload]: https://github.com/Neywa-Labs/mlx-vlm/blob/b62c1b58fcec9f091ac49991f11f14b5bc6d8704/mlx_vlm/models/switch_layers.py#L473-L494
[offloadsort]: https://github.com/Neywa-Labs/mlx-vlm/blob/b62c1b58fcec9f091ac49991f11f14b5bc6d8704/mlx_vlm/models/switch_layers.py#L640-L690
