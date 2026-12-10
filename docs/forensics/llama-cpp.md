# Forensic Inference Optimization Analysis: `ggml-org/llama.cpp` & `ggml`

- **Repository**: `ggml-org/llama.cpp` (`origin/master` @ `39e0748777b8a47d1cf513f5f094fe7fc27f62df`, 13,180 commits analyzed through Dec 2026)
- **Scope**: Embedded `ggml/` tensor runtime & backends (`ggml-cpu`, `ggml-cuda`/HIP/MUSA, `ggml-metal`, `ggml-vulkan`, `ggml-sycl`, `ggml-hexagon`, `ggml-openvino`) + `src/` model/memory runtime + `common/` (`fit`, `speculative`) + `tools/server/` (`llama-server`)
- **Objective**: Extract hardware-grounded, commit-backed optimization mechanisms, invariants, quantitative wins, and production postmortems/reverts to seed `inference-runtime-skills`.

---

## Executive Architectural Thesis

Across 13,180 commits, `llama.cpp` evolved from a single-file CPU INT4 runner into a heterogeneous inference engine spanning x86 AVX-512/AMX, ARM NEON/SVE/SME, NVIDIA Tensor Cores (Turing through Blackwell `sm_120` & Rubin `sm_130`), AMD RDNA2–4/CDNA3, Apple Metal 3/4, Vulkan `coopmat1`/`coopmat2`, Intel SYCL/ESIMD/OpenVINO NPU, and Qualcomm Hexagon HVX/HMX. Six cross-cutting architectural laws govern nearly every major win in its commit history:

1. **Co-design block formats with activation preprocessing**: Weight blocks (`K-quants`, `IQ-quants`, `TQ1_0`, `NVFP4`, `MXFP4`) never exist in isolation—activations are quantized once into companion blocks (`q8_1`, `q8_K` with `bsums[16]`, `UE4M3`, `UE8M0`) so inner loops execute pure integer/microscaled SIMD/MMA instructions with zero-point math hoisted out of the dot product.
2. **Never trust vendor BLAS below large dense prefill**: Vendor GEMM (`cuBLAS`, `hipBLAS`, `oneMKL`) loses catastrophically for quantized weights, small batches (`B = 1..32` decode & speculative verify), and MoE (`n_experts >= 64`). Specialized 4-tier dispatch (`MMVQ` $\rightarrow$ `MMQ-few` $\rightarrow$ `MMQ` $\rightarrow$ vendor/native FP4/FP8 MMA) bridges every batch-size regime.
3. **Preserve static graph topology across steps**: Memory re-reservation, CUDA graph invalidation, and Metal/Vulkan command-buffer rebuilds destroy decode latency. Structural graph optimization (`graph_optimize`), bitmap `kv_rows` indirection, recurrent speculative replay (`rs_replay`), static multi-output GPU sampling, and in-graph `ClassLRU` MoE caching all eliminate host-driven graph shape mutations.
4. **Separate structural fusion from runtime efficiency gating**: Graph rewrites must only depend on static tensor shapes/types (`STRUCTURAL` phase) and record allocator liveness edges (`alloc_dep`), while batch-size-dependent profitability checks (`try_fuse`) happen at compute dispatch time.
5. **Respect unified-memory and cache-hierarchy physics**: `mmap` is zero-copy on Apple Silicon and fine on discrete GPUs, yet causes catastrophic $2\times$ RAM double-allocation on Linux/Windows unified-memory iGPUs (`Strix Halo`, Intel Arc iGPU) and page-fault serialization when MoE weights exceed RAM ($>1.2\times$ available RAM requires pipelined `O_DIRECT` / `FILE_FLAG_NO_BUFFERING`).
6. **Hardware capabilities vary by SKU, not just ISA**: Consumer GeForce GPUs halve FP32-accumulate Tensor Core throughput relative to workstation/datacenter SKUs (`NVML` brand gating); multi-core ARM CPUs share physical SME Streaming Mode Compute Units (`smidr_el1` thread capping); PCIe P2P latency beats NCCL only when small tensors use in-kernel cache-line arrival tokens and large tensors switch to pipelined DMA Copy Engines.

---

## 1. Quantization Formats & Dot-Product / GEMM Kernels

### 1.1 Block Quantization Co-Design (`ggml/src/ggml-quants.c`, `ggml-common.h`)

| Mechanism | Key Commits & Files | Hardware-Level Design & Quantitative Impact |
| :--- | :--- | :--- |
| **K-Quant Super-Blocks + `block_q8_K.bsums[16]` Zero-Point Hoisting** | `99009e72f` (`#1684`), `ggml-common.h`, `ggml-quants.c` | `QK_K = 256` weights share one FP16 super-block scale `d` and min `dmin`, while 8 or 16 sub-blocks store 6-bit local scales/mins bit-packed into `scales[12]`. During activation quantization (`quantize_row_q8_K`), the sum of every 16 `int8` activations is precomputed into `int16_t bsums[16]`. Consequently, asymmetric zero-point subtraction $\sum_i (d \cdot s_b \cdot q_i - d_{\min} \cdot m_b) x_i$ never expands weights in the inner loop: $\sum q_i x_i$ runs at full `dp4a`/`sdot`/`vpdpbusd` throughput and $d_{\min} \cdot m_b \cdot \text{bsums}[b]$ costs **1 scalar MAC per 16 elements**. |
| **Importance-Weighted Non-Linear & E8 Lattice Codebooks (`IQ1`–`IQ4`)** | `dd5ae0640` (`#4773` `IQ2_XXS`), `49662cbed` (`#4856` `IQ2_XS`), `326b418b5` (`#4861` `imatrix`), `e623f49d5` (`#4897`), `bd2d4e393` (`#5453` `IQ1_S`), `76f186df7` (`#31910`) | Replaces uniform grids with 8D E8-inspired codebooks (`iq2xxs_grid[256]` `uint64_t` 8-byte vectors + 7-bit parity-reconstructed signs = 2.06 bpw) and non-linear `kvalues_iq4nl[16]` (`vpshufb`/`vtbl` lookup). Calibration activations populate squared-norm importance weights $w_i = \mathbb{E}[x_i^2]$ (`imatrix`) to solve weighted least-squares scale + grid index search (`#31910` vectorized $2\times$ faster quantization). Commit `bd2d4e393` established **layer-selective mixed precision**: keeping `attn_v` and `attn_output` at `IQ2_XXS`/`IQ3_XXS` while quantizing remaining weights to `IQ1_S` adds **+0.04 bpw** while rescuing sub-2-bit perplexity (`1.56 bpw`). Commit `e623f49d5` widened `Q8_K` from `[-127, 127]` asymmetric truncation to symmetric rounding, improving both accuracy and SIMD speed. |
| **LUT-Free Base-3 Ternary Packing (`TQ1_0`, `TQ2_0`)** | `9bc6db28d` (`#8151`), `ggml-cpu/vec.cpp` | Packs 5 trits (`{-1, 0, +1}`) per byte ($3^5 = 243 \le 256$, `1.6875 bpw` in `TQ1_0`) or 4 trits/byte (`2.0625 bpw` in `TQ2_0`). Instead of cache-thrashing LUT gathers, unpacks trits in registers via fixed-point SIMD multiply-shift (`(b * 3) >> 8` cascade) + `epi8` subtract-1, outperforming `Q4_0` and `Q4_K` on x86 AVX2. |
| **Microscaling (`MXFP4`, `NVFP4`) & Native `F8_E4M3` + Scale Sidecars** | `5eae9cb1d` (`#19769`), `a38695013` (`#28898`), `9e9619d03` (`#28413`), `0ef27309b` (`#31427`) | `MXFP4` uses 32 E2M1 nibbles + power-of-2 `UE8M0` scale (`17B / 32 = 4.25 bpw`); `NVFP4` uses 64 E2M1 nibbles + four 16-element `UE4M3` micro-scales (`36B / 64 = 4.5 bpw`) plus an optional FP32 per-tensor/per-channel/per-expert companion scale passed as `MUL_MAT.src[2]` / `MUL_MAT_ID.src[3]`. On Blackwell `sm_120` (`#28898`), native `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64` executes `W4A4` directly; `F8_E4M3` (`#28413`) hits **2,781.5 t/s `pp8196`** and **37.56 t/s `tg256`** on RTX PRO 4500. |

### 1.2 CPU Load-Time Weight Repacking & Matrix Extensions (`ggml/src/ggml-cpu/`)

- **Transparent Load-Time Buffer Repacking (`0f1a39f34` `#5780`, `repack.cpp`)**: Eliminated legacy offline GGUF types (`Q4_0_4_4`, `Q4_0_4_8`, `Q4_0_8_8`) in favor of `ggml_backend_cpu_repack_buffer_type()`. At model load, standard `Q4_0`/`Q4_K`/`Q2_K`/`Q5_K`/`Q6_K`/`IQ4_NL`/`MXFP4` weights are transposed into `4x4`, `4x8` (AVX2/SVE256), or `8x8` (AVX-512/AMX) interleaved panels (`block_q4_0x8`) with unsigned nibbles XOR-biased by `0x8` into signed `int8` at repack time so inner loops omit runtime bias subtraction.
- **ARM KleidiAI & Physical SME SMCU Thread Capping (`f15bd6090` `#25478`, `45451c366` `#29219`, `dfeea5200` `#30808`, `kleidiai/kleidiai.cpp`)**:
  - Integrates Arm KleidiAI microkernels (`Q4_0`, `Q4_K`, `Q6_K`, `Q8_0`) across NEON `dotprod`, `i8mm` (`smmla`), SVE, and SME (`FMOPA` outer products).
  - **Critical Hardware Discovery (`#30808`)**: Multiple CPU cores frequently share a single physical SME **Streaming Mode Compute Unit (SMCU)**. Launching `n_threads` SME workers stalls cores on the shared matrix pipe and thrashes L2. `kleidiai.cpp` reads Linux `smidr_el1` (`SH == 2` private vs `SH == 3` shared SMCU) or macOS `sysctl("hw.perflevel0.cpusperl2")` (1 SMCU per L2 cluster on Apple M4/M5) to compute `sme_thread_cap`, restricting active SME threads to physical SMCUs while letting vector ops use all cores.
- **ARM SVE Bit-Split `Q5_K` Dot Product (`c053e54d6` `#31736`)**: Instead of unpacking the 5th high bit (`qh`) into nibbles via expensive byte shifts/masks, leaves the 4 low bits intact for `svdot` and runs `svusdot` directly on `qh & (1 << bit)` against `q8_K` activations into shifted `int32` accumulators—yielding **1.7–1.8$\times$ single-thread** and **1.5–1.6$\times$ multi-thread `tg128`** on AWS Graviton3.
- **x86 TinyBLAS Register-Blocked GEMV (`8cc91dc63` `#6414`, `llamafile/sgemm.cpp`)**: Replaced row-by-row `ggml_vec_dot` calls for `B = 1..8` with cache-resident $RM \times RN$ register-tiled outer-product microkernels (`maddubs_epi16` / `dpbusd_epi32` / FMA) plus P-core-only default thread counting on hybrid Intel CPUs—delivering **+40% `Q4_0`** and **2–5$\times$ `F16` prompt processing** (`13 -> 52 t/s` on i9-14900K).
- **Intel AMX Tile Kernels (`66199c9f0` `#20074`, `37a77fb05` `#24806`, `amx/mmq.cpp`)**: Repacks quantized blocks into VNNI `16x64` tiles for `_tile_dpbssd` (`TDPBSSD`). Commit `66199c9f0` replaced OpenMP barriers with `ggml` spin-barriers and flattened `n_batch * M` activation quantization across all threads, yielding **1.40–1.47$\times$ `pp512`** (`732 -> 1077 t/s`) on Xeon 8488C.
- **CPU L2-Tiled K/IQ GEMM (`d834d44e6` `#27851`, `tiled/tiled.cpp`)**: Unpacks complex bit-stuffed K/IQ weights (`Q2_K`..`Q6_K`, `IQ*`) once per `256x256` L2 panel into aligned `int8` + scales so the inner $M \times N \times K$ microkernel runs clean VNNI/SDOT without re-decoding weights per column (**3–6$\times$ large-batch GEMM**, gated off below `B < 32..64` where unpack amortizes poorly).

### 1.3 CUDA / HIP 4-Tier Matmul Dispatch (`ggml/src/ggml-cuda/`)

`ggml_cuda_mul_mat` avoids a binary GEMV-vs-cuBLAS cliff by maintaining **four specialized tiers**:

```
Batch B = 1..8          B = 2..24 (speculative/MoE)      B = 8..large               Dense FP16/BF16/FP8/FP4 or fallback
┌──────────────────┐    ┌──────────────────────────┐     ┌────────────────────┐     ┌──────────────────────────────────┐
│ Tier 1: MMVQ     │ -> │ Tier 2: MMQ-few          │ ->  │ Tier 3: MMQ        │ ->  │ Tier 4: MMF / cuBLAS / Native F4 │
│ Warp dp4a GEMV   │    │ 16-row MMA, 2-stage ring │     │ Full MMA + StreamK │     │ SKU-gated BF16/FP16 cuBLASLt     │
└──────────────────┘    └──────────────────────────┘     └────────────────────┘     └──────────────────────────────────┘
```

1. **Tier 1 — `MMVQ` (`mmvq.cu`, `B = 1..8`)**: Warp-cooperative `dp4a` (`__dp4a`) / RDNA `v_dot4_i32_i8` against quantized activations (`q8_1`). Software L1/L2 prefetch (`__builtin_assume` / PTX `prefetch.global.L1`) is **enabled exclusively on `GGML_CUDA_CC_GB10` (DGX Spark)** (`#26705`) where unified LPDDR5X latency benefits from software lookahead, and disabled on discrete GDDR6X/HBM GPUs where extra instructions hurt IPC.
2. **Tier 2 — `MMQ-few` (`mmq-few.cu`, `#32610`, `#33584`, `#32224`)**: Dedicated small-batch tensor-core kernel (`ncols = 2..24`, critical for speculative verification, MTP, and sparse MoE). Uses smaller 16-row weight tiles so narrow $N$ fills all SMs without `Stream-K` atomic fixups, a 2-stage `cp.async` ring buffer (3 stages **only** for `Q6_K` whose nibble+high-bit layout has higher ALU latency), and odd-16B (`+16B` / `+64B` for `Q8_0`) shared-memory row padding for bank-conflict-free `ldmatrix` / 128-bit loads.
3. **Tier 3 — `MMQ` (`mmq.cu`, `#19053`, `#26079`, `#32921`, `#33448`)**: Full `m16n8k32` `s8.s8.s32` MMA / CDNA MFMA / RDNA WMMA on `q8_1` activations without ever materializing FP16 weights in VRAM.
   - **Stream-K work decomposition (`#19053`)**: Eliminates tail-wave quantization when tile count is not a multiple of SM count.
   - **Column-outermost `JIWZ` tile traversal (`#32921`)**: Iterates $N$ columns in the outer loop so concurrent CTAs share quantized activation columns in L2.
   - **Architecture/Quant-Aware `MMVQ` $\leftrightarrow$ `MMQ` Crossover (`mmq_get_granularity_host`, `#26079`, `#33448`)**: Lowering the switch threshold on RTX 5090 (`#26079`) gave **+23–41% at `B = 8`**; lowering Vega20 (`gfx906`) crossover to `ne11 >= 4` (`#33448`) gave **+33.9–38.6% `pp8`** on Qwen3-30B-A3B.
4. **Tier 4 — `MMF` (`mmf.cu`) & SKU-Gated `cuBLAS` (`#18202`, `#18537`, `#30672`)**:
   - `should_use_mmq` (`common.cuh`) **prefers `MMQ` over dequant+cuBLAS on all NVIDIA Turing+ GPUs, AMD RDNA4 (`#18537`), and CDNA3**, and forces `MMQ` on MoE models with `n_experts >= 64` (`#18202`) where per-expert cuBLAS launch overhead collapses throughput.
   - **MoE Broadcast Quantize+Scatter Dedup (`5839ba352` `#25441`)**: When `src1_ncols == 1` (each token broadcast to `k = n_expert_used` routed experts), quantizes the activation vector **once in registers** and scatters `k` copies sorted by `(expert, slot)`—slashing quantization GPU time by **61% (`78.2 -> 30.4 ms`, +5–7% end-to-end PP)** on RTX 5090.

### 1.4 Metal 4, Vulkan, SYCL, Hexagon & OpenVINO Matmul Kernels

- **Apple Metal 3 & Metal 4 TensorOps (`ggml/src/ggml-metal/ggml-metal.metal`)**:
  - Dual path: `simdgroup_matrix` (`8x8`) vs Metal 4 `mpp::tensor_ops::matmul2d` (`32x32` / `64x32` hardware tensor tiles).
  - **256-Entry Threadgroup LUT for `F8_E4M3` (`81299b6a8` `#33533`)**: Apple GPUs lack native FP8 hardware decode. Preloading a 512-byte `half[256]` LUT into threadgroup memory (`256B` read per threadgroup) replaces ALU bit-twiddling during `matmul2d` staging—boosting Qwen3.8-27B on M4 Max from **`4.5 -> 340 t/s` PP (75$\times$)** and **`3 -> 25 t/s` TG**, reaching **97% of `Q8_0` TFLOPS** (`42.08 vs 43.32 TFLOPS`).
  - **Direct `BF16` `src1` Support (`e19616534` `#32677`)**: Eliminated intermediate `BF16 -> F32` cast buffers before quantized GEMV/GEMM, yielding **+22–25.5% `tg128`** on M5 Max/Ultra (`Qwen3.5-27B` `23.1 -> 28.2 t/s`).
  - **Metal 4 `dynamic_extent` K-Clamp (`6cf1a9fb4` `#27064`) & 64-bit Slice Offsets (`e6095c2bd` `#28748`)**: Clamped `tensor_inline` inner extent on unaligned K tiles and widened 32-bit `int` slice offsets that silently corrupted weights $>2\text{ GiB}$.
- **Vulkan Multi-Vendor Shader Tiers (`ggml/src/ggml-vulkan/`)**:
  - Four shader tiers: `KHR_cooperative_matrix` (`coopmat1`, including **`int8` `Q8_1` WMMA `#27952`**), `NV_cooperative_matrix2` (`coopmat2` + **Stream-K `#28528`**), subgroup `dp4a` (`KHR_shader_integer_dot_product`), and scalar/vec4 fallback.
  - **Intel Arc SIMD8 Subgroup Tile (`51f49dbdf` `#32706`)**: Added `16x16` subgroup matrix configs compiled at SIMD8 so K-quant shaders avoid register spills on Xe cores—**1.72$\times$ geometric mean speedup** across quantized matmuls.
  - **ARM Mali Valhall Row-Hoisted Dequant (`f948e04ac` `#33704`)**: Hoists scale decoding and shifts to per-row setup on `Mali-G720` (`SubgroupSize=16`), yielding **+17–22% TG**.
- **Intel SYCL / XMX / ESIMD (`ggml/src/ggml-sycl/`)**:
  - **Multi-Column ESIMD XMX DPAS (`196144830` `#29864`)**: Fills the small-batch gap (`B = 2..80`) between GEMV and reorder+oneDNN GEMM using explicit SIMD DPAS instructions.
  - **Device-Side MoE Scheduler (`40e90d3f7` `#30156`)**: Replaced host readback of expert IDs + per-expert host loops with GPU token-binning (`count/scan/scatter`)—cutting `gpt-oss-20b` inference time from **116 s to 67 s (1.73$\times$)**.
- **Qualcomm Hexagon NPU (`ggml/src/ggml-hexagon/`)**:
  - **VTCM-Resident Async DMA + HVX/HMX Ping-Pong (`a9c5a2c9d` `#24954`, `17b7273b2` `#33581`, `01a94b457` `#33831`)**: Double-buffers `32x32` weight tiles via hardware `dma_queue` into tightly-coupled VTCM SRAM while HVX vector threads dequantize (`IQ4_NL` LUT, `MXFP4`, `Q4_K`) into HMX matrix tiles (`W8A8` `Q8_0 x Q8_0` `#33831`, online FWHT-32 `#33347`).
- **Intel OpenVINO GPU / NPU (`ggml/src/ggml-openvino/`)**:
  - **Shared `NPUW_WEIGHTS_BANK` + Immediate `mmap` Page Reclamation (`4577932fa` `#32172`)**: Compiles a dual-head stateful NPU model sharing weights between prefill (`STATIC_SHAPE` chunks with `NPUW_FOLD=YES`) and decode (`NPUW_FOLD=NO` so weights aren't duplicated in folded form), then calls `madvise(MADV_DONTNEED)` / `VirtualUnlock` on consumed GGUF mmap pages immediately after OpenVINO import—cutting host RSS by **43% (`5,765 -> 3,314 MiB`)**.

---

## 2. FlashAttention & Hybrid / Recurrent Sequence Mixers

### 2.1 Multi-Backend FlashAttention Evolution

| Technique | Commits & Files | Mechanism & Quantitative Delta |
| :--- | :--- | :--- |
| **GQA Query-Head Folding into Tensor-Core `M` Tile** | `ggml-cuda/fattn-mma-f16.cuh`, Vulkan `b11253a1d` (`#33267`), HIP `7cb73802f` (`#32930`) | For GQA/MQA/MLA with ratio $g = H_Q / H_{KV}$ (`ncols2`), folds $g$ query heads sharing one KV head into the $M$ rows of a single $Q \cdot K^T$ MMA tile (`ncols = ncols1 * ncols2`). Turns $B = 1$ decode from memory-bound vector dot products into dense Tensor Core / `coopmat` GEMMs! Porting GQA folding to Vulkan `coopmat1` (`#33267`) cut 128-head MLA decode (`DK=576, DV=512`) on RTX 5090 from **`125.1 us -> 34.0 us` (3.68$\times$)** (`+15.0%` end-to-end `tg64@d4096` on GLM-4.7-Flash), and capped `split_k` to 1 wave when `HSV >= 512` (`+13.8%` at 16k KV) to eliminate split-K workspace reduction overhead. |
| **Asymmetric MLA (`576/512`) & Non-Power-of-2 Head Dim Tuning** | `fattn-mma-f16.cuh`, `d2a79e604` (`#29171`), `06be774b7` (`#30285`) | DeepSeek MLA (`DKQ = 576, DV = 512`) exceeds register budgets if $Q$ stays in registers. `fattn-mma-f16.cuh` specializes `DKQ == 576` with `Q_in_reg = false`, `nstages = 1`, `ncols1 = 16, ncols2 = 4..16` to avoid catastrophic VGPR spills. On SYCL (`#29171`), routing strided-V MLA (`nb2 > elem_size * head_dim_v`) to oneMKL SDPA instead of generic tiles yielded **2.99$\times$ `pp8192` (`432.8 -> 1,292.3 t/s`)**. Commit `06be774b7` (`#30285`) added native `head_dim = 40 -> 48` and `72 -> 80` smem-padded MMA configs instead of padding to `64`/`128`. |
| **Direct Integer `vec_dot` on Quantized KV Cache** | `ggml-cuda/fattn-vec.cuh`, `fattn-tile.cu` | In `flash_attn_ext_vec`, when K/V caches are quantized (`Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`), the kernel **reuses the `KQ` shared-memory tile as scratch** to quantize `Q` into `q8_1` once at block prologue, then executes integer `dp4a` (`vec_dot_KQ`) directly against quantized K-cache blocks—never dequantizing K to FP16! |
| **Online Softmax Extensions: Sinks, Logit Softcap, ALiBi & Xielu** | `fattn-common.cuh`, Vulkan `flash_attn_base.glsl` | Attention sinks (`src[4]`) fold into the final online-softmax normalizer after cross-warp/split-K rescaling: if $s_{\text{sink}} > m$, rescale accumulated $\tilde{O} \leftarrow \tilde{O} \cdot \exp(m - s_{\text{sink}})$ and $Z \leftarrow Z \cdot \exp(m - s_{\text{sink}}) + 1$ without touching K/V loops. Logit softcap (`logit_softcap * tanh(s / logit_softcap)`) and ALiBi slopes (`m_h`) fuse inline before `expf`. |
| **DeepSeek Sparse Attention (DSA) + `LIGHTNING_INDEXER` + CUDA PDL** | `00f5442cc` (`#24231`), `a8d1a8d22` (`#32960`), `a3f15b16c` (`#33682`), `841f72169` (`#33937`) | Dedicated `GGML_OP_LIGHTNING_INDEXER` computes $H_I$-head ReLU-weighted $Q_I \cdot K_I^T$ relevance scores (with online softmax top-K filtering); `fattn.cu` then compacts non-`-inf` KV column indices via warp `__ballot_sync` + `__popc` prefix scan and launches compact-index FA (`n_kv_max <= n_kv / 4` profitability gate) using **CUDA Programmatic Dependent Launch (`cudaLaunchAttributeProgrammaticStreamSerialization`, `ggml_cuda_pdl_lc` / `pdl_sync`)** so FA CTAs warm up concurrently while compaction finishes writing global memory! |

### 2.2 Hybrid & Recurrent Sequence Mixers (`Gated Delta Net`, `Mamba2/SSD`, `ShortConv`, `ISWA`)

- **Double-BF16 Residual Tensor-Core MMA for Gated Delta Net (`ggml-cuda/gated-delta-net-mma.cu`, `#20340`, `#33868`)**:
  - Recurrent linear-attention state updates $S_t = g_t S_{t-1} + \beta_t (v_t - S_{t-1} k_t) k_t^T$ (Qwen3.5/3.8/4, Kimi-KDA) diverge numerically if computed in pure BF16/FP16, yet scalar FP32 CUDA cores bottleneck prefill.
  - **Hardware Trick**: `gated-delta-net-mma.cu` splits FP32 chunk operands (`q, k, p, inv, delta`) into high + residual BF16 pairs:
    $$x_{\text{hi}} = \text{bf16}(x), \qquad x_{\text{lo}} = \text{bf16}(x - \text{fp32}(x_{\text{hi}}))$$
    and executes **three `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` instructions** ($a_{\text{hi}} b_{\text{hi}} + a_{\text{hi}} b_{\text{lo}} + a_{\text{lo}} b_{\text{hi}}$) accumulating into warp-resident FP32 state registers (`s_frag`), achieving ~22 bits of effective mantissa precision at Tensor Core throughput! Commit `eb9ac7fc6` (`#33868`) further fused causal `SSM_CONV` + SiLU + L2-norm + gate prep into the GDN prologue. On Metal, `simdgroup` register-resident state (`029c9b408` `#20340`) yielded **+25% `tg128`**; on Vulkan, `coopmat2` `SSM_SCAN` (`6e227922c` `#32916`) accelerated Mamba2/Nemotron-H state updates.
- **Recurrent Speculative Replay (`rs_replay`) vs Snapshot Rollback (`d35dc4d9e` `#31669`, `7b74cb92d` `#30139`, `040ce199a` `#31660`, `src/llama-memory-recurrent.cpp`)**:
  - Unlike KV caches (where rejecting $k$ draft tokens simply rewinds the position pointer), recurrent SSM/GDN/ShortConv states mutate in-place on every token. Cloning `(1 + n_rs_seq)` full state tensors per speculative step consumed **multiple GiBs of VRAM** on Qwen3.5/4 and Kimi-K3, and dynamic rollback branches changed graph node counts—crashing `GGML_SCHED_NO_REALLOC` on Metal/Vulkan!
  - **Architectural Solution**: `llama_memory_recurrent` keeps **one committed base state per sequence** plus a tiny `n_pend`-step ring buffer of compact step inputs (`k, v, gate, beta` or conv tokens). During speculative verification of $D$ draft tokens, `GATED_DELTA_NET` / `SSM_SCAN` first replays the `n_pend` previously accepted steps from the prior verify pass to advance the base state in-kernel, then evaluates the $D$ new draft tokens into ephemeral output without overwriting the base state! Zero state-clone VRAM, constant static graph topology.
- **Interleaved Sliding-Window Attention Dual Cache (`src/llama-memory-hybrid-iswa.cpp`, `llama-kv-cache-iswa.cpp`)**:
  - Models mixing full attention, SWA, and recurrent mixers (Gemma-3/4, Qwen3.5, LFM2/3) instantiate `llama_kv_cache_iswa` with two independent physical `llama_kv_cache` pools: `kv_base` sized to `n_ctx` for full layers, and `kv_swa` sized to `GGML_PAD(min(kv_size, n_swa * n_seq_max + n_ubatch), 256)` so 5:1 SWA layers consume bounded ring-buffer VRAM regardless of context length.

---

## 3. Graph Optimization, Op Fusion, Backend Scheduling & Multi-GPU Execution

### 3.1 Two-Phase Graph Fusion & Allocator Liveness Invariants

`ggml` splits operator fusion into two strictly separated phases (`ggml-backend.h`, `ggml-alloc.c`, `ggml-cuda/fusion.cu`):

1. **Phase A — `graph_optimize` (`STRUCTURAL`, pre-allocation, `57291f264` `#27301`, `ea7229481` `#31898`, `84f86b25b` `#29986`)**:
   - Inspects **only batch-size-independent structural properties** (op sequence, stride contiguity, dtypes, fan-out `use_count`). Crucially (`#29986`), it **never** branches on runtime batch size `ne[1]`—preserving identical graph topology across variable `ubatch` sizes so `ggml_backend_sched` never triggers runtime memory re-reservation or host synchronization!
   - **Allocator Liveness Hazard (`add_alloc_dep` & `add_scratch`, `#27301`, `#30795`, `#28164`)**: `ggml-alloc` computes buffer lifetimes on the *unfused* graph. In a chain $A \rightarrow B \rightarrow C$, unfused liveness says $A$'s buffer dies after $B$ and can be reused as $C$'s output! When $B+C$ fuse into a single kernel reading $A$ and writing $C$, `C` aliases `A` mid-kernel—a silent catastrophic race (`#30795` hit this in `moe_reduce`). `graph_optimize` registers explicit `alloc_dep(early_input, fused_sink)` edges extending input lifetime to the fused sink, and `add_scratch` buffers when eliminating intermediate nodes.
2. **Phase B — Runtime `try_fuse` (inside `graph_compute`)**:
   - Evaluates batch-dependent profitability heuristics (e.g., `MMQ` tile occupancy efficiency $\ge 90\%$ `#26972`, `MMVQ` vs `MMQ-few` dispatch) and advances the node index `i += num_ops - 1`, transparently captured inside CUDA Graphs / Vulkan command buffers.
3. **Regression Guard (`tests/test-fusion.cpp`)**: Validates exact per-device fused-kernel launch counts against `tests/fusion/*.csv` baselines alongside numerical NMSE against unfused reference graphs.

#### High-Impact Fusions in Production
- **`RMS_NORM + MUL [+ ADD / SCALE]` (`#28024`, `#29393`)**: Single-pass vector4 load + shared-memory warp variance reduction + weight multiply + residual add (**+4.2–4.8%** end-to-end).
- **`RMS_NORM + MUL + ROPE + VIEW + SET_ROWS` (`#26767`, `#34163`)**: Per-head QK-norm + RoPE rotation + KV-cache scatter in one kernel launch (with `#34163` guarding against external consumers of intermediate tensors).
- **Fused Gate+Up (+ Shared Expert) `MUL_MAT[_ID] + GLU` (`#26779`, `#31898`)**: Concatenates contiguous `ffn_gate` + `ffn_up` (and shared expert projections up to 6 ops) into a single `MMVQ`/`MMQ-few`/`MMQ` launch with epilogue SwiGLU/GEGLU/ReGLU, sharing activation `q8_1` quantization and doubling column tile utilization (**+10–12.4% at `B = 2..8`**).
- **`GGML_OP_TOPK_MOE` (`774454206` `#25267`, `#31615`)**: Fused router `softmax/sigmoid + bias + group_topk + scatter + norm + scale`—eliminating **~330 tiny graph nodes per decode step** on 48-layer MoE models.
- **Manifold-Constrained Hyper-Connections (`DSV4_HC_COMB/PRE/POST`, `e1717b846` `#26578`)**: DeepSeek-V4's Sinkhorn routing chain (`24x` tiny `[4,4]` matmuls/norms per layer) consumed **32% of total decode op time (`8.9 ms/tok`)** due to kernel launch overhead on Strix Halo before single-kernel fusion!
- **Early Last-Layer Output Cropping (`ca5b74a2b` `#33734`, `02165c6c0` `#33557`)**: Slices non-output prompt tokens **before** the final layer's `attn_o_proj` and FFN `gate/up/down` (instead of right before `lm_head`), skipping $O(L_{\text{prompt}})$ final-layer FFN compute during prefill.

### 3.2 Intra-GPU Multi-Stream Concurrency & Chunked CUDA Graphs

- **Fork/Join Stream Interleaving (`ggml-cuda.cu:3820`, `graph.cuh`, `#16991`, `#28198`)**:
  - Detects independent fan-out branches (e.g., separate `Q, K, V` projections or parallel attention + shared-expert branches) and dispatches up to `GGML_CUDA_MAX_STREAMS = 8` concurrent streams synchronized via `cudaEventRecord` / `cudaStreamWaitEvent` (which are legally capturable inside a single CUDA Graph!).
  - **Subtle Allocator Coupling**: During `reserve`, branch nodes are **interleaved** (`Q_op0, K_op0, V_op0, ...`) so `ggml-alloc`'s linear liveness analysis sees all branches simultaneously live and assigns disjoint VRAM addresses; before `graph_compute`, `original_order` is restored so per-branch contiguous op fusion (`RMS_NORM + MUL`) still triggers!
- **CUDA Graph Stability, LRU Caching & 512-Node Chunking (`ggml-cuda.cu:3130-3550`)**:
  - **2-Call Stability Gate (`a0c91e8f9` `#19754`)**: Tracks `ggml_cuda_graph_node_properties` (`op, ne, nb, data_ptr, op_params`). Only begins CUDA Graph capture after **2 consecutive evaluations with identical properties**—preventing wasted graph instantiation on one-shot prefill shapes while automatically re-enabling graphs on steady-state decode. Maintains an LRU cache of graph instances (`#21611`, `#30662`) across speculative batch sizes.
  - **512-Node Chunked CUDA Graphs (`280141e6d` `#30804`)**: Capturing a 3,000+ node deep MoE/hybrid graph as one monolithic `cudaGraphExec_t` stalls the GPU while the CUDA driver validates/enqueues the entire graph on the host. `ggml_cuda_graph_evaluate_and_capture` cuts the graph every `GGML_CUDA_GRAPH_CHUNK_SIZE = 512` nodes (outside active concurrent fork/join regions and never splitting fused tuples), pipelining GPU execution of Chunk 0 with host enqueue of Chunk 1!
  - **Hopper/Blackwell Cluster-Dimension Re-Instantiation (`2e325dcd5` `#31284`)**: Works around a CUDA 12.9 driver bug on `sm_90` (H100) where `cudaGraphExecUpdate` fails when cuBLAS changes `cudaLaunchAttributeClusterDimension` on a kernel node—detecting cluster-dim changes via `cudaGraphKernelNodeGetAttribute` and cleanly re-instantiating that chunk.
  - **Eliminating Graph-Breaking Host Syncs**: Pre-allocated static cuBLAS workspace (`#26574`), replaced non-capturable CUB `DeviceSegmentedSort` with `DeviceSegmentedRadixSort` (`#21718`), and made `MUL_MAT_ID` stream sync conditional on cross-device buffers (`#26802`).

### 3.3 Multi-GPU Split Modes & NCCL-Free Custom AllReduce

`llama.cpp` supports three multi-GPU paradigms (`ggml-backend-meta.cpp`, `llama-model.cpp`):
1. **`-sm layer` (Pipeline Split)**: Contiguous layer ranges per GPU. Lowest communication volume ($1$ activation transfer per device boundary); optimal for high-concurrency multi-slot throughput when weights exceed single GPU VRAM.
2. **`-sm row` (Legacy Row Split)**: Splits matrices across GPUs and gathers outputs onto `main_gpu` for elementwise/norm ops.
3. **`-sm tensor` (True Tensor Parallelism via `ggml-backend-meta`)**: Shards QKV/O heads, MLA projections, gated FFN, and MoE experts across devices with replicated norms/routers and `ALL_REDUCE_SUM` synchronization (`2` AllReduces per layer—reduced to `2` even with shared experts via **Shared-Expert Delayed AllReduce** `#26490`, summing routed + shared outputs locally before reducing!).

- **CUDA Custom PCIe AllReduce Beats NCCL (`f3c3e0e9a` `#22299`, `ggml-cuda/allreduce.cu`)**:
  - Outperforms NCCL across PCIe topologies (even without P2P BAR access, e.g., dual RTX 5090 on Threadripper: **+1.8% to +15.6% overall, +13.5–17.5% at `ub = 64..256`**) via a **size-switched two-tier protocol**:
    - **Small Tensors (Decode Latency Path)**: An 8-CTA persistent kernel converts FP32 partials to `T_wire = BF16`, writes to per-rank pinned host staging buffers, publishes a **64-byte cache-line-aligned monotonic step token** (`st.release.sys.global.u32`), polls peer tokens (`ld.acquire.sys.global.u32` with `__nanosleep(100)` backoff), and sums all ranks. **Determinism Invariant**: Each rank also rounds its *own* local partial through `T_wire` before summing so every rank produces **bit-identical** FP32 outputs (preventing router divergence in subsequent MoE layers!).
    - **Large Tensors (Prefill Bandwidth Path)**: Switches to a **4-chunk pipelined Copy-Engine (`cudaMemcpyAsync` D2H + H2D) ring** with lightweight reduction kernels so PCIe transfers run on dedicated DMA engines without occupying compute SMs.
- **Vulkan & SYCL Tensor Parallelism (`dcbb09167` `#25051`, `43a775a69` `#34027`, `bd561784e` `#24152`)**:
  - Keeping Vulkan command buffers open across TP subgraphs and replacing OS `SYNC_FD` semaphore wakeups (~35 $\mu$s sleep latency) with a **200 $\mu$s bounded host spin** before blocking boosted dual-RTX 4090 Vulkan TP from **`32.2 -> 49.7 t/s` (+54%)** (`#34027`). On Intel Arc SYCL (`#24152`), TP delivered **+78.6% `tg128`** over layer split.

---

## 4. KV Cache, Offload Memory Hierarchy, Speculative Decoding & `llama-server`

### 4.1 Unified KV Cache: Hadamard Outlier Rotation, `kv_rows` Bitmaps & Shared SWA

- **Online Walsh-Hadamard KV Cache Rotation (`744c0c731` `#21038`, `a817a22bc` `#22631`, `567b7ab15` `#31073`, `src/llama-kv-cache.cpp`)**:
  - Extreme channel outliers in $K$ (post-RoPE) and $V$ degrade 4-bit/FP8 KV cache quantization (`Q4_0`, `F8_E4M3` `#28392`).
  - `llama_kv_cache` applies an orthonormal Fast Walsh-Hadamard Transform ($H \in \{\pm 1/\sqrt{d}\}^{d \times d}$, $H^T H = I$) to $Q$ and $K$ (full head dim when power-of-2) and block-diagonal `64x64` Hadamard blocks to $V$ (inverting via $V_{\text{out}} \cdot H$ after attention). Because $H$ is orthogonal, $Q H (K H)^T = Q K^T$ exactly prior to quantization while dispersing channel spikes into Gaussian-like coordinates! Commit `#31073` moved precomputed Hadamard matrices for non-FWHT backends into device weight buffers to eliminate H2D uploads, and Hexagon added fused online FWHT-32 (`#33347`).
- **Transposed Bitmap `kv_rows` Indirection — Zero Physical Defragmentation (`1b6935b22` `#29510`)**:
  - Unified multi-sequence KV caches suffer fragmentation as variable-length slots finish or slide out of SWA windows. Instead of copying physical KV rows (`defrag`), `llama_kv_cache` maintains cache-friendly **transposed per-sequence bitmaps** (`uint64_t` bitsets) and emits a compact `kv_rows` index list consumed directly by `flash_attn_ext_rows`—completely skipping masked-out SWA and other-sequence cells!
- **Multi-Sequence Shared-Prefix SWA Reclamation (`ce94c097b` `#32309`)**:
  - Previously, KV cells shared across sequences via `seq_cp` (e.g., shared system prompt across 8 server slots) could not be reclaimed by SWA until `seq.size() == 1`, exhausting SWA ring buffers under continuous batching. Commit `#32309` tracks max position per sharing sequence and recycles shared SWA cells as soon as **all** referencing sequences have advanced past `n_swa`.
- **In-Place RoPE Context Shifting (`seq_add` / `seq_div`)**: Applies incremental RoPE delta rotation $\Delta\theta$ directly to cached $K$ vectors in-place when shifting infinite-generation contexts without re-evaluating prompt tokens.

### 4.2 Host-Offloaded MoE: In-Graph `ClassLRU` Expert Cache + Pipelined Direct I/O (`src/llama-moe-cache.cpp`)

For large MoE models (`DeepSeek-V3/R1`, `Qwen3-235B`, `Kimi-K2/K3`, `GPT-OSS-120B`) with experts kept in host RAM (`-cmoe`) or SSD:
- **`ClassLRU` (8-Class LRFU / Multi-Queue, `9d743ee61` `#31233`)**: Ranks experts by Combined Recency & Frequency $\text{CRF}(t) = \sum_{i} 2^{-(t - t_i)/H}$ ($H = 128$ tokens) bucketed into 8 logarithmic LRU lists using precomputed `float` threshold tables so IEEE-754 CPU and CUDA `fma` arithmetic match **bit-for-bit**.
- **Zero-Roundtrip In-Graph Device Lookup & Upload (`ade310008` `#33963`)**: For `B <= 8` with pinned host experts (`-lm none`, `-lm mlock`, `-lm dio`), CUDA custom internal ops perform the `ClassLRU` hash lookup, eviction, and PCIe DMA expert copy **entirely on the GPU inside the captured graph**—eliminating host-GPU synchronization per MoE layer!
- **Hybrid CPU-Share Miss Execution (`--moe-cache-cpu-share F`, `#30966`, `#31888`)**: Once the VRAM expert cache is warm, routes fraction $F$ of cache-miss experts to CPU worker threads while the GPU concurrently evaluates cached hits and DMA-uploads the remaining $1 - F$ misses (with `scripts/moe-cache-tune.py` fitting machine PCIe vs DDR5 speeds from 6 calibration runs).
- **8-Thread Pipelined Direct I/O for Out-of-Core Models (`2ed8d0971` `#33698`)**: When unpinned mmap'd experts exceed **$1.2\times$ available RAM/cgroup limit**, OS `mmap` page faults serialize on the kernel inode page-cache lock. `llama-moe-cache` automatically switches to 8-thread `O_DIRECT` (Linux) / overlapped `FILE_FLAG_NO_BUFFERING` (Windows) / `F_NOCACHE` (iOS) into a 64 MiB pinned staging ring buffer, overlapping NVMe reads with PCIe H2D uploads!

### 4.3 `--load-mode auto`, Unified-Memory iGPUs, `fit-params` & NUMA

- **`--load-mode auto` Avoids Unified-Memory iGPU Double Allocation (`652a7cf31` `#26081`, `llama-mmap.cpp`)**:
  - On Apple Metal, `MTLBuffer(bytesNoCopy:)` maps `mmap` pages directly with zero copy. On **Linux/Windows integrated GPUs** (AMD Strix Halo ROCm/Vulkan, Intel Arc iGPU), GPU drivers allocate separate GTT/USM pages and copy weights out of the `mmap` view—leaving a second copy pinned in the OS page cache and cutting usable unified RAM in half! `--load-mode auto` detects non-Metal `IGPU` devices and switches from `mmap` to direct file streaming (`LLAMA_LOAD_MODE_NONE` / `DIO`).
- **Zero-Bounce Direct I/O Model Loading (`9b2f5ce77` `#29749`, `863a84a8b` `#31321`)**: Reuses tensor staging buffers across layers and reads aligned GGUF blocks straight into destination host buffers without an extra `memcpy`.
- **Dry-Run `fit-params` Sub-Layer Solver (`common/fit.cpp`)**:
  - Instantiates `llama_model` + `llama_context` with `no_alloc = true, load_mode = LLAMA_LOAD_MODE_NONE` (co-measuring any draft/MTP `extra` model) to obtain exact per-device `model + context + compute` byte breakdowns in milliseconds.
  - First interpolates `n_ctx` down to `align = 256 * n_streams` if free VRAM is close; otherwise fills devices back-to-front using **sub-layer fractional regex `tensor_buft_overrides`** (`LAYER_FRACTION_MOE` keeps attention + shared FFN in VRAM while spilling `blk\.N\.ffn_.*_exps` to CPU, followed by `GATE`, `UP`, `ATTN`).
- **NUMA & Threadpool Discipline (`ggml-cpu.c:2335`, `3e7344670` `#27337`)**: Supports `DISTRIBUTE`, `ISOLATE`, and `NUMACTL` CPU affinity; keeps separate `threadpool` (decode, often P-cores / 1 NUMA node) and `threadpool_batch` (prefill, all cores)—never sharing pools when `n_threads` differ (`#27337`).

### 4.4 Speculative Decoding & `llama-server` Continuous Batching

- **11 Composable Speculative Strategies (`common/speculative.cpp`)**:
  1. Model-based: `draft-simple` (small standalone GGUF), `draft-eagle3` (multi-layer feature fusion head), `draft-mtp` (in-model Multi-Token Prediction NextN heads with **`d2t` vocabulary trimming `#29143`** and zero-copy device hidden-state forwarding `#31927`), and **Diffusion Block Drafters (`draft-dflash`, `draft-dflash2`, `draft-dspark`)** (`#27310` fusing K/V target-context projections across layers).
  2. Model-free zero-VRAM: `ngram-simple`, `ngram-map-k`, `ngram-map-k4v`, `ngram-mod` (fixed-size hash ring), and `ngram-cache` (3-tier context/dynamic/static n-gram pool).
  3. **Dynamic Acceptance Retuning (`spec_retune`, `#30213`, `#30663`)** & **Temperature-Matched Rejection Sampling**: Dynamically adapts draft depth `n_draft` or switches between active n-gram/draft strategies based on exponentially smoothed token acceptance rate.
- **Static-Graph Multi-Output GPU Sampling (`128b0a1bd` `#25532`, `071f2396a` `#30223`)**: Builds `top_k -> temperature -> top_p/min_p -> multinomial/argmax` directly into the `ggml` compute graph on GPU for multiple speculative verification positions simultaneously—transferring `int32` token IDs instead of `[n_draft + 1, n_vocab]` (`~2.5 MB` per step for 128k vocab) FP32 logits over PCIe!
- **`llama-server` Continuous Batching + Immutable Context Checkpoints (`tools/server/server-slot-sched.h`, `#32154`, `#26004`, `#34101`, `#33373`)**:
  - `server_slot_sched` packs decode tokens and chunked prefill tokens across active slots into one `ubatch`, matching incoming requests to slots by longest common token prefix (`running_hash` + LoRA-equivalence awareness).
  - **Immutable Shared Checkpoints for Hybrid/Recurrent Models (`common_prompt_checkpoint`)**: Because recurrent/GDN and SWA caches cannot be arbitrarily truncated backwards to a prefix boundary, `llama-server` snapshots periodic compact state checkpoints into `server_prompt_cache` (`LRU` byte-budgeted). Any slot matching a cached prefix restores the nearest checkpoint + replays only the tail tokens (even preserving greedy draft tokens across restore `#33373`).

---

## 5. Regressions, Reverts & Subtle Hardware/Numerical Traps

Mining reverted commits and bugfix postmortems across `llama.cpp` exposes **18 high-severity traps** that repeatedly bite inference runtimes:

### 5.1 Numerical & IEEE-754 Precision Traps
1. **Sticky `NaN` via `x * 0.0f` State Zeroing (`0a7675746` `#31913`)**:
   - *Bug*: `build_rs` zeroed newly allocated recurrent state slots via `ggml_scale_inplace(ctx0, state_zero, 0.0f)` (and `deepseek4.cpp` used `ggml_scale_bias(..., 0.0f, -INFINITY)`). Under IEEE-754, `NaN * 0.0f == NaN` and `Inf * 0.0f == NaN`! Any uninitialized VRAM byte pattern (`0xff`) or previously poisoned slot permanently infected every subsequent sequence assigned to that slot.
   - *Fix*: Always clear state buffers with unconditional memory/register stores (`ggml_fill_inplace(..., 0.0f)`), and test context restore against `0xff` (`NaN`)-prefilled buffers!
2. **FP16 `65,504` Saturation Cliff in Quantized `cuBLAS`, Metal `mul_mm_id` & Long-Context CPU FA**:
   - *Metal (`0a8b29a60` `#26223`)*: `mul_mm_id` narrowed `src1` activations to `half` before `simdgroup_multiply_accumulate`; models (`Qwen3-TTS`, `Gemma`, `GPT-OSS-120B`) whose hidden states peak at $1.3\times 10^5 > 65,504$ overflowed to `Inf`, turning the entire $8\times 8$ MMA tile into `NaN`!
   - *CPU FA (`7f24aacde` `#29810`)*: Online softmax leaves the running $V$ accumulator unnormalized until the very end ($O \leftarrow O / Z$); accumulating $V$ in `FP16` overflowed past `65,504` on long contexts when early max scores shifted slowly. Fixed by accumulating $V$ in `FP32`.
   - *CUDA SKU-Aware Accumulation (`2cbfc3cf3` `#30672` & `9fbe30c2a` `#31345`)*: Consumer NVIDIA GeForce GPUs run FP32-accumulate Tensor Cores at **half speed** vs FP16-accumulate, whereas workstation/datacenter GPUs (`NVML_BRAND_NVIDIA_RTX` / `QUADRO` / `GB10`) run `BF16` with FP32-accumulate at full rate! `ggml-cuda` queries NVML by PCI bus ID (`nvmlDeviceGetHandleByPciBusId_v2`, immune to `CUDA_VISIBLE_DEVICES` reordering) to enable `BF16+FP32_acc` on workstation/datacenter cards without halving GeForce TFLOPS, and fixed `dst_slice.op = GGML_OP_MUL_MAT` (`#31345`) so explicit `GGML_PREC_F32` requests aren't dropped in per-expert `MUL_MAT_ID` fallbacks.
3. **MoE Router Post-Bias `NaN` Poisoning Top-K (`10d4846a5` `#31005`)**:
   - *Bug*: Adding expert routing `bias[expert]` to `-INFINITY` masked logits produced `NaN`, and warp top-K comparators inconsistently selected `NaN` experts. Fixed by clamping `__isnanf(selection_wt) -> -FLT_MAX`.
4. **FlashAttention Bias-After-Max Overflow (`ac4105d68` `#24909`) & All-`-inf` Mask Block Underflow (`4577932fa` `#32172`, `666841044` `#33974`)**:
   - *Bug*: Applying `FATTN_KQ_MAX_OFFSET` scaling *after* `rowmaxf` overflowed `exp(S - rowmaxf)` in Vulkan FA (`#24909`). Conversely, an attention mask tile that is $100\%$ `-inf` (e.g., SWA masked blocks on OpenVINO Intel GPU `#32172` or top-K argmax `#33974`) produced `(-inf) - (-inf) = NaN` in `exp` or returned `argmax = -1` out-of-bounds indices! Clamping mask values to `-30000.0f` / `-FLT_MAX` and initializing argmax index to `0` eliminates both.
5. **Silent `W4A16` $\rightarrow$ `W4A4` Quantization Degradation (`0ef27309b` `#31427`) & `F8_E4M3` Scale `INF` (`58bd04a05` `#33497`)**:
   - *Bug*: Mismatched per-expert input scale tensor names caused `NVFP4` weights intended for `W4A16` inference to silently quantize activations to `FP4` (`W4A4`) without an input scale! On Hexagon (`#33497`), `F8_E4M3` has no `INF` encoding (`0x7f` is `NaN`, max `448`), so multiplying HMX scales before the FP32 epilogue overflowed FP16 staging.
6. **32-bit `int32` Tensor Byte-Offset Overflows $>2\text{ GiB}$ (`e6095c2bd` `#28748`, `9b8446b91` `#30072`, `22b99122e` `#32965`, `f8b7ed525` `#33044`)**:
   - Repeatedly hit across Metal, CUDA `CEIL_DIV`, Vulkan `KQ` mask indexing (`n_ctx >= 65536`), and CPU `MUL_MAT` byte stride math (`int` multiplication before widening to `size_t`/`uint64_t`).

### 5.2 Reverted Optimizations & Synchronization / Occupancy Cliffs
7. **Revert: Removing Backend Syncs in Split Compute (`86b94708f` `#25138`, reverting `#20793`)**:
   - *Why it failed*: Attempting to replace synchronous `ggml_backend_tensor_copy` with `cudaMemcpyAsync` from CPU host buffers in `ggml_backend_sched_compute_splits` raced against CPU producer threads (and broke ROCm/HIP stream semantics when host memory was unpinned). Async cross-backend copies are **only safe** when backed by recorded `ggml_backend_event_t` dependencies and guaranteed pinned memory (`fast_async_host_input` `#30685`).
8. **Revert: Sizing Routed MoE `MMQ` N-Tiles from Typical Expert Width (`e71b80510` `#28551`, reverting `#24546`)**:
   - *Why it failed*: Sizing static `MMQ` tile width around average tokens-per-expert (`B * k / E`) under-allocated tile width on skewed hot experts (popular shared/syntax experts receiving $10\times$ average traffic) and regressed RDNA3/NVIDIA MoE throughput.
9. **Revert: Sharing CPU Threadpools Across Different `n_threads` (`3e7344670` `#27337`, reverting `#27138`)**:
   - *Why it failed*: Reusing a larger batch `threadpool` (`n_threads = 16`) for decode (`n_threads = 4..8`) forced spin-barriers, NUMA affinity, and cache-partitioning math in `ggml-cpu` to synchronize or wake the wrong worker count, regressing decode latency.
10. **Revert: Restoring `prop.integrated` on HIP (`d4389a4dd` `#28604`, reverting `#24233`)**:
    - *Why it failed*: Treating AMD APUs (`Strix Halo` `gfx1151`) identically to CUDA `integrated` devices triggered host-pinned zero-copy codepaths whose ROCm coherence/caching flags severely throttled GPU shader L2 bandwidth compared to explicit device allocations!
11. **Revert: Multiplying Unified-KV Auto-Fit Context by `n_seq_max` (`2145525a4` `#29437`, reverting `#28849`)**:
    - *Why it failed*: Scaling default `n_ctx` to `n_ctx_train * n_seq_max` (e.g., $128\text{k} \times 4 = 512\text{k}$) under `--fit` with unified KV starved model layer offloading so severely that dense layers spilled to CPU RAM.
12. **Revert: `vld4q_s8` Interleaved Loads on ARM64 (`0bf7cf1b2`, reverting `#1738`)**:
    - *Why it failed*: Multi-register de-interleaving NEON `LD4` (`vld4q_s8`) has multi-cycle microcode latency on Apple Firestorm/Avalanche and Cortex-X cores compared to sequential `vld1q_s8x4` + register shuffle!
13. **GPU Occupancy Cliffs, VGPR Spills & Compiler De-Scalarization**:
    - *SPIR-V Spec-Constant Array Indexing (`d94d786ad` `#31022`)*: Indexing a local array using a SPIR-V specialization constant prevented NVIDIA's Vulkan driver compiler from scalarizing the array into registers, spilling to local memory and causing a **-21% regression on RTX 3090**!
    - *RADV 2D Shared-Memory Indexing (`841f72169` `#33937`)*: `k_tile[row][col]` with non-power-of-2 stride generated **2–3$\times$ slower** address ALU on Mesa RADV than manual 1D `k_tile[row * STRIDE + col]`.
    - *0-Occupancy FA & VGPR Spills (`51d1a8c99` `#16643`, `5c662d21a` `#18815`, `301db6337` `#32244`, `fd4b137e3` `#32365`)*: Large head dims (`256`, `576`) can exceed per-CTA shared memory (`>48 KB` without `cudaFuncAttributeMaxDynamicSharedMemorySize` opt-in) or spill registers (`#18815` misaligned spill crash). `llama.cpp` added **automated CI VGPR-spill and occupancy regression gating (`scripts/hip/gcn-cdna-occupancy-check.py`, `#32365`)** comparing every PR's per-kernel register/occupancy metrics against `master`!

---

## 6. Candidate Actionable Optimization Skills for `inference-runtime-skills`

Below are **18 self-contained, transferable runtime optimization skills** distilled from `llama.cpp` for Phase 2 cross-pollination across runtimes:

### Skill 1: `activation-presum-quant-companions` — Companion Activation Quantization with Pre-Summed Sub-Blocks
- **Bottleneck**: Asymmetric INT2–INT6 weight dequantization overhead in GEMV/GEMM inner loops.
- **Mechanism**: Quantize activations once per GEMV/GEMM into aligned `int8` companion blocks (`q8_1` / `q8_K`) that precompute sub-block activation sums (`bsums`). Execute pure signed integer dot products (`dp4a`/`sdot`/`VNNI`) on raw packed weights and apply zero-point correction `dmin * min * bsum` once per 16–32 elements. For MoE broadcast (`1` token $\rightarrow k$ experts), quantize once in registers and scatter $k$ copies (`#25441`, **-61% quant time**).
- **Invariants & Traps**: Never dequantize weights to FP16 in VRAM if hardware has `dp4a`/`s8` MMA; verify scale sidecar tensor bindings so `W4A16` never silently falls into unscaled `W4A4` (`#31427`).

### Skill 2: `four-tier-batch-matmul-dispatch` — 4-Tier Batch-Adaptive Quantized Matmul Hierarchy
- **Bottleneck**: Severe throughput valley at `B = 2..32` (speculative decoding, MTP, routed MoE, small continuous batches) between `B = 1` GEMV and `B >= 64` vendor GEMM.
- **Mechanism**: Dispatch across 4 tiers: (1) Warp `dp4a` GEMV (`B = 1..4`), (2) Narrow-N `16`-row MMA with 2-stage async pipeline (`MMQ-few`, `B = 2..24`), (3) Stream-K + column-outermost L2-tiled `MMQ` (`B >= 16`), and (4) Native FP8/FP4 or SKU-gated BF16/FP16 BLAS only when dense or lacking `MMQ`. Tune the Tier 1 $\leftrightarrow$ Tier 2/3 crossover per `(arch, quant_type)` (`#26079` **+23–41%**, `#33448` **+38.6%**).
- **Invariants & Traps**: Size MoE tiles conservatively rather than from mean expert load (`#28551` revert—skewed hot experts overflow narrow assumptions); force `MMQ` over vendor BLAS when `n_experts >= 64` (`#18202`).

### Skill 3: `load-time-isa-weight-repacking-and-smcu-capping` — Transparent Load-Time Weight Interleaving & Shared Matrix-Unit Thread Capping
- **Bottleneck**: Bit-unpacking & cache-line striding on CPU/NPU; core contention on shared matrix accelerators (ARM SME, Apple M4/M5 AMX/SME).
- **Mechanism**: Keep disk checkpoints canonical, and repack weights at load time into ISA-native interleaved panels (`4x8` SVE/AVX2, `8x8` AVX-512, `16x64` VNNI/AMX) with sign-bias XOR-folded at load time (`#5780`). Query hardware topology (`smidr_el1` on Linux ARM, `hw.perflevel*.cpusperl2` on macOS `#30808`) to cap matrix-kernel worker threads to physical Streaming Mode Compute Units (`sme_thread_cap`).
- **Invariants & Traps**: Avoid `vld4q` de-interleaving loads on ARM64 (`0bf7cf1b2`); gate L2-panel dynamic unpacking (`#27851`) off for small batches (`B < 32`).

### Skill 4: `threadgroup-lut-microformat-decode` — Shared-Memory 256-Entry LUT for Software FP8/Non-Linear Formats
- **Bottleneck**: Slow bitwise exponent/mantissa emulation for `F8_E4M3` / `IQ4_NL` / `UE4M3` on GPUs/NPUs lacking native hardware conversion (Apple Metal, older Vulkan/HVX).
- **Mechanism**: Preload a 256-entry (`512-byte` `half[256]`) lookup table into threadgroup/shared SRAM or vector LUT registers (`vtbl`/`vpshufb`/`hvx_vlut`) at kernel prologue so byte-to-FP16 conversion becomes a single bank-broadcast SRAM/register lookup during MMA tile staging (`#33533`: **75$\times$ PP speedup, 97% of `Q8_0` TFLOPS** on M4 Max).

### Skill 5: `gqa-query-head-folding-fa` — GQA/MLA Query-Head Folding into FlashAttention Tensor-Core `M` Tiles
- **Bottleneck**: Memory-bound vector execution and idle Tensor Cores during $B = 1$ decode in GQA/MQA/MLA attention.
- **Mechanism**: Pack all $g = H_Q / H_{KV}$ query heads sharing a KV head into the $M$ dimension of a single $Q \cdot K^T$ and $P \cdot V$ Tensor Core / `coopmat` tile (`#33267`: **3.68$\times$ faster MLA decode**). Specialize asymmetric MLA (`576/512`) with `Q_in_reg = false, nstages = 1` to prevent VGPR spills, and cap `split_k = 1` wave when `DV >= 512`.
- **Invariants & Traps**: Accumulate unnormalized $V$ in `FP32` even when inputs are `FP16` (`#29810`); clamp all-`-inf` masked blocks to `-30000` / `-FLT_MAX` to prevent `(-inf) - (-inf) = NaN` (`#32172`).

### Skill 6: `direct-quantized-kv-dot-fa` — Scratch-Aliased Integer `Q8_1` Dot Product on Quantized KV Cache
- **Bottleneck**: Runtime dequantization overhead and register pressure when reading `Q4_0`/`Q8_0` KV caches in decode FlashAttention.
- **Mechanism**: Alias the `KQ` shared-memory tile at kernel startup to quantize `Q` into `q8_1` once, then run integer `dp4a` directly against quantized K-cache lines without FP16 conversion (`fattn-vec.cuh`). Pair with **online Walsh-Hadamard rotation (`#21038`, `#31073`)** on $Q, K$ (and $64\times 64$ block $V$) to disperse channel outliers before `Q4_0`/`F8_E4M3` KV quantization.

### Skill 7: `sparse-attention-pdl-compaction` — Sparse Indexer Compaction Overlapped via Programmatic Dependent Launch
- **Bottleneck**: Serialization and sparse gather divergence in Top-K / Lightning-Indexer sparse attention (DeepSeek V3.2 / V4 DSA).
- **Mechanism**: Compact surviving KV indices per query via warp `__ballot_sync` + `__popc` prefix scan, gate compaction on `n_kv_max <= n_kv / 4`, and chain the compaction kernel into compact-index FlashAttention using **CUDA Programmatic Dependent Launch (`cudaLaunchAttributeProgrammaticStreamSerialization`, `#33682`)** so FA CTAs overlap prologue setup with compaction tail writes.

### Skill 8: `double-bf16-residual-recurrent-mma` — Double-BF16 Residual Splitting for FP32-Accurate Recurrent State MMA
- **Bottleneck**: Recurrent linear attention (`Gated Delta Net`, `KDA`, `GLA`) diverges in pure BF16/FP16 but runs $8\times$ slower on scalar FP32 ALU during prefill.
- **Mechanism**: Split FP32 chunk vectors into `hi = bf16(x)` and `lo = bf16(x - fp32(hi))`, then issue 3 BF16 Tensor Core MMAs (`hi*hi + hi*lo + lo*hi`) accumulating into warp-resident FP32 state registers (`gated-delta-net-mma.cu`), fusing causal `SSM_CONV + SiLU + L2-norm` into the kernel prologue (`#33868`).

### Skill 9: `recurrent-speculative-step-replay` — Pending-Input Ring Replay Instead of Recurrent State Snapshots
- **Bottleneck**: Multi-GiB VRAM explosion and dynamic-graph reallocation crashes when cloning recurrent/SSM/conv states for speculative decoding rollback.
- **Mechanism**: Maintain exactly **1 committed recurrent state** per sequence plus a tiny `n_pend`-token buffer of compact step inputs (`k, v, gate, beta`). Inside the static verify kernel, replay the `n_pend` accepted steps into the committed state first, then evaluate the new draft tokens ephemerally (`#31669`).
- **Invariants & Traps**: **Never** clear recurrent state buffers via `state *= 0.0f` (`NaN * 0 == NaN`, `#31913`); always use unconditional `memset`/`fill(0.0f)` and test with `0xff`-poisoned memory!

### Skill 10: `two-phase-structural-fusion-with-alloc-deps` — Static Structural Graph Fusion + Allocator Liveness Dependency Injection
- **Bottleneck**: Kernel launch overhead (especially MoE routing `#25267` & hyper-connections `#26578` taking **32% of decode time**), dynamic-batch graph rebuilds, and silent buffer-aliasing corruption.
- **Mechanism**: Separate graph optimization into (A) batch-size-independent `STRUCTURAL` matching (`#29986`) that injects explicit `alloc_dep(early_src, fused_dst)` edges (`#27301`, `#30795`) so the static memory planner never recycles early-read inputs as the fused output buffer, and (B) compute-time `try_fuse` batch/occupancy profitability gating. Guard with automated per-device fused-op-count + NMSE tests (`test-fusion.cpp`).

### Skill 11: `chunked-cuda-graphs-and-interleaved-fork-join` — 512-Node Chunked Graph Capture + Reservation-Interleaved Multi-Stream Fork/Join
- **Bottleneck**: Host driver launch latency on 3,000+ node deep MoE/hybrid graphs, wasted graph captures on variable prefill shapes, and cross-stream buffer aliasing.
- **Mechanism**: Gate graph capture behind a **2-identical-call stability warmup** (`#19754`); split monolithic captures into **512-node `cudaGraphExec_t` chunks** (`#30804`) outside concurrent/fused regions so GPU execution of chunk $k$ overlaps host launch of chunk $k+1$. For intra-GPU multi-stream fan-out (`Q, K, V`), interleave branch ops during memory reservation so `ggml-alloc` assigns disjoint buffers, then restore per-stream contiguous order during execution so intra-branch fusion still fires (`ggml-cuda.cu:3820`). Check `cudaLaunchAttributeClusterDimension` before `cudaGraphExecUpdate` on Hopper+ (`#31284`).

### Skill 12: `two-tier-pcie-allreduce-wire-determinism` — Size-Switched PCIe AllReduce (Cache-Line Spin Kernel vs DMA Ring) + Symmetric Wire Rounding
- **Bottleneck**: NCCL launch/protocol overhead on 2–8 GPU PCIe decode and non-deterministic MoE routing drift across TP ranks.
- **Mechanism**: For small decode tensors, run a persistent 8-CTA kernel exchanging `BF16` (`T_wire`) slices through pinned host memory synchronized via **64B-aligned monotonic `release`/`acquire` tokens + `__nanosleep(100)`**; for large prefill tensors, switch to a 4-chunk `cudaMemcpyAsync` DMA Copy-Engine pipeline (`#22299`, **+13.5–17.5% over NCCL**). On Vulkan TP, spin on the host for `200 us` before `SYNC_FD` OS sleep (`#34027`, **+54% tok/s**). Delay AllReduce past shared experts (`#26490`).
- **Invariants & Traps**: Every TP rank **must pre-round its own local FP32 partial through `T_wire`** before summing so all ranks compute bit-identical outputs!

### Skill 13: `sku-aware-tensorcore-accum-gating` — Runtime GPU-SKU Inspection for FP16 vs FP32 Tensor Core Accumulation
- **Bottleneck**: Consumer NVIDIA GeForce GPUs halve Tensor Core throughput when accumulating in FP32, whereas FP16 accumulation overflows at `65,504` on workstation/datacenter cards where FP32 accumulation is free.
- **Mechanism**: Query GPU brand at init via PCI bus ID (`nvmlDeviceGetHandleByPciBusId_v2` + `nvmlDeviceGetBrand`, `#30672`) to select `BF16 + FP32_acc` on workstation/datacenter SKUs (`NVIDIA RTX` / `Quadro` / `GB10`) while preserving full-rate `FP16` accumulation on GeForce—with explicit `GGML_PREC_F32` override per op (`#31345`) for known high-activation layers.

### Skill 14: `bitmap-kv-indirection-and-shared-swa` — Transposed Bitmap `kv_rows` Indirection & Multi-Sequence SWA Reclamation
- **Bottleneck**: Physical KV defragmentation copies, SWA wasted bandwidth, and SWA cache exhaustion under shared-prefix continuous batching.
- **Mechanism**: Replace physical KV compaction with transposed per-sequence cell bitmaps that emit compact `kv_rows` index arrays per step (`#29510`), omitting masked SWA cells from FlashAttention reads entirely. Split hybrid models into dual `kv_base` + compact `kv_swa` pools (`iswa`), and reclaim `seq_cp`-shared prefix SWA cells as soon as the *minimum* position across referencing sequences clears the window (`#32309`).

### Skill 15: `in-graph-lrfu-moe-cache-and-pipelined-dio` — In-Graph `ClassLRU` VRAM Expert Cache + CPU-Share + Out-of-Core Direct I/O
- **Bottleneck**: Host sync overhead, PCIe bottlenecks, and kernel `mmap` page-fault lock serialization when running MoE models larger than VRAM or RAM.
- **Mechanism**: Cache hot experts in VRAM using 8 logarithmic CRF buckets (`ClassLRU` `#31233`) with exact float threshold tables so GPU and CPU state match bit-for-bit; execute cache lookup + pinned DMA misses **inside the GPU graph** for `B <= 8` (`#33963`). Overlap CPU miss execution via `--moe-cache-cpu-share F` (`#30966`). When unpinned experts exceed **$1.2\times$ available RAM**, bypass `mmap` page faults with 8-thread `O_DIRECT` / overlapped unbuffered reads into a 64 MiB pinned ring buffer (`#33698`).

### Skill 16: `unified-memory-mmap-avoidance-and-page-reclaim` — Platform-Aware `mmap` Policy on Unified-Memory iGPUs & NPU Weight Banks
- **Bottleneck**: $2\times$ RAM consumption on non-Apple unified-memory APUs/iGPUs and NPU compiled-blob loaders.
- **Mechanism**: Enable zero-copy `mmap` on Apple Metal (`bytesNoCopy`) and discrete GPUs, but **automatically disable `mmap` on Linux/Windows unified-memory `IGPU` devices** (`#26081`) where GPU drivers duplicate GTT/USM pages alongside the OS page cache. When importing GGUF weights into external accelerator blobs (OpenVINO GPU/NPU `#32172`), immediately release source pages with `madvise(MADV_DONTNEED)` / `VirtualUnlock` (**-43% RSS**).

### Skill 17: `static-gpu-multi-token-sampling-and-cropped-prefill` — In-Graph Multi-Position GPU Sampling + Pre-Projection Last-Layer Token Cropping
- **Bottleneck**: PCIe D2H transfer of `[n_draft + 1, vocab_size]` logits during speculative decoding and wasted final-layer FFN compute on non-sampled prompt tokens.
- **Mechanism**: Compile `top_k -> temp -> top_p/min_p -> multinomial` for all `n_draft + 1` verification slots into a static GPU compute graph (`#25532`, `#30223`) returning only `int32` token IDs; during prefill, slice down to output-bearing token indices **before** the final transformer block's `attn_o_proj` and FFN (`#33734`, `#33557`).

### Skill 18: `immutable-checkpoint-prefix-caching-and-ci-spill-gates` — Checkpoint-Backed Prefix Reuse for Stateful Mixers & Automated CI VGPR/Occupancy Gates
- **Bottleneck**: Inability to truncate/reuse KV prefixes on recurrent/SSM/SWA hybrid models in multi-turn serving; silent GPU occupancy regressions across PRs.
- **Mechanism**: Snapshot lightweight immutable state checkpoints at prompt boundaries in an LRU byte-budgeted server cache (`#26004`, `#34101`), restoring the closest checkpoint + replaying tail tokens on prefix hit. In CI, compile GPU shaders with `-Rpass-analysis=kernel-resource-usage` / `GGML_HIP_EXPORT_METRICS` and fail PRs that increase VGPR spills or drop per-CU occupancy vs `master` (`#32365`).

---

## Appendix: Quick-Reference Commit Index

| Area | Commit SHA (PR) | Summary |
| :--- | :--- | :--- |
| K-Quants & `bsums` | `99009e72f` (`#1684`) | 2–6 bit super-block quantization + `block_q8_K.bsums[16]` |
| IQ2/IQ1 & `imatrix` | `dd5ae0640` (`#4773`), `326b418b5` (`#4861`), `bd2d4e393` (`#5453`) | E8 lattice codebooks, activation importance matrix, mixed-layer sub-2-bit |
| Ternary `TQ1_0`/`TQ2_0` | `9bc6db28d` (`#8151`) | LUT-free SIMD multiply-shift 1.69/2.06 bpw ternary kernels |
| `NVFP4` / `F8_E4M3` | `5eae9cb1d` (`#19769`), `a38695013` (`#28898`), `9e9619d03` (`#28413`) | Blackwell `sm_120` native W4A4 MMA + FP8 E4M3 (`2781.5 t/s` PP) |
| CPU Repack & SME Cap | `0f1a39f34` (`#5780`), `dfeea5200` (`#30808`), `c053e54d6` (`#31736`) | Load-time weight repacking, `smidr_el1` SMCU cap, SVE bit-split `Q5_K` (1.75$\times$) |
| TinyBLAS / AMX / Tiled | `8cc91dc63` (`#6414`), `66199c9f0` (`#20074`), `d834d44e6` (`#27851`) | Register GEMV (2–5$\times$), AMX spin-barrier (1.47$\times$), L2-tiled K/IQ GEMM (3–6$\times$) |
| CUDA `MMQ-few` & MoE | `d50c61f84` (`#32610`), `5839ba352` (`#25441`), `7b4f67432` (`#26079`) | Small-batch 16-row MMA, MoE quant+scatter dedup (-61%), MMQ crossover (+41%) |
| Metal 4 `F8` & `BF16` | `81299b6a8` (`#33533`), `e19616534` (`#32677`), `6cf1a9fb4` (`#27064`) | 256-entry threadgroup LUT `F8_E4M3` (75$\times$ PP), direct `BF16` (+25.5% TG) |
| Vulkan `coopmat` / Arc | `b11253a1d` (`#33267`), `51f49dbdf` (`#32706`), `43a775a69` (`#34027`) | GQA-folded FA (3.68$\times$ MLA), Arc SIMD8 (1.72$\times$), spin-wait TP (+54%) |
| SYCL & OpenVINO | `d2a79e604` (`#29171`), `40e90d3f7` (`#30156`), `4577932fa` (`#32172`) | MLA oneMKL (2.99$\times$), device MoE (1.73$\times$), `MADV_DONTNEED` (-43% RSS) |
| DSA + PDL & GDN MMA | `a3f15b16c` (`#33682`), `eb9ac7fc6` (`#33868`), `d35dc4d9e` (`#31669`) | CUDA PDL sparse FA compaction, double-BF16 GDN MMA, `rs_replay` state |
| Fusion & `alloc_dep` | `57291f264` (`#27301`), `774454206` (`#25267`), `e1717b846` (`#26578`) | `STRUCTURAL` + `alloc_dep`, `TOPK_MOE` (-330 ops/step), `DSV4_HC` (32% op time) |
| Chunked Graphs & PCIe TP | `280141e6d` (`#30804`), `2e325dcd5` (`#31284`), `f3c3e0e9a` (`#22299`) | 512-node chunked CUDA graphs, Hopper cluster fix, custom PCIe AllReduce (+17.5%) |
| KV Hadamard / `kv_rows` | `744c0c731` (`#21038`), `1b6935b22` (`#29510`), `ce94c097b` (`#32309`) | Walsh-Hadamard KV outlier rotation, bitmap `kv_rows`, shared-seq SWA reclaim |
| `ClassLRU` MoE & `iGPU` | `9d743ee61` (`#31233`), `ade310008` (`#33963`), `2ed8d0971` (`#33698`), `652a7cf31` (`#26081`) | In-graph `ClassLRU` MoE cache, pipelined `O_DIRECT`, `--load-mode auto` iGPU |
| Numerical & Sync Traps | `0a7675746` (`#31913`), `2cbfc3cf3` (`#30672`), `0a8b29a60` (`#26223`), `86b94708f` (`#25138`), `fd4b137e3` (`#32365`) | Sticky `NaN * 0`, NVML SKU acc gating, Metal FP16 `65504` NaN, split-sync revert, CI spill check |
