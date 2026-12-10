# NVIDIA TensorRT-Edge-LLM: Forensic Commit & Source Analysis for Inference Runtime Optimization

**Target Repository:** `NVIDIA/TensorRT-Edge-LLM`  
**Analyzed Range:** `4e97b81f` (`v0.4.0`, 2026-01-05) through `e2ade51c` (`origin/main` post-`v0.12.1`, 2026-12-08), plus MLPerf Inference branches `origin/release/0.5.0-mlpinf` (`fc577b8e`) and `origin/release/0.9.1-mlpinf` (`bb8a1d18`).  
**Primary Hardware Targets Studied:** NVIDIA Jetson AGX Thor (`SM110` / `SM101`, 128 GB unified LPDDR5X), DGX Spark / RTX Spark (`SM121` GB10, single-node & Dual-Spark TP=2 over ConnectX-7 RoCE), GeForce RTX 50-series (`SM120`), Blackwell Datacenter (`SM100`/`SM103`), and Jetson AGX Orin / Ampere (`SM87`/`SM80`/`SM86`/`SM89`).

> **Provenance Note on Git History:** `NVIDIA/TensorRT-Edge-LLM` publishes squashed release commits on public GitHub along with CI/doc patches and MLPerf submission branches. Every commit SHA cited below is the exact public commit where a subsystem, kernel family, benchmark, or bugfix entered the repository, paired with exact `path:line` mechanisms verified directly in the C++, CUDA, CuTe DSL, and Python source tree.

---

## Executive Summary: Top Multiplicative Wins

1. **18.97× End-to-End Decode Speedup & 3.6× Memory Reduction (`Qwen3-8B` on Jetson AGX Thor, BS=1):**
   - `FP16` vanilla baseline (`16.20 tok/s`, `21,127 MB`) $\rightarrow$ `NVFP4 + FP8 KV` (`55.38 tok/s`, `5,849 MB`, **3.42×**) $\rightarrow$ `+ Domino + DDTree` (`307.21 tok/s`, acceptance length `AL = 8.19`, **5.55×** over NVFP4, **18.97×** total) or `+ DFlash + DDTree` (`301.94 tok/s`, `7,347 MB`, **5.45×** over NVFP4).
2. **6.4× MLPerf Inference Edge-Agentic Speedup (`bb8a1d18`, `origin/release/0.9.1-mlpinf`, Jetson AGX Thor):**
   - Achieved on `centml/Qwen3.6-27B-NVFP4-W4A4-mlpinf` across 1,007 multi-turn agentic coding turns by stacking: NVFP4 backbone + NVFP4 `lm_head` + FP8 KV cache + `--mtp-tree-base` (`top-k=8, step=6, tree=32`) + read-only GDN recurrent tree verification (`gdnTreeChunkKernels.cu`) + `--enable-context-reuse --context-reuse-prefill-state-only --recurrent-capture-interval 0` (1-slot `160 MB` recurrent snapshot + `512 MB` partial-KV snapshot + `maxKVCacheCapacity=32768` vs `maxInputLen=8192`) + reasoning-off Jinja template.
3. **Workload-Dependent Speculative Crossover Law (`Qwen3.8-27B` Hybrid GDN+Attention on Thor, NVFP4 vanilla = `16.39 tok/s`):**
   - High token predictability (`HumanEval` code): **EAGLE-4** wins at **`99.05 tok/s` (6.04×**, `AL = 9.13`) because 12-step sequential feature-fused lookahead amortizes its `23.81 ms` draft cost.
   - Moderate token predictability (`MT-Bench` / `SPEED-Bench`): EAGLE-4 collapses to `AL = 4.29–4.37`, making `24 ms` serial drafting too expensive; single-forward block-diffusion **DFlash2 + DDTree** wins at **`62.69–62.95 tok/s` (3.85–3.86×**, `AL = 5.00–5.01`) with **`9.75–9.84 ms`** draft latency.
4. **74B MoE Model in 24 GB via W2A16 (`IQ2_XXS`, `471d34d6` `v0.12.0`):**
   - Packs 256 weights into 66 bytes (`2.0625 bits/weight`), splits payload and FP16 super-block scales into separate planes, and applies scales *after* FP32 Tensor Core `mma.sync` / UMMA accumulation—beating small-M CUDA paths by **1.4–1.7×** on large projections and **1.2–1.6×** on small-K `M=1` GEMVs on Thor.
5. **GPU-Free Cross-Compiled CuTe DSL AOT + Zero-Copy Startup Weight Arena (`e649dadc`, `0ce6ce25`):**
   - `aot_placeholders.py` uses storage-free descriptors with 32-bit shape / 64-bit stride `SymInt` alignment proofs to compile 13 SM/OS kernel archives on CPU-only CI runners; at startup, page-aligned `mmap` + CUDA host registration feeds GPU weight-repack kernels directly into final persistent GPU arena views with zero intermediate device buffers and zero double-buffering on unified-memory SoCs.

---

## Chronological Commit & Subsystem Provenance Map

| Commit SHA | Tag / Branch (Date) | Architectural & Optimization Milestones Introduced |
|---|---|---|
| `4e97b81f` | `v0.4.0` (2026-01-05) | Multi-batch EAGLE-3, `lm_head` vocabulary reduction, `AttentionPlugin` `rt::Tensor` refactor, Qwen3-VL multimodal pipeline. |
| `48d38da1` / `54a94c7d` | `v0.5.0` (2026-02-19) | FP8 KV cache + fused RoPE Q-quantization, unified prefill/decode TRT execution context, collision-resistant CUDA Graph hashing, PluginV3 `int4GroupwiseGemmPlugin`, ViT mask/RoPE caching. |
| `fc577b8e` | `release/0.5.0-mlpinf` (2026-02-20) | Thor MLPerf v0.5 submission (`Llama-3.1-8B` NVFP4 backbone + NVFP4 `lm_head` + EAGLE-3 NVFP4 draft, Offline & SingleStream LoadGen SUT). |
| `154de7c1` / `0d197184` | `v0.6.0` / `v0.6.1` (2026-03/04) | First `kernelSrcs/fmha_cutedsl_blackwell` prefill kernels, INT4 Groupwise MoE plugin (`Qwen3-30B-A3B-GPTQ-Int4`), Mamba SSM + `causal_conv1d`, DriveOS 7.2.4 `nr_hugepages` fix for `cudaMallocAsync`. |
| `11c4a95d` | `v0.7.0` (2026-04-28) | `kernelSrcs/build_cutedsl.py`, `gemm_cutedsl`, `nvfp4_moe_cutedsl` (split FC1/FC2), `gdn_cutedsl`, `ssd_cutedsl`, FP8 embeddings, shared TRT execution-context scratch memory, `StreamChannel`, `llm_loader`. |
| `5136119f` | `v0.7.1` (2026-05-19) | `kernelSrcs/nvfp4_fused_moe_cutedsl` (SM120/SM121 resident-grid single-kernel MoE), Qwen3.5 MTP, Mamba2 SSD chunked prefill speedup, FP8 ViT. |
| `8ac8fd6a` | `v0.8.0` (2026-06-03) | Externalized INT4 FFN/MoE/LM-head weights (slashing builder RAM), full TRT 11 `IPluginV3` migration, composable `DecodingStrategy` (`mtpDecoder.cpp`, `eagleDecoder.cpp`), XQA head-dim 256 / KV-ratio 8. *(Introduced a `53.7 -> 46.8 tok/s` Qwen3-8B decode regression, fixed in `v0.9.0`.)* |
| `30941a6c` | `v0.9.0` (2026-07-01) | `dflashDecoder.cpp` (block-diffusion DFlash), Gemma 4 E2B/E4B/12B, Qwen3-Omni-30B-A3B NVFP4, XQA sliding-window + head-dim 512, SM100/101/110 NVFP4 MoE, fixed `v0.8.0` decode regression. |
| `f98267ff` | `v0.9.1` (2026-07-22) | `ddtreeKernels.cu` (DDTree dynamic probability tree pruning), `int4_fp16_gemm_cutedsl` (Ampere-floor v2 GEMM), `fusedNvfp4GemmAllReducePlugin`, `scripts/few-layer-validation.sh`, paged KV prefill + paged XQA decode, 128K/64K/32K draft vocab reduction, online GPU audio mel filter-bank. |
| `bb8a1d18` | `release/0.9.1-mlpinf` (2026-07-30) | **6.4× MLPerf Edge-Agentic speedup on Thor**: paged prefix `contextCache/`, `hybridSnapshotStorage.cpp`, `gdnTreeChunkKernels.cu` (919-line read-only GDN tree verify + replay), `fmha_v2_cutedsl`, `mediaArtifactCache.cpp`. |
| `0ce6ce25` | `v0.10.0` (2026-08-12) | Promoted `contextCacheManager.cpp`, `gdnTreeChunkKernels.cu`, `dsparkDecoder.cpp` (DSpark), `cpp/kernels/weightsTransform` (in-place startup arena repacking), experimental ONNX-less direct TRT builder, CuTe DSL `fmha_v2` replacing binary cubins. |
| `2add2e29` | `v0.10.1` (2026-09-02) | Dual DGX Spark TP=2 over ConnectX-7 RoCE + MPI + NCCL, `PluginJitKernels` (NVRTC ELF cubin JIT + `shared_future` cache), cold-launch OpenAI server, DART visual-token pruning, SM110 dense NVFP4-A16 GEMM/GEMV, Nemotron-3-Super-120B-A12B (512 experts / top-32), CuTe DSL RMSNorm, removed redundant per-layer KV copy. |
| `e649dadc` | `v0.11.0` (2026-09-29) | GPU-free CuTe DSL AOT generation (`aot_placeholders.py`), `nvfp4_a16_blackwell_moe`, `qsa_cutedsl`, `boundedSwaKVPageManager.cpp`, C++ Pantor `inja` templates, XGrammar guided decoding, CodePredictor audio specdec, PDL-enabled decode/RoPE/GDN, ragged paged FMHA. *(Note: token-major MLP layout broke NVFP4 gate+up dual-GEMM fusion on Thor prefill.)* |
| `0125f3f5` | `v0.11.1` (2026-10-28) | Unified `trtedge` CLI, Nemotron-3.5-Bolt-E4B + DFlash, Windows x64 + ARM64 RTX Spark `SM121` (`TensorRT-RTX`), 13-target 32-worker CuTe DSL CI matrix (`2d79cf84`). |
| `471d34d6` | `v0.12.0` (2026-11-13) | `w2a16_gemm_cutedsl` & `w2a16_moe_cutedsl` (`IQ2_XXS` for 74B-in-24GB), `fmha_decode_ctm`, `video_sparse_attention_cutedsl`, `stepPlanner.cpp` (compact mixed prefill/decode IFB + priority pause preemption), `pleGatherPlugin` (64 MiB I/O-budgeted cached PLE), direct `tensorrt_edgellm/builder`, EAGLE-4, Domino, LiLiCorr, jump-forward guided decoding, Ampere/Orin FP8 KV storage, decoupled prefill/decode skip-softmax tables, NVFP4 token embeddings. |
| `23aa9e4d` | `v0.12.1` (2026-12-04) | `trtEngineExecutor.cpp`, `edgellm_cuda_check` LD_PRELOAD contract interposer, Day-0 `Qwen4-35B-A3B` NVFP4 + DFlash2 + DDTree + QSA/PLE, LiquidAI LFM2.5/LFM3, deterministic FP32 NVFP4 MoE reduction, masked padded speculative tree verify nodes (NaN fix), speculative decoding comparison blog. |

---

## Dimension 1: Compute Kernels & Ultra-Low-Bit Quantization

### 1.1 Never Treat "Blackwell" as One Tensor Core Architecture
TensorRT-Edge-LLM strictly bifurcates its CuTe DSL and CUDA kernel stacks across three distinct Tensor Core hardware regimes (`kernelSrcs/README.md:11-28`, `kernelSrcs/gemm_cutedsl/`):
- **Datacenter & Jetson Thor Blackwell (`SM100`, `SM101`, `SM103`, `SM110`):** Uses warp-specialized `tcgen05` / UMMA instructions backed by dedicated **Tensor Memory (TMEM)** and hardware **TMA** (`gemm_blackwell_nvfp4_ws.py`).
  - *Hardware Micro-Benchmark Discovery (`kernelSrcs/nvfp4_a16_blackwell_moe/README.md:49-53`):* On Thor (`SM110`), issuing 32-byte TMA box rows achieves only **~230 GB/s**, whereas coalesced **2 KB / 4 KB** TMA transfers reach **258–270 GB/s**—forcing layout swizzling and larger contiguous tile loads.
- **Consumer GeForce RTX 50 & DGX Spark (`SM120`, `SM121`):** Lacks `tcgen05` and TMEM! Uses register-backed block-scaled `mma.sync` (`gemm_blackwell_geforce_nvfp4.py`) with completely different warp partitioning, stage counts, and expert weight layouts.
- **Ampere / Orin Floor (`SM80`, `SM86`, `SM87`, `SM89`):** `int4_fp16_gemm_cutedsl` (`f98267ff`, `kernelSrcs/int4_fp16_gemm_cutedsl/README.md:1-106`) bakes 16 AOT variants (`16/32/64/128 × 128 × 64` tiles, 2/3/4 stages) targeting `cp.async` + `ldmatrix` + `mma.sync.m16n8k16` with offline fragment-ordered `uint32` weights and **in-kernel semaphore split-K** requiring **zero extra FP32 workspace** (invariant: split-K factor must divide $\lceil K/64 \rceil$).

### 1.2 NVFP4 W4A4 vs. W4A16 Crossover at Small Batch/Token Counts
ModelOpt NVFP4 checkpoints store identical 4-bit E2M1 weights and FP8 E4M3 block-16 scales plus per-tensor FP32 `global_scale`, consumed in two distinct execution modes:
- **W4A4 (Default, `nvfp4GemmPlugin`, `nvfp4DualGemmPlugin`):** Quantizes activations dynamically per 16-element block into FP4 + E4M3 scale (often fused into preceding RMSNorm via `kernelSrcs/rmsnorm_quant_cutedsl/`), maximizing Tensor Core FLOP/s for prefill and large-$M$ batches.
- **W4A16 (`--no-quantize-activations`, `nvfp4_a16_blackwell_gemm.py` + NVRTC JIT `nvfp4A16BlackwellGemv`, `2add2e29`):** Dequantizes FP4 weights into FP16/TMEM and keeps activations in FP16. At tiny decode $M$ ($M=1\dots 4$), skipping dynamic activation quantization + scale reduction saves launch and read/write overhead while eliminating activation Q-DQ error on outlier-sensitive draft models (see Dimension 6).

### 1.3 W2A16 (`IQ2_XXS`) 2.0625-Bit Quantization Without BF16 Double-Rounding
Introduced in `471d34d6` (`kernelSrcs/w2a16_gemm_cutedsl/README.md:20-160`, `cpp/plugins/w2a16GemmPlugin/w2a16GemmPlugin.cpp:299-342`) to fit `Nemotron-3.5-Bolt-74B-A9B` inside a 24 GB budget:
- **Format & Plane Splitting:** Consumes GGML `IQ2_XXS` super-blocks (256 weights = 64 payload bytes + 2-byte FP16 super-block scale = **2.0625 bits/weight**). Offline/load-time `prepare.py` splits compact payloads and FP16 scales into separate contiguous memory planes so vectorized payload loads never straddle 66-byte unaligned boundaries.
- **Precision-Preserving Inner Loop:** Sign bits (`cpp/kernels/common/iq2XxsDecode.cuh`), a BF16 grid magnitude LUT, and a **2-KB pair-selector table** (`w2a16SelectorTable.cu` in `gemv_mma`) reconstruct unscaled BF16 operands for Tensor Core `mma.sync` / UMMA. Crucially, the FP16 super-block scale is multiplied **after** the FP32 MMA partial sum rather than rounding each reconstructed weight to BF16 first.
- **Architecture-Tuned Dispatch:** Ships **47 variants** on `SM100/103/110` (transposed UMMA, cooperative UMMA, TMA small-tile, GEMV, warp-MMA) and **20 warp-MMA variants** on `SM120/121`, with split-K $\in \{1,2,4,8\}$ ($\ge 512$ K-elements/partition). On Jetson Thor, tuned CuTe routes beat small-M CUDA (`w2a16SmallMGemm.cu`) by **1.4–1.7×** on large projection families and **1.2–1.6×** on small-$K$ `M=1` GEMVs, tuned via paired CUDA-graph samples constrained within 5% of per-shape oracle selection.
- **CUDA Graph & Workspace Invariant:** Because split-K workspace is **non-monotonic** with $M$, `w2a16GemmPlugin.cpp:299-308` queries `maxWorkspace` across *every* $M$ in the optimization profile, and preloads all selected kernel modules (`ensureKernelModules`) prior to CUDA Graph capture (`README.md:99-115`).

### 1.4 INT4 Groupwise Register Dequantization & Dual-GEMM Gate/Up Fusion
- **4-`lop3` Branchless Nibble-to-`half2` (`cpp/kernels/int4GroupwiseGemmKernels/dequantize.cuh:47-112`, `int4WoqGemvCuda.cu:110-175`):** `int4GroupwiseGemmPlugin.cpp:266-287` routes to GEMV whenever `M <= 6` (`kGemvMaxM = 6`) or `N % 128 != 0` (slicing larger $M$ into chunks of $\le 6$ rows). Each thread converts packed 4-bit integers directly into `half2` register pairs using four `lop3.b32` bit-planes with IEEE-754 magic bias constants followed by `sub.f16x2` / `fma.rn.f16x2`—zero branches, zero shared-memory LUT bank conflicts.
- **Fused Gate+Up Dual-GEMM (`cpp/plugins/nvfp4DualGemmPlugin/nvfp4DualGemmPlugin.cpp:377-408`):** Fuses `gate_proj` + `up_proj` + SwiGLU (+ optional dynamic FP4 output quant for `down_proj`) into one kernel reading input activations once.

### 1.5 GPU-Free CuTe DSL AOT Build + Concurrent NVRTC ELF-Cubin JIT
- **Storage-Free AOT Compilation (`e649dadc`, `kernelSrcs/cutedsl_utils/aot_placeholders.py:17-235`):** Emulates device tensors without allocating GPU memory or calling `cuInit`: dynamic dimensions use 32-bit `SymInt` extents, dynamic strides use 64-bit `SymInt` carrying compile-time 128-bit divisibility proofs (preserving vectorized `cp.async` codegen), and CUDA streams use null-stream placeholders. `build_cutedsl.py` compiles static `.a` + `metadata.json` + C++ host dispatchers across 13 `(SM, OS/CPU)` targets on CPU-only GitHub Actions runners (`2d79cf84`); `cmake/CuteDsl.cmake` links them with zero Python build dependency.
- **Concurrent NVRTC Cubin Cache (`2add2e29`, `cpp/kernels/PluginJitKernels/pluginJitCompiler.cpp:66-132`, `pluginJitCompileCache.h:24-71`):** Compiles specialized kernels (`nvfp4A16BlackwellGemv`, `nvfp4A16BlackwellMoe`, `XQA`) directly to **native ELF cubin** (explicitly rejecting PTX fallback so driver JIT never stalls inference) and deduplicates multi-threaded builds via `std::shared_future` per semantic parameter key, erasing failed keys so subsequent retries succeed.

### 1.6 Zero-Copy / In-Place Startup Weight Arena Transforms (`0ce6ce25`)
On unified-memory edge SoCs (Jetson Orin/Thor, DGX Spark), naive `safetensors -> CPU buffer -> cudaMalloc -> repack buffer -> final buffer` causes 2–3× peak memory spikes and OOMs.
- **Mechanism (`cpp/common/mmapReader.cpp:79-154`, `cpp/runtime/weight/checkpointReader.cpp:350-468`, `cpp/kernels/weightsTransform/README.md:1-59`):** Memory-maps safetensors files, merges and page-aligns *only* the byte ranges required by the active weight recipe, registers those pages with CUDA to expose device views, launches GPU transform kernels (Marlin tile permute, NVFP4 scale swizzle, SM110 64-row-interleaved vs. SM120 concatenated MoE FC1, GPTQ `g_idx` prerequisite materialization) **writing directly into final persistent GPU Weight Arena views**, and unregisters/unmaps all source pages immediately upon startup stream synchronization.

---

## Dimension 2: Attention, Linear/Hybrid Mixers & Multimodal Kernels

### 2.1 Hardware & Topology-Aware Attention Backend Routing
`cpp/plugins/attentionPlugin/attentionPlugin.cpp:699-729` and `kernelSrcs/fmha_decode_ctm/README.md:1-55` route across four specialized engines:
1. **Prefill on Blackwell (`SM100/101/103/110/120/121`):** `fmha_cutedsl_blackwell` (`154de7c1`..`471d34d6`)—supports ragged/paged KV, FP16 & calibrated E4M3 FP8, sliding-window attention (SWA), head dimensions up to **D512** (Gemma 4), and custom TMEM/pipeline staging for **D256** (`kernelSrcs/fmha_cutedsl_blackwell/README.md:37-73`).
2. **Prefill on Pre-Blackwell (`SM80–SM89`):** CuTe DSL `fmha_v2` (`bb8a1d18` / `0ce6ce25`), replacing legacy checked-in binary cubins.
3. **Decode on Single-GPU Blackwell (`TP = 1`):** `fmha_decode_ctm` (`471d34d6`)—CuTe DSL paged-GQA decode with split-K rendezvous, SWA, attention sinks, FP16/E4M3 KV, and packed `[T_exec, ceil(S/32)]` bitmask speculative-tree verification (`attentionPlugin.cpp:1308-1310`).
4. **Decode on `TP > 1` or CTM-Ineligible Shapes / Pre-Blackwell:** NVRTC JIT-compiled `XQA` (`decoderXQAJitCompiler.cpp`, `kernelSrcs/xqa/README.md:1-50`), extended to head-dim 256/512, KV-ratio 8, paged KV, and sliding window (`8ac8fd6a`, `30941a6c`, `f98267ff`).

### 2.2 FP8 KV Cache + Zero-Cost Fused RoPE Q-Quantization (`48d38da1`, `471d34d6`)
Documented in `docs/source/user_guide/features/FP8KV.md` and `attentionPlugin.cpp:77-80,840-853`:
- **Dual Win (Capacity + Compute):** Cuts KV cache footprint by **50%** *and* accelerates prefill FMHA on Jetson Thor (`SM110`) by **9–17%** across all 54 tested `(batch, seq_len, GQA)` shapes ($d=128$).
- **Why Prefill Speeds Up:** Converting `Q` from FP16 to FP8 for Tensor Core `Q@K^T` is **fused directly into the RoPE positional-encoding kernel** at zero extra HBM read/write cost, while calibrated per-tensor `Q/K/V` scales fold into the FMHA softmax scale and output epilogue.
- **Ampere/Orin Portability (`471d34d6`):** On `SM80/86/87` (no native FP8 Tensor Core FMHA), E4M3 KV bytes ride through TensorRT INT8 bindings and dequantize in registers to FP16—delivering the 50% memory reduction cleanly.

### 2.3 Skip-Softmax Attention (Productionized BLASST, `471d34d6`)
Documented in `docs/source/user_guide/features/skip-softmax.md` and `attentionPlugin.cpp:1477-1481,2014-2025`:
- **Mechanism & Speedup:** When a KV tile's local max $\tilde{m}_{ij} - m_i^{\text{new}} < \ln(\text{threshold})$, the kernel skips elementwise `exp`, skips the TMA/HBM load of the `V` tile/page, and skips the `P @ V` BMM2 MMA.
  - **Prefill:** **1.3–1.5×** attention kernel speedup $\rightarrow$ up to **1.3× end-to-end TTFT** at 40k context once linear projections are NVFP4-quantized (by Amdahl's law, NVFP4 shrinks linear time so attention dominates).
  - **Paged Decode:** **1.4–1.5×** attention kernel speedup at 24k–32k $\rightarrow$ **1.07–1.08× end-to-end TPOT**.
- **Three Critical Production Fixes Over the Academic Paper (`arXiv:2512.12087`):**
  1. **Decoupled Per-Length Scale Lookup Tables:** A static scale factor $\lambda = S/L$ fails at short context ($L < S \implies \lambda > 1$, **-10.5 MMLU pts** at 1k) and drifts at long context (**-7.0 LongBench pts**). Edge-LLM ships separate flattened `(seqlen_bin, S)` 2k-step INT32 lookup tables for prefill vs. vanilla decode, and disables skip-softmax on tree-verify decode and SWA layers (`attentionPlugin.cpp:2014-2025`).
  2. **Dual-Cubin Zero-Overhead Short-Context Dispatch:** Compiles both a `dense_cubin` (launched with **zero warp-vote or register pressure** below the first active sequence-length bin) and a `skip_cubin` (containing a per-sequence length guard so short prompts inside ragged/chunked batches stay exact).
  3. **The Hybrid-Model Flat-Attention Trap (See Dimension 6):** Pure-attention models exhibit A-shaped sink+local attention (50% tile sparsity drops only `0.8–3.0%` probability mass). Hybrid models (`Qwen3.5-9B` with 8/32 full-attn layers, `Gemma4-E2B` with 7/35 global layers) concentrate diffuse global retrieval into their few full-attention layers—50% tile sparsity drops **48–50% of probability mass**, collapsing LongBench by **-15.4% to -18.2%**! Gated offline by a **softmax-mass-share shape advisor** ($r = m/s < 0.3$).

### 2.4 Linear/Hybrid Mixers & Read-Only Speculative Tree Verification
- **Gated DeltaNet (`kernelSrcs/gdn_cutedsl/README.md:11-144`, `cpp/kernels/gdnKernels/gdnTreeChunkKernels.cu:82-110`):**
  - Maintains persistent FP32 state pool `h0_source [R_pool, HV, K, V]` indexed via `state_indices` (empty/padded batch slots preserve state untouched). Decode splits kernel dispatch at `BS = 32`; prefill uses TMA + warp pipeline on `SM100/110` and 64-token warp-MMA/TMA on `SM120/121`.
  - **Breakthrough—Zero-Clone Speculative Tree Verification (`bb8a1d18`):** Cloning a `[HV, 128, 128]` FP32 state per candidate node across a 64-node speculative tree would blow up HBM bandwidth. Instead, `gdnTreeChunkKernels.cu` reads `h0` **read-only**, evaluates all $\le 64$ tree nodes in parallel chunk/attention form using the ancestor bitmask, and stashes only compact 1-D vectors `(k_norm, log_decay, beta, v)` per node. Once `treeAcceptKernels.cu` picks the accepted chain ($\le 16$ tokens), a tiny replay kernel advances `S <- gamma * S + beta * (v - S * k) * k^T` strictly along the accepted path—preventing sibling-branch state corruption without state cloning!
- **Mamba2 SSD (`kernelSrcs/ssd_cutedsl/README.md:45-149`, `cpp/runtime/commitPolicy/mamba2CommitPolicy.cpp:134-173`):**
  - Carries FP32 state across consecutive 64-token chunks in registers/TMA (eliminating global per-chunk state materialization); speculative acceptance replays the SSD scan over per-token saved intermediates.
- **Qwen4 Query-Sparse Attention (`kernelSrcs/qsa_cutedsl/README.md:1-104`, `e649dadc` / `23aa9e4d`):**
  - Top-K block indexer selects `512 blocks × 4 tokens + partial tail` (budget = `2,051` token IDs/query). Prefill runs 1 CTA per `(query, KV-head)` using 16-token `cp.async` ping-pong shared memory and online softmax; decode uses `MAX_SPLITS = 8` cooperative split merge.

### 2.5 Multimodal Kernels & Outside-Engine Visual Token Pruning
- **Video Sparse Attention (`kernelSrcs/video_sparse_attention_cutedsl/README.md:1-8`):** 64-row routing blocks specialized via `tcgen05` (`SM100/101/103/110`) vs. warp-MMA/TMA (`SM120/121`).
- **Gemma 4 Fused Chunked Audio Attention (`cpp/kernels/audioAttentionKernels/gemma4AudioAttention.cu:21-58`):** Fuses all 3 QK/pos/V GEMMs, Transformer-XL relative positions, logit soft-capping, local-causal masking, and FP32 softmax into **one single CTA per `(batch, head, chunk)`** (`C=12, L=12, M=24, P=13, d=128`).
- **DART Visual-Token Pruning Outside Monolithic Engines (`2add2e29`, `docs/source/user_guide/features/visual-token-pruning.md`):** Because TensorRT compiles the LLM backbone into an opaque engine without layer-2 key hooks, Edge-LLM adapts DART to compact `inputs_embeds` *before* prefill: selects high-L1-norm pivot tokens per image span and greedily retains tokens with most-negative cosine similarity while **preserving original uncompacted 3D mRoPE spatial/temporal coordinates**—yielding **1.32×** lossless prefill speedup at 25% pruning and **1.95×** at 50% on Thor (batched in `e649dadc`).

---

## Dimension 3: Speculative Decoding Evolution

### 3.1 Nine Speculative Architectures Under One Fixed-ABI Engine Contract
`cpp/runtime/decoding/` (`8ac8fd6a`..`23aa9e4d`) unifies nine speculative paradigms against a **single unchanged target TensorRT engine** that exposes `hidden_states` taps and accepts packed `[T_exec, ceil(S/32)]` tree attention masks + `position_ids`:
- **Autoregressive Feature-Fused Drafters:** **EAGLE-3** (3 fused target layer features, 6 steps, top-10, 60 tree nodes) and **EAGLE-4** (`471d34d6`, 12 sequential draft steps, top-4, 16 verify nodes; requires keeping draft `fc` + candidate/`lm_head` in FP16 while quantizing draft decoder layers to NVFP4).
- **Single-Forward Block-Parallel Diffusion Drafters:** **DFlash** (`30941a6c`, block-8/16 parallel proposal in one forward pass) and **DFlash2** (`23aa9e4d`, selector-guided block-8/16 parallel proposal).
- **Rollout / Lattice Drafters:** **Domino** (`471d34d6`, block-16 parallel proposal + lightweight GRU sequential correction rollout), **LiLiCorr** (`471d34d6`, 7 tokens from top-8 lattice), **DSpark** (`0ce6ce25`, 7 draft / 8 verify), **JetSpec** (`2add2e29`, block-16 / top-7 branching), **Chain/Tree MTP** (`8ac8fd6a` / `bb8a1d18`), and **CodePredictor** (`e649dadc`, speculative multi-codebook audio token generation for Qwen3-Omni/TTS).

### 3.2 Quantitative Benchmark Synthesis (Jetson AGX Thor, BS=1, NVFP4 + FP8 KV)
From `docs/source/user_guide/tech_blogs/speculative-decoding-method-comparison.md` (`v0.12.0`/`v0.12.1`):

| Model & Workload | Method | Throughput (`tok/s`) | Speedup vs NVFP4 (vs FP16) | Accept Len (`AL`) | Draft (`ms`) | Verify (`ms`) | Peak Mem (`MB`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Qwen3-8B** (HumanEval) | FP16 Vanilla | 16.20 | 0.29× (1.00×) | 1.00 | — | 61.73 | 21,127 |
| **Qwen3-8B** (HumanEval) | NVFP4 + FP8 KV Vanilla | 55.38 | 1.00× (3.42×) | 1.00 | — | 18.06 | 5,849 |
| **Qwen3-8B** (HumanEval) | DFlash (linear 16) | 252.80 | 4.56× (15.60×) | 6.55 | ~5.5 | ~20.4 | ~7,300 |
| **Qwen3-8B** (HumanEval) | **DFlash + DDTree** | **301.94** | **5.45× (18.64×)** | **7.98** | **5.89** | **20.54** | **7,347** |
| **Qwen3-8B** (HumanEval) | **Domino + DDTree** | **307.21** | **5.55× (18.97×)** | **8.19** | **6.40** | **20.27** | ~7,450 |
| **Qwen3.8-27B** (HumanEval) | NVFP4 + FP8 KV Vanilla | 16.39 | 1.00× | 1.00 | — | 61.01 | 16,917 |
| **Qwen3.8-27B** (HumanEval) | **EAGLE-4** (12-step) | **99.05** | **6.04×** | **9.13** | **23.81** | **68.36** | ~19,200 |
| **Qwen3.8-27B** (MT-Bench) | EAGLE-4 (12-step) | 47.41 | 2.91× | 4.37 | ~23.9 | ~68.3 | ~19,200 |
| **Qwen3.8-27B** (MT-Bench) | **DFlash2 + DDTree** | **62.95** | **3.86×** | **5.01** | **9.75** | **69.92** | ~19,500 |
| **Qwen3.8-27B** (SPEED-Bench) | **DFlash2 + DDTree** | **62.69** | **3.85×** | **5.00** | **9.84** | **69.98** | ~19,500 |

### 3.3 DDTree: Universal GPU Log-Probability Tree Pruning (`f98267ff`)
`cpp/kernels/speculative/ddtreeKernels.cu:96-110,208-246,393-456` converts *any* parallel block/lattice drafter's independent marginal distributions into an optimal verification tree without changing the base engine:
- **Two-Stage GPU Kernel:** Stage 1 assigns 1 CTA per `(batch, proposal_row)` to compute online log-sum-exp and guarded top-$K$ candidates, merging per-thread candidate lists in shared memory. Stage 2 accumulates prefix log-probabilities $S(\text{node}) = S(\text{parent}) + \log p(\text{token} \mid \text{row})$ and greedily selects the top $B_{\text{verify}}$ (`16–64`) nodes, emitting `(token, depth, parent_id)` and the packed `[T_exec, ceil(S/32)]` bitmask.
- **Why It Universally Wins (+3.5% to +36.8%):** On NVFP4 Tensor Cores at `BS=1`, verifying 32–64 tree tokens instead of 8–16 linear tokens stays memory-capacity-bound on weights, increasing round latency by **only +4–9%** while boosting expected acceptance length by **+11–42%** (+31.5% E2E on DFlash SPEED-Bench, +21.0% on DFlash2 SPEED-Bench, +36.8% on MTP HumanEval).

### 3.4 Draft-Only Vocabulary Reduction & Guided-Decoding Jump-Forward
- **Draft-Only Vocab Reduction (`f98267ff`, `docs/source/user_guide/features/reduce-vocab.md`):** Truncating DFlash/Chain-MTP's draft `lm_head` to top-frequency tokens (`151,936 -> 64K`) yields **1.04× E2E speedup** with **zero target distribution change** because the full-vocab target engine still verifies every token (`AL = 1.44` vs `1.45`). Shrinking further to **32K** hits an acceptance cliff (`AL = 1.35` $\rightarrow$ **0.97× net slowdown**).
- **XGrammar Jump-Forward + Speculative Grafting (`471d34d6`, `guided-decoding.md`, `eagleDecoder.cpp:671-724`):** When a JSON/CFG grammar uniquely determines a multi-token substring (e.g., `{"name": "`), the runtime bypasses draft forward passes and **grafts deterministic grammar tokens directly into the target verification tree**, advancing KV/recurrent state in a single batched pass.

---

## Dimension 4: In-Flight Batching, Memory, Cold-Launch, CUDA Graphs & TP=2

### 4.1 Compact Mixed Prefill/Decode Scheduling & KV-Page-Aligned Chunking (`471d34d6`)
`cpp/scheduler/stepPlanner.cpp:70-176` and `docs/source/developer_guide/software-design/in-flight-batching.md:30-44,263-400`:
- **Token-Budgeted Ragged Mixing:** Sorts resident sequences by `(priority, arrival)`. Reserves `1` token per eligible active decode sequence out of `--max-num-tokens` (typically `512 + max_batch`), then assigns remaining budget to chunked prefill (`--max-chunk-tokens <= 512`), appending decode rows immediately after prefill rows in a single ragged compact step.
- **Page-Boundary Chunk Snapping (`stepPlanner.cpp:139-176`):** Partial prefill chunks are **snapped to the 128-token KV page boundary**, guaranteeing zero half-filled page fragmentation across multi-step chunked prefill and immediate prefix-cache publishability!
- **Priority Pause Preemption & Cohort Safety:** Supports `--preemption pause` with `--max-pause-steps` anti-starvation, and groups steps via `batchCompatibility.cpp` (matching LoRA ID, speculative strategy, detokenization, and context-cache contracts).
- **Shared-Scratch Dual Execution Context (`trtEngineExecutor.cpp:299-305,383-460`):** Routes variable-shape compact/chunked prefill to a dedicated second `IExecutionContext` that **shares device scratch memory** (`createExecutionContextWithoutDeviceMemory`) with the decode context—protecting captured decode CUDA graphs from profile/binding invalidation at zero extra activation buffer cost.

### 4.2 Bounded SWA KV Pool + Content-Addressed Hybrid Context Reuse (`bb8a1d18`..`e649dadc`)
- **Bounded Sliding-Window KV (`cpp/runtime/state/boundedSwaKVPageManager.cpp:45-63,171-310`):** Layers with sliding-window attention (e.g., 5 out of every 6 layers in Gemma 4) allocate physical KV pages proportional only to `window_size + step_slack` rather than `max_seq_len`, slashing long-context KV memory by >70% on SWA-dominant models while full-attention layers retain global paged tables.
- **Multimodal-Safe Prefix Hashing (`cpp/runtime/state/contextCache/blockHash.cpp:100-202`):** Chains `(parent_hash, token_ids, block_extras)` where `block_extras` folds media content/PCM hashes, mRoPE placement, and LoRA identity—preventing catastrophic cross-image KV collisions when two prompts share identical `<image>` placeholder token IDs!
- **Hybrid Attention + Recurrent Snapshot Reuse (`hybridSnapshotStorage.cpp:84-192`, `contextCacheManager.cpp:967-995,1374-1490`):** Because GDN and Mamba2 states are non-page-decomposable, prefix reuse pairs reference-counted KV page-tree leases (evicted leaf-first LRU via `evictionPlanner.cpp:46-121`) with fixed-size recurrent + partial-KV snapshots (`~156 MiB/slot` on `Qwen3.8-27B`). Complemented by a 256 MiB GPU `mediaArtifactCache` (`2add2e29`) that skips ViT/audio encoders on repeated media.
- **MLPerf Thor 6.4× Agentic Tuning Invariant (`bb8a1d18:mlperf/config.yaml`):** Multi-turn agentic trajectories (1,007 turns) hit severe recompute cliffs if `maxKVCacheCapacity == maxInputLen`. Setting `maxInputLen = 8192` with **`maxKVCacheCapacity = 32768`** (4× headroom for retained prefix tree leases) + `--context-reuse-prefill-state-only --recurrent-capture-interval 0` (1 recurrent snapshot slot = `160 MB`) delivered the 6.4× Thor MLPerf speedup.

### 4.3 Direct ONNX-Less Builder, PLE Host-Offload Slot Cache & Cold-Launch Server
- **Direct `INetworkDefinition` Builder (`0ce6ce25` / `471d34d6`, `onnxless-builder.md:4-90,273-345`):** Constructs TensorRT networks directly from `safetensors` + HF config without PyTorch model instantiation, ONNX graph export, or 2 GB protobuf/parser serialization bottlenecks, externalizing weights by default.
- **Cold-Launch OpenAI Server (`2add2e29` / `e649dadc`, `openai-server.md:3-51`):** Eliminates Python `transformers`/Jinja2/PyTorch from the serving hot path via native C++ Pantor `inja` chat templates, lock-staged 50 GiB LRU profile-keyed engine bundle caching, and serialized `RtxRuntimeCache` (`rtxRuntimeCache.cpp:133-174`) for `TensorRT-RTX` JIT persistence.
- **PLE GPU Slot Cache with Bounded Host I/O (`471d34d6`, `cpp/runtime/embedding/pleCache.cpp:58-150`, `pleIoBudget.cpp:26-112`, `pleReadExecutor.cpp:31-175`):** Models like Gemma 4, Qwen3.8-Flash-Next, and Qwen4 carry multi-gigabyte Per-Layer Embedding (PLE) tables. `--pleResidency cached --pleCacheSlots 4096` keeps PLE tables on disk/safetensors, maintains a GPU slot cache (slot 0 reserved for padding, transactional batch row pinning, **CLOCK eviction** of unpinned rows), and reads misses via 1–32 worker threads under a strict **64 MiB host I/O staging budget**. *(Operational discovery: warm OS page cache full of old engine files causes multi-minute thrash on random multi-row PLE reads unless `drop_caches` or bounded staging is used.)*

### 4.4 Collision-Resistant CUDA Graph Cache & Multi-Stage Stream Lanes
- **Full-Snapshot CUDA Graph Keying (`cpp/runtime/exec/engineExecutor.cpp:205-216`, `trtEngineExecutor.cpp:308-328,477-615,714-719`):** Hashes `(engine_id, opt_profile, exec_context_ptr, every_binding_ptr_and_shape)` **and** verifies exact full-snapshot equality before replay. Always rebinds dynamic tensors across profile switches (fixing a subtle TRT trap where stale `kvcache_start_index` bindings persist across profiles), performs an eager `enqueueV3` warmup + `cudaStreamSynchronize` prior to `cudaStreamBeginCapture`, and diverts plugin scratch allocations (`fusedNvfp4GemmAllReducePlugin.cpp:589-620`) to TensorRT workspace whenever `cudaStreamIsCapturing` is active.
- **Downstream-Prioritized Multi-Stage Lanes (`cpp/runtime/multiStage/multiStageRuntime.cpp:319-354,448-455`):** Assigns non-blocking CUDA streams per stage lane (vision/audio encoder $\rightarrow$ LLM $\rightarrow$ talker/vocoder) with **higher CUDA stream priority on downstream lanes** so decode/audio token emission is never starved by upstream ViT prefill, grouping batches by active subgraph route fingerprint.

### 4.5 Dual DGX Spark `TP = 2` Over ConnectX-7 RoCE (`2add2e29`, `f98267ff`)
Documented in `docs/source/user_guide/features/multi-device.md`, `cpp/plugins/fusedNvfp4GemmAllReducePlugin/fusedNvfp4GemmAllReducePlugin.cpp:143-184,583-686`, and `cpp/runtime/multiDevice/tensorParallelNcclResources.cpp:123-181`:
- Connects two 128 GB DGX Spark (`SM121`) systems over 200 GbE **ConnectX-7 QSFP/RoCE** via MPI + NCCL to serve 120B+ models (`Nemotron-3-Super-120B-A12B`, `GPT-OSS-120B`).
- Fuses row-sharded NVFP4 `o_proj` and `down_proj` GEMMs with stream-ordered `ncclAllReduce` inside a single CUDA-graph-capturable plugin (`FusedNvfp4GemmAllReducePlugin`), using rank-neutral externalized weight recipes and a zero-overhead inline identity bypass when `TP = 1`.

---

## Dimension 5: Mixture-of-Experts (MoE) Optimization

### 5.1 Hardware- & Token-Regime-Specialized MoE Kernel Matrix
Rather than forcing one grouped-GEMM MoE design across all GPUs and batch sizes, Edge-LLM treats **routing + packing + FC1 + gated activation + intermediate quant + FC2 + top-k reduction** as a single co-designed system across four CuTe DSL / JIT families:

| MoE Kernel Family | Intro Commit | Target SMs | Precision & Inner Loop | Architectural Strategy & Key Thresholds |
|---|---|---|---|---|
| **`nvfp4_moe_cutedsl`** | `11c4a95d` (`v0.7.0`) | `SM100/101/103/110` | W4A4 `tcgen05` UMMA | Split pipeline: gather/pack $\rightarrow$ grouped FC1 (`N-tile=128`, 64-row-interleaved weights) $\rightarrow$ fused SwiGLU/ReLU²/GeGLU + dynamic FP4 requant $\rightarrow$ grouped FC2 $\rightarrow$ **deterministic top-k-ordered FP32 reduction** (`2×T×topK×H` scratch; `23aa9e4d`). Scales to **512 experts / top-32** (`2add2e29`). |
| **`nvfp4_fused_moe_cutedsl`** | `5136119f` (`v0.7.1`) | `SM120/121` (GeForce / Spark) | W4A4 `mma.sync` | **Single resident-grid launch** fusing route/pack + FC1 + act + FP4 quant + FC2 + scatter (`H % 256 == 0`). Uses **resident-grid phase barrier** for decode (`routed_rows <= 640`) and **global producer/consumer task queue** for prefill (`routed_rows > 640`). |
| **`nvfp4_a16_blackwell_moe`** | `e649dadc` (`v0.11.0`) | `SM110` (Thor) | W4A16 `tcgen05` `kind::f16` (NVFP4 dequant to TMEM) | Eliminates intermediate activation quantization for decode/medium-M. **Adaptive token tiles** (`tn8` $\le 16$, `tn16` $\le 32$, `tn32` $\le 256$, `tn64` $\le 2048$, `tn128` $> 2048$) trade expert padding waste vs CTA utilization. **CUDA-graph-stable fixed grid** ($\le 1024$ tiles) skips invalid tiles via device metadata; FC2 scatter-adds via `red.global.v4.f16x2.add` + **Programmatic Dependent Launch (`enable_pdl`)**. |
| **`w2a16_moe_cutedsl`** | `471d34d6` (`v0.12.0`) | `SM101/110` & `SM120/121` | `IQ2_XXS` W2A16 | `SM101/110`: UMMA for `M=1..8192`. `SM121` ($\ge 48$ SMs): fused AOT kernel switching at **`M <= 8`** (direct routing + fused FC1/FC2 + in-kernel FP32 sum) vs **`M >= 9`** (route pack + slot aggregation, choosing smallest tile whose 90% capacity $\ge M \cdot \text{topK}/E$). Separate CUDA small-M path for `M=1..16`. |

*Router & Alignment Fusion:* Dedicated `moeTopkSoftmaxKernels.cu` and `moeSigmoidGroupTopkKernels.cu` (for DeepSeek/Nemotron sigmoid-bias group routing) feed `buildLayout.cu` directly on device without host synchronization; TensorRT-native MoE (`--trt-native-moe` W4A8 on TRT $\ge 11.3$, `--trt-native-moe-w4a4` `setQuantizationDynamicDblQ` on TRT $\ge 11.6`) is benchmarked and accuracy-gated against the exact same golden harness.

---

## Dimension 6: Verification, Profiling & Anti-Patterns

### 6.1 Post-Mortem Catalog of Real Regressions, Traps & Fixes
1. **Token-Major MLP Layout Broke Dual-GEMM Fusion (`e649dadc` `v0.11.0`, `limitations.md`):** Refactoring MLP activations to token-major layout inadvertently prevented TensorRT/builder pattern-matching from fusing `gate_proj` + `up_proj` into `nvfp4DualGemmPlugin`, causing a measurable Thor prefill regression. *Lesson: Always assert fused kernel count / layer inventory in CI, not just functional output.*
2. **Speculative Padded Verify-Tree NaN Contamination (`23aa9e4d` `v0.12.1`, `CHANGELOG.md`):** Unused padding slots in fixed-width speculative verification buffers (`T_exec = 60` or `64`) held unmasked garbage tokens/positions that produced `NaN` inside attention/norm epilogues and leaked into valid slots. Fixed by explicitly masking padded verify tree nodes to valid self-attending dummy state.
3. **Non-Deterministic Atomic MoE Reduction Breaking Greedy Speculative Verification (`23aa9e4d`, `nvfp4_moe_cutedsl`):** Atomic FP16 scatter-add across `topK` experts caused run-to-run bit-level drift, flipping borderline greedy tokens between draft and verify passes and tanking acceptance length (`AL`) and teacher-forced validation. Fixed by writing `[T, topK, H]` partials and summing in **deterministic top-k order in FP32** with a single final FP16 cast.
4. **Last-Layer Quantization Outlier Cliffs (`quantization.md`, `FP8KV.md`, `limitations.md`, `CHANGELOG.md`):**
   - Final decoder layer `o_proj`/MLP activations in `Qwen2.5-VL` / `Qwen3-VL` exceed FP16 `65,504` (`Inf`/`NaN`) under 4-bit quantization $\rightarrow$ solved via targeted `--keep-last-layer-fp16` (<3% memory overhead).
   - `Qwen2.5-7B` final-layer KV activations exceed FP8 E4M3 max (`448.0`), requiring per-layer KV precision fallback.
   - EAGLE-4 requires keeping `fc` + candidate/`lm_head` in FP16 while quantizing decoder layers to NVFP4; `Nemotron-3.5-Bolt` W4A16 DFlash behind Gemma 4 requires `EDGELLM_DFLASH_DENSE_LAST_LAYER=1` to avoid acceptance collapse; Gemma 4 E2B shared PLE projection requires FP16 (`23aa9e4d`).
5. **Frontend Prefix-Stripping & TensorRT BS=1 Tactic Selection Traps (`skills/edge-llm-feature-combinations/references/interaction-checks.md`):**
   - Mismatched module-name prefix stripping (`model.layers.0...` vs `layers.0...`) between ONNX export and the direct builder silently applied `lm_head` FP8/FP16 overrides to the entire network or dropped quantization!
   - TensorRT selects completely different tactics/kernels at `BS=1` vs `BS>1`; bugs hidden at `BS=1` routinely surface at `BS=2` or ragged chunk boundaries.
   - Draft engines emit **`log_softmax`**, whereas base engines emit **raw logits** (`AGENTS.md`)—mixing their contracts silently corrupts DDTree cumulative log-probabilities and rejection sampling.
6. **Tegra/Jetson Unified-Memory & CUDA Hot-Path Anti-Patterns (`AGENTS.md`, `154de7c1`):**
   - **Never use `cudaMallocManaged` on Tegra/Jetson SoCs:** triggers non-deterministic OS/driver coherence stalls; always pair explicit `cudaMallocHost` (pinned) + `cudaMalloc` or temporary CUDA-registered `mmap` views.
   - **Never pass `std::vector` (pageable memory) to `cudaMemcpyAsync`:** CUDA silently degrades the transfer into a synchronous stream-blocking copy, destroying CUDA Graph capture and multi-stream overlap.
   - **Linux HugePages starvation (`154de7c1`):** `cudaMallocAsync` pool allocators fail under fragmentation on DriveOS/Jetson unless `vm.nr_hugepages` is provisioned.

### 6.2 Two-Gate Few-Layer Teacher-Forced Validation (`f98267ff`, `few-layer-validation.md`)
Full-model generation hides subtle kernel bugs behind sampling noise—or conversely fails falsely when one benign argmax flip cascades across 100 tokens. Edge-LLM's `scripts/few-layer-validation.sh` + `skills/edge-llm-accuracy-debugging/` enforces:
1. **4-Layer Truncated Build + Teacher-Forced Golden (`EDGELLM_FORCE_TOKENS_FILE`):** Compares a 4-layer TRT engine step-by-step against PyTorch **fake-quant** golden (isolating kernel math bugs from quantization noise) in <60 seconds.
2. **Mandatory Dual-Metric Gate (Cosine Similarity AND Norm Ratio):** Cosine similarity alone is **scale-invariant**—a dropped $1/\sqrt{d}$ attention scale or $2\times$ accumulator bug still scores `cosine = 1.0000`! Every check gates simultaneously on `cosine_similarity` (`>0.995` dense, `>0.990` FP4) **and** `norm_ratio = ||edgellm|| / ||golden||` (`[0.97, 1.03]`).
3. **MoE Routing-Flip Disambiguation:** In MoE models, a 1-ULP difference can flip top-$k$ expert selection for one token, dropping logit cosine to `~0.93`. Diagnostic invariant: if **KV cache / recurrent state cosine remains `> 0.991`**, it is a benign discrete router boundary flip; if state cosine also drops, a kernel is broken. Sub-layer localization attaches TensorRT `IDebugListener` tensor dumps and toggles `--no-quantize-activations` to bisect weight vs. activation quant.

### 6.3 `edgellm_cuda_check` LD_PRELOAD Fault/Contract Interposer (`23aa9e4d`)
`unittests/cudaStub/edgellm_cuda_check/` intercepts CUDA Runtime & Driver symbols via `LD_PRELOAD` during CTest:
- **Deterministic Nth-Call Fault Injection + Latch (`CUD_ERR_NUM=-2`):** Injects a synthetic CUDA error at call $N$ and **arms a global abort latch**—if production C++ code executes *any* non-diagnostic CUDA API call after a failed call instead of immediately propagating the error cleanly, the process aborts with a full stack trace! Also fails unit tests on any swallowed real CUDA error even if GTest assertions pass.

### 6.4 Mutation-Tested Contracts & Interleaved A-B-A-B Benchmarking
- **"Assert the Work, Not the Accounting" (`test-discipline.md`):** Tests must never pass merely by checking `cache_hits > 0`; they must assert that `prefill_executed_tokens` actually decreased, and every test must fail under targeted production mutation.
- **Thermal-Controlled Serving Benchmarks (`skills/edge-llm-benchmark-performance/SKILL.md`):** Locks clocks (`nvpmodel -m 0 && jetson_clocks`), runs **interleaved `A-B-A-B` pairs** to cancel SoC thermal drift, pins greedy decoding + `ignore_eos: true` on `/v1/completions`, validates server-reported `usage_completion_tokens` (never client re-tokenization), and never infers speculative acceptance length from HTTP SSE inter-token latency (which conflates network/chunk buffering with verify rounds).

---

## Candidate Reusable Skills Distilled for `inference-runtime-skills`

The following **12 concrete, runtime-agnostic optimization skills** extracted from `NVIDIA/TensorRT-Edge-LLM` are ready for cross-pollination with `llama.cpp`, `mlx-lm`, `litert-lm`, and `Tensor-Fold` in Phase 2:

1. **`isa-split-lowbit-dispatch` (Split Quantized Kernels by Exact MMA/Memory Subsystem & $M$-Regime):**
   - Never dispatch solely on "4-bit" or "Blackwell". Separate warp-specialized TMEM/UMMA (`SM100/110`) from register `mma.sync` (`SM120/121` / `SM80+`), switch from dynamic W4A4 to W4A16/GEMV below $M \le 6$ where activation quant overhead exceeds GEMM savings, split packed sub-byte payloads from scale planes (`IQ2_XXS`), and apply super-block scales *after* FP32 MMA partial sums to avoid BF16 double-rounding.
2. **`gpu-free-aot-plus-elf-jit` (Storage-Free AOT Kernel Compilation + Deduplicated Native-Binary JIT):**
   - Use symbolic storage-free tensor descriptors carrying compile-time alignment divisibility proofs (`SymInt` strides) to cross-compile core kernel families on CPU-only CI, paired with an in-process JIT cache (`shared_future` deduplicated, compiling straight to native ELF/Metal/SPIR-V binaries rather than PTX/IR) that preloads all profile shapes *before* graph capture.
3. **`zero-copy-arena-weight-repack` (Page-Aligned Mmap $\rightarrow$ In-Place Device Arena Weight Transformation):**
   - Eliminate 2–3× cold-start peak memory spikes (especially lethal on unified-memory Apple Silicon, Android NPU/GPU, and Jetson/Spark SoCs) by memory-mapping checkpoints, registering only active page ranges, running device layout-repack kernels directly into the final persistent weight arena, and immediately unmapping source pages.
4. **`selective-precision-outlier-escapes` (Surgical Last-Layer & Router/Head Precision Retention):**
   - Unlock ultra-low-bit (`W2A16`, `NVFP4`, `INT4`, `FP8 KV`) across 97%+ of model weights without accuracy collapse by keeping sensitive bottleneck tensors—final decoder layer (`--keep-last-layer-fp16`), speculative feature-fusion `fc` + draft `lm_head` (EAGLE-4), shared PLE projections, and outlier KV layers—in FP16/BF16, plus truncating *draft-only* `lm_head` vocabularies (`152K -> 64K`) where target verification guarantees exactness.
5. **`fused-rope-fp8-kv-and-bounded-swa` (Zero-Traffic RoPE+KV Quantization & Window-Bounded Paged KV):**
   - Fuse Q/K FP8 quantization directly into RoPE to get both 50% KV memory savings and 9–17% faster prefill attention, and separate sliding-window KV page pools (`boundedSwaKVPageManager`) from global-attention pools so hybrid SWA models scale O(window) rather than O(context).
6. **`calibrated-skip-softmax-with-hybrid-guard` (Length-Binned Sparse Softmax + Mass-Share Architecture Gate):**
   - Skip `exp`, `V`-page HBM loads, and `P@V` MMA on negligible KV tiles using decoupled prefill/decode per-length threshold tables and a zero-overhead `dense_cubin` for short contexts—**strictly gated** by an offline attention-mass-share check ($r = m/s < 0.3$) so hybrid linear+attention models with flat global attention never suffer silent -18% long-context collapse.
7. **`adaptive-speculative-decoding-and-ddtree` (Predictability-Routed Drafters + Dynamic Log-Prob Tree Pruning):**
   - Match draft architecture to output entropy: deep feature-fused sequential drafters (EAGLE-4) for high-predictability code vs. single-forward block-diffusion drafters (DFlash2/Domino) for open-ended chat; layer GPU dynamic log-prob tree pruning (**DDTree**) on top of any block/chain drafter (+11–42% acceptance for +4–9% verify latency) and graft deterministic CFG/JSON tokens directly into verification.
8. **`readonly-recurrent-tree-verify-and-hybrid-prefix-cache` (Zero-Clone Linear-Attention Speculation & Multimodal Hybrid Snapshots):**
   - Verify 64-node speculative trees on linear/recurrent mixers (GDN, Mamba2, RWKV/DeltaNet) by reading base state *read-only* in masked chunk-attention form and replaying state updates strictly along the accepted path; for multi-turn reuse, pair leaf-evicted KV page trees with compact recurrent state snapshots keyed by `(tokens + media_bytes_hash + adapter_id)` and provision $4\times$ KV lease capacity over single-turn `maxInputLen`.
9. **`page-aligned-mixed-ifb-and-shared-scratch-graphs` (KV-Page-Snapped Chunked Prefill + Graph-Safe Dual Contexts):**
   - Budget 1 token per active decode row first, snap remaining chunked-prefill tokens to exact KV page boundaries, isolate variable-shape prefill on a secondary execution context sharing device scratch memory with graph-captured decode, and key CUDA/compute graphs on full pointer+shape snapshots with mandatory eager warmup before capture.
10. **`outside-engine-multimodal-compaction-and-offload` (Pre-Prefill Visual Token Pruning + I/O-Budgeted Embedding Slot Cache):**
    - Prune redundant visual embeddings before prefill via pivot cosine diversity while preserving original 3D spatial/temporal mRoPE IDs (1.32–1.95× faster TTFT with zero engine surgery), and keep multi-GB Per-Layer Embeddings off-accelerator behind a CLOCK-evicted GPU slot cache with a hard host staging I/O cap (64 MiB).
11. **`moe-regime-co-design` (Resident-Grid Fused Small-M MoE vs. Split Deterministic Large-M MoE):**
    - Co-design router, packing, GEMMs, and reduction by SM count and routed-row count: single resident-grid fused kernel for small-M consumer/edge GPUs, adaptive token-tile (`tn8..tn128`) CUDA-graph-stable W4A16 with PDL for medium-M unified SoCs, and split grouped FC1/FC2 with **deterministic top-k-ordered FP32 reduction** to prevent greedy speculative verification drift.
12. **`dual-gate-validation-and-gpu-fault-interposition` (Teacher-Forced Cosine+Norm Gate + Async Call-Stream Contract Check):**
    - Validate low-bit/custom kernels in <60s on 4-layer teacher-forced fake-quant slices requiring **both** cosine similarity *and* norm ratio (catching scale bugs cosine misses), disambiguate MoE router flips via KV/recurrent state cosine, enforce pinned-only async copies, and run unit suites under an `LD_PRELOAD` GPU fault-injection latch (`CUD_ERR_NUM=-2`) plus interleaved `A-B-A-B` locked-clock benchmarks.
