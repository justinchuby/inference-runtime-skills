# Master Cross-Runtime Synthesis & Beyond-SOTA Skill Blueprint

> **Wave 3–9 Update (14 Runtimes · 36 Skills · 7 Platform Tracks · Gates `G1–G21`)**: Section 3 of this blueprint reflects the live **36-skill** (`1` Router + `23` Common + `12` Platform across `7` tracks + `.agents/skills` mirror) repository architecture. For the Wave-3 expansion adding **`trymirai/uzu`**, **`Basalt`** (`jesdga95/basalt` + `aesoteric-labs/basalt`), **`Strata`** (`Niko1221/Strata` + `RustingStudio/RustingStrata`), and **`magnitudedev/magnitude`**, the Wave-4 multi-agent & multi-model synthesis (`B16–B31`, `G9–G11`), the Wave-5 x86-64 CPU / Hybrid MoE / Multimodal synthesis (`B32–B45`, `G12`), the Wave-6 Apple Silicon / Metal / MLX / UMA synthesis (`B46–B59`, `G13`), Wave-7/8 Multimodal/Audio/TTS/PLE Disaggregation + Novice Primer + Compiler Flags + Caching/Alignment + Profiling Pitfalls + Modern Attentions (`G14`, Chimeras `D1–D10`), and the Wave-9 Model Lifecycle, Serving/Disaggregation, Hardening & Onboarding expansion (`P0.1–P2.3`, Gates `G15–G21`), read [`wave3-14-runtime-synthesis.md`](wave3-14-runtime-synthesis.md), [`multi-agent-and-multi-model-serving.md`](multi-agent-and-multi-model-serving.md), [`x86-cpu-moe-and-multimodal-synthesis.md`](x86-cpu-moe-and-multimodal-synthesis.md), [`mlx-metal-moe-and-multimodal-synthesis.md`](mlx-metal-moe-and-multimodal-synthesis.md), [`missing-guides-roadmap.md`](missing-guides-roadmap.md), [`../checklists/README.md`](../checklists/README.md), [`genai-perf-primer-for-novices.md`](../../skills/router/references/genai-perf-primer-for-novices.md), and [`beyond-sota-composites.md`](../../skills/router/references/beyond-sota-composites.md) alongside the foundational 10-runtime synthesis in Sections 1–2.

**Scope:** Phase 2 Cross-Pollination & Architecture Synthesis across **10 Core Production Inference Runtimes & Kernel Libraries** (expanded to 14 in [`wave3-14-runtime-synthesis.md`](wave3-14-runtime-synthesis.md)):
1. **`NVIDIA/TensorRT-Edge-LLM`** (Jetson Thor `SM110`, DGX/RTX Spark `SM121` GB10, RTX 50 `SM120`, Orin `SM87`)
2. **`ashhart/TensorFold`** (Native Zig + CUDA `SM80–121`, HIP `gfx1030–1201`, Metal `M1–M5 NAX`, Vulkan, Intel `Xe2`, Hexagon)
3. **`ggml-org/llama.cpp`** (`ggml` across CPU x86/ARM/SME/AMX, CUDA/HIP, Metal 3/4, Vulkan `coopmat1/2`, SYCL, Hexagon, OpenVINO)
4. **`ml-explore/mlx-lm`** (Apple Silicon & CUDA LLM serving, `BatchGenerator`, `PromptTrie`, hybrid `KVCache` + `ArraysCache`)
5. **`ml-explore/mlx`** (Core lazy-tape runtime, Metal `Steel`/`NAX`, sharded `MTLResidencySet`, CuTe CUDA, JACCL TB5 RDMA)
6. **`google-ai-edge/LiteRT-LM`** (Android/iOS/Desktop/WebGPU, Qualcomm QNN HTP, MediaTek NeuroPilot, EdgeTPU, ML Drift, XNNPACK)
7. **`sgl-project/sglang`** (`FutureMap` stream overlap, `HiRadixCache`, Spec-V2, `SBO`, Unified Hybrid Arena, `sgl-router`)
8. **`vllm-project/vllm`** (V1 / MRV2 diff-only GPU block tables, `cuMemMap` VMM KV, DFlash2/DSpark adaptive spec, UVA bitmasks)
9. **`flashinfer-ai/flashinfer`** (Cascade/POD attention, MLA matrix absorption, CuTe-DSL `SM100/120` FP4/FP8, PDL, Persistent MegaMoE, GDN/QSA megakernels)
10. **`pytorch/executorch`** (AOT greedy liveness arena packing, nop-view erasure, SpinQuant integer FHT, KleidiAI `8da4w`, MLX `TQ4`, `ET-VK`, QNN)

---

## 1. Cross-Engine Convergence & Divergence Matrix Across All 10 Runtimes

### 1.1 Master 10-Runtime Architectural Matrix

| Subsystem / Physical Law | `SGLang` | `vLLM` (V1/MRV2) | `FlashInfer` | `ExecuTorch` | `TensorRT-Edge-LLM` | `TensorFold` | `llama.cpp` | `mlx` + `mlx-lm` | `LiteRT-LM` |
|---|---|---|---|---|---|---|---|---|---|
| **Host-Device Overlap** | Dual-stream `schedule_stream` + `FutureMap` slot relay (`#11210`) | Diff-only GPU block tables + Triton sampler + Rust HTTP (`#25266`, `#40848`) | TVM-FFI (`1–2 µs`, `#1641`) + `.o` `JITLink` (`3–30 ms`, `#3874`) | Pre-linked `Span<EValue*>` instruction chain; 0-malloc `execute()` | C++ `trtedge` + `stepPlanner` + CUDA Graphs + PDL | Zig zero-GC runtime + PDL + 128-dispatch Vulkan batching (`2.35x`) | 512-node chunked CUDA graphs (`#30804`) + in-graph GPU sampler (`#25532`) | `async_eval` double-buffer + untracked Metal encoder (`20–50` ops) + `Worker` thread | `HandlesInput()` GPU staging + ARM64 `LDAXR/WFE` (`+15–25%`) + WebGPU `EM_ASYNC_JS` (`-4ms/tok`) |
| **4-Tier $M$-Regime Matmul** | Triton/FlashInfer/DeepGEMM grouped dispatch | Triton/CUTLASS/FlashInfer regime selection | Vector vs 3D-TMA `SWIZZLE_128B` (`2^25`), `N72/N80` MoE tiles (`#7961`) | Short-row `M<=15` affine INT4 (`+31.6%`, `#26183`) + KleidiAI `8da4w` | `int4WoqGemv` (`M<=6`) -> `W4A16` -> `tcgen05` (`SM100/110`) vs `mma.sync` (`SM120/121`) | SM-gated `16x128` (`17<=M<=128`, `4.1x` `#4951`), `64x16`, `blocks>0.5*SMs` | `MMVQ` (`1..8`) -> `MMQ-few` (`2..24` `#32610`) -> `MMQ` (Stream-K + `JIWZ`) -> `MMF`/FP4 | `qmv_fast` (`M=1`) -> `qmv_mma`/`qmv_nax` (`M=3..16`, `2.89x` `#4787`) -> `qmm_splitk` (`2.6x`) -> `Steel` | Multi-signature cautious-greedy prefill packer (`128/256/512/1024`) + `decode` |
| **Speculative Decoding & Gating** | Spec-V2 3-graph zero-sync (`#32219`, `#56601`), MTP (`1.76x`), DFlash (`+37%`) | DFlash2 bilinear chain (`#52816`) + confidence-scheduled `tok/ms` EMA (`#47808`, `#52228`) | Chain/tree verify kernels + `top_k_first` radix sampling (`2–4x`, `#3461`) | Portable DFlash2 on MLX (`#25336`) & CUDA (`#25843`) | Workload law: `EAGLE-4` (`6.04x` code) vs `DFlash2/Domino` (`18.97x` w/ NVFP4) + `DDTree` + 64K draft vocab | Context-priced tree width (`-51%` fixed-15 trap at 121K) + `affine4` MTP head (`+16.4%`) | 11 drafters (`eagle3`, `mtp` w/ `d2t` trim `#29143`, `dflash2`, 5 n-grams) + `spec_retune` (`#30213`) | Draft-model batch speculative generation + `PromptTrie` co-trimming | Closed-loop `MtpGatingPolicy` (EMA `ms/tok` + 5% deadband + geometric probe `952bf286`) |
| **Hybrid / Linear State & Spec-Verify** | Unified `ChainAllocator` + `[N,HV,V,K]` (`32x` coalescing `#20283`) + parent-ptr tree (`#11133`) | `CanonicalKVCaches` LCM byte pool (`#37853`) + `fused_gdn_decode_post_conv_mtp` rewind (`#51674`) | Whole-sublayer `qwen_3_5_gdn_block` ("frost") persistent kernel | Automatic `HybridCache` (`#26400`) + `CacheRegistry` (`#21383`) | 919-line read-only `gdnTreeChunkKernels.cu` (64-node ancestor mask + accepted chain replay `bb8a1d18`) | Dead-half ping-pong state elision (`-22%` cache I/O `d3e06e76`) + selective recurrent snapshot | `rs_replay` (`#31669` 1 base state + `n_pend` input ring) + `bf16_hi+bf16_lo` GDN MMA (`#33868`) | Per-layer `KVCache` + `RotatingKVCache` + `ArraysCache` (`make_prompt_cache`) | Selective SWA/recurrent snapshot (`920b8452`) + selective active-bank reset (`987620d48a`) |
| **KV, Prefix & `<think>` Management** | 3-tier `HiRadixCache` (VRAM->NUMA DRAM->NVMe/NIXL) + decode-side Radix (`#19746`) + sidecar co-restore | `cuMemMap` post-graph extensible KV (`#56492`) + skip `<think>` decode KV offload (`#43797`) | Cascade `merge_states` tree attention + POD prefill+decode SM co-scheduling (`#858`) | MLX `TQ4` 4-bit codebook + L2-norm full-attn KV (`64K` ctx `<3%` loss `#19866`) | Leaf-only LRU paged tree + `boundedSwaKVPageManager` + `4x` lease ratio + multimodal hash key | Content-addressed `.st`/`.blk` session cache + foreground prefill yield (`keepInterruptedPrefill`) | Walsh-Hadamard KV rotation (`#21038`) + bitmap `kv_rows` (`#29510`) + shared-seq SWA reclaim (`#32309`) | Bidirectional `PromptTrie` (`O(1)` superset trim + prefix reuse `#625`) + pre-`<think>` checkpoint (`#911`) | Immediate EOS callback + background pre-turn restore & stripped `<thought>` async KV refill (`c3724b0d9e`) |
| **Quantization Co-Design** | FP8 / MXFP4 / NVFP4 + TorchAO / Marlin / Cutlass | Marlin, CompressedTensors, FP8/NVFP4, MXFP4 | Fused `rmsnorm_fp4quant` (`1.74x`), `rope+fp8` (`5.7x`), Hopper `MXFP4xFP8` exp-fold (`#3738`) | SpinQuant Cayley + integer FHT (`408/577`, `2.6x` decode / `4.3x` prefill) + QNN `LPBQ` | `NVFP4` W4A4/W4A16, `IQ2_XXS` split planes (74B in 24GB), `--keep-last-layer-fp16` | 16-bit `(scale, bias)` palette dedup (`-7.19 GiB` `#2760`), `NVFP4_NZ5`, `EXL3`, 0-bit `IU8` WMMA | `block_q8_K.bsums[16]` (`#1684`), E8 `IQ1-4` + `imatrix`, LUT-free `TQ1_0`, Metal `F8` (`#33533` `75.6x` fallback elim + `+30.8%` 512B LUT) | Native affine/MXFP4/NVFP4 `QuantizedLinear` + layer-predicate mixed bits (`4.5–6.5 bpw`) | `INT4/INT8` per-channel/block + `fp16_fp32_accum` + quantized windowed PLE |
| **Out-of-Core & OS Memory Physics** | Zero-thread CUDA-event DMA (`#10127`) + PCIe-socket NUMA binding (`#11028`) | Async KV connector offload | Zero-pass padding quant (`#9429`) | `.pte` + page-aligned `.ptd` (`#25413`) + `MADV_DONTNEED` | `CLOCK` GPU PLE cache (64 MiB staging cap `471d34d6`); ban `cudaMallocManaged` on Tegra | `FSR` (`CLOCK` + window union lease + next-layer router forecast `+84.8%`) + 8 MiB `O_DIRECT` `io_uring` (`7.8 GB/s`) | In-graph GPU `ClassLRU` (`#33963`) + `--moe-cache-cpu-share` + `>1.2x` RAM `O_DIRECT` + iGPU `mmap` disable (`#26081`) | Sharded `MTLResidencySet` (`<=32 x 5%`, `56.3x` `#4211`) + memory-space-tagged `BufferCache` (`80x` `#4868`) | 16 KB aligned lazy `.litertlm` + `(len, sha256)` dedup + 4 MiB WebGPU stream + `MAP_PRIVATE` COW fix (`df33afedd2`) |
| **Verification & Contracts** | Accuracy + GSM8K + perf CI benchmarks | Correctness + perf + V1 invariants | Numerical ref + PTX/CuTe unit suites | `Verifier` non-overlap arena proof + bare-metal `nano.specs` (`#21587`) | 4-layer `cos + norm_ratio` (<60s) + `edgellm_cuda_check` Nth-call fault injection + locked-clock `ABAB` | **5-Gate Contract w/ planted red controls**, `check-pdl-loads` SASS gate, `setarch -R`, fresh-boot `ABBA` `token_sha256` | Automated CI VGPR-spill & CU-occupancy gate (`#32365`) + `test-fusion.cpp` launch-count CSV + `0xff` NaN fill test | Graph-key & leak regression tests | Precision/role-keyed cache invariants + Android `fdinfo` + `PFNMAP` vendor RAM telemetry |

---

### 1.2 Nine Convergent Physical Laws Discovered Independently Across Runtimes

1. **Law 1 — Zero-Bubble Host-Device Overlap Requires Device-Resident Token/Metadata Indirection**:
   - Every runtime hit the same wall: reading sampled token IDs back to the host before encoding step $t+1$ leaves a 100–500 µs GPU launch bubble.
   - **Independent Convergence**: `SGLang` (`FutureMap` negative placeholder token indices `#11210` + in-graph `seq_lens`/MLA block refresh `#32219`, `#56601`), `vLLM` (diff-only persistent GPU block tables `#25266`), `mlx-lm` (`mx.async_eval(next_y)` issued *before* `y.item()` `b43194c`), `llama.cpp` (in-graph multi-position GPU sampler `#25532` + 512-node chunked CUDA graphs `#30804`), and `LiteRT-LM` (`Sampler::HandlesInput()` staging step $t+1$ on GPU + ARM64 `LDAXR/WFE` `39889f6f68` / WebGPU `EM_ASYNC_JS` `fd03d1c326`).
2. **Law 2 — The 4-Tier $M$-Regime Matmul Bridge ($M \in [2, 32]$ Is the Make-or-Break Valley)**:
   - Vendor GEMMs (`cuBLAS`, `hipBLAS`, `MPS`, `oneMKL`) are tuned for $M \ge 128$, while vector GEMVs saturate at $M=1$. Speculative verification trees, MTP (`M=2..16`), skewed MoE experts, and small continuous batches live in $M \in [2, 32]$.
   - **Independent Convergence**: `llama.cpp` (`MMVQ` $\to$ `MMQ-few` `#32610` $\to$ `MMQ` $\to$ `MMF`), `mlx` (`qmv` $\to$ `qmv_mma`/`qmv_nax` **2.89×** `#4787` & `32x32` Steel **1.82×** `#4961` $\to$ `qmm_splitk` **2.6×** `#4781` $\to$ `Steel`), `TensorFold` (SM-gated `16x128` **4.1×** `#4951`), `TensorRT-Edge-LLM` (`int4WoqGemv` $M \le 6$ $\to$ `W4A16` $\to$ `W4A4` + adaptive MoE `tn8..tn128`), and `FlashInfer` (`N72/N80` non-PoT wave-fit MoE tiles `#7961`).
3. **Law 3 — Fixed-Depth Speculation Collapses Under Load or Long Context; Speculation Must Be Cost-Priced**:
   - `vLLM` saw **-33%** throughput collapse on B300 at $c=256$ (`#47808`); `TensorFold` saw **-51%** collapse at 121K context from fixed 15-node trees (`xpu-qwen27-lone-tree-width`); `LiteRT-LM` saw mobile thermal/latency regression when MTP acceptance dipped.
   - **Unified Formula**: Dynamic draft width/depth $m^*$ must maximize expected accepted tokens per unit wall time:
     $$m^* = \arg\max_{m \ge 0} \frac{1 + \sum_{i=1}^{m} P_{\text{survive}}(i)}{T_{\text{draft}}(m) + T_{\text{verify}}\!\left(B + \sum m,\; L_{\text{ctx}}\right)}$$
     smoothed via zero-sync host EMA (`vLLM` $\alpha=0.8$ `#52228`; `LiteRT-LM` 5% hysteresis deadband + periodic 4-step probes `952bf286`), paired with loss-free draft-only head compression (`TensorRT-Edge-LLM` 64K vocab truncation `f98267ff`, `llama.cpp` `d2t` `#29143`, `TensorFold` `affine4` MTP head `+16.4%`, `LiteRT-LM` per-head signatures `c31744fe85`).
4. **Law 4 — Zero-Clone Read-Only / Replay Verification for Linear & Recurrent Mixers**:
   - Cloning multi-hundred-MB GDN/Mamba2/ShortConv states per speculative node or prefix branch blows up memory bandwidth and breaks static graphs.
   - **Independent Convergence**: `TensorRT-Edge-LLM` (`gdnTreeChunkKernels.cu` read-only 64-node ancestor-masked tree verify + accepted-chain vector replay `bb8a1d18`), `llama.cpp` (`rs_replay` 1 base state + tiny `n_pend` input ring `#31669`), `vLLM` (`fused_gdn_decode_post_conv_mtp` in-kernel rewind `#51674`), `SGLang` (parent-pointer delta rule `#11133` + finished-slot tree donation `#24954`), and `TensorFold` (dead-half ping-pong state elision `-22%` I/O `d3e06e76`).
5. **Law 5 — Reasoning `<think>` / `<thought>` Channel KV Stewardship**:
   - Stripping CoT traces on subsequent chat turns shifts every post-`<think>` token's RoPE position, making reasoning-decode KV blocks 100% cache-dead while polluting VRAM/DRAM caches.
   - **Tri-Engine Convergence**: `mlx-lm` pre-checkpoints the KV trie immediately before `<think>` (`#911`); `vLLM` skips L2 DRAM offloading of decode-phase KV blocks on reasoning models (`#43797`); `LiteRT-LM` fires the user completion callback immediately at EOS and asynchronously restores the pre-turn checkpoint + refills *only* stripped visible output tokens in the background (`c3724b0d9e`).
6. **Law 6 — The Universal IEEE-754 `0.0 * NaN = NaN` Poison Law**:
   - Four independent teams hit catastrophic silent output corruption from identical root physics: multiplying uninitialized or type-reinterpreted `NaN`/`Inf` bits by `0.0`:
     1. `vLLM #35219`: Unified HMA recycling `fp32` Mamba state pages into `fp8`/`fp16` Attention KV (`0.0 * NaN` in FlashAttention tail mask).
     2. `llama.cpp #31913`: `ggml_scale_inplace(state, 0.0f)` failing to clear sticky `NaN`s in recurrent state slots.
     3. `TensorRT-Edge-LLM 23aa9e4d`: Unmasked garbage in padded speculative tree verify slots (`T_exec=64`) leaking `NaN`s across attention.
     4. `LiteRT-LM 4d4fd6e5`: Uninitialized `lora_rank=0` buffers poisoning `Wx + 0 * garbage`.
   - **Universal Invariant**: Never zero via multiplication (`x * 0`); always overwrite memory (`memset` / `fill_inplace(0)` / `_zero_kv_blocks_kernel`) when reallocating heterogeneous pools or disabling optional branches, and bind padded speculative/attention slots to valid self-attending neutral states.
7. **Law 7 — Programmatic Dependent Launch (PDL) Build & Compiler Hoisting Law**:
   - `FlashInfer` (`#2716`, `#2780`) discovered that setting host `cudaLaunchAttributeProgrammaticStreamSerialization` without `-DCUTLASS_ENABLE_GDC_FOR_SM100=1` compiles `griddepcontrol.wait` to a silent no-op.
   - `TensorFold` (`#3652`, `60e67379`) discovered that even *with* `griddepcontrol.wait` present, qualifying cross-kernel activation pointers `const __restrict__` causes `ptxas` to emit `ld.global.nc` and **hoist activation loads above `griddepcontrol.wait`**, reading stale L1/NC cache lines! Meanwhile, immutable weight loads *must* stay above `wait` (+6.8% decode). Both require automated PTX/SASS binary verification gates.
8. **Law 8 — Out-of-Core Streaming & Unified-Memory OS Physics**:
   - OS `mmap` + LRU page cache fails in three regimes: (a) MoE models $>1.2\times$ RAM serialize on kernel inode page-cache locks (`llama.cpp #33698`, `TensorFold direct_io.zig`), requiring multi-thread `O_DIRECT` / `io_uring` 1–8 MiB spans (**3.0×–7.4×** faster) + `CLOCK`/`ClassLRU` GPU slot tables; (b) Linux/Windows unified iGPUs (`Strix Halo`, Intel Arc iGPU) double-allocate GTT + OS page cache under `mmap` (`llama.cpp #26081`); (c) macOS evicts wired Metal memory at `MTLResidencySet` granularity, requiring $\le 32$ sharded sets of $\le 5\%$ working set excluding `mmap` (`mlx #4211`, **56.3×** M3 Ultra fix).
9. **Law 9 — Static Graph Topology & Zero-Copy Liveness/View Erasure**:
   - Dynamic shape changes per decode step destroy performance (`mlx #5061` **106×** cuDNN SDPA regression when keying on visible slice length instead of backing KV capacity). `llama.cpp` separates batch-independent `STRUCTURAL` fusion (+ `alloc_dep` liveness extension `#27301`) from runtime `try_fuse`; `ExecuTorch` turns `cat`/`slice` views into compile-time arena offset constraints and erases the view ops post-planning (`#22651`, `#25695`).

---

### 1.3 Six Principled Architectural Divergences & Their Crossover Boundaries

| Divergence Axis | Camp A | Camp B | Exact Physical Crossover Rule |
|---|---|---|---|
| **1. Execution Model** | **Lazy Tape / Dynamic Python+Triton** (`mlx`, `vLLM`, `SGLang`) | **AOT Static Arena / Multi-Signature Native C++/Zig** (`ExecuTorch`, `LiteRT-LM`, `TensorRT-Edge-LLM`, `TensorFold`) | Lazy/dynamic wins rapid model velocity & continuous batching when amortized by CUDA Graphs / persistent Metal encoders; AOT multi-signature is mandatory on static-shape NPUs (QNN/MediaTek/EdgeTPU) and $<8\text{ GB}$ RAM devices where Python/JIT overhead (`>500 MB` RSS) is fatal. |
| **2. Prefix Cache Granularity** | **Page-Granular Radix/Trie Sharing** (`SGLang`, `vLLM`, `mlx-lm` pure-attn) | **Immutable Boundary Snapshots + Tail Replay** (`llama.cpp`, `LiteRT-LM`, `TensorRT-Edge-LLM` hybrid) | Pure attention KV is position-appendable (arbitrary token-page trie wins); recurrent/GDN/Mamba + SWA ring states overwrite in-place and cannot truncate backwards—requiring either discrete boundary checkpoints + fast chunk replay, or `SGLang`'s copy-on-write branch slot donation (`#14792`, `#24954`). |
| **3. Speculative Drafter Family** | **Sequential Multi-Layer Feature Drafters** (`EAGLE-3/4`, `MTP`) | **Single-Forward Parallel Block-Diffusion Drafters** (`DFlash2`, `Domino`, `DSpark`) | `TensorRT-Edge-LLM` proved the exact entropy crossover on Qwen3.8-27B: on **low-entropy code/JSON**, 12-step `EAGLE-4` wins (`AL=9.13`, **6.04×** vs `3.82×`); on **higher-entropy chat/reasoning** or memory-BW-starved edge DRAM, 1-pass `DFlash2 + DDTree` wins (**3.86×**, `9.8 ms` draft vs `36 ms` sequential weight reads). |
| **4. KV Quantization Strategy** | **Fused RoPE-FP8 + Outlier Layer Escapes** (`FlashInfer`, `TensorRT-Edge-LLM`, `mlx-lm`) | **Online Walsh-Hadamard (`llama.cpp`) / `TQ4` Vector Codebooks (`ExecuTorch`)** | On Hopper/Blackwell (`FP8 E4M3` hardware), fused RoPE+FP8 (`5.7×`) is essentially free (`~0` loss); on Metal/ARM/Vulkan without FP8 MMA or at **4-bit KV** (`64K+` context on 32–64 GB RAM), Hadamard rotation (`Q4_0`) or `TQ4` codebook+norm (`<3%` loss) is required to prevent channel-spike collapse. |
| **5. Distributed MoE Overlap** | **Persistent Cooperative MegaMoE + SBO** (`FlashInfer #6346`, `SGLang #9660`) | **Row-Sharded Reduce-Scatter + Cache-Line/UC-QP Spin-Poll** (`TensorFold #2977`, `llama.cpp #22299`, `mlx` JACCL) | NVSwitch + ConnectX IBGDA unlocks single-kernel GIN RDMA + `multimem.red` (`-48%` MoE latency); on PCIe / Thunderbolt 5 / RoCE workstations without NVSwitch, row-sharded reduce-scatter (`-41%` bytes) + cache-line arrival tokens (`+17.5%` over NCCL) + `USER_INTERACTIVE` spin-polling (`+61.5%`) dominate. |
| **6. Shape Specialization** | **Runtime CuTe/Triton `.o` ELF JIT Cache** (`FlashInfer #3874`, `TensorRT-Edge-LLM`) | **Compile-Time Prime "Magic Number" Binary Rewrite** (`LiteRT-LM c3af8f01`) | When an NPU/driver compiler cannot run in Python or lacks source JIT, exporting dynamic axes as distinct primes (`4099`, `1031`, `257`) lets one shipped binary rewrite static shapes in milliseconds before ahead-of-device compilation. |

---

## 2. Bidirectional Server <-> Edge Cross-Pollination & Beyond-SOTA Synthesis

### 2.1 Server -> Edge / Workstation Direct Transfers (8 High-Impact Playbooks)

1. **Virtual-Memory Extensible KV Cache (`vLLM #56492 cuMemMap`) -> `llama.cpp`, `TensorFold`, `TensorRT-Edge-LLM`, `mlx`**:
   - *Problem Solved*: Local engines (`llama.cpp --fit`, `TensorRT-Edge-LLM`, `TensorFold`) must guess max `n_ctx` upfront before capturing CUDA Graphs, stranding 1–4 GiB of VRAM or OOMing mid-session.
   - *Transfer*: Reserve a large virtual VA range (`cuMemAddressReserve` on Linux/Windows CUDA/Thor, `mach_vm_allocate` / sparse Metal heaps where supported) *before* graph capture so KV base pointers stay constant forever; map/unmap physical 2 MiB `cuMemCreate` pages dynamically as context or out-of-core MoE cache pressure changes.
2. **Diff-Only GPU Block Tables & `FutureMap` Token Relay (`vLLM #25266`, `SGLang #11210`) -> `llama.cpp`, `TensorRT-Edge-LLM`, `mlx-lm`**:
   - *Problem Solved*: Multi-slot local servers (`llama-server`, `mlx-lm BatchGenerator`, `trtedge`) rebuild and upload page tables / `kv_rows` index lists from CPU every step.
   - *Transfer*: Maintain persistent device page tables updated via tiny per-step delta kernels, and feed step $t$'s GPU-sampled token ID + incremented RoPE `pos` directly into step $t+1$'s input slot on-device without host readback sync.
3. **Whole-Sublayer Persistent GDN & Sparse-Attention Megakernels (`FlashInfer frost / qwen_3_8_block`) -> `TensorRT-Edge-LLM`, `TensorFold`, `mlx`**:
   - *Problem Solved*: At `BS=1..4` edge decode, hybrid linear+sparse-attention models launch 8–12 memory-bound micro-kernels per layer.
   - *Transfer*: Fuse `in_proj -> causal_conv1d+SiLU -> recurrent GDN state rule -> gated RMSNorm -> output quant` into one persistent kernel, saving 5+ HBM/LPDDR5X round-trips per layer.
4. **Single-Batch Overlap (`SBO`) via Per-Tile Atomic Readiness (`SGLang #9660`) -> Workstation TP/EP (`TensorFold`, `mlx` TB5 RDMA, Dual-Spark `TensorRT-Edge-LLM`)**:
   - *Problem Solved*: Dual-Spark RoCE (`2add2e29`) and Mac Studio TB5 RDMA (`mlx` JACCL / `TensorFold`) run at `BS=1..4` where Two-Batch Overlap starves MMA tiles.
   - *Transfer*: Overlap shared-expert compute with routed dispatch, and have `Down GEMM` increment a per-tile atomic flag so the RDMA/RoCE polling thread or DMA stream transmits completed output tiles while the remaining `Down GEMM` tiles are still computing.
5. **Zero-Copy UVA Read-Once Grammar Bitmasks (`vLLM #71717`) -> `llama.cpp`, `TensorRT-Edge-LLM`, `mlx-lm`, `LiteRT-LM`**:
   - *Problem Solved*: Copying 16–32 KB `XGrammar`/`llguidance` bitmasks H2D on a side stream with cross-stream events adds 80–300 µs/step.
   - *Transfer*: Write bitmasks into host-pinned UVA / unified SoC memory (`cudaMallocHost` / `MTLResourceStorageModeShared` / `AHardwareBuffer`) and have the GPU logit-masking + `top_k_first` radix kernel read each `int32` mask word once directly—zero H2D copy, zero side-stream events.
6. **POD-Attention Persistent SM Co-Scheduling (`FlashInfer #858/#2079`) & Cascade `merge_states` -> Local Mixed IFB (`llama-server`, `TensorRT-Edge-LLM stepPlanner`, `mlx-lm`)**:
   - *Problem Solved*: Background warm prefill chunks (`TensorFold #2941`, `stepPlanner.cpp`) compete with foreground interactive decode waves.
   - *Transfer*: Co-schedule compute-bound chunked-prefill attention tiles and memory-bound foreground decode attention tiles inside one persistent virtual-`blockIdx` kernel (saturating TensorCores + DRAM simultaneously without wave starvation), and evaluate shared system prompts via 1-read Cascade `merge_states`.
7. **Post-Planning Zero-Copy View Erasure (`ExecuTorch #22651`, `#25695`) -> `llama.cpp`, `mlx`, `vLLM`/`SGLang` Compile Passes**:
   - *Problem Solved*: Identity-order `reshape`/`permute`/`slice`/`cat` nodes block fusion patterns (`RMS_NORM + MUL + ROPE` `#25695`) and waste dispatch slots.
   - *Transfer*: Lower pure views/concats as compile-time byte-offset constraints on the static memory planner, then erase them completely before fusion and graph capture.
8. **GDN `[N, HV, V, K]` Contiguous-$K$ State Transpose (`SGLang #20283`) -> `TensorRT-Edge-LLM`, `llama.cpp`, `mlx-lm`**:
   - *Problem Solved*: `TensorRT-Edge-LLM` and `mlx-lm` store GDN state as `[R_pool, HV, K, V]` where $V=8$ yields narrow strided loads.
   - *Transfer*: Transpose recurrent pools to `[R_pool, HV, V, K]` so $K=128/256$ is contiguous in memory (**16×–32× wider coalesced vector transactions**).

---

### 2.2 Edge / Workstation -> Server / Cloud Direct Transfers (8 High-Impact Playbooks)

1. **`TensorFold` 16-Bit `(scale, bias)` Palette Deduplication (`#2760/#2805`) & `NVFP4_NZ5` / `csf0_v1` Scale Compression -> `vLLM`, `SGLang`, `FlashInfer`**:
   - *Mechanism*: Group-32 affine 4-bit wastes 20% of weight VRAM on BF16 `(scale, bias)` metadata, yet even 70B+ projections contain `<65,536` distinct pairs. Deduplicating into a per-tensor L1/SMEM-cached 16-bit palette saves **~9.4% total model VRAM** (`-7.19 GiB` on Qwen3.8-Flash-Next) and **+3% decode speed**; `NVFP4_NZ5` repurposes `-0.0` (`0b1000`) to exact `+5.0` for outlier accuracy without extra bits.
2. **`TensorFold` 5-Gate Planted-Red-Control Kernel Contract + `check-pdl-loads` SASS Gate + `setarch -R` -> `FlashInfer`, `sgl-kernel`, `vLLM csrc`**:
   - *Mechanism*: Server kernel repos suffer recurring regressions from silent register spills, PDL `const __restrict__` `ld.global.nc` hoisting (`#3652`), FMA non-finite cancellation, and `nvcc` ASLR SASS non-determinism (`fad7e142`). Adopting TensorFold's 5-gate harness (where every gate is continuously tested against a planted buggy red-control kernel) + static ELF/SASS verification eliminates an entire class of Heisenbugs.
3. **`llama.cpp` Companion `bsums[16]` Zero-Point Hoisting (`#1684`), Broadcast MoE Quant-Scatter (`#25441`), & `bf16_hi + bf16_lo` GDN MMA (`#33868`) -> `FlashInfer`, `vLLM`, `SGLang`**:
   - *Mechanism*:
     - Precomputing 16-element activation sums (`bsums`) during dynamic INT8/FP8 quantization removes asymmetric weight zero-point arithmetic from GEMM inner loops (`1` scalar MAC per 16 weights).
     - Quantizing routed MoE activations **once in registers** at `M=1..8` and scattering $k$ copies sorted by `(expert, slot)` cuts MoE quant time by **61%** (`#25441`).
     - Splitting FP32 GDN chunk state operands into `(bf16_hi, bf16_lo)` and running 3 BF16 TensorCore MMAs achieves **22-bit mantissa precision at TensorCore speed** (`#33868`), solving FP32-SIMT bottlenecks in server GDN prefill!
4. **`llama.cpp` Cache-Line Monotonic Arrival-Token PCIe AllReduce (`#22299`) + Wire-Format Local Self-Rounding -> `vLLM` & `SGLang` PCIe Clusters**:
   - *Mechanism*: On non-NVSwitch PCIe servers (`8x L40S`, `RTX PRO 6000`, `PCIe H100/B200`), NCCL is suboptimal for small decode payloads. `allreduce.cu`'s 8-CTA persistent kernel polling 64B cache-line monotonic tokens in pinned host memory beats NCCL by **+13.5–17.5%** while rounding each rank's *own* local partial through `BF16` wire precision so all TP ranks stay **bit-identical** (preventing MoE router divergence across TP ranks!).
5. **`LiteRT-LM` Prime-Shape Multi-Signatures (`c3af8f01`), Per-Head Conditional Signatures (`c31744fe85`), & Idle-Gap Async `<thought>` Refill (`c3724b0d9e`) -> `vLLM`, `SGLang`, Cloud TPU/Trainium/Inductor**:
   - *Mechanism*:
     - Multi-codebook audio/TTS/MTP models (`Qwen3-TTS`, `Omni`) waste 29%+ compute evaluating unused conditional heads; splitting `backbone` + `head_<i>` graphs gives **3×** draft/audio step speed (`c31744fe85`).
     - During multi-turn agentic/chat serving, after emitting EOS on a `<think>` response (`vLLM #43797` already skips L2 offload), use the user think-time idle gap to rewind the sequence's KV slot to the pre-`<think>` checkpoint and prefill *only* the stripped visible assistant answer (`LiteRT-LM c3724b0d9e`)—giving **0-token recompute TTFT** on turn $T+1$!
6. **`mlx` Sharded Residency Sets (`#4211`), Memory-Space-Tagged Buffer Caches (`#4868`), & Small-$M$ `qmv_mma` (`#4787`) -> `vLLM`, `SGLang`, Grace-Blackwell (`GB200`)**:
   - *Mechanism*: Unified-memory server nodes (`GH200`/`GB200` NVLink-C2C, AMD MI300A) share host+GPU page tables; strict memory-space pool tagging (`mlx #4868`) prevents accidental C2C/PCIe cache poisoning (**80×** cliff), and `qmv_mma` ($M=3..16$, **2.89×**) bridges weight-only quantized small-batch decode without dequantizing tiles.
7. **`TensorRT-Edge-LLM` Softmax-Mass-Share Hybrid Sparse Gate ($r = m/s < 0.3$), Pre-Engine mRoPE DART Visual Pruning (`2add2e29`), & GPU `DDTree` + Draft Vocab Truncation (`f98267ff`) -> `FlashInfer`, `vLLM`, `SGLang`**:
   - *Mechanism*:
     - **Critical Guard for `FlashInfer #2477` Skip-Softmax**: Never enable tile-skipping sparse softmax on hybrid linear+attention models (`Qwen3.5/3.8`, `Gemma4`) without running Edge-LLM's offline **softmax-mass-share check ($r = m/s < 0.3$)**—otherwise diffuse global retrieval layers lose 50% probability mass and drop **-18.2 LongBench pts**!
     - **DART Pre-Prefill Visual Pruning**: Pruning 25–50% redundant visual tokens via negative-cosine pivot selection while **preserving original uncompacted 3D mRoPE coordinates** yields **1.32×–1.95× lossless VLM prefill speedup** in `vLLM`/`SGLang` EPD Vision Encoder pools (`#12263`) *before* network transfer!
     - **Universal `DDTree` + 64K Draft Vocab + Deterministic CFG Token Grafting (`471d34d6`)**: Adding 2-stage GPU log-prob tree pruning (`+11–42%` acceptance length), truncating draft `lm_head` to top-64K frequent tokens (`+4%` free speed, target verify preserves exactness), and grafting forced JSON punctuation tokens (`": "`, `"},`) into verification trees boosts every server spec-decode pipeline.
8. **`TensorFold` Unread Non-Final Prompt Chunk Last-Layer Early Exit (`#2941`) + Next-Layer Router Forecast (`FSR`) -> `vLLM` & `SGLang` Chunked Prefill & Host-Tiered MoE**:
   - *Mechanism*: In chunked prefill (`chunk_end < prompt_len`), whenever `prompt_logprobs=False` and no drafter taps the final layer (even `DFlash` only taps intermediate layers!), **skip the final transformer layer's `o_proj`, MoE/MLP, final RMSNorm, and `lm_head`**—saving **3–11% TTFT** with bit-identical KV caches (`llama.cpp #33734` independently confirmed this for the final chunk's non-last tokens!). For host-DRAM-offloaded MoEs (`DeepSeek-V3/Kimi-K2` on fewer GPUs), forecasting layer $l+1$ expert routes from layer $l$ hidden states hides PCIe DMA latency behind layer $l$ compute.

---

### 2.3 Five "Beyond-SOTA" Composite Syntheses (Unbuilt in Any Single Runtime Today)

1. **The Zero-Recompute Reasoning KV Lifecycle** *(Synthesizing `mlx-lm #911` + `vLLM #43797` + `LiteRT-LM c3724b0d9e` + `SGLang #30393`)*:
   - Pin a zero-cost trie/checkpoint reference right before `<think>`; mark all KV pages allocated between `<think>` and `</think>` as `EPHEMERAL_TRACE` (never offloaded to L2 DRAM/NVMe); fire the streaming EOS token to the client immediately; then schedule an idle-priority background micro-prefill from the pre-`<think>` checkpoint over *only* the visible answer tokens (co-updating draft EAGLE/DFlash KV sidecars). Result: **0 wasted PCIe offload, immediate memory reclamation of 8K–32K CoT traces, and 100% warm prefix + warm drafter hit on the next turn.**
2. **Entropy- & Context-Priced Hybrid Speculative Engine** *(Synthesizing `TensorRT-Edge-LLM` + `vLLM #47808/#52816` + `TensorFold` + `llama.cpp #31669`)*:
   - Dynamically select or blend `EAGLE-4` (when rolling acceptance entropy is low: code/SQL/JSON) vs 1-pass `DFlash2` (when entropy is higher or memory BW is saturated), graft deterministic `XGrammar` tokens (read zero-copy via `UVA` `#71717`) into free tree branches, prune candidates on GPU via `DDTree`, size tree width via `vLLM`'s profiled `tok/ms` survival-product curve *penalized by `TensorFold`'s context-length KV-bandwidth term*, and verify hybrid GDN/Mamba layers via read-only ancestor masks + accepted-chain vector replay.
3. **Virtual-Memory Unified Hybrid Arena with Tiered Codebook KV** *(Synthesizing `vLLM #56492` + `SGLang #14792/#20283` + `ExecuTorch #19866` + `llama.cpp #32309`)*:
   - Reserve one `cuMemMap` / VMM virtual arena post-CUDA-graph capture; allocate `[N, HV, V, K]` GDN states, shared-prefix-reclaimable FP16 SWA rings, and `TQ4` (4-bit codebook + FP16 L2 norm) or Walsh-Hadamard `FP8` full-attention KV pages from one logical-counter-only `ChainAllocator` (0 cross-TP event syncs), with mandatory `_zero_kv_blocks_kernel` scrubbing on recurrent$\to$attention page transitions.
4. **Predictive In-Graph Out-of-Core MoE Streaming** *(Synthesizing `TensorFold FSR` + `llama.cpp #33963/#30966` + `SGLang #9660`)*:
   - Serve 400B–1T MoEs on single workstations or small GPU pods with **zero accuracy loss**: run `TensorFold`'s C3 hidden-state router forecast one layer ahead to trigger coalesced 8 MiB `io_uring` `O_DIRECT` NVMe->pinned-DRAM prefetches; manage VRAM slots via `llama.cpp`'s bit-exact 8-bucket `ClassLRU` inside the captured GPU graph; route a calibrated fraction $F$ of cache-miss experts to AMX/SME CPU threads (`--moe-cache-cpu-share`) while GPU computes hits and overlaps per-tile `SBO` reductions.
5. **Self-Proving Autonomous Kernel Optimization Loop** *(Synthesizing `TensorFold` + `TensorRT-Edge-LLM` + `llama.cpp #32365`)*:
   - An AI coding agent optimizing any runtime executes a closed-loop pipeline: (1) `nsys` union-of-stream-intervals roofline bound (abort if ceiling `<3%`), (2) 4-layer teacher-forced `cosine + norm_ratio + state_cosine` check in `<60s`, (3) 5-Gate Contract with planted red controls + offline ELF/SASS/PDL/spill regression audit under `setarch -R`, and (4) locked-clock interleaved `ABBA` benchmark asserting `token_sha256` parity and `edgellm_cuda_check` zero-allocation/zero-sync hot-path invariants.

---

## 3. Cohesive Two-Tier Skill Suite Architecture for `inference-runtime-skills`

### 3.1 Architectural Design Principles
1. **Strict Two-Tier Separation (`Router` + `Common` + `Platforms`)**:
   - **`skills/router/` (`1` skill)** classifies runtime bottlenecks (`Regimes A–F`), probes hardware ISA & UMA memory quadrants (`Q1–Q4`), and dispatches to the minimal `Common + Platform` skill pair (`scripts/route.py`).
   - **`skills/common/<skill>/` (`14` skills)** owns **hardware-agnostic physical laws, mathematical crossovers, state machines, memory/KV/agent schedulers, and verification contracts**, linking into `skills/platforms/` for vendor-specific lowering.
   - **`skills/platforms/<track>/<skill>/` (`12` skills across `7` mutually exclusive tracks)** owns **ISA/microarchitecture tile rules, compiler/driver traps, hardware intrinsics, OS/IOMMU virtual-memory physics, and collective transport primitives** across:
     1. `cuda-nvidia` (`3` skills)
     2. `apple-silicon-metal` (`2` skills)
     3. `amd-rocm-hip` (`1` skill)
     4. `vulkan-intel-xpu-webgpu` (`2` skills)
     5. `mobile-npu-arm-cpu` (`2` skills)
     6. `x86-cpu` (`1` skill)
     7. `host-os-storage-io` (`1` skill)
2. **Checked-In Flat Agent Mirror (`.agents/skills/`)**: All `27` canonical skills under `skills/` are mirrored 1:1 into `.agents/skills/<slug>/` via `python scripts/install_skills.py --target-repo . --agent codex --mode copy` for zero-config discovery.
3. **Progressive Context Disclosure**: Every `SKILL.md` stays strictly within `50–320` lines (`<= 3,500` est tokens) with 6 required `##` sections, pure-mechanism guidance (zero user-facing framework CLI flags), `surprise_score` / `effectiveness_score` metadata, on-demand `references/*.md` matrices, and stdlib-only Python 3.10+ `scripts/*.py`.

---

### 3.2 Complete Live Repository Directory Layout (`36` Skills · `14` Engines)

```text
inference-runtime-skills/
├── README.md                                                                # Architecture, 14-engine coverage, 36-skill dashboards & quickstart
├── AGENTS.md                                                                # Fast 6-regime router (A-F), First 20 Minutes, 7 laws & 36-skill map
├── .agents/skills/                                                          # Checked-in flat 36-skill discovery mirror + catalog README.md
├── docs/checklists/                                                         # 13 device, scenario, lifecycle, hardening, attention & profiling playbooks
├── archived/                                                                # Superseded point-in-time review snapshots (archived/README.md)
├── scripts/
│   ├── route.py                                                             # Deterministic JSON skill router (--vendor/--uma/--symptom)
│   ├── trace_to_route.py                                                    # Cold interval-union JSON trace adapter -> route.py
│   ├── safetensors_header_fuzz.py                                           # 40-class malformed container/header fuzz corpus generator (G20)
│   ├── validate_repo.py                                                     # Frontmatter, section, link, ratings, mirror & script gate
│   └── install_skills.py                                                    # Installer/syncer (--target-repo, --agent, --skill, --mode copy)
└── skills/
    ├── surprise_scores.json                                                 # Canonical 36-skill surprise & effectiveness dataset (S1-S4, E1-E4)
    ├── router/
    │   ├── SKILL.md                                                         # First 20 Minutes, UMA quadrant & bottleneck decision router
    │   ├── references/genai-perf-primer-for-novices.md                      # Zero-to-productive GenAI roofline, KV, quant & hardware primer
    │   ├── references/capacity-and-roofline-feasibility-worksheet.md        # Pre-coding 3-weight-byte, KV/state & roofline sizing worksheet
    │   ├── references/runtime-subsystem-map-and-build-order.md              # 11-stage from-scratch engine subsystem build order
    │   ├── references/model-architecture-to-engine-atlas.md                 # Checkpoint config.json -> engine block/shape/lifetime atlas
    │   ├── references/kernel-engineering-101.md                             # Scalar oracle -> SIMD/warp -> SRAM tiling -> online softmax lab
    │   ├── references/beyond-sota-composites.md                             # Composites 1-8 + Wave 3-7 Chimera designs D1-D10
    │   └── scripts/{detect_hardware_and_runtime.py,inference_budget.py}     # Host topology probe + roofline/memory feasibility planner
    │
    ├── common/                                                              # TIER 1: Universal Runtime, Lifecycle, Serving & Verification (23)
    │   ├── m-regime-matmul-and-quant-ladders/                               # 4-tier M-dispatch, W4A4>=1024 gate, bsums, scale palettes + advisor
    │   ├── adaptive-speculative-decoding/                                   # EAGLE-3/4 vs DFlash2, DDTree, (B,L_kv) survival, diffusion LLMs + advisor
    │   ├── hybrid-recurrent-and-sparse-attention/                           # Read-only ancestor GDN/SSM verify, fill(0) law, MLA absorb, r=m/s<0.3
    │   ├── radix-kv-prefix-and-swa-caching/                                 # Bidirectional radix trim, 3-phase <think> KV, SWA rings, mRoPE DART
    │   ├── memory-arbitration-elastic-kv-and-expert-tiering/                # Marginal s/B shadow pricing, PooledKv VMM cells, 2MiB donation + advisor
    │   ├── kv-quantization-and-tail-accuracy/                               # Walsh-Hadamard SealKV/TQ4, K8V4, log2(v_scale) int PV, vendor FP8 gate
    │   ├── attention-kernel-scheduling-and-split-kv/                        # VEC vs MMA decode, Split-KV, 1xTF32->3xTF32 & LSA indexers, reverse-K MLA
    │   ├── zero-bubble-async-pipeline-and-sampling/                         # Step t+1 FutureMap/async_eval, non-final chunk peel, O(V) radix top-k
    │   ├── moe-routing-and-out-of-core-streaming/                           # 3-regime Zipf sort gate, N24/48/72/80 tiles, T_wire FP32, CLOCK/ClassLRU
    │   ├── liveness-safe-graph-fusion-and-arenas/                           # 1.02x-RSS stream-repack-evict, view erasure, alloc_dep, 4-quadrant UMA
    │   ├── determinism-batch-invariance-and-autotuning/                     # Associative int32 Split-K, fixed_split_size, ROTATION_LAYERS>=4, ALU unpack
    │   ├── five-gate-verification-and-negative-results/                     # 5-Gate contract, Gates G1-G21, negative-result ledger + dual_accuracy_gate.py
    │   ├── multi-agent-program-scheduling-and-tool-wait-kv/                 # 4-regime tool-wait KV, Offload-First, PLAS/ATLAS DAG, Cascade fan-out + advisor
    │   ├── multi-model-residency-lora-and-sleep-wake/                       # Rank-bucketed LoRA/TTA, Cake MoE, VMM sleep/wake, GDSF, Cache Bridge + advisor
    │   ├── multimodal-vision-audio-and-ple-disaggregation/                  # Salted ViT cache, ANE/GPU, 3D-mRoPE DART, flow-matching/TTS, PLE + advisor
    │   ├── new-model-bring-up-and-golden-parity/                            # B0-B9 bring-up ladder, leftover-weight refusal, G16 + diff_inference_trace.py
    │   ├── tokenizer-template-and-streaming-text-io/                        # Pre-tokenizer fingerprints, UTF-8/stop/tool frontiers, FIM, G15 + selftest
    │   ├── positional-encoding-and-numerical-stability/                     # NORM/NEOX/YaRN/LongRoPE/mRoPE, FP64 Cody-Waite phase, softcap, G17 + probe
    │   ├── offline-quantization-and-calibration/                            # imatrix/AWQ/GPTQ/EXL3/SplitCal, multilingual/code cal, Pareto BPW, G18 + planner
    │   ├── serving-loop-admission-and-request-lifetimes/                    # Credit admission, SSE coalescing, 5-state fence lease drain, G19 + simulator
    │   ├── cluster-pd-and-epd-disaggregation/                               # P/D & E/P/D wire crossover vs chunked prefill, TP_P!=TP_D, G21 + advisor
    │   ├── constrained-decoding-and-logit-processors/                       # Left-factored JSON/EBNF, UTF-8 byte masks, <tool_call> scope, tree penalties
    │   └── embedding-rerank-and-pooling-serving/                            # LAST/MEAN/CLS/RANK pooling, left-pad EOS, MRL crop+L2, zero-KV prefill + probe
    │
    └── platforms/                                                           # TIER 2: Hardware, ISA, Driver & OS Lowering Skills (12 across 7 tracks)
        ├── cuda-nvidia/
        │   ├── blackwell-sm100-vs-sm120-kernels/                            # SM100/110 tcgen05+TMEM vs SM120/121 mma.sync, NVML FP32-acc, lop3 W4A16
        │   ├── cuda-graphs-pdl-and-virtual-kv/                              # 512-node graphs, SASS ACQBULK PDL audit, cuMemMap KV + audit_ptx_pdl_and_spills.py
        │   └── sub-20us-pcie-roce-and-nvswitch-collectives/                 # 64B PCIe BAR1 flags, 4-chunk CE ring, NVLS multimem.red + Lamport, RoCE FP4
        ├── apple-silicon-metal/
        │   ├── metal-simdgroup-nax-and-quant-kernels/                       # qmv_mma/qmv_nax, 512B F8 LUT, 2-pass GQA qmul, Neumann GDN, M1/M2 vs M3-M5
        │   └── unified-memory-residency-and-command-encoders/               # <=32 sharded MTLResidencySets, untracked encoders, LDAXR/WFE, TB5 jaccl RDMA
        ├── amd-rocm-hip/
        │   └── rdna-cdna-wmma-and-vgpr-discipline/                          # gfx1151/gfx1201/CDNA3-4: 0-bit IU8 WMMA, RDNA4 BF16 1-ULP guard, 0-spill gate
        ├── vulkan-intel-xpu-webgpu/
        │   ├── vulkan-coopmat-command-batching-and-tp/                      # Vulkan 1.3/1.4 coopmat, 128-dispatch batch, RADV/WC workarounds, 200us spin TP
        │   └── intel-xe2-sycl-and-webgpu-streaming/                         # Xe2 (rows,heads,slices) L2 grid + 16-subgroup merge, 27b DPAS, WebGPU 4MiB/mapAsync
        ├── mobile-npu-arm-cpu/
        │   ├── heterogeneous-npu-disaggregation-and-zero-copy/              # NPU prefill + GPU/CPU decode, 30x cache, prime shapes, AHardwareBuffer, COW guard
        │   └── arm-kleidiai-sme-sve-and-big-little-scheduling/              # smidr_el1 SMCU cap, KleidiAI 8da4w + 408/577 FHT, SVE Q5_K, big/prime pinning
        ├── x86-cpu/
        │   └── x86-avx512-amx-numa-and-hybrid-moe/                          # AVX2/VNNI/AVX-512/AMX M*-dispatch, Zen4/5 CCDs, M_e* hybrid MoE, AMX ViT + advisor
        └── host-os-storage-io/
            └── tiered-nvme-uma-and-os-vm-streaming/                         # Geometric NVMe ramp, io_uring/IOCP, APST, WDDM/RADV clamps, 100ms residency, UMA BW
```

---

### 3.3 How `Common` Skills Dispatch Into `Platform` Execution Tracks

```mermaid
flowchart TD
    Router["skills/router/SKILL.md\n(First 20 Minutes + Regimes A-F + UMA Triage)"]
    Common["23 Common Skills (skills/common/*)\nMatmul, Spec, Attention, KV/Radix, Hybrid, MoE,\nArbiter, Async, Graph, Bring-Up, Text I/O, RoPE, Quant,\nServing, P/D Disagg, Grammar, Embeddings, Multi-Agent/Model, Multimodal"]
    CUDA["platforms/cuda-nvidia (3)\nSM100 vs SM120, PDL/VMM, Sub-20us TP"]
    MTL["platforms/apple-silicon-metal (2)\nNAX/qmv_mma, <=32 ResidencySets, TB5"]
    HIP["platforms/amd-rocm-hip (1)\nIU8 WMMA, RDNA4 1-ULP, 0-Spill Gate"]
    VKX["platforms/vulkan-intel-xpu-webgpu (2)\ncoopmat, Xe2 L2 Grid/DPAS, WebGPU"]
    MOB["platforms/mobile-npu-arm-cpu (2)\nNPU Disagg, KleidiAI/SME Cap, DMA-BUF"]
    X86["platforms/x86-cpu (1)\nAVX-512/AMX, CCD/NUMA, M_e* Hybrid MoE"]
    OSIO["platforms/host-os-storage-io (1)\nDirect I/O, WDDM/UMA Clamps, NVMe"]
    Gate["five-gate-verification-and-negative-results\n(Gates G1-G21 + dual_accuracy_gate.py + ABBA)"]

    Router --> Common
    Common --> CUDA & MTL & HIP & VKX & MOB & X86 & OSIO
    CUDA & MTL & HIP & VKX & MOB & X86 & OSIO --> Gate
```

#### Concrete Common $\rightarrow$ Platform Dispatch Mapping Across All 36 Live Skills

| Common Skill (`skills/common/...`) | Universal Invariant Owned by Common | Primary Platform Counterparts (`skills/platforms/...`) |
|---|---|---|
| [`m-regime-matmul-and-quant-ladders`](../../skills/common/m-regime-matmul-and-quant-ladders/SKILL.md) | 4-tier $M$ ladder (`1`, `2..24`, `17..256`, `>256`), `W4A4` banned `<1024`, `bsums`, 16-bit palette | [`blackwell-sm100-vs-sm120-kernels`](../../skills/platforms/cuda-nvidia/blackwell-sm100-vs-sm120-kernels/SKILL.md), [`metal-simdgroup-nax-and-quant-kernels`](../../skills/platforms/apple-silicon-metal/metal-simdgroup-nax-and-quant-kernels/SKILL.md), [`rdna-cdna-wmma-and-vgpr-discipline`](../../skills/platforms/amd-rocm-hip/rdna-cdna-wmma-and-vgpr-discipline/SKILL.md), [`vulkan-coopmat-command-batching-and-tp`](../../skills/platforms/vulkan-intel-xpu-webgpu/vulkan-coopmat-command-batching-and-tp/SKILL.md), [`arm-kleidiai-sme-sve-and-big-little-scheduling`](../../skills/platforms/mobile-npu-arm-cpu/arm-kleidiai-sme-sve-and-big-little-scheduling/SKILL.md), [`x86-avx512-amx-numa-and-hybrid-moe`](../../skills/platforms/x86-cpu/x86-avx512-amx-numa-and-hybrid-moe/SKILL.md) |
| [`adaptive-speculative-decoding`](../../skills/common/adaptive-speculative-decoding/SKILL.md) | EAGLE-3/4 vs 1-pass `DFlash2`, `DDTree`, $(B, L_{\text{kv}}, U(m))$ pricing, EMA breaker | [`cuda-graphs-pdl-and-virtual-kv`](../../skills/platforms/cuda-nvidia/cuda-graphs-pdl-and-virtual-kv/SKILL.md), [`intel-xe2-sycl-and-webgpu-streaming`](../../skills/platforms/vulkan-intel-xpu-webgpu/intel-xe2-sycl-and-webgpu-streaming/SKILL.md), [`heterogeneous-npu-disaggregation-and-zero-copy`](../../skills/platforms/mobile-npu-arm-cpu/heterogeneous-npu-disaggregation-and-zero-copy/SKILL.md) |
| [`hybrid-recurrent-and-sparse-attention`](../../skills/common/hybrid-recurrent-and-sparse-attention/SKILL.md) | Read-only ancestor GDN/Mamba verify, `fill(0)` reset, `L==1` MLA absorb, $r=m/s<0.30$ | [`metal-simdgroup-nax-and-quant-kernels`](../../skills/platforms/apple-silicon-metal/metal-simdgroup-nax-and-quant-kernels/SKILL.md), [`rdna-cdna-wmma-and-vgpr-discipline`](../../skills/platforms/amd-rocm-hip/rdna-cdna-wmma-and-vgpr-discipline/SKILL.md), [`cuda-graphs-pdl-and-virtual-kv`](../../skills/platforms/cuda-nvidia/cuda-graphs-pdl-and-virtual-kv/SKILL.md) |
| [`radix-kv-prefix-and-swa-caching`](../../skills/common/radix-kv-prefix-and-swa-caching/SKILL.md) & [`kv-quantization-and-tail-accuracy`](../../skills/common/kv-quantization-and-tail-accuracy/SKILL.md) | Bidirectional radix trim, 3-phase `<think>` KV, Hadamard `SealKV`/`TQ4`/`K8V4`, `log2(v_scale)` PV, vendor FP8 gate | [`cuda-graphs-pdl-and-virtual-kv`](../../skills/platforms/cuda-nvidia/cuda-graphs-pdl-and-virtual-kv/SKILL.md), [`metal-simdgroup-nax-and-quant-kernels`](../../skills/platforms/apple-silicon-metal/metal-simdgroup-nax-and-quant-kernels/SKILL.md), [`rdna-cdna-wmma-and-vgpr-discipline`](../../skills/platforms/amd-rocm-hip/rdna-cdna-wmma-and-vgpr-discipline/SKILL.md) |
| [`attention-kernel-scheduling-and-split-kv`](../../skills/common/attention-kernel-scheduling-and-split-kv/SKILL.md) | Scalar/VEC vs MMA decode, occupancy Split-KV, `1xTF32->3xTF32` & `LSA` indexers, zero-$V$ reverse-$K$ MLA | [`blackwell-sm100-vs-sm120-kernels`](../../skills/platforms/cuda-nvidia/blackwell-sm100-vs-sm120-kernels/SKILL.md), [`intel-xe2-sycl-and-webgpu-streaming`](../../skills/platforms/vulkan-intel-xpu-webgpu/intel-xe2-sycl-and-webgpu-streaming/SKILL.md), [`metal-simdgroup-nax-and-quant-kernels`](../../skills/platforms/apple-silicon-metal/metal-simdgroup-nax-and-quant-kernels/SKILL.md) |
| [`memory-arbitration-elastic-kv-and-expert-tiering`](../../skills/common/memory-arbitration-elastic-kv-and-expert-tiering/SKILL.md) & [`moe-routing-and-out-of-core-streaming`](../../skills/common/moe-routing-and-out-of-core-streaming/SKILL.md) | Marginal `s/B` shadow pricing, `PooledKv` VMM cells, 3-regime MoE sort, `N24/48/72/80`, `T_wire` FP32, `CLOCK`/`ClassLRU` | [`tiered-nvme-uma-and-os-vm-streaming`](../../skills/platforms/host-os-storage-io/tiered-nvme-uma-and-os-vm-streaming/SKILL.md), [`x86-avx512-amx-numa-and-hybrid-moe`](../../skills/platforms/x86-cpu/x86-avx512-amx-numa-and-hybrid-moe/SKILL.md), [`sub-20us-pcie-roce-and-nvswitch-collectives`](../../skills/platforms/cuda-nvidia/sub-20us-pcie-roce-and-nvswitch-collectives/SKILL.md), [`unified-memory-residency-and-command-encoders`](../../skills/platforms/apple-silicon-metal/unified-memory-residency-and-command-encoders/SKILL.md) |
| [`zero-bubble-async-pipeline-and-sampling`](../../skills/common/zero-bubble-async-pipeline-and-sampling/SKILL.md) & [`liveness-safe-graph-fusion-and-arenas`](../../skills/common/liveness-safe-graph-fusion-and-arenas/SKILL.md) | Step $t+1$ before $t$ readback, non-final chunk peel, `1.02x`-RSS repack, `alloc_dep`, 4-quadrant UMA | [`cuda-graphs-pdl-and-virtual-kv`](../../skills/platforms/cuda-nvidia/cuda-graphs-pdl-and-virtual-kv/SKILL.md), [`unified-memory-residency-and-command-encoders`](../../skills/platforms/apple-silicon-metal/unified-memory-residency-and-command-encoders/SKILL.md), [`vulkan-coopmat-command-batching-and-tp`](../../skills/platforms/vulkan-intel-xpu-webgpu/vulkan-coopmat-command-batching-and-tp/SKILL.md), [`heterogeneous-npu-disaggregation-and-zero-copy`](../../skills/platforms/mobile-npu-arm-cpu/heterogeneous-npu-disaggregation-and-zero-copy/SKILL.md) |
| [`determinism-batch-invariance-and-autotuning`](../../skills/common/determinism-batch-invariance-and-autotuning/SKILL.md) & [`five-gate-verification-and-negative-results`](../../skills/common/five-gate-verification-and-negative-results/SKILL.md) | Associative `int32` Split-K, `ROTATION_LAYERS >= 4`, ALU bit-unpack, 5-Gate Contract + `G1–G14` | [`cuda-graphs-pdl-and-virtual-kv`](../../skills/platforms/cuda-nvidia/cuda-graphs-pdl-and-virtual-kv/SKILL.md) (`audit_ptx_pdl_and_spills.py`), [`rdna-cdna-wmma-and-vgpr-discipline`](../../skills/platforms/amd-rocm-hip/rdna-cdna-wmma-and-vgpr-discipline/SKILL.md), [`x86-avx512-amx-numa-and-hybrid-moe`](../../skills/platforms/x86-cpu/x86-avx512-amx-numa-and-hybrid-moe/SKILL.md) |
| [`multi-agent-program-scheduling-and-tool-wait-kv`](../../skills/common/multi-agent-program-scheduling-and-tool-wait-kv/SKILL.md) & [`multi-model-residency-lora-and-sleep-wake`](../../skills/common/multi-model-residency-lora-and-sleep-wake/SKILL.md) | Tool-wait Soft-Hold + async offload ($\rho_{\text{eff}}<1$), `PLAS` DAG, salted keys (`G9`), Multi-LoRA, VMM sleep/wake, `Cache Bridge` | [`cuda-graphs-pdl-and-virtual-kv`](../../skills/platforms/cuda-nvidia/cuda-graphs-pdl-and-virtual-kv/SKILL.md), [`tiered-nvme-uma-and-os-vm-streaming`](../../skills/platforms/host-os-storage-io/tiered-nvme-uma-and-os-vm-streaming/SKILL.md), [`unified-memory-residency-and-command-encoders`](../../skills/platforms/apple-silicon-metal/unified-memory-residency-and-command-encoders/SKILL.md) |
| [`multimodal-vision-audio-and-ple-disaggregation`](../../skills/common/multimodal-vision-audio-and-ple-disaggregation/SKILL.md) | Salted `VisionFeatureCache` + lease eviction, bimodal phone ANE vs Mac GPU ViT, 3D-mRoPE DART pruning, chunked audio/Codec-AR/flow-matching overlap, host/SSD PLE gather (`G14`) | [`heterogeneous-npu-disaggregation-and-zero-copy`](../../skills/platforms/mobile-npu-arm-cpu/heterogeneous-npu-disaggregation-and-zero-copy/SKILL.md), [`unified-memory-residency-and-command-encoders`](../../skills/platforms/apple-silicon-metal/unified-memory-residency-and-command-encoders/SKILL.md), [`x86-avx512-amx-numa-and-hybrid-moe`](../../skills/platforms/x86-cpu/x86-avx512-amx-numa-and-hybrid-moe/SKILL.md), [`tiered-nvme-uma-and-os-vm-streaming`](../../skills/platforms/host-os-storage-io/tiered-nvme-uma-and-os-vm-streaming/SKILL.md) |
| [`new-model-bring-up-and-golden-parity`](../../skills/common/new-model-bring-up-and-golden-parity/SKILL.md) & [`positional-encoding-and-numerical-stability`](../../skills/common/positional-encoding-and-numerical-stability/SKILL.md) | `B0–B9` bring-up ladder, leftover-weight refusal (`G16`), `NORM`/`NEOX`/`YaRN`/`LongRoPE`/`mRoPE` layouts, FP64 Cody-Waite phase reduction (`G17`), FP16/softcap guards | [`vulkan-coopmat-command-batching-and-tp`](../../skills/platforms/vulkan-intel-xpu-webgpu/vulkan-coopmat-command-batching-and-tp/SKILL.md), [`metal-simdgroup-nax-and-quant-kernels`](../../skills/platforms/apple-silicon-metal/metal-simdgroup-nax-and-quant-kernels/SKILL.md), [`rdna-cdna-wmma-and-vgpr-discipline`](../../skills/platforms/amd-rocm-hip/rdna-cdna-wmma-and-vgpr-discipline/SKILL.md) |
| [`tokenizer-template-and-streaming-text-io`](../../skills/common/tokenizer-template-and-streaming-text-io/SKILL.md) & [`constrained-decoding-and-logit-processors`](../../skills/common/constrained-decoding-and-logit-processors/SKILL.md) | Pre-tokenizer regex fingerprinting, UTF-8 hold-back, $O(1)$ frontier stop/tool cursors (`G15`), left-factored EBNF/JSON schemas, speculative-ancestry penalties | [`zero-bubble-async-pipeline-and-sampling`](../../skills/common/zero-bubble-async-pipeline-and-sampling/SKILL.md) (UVA bitmask overlap), [`intel-xe2-sycl-and-webgpu-streaming`](../../skills/platforms/vulkan-intel-xpu-webgpu/intel-xe2-sycl-and-webgpu-streaming/SKILL.md) |
| [`offline-quantization-and-calibration`](../../skills/common/offline-quantization-and-calibration/SKILL.md) & [`embedding-rerank-and-pooling-serving`](../../skills/common/embedding-rerank-and-pooling-serving/SKILL.md) | Multilingual/code `imatrix`/`AWQ`/`GPTQ`/`EXL3`/`SplitCal`, Lagrange Pareto BPW (`G18`), `LAST`/`MEAN`/`CLS`/`RANK` pooling, left-pad EOS, `MRL` crop+L2, zero-KV prefill | [`m-regime-matmul-and-quant-ladders`](../../skills/common/m-regime-matmul-and-quant-ladders/SKILL.md), [`arm-kleidiai-sme-sve-and-big-little-scheduling`](../../skills/platforms/mobile-npu-arm-cpu/arm-kleidiai-sme-sve-and-big-little-scheduling/SKILL.md), [`x86-avx512-amx-numa-and-hybrid-moe`](../../skills/platforms/x86-cpu/x86-avx512-amx-numa-and-hybrid-moe/SKILL.md) |
| [`serving-loop-admission-and-request-lifetimes`](../../skills/common/serving-loop-admission-and-request-lifetimes/SKILL.md) & [`cluster-pd-and-epd-disaggregation`](../../skills/common/cluster-pd-and-epd-disaggregation/SKILL.md) | Multi-resource credit admission, SSE delta coalescing, 5-state fence-drained slot leases (`G19`), `P/D` & `E/P/D` wire crossover vs chunked prefill & `TP_P != TP_D` (`G21`) | [`sub-20us-pcie-roce-and-nvswitch-collectives`](../../skills/platforms/cuda-nvidia/sub-20us-pcie-roce-and-nvswitch-collectives/SKILL.md), [`cuda-graphs-pdl-and-virtual-kv`](../../skills/platforms/cuda-nvidia/cuda-graphs-pdl-and-virtual-kv/SKILL.md), [`unified-memory-residency-and-command-encoders`](../../skills/platforms/apple-silicon-metal/unified-memory-residency-and-command-encoders/SKILL.md) |

---

### 3.4 Canonical Stdlib CLI Scripts (`scripts/` & `skills/**/scripts/`)

All bundled diagnostic, routing, and verification tools use **Python 3.10+ standard library only** and support `--help` and `--self-test`:

1. `scripts/route.py` & `skills/router/scripts/detect_hardware_and_runtime.py`: Deterministic `(vendor, driver, uma, arch, model_features, os, symptom)` JSON router (including `surprise_score` / `effectiveness_score`) and live host GPU/CPU/NPU/OS topology probe.
2. `scripts/validate_repo.py` & `scripts/install_skills.py`: Repository validator (enforcing frontmatter, sections, `surprise_scores.json` parity, `.agents/skills` mirror parity, internal Markdown links/anchors, and script `--help`/`--self-test`) and flat-mirror installer (`--target-repo . --agent codex --mode copy`).
3. `skills/common/m-regime-matmul-and-quant-ladders/scripts/matmul_regime_advisor.py`: Recommends 4-tier $M$-regime kernel family, `(B_M, B_N)` tile, `Split-K`, and `W4A16` vs `W4A8` vs `W4A4` (`M >= 1024`) path.
4. `skills/common/adaptive-speculative-decoding/scripts/spec_decode_advisor.py`: Prices EAGLE-3/4 vs 1-pass `DFlash2`, context/batch/MoE-coupled tree width, and EMA circuit-breaker thresholds.
5. `skills/common/memory-arbitration-elastic-kv-and-expert-tiering/scripts/memory_arbiter_advisor.py`: Solves marginal `s/B` shadow-price memory arbitration and hysteresis across active KV, MoE experts, prefix caches, and sleeping models.
6. `skills/common/five-gate-verification-and-negative-results/scripts/dual_accuracy_gate.py`: Canonical Gate 3 accuracy evaluator (`--tier {lossless,quantized,aggressive_lowbit}`) checking cosine similarity, L2 norm ratio, `KL p99`, and storage-noise RMSE ratio.
7. `skills/common/multi-agent-program-scheduling-and-tool-wait-kv/scripts/agent_scheduler_and_kv_advisor.py`: Evaluates tool-wait KV load factor $\rho_{\text{eff}}$, 4-regime hold/offload crossover $T^*$, and Cascade fan-out threshold $P^*$.
8. `skills/common/multi-model-residency-lora-and-sleep-wake/scripts/multi_model_agent_advisor.py`: Evaluates VMM sleep/wake ski-rental threshold $\tau_{\text{sleep}}$, `GDSF` residency scores, Green Context co-residency gain $G$, and `Cache Bridge` viability.
9. `skills/platforms/cuda-nvidia/cuda-graphs-pdl-and-virtual-kv/scripts/audit_ptx_pdl_and_spills.py`: Offline static PTX + SASS (`cuobjdump --dump-sass`) auditor verifying `0` register spills, `griddepcontrol.wait` / `ACQBULK` presence, and `0` tainted `LDG` / `LDG.E.CONSTANT` loads hoisted above `ACQBULK`.
10. `skills/platforms/x86-cpu/x86-avx512-amx-numa-and-hybrid-moe/scripts/x86_cpu_moe_and_numa_advisor.py`: Evaluates x86-64 ISA dispatch (`AVX2`/`AVX-VNNI`/`AVX-512`/`AMX` $M^*_{\text{AMX}}$), `VPMADDUBSW` saturation bounds, CCD/NUMA/P-core pinning & `shm_allreduce` TP vs EP, hybrid GPU+x86 MoE $M_e^*$ + $L/(L+kR)$ makespan, and `AMX-BF16` `ViT` + host `PLE` placement.
11. `skills/platforms/apple-silicon-metal/metal-simdgroup-nax-and-quant-kernels/scripts/apple_metal_mlx_and_uma_advisor.py`: Evaluates Apple `g13..g18` `qmv_mma`/`qmm_int_nax` & `[64, 4E)` MoE `MoeMega` dispatch, UMA `MTLResidencySet` sharding + `F_NOCACHE` `pread` streaming, fused `RHT-INT8` `log2(v_scale)` KV, bimodal ANE vs GPU `ViT`, and TB5 `jaccl` $\alpha^*$.
12. `skills/common/multimodal-vision-audio-and-ple-disaggregation/scripts/multimodal_and_ple_advisor.py`: Evaluates `ViT` disaggregation, bimodal ANE vs GPU routing, salted `VisionFeatureCache` rent vs rewarm, 3D-mRoPE DART pruning, chunked audio/Codec-AR streaming TTS overlap, and host/SSD `PLE` row-gather sizing.
13. `skills/router/scripts/inference_budget.py` & `scripts/trace_to_route.py`: Computes 3-tier weight/KV/GDN/arena feasibility + roofline ceilings (`inference_budget.py`) and converts cold interval-union profiler JSON traces into `route.py` classifications (`trace_to_route.py`).
14. `skills/common/new-model-bring-up-and-golden-parity/scripts/diff_inference_trace.py` & `scripts/safetensors_header_fuzz.py`: Shape-verified JSONL layer-by-layer parity bisector (`G16`) and 40-class malformed container/header fuzz generator (`G20`).
15. `stream_text_io_selftest.py`, `rope_layout_probe.py`, `bpw_budget_planner.py`, `serving_admission_and_lease_sim.py`, `pd_disaggregation_advisor.py`, `grammar_and_penalty_probe.py`, & `embedding_and_rerank_probe.py`: Self-testing stdlib probes and planners backing Gates `G15`, `G17`, `G18`, `G19`, `G21`, constrained decoding, and `MRL`/pooling parity.

