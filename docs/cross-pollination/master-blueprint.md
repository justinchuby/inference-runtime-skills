# Master Cross-Runtime Synthesis & Beyond-SOTA Skill Blueprint

> **Wave 3 & Tip-of-`main` Update (14 Runtimes + Opus 5.5 Second Opinion)**: For the full 14-engine expansion adding **`trymirai/uzu`**, **`Basalt`** (`jesdga95/basalt` + `aesoteric-labs/basalt`), **`Strata`** (`Niko1221/Strata` + `RustingStudio/RustingStrata`), and **`magnitudedev/magnitude`**, plus the 5-part tip-of-`main` silent-baseline audit and `Claude Opus 5.5` adversarial critique (`B1..B15`, `N1..N5`, `G1..G8`, `D1..D5`), read [`wave3-14-runtime-synthesis.md`](wave3-14-runtime-synthesis.md) and [`opus-second-opinion-audit.md`](opus-second-opinion-audit.md) alongside this foundational 10-runtime blueprint.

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
| **Quantization Co-Design** | FP8 / MXFP4 / NVFP4 + TorchAO / Marlin / Cutlass | Marlin, CompressedTensors, FP8/NVFP4, MXFP4 | Fused `rmsnorm_fp4quant` (`1.74x`), `rope+fp8` (`5.7x`), Hopper `MXFP4xFP8` exp-fold (`#3738`) | SpinQuant Cayley + integer FHT (`408/577`, `2.6x` decode / `4.3x` prefill) + QNN `LPBQ` | `NVFP4` W4A4/W4A16, `IQ2_XXS` split planes (74B in 24GB), `--keep-last-layer-fp16` | 16-bit `(scale, bias)` palette dedup (`-7.19 GiB` `#2760`), `NVFP4_NZ5`, `EXL3`, 0-bit `IU8` WMMA | `block_q8_K.bsums[16]` (`#1684`), E8 `IQ1-4` + `imatrix`, LUT-free `TQ1_0`, Metal 256-entry `F8` LUT (`75x`) | Native affine/MXFP4/NVFP4 `QuantizedLinear` + layer-predicate mixed bits (`4.5–6.5 bpw`) | `INT4/INT8` per-channel/block + `fp16_fp32_accum` + quantized windowed PLE |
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
1. **Strict Two-Tier Separation (`Common` vs `Platforms`)**:
   - **`skills/common/<skill>/`** owns **hardware-agnostic physical laws, algorithms, state machines, mathematical transforms, memory/I/O architectures, and verification contracts**. Common skills never dump 500 lines of vendor-specific PTX, Metal Shading Language, or AMDGPU intrinsics inline—instead, they expose explicit **Platform Dispatch Hooks** pointing to exact sections in `skills/platforms/<platform>/SKILL.md`.
   - **`skills/platforms/<platform>/`** owns **ISA/microarchitecture tile rules, compiler/driver bugs, hardware intrinsics, OS/IOMMU unified-memory quirks, and collective transport primitives** for five mutually exclusive hardware families:
     1. `cuda-nvidia`
     2. `apple-silicon-metal`
     3. `amd-rocm-hip`
     4. `vulkan-intel-xpu-webgpu`
     5. `mobile-npu-arm-cpu`
2. **MECE Zero-Overlap Boundaries**: Every commit-backed lesson from all 10 runtimes maps to **exactly one** canonical skill home.
3. **Progressive Context Disclosure**: Every `SKILL.md` stays concise (`~200–350` lines: *When to Trigger, Diagnostic Signals, Core Procedures, Lethal Pitfalls, Platform Dispatch Table*), backed by deep `references/*.md` specs and executable standalone Python/shell diagnostic `scripts/*.py`.

---

### 3.2 Complete Repository Directory Layout (`inference-runtime-skills`)

```text
inference-runtime-skills/
├── README.md                                        # Suite overview, 10-runtime provenance & quickstart
├── skills/
│   ├── router/
│   │   ├── SKILL.md                                 # Entrypoint triage: bottleneck -> common + platform skills
│   │   └── scripts/
│   │       └── detect_hardware_and_runtime.py       # Probes GPU/CPU/NPU SKU, SM/arch, RAM/VRAM, OS IOMMU/page size
│   │
│   ├── common/                                      # TIER 1: Universal Algorithmic, Runtime & Verification Skills (10)
│   │   ├── roofline-and-validation-discipline/
│   │   │   ├── SKILL.md                             # Roofline union-of-intervals, 5-Gate Contract, ABBA, 4-layer gate
│   │   │   ├── references/
│   │   │   │   ├── five-gate-contract-spec.md       # Gates 1-5 + planted red controls + Higham gamma + 0xFF NaN poison
│   │   │   │   └── negative-results-catalog.md      # 25+ proven dead-ends across TensorFold, llama.cpp, vLLM, MLX
│   │   │   └── scripts/
│   │   │       ├── roofline_interval_audit.py       # Computes overlapped stream busy-union & Amdahl ceiling from trace JSON
│   │   │       ├── few_layer_quant_validator.py     # <60s teacher-forced cosine + norm_ratio + KV/state drift validator
│   │   │       └── abba_benchmark_harness.py        # Interleaved M1-B1-B2-M2 thermal/noise gate + token_sha256 verifier
│   │   │
│   │   ├── zero-bubble-host-device-overlap/
│   │   │   ├── SKILL.md                             # FutureMap token relay, diff-only block tables, async_eval, TTFT drain
│   │   │   └── references/
│   │   │       └── stream-hazards-and-gc.md         # WAR pool fences, record_stream, logprob sync traps, Python GC freeze
│   │   │
│   │   ├── matmul-m-regime-and-quant-codesign/
│   │   │   ├── SKILL.md                             # 4-tier M-regime ladder, bsums, scale-bias palette, SpinQuant FHT
│   │   │   ├── references/
│   │   │   │   ├── quant-formats-and-palettes.md    # NVFP4/NZ5, MXFP4, IQ1-4/E8, TQ1_0, 16-bit palette, outlier escapes
│   │   │   │   └── spinquant-integer-fht.md         # Cayley R1/R2 fusion + exact int32 FHT (408/577) without scale folding
│   │   │   └── scripts/
│   │   │       └── palette_redundancy_analyzer.py   # Audits unique (scale, bias) pairs & simulates 16-bit index RAM savings
│   │   │
│   │   ├── attention-mla-and-calibrated-sparsity/
│   │   │   ├── SKILL.md                             # GQA M-folding, MLA weight absorption, Cascade/POD, KV quant, Skip-Softmax
│   │   │   ├── references/
│   │   │   │   ├── mla-and-cascade-math.md          # W_UK/W_UV absorption crossover + base-2 online LSE tree merge
│   │   │   │   └── kv-quant-and-sparse-guards.md    # Hadamard rotation, TQ4 codebook, fused RoPE+FP8, r=m/s<0.3 gate
│   │   │   └── scripts/
│   │   │       └── softmax_mass_share_advisor.py    # Offline calibration gating skip-softmax on hybrid vs pure-attn models
│   │   │
│   │   ├── hybrid-kv-and-recurrent-state-arena/
│   │   │   ├── SKILL.md                             # Unified LCM/Chain arena, VMM KV, [N,HV,V,K] GDN, <think> KV lifecycle
│   │   │   └── references/
│   │   │       └── prefix-tries-and-checkpoints.md  # Bidirectional PromptTrie, COW Mamba Radix, dead-half ping-pong, NaN zeroing
│   │   │
│   │   ├── adaptive-speculative-decoding/
│   │   │   ├── SKILL.md                             # EAGLE-4 vs DFlash2 routing, DDTree, tok/ms+ctx gating, GDN replay, UVA CFG
│   │   │   ├── references/
│   │   │   │   ├── dflash2-ddtree-and-gating.md     # Bilinear chain selector, DDTree pruning, EMA survival budget, anti-flap
│   │   │   │   └── grammar-bitmasks-and-grafting.md # XGrammar/llguidance UVA read-once masks, rollback safety, token grafting
│   │   │   └── scripts/
│   │   │       └── spec_crossover_simulator.py      # Plots tok/ms across concurrency & context length from profile curves
│   │   │
│   │   ├── moe-routing-and-distributed-overlap/
│   │   │   ├── SKILL.md                             # Fused router, broadcast quant-scatter, N72/N80, SBO vs TBO, EPLB, TP/EP
│   │   │   └── references/
│   │   │       └── deterministic-moe-and-fabric.md  # FP32 ordered expert sum, wire-format local rounding, row reduce-scatter
│   │   │
│   │   ├── graph-fusion-and-static-memory-planning/
│   │   │   ├── SKILL.md                             # STRUCTURAL vs try_fuse, alloc_dep, AOT greedy arena, nop-view erasure
│   │   │   ├── references/
│   │   │   │   └── chunk-cropping-and-magic-primes.md # Unread non-final chunk last-layer skip + prime-factor shape rewrite
│   │   │   └── scripts/
│   │   │       └── liveness_arena_simulator.py      # Greedy-by-size SharedObject packer + fusion alias/lifetime verifier
│   │   │
│   │   ├── out-of-core-streaming-and-memory-tiers/
│   │   │   ├── SKILL.md                             # CLOCK/ClassLRU + router forecast, cpu-share, O_DIRECT/io_uring, 16KB mmap
│   │   │   └── references/
│   │   │       └── direct-io-and-container-spec.md  # 8MiB span rules, >1.2x RAM switch, SHA-256 weight dedup, slop buffer cache
│   │   │
│   │   └── multimodal-encoder-and-token-pruning/
│   │       ├── SKILL.md                             # mRoPE-preserving DART pruning, EPD disaggregation, lazy load-batch-evict
│   │       └── references/
│   │           └── conditional-heads-and-external-io.md # Per-head TTS/MTP signatures, external GPU buffers, PLE offload
│   │
│   └── platforms/                                   # TIER 2: Hardware-Backend Execution Skills (5)
│       ├── cuda-nvidia/
│       │   ├── SKILL.md                             # SM80/86/89/90/100/110/120/121/GB10/Thor kernels, PDL, Graphs, VMM, MegaMoE
│       │   ├── references/
│       │   │   ├── sm-arch-matrix-and-cutedsl.md    # tcgen05/TMEM vs mma.sync, 99KiB SM86/89 trap, NVML FP32-acc, .o JITLink
│       │   │   └── pdl-vmm-megamoe-and-pcie-tp.md   # PDL SASS rules, cuMemMap, Green Contexts, GIN/NVLS MegaMoE, PCIe AllReduce
│       │   └── scripts/
│       │       ├── check_pdl_sass_hazards.py        # Audits nvdisasm/cuobjdump for griddepcontrol.wait & hoisted ld.global.nc
│       │       └── audit_cubin_resources.py         # Parses ELF .nv.info for reg spills, SMEM limits & ASLR SASS determinism
│       │
│       ├── apple-silicon-metal/
│       │   ├── SKILL.md                             # M1-M6 (g13-g17 NAX), Steel/qmv_mma, untracked encoder, sharded ResidencySet
│       │   ├── references/
│       │   │   ├── metal-isa-and-nax-guards.md      # M1/M2 threadgroup cliff, M3+ Dynamic Caching, M5 NAX partial-sum & 10b P*V
│       │   │   └── metal-encoder-residency-rdma.md  # 256-entry F8 LUT, FP16 65504 guard, LDAXR/WFE wait, TB5 RDMA QoS, ANE limits
│       │   └── scripts/
│       │       └── audit_metal_threadgroup_limits.py # Compiles .metal across g13-g17 targets checking regs & maxThreadsPerTG
│       │
│       ├── amd-rocm-hip/
│       │   ├── SKILL.md                             # CDNA3 MFMA vs RDNA3/4 WMMA, 0-bit IU8 WMMA, Strix Halo iGPU & proxy TP
│       │   ├── references/
│       │   │   └── hip-wmma-apu-and-stream-traps.md # gfx1201 BF16 1-ULP drift, shared KV verify walk, mmap/integrated traps
│       │   └── scripts/
│       │       └── audit_hsaco_vgpr_occupancy.py    # Parses AMDGPU .note metadata for VGPR/SGPR spills & CU occupancy deltas
│       │
│       ├── vulkan-intel-xpu-webgpu/
│       │   ├── SKILL.md                             # Vulkan coopmat1/2 + 128-batch, Intel Xe2 SIMD8/SIMD16/DPAS, WebGPU async
│       │   ├── references/
│       │   │   ├── vulkan-coopmat-and-spirv-rules.md # GQA folding, 32-col Q4 repack, spec-constant spill, RADV 1D, 200us spin TP
│       │   │   └── intel-xe2-sycl-and-webgpu.md     # Xe2 27b DPAS model, L2 KV slice order, OpenVINO NPUW, WebGPU 4MiB/EM_ASYNC
│       │   └── scripts/
│       │       └── audit_zeinfo_and_spirv.py        # Inspects Intel .ze_info GRF spills & SPIR-V local-array scalarization
│       │
│       └── mobile-npu-arm-cpu/
│           ├── SKILL.md                             # QNN HTP, Hexagon HVX/HMX, NeuroPilot/EdgeTPU, ARM KleidiAI/SME, SoC QoS
│           ├── references/
│           │   ├── npu-boundary-and-vtcm-dma.md     # Metadata-gated HW PLE/KV/RoPE, 16MB QNN cap, VTCM ping-pong, F8 max-448
│           │   └── arm-kleidiai-sme-and-soc-qos.md  # smidr_el1 SMCU cap, SVE Q5_K, big.LITTLE/EcoQoS, fdinfo+PFNMAP RAM
│           └── scripts/
│               └── android_edge_mem_profiler.py     # Samples /proc/pid/fdinfo DMA-BUF + KGSL/Mali PFNMAP without smaps stalls
```

---

### 3.3 How `Common` Skills Dispatch Into `Platform-Specific` Execution Paths

Every `skills/common/<skill>/SKILL.md` ends with a structured **Platform Dispatch Contract** table so an agent or engineer first locks in the universal algorithmic design, then loads **only** the matching target platform skill(s) for hardware realization:

```mermaid
flowchart TD
    Router["skills/router/SKILL.md\n(Trace + Hardware Triage)"]
    Gate["skills/common/roofline-and-validation-discipline\n(>=3% Amdahl Gate + 5-Gate Contract + ABBA)"]
    Common["Target Common Skill(s)\ne.g. matmul-m-regime-and-quant-codesign\nor zero-bubble-host-device-overlap"]
    CUDA["platforms/cuda-nvidia\n(SM80-121, PDL, VMM, CuTe-DSL)"]
    MTL["platforms/apple-silicon-metal\n(M1-M6 NAX, Untracked Encoder, ResidencySet)"]
    HIP["platforms/amd-rocm-hip\n(CDNA/RDNA4, IU8 WMMA, Strix Halo)"]
    VKX["platforms/vulkan-intel-xpu-webgpu\n(coopmat, Xe2 DPAS/SIMD16, WebGPU)"]
    MOB["platforms/mobile-npu-arm-cpu\n(QNN/Hexagon, KleidiAI/SME, big.LITTLE)"]

    Router --> Gate --> Common
    Common -->|"NVIDIA GPU / Jetson / Spark"| CUDA
    Common -->|"macOS / iOS Apple Silicon"| MTL
    Common -->|"AMD Instinct / Radeon / APU"| HIP
    Common -->|"Cross-Vendor Vulkan / Arc / Browser"| VKX
    Common -->|"Android / Snapdragon / ARM CPU"| MOB
```

#### Concrete Common $\rightarrow$ Platform Dispatch Mapping Across All 10 Domains

| Common Skill (`skills/common/...`) | Universal Invariant Owned by Common | `cuda-nvidia` Dispatch | `apple-silicon-metal` Dispatch | `amd-rocm-hip` Dispatch | `vulkan-intel-xpu-webgpu` Dispatch | `mobile-npu-arm-cpu` Dispatch |
|---|---|---|---|---|---|---|
| **`zero-bubble-host-device-overlap`** | Encode step $t+1$ before $t$ host readback; `FutureMap` device token slot; drain TTFT between consecutive prefills | Dual CUDA streams + 512-node chunked CUDA Graphs + PDL (`griddepcontrol.wait` SASS check) + `Worker` thread | Untracked `MTLBuffer` + persistent `MTLComputeCommandEncoder` (`20–50` ops) + `LDAXR/WFE` completion wait | HIP multi-stream fork/join + stream-cancellation early drain (`#76aafcf2`) + pinned event sync | Vulkan 128-dispatch open command buffer (`2.35x`); WebGPU `EM_ASYNC_JS` `mapAsync` + prep-depth (`2` solo, `0` shared) | Zero-malloc pre-linked C++ chain (`Method::execute`) + `AHardwareBuffer`/`FastRPC` zero-copy handle aliasing |
| **`matmul-m-regime-and-quant-codesign`** | 4-tier $M$ ladder (`1`, `2..32`, `17..256`, `>256`); companion `bsums`; 16-bit palette; SpinQuant FHT (`408/577`); outlier escapes | `MMVQ` (`dp4a`) -> `MMQ-few` / `16x128` SM-gated -> `Stream-K` -> `tcgen05` (`SM100/110`) vs `mma.sync` (`SM120`) + NVML GeForce FP32-acc gate | `qmv_fast` -> `qmv_mma`/`qmv_nax` (`M=3..16`) -> `qmm_splitk` -> `Steel`; 256-entry `F8_E4M3` LUT (`75x`); M5 NAX partial-sum bound | `v_dot4` -> `MMQ-few` (`ne11>=4` Vega/RDNA) -> 0-bit `16x16x16` `IU8` WMMA (`+45%` PP); avoid `gfx1201` BF16 WMMA on 1-row decode | Vulkan 32-col Q4 repack + 4-row tile (avoid 8-row spill) + `coopmat1/2`; Intel `Xe2` SIMD8 K-quant (`1.72x`) + ESIMD DPAS (`B=2..80`) | ARM KleidiAI `8da4w` (`i8mm`/`dotprod`) + SVE bit-split `Q5_K` + `smidr_el1` physical SME `SMCU` cap; QNN `LPBQ` + Hexagon VTCM `dma_queue` |
| **`attention-mla-and-calibrated-sparsity`** | Fold $g=H_Q/H_{KV}$ into $M$; decode-only MLA weight absorption; Cascade LSE merge; POD co-scheduling; $r=m/s<0.3$ sparse gate | SM80 `4/4/2/8` warp split (`DV=512`), SM90 2-CTA DSMEM (`2.82 TB/s`), Blackwell `skip_cubin`+`dense_cubin`, fused RoPE+FP8 (`5.7x`) | `g13/g14` vs `g15+` SDPA vector/2-pass split + `TQ4` 4-bit codebook Metal kernels + route M5 `P*V` to FP32 FMA (`10b` trap) | HIP GQA folding + shared 2Q-key / 4Q-value walk across drafted verify rows (`d=256`, `>=16K` ctx) | Vulkan `coopmat1` GQA-folded MLA (`3.68x`, `split_k=1` for `DV>=512`); `Xe2` SIMD16 cross-head `exp` (`12x` SFU cut) + L2 `(rows,heads,slices)` grid | Metadata-gated NEON `HWKVCacheUpdate` ring writes (`vst1q`) + OpenCL `Texture2D` weights (Adreno/Mali) + `fp16_fp32_accum` |
| **`hybrid-kv-and-recurrent-state-arena`** | Single `LCM`/byte arena; `[N,HV,V,K]` GDN layout; `<think>` checkpoint+refill; **mandatory `0`-fill** on pool recycle | `cuMemAddressReserve`/`cuMemMap` extensible KV; `bf16_hi+bf16_lo` 3-MMA GDN prefill; `frost` persistent GDN megakernel | `PromptTrie` $O(1)$ trim + `ArraysCache` checkpoints; simdgroup register-resident GDN (`+25%`) | Unified pool with explicit `memset` scrub; separate bounded SWA ring pool | Vulkan `coopmat2` `SSM_SCAN`; OpenVINO stateful dual-head `NPUW_WEIGHTS_BANK`; clamp all-`-inf` SWA mask tiles | `CacheRegistry` off-graph session handles + lazy first-context-group NPU warmup (`1K` before `4K`) |
| **`adaptive-speculative-decoding`** | Entropy-based `EAGLE-4` vs `DFlash2`; `DDTree` pruning; `tok/ms` + ctx tree budget; read-only GDN verify; UVA bitmasks + CFG grafting | 3-graph `[Draft->Verify->Extend]` w/ in-graph metadata hooks + `gdnTreeChunkKernels.cu` + host pinned `UvaBufferPool` + `top_k_first` | Unified-memory zero-copy bitmasks + `async_eval` draft/verify overlap + `M<=15` affine INT4 scaling (`+31.6%`) | In-graph `rs_replay` + shared-KV multi-row verify walk; audit kernel speedups against draft-controller coupling (`#3305`) | Device-side 2-stage `topk_part`+`topk_merge` (`Xe2`) + static multi-output GPU sampling | Closed-loop `MtpGatingPolicy` (5% deadband + anti-flap) + split `MtpStep` / `head_<i>` signatures (`3x`) |
| **`moe-routing-and-distributed-overlap`** | Fused router; quantize-once scatter $k$; non-PoT `N72/N80` wave-fit tiles; `SBO` per-tile atomic pipeline; FP32 ordered expert sum | Persistent MegaMoE (NCCL GIN RDMA + LSA + NVLS `multimem.red`, `-48%`) on NVSwitch; 8-CTA cache-line PCIe AllReduce (`+17.5%`) on PCIe | Parallel simdgroup router + expert dedup (`+8%` `#5471`); TB5 RDMA UC-QP mesh w/ `QOS_CLASS_USER_INTERACTIVE` (`+61.5%`) | Row-sharded MoE reduce-scatter (`-41%` bytes) + dedicated HIP proxy stream for `>=16 KiB` host-staged collectives | SYCL/Vulkan device-side token binning (`1.73x` `#30156`) + 200 µs bounded spin-wait Vulkan TP (`+54%` `#34027`) | Shared-expert/dense on NPU + sparse LUT/PLE on NEON CPU (`FastRPC` / `DMA-BUF` zero-copy) |
| **`out-of-core-streaming-and-memory-tiers`** | `CLOCK`/`ClassLRU` + window union leases + next-layer router forecast; `>1.2x` RAM `O_DIRECT` 8 MiB spans; 16 KB aligned lazy container | In-graph GPU `ClassLRU` DMA (`#33963`) + PCIe-socket NUMA host pool binding (`#11028`) + strict host/device `BufferCache` tags (`80x` `#4868`); **ban `cudaMallocManaged` on Tegra/Thor** | Sharded `MTLResidencySet` (`<=32 x 5%`, `56.3x`) excluding `mmap`; immediate `MADV_DONTNEED` post-`mmap` | Disable `mmap` (`--load-mode auto`) & `prop.integrated` zero-copy on Linux/Win unified APUs (`Strix Halo` `#26081`, `#28604`) | WebGPU 4 MiB offset-sorted `ReadAndDiscard` + 20 MB network tee ring; OpenVINO post-import `MADV_DONTNEED` (`-43%` RSS) | 16 MB QNN HTP context-stream cap; `MAP_SHARED` read-only (`df33afedd2` COW fix); Android `fdinfo` + `PFNMAP` RAM monitor; big.LITTLE/EcoQoS + `CL_QUEUE_PRIORITY_LOW_KHR` |
| **`roofline-and-validation-discipline`** | Union-of-intervals ceiling `>=3%`; 5-Gate planted red controls; 4-layer `cos+norm_ratio`; fresh-boot/locked-clock `ABBA` `token_sha256` | `nsys --cuda-graph-trace=node` (never live `ncu` on unified RAM); `setarch -R` `nvcc` builds; `check_pdl_sass_hazards.py`; `edgellm_cuda_check` Nth-call fault injection | `xcrun metal` offline `g13–g17` threadgroup ceiling gate (`Gate 5`) | `.hsaco` `.note` VGPR/SGPR/scratch & CU occupancy regression gate (`#32365`) | Intel `.ze_info` GRF spill gate + bit-exact `Xe2` 27-bit DPAS simulator (`17` fault controls) + SPIR-V scalarization check | Bare-metal `nano.specs` zero-malloc link check (`#21587`) + model-metadata attestation gate before enabling handwritten NEON ops (`fd79fb1592`) |

---

### 3.4 Canonical Reusable Scripts Suite (`scripts/`)

To make `inference-runtime-skills` immediately operational for autonomous coding agents rather than passive prose, eight dependency-light Python CLI scripts anchor the skills:

1. `skills/router/scripts/detect_hardware_and_runtime.py`: Inspects accelerator topology (CUDA `SM` + opt-in SMEM + NVML brand + Tegra/GB10 unified flag, Metal `g13–g17` + NAX + wired limit, ROCm `gfx` + APU GTT flag, Vulkan `coopmat` + subgroup sizes, ARM `smidr_el1` SMCU + big.LITTLE core masks, OS page size) and outputs the exact `common` + `platforms` skill load list.
2. `skills/common/roofline-and-validation-discipline/scripts/roofline_interval_audit.py`: Parses Chrome/Nsight/rocprof/Metal JSON traces, computes true GPU busy time via **interval union** across concurrent streams, calculates achieved GB/s & TFLOPs/s per op family, and flags `<3%` Amdahl-ceiling distractions.
3. `skills/common/roofline-and-validation-discipline/scripts/few_layer_quant_validator.py`: Runs 2–4 transformer layers teacher-forced against FP16/BF16 reference states in `<60s`, gating on **both** `cosine_similarity` and `norm_ratio` plus recurrent/KV state drift.
4. `skills/common/roofline-and-validation-discipline/scripts/abba_benchmark_harness.py`: Runs paired `M1-B1-B2-M2` interleaved trials with clock/thermal drift checks, foreign-process noise counters, and greedy `token_sha256` verification.
5. `skills/common/matmul-m-regime-and-quant-codesign/scripts/palette_redundancy_analyzer.py`: Scans safetensors/GGUF quantized checkpoints to measure unique `(scale, bias)` pair counts and exact GiB savings from 16-bit palette indexing.
6. `skills/common/attention-mla-and-calibrated-sparsity/scripts/softmax_mass_share_advisor.py`: Evaluates per-layer attention concentration ratio $r = m/s$ on calibration prompts to safely enable or block skip-softmax tile sparsity (`r < 0.3` hybrid guard).
7. `skills/common/adaptive-speculative-decoding/scripts/spec_crossover_simulator.py`: Takes empirical `T_verify(tokens, ctx_len)` and survival-rate curves to generate optimal adaptive draft-depth / tree-width lookup tables.
8. **Platform Binary Contract Auditors** (`check_pdl_sass_hazards.py`, `audit_cubin_resources.py`, `audit_metal_threadgroup_limits.py`, `audit_hsaco_vgpr_occupancy.py`, `audit_zeinfo_and_spirv.py`, `android_edge_mem_profiler.py`): Offline static binary & runtime contract verifiers enforcing Gate 5 (0 unintended spills, valid M1/M2 threadgroup caps, `griddepcontrol.wait` present, and 0 `ld.global.nc` loads hoisted above `wait`).
