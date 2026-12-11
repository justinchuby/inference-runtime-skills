# Phase 2 Cross-Runtime Synthesis: Attention/Decode Kernels, Unified-Memory Residency & Allocators, Register Diets, and Beyond-SOTA Blueprints

> **Live Suite Update (14 Engines · 26 Skills · 6 Platform Tracks)**: Wave 3 and Wave 4 expand the 10-engine Phase 2 baseline below to **14 production engines** (`+ uzu, Basalt, Strata/RustingStrata, Magnitude`) and **26 canonical skills** (`1` Router + `14` Common + `11` Platform across `6` hardware tracks, adding `host-os-storage-io`). See [`wave3-14-runtime-synthesis.md`](wave3-14-runtime-synthesis.md), [`multi-agent-and-multi-model-serving.md`](multi-agent-and-multi-model-serving.md), and Section 5 below for the live implemented `skills/` paths.

**Specialist Domain**: `mlx-core` C++ Runtime, Kernels & Memory Architecture Cross-Pollinated Across 7 Inference Ecosystems
**Synthesized Evidence Base**:
- **`ml-explore/mlx` (`mlx-core`)** (`c22548bf9`) & **`ml-explore/mlx-lm`**
- **`NVIDIA/TensorRT-Edge-LLM`** (`a15f050`)
- **`auxten/tensorfold`** (`3ee7ef1d`)
- **`ggml-org/llama.cpp`**
- **`google-ai-edge/LiteRT-LM`**
- **SOTA Ecosystem**: **`sgl-project/sglang`**, **`vllm-project/vllm`**, **`flashinfer-ai/flashinfer`**, **`pytorch/executorch`**

---

## 0. Cross-Platform vs Platform-Specific Taxonomy Key

Every optimization law, crossover threshold, lethal failure mode, and implemented skill in this synthesis is explicitly classified into **Common** vs **Platform-Specific** skill tracks (`6` hardware tracks in the live 26-skill repository):

| Tag | Target Scope | Covered Hardware, Drivers & Toolchains |
| :--- | :--- | :--- |
| **`[common]`** | Hardware-Agnostic / Cross-Platform | Online-softmax algebra, KV layout & quantization topology, graph/buffer capacity decoupling, AOT liveness interval packing, speculative verification masks, hybrid state recycling invariants |
| **`[cuda-nvidia]`** | NVIDIA Datacenter, Desktop & Edge | Ampere (`SM80`/`SM86`), Ada (`SM89`), Hopper (`SM90`), Blackwell (`SM100`/`SM120`), Jetson Orin/Thor (non-coherent iGPU), DGX Spark (`GB10`), Driver VMM (`cuMemMap`), CUDA Graphs, cuDNN |
| **`[apple-silicon-metal]`** | Apple Silicon Unified Memory & Metal | M1/M2 (`applegpu_g13`/`g14` fixed regs), M3/M4 (`g15`/`g16` Dynamic Caching), M5 (`g17` NAX `matmul2d`), macOS 27 `MTLResidencySet`, `MTLHeap`, Thunderbolt 5 RDMA (`jaccl`) |
| **`[amd-rocm-hip]`** | AMD Discrete & Unified APUs | CDNA (`MI250`/`MI300`) & RDNA3/3.5/4 (`gfx1100`/`gfx1151`/`gfx1201`), Strix Halo UMA APU, 64 KiB LDS limits, Wave32/Wave64 VGPR scratch spill cliffs |
| **`[vulkan-intel-xpu-webgpu]`** | Khronos Vulkan, Intel Xe2 & WebGPU | SPIR-V `VK_KHR_cooperative_matrix`, `glslc` scalarization, `VK_KHR_pipeline_executable_properties`, Intel Xe2 (`BMG` Arc B580 16-lane EUs & shared L2), WebGPU 4 MiB streaming |
| **`[mobile-npu-arm-cpu]`** | Edge SoCs, NPUs & ARM/x86 CPUs | Android 15+ 16 KiB pages, Qualcomm QNN HTP / MediaTek NeuroPilot / CoreML / XNNPACK, ExecuTorch 3-arena runtime, ARM64 `LDAXR`/`WFE`, `DOTPROD`/`I8MM`/`SME`, host PLE offload |
| **`[host-os-storage-io]`** | Host OS VM, UMA Paging & NVMe I/O | 4-Quadrant UMA `mmap` vs `O_DIRECT`/`io_uring`/`IOCP` streaming, macOS `100 ms` `MTLResidencySet` renewal, Linux/Windows UMA `mmap` disable & WDDM budget clamps, NVMe APST keepalive |

---

## 1. Attention & Long-Context Decode Kernel Synthesis

Single-token (`M = 1`) and small-tree speculative (`M in [2, 64]`) attention sits at the intersection of three competing bottlenecks:
1. **KV-cache bandwidth & GPU occupancy collapse** when `B * H_kv` is smaller than the GPU's physical compute units (`SM`s / Metal cores / `XeCore`s / `WGP`s).
2. **Matrix-unit (`Tensor Core` / `simdgroup_matrix` / `NAX` / `coopmat`) row starvation** when `qL = 1` leaves 15 of 16 hardware MMA rows idle (93.75% wasted compute).
3. **Graph-plan & cache-slice invalidation** as autoregressive sequence length `L_vis` increments by 1 every token.

Comparing all seven ecosystems reveals that **no single runtime currently owns every piece of the optimal attention stack**—each solved a distinct piece of the puzzle.

### 1.1 Cross-Runtime Attention Architecture Matrix

| Mechanism | Scope | Primary Reference(s) | Core Technical Design | Measured Gain | Gap / Missing Cross-Pollination |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Dynamic Multi-Factor Split-KV Scaling** | `[common]` + `[apple-silicon-metal]` | `mlx-core` `#1597` (`073076ac7`), `#4596` (`0e3ff3643`), `scaled_dot_product_attention.cpp:836-883` | Scales `blocks` in `32..1024` dynamically by `(gpu_cores, B*H_kv, gqa*qL, visible_kL)` respecting causal/SWA bounds; unrolls `TK=4` keys/iter for 4x MLP | **2.35x** (`073076ac7`) + **1.41x–1.66x** (`0e3ff3643`) | `mlx-core` CUDA backend still hardcodes `blocks = 32` at `kL >= 1024`; lacks Xe2-style L2-hot grid ordering |
| **L2-Hot Split-KV Grid Ordering & Wide-Subgroup Merge** | `[common]` + `[vulkan-intel-xpu-webgpu]` | `TensorFold` `ed4cd935`, `56ef8c9d` | Reorders grid `(slices, rows, heads) -> (rows, heads, slices)` so concurrent WGs hit the *same* KV head in L2; uses 16-subgroup (256-thread) merge WG | **+33% kernel / +16% E2E** (`ed4cd935`); **+42% merge** (`56ef8c9d`) | Other split-KV engines (`mlx-core` CUDA, custom Vulkan/HIP kernels) still launch slice-fastest or 1-warp merge |
| **GQA-Folded-into-M Hardware Matrix Decode** | `[common]` + `[cuda-nvidia]` `[vulkan-intel-xpu-webgpu]` `[apple-silicon-metal]` | `llama.cpp` `36fbccab9` (CUDA MMA), `f6d06b54b` (Vulkan `coopmat`); `mlx-lm` `#2027` (`56230fa` MLA) | Packs `gqa_ratio = H_q / H_kv` (`4..16`) into the MMA `M` dimension so `qL=1` decode becomes a dense `16xN` Tensor Core / `coopmat` / `matmul2d` tile sharing 1 KV load | **Up to 3.68x** @ `N=1` RTX 4090 (`36fbccab9`); **1.57x** MLA (`56230fa`) | `mlx-core`'s dense Metal 2-pass GQA (`#4380`) still uses scalar/SIMD dot products (`sdpa_vector_2pass_1_gqa`) rather than `simdgroup_matrix` / M5 NAX `matmul2d` |
| **Shared-KV Threadgroup GQA Packing** | `[apple-silicon-metal]` | `mlx-core` `#4380` (`bbf8a7a54`) | Packs `G in {8,12,16}` Q-heads per TG sharing 1 KV stream; drops `HPT: 4 -> 2` at `G=16` to stay strictly `<= 32 KiB` (`16 KiB` vs `32.5 KiB` overflow) | **1.18x–1.24x** kernel, **+13.7%** 128K decode | Hardcoded for `G in {8,12,16}` and `D <= 128`; misses `G=4, 6` and `D=256` |
| **Mid-Row Speculative Dispatch (`sdpa_split`) + 64-bit Tree Bitmask** | `[common]` + `[apple-silicon-metal]` `[vulkan-intel-xpu-webgpu]` | `mlx-core` `#4723` (`065ec4683`), `#4973` (`9ef1889e7`); `TensorFold` `5da02784` | `sdpa_split` bridges `qL in [2,8]` verify without 64-row prefill padding (`g13/g14` threshold `>8`, `g15+` `>32`); `TensorFold` encodes `Q <= 64` draft trees in 1 `uint64_t`/row (`256 B` total) | **2.20x** draft verify (`54 -> 119 tok/s` `#4723`); **6.5x** M1/M2 (`#4973`); zero mask BW (`5da02784`) | `mlx-lm` / `vLLM` / `llama.cpp` still materialize `[Q, S]` or `[Q, Q]` boolean/float masks on many paths |
| **Quantized KV: Token-Major `qmv`/`qvm_split_k` vs `TQ4` vs `dp4a` Smem-Aliasing vs FP8 XQA** | `[common]` + `[cuda-nvidia]` `[apple-silicon-metal]` `[mobile-npu-arm-cpu]` | `mlx-core` `#1564`, `#4673`; `ExecuTorch` `#19866` (`5395f2084e`); `llama.cpp` `f7e7aa1ba`, `5dcfeef49`; `TRT-Edge-LLM` `c9072d8` | `mlx-core`: decoupled `qmv` + `qvm_split_k` across all `{2..8}`-bit formats; `ExecuTorch`: 4-bit codebook `TQ4` + L2 norm; `llama.cpp`: on-the-fly `Q8_1` Q/P + `dp4a` aliasing `KQ` SMEM; `TRT-Edge-LLM`: RoPE-fused FP8 Q + FP8 KV XQA | **+39% QK / +58% PV** (`f7e7aa1ba`), **+18.4% 32K TPS** (`5dcfeef49`), **64K on 64 GB `<3%` cost** (`#19866`) | `mlx-core`'s 2-op quantized SDPA materializes intermediate score matrix `[B, H_q, qL, kL]` in DRAM instead of fusing online softmax! |
| **Zero-Cost Online-Softmax Attention Sinks** | `[common]` | `mlx-core` `#3118` (`86522e58e`) | Seeds online softmax running state with `(m_0 = s_sink, l_0 = 1.0, o_0 = 0)` (partitioned across 2-pass blocks so counted once) | **Zero KV copy / zero alignment break** | Engines prepending virtual sink tokens break 16/128-token page alignment and waste Tensor Core tiles |
| **Online-LSE Cascade + Persistent POD Co-Scheduling** | `[common]` + `[cuda-nvidia]` | `FlashInfer` `cascade.py`, `#858` (`39dc66d8d7`), `#2079` (`636a3abbb9`) | Executes shared RAG/system prefix once as dense batched GEMM, merges arbitrary tree levels via base-2 LSE; POD co-schedules prefill + decode tiles in 1 persistent SM kernel | Eliminates redundant prefix KV reads & multi-stream wave quantization | Single-stream edge/desktop engines (`mlx-core`, `llama.cpp`, `TensorFold`) re-read shared prefixes per prompt/branch or serialize prefill vs decode |
| **Calibrated Skip-Softmax Sparsity** | `[common]` + `[cuda-nvidia]` | `TRT-Edge-LLM` `c881075`, `7e5082f`; `FlashInfer` `#2477` (`09b38254d9`) | Skips inner-loop `P * V` GEMM tile whenever `exp(m_tile - m_running) < lambda / S_kv` across both causal prefill and packed Eagle trees | **30%–55% PV tile skip** @ 8K–32K with zero accuracy loss | Completely absent from `mlx-core`, `llama.cpp`, `TensorFold`, and `LiteRT-LM` despite being pure scalar online-softmax logic! |
| **Absorbed Latent MLA + Asymmetric Warps + `mx.depends` Top-K** | `[common]` + `[cuda-nvidia]` `[apple-silicon-metal]` | `FlashInfer` `#551`, `#844`, `#804`; `mlx-lm` `#839` (`f18526f`), `#2013` (`1f7057c`), `#2027` (`56230fa`); `llama.cpp` `3f1ae2e32` | Absorbs `W_UK -> W_UQ`, `W_UV -> W_O` into `512+64` latent MQA (**28.4x less KV traffic**); SM80 splits `4+4+2+8` asymmetric warps; `mlx-lm` chunks `blocked_topk` with `mx.depends` | **2,821 GB/s (84% H100 BW)** (`#804`); **2.57x decode, -71.3 GB** (`#839`); **-19.8 GB** (`#2013`) | `mlx-core` C++ lacks a native persistent/2-pass MLA kernel for dense (non-topK) absorbed `576/512` decode |
| **Capacity-Keyed Graph & cuDNN Attention Plans** | `[common]` + `[cuda-nvidia]` | `mlx-core` `#3113`, `#5061` (`029c87cfd`), `#5083`; `TRT-Edge-LLM` `4dc2e0b` | `unslice_kv` unwraps `k[:, :L_vis]` views to backing buffer capacity `[B, H_kv, L_cap, D]` + runtime `seq_len` tensor so cuDNN/CUDA Graph plans compile once | **106x faster step** (`39.4 -> 0.37 ms` on L4, `#5061`); **+26.7% TPS, -4.1 GB** (`#5083`) | Any framework keying attention plan caches on logical `k.shape` triggers per-token compilation collapse |

### 1.2 Deep-Dive Contrasts & Mechanistic Crossovers

#### A. Split-KV Geometry, Cache Locality, and the Split-`D` Anti-Pattern
- **`[common]` Multi-Factor Split-KV Law (`mlx-core` `#1597`, `TensorFold` `ed4cd935`)**: Fixed split counts (`blocks = 32` in `mlx-core` CUDA `sdpa_vector.cu:972`) either under-occupy large GPUs at small batch (`B=1, H_kv=2..4` on 80–132 SMs / 40–80 Metal cores) or over-split short sequences where reduction overhead dominates. `mlx-core` Metal (`scaled_dot_product_attention.cpp:836-883`) computes effective `visible_kL` (clamped to `query_pos + 1` under causal mask or `window_size` under SWA) and scales `blocks` across `32..1024` as a function of `gpu_cores / (B * H_kv)`.
- **`[common]` + `[vulkan-intel-xpu-webgpu]` Grid Launch Order Determines L2 Hit Rate (`TensorFold` `ed4cd935`)**: Even with optimal `num_slices`, launching `(slices, rows, heads)` dispatches consecutive workgroups across *different* KV heads/slices out of phase, thrashing shared L2. Launching **`(rows, heads, slices)`** ensures consecutive workgroups scheduled onto adjacent EUs/SMs/cores sweep contiguous slices of the **same** KV head while shared query/head metadata stays hot, yielding **+33% kernel speed (`250 -> 188 µs`) and +16% E2E decode** on Intel Arc B580 (`BMG`).
- **`[common]` Wide-Subgroup Split-KV Merge (`TensorFold` `56ef8c9d`)**: Assigning 1 subgroup/warp per `(row, head)` in Pass 2 launches only `H_q` workgroups (e.g., 16 WGs for Qwen3.5-35B), starving wide GPUs of memory-level parallelism when reading `num_slices * D` partials. Using a multi-subgroup cooperative workgroup (16 subgroups = 256 threads striding across `(slice, d)`) cut merge latency by **42% (`43 -> 25 µs`)**.
- **`[common]` Split-`K` vs Split-`D` Anti-Pattern (`TensorFold` `8b915810`)**: Splitting attention across `head_dim` (`D = 256 -> 2 x 128`) *regressed* RDNA3.5 decode (`43.5 -> 40.9 tok/s`) because $Q \cdot K^T$ dot products cannot be finalized independently across partial `D`—requiring materialized score arrays, a barrier, and a second $Q$/score read. Always split along sequence length (`K_seq`) using associative `(m, l, o)` online softmax, never across `head_dim` (`D`) unless hardware shared memory / register limits strictly force 2-CTA DSMEM exchange (`FlashInfer` SM90 MLA `#804`).

#### B. GQA Matrix-Unit Folding (`M`-Folding) vs Threadgroup KV Sharing & Speculative Trees
- **`[common]` + `[cuda-nvidia]` `[vulkan-intel-xpu-webgpu]` `[apple-silicon-metal]` GQA-into-`M` Matrix Folding (`llama.cpp` `36fbccab9`, `f6d06b54b`; `mlx-lm` `#2027`)**: Because all `G = H_q / H_kv` query heads in a GQA group multiply against the exact same $K_{\text{head}}$ and $V_{\text{head}}$ matrices, reshaping $Q$ from `[H_kv, G, qL, D]` to `[H_kv, G * qL, D]` converts `qL = 1` decode with `G = 8` or `16` into an `M = 8` or `16` matrix multiplication! `llama.cpp` (`36fbccab9`) unlocked Tensor Core `mma.sync` (`16x8x16`) at `N = 1` for **3.68x faster long-context decode** on RTX 4090 and ported the exact layout to Vulkan `VK_KHR_cooperative_matrix` (`f6d06b54b`). Notably, `mlx-lm` (`#2027` `56230fa`) already proved this works on Apple M5 NAX `matmul2d` / `simdgroup_matrix` for Sparse MLA (`G = 16`, **1.57x**), whereas `mlx-core`'s dense Metal `sdpa_vector_2pass_1_gqa` (`#4380`) still computes scalar/SIMD dot products!
- **`[apple-silicon-metal]` The 32 KiB Threadgroup Ceiling in GQA (`mlx-core` `#4380`)**: On Metal, threadgroup SRAM is capped at **32 KiB** (`32,768` bytes). Packing `G` query heads with `HPT` keys/threadgroup and `D = 128` FP32 partial outputs consumes `G * HPT * D * 4` bytes plus `(G + 1) * 32 * 4` bytes of `(m, l)` metadata:
  - `G = 8, HPT = 4`: `16,384 + 1,152 = 17,536 B` (fits, 2 TGs/core possible).
  - `G = 12, HPT = 4`: `24,576 + 1,664 = 26,240 B` (fits).
  - `G = 16, HPT = 4`: `32,768 + 2,176 = 34,944 B` (**overflows 32 KiB!**), forcing `HPT = 2` (`16,384 + 2,176 = 18,560 B`).
- **`[common]` Speculative Tree Bitmask (`TensorFold` `5da02784`) + Mid-Row `sdpa_split` (`mlx-core` `#4723`, `#4973`)**: Tree-based speculative decoding (`Eagle-3`, `MTP`, `DFlash2`) produces `qL in [4, 64]` non-sequential causal query tokens. Materializing float/bool `[qL, S_kv]` masks burns megabytes of bandwidth and forces `mlx-core` off fast causal paths unless handled specially. Encoding tree ancestry for `qL <= 64` as **one `uint64_t` per query row** (`<= 512` bytes total in constant/uniform registers, tested via `((tree_mask[q] >> (kv_pos - tree_start)) & 1)`) eliminates mask memory traffic completely while keeping mid-row kernels (`sdpa_split` / `G * qL` MMA) at peak speed (**2.20x** verify throughput in `#4723`).

#### C. Quantized KV Attention: Why Materializing Scores Leaves Bandwidth on the Table
Comparing the four distinct quantized-KV architectures exposes a major cross-pollination gap:
1. **`mlx-core` (`#1564`, `#4673`)** routes quantized KV through general `qmv` ($Q K_q^T$) + `softmax` + `qvm_split_k` ($P V_q$). **Strength**: supports every quantization scheme (`2/3/4/5/6/8`-bit affine, `mxfp4`, `nvfp4`, `mxfp8`) with $O(1)$ per-token append along `D` and zero kernel bloat. **Weakness**: materializes `[B, H_q, qL, L_kv]` attention scores to unified DRAM at `O(L_kv)` read+write cost!
2. **`llama.cpp` (`f7e7aa1ba`, `5dcfeef49`)** fuses online softmax directly inside quantized FlashAttention (`fattn-vec` and `fattn-mma-f16`): $Q$ is quantized on-the-fly into `Q8_1` in registers, $Q \cdot K_q^T$ runs via integer `dp4a`, online softmax produces probabilities $P$ in shared memory **aliasing the `KQ` score tile** (zero extra SMEM!), $P$ is quantized on-the-fly to `Q8_1`, and $P \cdot V_q$ runs via `dp4a` (**+18.4% E2E 32K decode** on RTX 4070, **+58% PV** on `dp4a`-native GPUs).
3. **`ExecuTorch` (`#19866` `5395f2084e`)** introduces **TurboQuant `TQ4`**: 4-bit vector codebook indices (`uint8` nibbles, `[B, S, H_kv, D/2]`) + FP16/BF16 per-head L2 norm (`[B, S, H_kv]`), fitting 64K-context Gemma-4 31B on a 64 GB Mac with **`< 3%` throughput penalty** vs BF16 KV.
4. **`TensorRT-Edge-LLM` (`c9072d8`)** fuses RoPE + per-tensor `fp8_e4m3` KV cache write + post-RoPE `fp8_quantize_q` directly into SM89/SM120 Tensor Core XQA (`2x` KV compression at native FP8 Tensor Core throughput).

#### D. Calibrated Skip-Softmax + Online-LSE Cascade + Zero-Cost Sinks
All three exploit **online softmax algebra** (`[common]`):
- **Zero-Cost Sinks (`mlx-core` `#3118`)**: Initialize `(m_0 = s_sink, l_0 = 1.0, o_0 = 0)` in Pass 1 (`block 0`) or Pass 2 reduction; costs 2 registers and 0 bytes of KV cache.
- **Calibrated Skip-Softmax (`TRT-Edge-LLM` `c881075`, `7e5082f`; `FlashInfer` `#2477`)**: After computing tile scores $S_{\text{tile}} = Q K_{\text{tile}}^T$ and local max $m_{\text{tile}}$, test:
  $$\exp(m_{\text{tile}} - m_{\text{new}}) < \frac{\lambda}{S_{\text{kv}}}$$
  When true, the tile's maximum possible softmax weight is below numerical significance; **skip the entire `expf` vector loop, `V_tile` HBM/DRAM load, and `P * V_tile` accumulation**, cutting long-context $V$-cache memory traffic by **30%–55%** (`7e5082f`)—which cuts total KV bandwidth by **15%–27.5%** even on memory-bound `M = 1` decode!
- **Online-LSE Cascade (`FlashInfer` `cascade.py`)**: Execute shared system/tool/RAG prefix $K_{\text{shared}}, V_{\text{shared}}$ once across all parallel requests/branches as a high-arithmetic-intensity `M = B * G * qL` GEMM, emitting `(O_prefix, LSE_prefix)`, and combine with per-request decode suffix `(O_suffix, LSE_suffix)` via exact base-2 LSE rescaling during Pass-2 split-KV reduction!

---

## 2. Memory Allocator, Unified-Memory Residency & Virtual Paging Laws

Across all 7 runtimes, **the largest real-world performance cliffs were allocator, residency, and OS virtual-memory bugs—not ALU inefficiencies**:
- **106x cliff** (`39.4 -> 0.37 ms`, `mlx-core` `#5061`): cuDNN graph cache miss on sliced KV views.
- **80x cliff** (`700 -> 8.8 ms`, `mlx-core` `#4868`): host-pinned buffer recycled from `BufferCache` into a GPU matmul over PCIe.
- **56.3x cliff** (`0.39 -> 21.96 tok/s`, `mlx-core` `#4211`): monolithic 400 GB `MTLResidencySet` evicted every token by macOS 27 compositor spikes.
- **2x RAM OOM collapse** (`llama.cpp` `3097f1967`, `TRT-Edge-LLM` `80df10a`): `mmap` + non-Metal UMA GPU driver pinning duplicating model weights in the same physical DRAM.
- **Silent `NaN` / Shape Corruption** (`vLLM` `#35219`, `LiteRT-LM` `df33afedd2`): recycling `fp32` Mamba blocks into `fp8`/`fp16` Attention KV (`0.0 * NaN = NaN`), and calling `MADV_DONTNEED` on in-place-patched `MAP_PRIVATE` pages.

```mermaid
flowchart TD
    A[Model Weights & Runtime Tensors] --> B{Hardware Memory Topology?}
    B -->|Discrete GPU: CUDA / ROCm / Vulkan dGPU| C[Virtual Paging + 3-Tier Pool]
    C --> C1["Weights: Direct/Chunked Streaming -> Device VRAM"]
    C --> C2["KV & Hybrid State: cuMemAddressReserve + cuMemMap Virtual Arena"]
    C --> C3["Scratch: Stream-Ordered Async Pool + Dual-Slop Cache (Ban Host Ptr Hits!)"]
    C --> C4["Small Metadata (<16 KB) & Read-Once Masks: Host Pinned UVA / SmallPool"]

    B -->|Coherent Zero-Copy UMA: Apple Silicon Metal| D[Sharded Residency + Lazy 16KB Container]
    D --> D1["Weights: 16KB-Aligned Lazy mmap + Immediate MADV_DONTNEED (Never Wire mmap!)"]
    D --> D2["Active Heap: Sharded <=32 MTLResidencySets (<=5% MaxWorkingSet each) + Idle Refresh"]
    D --> D3["Scalars (<256 B): 1 MiB MTLHeap Sub-Allocator; Scratch: Dual-Slop BufferCache"]

    B -->|OS-Cached Non-Metal UMA: Linux/Win iGPU, Strix Halo, DGX Spark| E[Bypass mmap -> DirectIO / Single-Copy Driver Alloc]
    E --> E1["Disable mmap (Prevent OS Page-Cache +Pinned GPU 2x RAM Duplication)"]
    E --> E2["Read Directly into Coherent Device-Local / Host-Visible Buffer"]

    B -->|Non-Coherent Edge SoC UMA: Jetson Orin / Thor / Mobile NPU| F[Chunked Staging + Static 3-Arena Planner]
    F --> F1["Avoid Managed/Uncached Host-Pinned for Compute -> Chunked fread into L2-Cached Device / NPU Arena"]
    F --> F2["Activations: ExecuTorch AOT Greedy-by-Size 3-Arena (Zero Runtime malloc) + COW-Safe MADV_DONTNEED"]
```

### 2.1 GPU Residency, Tiered Pool Quarantine & Dual-Slop Reuse

1. **`[apple-silicon-metal]` Sharded `MTLResidencySet` Law (`mlx-core` `#4211` `09ebe730b`, `#4633`, `#4883`; `mlx-lm` `#1815` `c316a43`)**:
   - **OS Kernel Invariant**: macOS 27 manages GPU page tables and evicts wired memory **at the granularity of an entire `MTLResidencySet`**. Putting a 400 GB model into one set means a transient 50 MB WindowServer allocation evicts all 400 GB and re-wires 400 GB on the next command buffer (`0.39 tok/s`).
   - **Three-Part Fix**:
     1. **Shard** residency across $N = \min\bigl(32, \max(1, \lfloor W_{\max} / 64\text{ MiB}\rfloor)\bigr)$ sets, capping each shard at $\le 5\%$ of `recommendedMaxWorkingSetSize` and hashing allocations round-robin so transient pressure evicts at most 1 shard (**56.3x speedup**, `21.96 tok/s`).
     2. **Exclude `mmap` (`newBufferWithBytesNoCopy`) buffers** from wired residency sets (`#4883`)—let macOS demand-page clean file-backed pages without fighting wired limits, and re-commit sets after `> 1 s` idle (`#4633`).
     3. **Synchronize streams before lowering wired limits** on teardown (`mlx-lm` `#1815` `c316a43`) so in-flight Metal command buffers never fault against newly unwired pages.

2. **`[cuda-nvidia]` `[common]` 3-Tier Size-Segregated Allocator & Host-Pointer Cache Quarantine (`mlx-core` `#2725` `df58b4133`, `#4868` `048620b9d`, `#1911`; `vLLM` `#71717` `49042f1d19`)**:
   - **Tier 1 — Sub-Allocated Scalar Pool (`<= 8 B` CUDA `SmallPool` / `< 256 B` Metal `1 MiB MTLHeap` `#1911`)**: Prevents exhausting Metal's ~500K global resource descriptor ceiling and eliminates per-scalar driver calls.
   - **Tier 2 — Small Host-Accessible Metadata & Read-Once Masks (`< 16 KiB`)**: Use `cudaMallocManaged` (only when all GPUs support `concurrentManagedAccess`) or `cudaMallocHost` UVA. As `vLLM` (`#71717`) proved for `16 KB` structured-output bitmasks, **data read exactly once per kernel over UVA beats `H2D` staging + side-stream CUDA event sync by `80–300 µs/step`**.
   - **Tier 3 — Stream-Ordered Device VRAM (`>= 16 KiB` `cudaMallocAsync`, `#2725`)**: Delivered **7.92x prompt TPS on B200** and **2.81x prompt / 1.41x decode on DGX Spark** by eliminating global `cudaFree` synchronization.
   - **Lethal Quarantine Invariant (`#4868` — 80x Cliff)**: **Never allow a host-pinned (`cudaMallocHost`) buffer to satisfy a general GPU `BufferCache` allocation request, and proactively migrate large (`>= 16 KiB`) host-constructed weight/mask tensors to device VRAM on first GPU touch.** Otherwise, a recycled host-pinned buffer forces Tensor Core GEMMs to fetch tiles repeatedly across PCIe (`700 ms` vs `8.8 ms`), and on Windows WDDM, clamp cache limits to `get_wddm_memory_limit()` (`TotalPhysicalMemory / 2`) so driver overflow never spills silently to shared system RAM.

3. **`[common]` Dual-Slop Buffer Recycling Criterion (`mlx-core` `buffer_cache.h:31-162`)**:
   - Power-of-two bucketing wastes up to 50% of VRAM on large prefill scratch buffers (e.g., 513 MiB rounded to 1 GiB), while exact-size matching misses during dynamic prompt lengths.
   - `mlx-core`'s `std::multimap` best-fit + intrusive LRU cache reuses cached buffer size $S \ge R$ iff:
     $$S < \min(2R,\; R + 2 \cdot \text{page\_size})$$
     This simultaneously bounds relative overhead to `< 2x` for tiny tensors and absolute slop to `< 32 KiB` (`2 * 16 KiB`) for multi-hundred-MB activations.

### 2.2 Virtual Paging (`cuMemMap`), Hybrid State Arenas & Static 3-Arena Planning

1. **`[cuda-nvidia]` Virtual-Address-Reserved Elastic KV Cache (`vLLM` `#56492` `860da3dafd`)**:
   - Capturing CUDA Graphs normally requires allocating the physical KV cache *first* (to freeze base pointers), guessing activation workspace headroom conservatively, and wasting gigabytes of VRAM.
   - Using CUDA Driver VMM (`cuMemAddressReserve` $\to$ bind stable VA pointer $\to$ capture CUDA Graphs $\to$ query exact free physical VRAM $\to$ `cuMemCreate` + `cuMemMap` on demand, `cuMemUnmap` under pressure) decouples **virtual pointer stability** from **physical page commitment**—supporting zero-re-capture dynamic KV growth/shrinkage in multi-tenant or multimodal workloads.

2. **`[common]` Unified Hybrid Byte-Arena & The Lethal `0.0 * NaN = NaN` Trap (`vLLM` `#37853` `7cc302dd87`, `#35219` `4ff8c3c8f9`; `SGLang` `#14792` `e61dabf5e4`; `LiteRT-LM` `987620d48a`)**:
   - Modern hybrid models (Qwen3.5 Gated DeltaNet + Attention, Nemotron-H Mamba + Attention, Gemma-4 SWA + Global) fragment memory if given separate pools. Sizing a single physical byte-arena by `page_bytes = LCM(attn_block_bytes, swa_block_bytes, mamba_state_bytes)` and tracking allocations purely via deterministic host logical counters eliminates cross-pool stranding and multi-rank TP communication.
   - **`[common]` Lethal Recycling Trap (`vLLM` `#35219`)**: When an `fp32` recurrent Mamba/GDN state page is freed and reallocated as an `fp8` or `fp16` Attention KV page, valid `fp32` exponent/mantissa bytes reinterpret as **`fp8`/`fp16` `NaN` or `Inf`** in unwritten tail token slots. Even when causal/padding masks multiply those tail slots by `0.0`, IEEE-754 arithmetic evaluates **`0.0 * NaN = NaN`**, poisoning the entire output!
   - **Combined Reset & Zeroing Law**:
     - **On hybrid cross-dtype page reallocation (`Mamba fp32 -> Attention fp8/fp16`)**: run an asynchronous `_zero_kv_blocks_kernel` on newly assigned attention blocks (`vLLM` `#35219`).
     - **On same-dtype session reset (`LiteRT-LM` `987620d48a`)**: *do not* `memset(0)` clean position-masked KV pages (which faults untouched COW/virtual pages into physical RSS); zero *only* unmasked recurrent linear-attention states in the active ping-pong bank.

3. **`[common]` `[mobile-npu-arm-cpu]` Static AOT Liveness Packing + View Erasure (`ExecuTorch` `#21840`, `#22651` `338ac76122`, `#25695` `2bc12d17ef`)**:
   - For fixed-topology edge/mobile graphs, sorting intermediate tensors descending by aligned byte size and packing non-overlapping topological lifetime intervals $[t_{\text{first}}, t_{\text{last}}]$ across `HierarchicalAllocator` memory tiers (`SRAM` vs `DRAM`) eliminates `100%` of runtime `malloc`/`free` calls (`3-arena` split: load-time `method_allocator`, AOT `planned_memory`, per-op-reset `temp_allocator`, **-60% PTE / -50% RSS** on Android).
   - Treating `cat`, `slice`, and `select_copy` as compile-time byte-offset constraints inside the parent tensor's allocation and **erasing the view ops post-planning** (`#22651`) both eliminates copy kernels and unblocks cross-view compiler fusions like `RMSNorm + Mul + RoPE` (`#25695`).

### 2.3 The Four-Quadrant Unified Memory (UMA) & `mmap` Paging Laws

Cross-referencing `mlx-core`, `llama.cpp`, `TensorFold`, `TensorRT-Edge-LLM`, and `LiteRT-LM` resolves a widespread misconception: **"Unified Memory" is NOT a single hardware architecture—there are four distinct UMA regimes, and applying Apple Metal's `mmap` zero-copy strategy to the other three causes catastrophic 2x RAM OOMs or L2-disabled slowdowns!**

| UMA / Edge Quadrant | Scope | Hardware Examples | `mmap` + Zero-Copy Safe? | Optimal Loading & Paging Strategy | Empirical Proof |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Q1: Hardware-Coherent Unified Fabric + NoCopy Buffer API** | `[apple-silicon-metal]` | Apple M1–M5 (`StorageModeShared` + `newBufferWithBytesNoCopy`) | **YES** (if 16 KB page-aligned & excluded from `MTLResidencySet`) | 16 KB-aligned lazy `mmap` (`LiteRT-LM` `e00152a0`) + immediate `MADV_DONTNEED` (`LiteRT-LM`) + exclude `mmap` from wired sets (`mlx-core` `#4883`) | Zero duplicate RAM; **56.3x** M3 Ultra residency stability (`#4211`) |
| **Q2: OS Page-Cached UMA + Separate Driver Pinning** | `[amd-rocm-hip]` `[vulkan-intel-xpu-webgpu]` `[cuda-nvidia]` | Linux/Win AMD Strix Halo APU, NVIDIA DGX Spark (`GB10`), Intel Arc iGPU | **NO — 2x Physical RAM Trap!** (`mmap` populates un-evictable OS page cache *plus* driver pins a 2nd copy in same DRAM) | **Auto-disable `mmap`** when `dev_props.integrated && !Metal` (`llama.cpp` `3097f1967`); use `DirectIO` / buffered `read()` straight into `HOST_VISIBLE \| DEVICE_LOCAL` / `hipHostMalloc` | Eliminated Strix Halo & DGX Spark swap collapse / OOM (`3097f1967`) |
| **Q3: Non-Coherent Edge iGPU UMA (Uncached Host-Pinned)** | `[cuda-nvidia]` | NVIDIA Jetson Orin / Drive Thor (`canUseHostPointerForRegisteredMem == 0`) | **NO — Disables GPU L2 or Triggers Page-Fault Storms!** (`cudaHostAlloc` bypasses GPU L2; `cudaMallocManaged` thrashes CPU/GPU PTEs) | Allocate `cudaMalloc` (GPU L2-cached!) + stream weights via **chunked double-buffered `fread`** capped strictly below `sysinfo.freeram` (`TRT-Edge-LLM` `a15f050`, `80df10a`) | **-50% peak load RAM** (`62.7 -> 33.9 GB` on Qwen3-VL-30B, `80df10a`) & full GPU L2 BW |
| **Q4: CPU Repacking / In-Place Patched Mobile `mmap`** | `[mobile-npu-arm-cpu]` `[common]` | ARM/x86 CPU repacking (`Q4_0 -> 4x8/8x8`); Android/Linux NPU `MAP_PRIVATE` FlatBuffers | **Conditionally Safe** — requires lifecycle-aware page release | Reclaim repacked clean `mmap` pages via `MADV_DONTNEED` / `DiscardVirtualMemory` (`llama.cpp` `88fadeac3`); **NEVER call `MADV_DONTNEED` on dirty `MAP_PRIVATE` COW-patched pages** (`LiteRT-LM` `df33afedd2`!) + use unnamed `nullptr` Windows file mappings (`13d4cd992f`) | Reclaims 100% dead repack RSS (`88fadeac3`); prevents silent shape reversion to prime placeholders (`df33afedd2`) |

---

## 3. Register Pressure & Occupancy Engineering Across GPU Generations

Across Metal, CUDA, ROCm HIP, and Vulkan, **register spilling to local/scratch DRAM is a discontinuous step-function cliff (2x–15x slowdown)**, not a gentle degradation. Comparing postmortems across `mlx-core`, `TensorFold`, `llama.cpp`, and `FlashInfer` yields exact engineering laws.

### 3.1 Cross-Vendor Spill Cliff Postmortems

| Runtime & Commit | Scope | Kernel & Hardware | Root Cause of Register / SRAM Cliff | Surgical Diet / Fix | Measured Recovery |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`mlx-core` `#5074` (`7666ea571`)** | `[common]` + `[apple-silicon-metal]` | `gated_delta_fused_nax` on Apple M5 (`g17` NAX) | Explicit 15-multiply `(I+A)^-1` + naive left-to-right matrix chain kept `64` floats/thread live -> **252 regs/thread**, 18% occupancy, 98 MiB LLC spill writes | 6-multiply masked Neumann series + residual correction; re-associated `(diag*X*diag*K)*S -> diag*X*(diag*(K*S))` (`64 -> 8` floats/thread) | **1.51x faster** (`1.99 -> 1.32 ms`), **-59% LLC writes**, **-35% ALU ops** |
| **`mlx-core` `#4973` (`9ef1889e7`), `#4643` (`789be76e2`)** | `[apple-silicon-metal]` | `sdpa_vector` & `steel_conv` on M1/M2 (`g13/g14`) vs M3+ (`g15+`) | Kernels tuned on M3–M5 Dynamic Caching overflowed M1/M2 **fixed physical register files**, collapsing occupancy or failing `maxTotalThreadsPerThreadgroup` | Lowered `g13/g14` GQA dispatch crossover (`>8` vs `>32`); gated large-register tiles (`BM=64, BN=64`) off on `g13/g14` | **1.12x–6.5x SDPA speedup** on M1/M2 (`#4973`); restored launch validity (`#4643`) |
| **`TensorFold` `94ef7476`, `0957249b`, `829622ab`** | `[apple-silicon-metal]` | MoE `Q8_0` GEMV across M1 Max, M2 Ultra, M4 Max | Full `#pragma unroll` spilled M2 Ultra **`47 -> 3 tok/s` (-94%)**; `unroll(2)` boosted M4 Max (`+21%`, Dynamic Caching) but **regressed M1 Max (`-9.6%`)**! | Disabled unrolling on M1/M2 (`g13/g14`) and enabled `unroll(2)` only where Dynamic Caching absorbs live loads | **15.7x recovery** on M2 Ultra (`3 -> 47 tok/s`), **+21%** on M4 Max (`49 -> 59.3 tok/s`) |
| **`TensorFold` `3982297c`** | `[apple-silicon-metal]` | Metal `Q4_K` GEMV (`256`-weight super-blocks) | Per-thread C arrays `uchar sc_bytes[12]`, `float d_sc[8]`, `d_mn[8]` forced MSL compiler to allocate **thread-local stack in DRAM**; `NR0=4` doubled live regs | Replaced arrays with 2-subblock streaming scalars (`sc0, sc1, mn0, mn1`), hoisted `x_shared` to `256 B` TG SRAM, cut `NR0: 4 -> 2` | **3.44x E2E speedup** (`4.8 -> 16.5 tok/s`) |
| **`TensorFold` `3d644bf3`** | `[vulkan-intel-xpu-webgpu]` `[amd-rocm-hip]` | Vulkan `Q8_0` GEMV on RDNA3.5 (`gfx1151` Radeon 8060S) | `ROWS_PER_SG=4` + 2-way unroll (`float acc[4][2]`) + VGPR-cached `float x_local[8]` spilled VGPRs to scratch VRAM | Cut `ROWS_PER_SG: 4 -> 2`, `acc[2]`, moved `x` tile from VGPRs into shared memory (`LDS`) | **2.88x E2E speedup** (`4.2 -> 12.1 tok/s` on 27B) |
| **`TensorFold` `35c5c759`** | `[amd-rocm-hip]` | HIP MoE down-proj (`K=17408`) on RDNA3.5 (`gfx1151`) | Caching full `K=17408` activation row needed `68 KB > 64 KB RDNA3.5 LDS cap`, falling back to uncached `NR=4, UNROLL=2` kernel that spilled VGPRs | Tiled `K` into **8 KB LDS chunks (`TILE_K=2048`)** + cut `NR: 4 -> 2` | **2.1x MoE kernel / +26.8% E2E** (`15.7 -> 19.9 tok/s`) |
| **`llama.cpp` `#20521` (`3f8cf5c78`), `1f8498070`** | `[vulkan-intel-xpu-webgpu]` | Vulkan `coopmat` & MoE shaders across SPIR-V drivers | Converting tile bounds from `#define` to SPIR-V `Specialization Constants` prevented `glslc` from scalarizing `float acc[TILE_M]` into VGPRs -> private-memory scratch spill | Restored compile-time `#define` for all register-array dimensions + added CI `VK_KHR_pipeline_executable_properties` spill gate (`1f8498070`) | Recovered **2x–5x throughput** & blocked future VGPR regressions in CI |
| **`mlx-core` `#5069` (`097d7f460`)** | `[cuda-nvidia]` | CuTe `grouped_gemm` on RTX 3090/4090 (`SM86`/`SM89`) vs A100 (`SM80`) | Compiled 3-stage pipeline assuming SM80's `164 KiB` SMEM, crashing at runtime on SM86/SM89 (`99 KiB` max opt-in SMEM) | Queried `cudaDevAttrMaxSharedMemoryPerBlockOptin` dynamically and clamped stages `3 -> 2` when `smem > max_smem` | Eliminated runtime launch crash at near-zero perf loss |
| **`FlashInfer` `#844` (`88e3dee17c`)** | `[cuda-nvidia]` | SM80 Ampere Absorbed MLA Decode (`D_qk=576, D_vo=512`) | Symmetric warps holding both `576` QK fragments and `512` FP32 VO accumulators exceeded CUDA's `255` regs/thread hardware ceiling | Split **18 warps asymmetrically** (`4 load + 4 QK-MMA + 2 softmax + 8 PV-MMA`), balancing 64K SM regs with zero spills | Full Tensor Core MLA decode on SM80 without register spill |

### 3.2 Three Universal Register & Occupancy Engineering Laws

1. **`[common]` Algebraic Contraction & State-Layout Diet Before Unroll Tuning**:
   - Before shrinking tile sizes, check whether **matrix multiplication associativity** or **truncated series** shrinks peak live state (`mlx-core` `#5074`: `64 -> 8` floats via right-to-left contraction $K S$ first + 6-mul Neumann series).
   - For recurrent/linear attention (`GDN` / `Mamba-2`), store state transposed as **`[N, H_v, V, K]` (`K`-contiguous)** (`SGLang` `#20283`) and partition across SIMD lanes (`4 lanes/row` with 2-step `simd_shuffle_xor` butterfly, `mlx-lm` `#1559` **1.88x**), keeping 100% of recurrent state in registers with coalesced vector loads and zero shared memory.

2. **`[apple-silicon-metal]` `[cuda-nvidia]` `[amd-rocm-hip]` Generational Hardware Partitioning Must Gate Unroll, Rows-per-Warp & Pipeline Stages**:
   - **Apple Silicon Split (`g13/g14` vs `g15/g16` vs `g17`)**: M1/M2 (`g13/g14`) have **fixed per-core register files** where `unroll(2)` or `NR=4` drops occupancy (`-9.6%` to `-94%`), whereas M3/M4 (`g15/g16`) **Dynamic Caching** dynamically borrows L1/TG SRAM to absorb extra registers (`+21%`), and M5 (`g17`) adds 4x SIMD-group **NAX `matmul2d`** TensorOps requiring deeper `BM=64, BN=64` tiles (`#4233`) that *still* benefit from `rows/sg: 4 -> 2` at wide `N >= 4096` (`#3961`). Never ship one static unroll/tile heuristic across `g13..g17`.
   - **CUDA SM Sub-Architecture Split (`SM80/SM90` vs `SM86/SM89/SM120`)**: Consumer/workstation RTX (`SM86/SM89/SM120`) has **99–100 KiB** max opt-in SMEM vs `164–228 KiB` on `SM80/SM90`. Always query `cudaDevAttrMaxSharedMemoryPerBlockOptin` before selecting multi-stage ping-pong pipelines (`#5069`), and use **asymmetric warp specialization** (`FlashInfer` `#844`) whenever wide head dims (`D = 256..576`) push homogeneous warps past `255` registers/thread.
   - **AMD RDNA3.5/4 `64 KiB` LDS Tiling (`TensorFold` `35c5c759`)**: Never gate shared-memory input caching as all-or-nothing (`full_K <= 64 KiB ? cached : uncached`). Tile the `K`-loop into fixed `8 KiB` (`TILE_K = 2048`) LDS chunks so wide MoE projections (`K = 17,408+`) retain LDS vector reuse at `NR = 2` without spilling VGPRs.

3. **`[vulkan-intel-xpu-webgpu]` `[apple-silicon-metal]` `[cuda-nvidia]` Compiler Scalarization Rules & Automated CI Spill Gates**:
   - **Never size thread-private arrays via runtime values or SPIR-V `Specialization Constants`** (`llama.cpp` `#20521`) or dynamically index local C arrays in MSL (`TensorFold` `3982297c`); use compile-time `#define` / C++ template constants for register arrays and stream sub-block scales into named scalar variables.
   - **Automate spill detection in CI**: inspect `VK_KHR_pipeline_executable_properties` (`scratch_memory_size == 0`, `llama.cpp` `1f8498070`), `nvcc --ptxas-options=-v` (`0 bytes spill stores, 0 bytes spill loads`), `hipcc --save-temps` (`scratch_byte_size: 0`), and Metal `MTLComputePipelineState.maxTotalThreadsPerThreadgroup` (`mlx-core` `#4643`).

---

## 4. Beyond-SOTA Synthesis: 5 Cross-Pollinated Kernel & Allocator Breakthroughs

No existing open-source or vendor engine combines all of the mechanisms uncovered across these 7 codebases. Below are **5 concrete, buildable Beyond-SOTA designs** ready to codify into `inference-runtime-skills`.

---

### Breakthrough 1: `Cascade-Skip-GQA-2Pass` — Persistent L2-Pinned Matrix-Folded Decode & Tree-Verify Megakernel

- **Cross-Pollinated Lineage**:
  - `llama.cpp` GQA-folded-into-MMA-`M` (`36fbccab9` 3.68x, `f6d06b54b` Vulkan `coopmat`) + `mlx-lm` NAX `sparse_mla_attend` (`#2027` 1.57x)
  - `TensorFold` `(rows, heads, slices)` L2-hot KV grid order (`ed4cd935` +33%), 16-subgroup Pass-2 merge (`56ef8c9d` +42%), and `uint64_t` tree-speculative causal bitmask (`5da02784`)
  - `mlx-core` multi-factor dynamic block scaling (`#1597`), `TK=4` unrolling (`#4596` 1.66x), and zero-cost online-softmax sinks (`#3118`)
  - `TensorRT-Edge-LLM` calibrated Skip-Softmax (`7e5082f` 30–55% $PV$ skip) + fused RoPE/KV update (`4dc2e0b`)
  - `FlashInfer` multi-level online-LSE Cascade prefix merge (`cascade.py`) + POD persistent tile scheduling (`#858`)

- **Why Current Engines Fall Short**:
  - `mlx-core`'s Metal 2-pass decode uses scalar/SIMD dot products even at `G = 8..16` (`#4380`), skips 0% of low-weight $V$ tiles, and materializes float/bool masks for arbitrary trees.
  - `TRT-Edge-LLM` has Skip-Softmax + FP8 XQA, but lacks multi-level Cascade prefix sharing and cross-vendor Metal/Vulkan/ROCm portability.
  - `llama.cpp` folds GQA into MMA `M`, but lacks Skip-Softmax, L2-hot `(rows, heads, slices)` split-KV scheduling, and zero-cost sinks.

- **Unified Architecture (`[common]` Core + Platform Backends)**:
  1. **`[common]` Fused Epilogue-In + Matrix-Folded `Q`**: Fuse QK-RMSNorm + partial RoPE + in-place KV cache write (`TensorFold` `fe83d209` / `TRT-Edge-LLM` `4dc2e0b`). Reshape $Q$ per KV head as `Q_folded[H_kv, M_eff, D]` where `M_eff = G * qL` (`qL = 1` single decode $\to M_{\text{eff}} = 8..16$; `qL = 8` tree verify $\to M_{\text{eff}} = 64..128`), hitting dense `16x16` hardware matrix units from `qL = 1` upward!
  2. **`[common]` Tree Bitmask + Zero-Cost Sink Seed**: Pass a 64-byte uniform `uint64_t tree_mask[64]` (`TensorFold` `5da02784`) for arbitrary Eagle/DFlash2 draft trees; seed slice `0` online softmax with `(m = s_sink, l = 1.0, o = 0)` (`mlx-core` `#3118`).
  3. **`[common]` L2-Pinned Grid + Calibrated Skip-Softmax**: Launch grid as **`(ceil(M_eff / BM), H_kv, S_dyn)`** (`S_dyn` scaled by `cores / (B * H_kv)` over `visible_suffix_kL`). After computing each `BM x BN` score tile $S = Q_{\text{folded}} K_{\text{tile}}^T$:
     ```cpp
     // [common] Calibrated Skip-Softmax gate inside GQA-folded Split-KV Pass 1
     float m_tile = row_max(S_tile);
     float m_next = fmaxf(m_running, m_tile);
     if (exp2f((m_tile - m_next) * LOG2E) < skip_lambda * inv_visible_kL) {
       continue; // Skip exp2f(S_tile), skip V_tile DRAM load, skip P * V_tile MMA!
     }
     ```
  4. **`[common]` Cascade LSE Pass-2 Wide Merge**: A 256-thread (8–16 subgroup) Pass-2 reducer merges `(O_prefix, LSE_prefix)` from cached shared system/RAG prefixes (`FlashInfer`) with the `S_dyn` suffix partials in one pass.
  5. **Platform Instantiations**:
     - **`[cuda-nvidia]`**: Persistent POD-scheduled CuTe/PTX kernel (`mma.sync` / `wgmma` / `tcgen05` + `fp8_e4m3` Q/KV on SM89/SM100/SM120; asymmetric `4+4+2+8` warps when `D >= 256`).
     - **`[apple-silicon-metal]`**: `simdgroup_matrix` (`g13..g16`, `G*HPT*D*4 <= 32 KiB`) and `matmul2d` NAX (`g17` M5) replacing scalar `sdpa_vector_2pass_1_gqa`.
     - **`[amd-rocm-hip]` & `[vulkan-intel-xpu-webgpu]`**: `rocwmma` / `v_wmma_f32_16x16x16` and SPIR-V `VK_KHR_cooperative_matrix` with `#define`-fixed accumulator arrays + Xe2 `(rows, heads, slices)` L2 residency.

- **Projected Impact**: **1.5x–2.4x faster long-context (`16K–128K`) GQA & tree-speculative decode** across Metal M3–M5, CUDA, ROCm, and Intel Xe2, plus near-zero prefix recompute on shared system prompts.

---

### Breakthrough 2: `Fused-TQ4-DP4A` — Single-Pass Smem-Aliased Codebook/Integer Quantized KV with `<think>` Span Compaction

- **Cross-Pollinated Lineage**:
  - `mlx-core` token-major quantized KV layout (`#1564`, $O(1)$ per-token append along `D`) + `mlx-lm` deferred `quantized_kv_start` (`60358be`)
  - `ExecuTorch` / MLX **TurboQuant `TQ4`** (`#19866` `5395f2084e`: 4-bit vector codebook + per-head L2 norm, `< 3%` quality/speed overhead at 64K)
  - `llama.cpp` fused quantized FlashAttention (`f7e7aa1ba`, `5dcfeef49`: on-the-fly `Q8_1` query/prob quantization + `KQ`-shared-memory-aliased `P` tile + `dp4a`, **+18.4%–58%**)
  - `mlx-lm` (`#911` `b672cd8`) + `vLLM` (`#43797` `e001f444cd`) + `LiteRT-LM` (`c3724b0d9e`) `<think>` reasoning-span KV checkpointing & post-turn compaction

- **Why Current Engines Fall Short**:
  - `mlx-core` (`#1564`) runs quantized KV as **two separate kernels** (`qmv` $\to$ DRAM score matrix $\to$ `softmax` $\to$ `qvm_split_k`), paying `O(B * H_q * L_kv)` DRAM read+write traffic that grows linearly with context!
  - `llama.cpp` fuses quantized FA with `KQ`-aliased SMEM (`5dcfeef49`), but lacks `TQ4` outlier-resilient vector codebooks, `mxfp4`/`nvfp4` microscaling, and automatic `<think>` span eviction.

- **Unified Architecture (`[common]` Core + Platform Backends)**:
  1. **`[common]` Tiered Ring + Cold `TQ4`/`MXFP4` KV Store**: Keep a small recent-token FP16/BF16 ring (`W_hot = 256..1024` tokens, generalizing `mlx-lm` `quantized_kv_start`) for exact local precision and zero-overhead short prompts; asynchronously quantize aging tokens in chunks into `TQ4` (4-bit codebook + L2 norm) or hardware `MXFP4`/`FP8` along `head_dim`.
  2. **`[common]` Single-Pass Fused Online-Softmax Kernel with `KQ` $\leftrightarrow$ `P_q` SMEM Aliasing**: Eliminate `mlx-core`'s intermediate DRAM score tensor completely! Inside each split-KV block:
     - Quantize `Q_folded` once into register `Q8_1` / `MXFP8` (`llama.cpp` `5dcfeef49`).
     - Compute `S_tile` directly against compressed `K_q` (`dp4a` / `TQ4` 16-entry register LUT via `simd_shuffle` / `__shfl_sync` / `vtbl`, zero SMEM LUT bank conflicts!).
     - Run Skip-Softmax gate + online softmax in registers, then **alias the `S_tile` shared-memory buffer** to store quantized probabilities `P_q` (`Q8_1` / `FP8`) and accumulate `P_q * V_q` in-place—zero FP16 KV dequantization and zero extra shared memory!
  3. **`[common]` Zero-Recompute `<think>` Span Compaction**: Snapshot recurrent/KV state right before `<think>` (`mlx-lm` `#911` / `LiteRT-LM` `c3724b0d9e`); upon emitting `</think>`, compact the reasoning KV span out of the cold `TQ4` store (re-applying RoPE delta only to the concise final answer tokens, or switching to `k == v` V-less KV where supported `llama.cpp` `3f1ae2e32`).
  4. **Platform Instantiations**:
     - **`[cuda-nvidia]` & `[amd-rocm-hip]`**: `dp4a` / `__builtin_amdgcn_sudot4` for `Q8_1 x TQ4/Q4_0`, or native Blackwell `tcgen05` `MXFP4`/`NVFP4` & Ada/Hopper `FP8` MMA.
     - **`[apple-silicon-metal]`**: Register-LUT `simd_shuffle` `TQ4` / `qmv_fast` dot products fused with `sdpa_vector_2pass` online softmax (eliminating the DRAM `[B, H_q, qL, kL]` score allocation in `mlx/backend/metal/quantized.cpp`).
     - **`[mobile-npu-arm-cpu]` & `[vulkan-intel-xpu-webgpu]`**: ARM `SDOT`/`I8MM` and SPIR-V `OpSDotKHR` (`VK_KHR_shader_integer_dot_product`) with `KQ`-aliased workgroup memory.

- **Projected Impact**: **3.5x–4.0x KV memory compression**, **+20%–45% faster 32K–128K quantized KV decode** vs `mlx-core`'s 2-pass `qmv+qvm` (by eliminating score-matrix DRAM traffic and FP16 dequant), and **50%–80% multi-turn agent KV reduction** via `<think>` span compaction.

---

### Breakthrough 3: `Elastic-Quadrant-VMM` — Virtual-Address-Pinned Hybrid Arena with Sharded Residency & 4-Quadrant UMA Loader

- **Cross-Pollinated Lineage**:
  - `vLLM` `cuMemAddressReserve` + `cuMemMap` virtual KV cache (`#56492` `860da3dafd`) + unified Mamba/SWA/Full-Attention LCM byte-arena (`#37853`) + cross-dtype `NaN`-guard zeroing (`#35219`) + UVA read-once bitmask rule (`#71717`)
  - `mlx-core` sharded 5%-capped `MTLResidencySet`s (`#4211` 56.3x, `#4883` `mmap` exclusion), 3-tier allocator + host-pointer `BufferCache` quarantine (`#4868` 80x fix, `#2725` 7.92x), and dual-slop `BufferCache` (`buffer_cache.h`)
  - `ExecuTorch` AOT greedy-by-size interval planner + view-op erasure (`#22651`, `#25695`)
  - `llama.cpp` non-Metal iGPU `mmap` disable (`3097f1967`) + post-repack `MADV_DONTNEED` (`88fadeac3`)
  - `TRT-Edge-LLM` non-coherent Jetson `cudaMalloc` + chunked `fread` staging (`a15f050`, `80df10a` -50% peak RAM)
  - `LiteRT-LM` 16 KB page-aligned lazy container (`e00152a0`), COW-safe `MADV_DONTNEED` (`df33afedd2`), unnamed Windows mapping (`13d4cd992f`), and selective recurrent-only reset (`987620d48a`)

- **Why Current Engines Fall Short**:
  - Server VMM allocators (`vLLM`) lack edge UMA coherency detection and Metal sharded residency.
  - Desktop/edge runtimes (`mlx-core`, `llama.cpp`, `TensorFold`, `LiteRT-LM`) either lack VMM `cuMemMap` pointer-stable elastic KV growth (forcing over-reservation or reallocation/re-capture) or hardcode platform-specific `mmap` assumptions that break when ported across Apple Silicon, Strix Halo, DGX Spark, Jetson Thor, and Windows/Android.

- **Unified Architecture (`[common]` Core + Platform Backends)**:
  1. **`[common]` 4-Quadrant Hardware-Coherency Loader**: On startup, classify `(OS, GPU_Backend, is_UMA, has_HW_IO_Coherency, has_NoCopy_Buffer)` into Q1–Q4 (§2.3):
     - **Q1 (`[apple-silicon-metal]`)**: 16 KB-aligned lazy `mmap` + immediate `MADV_DONTNEED` + exclude `mmap` from `<= 32` sharded `MTLResidencySet`s (`<= 5%` working set each) + `mx.synchronize` before teardown unwiring.
     - **Q2 (`[amd-rocm-hip]` `[vulkan-intel-xpu-webgpu]` `[cuda-nvidia]` Linux/Win UMA)**: Auto-disable `mmap`; stream directly via `DirectIO` / 4 MiB offset-sorted staging (`LiteRT-LM` `35b09b1874`) into single-copy driver memory.
     - **Q3 (`[cuda-nvidia]` non-coherent Tegra/Orin/Thor)**: Allocate L2-cached `cudaMalloc` + double-buffered chunked `fread` strictly `< 0.8 * free_ram`.
     - **Q4 (`[mobile-npu-arm-cpu]` / CPU repack)**: Immediately `MADV_DONTNEED` / `DiscardVirtualMemory` clean source pages after repacking (`llama.cpp` `88fadeac3`), while tracking a `dirty_cow_bitmap` so `MADV_DONTNEED` is **never** called on in-place-patched `MAP_PRIVATE` pages (`LiteRT-LM` `df33afedd2`).
  2. **`[common]` Unified LCM Hybrid State Arena + Safe State Recycling**:
     - Allocate Full-Attention KV, SWA rings, and Mamba/GDN recurrent state from **one virtual byte-arena** (`page_bytes = LCM(...)`) using deterministic host logical counters.
     - Track `last_dtype_class` (`FLOAT_RECURRENT` vs `MASKED_KV`) per physical page: trigger async zeroing *only* on `FLOAT_RECURRENT -> MASKED_KV` transitions (preventing `0.0 * NaN = NaN` `vLLM` `#35219`) and on active recurrent ping-pong banks during session reset (avoiding untouched KV page faults `LiteRT-LM` `987620d48a`).
  3. **Platform VMM & Scratch Instantiations**:
     - **`[cuda-nvidia]` & `[amd-rocm-hip]`**: Reserve full max-context virtual range via `cuMemAddressReserve` / `hipMemAddressReserve` so CUDA/HIP Graphs and capacity-keyed cuDNN plans (`mlx-core` `#5061`) bind immutable pointers at startup while `cuMemMap` commits/unmaps 2 MiB physical chunks elastically; enforce strict host-pointer quarantine in `BufferCache` (`#4868`).
     - **`[apple-silicon-metal]`**: Reserve virtual address space or pre-allocate page-aligned virtual slabs mapped into sharded `MTLResidencySet`s as `L_vis` crosses shard boundaries; sub-allocate `< 256 B` scalars from 1 MiB `MTLHeap` (`#1911`) and reuse `>= 256 B` scratch via dual-slop `min(2R, R + 32 KiB)`.
     - **`[mobile-npu-arm-cpu]`**: Compile static activation lifetimes offline via `ExecuTorch` greedy-by-size interval packing with `cat`/`slice` view erasure (`#22651`).

- **Projected Impact**: Eliminates **100% of cross-platform UMA 2x-RAM OOMs**, prevents **56x–106x residency/PCIe/cuDNN cliffs**, enables **zero-recapture elastic KV paging under CUDA/HIP Graphs**, and cuts hybrid Mamba+Attention memory waste by **30%–50%**.

---

### Breakthrough 4: `Arch-Aware Register Diet & Spill-Gate` — Algebraic Contraction + Asymmetric-Role Codegen + CI Binary Verification

- **Cross-Pollinated Lineage**:
  - `mlx-core` algebraic contraction re-association & masked Neumann series (`#5074` `64 -> 8` floats, 1.51x) + Apple `g13/g14` vs `g15+` vs `g17` dispatch gates (`#4973` 6.5x, `#4643`, `#3961`) + dynamic SMEM opt-in stage clamping (`#5069`)
  - `mlx-lm` (`#1559` 1.88x) + `SGLang` (`#20283`) transposed `[N, H_v, V, K]` SIMD-butterfly register-resident recurrent state
  - `FlashInfer` SM80 asymmetric warp specialization (`#844` `4 load + 4 QK-MMA + 2 softmax + 8 PV-MMA`)
  - `TensorFold` 8 KiB tiled-LDS MoE GEMV (`35c5c759` 2.1x), MSL stack-array elimination (`3982297c` 3.44x), and RDNA3.5 `ROWS_PER_SG=2` diet (`3d644bf3` 2.88x)
  - `llama.cpp` `#define`-locked SPIR-V register arrays (`#20521` 2–5x) + automated CI pipeline spill gate (`1f8498070`)

- **Unified Architecture (`[common]` Passes + Platform Dispatch Tables)**:
  1. **`[common]` Pre-Codegen Algebraic & Layout Pass**:
     - Re-associate multilinear attention/recurrent state updates so the largest dimension (`D` or `K`) contracts *first* before outer state updates (`mlx-core` `#5074`), and replace small triangular/chuck inversions `(I + A)^-1` with bounded-depth masked Neumann series `(I - A + A^2 - ...)`.
     - Transpose recurrent linear-attention states to `[N, H_v, V, K]` (`K` contiguous) partitioned across `4` SIMD lanes/row via `xor` butterfly shuffles (zero shared memory!).
     - Ban dynamic indexing of thread-local C arrays across all shader backends; require `#define` / constexpr template bounds for accumulator arrays and scalarize loop-carried scale unpacking (`2` sub-blocks live at once).
  2. **Platform-Specific Occupancy & Role Dispatch**:
     - **`[cuda-nvidia]`**: Query `cudaDevAttrMaxSharedMemoryPerBlockOptin` at init to clamp pipeline stages (`#5069`); when `D >= 256` (e.g., Gemma-4 `D=256`, DeepSeek MLA `D=576/512`) threatens the `255`-reg ceiling, switch from homogeneous warps to **asymmetric producer/QK/softmax/PV warp groups** (`FlashInfer` `#844`).
     - **`[apple-silicon-metal]`**: Explicit 3-tier family table:
       - `g13/g14` (M1/M2 fixed regs): `UNROLL=1`, `NR0=2`, `sdpa_split` GQA threshold `> 8`, cap tile `BM*BN <= 2048`.
       - `g15/g16` (M3/M4 Dynamic Caching): `UNROLL=2`, `NR0=4` (`2` at `N >= 4096`), `sdpa_split` threshold `> 32`.
       - `g17+` (M5+ NAX): `matmul2d` `BM=64, BN=64, BK=64..128` (`qmv_nax` at `M in [3,16]`), `NR0=2` for wide `NVFP4`.
     - **`[amd-rocm-hip]` & `[vulkan-intel-xpu-webgpu]`**: Tile GEMV/MoE shared-memory input caching in fixed **8 KiB (`TILE_K = 2048`)** chunks (`TensorFold` `35c5c759`) so `K > 16384` never falls back to uncached high-VGPR paths; cap `ROWS_PER_SG = 2` on Wave32 RDNA3.5/4 (`gfx1151`/`gfx1201`).
  3. **Automated Multi-Backend CI Spill Gate**: Fail CI whenever any decode-critical kernel reports `spill_stores > 0` (`ptxas`), `scratch_byte_size > 0` (`hipcc`), `scratch_memory_size > 0` (`VK_KHR_pipeline_executable_properties`), or `maxTotalThreadsPerThreadgroup < required_threads` (`MTLComputePipelineState`).

- **Projected Impact**: Eliminates **2x–15x generational performance cliffs** out-of-the-box across M1$\to$M5, SM80$\to$SM120, RDNA3$\to$RDNA4, and Vulkan SPIR-V, while delivering **1.5x–1.9x faster hybrid GDN/Mamba decode**.

---

### Breakthrough 5: `Zero-Sync Speculative Block Pipeline` — `FutureMap` + ARM64 `WFE` + Capacity-Keyed Graph Replay for Parallel Block Drafting (`DFlash2`)

- **Cross-Pollinated Lineage**:
  - `vLLM` **DFlash2** 1-pass parallel block drafting (`#52816` `2e62e39df2` +37% TPS) + runtime EMA survival-budget control (`#47808` `76a614474e` +17%–42%) + `LiteRT-LM` adaptive MTP disabling (`952bf286`)
  - `mlx-core` capacity-keyed `unslice_kv` graph plans (`#5061` 106x), CC 12.1 single-root `cudaGraphExecUpdate` (`#4745`), persistent untracked Metal encoders (`#1509`), and `M in [3, 16]` `qmv_mma` / `qmv_nax` + `sdpa_split` (`#4723` 2.20x)
  - `SGLang` GPU-resident `FutureMap` (`#11210` `65f2136f83`) + `LiteRT-LM` zero-CPU-roundtrip GPU sampling (`faba3507`) & ARM64 `LDAXR`/`WFE` userspace command-buffer spin-wait (`39889f6f68` +15%–25% over `waitUntilCompleted`)
  - `TRT-Edge-LLM` selective Eagle SSM state gather (`ac90e6e`) + chunked verify LM-head workspace (`f4477ae` >1 GB saved)
  - `mlx-core` Thunderbolt 5 RDMA `jaccl` zero-copy mesh (`#2903`) / `SGLang` fused `allreduce + RMSNorm` (`#20836`)

- **Why Current Engines Fall Short**:
  - Autoregressive sequential drafters (`K` serial steps) spend `K x` kernel-launch/sync latency just to propose `K` tokens, and `mlx-lm` / `llama.cpp` still perform per-step or per-draft-cycle host-GPU synchronization (`waitUntilCompleted` / `cudaStreamSynchronize`), losing 15%–25% to OS XNU/Linux scheduler wakeups.
  - Conversely, `vLLM`'s DFlash2 + `FutureMap` targets datacenter CUDA servers and hasn't been fused with `mlx-core`'s `M in [3,16]` `qmv_nax`/`sdpa_split` hardware sweet spot or ARM64 `WFE` unified-memory completion signaling.

- **Unified Architecture (`[common]` Core + Platform Backends)**:
  1. **`[common]` 1-Pass Parallel Block Drafter (`DFlash2`) Matched to Hardware `M=8..16` Sweet Spot**: Instead of `K` sequential `M=1` draft steps, run **1 forward pass** of a lightweight 5-layer parallel block drafter conditioned on target hidden states (`vLLM` `#52816`) to emit `K = 8` or `16` candidate tokens simultaneously. Notice the synergy: **both the drafter pass (`M = K = 8..16`) and the target verification pass (`M = K + 1 = 9..17`) now execute inside the dense matrix-unit sweet spot** (`mlx-core` `qmv_nax` / `qmv_mma` / `sdpa_split` / `Cascade-Skip-GQA-2Pass`), completely eliminating `M = 1` matrix-row starvation from *both* draft and target models!
  2. **`[common]` GPU-Resident `FutureMap` + Selective Hybrid State Rollback + Chunked LM-Head**:
     - Draft sampling, target verification, rejection-sampling acceptance, RoPE position offset updates, and Mamba/GDN selective state gather (`TRT-Edge-LLM` `ac90e6e`) write directly to fixed-address GPU `FutureMap` slots (`SGLang` `#11210`)—zero host readback between draft and verify!
     - Chunk the `[K+1, Vocab]` verification LM-head (`TRT-Edge-LLM` `f4477ae`) when `Vocab >= 128K` on memory-constrained devices to save `> 1 GB` scratch without splitting trunk layers.
     - Gate `K` dynamically via closed-loop EMA speedup tracking (`vLLM` `#47808` + `LiteRT-LM` `952bf286`): shrink `K -> 4 -> 0` automatically when acceptance drops or batch load rises.
  3. **Platform Graph & Completion Instantiations**:
     - **`[apple-silicon-metal]` `[mobile-npu-arm-cpu]`**: Encode draft + verify into persistent untracked Metal command encoders (`mlx-core` `#1509`) over capacity-keyed KV buffers; signal step completion via a unified-memory atomic word polled on ARM64 efficiency/performance cores with **`LDAXR` + `WFE` (`Wait-For-Event`)** (`LiteRT-LM` `39889f6f68`), bypassing XNU `MTLCommandBuffer` callback wakeups (**+15%–25% E2E decode**). On multi-Mac clusters, fuse post-attention `jaccl` Thunderbolt 5 RDMA all-reduce (`#2903`) with `RMSNorm`.
     - **`[cuda-nvidia]` & `[amd-rocm-hip]`**: Capture the entire `[Draft(M=K) -> Sample -> TargetVerify(M=K+1) -> Accept/Rollback]` cycle as a capacity-keyed (`unslice_kv` `#5061`) single-root CUDA/HIP Graph updated via fast-path `cudaGraphExecUpdate` (`mlx-core` `#4745`), using fused one-shot `allreduce + RMSNorm` (`SGLang` `#20836`) across multi-GPU NVLink/XGMI.

- **Projected Impact**: **2.2x–3.4x single-stream decode throughput** over baseline autoregressive `M = 1` decode, while eliminating OS wakeup jitter on Apple Silicon / ARM edge SoCs and eliminating 106x graph-recompile stalls on CUDA.

---

## 5. Implemented Skill Mapping (`skills/`)

Every finding from this domain synthesis is implemented across the live **26-skill suite** (`skills/common/*` and the **6** `skills/platforms/*` tracks):

| Implemented Skill (`skills/`) | Scope Tag | Core Laws, Thresholds & Guardrails Encoded |
| :--- | :--- | :--- |
| [`attention-kernel-scheduling-and-split-kv`](../../skills/common/attention-kernel-scheduling-and-split-kv/SKILL.md) | `[common]` | Dynamic occupancy-aware Split-KV scaling; `(rows, heads, slices)` L2-hot grid ordering; multi-subgroup Pass-2 merge; GQA-into-`M` matrix folding; zero-V-load reverse-K MLA; online-LSE Cascade merge; ban Split-`D` |
| [`kv-quantization-and-tail-accuracy`](../../skills/common/kv-quantization-and-tail-accuracy/SKILL.md) & [`radix-kv-prefix-and-swa-caching`](../../skills/common/radix-kv-prefix-and-swa-caching/SKILL.md) | `[common]` | Walsh-Hadamard `K8V4`/`TQ4`/`FP8` KV with `(vendor, arch)` dispatch; integer `PV` `log2(v_scale)` folding; `<think>` 3-phase KV compaction; bounded SWA ring & `K=V` sharing |
| [`liveness-safe-graph-fusion-and-arenas`](../../skills/common/liveness-safe-graph-fusion-and-arenas/SKILL.md) & [`memory-arbitration-elastic-kv-and-expert-tiering`](../../skills/common/memory-arbitration-elastic-kv-and-expert-tiering/SKILL.md) | `[common]` | `1.02x`-RSS stream-repack-evict; compile-time view erasure + `alloc_dep` liveness edges; `<16 KB` host-pinned quarantine; marginal `s/B` shadow-priced memory arbitration |
| [`hybrid-recurrent-and-sparse-attention`](../../skills/common/hybrid-recurrent-and-sparse-attention/SKILL.md) & [`five-gate-verification-and-negative-results`](../../skills/common/five-gate-verification-and-negative-results/SKILL.md) | `[common]` | Right-to-left contraction & Neumann inverse; transposed `[Pool, HV, V, K]` recurrent state; `fill(0)` NaN-safe reset (`0.0 * NaN = NaN`); automated CI zero-spill & dual accuracy gates |
| [`adaptive-speculative-decoding`](../../skills/common/adaptive-speculative-decoding/SKILL.md) & [`zero-bubble-async-pipeline-and-sampling`](../../skills/common/zero-bubble-async-pipeline-and-sampling/SKILL.md) | `[common]` | Capacity-keyed graph caching; GPU-resident `FutureMap` / `async_eval` 1-step-ahead relay; 1-pass `DFlash2` block drafting + `DDTree` pruning; closed-loop EMA survival gating |
| [`cuda-graphs-pdl-and-virtual-kv`](../../skills/platforms/cuda-nvidia/cuda-graphs-pdl-and-virtual-kv/SKILL.md) & [`blackwell-sm100-vs-sm120-kernels`](../../skills/platforms/cuda-nvidia/blackwell-sm100-vs-sm120-kernels/SKILL.md) | `[cuda-nvidia]` | `cuMemAddressReserve`+`cuMemMap` virtual KV; 512-node chunked CUDA Graphs + GB10 single-root update; `SM80/90` vs `SM86/89/120` SMEM caps; `SM100/110` TMEM vs `SM120/121` `mma.sync` |
| [`metal-simdgroup-nax-and-quant-kernels`](../../skills/platforms/apple-silicon-metal/metal-simdgroup-nax-and-quant-kernels/SKILL.md) & [`unified-memory-residency-and-command-encoders`](../../skills/platforms/apple-silicon-metal/unified-memory-residency-and-command-encoders/SKILL.md) | `[apple-silicon-metal]` | `<=32` sharded `MTLResidencySet`s (`100 ms` renewal, exclude `mmap`); `g13/g14` fixed-reg diet vs `g15/g16` Dynamic Caching vs `g17` M5 NAX; persistent untracked encoders + `LDAXR/WFE` + `jaccl` TB5 RDMA |
| [`rdna-cdna-wmma-and-vgpr-discipline`](../../skills/platforms/amd-rocm-hip/rdna-cdna-wmma-and-vgpr-discipline/SKILL.md) | `[amd-rocm-hip]` | `gfx1151`/`gfx1201` 0-bit-exact INT8 WMMA prefill vs RDNA4 BF16 1-ULP recurrent guard; multi-row shared KV walk; Wave32 VGPR cap (`scratch_byte_size == 0` CI gate) |
| [`vulkan-coopmat-command-batching-and-tp`](../../skills/platforms/vulkan-intel-xpu-webgpu/vulkan-coopmat-command-batching-and-tp/SKILL.md) & [`intel-xe2-sycl-and-webgpu-streaming`](../../skills/platforms/vulkan-intel-xpu-webgpu/intel-xe2-sycl-and-webgpu-streaming/SKILL.md) | `[vulkan-intel-xpu-webgpu]` | SPIR-V `#define` vs `SpecConstant` scalarization; `VK_KHR_cooperative_matrix` GQA fold; Intel Xe2 `(rows, heads, slices)` L2 KV grid (`9952ca533`) & 16-subgroup merge (`8a1302e10`); WebGPU 4 MiB streaming |
| [`heterogeneous-npu-disaggregation-and-zero-copy`](../../skills/platforms/mobile-npu-arm-cpu/heterogeneous-npu-disaggregation-and-zero-copy/SKILL.md) & [`arm-kleidiai-sme-sve-and-big-little-scheduling`](../../skills/platforms/mobile-npu-arm-cpu/arm-kleidiai-sme-sve-and-big-little-scheduling/SKILL.md) | `[mobile-npu-arm-cpu]` | 30x role-keyed NPU binary cache; `AHardwareBuffer`/`DMA-BUF` zero-copy KV; `-3 GB` single-delegate CPU fallback drop; COW-safe `MADV_DONTNEED`; `smidr_el1` SME SMCU cap & prime-core pinning |
| [`tiered-nvme-uma-and-os-vm-streaming`](../../skills/platforms/host-os-storage-io/tiered-nvme-uma-and-os-vm-streaming/SKILL.md) | `[host-os-storage-io]` | 4-Quadrant UMA `mmap` vs `O_DIRECT`/`io_uring`/`IOCP` streaming; Linux/Windows UMA `mmap` disable (`-50%` RSS); WDDM/RADV/WSL2 budget clamps; NVMe APST keepalives |
