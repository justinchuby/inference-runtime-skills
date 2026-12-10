# MLX Core Engine & Kernels (`ml-explore/mlx`) — Phase 1 Deep-Dive Findings

**Repository:** `ml-explore/mlx` (`HEAD` / `origin/main` @ `c22548bf9`, analyzed 2026-12-10)  
**Scope:** C++ core graph runtime, compiler/fusion engine, Metal & CUDA dense/quantized/MoE matmul kernels, flash & linear attention kernels, unified/tiered memory allocators, custom JIT primitives, Thunderbolt 5 RDMA (`jaccl`), and historical performance cliffs/reverts in `mlx/`.

---

## 1. Executive Architectural Thesis

MLX achieves state-of-the-art single-node and multi-node inference efficiency across Apple Silicon (M1–M6, including M5+ GPU Neural Accelerators / `NAX`) and NVIDIA GPUs (SM70–SM120, including Hopper, Blackwell B200, consumer RTX 5090, and GB10 DGX/RTX Spark) through six tightly coupled design principles:

1. **Regime-Specialized Kernel Routing Over Monolithic Kernels:** Rather than relying on one general GEMM or FlashAttention kernel, MLX partitions inference into distinct hardware-aware regimes:
   - $M = 1$ pure vector decode (`gemv`, `qmv_fast`, `qmv_quad`, `fp_qmv`)
   - $M \in [2, 16]$ small-batch / speculative-verification matrix-vector hybrids (`qmv_mma`, `qmv_nax`, `32x32` small-$M$ Steel GEMM)
   - $M \in [17, 256]$ split-$K$ occupancy-boosted tiles (`affine_qmm_t_nax_splitk`, `fp_qmm_t_nax_splitk`, `sdpa_split`)
   - Large-$M$ compute-bound tiled MMA (`steel_gemm_fused`, `steel_gemm_fused_nax`, CuTe `qmm_sm80`/`qmm_sm90`, cuDNN graph SDPA).
2. **Zero-Overhead Asynchronous Submission:** MLX disables Metal's per-dispatch driver hazard tracking (`MTLResourceHazardTrackingModeUntracked`), keeps a single persistent `MTLComputeCommandEncoder` open across dozens of kernels, injects `MTLBarrierScopeBuffers` memory barriers *only* on true read-after-write / write-after-read buffer set intersections, and batches CUDA launches into topology-keyed, `cudaGraphExecUpdate`-reusable CUDA Graphs with host cleanup offloaded to a background `Worker` thread.
3. **Standing GPU Residency Without Monolithic Pinning Cliffs:** On Apple Silicon, MLX combines zero-copy `MTLResourceStorageModeShared` buffers, a `< 256 B` `MTLHeap` scalar sub-allocator, and **sharded `MTLResidencySet` pools** ($\le 32$ sets capped at 5% of working-set size each) so background OS/desktop GPU activity cannot evict a 400 GB+ LLM's entire wired working set at once. On CUDA, MLX strictly separates `cudaMallocAsync` device pools from `cudaMallocManaged`/`cudaMallocHost` scalar/host memory to prevent 80× PCIe page-thrashing cliffs.
4. **Width-Bounded Lazy Evaluation + CPU/GPU Pipelining:** `transforms.cpp` evaluates a width-bounded BFS tape (`MLX_BFS_MAX_WIDTH = 20`) to bound peak live activation memory while `async_eval` overlaps token $t+1$ CPU graph construction and kernel encoding with token $t$ GPU execution under a 10-task backpressure cap (`MAX_ACTIVE_TASKS = 10`).
5. **Gradual Horizontal + Vertical Subgraph Fusion with Virtual Striding:** `mlx/compile/` fuses DAGs both vertically (producer $\to$ consumer) and horizontally (sibling consumers sharing inputs), absorbing broadcasts, transposes, and slices as compile-time/argument index arithmetic (`elem_to_loc`) rather than materializing copies.
6. **Sub-20 µs Userspace RDMA Over Thunderbolt 5 (`jaccl`):** For multi-Mac tensor parallelism, `jaccl` bypasses kernel TCP sockets (~295 µs/all-reduce) via macOS `librdma` (`ibverbs`) Unconnected Queue Pairs, pre-registered page-aligned staging rings, dual-cable mesh striping, and busy-polled Completion Queues to hit **8.9–19.0 µs** 4-way `all_sum` across 2–16 KB token decode payloads.

```mermaid
flowchart LR
    Py[Model Forward t+1] -->|async_eval| Tape[Width-Bounded BFS Tape]
    Tape --> Comp[Gradual V+H Fusion]
    Comp --> Enc[Persistent Encoder / CUDA Graph]
    Cache[Bounded-Slop BufferCache] --> Enc
    Res[Sharded ResidencySets / AsyncPool] --> Cache
    Enc -->|Untracked + Explicit Fences| GPU[Metal NAX / CUDA TensorCores]
    Enc -->|CPU Comm Stream| RDMA[JACCL TB5 RDMA / NCCL]
```

---

## 2. Master Commit-Backed Optimization & Benchmark Catalog

Every quantitative delta below is extracted directly from verified commits and author benchmark tables in `ml-explore/mlx`.

| Commit SHA | PR | Subsystem | Optimization Summary | Verified Quantitative Impact |
|---|---|---|---|---|
| `09ebe730b` | [#4211](https://github.com/ml-explore/mlx/pull/4211) | Metal Residency | Shard monolithic `MTLResidencySet` into $\le 32$ sets (each $\le 5\%$ recommended working set) | **28.7×–56.3× decode speedup** on 512 GB M3 Ultra (macOS 27): Kimi-K2.6 `0.39 -> 21.96 tok/s`, MiniMax-M2.7 `0.71 -> 24.48 tok/s`, GLM-5.1 `0.46 -> 13.19 tok/s` |
| `029c87cfd` | [#5061](https://github.com/ml-explore/mlx/pull/5061) | CUDA SDPA | Reuse capacity-padded cuDNN SDPA graph for multi-query (speculative/MTP) decode slices | **106× faster per-step SDPA** on L4 (`39.4 ms -> 0.37 ms`), replay `135.5 s -> 2.5 s` (**54×**), end-to-end speculative decode `22–27 -> 50–56 tok/s` |
| `048620b9d` | [#4868](https://github.com/ml-explore/mlx/pull/4868) | CUDA Allocator | Move large host-built arrays to device memory & skip host buffers on GPU cache lookup | **~80× faster** $4096 \times 4096$ matmul on Windows/WSL/Tegra (`~700 ms -> 8.7–8.9 ms` on RTX 2000 Ada) |
| `9194ec20a` | [#2808](https://github.com/ml-explore/mlx/pull/2808) | JACCL RDMA | Thunderbolt 5 `ibverbs` RDMA full-mesh `all_sum` vs TCP `ring` over Thunderbolt | **25×–33× lower latency** on 4× M3 Ultra: **8.9 µs** (2 KB), **11.8 µs** (8 KB), **19.0 µs** (16 KB) vs **~290–308 µs** TCP ring |
| `5c89fa11e` | [#4554](https://github.com/ml-explore/mlx/pull/4554) | CUDA MoE QMM | Add sorted-expert `gather_qmm_rhs_sm80` with adaptive small-group tiles & `cp.async` tail fix | **8.25×–11.09× prompt TPS** on Qwen3-Coder-30B-A3B NVFP4 (`1,390 -> 11,466 tok/s` on RTX 5090; `692 -> 7,675 tok/s` on RTX 6000 Ada) |
| `df58b4133` | [#2725](https://github.com/ml-explore/mlx/pull/2725) | CUDA Allocator | Replace default `cudaMallocManaged` with stream-ordered `cudaMallocAsync` for GPU evals | **7.92× prompt TPS** on B200 (`4,781 -> 37,888 tok/s`) and **2.81× prompt / 1.41× decode TPS** on DGX Spark (`10.3 -> 14.6 tok/s`) on Llama-3.1-8B |
| `6a4891e5b` | [#4853](https://github.com/ml-explore/mlx/pull/4853) | CUDA MoE QMM | Add 64-column tile fast path in sorted NVFP4 `gather_qmm` for $N \equiv 64 \pmod{128}$ experts | **3.8× prompt TPS** on RTX 6000 Ada (`1,713 -> 6,567`), **2.9×** on RTX 5090 (`3,613 -> 10,567`), **2.3×** on DGX Spark (`906 -> 2,075`) for Gemma-4-26B-A4B |
| `ff64704ab` | [#4954](https://github.com/ml-explore/mlx/pull/4954) | CUDA MoE GEMM | Fast aligned `grouped_mm` kernel for `gather_mm(..., sorted_indices=True)` | **3.44×–3.63× median wall speedup** on H100 across balanced, Zipf, and sparse expert routing |
| `ba8c005c1` | [#4787](https://github.com/ml-explore/mlx/pull/4787) | Metal Affine QMV | Port `qmv_mma` to non-NAX affine 4/8-bit for $M \in [3, 16]$ (batched & speculative decode) | **2.89× batch-8 decode TPS** on M2 Pro (`70.0 -> 202.1 tok/s`, Gemma-4B-4bit); up to **3.41×** operator speedup at $M=8$ |
| `bff10220c` | [#4682](https://github.com/ml-explore/mlx/pull/4682) | Metal NAX QMM | Staged $4 \times (16 \times 64)$ single-barrier `affine_qmm_t_nax` + split-$K$ on M5 | **2.07× forward speedup** on M5 Max (`30.1 -> 14.5 ms` on d1-3B @ 85 tok); **1.94×** Llama-3.2-1B @ p128; up to **4.35×** single-op speedup |
| `914732419` | [#4781](https://github.com/ml-explore/mlx/pull/4781) | Metal NAX FP/Aff | Staged `fp_qmm_t_nax_splitk` + core-scaled split-$K$ + `affine_qmv_nax` ($M=6..16$) | **1.3×–2.6× geomean speedup** for `mxfp4`/`nvfp4`/`mxfp8` at $M=17..256$ across M5 Pro, M5 Max, M6 (up to **5.23×** single shape) |
| `9ef1889e7` | [#4973](https://github.com/ml-explore/mlx/pull/4973) | Metal SDPA | Lower pre-M3 `sdpa_vector` $\to$ `sdpa_split` crossover from $>32$ to $>8$ query rows/KV head | **1.12×–6.5× decode/verify speedup** across 60 high-GQA cases on M1/M2 (`23.27 -> 7.85 ms` at 16K keys, $4 \times 32$ GQA on M2 Max) |
| `073076ac7` | [#1597](https://github.com/ml-explore/mlx/pull/1597) | Metal SDPA | Introduce 2-pass flash decode (`sdpa_vector_2pass`) partitioning long KV caches | **Up to 2.35× total tok/s** on M2 Ultra and **1.49×** on M2 Max at 22.5K context (Qwen2.5-14B) |
| `065ec4683` | [#4723](https://github.com/ml-explore/mlx/pull/4723) | Metal SDPA | Add `sdpa_split` mid-row (33–128 folded Q rows) kernels for speculative decoding | **2.20× over regressed 5-draft** (`54 -> 119 tok/s`) and **1.39× net best speedup** (`85.5 -> 118.6 tok/s`) on M5 Max @ 32K context |
| `b6be86cce` | [#4953](https://github.com/ml-explore/mlx/pull/4953) | Graph Compiler | Gradual iterative vertical + byte-scored horizontal DAG fusion (`mlx/compile/fuse.cpp`) | **1.97× speedup** on M5 Ultra (256 MB bf16 SiLU backward: `2.475 -> 1.256 ms`, memory array transfers cut $9 \to 4$) |
| `e27df9d92` | [#4961](https://github.com/ml-explore/mlx/pull/4961) | Metal Steel GEMM | Switch Steel GEMM tile from $64 \times 64 \times 16$ to $32 \times 32 \times 16$ when $M \le 32$ and $B \cdot K \cdot N \ge 2^{18}$ | Eliminates $M=2..32$ `120 -> 40 GB/s` cliff; **1.82× geomean speedup** (`0.55x` time) on M2 Pro fp16 and **1.59×** (`0.63x` time) on M4 Pro bf16 |
| `0e3ff3643` | [#4596](https://github.com/ml-explore/mlx/pull/4596) | Metal SDPA | Unroll `TK = 4` keys/iter in `sdpa_vector_2pass_1` to expose 4× K/V load MLP | **1.41×–1.66× SDPA decode speedup** on M1 Pro at 4K–32K context (`5,964 -> 3,597 µs` @ 32K MHA; `698 -> 470 µs` @ 32K GQA-4) |
| `7ed2b6b93` | [#3018](https://github.com/ml-explore/mlx/pull/3018) | Metal NAX GEMM | Add `steel_gemm_splitk_nax` for large-$K$ matmuls ($K \ge 10240, K \ge 3\max(M,N)$) | **Up to 1.62× speedup** on M5 (`2807 -> 1734 ms` on $4096 \times 6144 \times 21504$ bf16) and eliminates tail variance |
| `7666ea571` | [#5074](https://github.com/ml-explore/mlx/pull/5074) | Metal Linear Attn | Masked Neumann $(I+A)^{-1}$ + associative reorder in `gated_delta_fused_nax` | **1.51× faster GPU kernel time** (`1.99 -> 1.32 ms`), **−59% LLC bytes written**, **−35% ALU instructions** on M5 |
| `1e547d86e` | [#4745](https://github.com/ml-explore/mlx/pull/4745) | CUDA Graphs | Inject dummy root kernel to avoid multi-root CUDA Graphs on CC 12.1 (DGX/RTX Spark) | **+45% to +51% prompt TPS** (`675.7 -> 1021.0 tok/s` Gemma-4-26B @ 8K) and **+5.5% to +12.4% decode TPS** on DGX Spark |
| `c8760d2a0` | [#5027](https://github.com/ml-explore/mlx/pull/5027) | CUDA Graphs | Raise CUDA Graph capture op limit from 20 to 100 on DGX/RTX Spark | **+27% decode TPS** (`339 -> 430 tok/s` on Qwen3-0.6B-4bit) and **+11%** (`197 -> 219 tok/s` on Qwen3-1.7B-4bit) |
| `40b4d19f3` | [#5083](https://github.com/ml-explore/mlx/pull/5083) | CUDA SDPA | Enable 256-wide head dimension cuDNN SDPA for forward prefill (cuDNN $\ge 9.18$) | **+15.2% to +26.7% prompt TPS** on RTX PRO 6000 (`4,346 -> 5,508 tok/s` @ 32K Gemma-3-12B) + peak VRAM `22.5 -> 18.4 GB` |
| `bbf8a7a54` | [#4380](https://github.com/ml-explore/mlx/pull/4380) | Metal SDPA GQA | Extend KV-sharing `sdpa_vector_2pass_1_gqa` to `GQA = 12, 16` with 32 KB threadgroup staging | **1.18× kernel speedup** (GQA=12) / **1.24×** (GQA=8), **+13.7% full-model decode** at 128K context (GLM-4.5-Air) |
| `54bb3eea4` | [#3113](https://github.com/ml-explore/mlx/pull/3113) | CUDA SDPA | Fixed-capacity KV slice padding for single-query cuDNN SDPA decode | **+30% to +100% decode speedup** at long sequence lengths on CUDA |
| `f4232c7f8` | [#4607](https://github.com/ml-explore/mlx/pull/4607) | JACCL RDMA | Dual Thunderbolt 5 cable striping per peer in `jaccl` mesh | **+12% prefill TPS** on Qwen3.5-397B-A17B (`4,240 -> 4,750 tok/s` @ 8K on 4× M5 Ultra) & **1.8× faster** 1 GiB `bf16` all-reduce |
| `5a1e44c3b` | [#3961](https://github.com/ml-explore/mlx/pull/3961) | Metal NVFP4 QMV | Halve rows/simdgroup ($4 \to 2$) for NVFP4 `qmv` when $N \ge 4096$ on M5 Max (`g17s`) | **+2.7% to +3.9% end-to-end decode TPS** on Qwen3.5-4B/9B NVFP4 by relieving register pressure |

---

## 3. Deep-Dive Technical Analysis by Dimension

### Dimension 1: Metal & CUDA Dense, Quantized & MoE Matmul Kernels

#### 1.1 Classic Steel GEMM vs. Apple M5 NAX (`_nax`) Architecture
- **Classic Steel GEMM (`mlx/backend/metal/kernels/steel/gemm/gemm.h:35-124`, `mma.h:442-552`):**
  - Threadgroups compute `BM x BN` output tiles stepping by `BK` across `WM x WN` simdgroups (32 lanes/simdgroup). Classic Apple GPU `simdgroup_matrix` hardware executes $8 \times 8$ MMA fragments (`TM = BM / (8 * WM)`, `TN = BN / (8 * WN)`).
  - **Bank-Conflict Padding:** Shared/threadgroup tiles pad the leading stride by `tgp_padding = 16 / sizeof(T)` elements (8 `half`/`bfloat16` or 4 `float`, i.e., **16 bytes**), shifting consecutive rows across Apple GPU threadgroup memory banks while preserving 16-byte vector load alignment.
  - **Small-$M$ Occupancy Cliff Fix (`matmul.cpp:388-400`, `#4961`):** Default tiles are `64x64x16` (`WM=WN=2`). When $M \in [2, 32]$, `M=1` `gemv` achieved 120 GB/s on M2 Pro while `64x64` GEMM dropped to 40 GB/s due to 50–97% wasted M-rows and threadgroup starvation. Switching to `32x32x16` whenever `M <= 32 && batch_size * K * N >= (1 << 18)` yields **1.49×–1.82×** speedups without small-matrix launch regressions.
  - **Function-Constant Epilogue & Alignment Specialization (`matmul.cpp:246-270`, `steel_gemm_fused.h:128-189`):** `align_M`, `align_N`, `align_K`, and `has_batch` are specialized via Metal function constants (`[[function_constant(N)]]`), compiling out bounds-checking branches on inner $K$-loops while keeping only interior tiles branch-free and isolating bounds checks to edge threadgroups/K-tails.
- **M5 Neural Accelerator (`NAX`) Kernels (`gemm_nax.h:26-112`, `nax.h:536-564`, `quantized_nax.h`, `fp_quantized_nax.h`):**
  - Starting on Apple M5 (`applegpu_g17*`, Metal 4 / macOS SDK 26.2+), GPU cores integrate cooperative Neural Accelerators accessed via `NAXTile` in **16×16-element hardware units** (`TM = SM/16`, `TN = SN/16`, `TK = SK/16`) fed into `tile_matmad_nax`.
  - **Single-Barrier Staged Dequantization Schedule (`#4682`, `#4781`):** In `qmm_t_nax` (`64x64` tile), replacing a `2x2` grid of `32x32` simdgroups with **four `16x64` simdgroups** (flat 128-thread threadgroup) allows prefetching next-$K$ packed weights, scales/biases, and activation fragments into registers *before* dequantizing into double-buffered threadgroup memory — cutting synchronization to **one barrier per $K$ step** (whilst keeping `float32` on the unbuffered schedule so threadgroup memory stays $\le 32\text{ KB}$).
  - **Core-Aware Split-$K$ (`quantized.cpp:1520-1542`, `#3018`, `#4781`):** Dense NAX split-$K$ activates at `batch == 1 && M*N >= 2048^2 && K >= 10240 && K >= 3*max(M,N)` (up to 1.62× speedup). Quantized NAX split-$K$ activates for narrow-$M$ shapes ($M \ge 8, M \cdot N \ge 16384, K \ge 512$), capping partitions at 4 ($\ge 256$ cols/partition) and scaling max threadgroups to `min(256, 6 * gpu_cores * max(K, 2048) / 2048)` so smaller Pro/base chips still split long-$K$ projections (`o_proj`, `down_proj`). Partial sums accumulate in `fp32` and round once in `steel_gemm_splitk_accum`.

#### 1.2 Small-$M$ Decode & Speculative Decoding Specialization (`M = 1..16`)
```mermaid
flowchart TD
    In[quantized_matmul M x K x N] --> M1{M == 1?}
    M1 -- Yes --> QMV[qmv_fast / fp_qmv<br/>128-bit uint4 loads + simd_sum]
    M1 -- No --> M16{M in 3..16 & N*K large?}
    M16 -- Yes --> QMMA[qmv_mma / qmv_nax<br/>Matrix MMA on weight stream]
    M16 -- No --> MidM{Low tile count & K >= 512?}
    MidM -- Yes --> SplitK[qmm_t_nax_splitk / qmm_splitk<br/>2..4x K partitions in FP32]
    MidM -- No --> QMM[Full Tiled QMM / CuTe SM80-SM90]
```
- **Pure Decode ($M = 1$):**
  - Metal `qmv_fast` (`quantized.cpp:149-154, 481-495`; `quantized.h:860-957`) assigns `bn = 8` simdgroups × `bk = 32` lanes, issuing 128-bit `uint4` packed weight loads, unpacking in registers, multiplying against cached/broadcast activation fragments, and reducing 4 output rows per simdgroup via `simd_sum`. On M5 Max (`g17s`), when $N \ge 4096$ in NVFP4, rows/simdgroup drops from $4 \to 2$ (`#3961`) to prevent register spills.
  - CUDA `gemv.cu` (`:59-80`), `qmv.cu` (`:103-158`), and `fp_qmv.cu` (`:72-154`) dedicate one 32-lane warp per output row (`cooperative_groups::tiled_partition<WARP_SIZE>`), coalescing vectorized weight reads across lanes and reducing once via warp shuffles (`cg::reduce`).
- **The Critical $M = 3..16$ "Speculative / Micro-Batch Gap" (`#4712`, `#4787`, `#4781`, `#4890`):**
  - At $M \in [3, 16]$ (draft-token verification, MTP, small continuous batches), pure `qmv` re-reads weights or exhausts registers, whereas `32x32` / `64x64` `qmm` wastes 50–90% of MMA rows on zero padding.
  - MLX bridges this gap with **`qmv_mma` (pre-NAX) and `qmv_nax` (M5+)** (`quantized.h:1938-2008`, `quantized.cpp:663-698`): weights stream once with `qmv`'s `bk=32` coalesced layout, but instead of scalar dot products, weights dequantize into $8 \times 8$ `simdgroup_matrix` (or $16 \times 16$ `NAXTile`) operands (`TM = 1` or `2`, up to 16 rows) — delivering **2.89× batch-8 decode speedup** on M2 Pro (`70 -> 202 tok/s`).

#### 1.3 MoE Gather & Segmented Matmuls (`gather_mm`, `gather_qmm`)
- **Two-Mode MoE Strategy:**
  1. **Unsorted Small-Token Decode (`M * top_k` tiny):** Fused `gather_qmv` / `fp_gather_qmv` (`#4508`, `#4620`) gathers expert pointers directly inside the kernel using `rhs_indices` without sorting or materializing expert copies.
  2. **Sorted-Expert Prefill & Large Batch (`sorted_indices=True`):** Python/runtime argsorts tokens by expert ID; `gather_mm_offsets.metal` computes expert segment boundaries, and `steel_gemm_gather.h` (`:20-91`) / CUDA `gather_qmm_rhs_sm80` (`#4554`) / `grouped_gemm` (`#4390`, `#4954`) schedules threadgroups over contiguous expert runs.
- **Tail-Tile Adaptation for Skewed Experts:** Real MoE routing (Zipf/sparse) leaves many experts with $<64$ tokens or narrow expert widths ($N \equiv 64 \pmod{128}$, e.g., Gemma-4-26B-A4B, Nemotron-3-30B-A3B). Adding adaptive row tiles (`#4554`, **8.25×–11.09×** prompt speedup) and a 64-column tile fast path (`#4853`, **2.3×–3.8×** prompt speedup) prevents 50%+ wasted Tensor Core work.

#### 1.4 Affine vs. Microscaling (`mxfp4`, `mxfp8`, `nvfp4`, `qqmm`) Quantization
- **Branchless Arbitrary-Bit Affine Unpacking (`metal/kernels/quantized.h:19-112, 249-327`, `cuda/device/cute_dequant.cuh:23-96`):** Supports `bits` $\in \{1, 2, 3, 4, 5, 6, 8\}$ at compile time. Non-power-of-two widths (`3, 5, 6`-bit) unpack bytes straddling 8-bit/16-bit boundaries using pure bitmask + shift expressions (`(b0 >> s0) | ((b1 & m1) << s1)`) with zero lookup tables, applying $w = q \cdot \text{scale} + \text{bias}$.
- **Microscaling Formats (`fp_quantized.h:30-57, 480-488`, `fp4.h`, `fp8.h`):**
  - `mxfp8` (E4M3 elements + E8M0 power-of-two shared exponent per 32 elements), `mxfp4` (E2M1 elements + E8M0 scale per 32 elements), and `nvfp4` (E2M1 elements + UE4M3 scale per 16 elements + tensor-wide `float32` `global_scale` applied as `global_scale / (448 * 6)` in `#5066`).
  - Microscaling eliminates additive `bias` loads and FMA instructions (`w = q * scale`), converts E2M1/E4M3 via bit-level shift/reinterpretation (`fp4.h:3-39`, `fp8.h:9-34`), and uses `Swizzle<3,3,3>` in CUDA CuTe shared memory.
- **Activation + Weight Quantized Matmul (`qqmm`, `#2789`, `#4796`, `cublas_qqmm.cpp:23-32`):** Quantizes activations on-the-fly into MXFP8/NVFP4 and dispatches hardware block-scaled Tensor Cores via `cublasLt` on Blackwell/Hopper or NAX quantized tiles on M5+.

---

### Dimension 2: Attention (`scaled_dot_product_attention`) & Linear Attention (`gated_delta_update`)

#### 2.1 Single-Pass vs. Two-Pass Flash Decode (`sdpa_vector` vs. `sdpa_vector_2pass`)
- **Single-Pass (`sdpa_vector.h:1-180`):** One threadgroup per `(batch, q_head, q_row)` with 32 simdgroups (`BN=32, BD=32`) striding across KV positions while maintaining per-simdgroup online softmax state:
  $$m' = \max(m, s), \quad \ell' = \ell e^{m - m'} + e^{s - m'}, \quad o' = o e^{m - m'} + v e^{s - m'}$$
  followed by a final cross-simdgroup shared-memory rescale and reduction.
  - **Hardware-Dependent Crossover (`metal/scaled_dot_product_attention.cpp:51-66`, `#4973`):** Eligible when `kL >= 128`, no array mask/sinks/window, and folded query rows $\le 8$ on pre-M3 (`g13`/`g14`) vs $\le 32$ on M3+ (`g15+`). Lowering pre-M3 from 32 to 8 rows yielded **1.12×–6.5×** speedups on high-GQA decode (`#4973`).
- **Two-Pass Flash Decode (`sdpa_vector_2pass`, `#1597`, `#3023`, `#4596`):**
  - When $B \cdot H_q \cdot L_q$ is small and $L_{kv}$ is large, 1-pass launches too few threadgroups to saturate 40–80 GPU cores (especially on Max/Ultra chips). Pass 1 partitions $L_{kv}$ across `blocks` workgroups writing partial `[blocks, V]`, `sums`, and `maxs`; Pass 2 reduces across `blocks`.
  - **Adaptive Block Scaling (`metal/scaled_dot_product_attention.cpp:836-883`):** Unlike CUDA's fixed `kL > 1024 -> blocks = 32` (`cuda/scaled_dot_product_attention.cu:374, 651-657`), Metal scales `blocks` dynamically from `32` up to **`1024`** based on chip tier (`g`/`p`/`s`/`d` base/Pro/Max/Ultra), `n_simds = gqa_factor * qL`, and visible key count (accounting for causal/sliding-window bounds!).
  - **Inner-Loop MLP Unrolling (`#4596`):** Unrolling `TK = 4` keys per iteration in `sdpa_vector_2pass_1` issues four independent K and V fragment loads before the dependent `exp`/rescale chain, improving M1 Pro decode by **1.41×–1.66×** without exceeding register limits.
  - **Mid-Row Speculative Verification Gap (`sdpa_split`, `#4723`):** For $qL \le 8$ where folded `qL * gqa_factor` lands in `33..128` (e.g., 5 draft tokens × 8 GQA heads = 40 rows), `sdpa_split` avoids falling back to full prefill tile setup, boosting 32K speculative decode from `54 -> 119 tok/s` on M5 Max.

#### 2.2 GQA Head Packing & The 32 KB / Register-Spill Envelope
- **Decode KV-Sharing Kernel (`sdpa_vector_2pass_1_gqa`, `metal/scaled_dot_product_attention.cpp:822-824`, `#4077`, `#4380`):**
  - Standard GQA maps `kv_head = q_head / gqa_factor`, causing `gqa_factor` independent threadgroups to re-read the same KV cache lines (dropping effective unique DRAM bandwidth on M5 Pro from 265 GB/s to 124 GB/s at GQA=12 and 99 GB/s at GQA=16).
  - The specialized GQA kernel packs all $G \in \{8, 12, 16\}$ query heads into `tptg.y = gqa_factor` inside one KV-head threadgroup (`kL >= 8192`, `D == V` $\in \{64, 128\}$).
  - **Exact Hardware Envelope Math (`#4380`):** Staging requires `G * HPT * D * sizeof(float)` bytes in Metal's hard **32 KB threadgroup memory**, while `HPT >= 8` spills registers at `D = 128`:
    - $G = 8, \text{HPT} = 4 \implies 16\text{ KB}$ (fits)
    - $G = 12, \text{HPT} = 4 \implies 24\text{ KB}$ (fits $\implies$ **1.18×** kernel speedup)
    - $G = 16, \text{HPT} = 4 \implies 32.5\text{ KB}$ (**overflows by 512 B!**) $\implies$ must step down to $\text{HPT} = 2$ ($16\text{ KB}$, **1.11×** speedup).
- **Prefill GQA Folding (`steel_attention`):** Folds `gqa_factor` into query rows (`gqa_factor * qL`) so consecutive query rows within a `BQ` tile share the loaded `BK` KV tile in threadgroup memory.

#### 2.3 Prefill Flash Attention, CUDA Slice-Padded Graphs & Head-Dim 256/512
- **Metal Steel & NAX Prefill (`metal/scaled_dot_product_attention.cpp:256-288, 1017-1067`):** `BK = 32`, `BQ = 32` (classic) or `BQ = 16` (NAX), targeting `160` threadgroups (classic) or `320` (NAX). For giant head dimensions (`D = 256, 512` in Gemma-3/4, DeepSeek MLA/wide heads), MLX uses **split-$D$ (`attention_nax_dsplit`)** and a memory-bounded pre-M5 blocked causal route (`sdpa_blocked.h`, `#4518`).
- **CUDA cuDNN SDPA Graph Reuse (`cuda/scaled_dot_product_attention.cpp`, `#3113`, `#5061`, `#5083`):**
  - Forward prefill enables cuDNN SDPA up to `D = 256` (cuDNN $\ge 9.18$, `qL >= 128`, sufficient batch/seq work), delivering **+26.7% TPS** and **−4.1 GB VRAM** at 32K (`#5083`).
  - **Critical Multi-Query Graph-Cache Fix (`#5061`):** Pre-allocated KV caches pass growing prefix slices `k[:, :L_vis]` each step. Keying cuDNN graph plans on `L_vis` forced a **~40 ms graph compilation every step** during speculative/MTP decoding! Detecting prefix slices of larger backing buffers (`unslice_kv`) and building a **single graph keyed on full buffer capacity** with runtime sequence-length padding reduced step latency **106× (`39.4 ms -> 0.37 ms`)**.

#### 2.4 Quantized KV Cache Attention, Sinks & Fused Linear Attention (`gated_delta_update`)
- **Why Quantized KV Uses `qmv` + `qvm_split_k` Instead of Fused SDPA (`#1564`, `#4673`):**
  - Fusing every `(bits={2,3,4,5,6,8}, group_size={32,64,128}, mode={affine,mxfp4,nvfp4,mxfp8})` into `sdpa_vector` / `steel_attention` causes combinatorial kernel explosion and forces $V$ quantization across the sequence axis (which breaks O(1) single-token append).
  - Instead, MLX quantizes both $K_q$ and $V_q$ along the **head dimension $D$** per token, executing $Q K_q^T$ via batched `qmv` (`transpose=True`) and $P V_q$ via **`qvm_split_k`** (`transpose=False`, `#1564`), which parallelizes the long-$L_{kv}$ reduction across threadgroups and reduces partials in a lightweight second pass.
- **Zero-Materialization Attention Sinks (`sdpa_vector.h:70-180`, `#3118`):** Learnable sink logits (e.g., GPT-OSS) initialize each row's online softmax state directly to $(m_0 = s_{\text{sink}}, \ell_0 = 1.0, o_0 = \mathbf{0})$ (with `sum_exp` scaled across simdgroups/2-pass blocks so the sink is counted exactly once), avoiding prepending dummy KV tokens or breaking memory alignment.
- **Fused Hybrid Linear Attention (`gated_delta_update`, `#4020`, `#5023`, `#5074`, `#5102`):**
  - Implements recurrent/chunked Gated DeltaNet state updates (Qwen3-Next / hybrid SSM-Transformers) on Metal, Metal NAX ($C = 16$ chunks), and CUDA.
  - **Algebraic Register-Spill Elimination (`#5074`):** On M5, `gated_delta_fused_nax` spilled at 252 registers/thread. Replacing 15-multiply matrix inversion of $(I + A)^{-1}$ with a **6-multiply masked Neumann series + residual correction** and re-associating $(\text{diag}(\gamma) X \text{diag}(\beta) K) S \longrightarrow \text{diag}(\gamma) X (\text{diag}(\beta) (K S))$ shrank per-thread intermediate live state from **64 floats $\to$ 8 floats**, cutting FMAs by 44%, LLC writes by 59%, and kernel runtime by **1.51×**.

---

### Dimension 3: Lazy Graph Evaluation, `compile` Fusion & Command Buffer Submission

#### 3.1 Width-Bounded Lazy Tape & `async_eval` Pipeline Overlap
- **Width-Bounded BFS Tape (`mlx/transforms.cpp:126-270`):** Rather than pure DFS (which hurts parallel stream batching) or unbounded BFS (which explodes peak intermediate activation memory on wide graphs), MLX constructs a topological tape with BFS width capped at `MLX_BFS_MAX_WIDTH` (**default 20**). As each node executes, non-output graph links are immediately `detach()`ed so backing buffers return to `BufferCache` mid-step.
- **CPU-GPU Overlap & Backpressure (`mlx/transforms.cpp:426-454`, `mlx/scheduler.cpp:14, 97-118`, `#1869`):**
  - All `eval_cpu` and `eval_gpu` buffer allocation/stride setup runs synchronously on the main thread (eliminating cross-thread setup locks), while `async_eval` returns immediately after encoding token $t$ so Python/C++ builds token $t+1$'s graph concurrently with GPU execution.
  - `scheduler.cpp` enforces `MAX_ACTIVE_TASKS = 10` (and checks allocator memory limits): if CPU gets $>10$ evaluations ahead of the GPU or exceeds memory budget, it finalizes open GPU streams and blocks until in-flight command buffers complete.
  - Synchronization splits cleanly into **`Fence`** (intra-eval cross-stream dependencies) and **`Event`** (inter-eval dependencies across `async_eval` steps).

#### 3.2 `compile` Tape Optimization & Gradual Horizontal + Vertical Fusion
- **Tracing & Typed Constant Keys (`mlx/compile/compile.cpp:28-92, 179-377`, `#687`, `#5112`):**
  - Cache entries key on `(function_id, stream, shapeless, input_ranks, input_dtypes, constants)` plus exact shapes when `shapeless=False`. `shapeless=True` compiles once with symbolic runtime shape propagation, enabling zero-recompilation across variable prompt lengths so long as tensor ranks and dtypes remain invariant.
  - `simplify.cpp` (`:70-260`) runs 3 passes of scalar canonicalization, no-op rewiring, common-subexpression elimination (CSE), and dead-node pruning.
- **Gradual Iterative V+H Fusion (`mlx/compile/fuse.cpp:14-350`, `#4953`):**
  - Eligible primitives: unary/binary elementwise ops, `Select`, and `Broadcast` (`max_compile_depth = 11`, `max_compile_arrays = 24`).
  - Runs `while (merge_vertical(...) || merge_horizontal(...))` to fixed point:
    1. `merge_vertical`: absorbs producer group $g_1$ into consumer group $g_2$ iff *all* readers of $g_1$ reside in $g_2$.
    2. `merge_horizontal`: scores sibling candidate pairs by **total shared non-scalar input bytes**, rejects pairs whose topological eval-level distance exceeds `MLX_MAX_FUSE_DISTANCE` (default `0`, preventing early lifetime extension of tensors), and runs a bounded **reachability DFS (`is_connected`)** to guarantee no path $g_1 \to \text{matmul} \to g_2$ creates a dependency cycle.
  - **Virtual Stride Absorption & Codegen (`metal/compiled.cpp:46-71, 317-381`, `cuda/compiled.cpp:101-120, 297-350`):** Contiguous fused graphs emit vectorized `N_WORK_PER_THREAD` loops; non-contiguous views (transposes, slices, broadcasts) emit inline `elem_to_loc` stride dot-products (choosing `int32` vs `int64` index kernels dynamically based on tensor element count), eliminating standalone copy/transpose kernels.

#### 3.3 Metal Persistent Compute Encoders & CUDA Graph Capture
- **Metal Persistent Encoder + Untracked Barriers (`mlx/backend/metal/device.cpp:420-601, 717-763`, `#1509`):**
  - Instead of ending and creating a new `MTLComputeCommandEncoder` per kernel (which incurs heavy macOS Metal driver overhead), MLX keeps **one `MTLComputeCommandEncoder` open** across kernels.
  - It maintains `unordered_set`s of buffers read and written in the current encoder, inserting `encode->memoryBarrier(MTL::BarrierScopeBuffers)` **only** when a new kernel reads a previously written buffer or writes a previously read/written buffer.
  - Command buffers auto-commit (`needs_commit()`) at architecture-tuned thresholds (overridable via `MLX_MAX_OPS_PER_BUFFER` / `MLX_MAX_MB_PER_BUFFER`):
    - iPhone (`p`): **20 ops / 40 MB**
    - Base / Pro (`g` / `s`): **40 ops / 40 MB**
    - Max / Ultra (`d`): **50 ops / 50 MB**
- **CUDA Graph Capture, Topology Cache & `Worker` (`mlx/backend/cuda/device.cpp:94-229, 533-613`, `worker.cpp:31-82`, `jit_module.cpp:101-330`):**
  - Streams capture segments up to per-arch limits: **A100 (`20 ops / 400 MB`)**, **H100 / B200 / RTX 50-series (`100 ops / 1000 MB`, `#3077`)**, **DGX/RTX Spark CC 12.1 (`100 ops / 25 MB`, `#5027`)**.
  - Captured `cudaGraphExec_t` instances are cached by `(node_types, topology_edges)` and updated in-place with new buffer pointers via **`cudaGraphExecUpdate`**, avoiding recapture on steady-state token decode.
  - **CC 12.1 Multi-Root Quirk (`#4745`):** On GB10 DGX/RTX Spark, multi-root CUDA graphs suffer severe hardware scheduling penalties; MLX detects multiple roots on CC 12.1 and joins them behind a single no-op root kernel (**+45–51% prompt TPS**).
  - **Async Host `Worker`:** Temporary buffer releases and completion callbacks run on a dedicated `Worker` thread signaled via an auxiliary CUDA stream event, keeping the main submission thread non-blocking.
  - **NVRTC Persistent Cache:** `jit_module.cpp` compiles fused/custom kernels directly to architecture-native **CUBIN** (falling back to PTX) and persists binaries on disk under `MLX_PTX_CACHE_DIR` (or versioned temp dir).

---

### Dimension 4: Unified Memory Allocator, Buffer Cache & Residency Sets

#### 4.1 Bounded-Slop `BufferCache` (`mlx/backend/common/buffer_cache.h:31-162`)
- **Structure:** Dual-indexed by a `std::multimap<size_t, BufferHolder*>` (for $O(\log N)$ best-fit lookup via `lower_bound(req_size)`) and an intrusive doubly-linked list (head = MRU recycled, tail = LRU eviction victim).
- **Bounded-Slop Invariant:** A cached buffer of size $S \ge R$ is reused **if and only if**:
  $$S < \min(2 \cdot R,\; R + 2 \cdot \text{page\_size})$$
  This single formula prevents both relative waste on small buffers (at most $<2\times$) and absolute multi-megabyte waste on large variable-length prefill scratch buffers (at most $< 2$ pages, i.e., $<32\text{ KiB}$).
- **Fast Bulk Trim:** `release_cached_buffers(min_bytes_to_free)` walks from the LRU tail, or clears the entire cache in one sweep if `min_bytes_to_free >= 0.9 * pool_size_`.

#### 4.2 Metal Sub-Allocator & Sharded `MTLResidencySet` (`mlx/backend/metal/allocator.cpp`, `resident.cpp`)
- **Untracked Shared Buffers:** All internal Metal allocations use `MTL::ResourceStorageModeShared | MTL::ResourceHazardTrackingModeUntracked` (`allocator.cpp:48-80`, `#1509`), rounding allocations $> \text{vm\_page\_size}$ to page multiples.
- **Small-Allocation `MTLHeap` (`allocator.cpp:124-185`, `#1911`):** Metal buffers have a 256-byte minimum alignment and finite kernel resource-table slots. Requests **$< 256\text{ bytes}$** (scalar constants, RoPE offsets, dynamic slice indices) sub-allocate from a **1 MiB `MTLHeap`** before falling back to `newBuffer`.
- **Sharded `MTLResidencySet` Architecture (`resident.cpp:17-240`, `#1510`, `#4211`, `#4633`):**
  - On macOS 15+ / Metal 3+, `mx.set_wired_limit(bytes)` wires buffers via `MTL::ResidencySet::requestResidency()` attached to the `MTLCommandQueue`.
  - **The macOS 27 Monolithic Eviction Cliff (`#4211`):** macOS manages GPU residency *per `MTLResidencySet`*. Putting a 400 GB model into one giant residency set meant a single desktop compositor/window GPU spike evicted the *entire* set, dropping 512 GB M3 Ultra decode to `0.39 tok/s` while macOS re-wired 400 GB every step. Sharding allocations across **up to 32 residency sets**, each capped at `MLX_RESIDENCY_SET_MAX_PCT = 5%` of `recommendedMaxWorkingSetSize` ($\ge 64\text{ MiB}$), bounds eviction blast radius to $\le 1/20$th of the model (**56× decode speedup, `0.39 -> 21.96 tok/s`**).
  - **Idle Refresh & Zero-Copy `mmap` Guard (`#4633`, `#4883`):** `MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS` periodically re-requests residency after GPU idle periods; user/mmap buffers wrapped via `allocator::make_buffer` (`newBuffer(ptr, size, ...)` `#2875`) are **explicitly excluded from residency sets** (`#4883`) so file-backed mappings do not forcibly fault entire files into wired RAM.

#### 4.3 CUDA Tiered Unified/Device Memory (`mlx/backend/cuda/allocator.cpp:25-508`)
- **Three-Tier Allocation Strategy (`#2725`, `#4868`):**
  1. **Scalar Pool ($\le 8\text{ bytes}$):** 64 KiB block (`SmallPool`) of `cudaMallocManaged` (or `cudaMallocHost`) carved into 8-byte slots — zero driver call overhead for scalar arguments.
  2. **Small Host-Accessible Buffers ($< 16\text{ KiB}$):** Retained in `cudaMallocManaged` (only when *all* GPUs report `concurrentManagedAccess`) or `cudaMallocHost` so CPU indexing/metadata reads avoid explicit copies.
  3. **Large Compute Buffers ($\ge 16\text{ KiB}$):** Allocated via stream-ordered **`cudaMallocAsync`** (`#2725`), and large host-constructed arrays are proactively migrated to device memory while GPU `BufferCache` lookups skip host-pinned buffers (`#4868`). On Windows, total capacity clamps to `get_wddm_memory_limit()` (`wddm.cpp`) to avoid silent WDDM paging to system RAM.

---

### Dimension 5: Fast Primitives, Custom JIT Kernels & Thunderbolt 5 RDMA (`jaccl`)

#### 5.1 Fused Normalization & RoPE (`mlx/backend/metal/normalization.cpp`, `rope.cpp`, `mlx/backend/cuda/rms_norm.cu`)
- **`fast::rms_norm` & `fast::layer_norm`:**
  - Metal splits at `RMS_LOOPED_LIMIT = 4096` with `RMS_N_READS = 4` (`defines.h:15-16`): for $D \le 4096$, the entire row stays in registers across one threadgroup (`ceil(D/4)` threads rounded to 32); for $D > 4096$, threads loop over $D$ in chunks before reducing in `float32` via `simd_sum` + tiny 32-element threadgroup scratch. Broadcast 1D weights pass `w_stride = 0` or `1` directly without expanding weight tensors.
  - CUDA `rms_norm.cu` (`:59-128, 720-858`) vectorizes at `N_READS = 16 / sizeof(T)` (128-bit `uint4` loads: 8 `fp16`/`bf16` or 4 `fp32` per thread).
- **`fast::rope` (`mlx/fast.cpp:477-508`, `metal/rope.cpp:99-165`, `kernels/rope.metal:25-140`):**
  - Supports both scalar `offset` (dedicated `rope_single` fast path when `T == 1` and row-contiguous!) and **1D per-batch vector `offset` (`shape == [B]`)** for continuous batching / paged or ragged KV caches.
  - Specializes `traditional` adjacent pairs `(2*i, 2*i + 1)` vs NeoX split-half `(i, i + D/2)` via Metal function constants, processes `N = 4` heads per thread, accepts precomputed YaRN/Llama-3 `freqs` tensors, and fuses `dims < head_dim` pass-through copies in the same dispatch.

#### 5.2 Custom Metal & CUDA Kernel JIT API (`mlx/backend/common/custom_kernel.cpp`, `metal/custom_kernel.cpp`, `cuda/custom_kernel.cpp`)
- `mx.fast.metal_kernel` and `mx.fast.cuda_kernel` synthesize kernel preambles and typed argument signatures automatically from runtime input/output dtypes, optional `_shape`/`_strides`/`_ndim` reflection (emitting zero-overhead contiguous-only signatures when stride names aren't referenced in user source!), atomic output zero-initialization (`init_value`), and compile-time template specialization (`bool`, `int`, `dtype`).
- Compiled pipelines/CUBINs are cached by `(kernel_name, source_hash, template_specialization)` (`#3833`, `#4273`) and execute inside MLX's standard `CommandEncoder`, inheriting automatic untracked buffer barrier insertion and CUDA Graph capture.

#### 5.3 Distributed Inference & Thunderbolt 5 RDMA (`mlx/distributed/jaccl/**`, `ring/**`)
- **JACCL Architecture (`jaccl/lib/README.md`, `rdma.cpp`, `mesh_impl.h`, `ring_impl.h`, `#2808`, `#3900`, `#4607`):**
  - Dynamically dlopens macOS 26.2+ `librdma.dylib` (`ibverbs` over Thunderbolt 5 80 Gbps links).
  - Establishes **Unconnected (`IBV_QPT_UC`) Queue Pairs** with **MTU 1024**, transitioning `RESET -> INIT -> RTR -> RTS` via a lightweight TCP bootstrap coordinator.
  - Pre-allocates page-aligned `SharedBuffer` staging rings registered via `ibv_reg_mr` (`LOCAL_WRITE | REMOTE_READ | REMOTE_WRITE`), avoiding per-step MR pin/unpin syscalls.
  - **Mesh (`mesh_impl.h:11-187`) vs. Ring (`ring_impl.h:92-405`):**
    - **Mesh** (2–8 nodes with direct all-to-all Thunderbolt cables, including **dual-cable per-peer striping** in `#4607`): Uses 2-stage pipelining (`PIPELINE = 2`), posts concurrent RDMA transfers to all peers, **busy-polls `ibv_poll_cq`** in userspace (zero kernel wakeup latency!), and accumulates chunks in deterministic rank order to guarantee bitwise reproducibility across ranks. Achieves **8.9–19.0 µs** 4-way all-reduce at 2–16 KB (`#2808`).
    - **Ring** (arbitrary node count / adjacent-only cabling): Runs two-phase `reduce-scatter` + `all-gather` with a 2-buffer pipeline and dispatches secondary parallel Thunderbolt rings onto worker threads (`#3900`) while keeping wire 0 on the calling thread for zero thread-hop latency.
  - **Stream Isolation (`jaccl/jaccl.cpp:51-66`):** Collective ops execute on MLX's dedicated `communication_stream()` synchronized with the GPU stream via MLX `Fence`/`Event` primitives, allowing independent GPU branches to overlap with communication.

---

### Dimension 6: Forensic Catalog of Perf Cliffs, Reverts & Subtle Pitfalls

| Category | Commit & PR | What Failed / Regressed | Hardware / Math Root Cause | Guardrail Rule for Runtime Authors |
|---|---|---|---|---|
| **Shared Mem Exhaustion** | `b38ebf459` ([#5069](https://github.com/ml-explore/mlx/pull/5069)) | CUDA 3-stage TF32 grouped GEMM crashed on RTX 30/40 (SM86/SM89) | SM80 (A100) has 164 KiB shared mem/SM (144 KiB used); SM86/SM89 share the SM80 ISA family but cap opt-in shared mem at **99 KiB** | Never dispatch multi-stage CUTLASS/CuTe kernels by `SM >= 80` alone; query `cudaDevAttrMaxSharedMemoryPerBlockOptin` and recursively fall back to 2 stages |
| **Apple GPU Gen Cliff** | `9ef1889e7` ([#4973](https://github.com/ml-explore/mlx/pull/4973)), `789be76e2` ([#4643](https://github.com/ml-explore/mlx/pull/4643)) | Up to **6.5× SDPA slowdown** and max-threadgroup launch failures on M1/M2 (`g13`/`g14`) | M3+ (`g15+`) introduced **Dynamic Caching** (hardware dynamic register allocation); kernels tuned on M3/M4/M5 spill or hit lower `maxTotalThreadsPerThreadgroup` on M1/M2 fixed register files | Gate tile sizes, `TK` unroll factors, and vector-to-split crossovers explicitly by GPU architecture generation (`g13/g14` vs `g15/g16` vs `g17` NAX) |
| **Register Spill Cliff** | `7666ea571` ([#5074](https://github.com/ml-explore/mlx/pull/5074)), `be52cf660` ([#3116](https://github.com/ml-explore/mlx/pull/3116)), `bbf8a7a54` ([#4380](https://github.com/ml-explore/mlx/pull/4380)) | 18% occupancy & 98 MiB LLC spill traffic in NAX linear attention; spills in CUDA quantize & GQA=16 SDPA | Holding $16 \times 16$ or $64$-float per-thread matrices live across dependent MMAs hit the 252-register ceiling | Re-associate matrix chains to contract the large dimension ($D=128$) *first* into $16 \times 16$ tiles, and co-design threadgroup staging ($\le 32\text{ KB}$) with register count |
| **OS Residency Eviction** | `09ebe730b` ([#4211](https://github.com/ml-explore/mlx/pull/4211)) | **56× decode collapse** (`22 -> 0.39 tok/s`) on 512 GB M3 Ultra | macOS evicts GPU residency at `MTLResidencySet` granularity; one monolithic set forced full-model re-wiring on any desktop GPU hiccup | Shard wired memory across $\le 32$ bounded residency sets ($\le 5\%$ working set each) |
| **PCIe Cache Poisoning** | `048620b9d` ([#4868](https://github.com/ml-explore/mlx/pull/4868)) | **80× matmul slowdown** (`8.8 -> 700 ms`) on Windows/WSL CUDA | Unified `BufferCache` handed recycled `cudaMallocHost` buffers to GPU ops, causing Tensor Cores to stream over PCIe | Tag every `BufferCache` entry by memory space (host-pinned vs managed vs device-local) and forbid cross-tier reuse on non-coherent buses |
| **Dynamic Shape Graph Thrash** | `029c87cfd` ([#5061](https://github.com/ml-explore/mlx/pull/5061)) | **106× SDPA slowdown** (`0.37 -> 39.4 ms`) during speculative decoding | Keying cuDNN SDPA graph cache on visible KV slice length caused a plan rebuild on every token step | Key graph plans on **backing KV buffer capacity** and pass active sequence length as a runtime tensor/padding descriptor |
| **Multi-Root CUDA Graph Cliff** | `1e547d86e` ([#4745](https://github.com/ml-explore/mlx/pull/4745)) | **33% lower prefill TPS** on NVIDIA GB10 (DGX/RTX Spark, CC 12.1) | CC 12.1 hardware scheduler degrades when launching CUDA Graphs with multiple independent root nodes | Join multiple graph entry nodes behind a single zero-work dummy root kernel on affected compute capabilities |
| **Premature Buffer Donation** | `428f58936` ([#1863](https://github.com/ml-explore/mlx/pull/1863)) | Revert of aggressive buffer donation (`#1858`) due to Metal validation errors / corruption | Releasing an input `Buffer` on the CPU after encoding its last consumer is unsafe if an earlier async command buffer or sibling view still references it | Tie non-donated buffer lifetime strictly to GPU command-buffer completion handlers / `Worker` events, never host-side tape advancement |
| **Cache Key Collisions** | `f76610aba` ([#5112](https://github.com/ml-explore/mlx/pull/5112)), `9f5f7931c` ([#4273](https://github.com/ml-explore/mlx/pull/4273)), `697828f24` ([#3833](https://github.com/ml-explore/mlx/pull/3833)) | Silent wrong math outputs in `mx.compile` and custom Metal/CUDA kernels | Concatenating untyped stringified constants collided `(1, 23)` with `(12, 3)`; keying custom kernels only by `name` ignored changed source bodies | Serialize `(dtype, byte_len, raw_bytes, delimiter)` into compile keys and hash full source + compiler flags + template args |
| **32K / $2^{32}$ Integer Overflows** | `a33b79161` ([#3361](https://github.com/ml-explore/mlx/pull/3361)), `d73eb752e` ([#3922](https://github.com/ml-explore/mlx/pull/3922)), `53c187057` ([#4738](https://github.com/ml-explore/mlx/pull/4738)), `c23a35c9e` ([#4938](https://github.com/ml-explore/mlx/pull/4938)) | Corrupted outputs / OOB crashes at `kL > 32,767`, `M > 32,767`, or MoE weights $> 2^{32}$ elements | Narrowing tile/mask offsets to `int16` (`short`) wrapped at 32,768; computing `M * N` or `expert_idx * stride` in `int32` overflowed *before* widening to `int64_t` | Keep sequence/row offsets in `int32` (never `int16`), cast base indices to `int64_t` *before* multiplication for $>2\text{B}$-element tensors, and keep 32-bit inner loops when `size < INT32_MAX` |
| **Numerical Stability Traps** | `eb8819e91` ([#1314](https://github.com/ml-explore/mlx/pull/1314)), `50453a4f7` ([#5101](https://github.com/ml-explore/mlx/pull/5101)), `25f42f69c` ([#4910](https://github.com/ml-explore/mlx/pull/4910)) | NaNs on large-mean variance, all-masked SDPA rows ($\exp(-\infty - (-\infty)) = \text{NaN}$), and `fp16` SDPA backward | One-pass $\mathbb{E}[x^2] - \mathbb{E}[x]^2$ suffers catastrophic cancellation; naive `nan_to_num` clobbered valid $\pm\infty$; `fp16` attention scores overflowed | Use centered $\sum (x - \mu)^2$ in `fp32`, guard all-masked rows explicitly (`max == -inf` or targeted NaN-only zeroing), and keep attention logits/accumulators in `fp32` |
| **Async OOM & Fence Deadlocks** | `d6c8461fa` ([#5084](https://github.com/ml-explore/mlx/pull/5084)), `36969c094` ([#4689](https://github.com/ml-explore/mlx/pull/4689)), `f5cffe945` ([#4556](https://github.com/ml-explore/mlx/pull/4556)) | Use-after-free crash on Metal OOM; GPU/CPU deadlocks on stream cleanup & fences | Metal `MTLCommandBuffer` does not retain encoded `MTLEvent`s if an exception aborts eval mid-buffer; encoding a fence wait before ending/committing producer encoders deadlocks | Retain async events *before* encoding, commit all open GPU command buffers during exception unwind *before* waiting, and flush encoders prior to fence waits |

---

## 4. Candidate Actionable Optimization Skills (For `inference-runtime-skills` Synthesis)

These 15 self-contained patterns translate MLX's empirical breakthroughs into cross-runtime skills ready for Phase 2 cross-pollination against `llama.cpp`, `TensorRT-Edge-LLM`, `LiteRT-LM`, and `mlx-lm`:

1. **`skill/matmul-regime-ladder` (4-Tier $M$-Bucketed Quantized Dispatch):**
   - *Rule:* Never jump straight from $M=1$ GEMV to $64 \times 64$ GEMM. Implement four distinct tiers: (a) $M=1$ warp/simdgroup-per-row vector-load GEMV/QMV, (b) $M \in [2, 16]$ streaming-weight hardware-MMA (`qmv_mma` / narrow $32 \times 32$ GEMM) for speculative decoding & small batches, (c) $M \in [17, 256]$ core-count-scaled Split-$K$ GEMM/QMM when tile count $< 4 \times \text{SMs}$, and (d) full double-buffered tiled MMA for large prefill.
2. **`skill/moe-adaptive-expert-tiling` (Sorted Offset Coalescing + Narrow Expert Fast Paths):**
   - *Rule:* Switch from index-gathered `gather_qmv` (tiny decode) to sorted-token offset-segmented `gather_qmm` (prefill/batch), and provide 16/32-row M-tiles plus 64-col N-tiles so skewed Zipfian routing and non-128-multiple expert widths don't waste 50–75% of Tensor Core throughput.
3. **`skill/flash-decode-adaptive-2pass` (Occupancy-Driven KV Partitioning & `TK=4` Load MLP):**
   - *Rule:* Dynamically choose 2-pass KV split blocks (`32..1024`) as a function of `(gpu_cores, batch * kv_heads, gqa_factor * q_len, visible_kv_len)` — accounting for causal/sliding-window visibility — and unroll `TK = 4` independent K/V loads per inner iteration before online-softmax updates.
4. **`skill/gqa-shared-kv-tile-packing` (Folded GQA Decode Within Shared-Memory & Spill Bounds):**
   - *Rule:* Fold all $G = H_q / H_{kv}$ query heads into one KV-reading workgroup (`tptg.y = G`) during long-context decode, sizing heads-per-thread/sub-chunks analytically against the hard shared-memory cap (`G * HPT * D * 4B <= max_smem`) and per-thread register ceiling.
5. **`skill/kv-quant-splitk-qvm` (Head-Dim Token-Major Quantized KV + Split-$K$ QVM):**
   - *Rule:* Quantize KV caches per-token along `head_dim` (preserving $O(1)$ append without re-quantization) and pair `qmv` ($Q K_q^T$) with a context-parallel `qvm_split_k` ($P V_q$) kernel instead of exploding fused SDPA template permutations.
6. **`skill/zero-materialization-sinks-and-masks` (Online Softmax State Seeding & Function-Constant Specialization):**
   - *Rule:* Fold attention sinks into online softmax initialization $(m_0 = s_{\text{sink}}, \ell_0 = 1)$ rather than prepending KV tokens, and specialize `causal`, `sliding_window`, `bool_mask`, and `float_mask` via JIT/function constants so unmasked decode pays zero branch instructions.
7. **`skill/capacity-keyed-graph-plans` (Slice-Unwrapping Static Capacity Plans for Dynamic KV Caches):**
   - *Rule:* Never key cuDNN/TensorRT/CUDA-Graph attention plans on the step-varying `visible_kv_len` (especially when `q_len > 1` in speculative/MTP verify); unwrap KV prefix slices to their underlying buffer capacity, cache one plan per capacity allocation, and pass `actual_seq_len` via runtime metadata.
8. **`skill/algebraic-register-diet` (Associative Contraction Reordering for Fused State/Attention Kernels):**
   - *Rule:* When fused recurrent/chunked kernels (`GatedDeltaNet`, Mamba-2, MLA) spill registers ($\ge 250$ regs/thread), re-associate matrix products so the large head dimension ($D=128/256$) contracts *first* into compact $(C \times C)$ chunk tiles, and use truncated Neumann series for triangular/chunk inverses.
9. **`skill/persistent-encoder-hazard-sets` (Untracked Buffers + Minimal Intra-Encoder Barrier Tracking):**
   - *Rule:* Allocate GPU buffers untracked (`HazardTrackingModeUntracked`), keep one compute encoder open across ~20–50 ops (40–50 MB), track read/write buffer sets in host hash sets, and emit buffer barriers *only* on RAW/WAR/WAW intersections.
10. **`skill/topology-cached-cuda-graphs` (In-Place `cudaGraphExecUpdate` + Single-Root Normalization):**
    - *Rule:* Capture bounded op windows into CUDA Graphs keyed by `(op_types, edge_topology)`, patch buffer pointers via `cudaGraphExecUpdate`, join multi-root graphs with a dummy root node on architectures sensitive to multi-root launch (e.g. GB10 CC 12.1), and offload host completion cleanup to an event-driven worker thread.
11. **`skill/gradual-vh-compiler-fusion` (Byte-Scored Horizontal + Vertical Fusion with Virtual Strides):**
    - *Rule:* Alternate vertical single-consumer merges with byte-scored horizontal sibling merges gated by topological level distance (`distance == 0`) and cycle-reachability DFS, emitting strided index math (`elem_to_loc`) to absorb broadcasts/transposes/slices at zero copy cost.
12. **`skill/bounded-slop-buffer-cache` (Dual Relative/Absolute Slop Recycling):**
    - *Rule:* Recycle scratch/activation buffers via size-ordered best-fit (`multimap`) + LRU eviction, accepting a cached block $S$ for request $R$ iff $S < \min(2R, R + 2 \cdot \text{page\_size})$ to prevent both small-buffer bloat and multi-MB long-context fragmentation.
13. **`skill/sharded-gpu-residency-and-tiered-alloc` (Blast-Radius-Bounded Wiring + Strict Host/Device Pool Separation):**
    - *Rule:* On unified-memory OSes (Metal), shard wired buffers across $\le 32$ capped residency sets ($\le 5\%$ working set each) and exclude `mmap` file buffers; on discrete/hybrid GPUs (CUDA), isolate $\le 8\text{ B}$ scalar pools and $<16\text{ KiB}$ host metadata from `cudaMallocAsync` device compute pools so cached host pointers never leak into Tensor Core kernels.
14. **`skill/sub20us-rdma-decode-collectives` (Pre-Registered UC Queue Pairs + Busy-Polled Multi-Cable Mesh):**
    - *Rule:* For tensor-parallel token decode (2–32 KB payloads), bypass OS TCP stacks using pre-registered bounce buffers, Unconnected RDMA QPs, 2-deep pipelining, dual-cable striping, deterministic rank-order reduction, and userspace CQ busy-polling on an isolated communication stream.
15. **`skill/boundary-hardened-kernel-engineering` (Typed Cache Keys, Pre-Widened 64-Bit Offsets & Hardware Resource Introspection):**
    - *Rule:* Query per-device shared-memory/register/threadgroup caps at runtime before kernel launch; cast tensor dimensions to `int64_t` *before* multiplication when elements can exceed $2^{31}-1$ (while preserving `int32` inner loops below the threshold); and serialize `(dtype, byte_len, bytes, source_hash)` in all JIT/compile caches.
