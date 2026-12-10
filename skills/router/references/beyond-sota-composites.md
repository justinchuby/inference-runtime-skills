# Beyond-SOTA Cross-Runtime Composite Architectures

Distilled from the 6 Phase 2 cross-pollination studies ([master-blueprint.md](../../../docs/cross-pollination/master-blueprint.md), [speculative-and-hybrid-attention.md](../../../docs/cross-pollination/speculative-and-hybrid-attention.md), [quantization-graph-fusion-and-collectives.md](../../../docs/cross-pollination/quantization-graph-fusion-and-collectives.md), [attention-uma-and-register-diet.md](../../../docs/cross-pollination/attention-uma-and-register-diet.md), [async-pipeline-kv-lifecycle-and-moe.md](../../../docs/cross-pollination/async-pipeline-kv-lifecycle-and-moe.md), [cold-start-npu-disaggregation-and-sampling.md](../../../docs/cross-pollination/cold-start-npu-disaggregation-and-sampling.md)). No single engine today implements all components of these composites simultaneously.

---

## 1. `CAPE-Spec` — Concurrency-, Acceptance- & Predictability-Elastic Speculation

Unifies `TensorRT-Edge-LLM` (`DFlash2` + `DDTree`), `vLLM` (EMA cost-per-token gate + bilinear draft selector), `SGLang` (3-graph zero-sync `FutureMap`), and `TensorFold` (`p_survive` depth truncation):
- **Closed-Loop Controller**: Tracks rolling acceptance $\hat{\alpha}_{\text{EMA}}$ and concurrency $c$.
- **Regime Switch**: Bypasses speculation when $c \ge 32$ or $\tau_{\text{EMA}} < 1.35$; selects sequential EAGLE-3/4 + `DDTree` online-LSE pruning when $\hat{\alpha}_{\text{EMA}} \ge 0.72$; switches to 1-pass block-diffusion `DFlash2` on high-entropy reasoning ($\hat{\alpha}_{\text{EMA}} \in [0.40, 0.72)$) with `64K` draft-only frequency-sorted vocab (`never <= 32K`).
- **Controller-Coupled Benchmarking**: Evaluates kernel speedups with the adaptive controller **active**, catching second-order controller shifts where faster target verification tightens draft survival gates.

## 2. `ZeroClone-HybridRadix` — Unified Hybrid Recurrent + Attention Arena & Speculative Verify

Unifies `TensorRT-Edge-LLM` (`gdnTreeChunkKernels`), `SGLang` (`HiRadixCache`), `mlx-lm` (`ArraysCache` checkpoint ring + `<think>` eviction), and `LiteRT-LM`:
- **Zero-Clone Tree Verify**: Evaluates arbitrary speculative trees over GDN/Mamba2 states **read-only** via bit-packed `uint64` ancestor masks (`K <= 64`), committing only the winning path via `replay_accepted_tokens` (`M <= 8`).
- **3-Tier Prefix Radix Node**: Couples trimmable paged global KV, bounded modulo-ring SWA KV, and periodic non-trimmable recurrent state checkpoints (`every 256–512 tokens`) with automatic post-answer `<think>`/`<thought>` KV eviction (`pre-<think>` checkpoint + decode offload skip + async post-turn compaction).

## 3. `MassGuarded-Cascade-DSA` — Lossless Prefix Cascade + Mass-Gated Sparse Tail Attention

Unifies `FlashInfer` (`merge_states` online-LSE Cascade Attention), `mlx-lm` (DeepSeek `DSA` `blocked_topk` + `L==1` absorbed MLA), and `llama.cpp` (`r = m/s < 0.3` Skip-Softmax):
- **Shared Prefix Pass**: Reads shared system/tool prefix KV once across the batch/tree at `B=1` bandwidth.
- **Suffix Sparse Pass**: Uses `L==1` absorbed MQA (`576`-dim latent) or `DSA` Lightning Indexer `top-k`, gated per layer by offline calibration of softmax mass share $r = m/s < 0.30$ so hybrid few-global-attention models (`Qwen3.5`) never suffer sparse-tail collapse.

## 4. `PC-PMML` — Palette-Compensated Pre-Hoisted Mixed-Mantissa Matmul Ladder

Unifies `llama.cpp` (`block_q8_K.bsums`), `ExecuTorch` (rational `408/577` integer FWHT), `TensorRT-Edge-LLM` (`NVFP4` + post-FP32-MMA `W2A16` super-scale), and `MLX` (`qmv_mma`/`qmv_nax` + Metal 4 LUT):
- **1-Copy Weight Storage** feeding 4 $M$-regimes (`GEMV -> streaming small-M MMA -> occupancy split-K -> large-tile TMA/NAX/Stream-K`).
- **Zero-Overhead Outliers & Asymmetric Zero-Points**: Integer `408/577` Walsh-Hadamard rotation amortizes activation outliers once per token; `bsums` hoists asymmetric zero-point correction out of the inner dot loop; super-block scales multiply **after** FP32 MMA accumulation.

## 5. `SVH-VCA` — Static-View-Erased Two-Phase Graph + Chunked PDL Executor

Unifies `llama.cpp` (`alloc_dep` + 2-phase fusion), `ExecuTorch` (zero-copy view erasure + 3-arena packing), `MLX` (`compile` + untracked encoder), and `TensorRT-Edge-LLM` / `vLLM` (512-node chunked CUDA Graphs + PDL):
- **Phase 1 (Compile/Load)**: Erases `view`/`reshape`/`permute` metadata nodes into stride descriptors, injects `alloc_dep` liveness edges, packs immutable/mutable/scratch arenas, and partitions graphs into `<= 512`-node executable chunks (`<= 128` Vulkan dispatches / untracked Metal encoder scopes).
- **Phase 2 (Step Dispatch)**: Evaluates runtime $M$-regime kernel selection and PDL overlap audited by `audit_ptx_pdl_and_spills.py` with zero dynamic heap allocations.

## 6. `TS-SWC` — Topology-Symmetric Sub-15 µs Wire Collectives + Skew-Safe MoE SBO

Unifies `TensorFold` (`T_wire` pre-rounding + `-41%` MoE Row Reduce-Scatter), `llama.cpp` (PCIe 64B cache-line flag ring), `MLX` (TB5 `jaccl` RDMA + `N24/48/72/80` MoE tiles), and `FlashInfer` / `SGLang` (`multimem.red` + Single-Batch Overlap):
- **Bit-Identical Multi-Rank Arithmetic**: Pre-rounds partial sums to wire precision (`BF16`/`FP16`) before cross-rank reduction (`rank 0 == rank k == TP1`).
- **Sub-15 µs Small-Payload Transport**: Bypasses NCCL/RCCL for `<= 256 KB` decode collectives via PCIe BAR1 64B tokens, NVSwitch `multimem`, ConnectX-7 fused `NVFP4+AllReduce`, or TB5 `jaccl`, overlapped with shared-expert compute via SBO.

## 7. `Elastic-Quadrant-VMM` — OS-Aware 4-Quadrant Unified & Virtual Memory Manager

Unifies `MLX` (sharded `<= 32` `MTLResidencySet`), `llama.cpp` (UMA `mmap` disable + `cuMemMap`), `TensorRT-Edge-LLM` (in-place arena repack + `MADV_DONTNEED`), and `LiteRT-LM` / `ExecuTorch` (single-delegate `-3 GB` weight drop + `AHardwareBuffer`):
- Automatically selects Q1 (Apple `mmap` + sharded residency), Q2 (Linux/Win iGPU `mmap=off` direct upload), Q3 (non-coherent Tegra `cudaMalloc` + `fread` + `< 16 KB` pinned metadata), or Q4 (mobile 3-arena + zero-copy `DMA-BUF`/`AHardwareBuffer` + immediate source-page eviction), bounding cold-start RSS to `<= 1.05x` model size.

## 8. `Fused-TQ4-DP4A` — Hadamard-Rotated 4-Bit Codebook KV + Register-Resident Decode

Unifies `ExecuTorch` (`TurboQuant` `TQ4` Walsh-Hadamard codebook KV), `llama.cpp` (deferred periodic KV rotation), `MLX` (`qmul` threadgroup Q-sharing + 2-pass FlashDecode), and `Intel Xe2` (`(rows, heads, slices)` L2-hot KV grid):
- Compresses KV cache by `3.8x` with `< 0.02` PPL delta while fusing codebook LUT dequantization directly into register-resident `DP4A` / `simdgroup` / `SIMD16` 2-pass GQA decode.
