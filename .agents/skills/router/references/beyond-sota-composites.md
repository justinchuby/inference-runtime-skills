# Beyond-SOTA Cross-Runtime Composite Architectures

Distilled from the 6 Phase 2 cross-pollination studies ([master-blueprint.md](../../../../docs/cross-pollination/master-blueprint.md), [speculative-and-hybrid-attention.md](../../../../docs/cross-pollination/speculative-and-hybrid-attention.md), [quantization-graph-fusion-and-collectives.md](../../../../docs/cross-pollination/quantization-graph-fusion-and-collectives.md), [attention-uma-and-register-diet.md](../../../../docs/cross-pollination/attention-uma-and-register-diet.md), [async-pipeline-kv-lifecycle-and-moe.md](../../../../docs/cross-pollination/async-pipeline-kv-lifecycle-and-moe.md), [cold-start-npu-disaggregation-and-sampling.md](../../../../docs/cross-pollination/cold-start-npu-disaggregation-and-sampling.md)). No single engine today implements all components of these composites simultaneously.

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

---

## Wave 3–6 Chimera Designs (`D1..D9` across 14 Engines)

Synthesized from [wave3-14-runtime-synthesis.md](../../../../docs/cross-pollination/wave3-14-runtime-synthesis.md), [multi-agent-and-multi-model-serving.md](../../../../docs/cross-pollination/multi-agent-and-multi-model-serving.md), [x86-cpu-moe-and-multimodal-synthesis.md](../../../../docs/cross-pollination/x86-cpu-moe-and-multimodal-synthesis.md), [mlx-metal-moe-and-multimodal-synthesis.md](../../../../docs/cross-pollination/mlx-metal-moe-and-multimodal-synthesis.md), [master-negative-result-ledger.md](../../../../skills/common/five-gate-verification-and-negative-results/references/master-negative-result-ledger.md), and [chimera-beyond-sota-architectures.mmd](../../../../docs/diagrams/chimera-beyond-sota-architectures.mmd):

1. **`D1: ShadowHeap-MoE-Spec` (`Magnitude` + `Strata` + `Basalt` + `TRT-Edge`)**:
   - Couples `Magnitude` KKT `s/B` shadow-price VRAM arbitration (`ExpertBank <-> KV <-> PrefixCache <-> Draft`), `Strata` `KvElastic` 2 MiB VMM donation + `RouterLookahead v2`, and the MoE coupon-collector speculative tree width clamp $U(m) = E(1 - (1 - k/E)^m)$ so speculative trees shrink automatically when expert PCIe/NVMe miss cost rises.
2. **`D2: RotAbsorb-LazyFA4` (`uzu` + `Strata` + `Magnitude` + `Basalt`)**:
   - Pairs `Strata` `SealKV` `lag=32 > W_verify` FP16 recent-token ring with `uzu` RHT-INT8 `QK^T` + `log2(v_scale)` logit absorption (`UINT8×UINT8` integer `PV` on AGX3 `igemm16x16x16.fp` / `dp4a`), `Magnitude` zero-decode `absorb_affine` `K8V4`, and FA-4 `8.0`-unit lazy online-softmax rescaling (`-90%` accumulator rescales), verified by Opus Gate `G3` (`--kl-p99` + RULER + JSON/code).
3. **`D3: SubtreeWY-SemanticRadix` (`uzu` + `Basalt` + `Strata` + `SGLang`)**:
   - Combines `uzu` warp-specialized subtree-masked WY `TreeVerify` (Warp 0 SIMD inverse, Warps 1..16 `H_0` MMA), `Basalt` 4-boundary semantic `<think>` checkpoints + live zero-recompute `</think>` soft-stop latch, `SGLang` cost-aware quadratic `StateCost` `SLRU` eviction, and `Strata` `FP64` RoPE + $O(1)$ two-sided linear $A \cdot S \cdot B$ GDN + 12-token tail-replay cross-model `Cache Bridge`.
4. **`D4: AssociativeSplitK-Trellis` (`TensorFold` + `Magnitude` + `uzu` + `Basalt`)**:
   - Pairs `TensorFold` batch-invariant associative `int32` Split-K (`atom.add.acq_rel.gpu` last-arriver RNE no-FMA epilogue) with `uzu` reversed-tape pure-ALU `QtipGaussian` / LUT-free `E2M1` register bit-unpacking and `Magnitude` `ROTATION_LAYERS = 4` cold-LLC autotuning gated by the $\alpha \le 8.0$ storage-resolution noise yardstick.
5. **`D5: ZeroROCm-CoopMat-UMA` (`Magnitude` + `RustingStrata` + `llama.cpp` + `uzu`)**:
   - Delivers zero-ROCm `632+ tok/s` inference on consumer RDNA3/4, `Strix Halo`, Intel `Xe2`, and Qualcomm Adreno via Vulkan 1.4 `KHR_cooperative_matrix` (`OpFmaKHR` + single `coopmat(0.0)` helper), `MOVNTDQA + mfence` WC bypass, `VK_EXT_conditional_rendering` `2^19`-poll TDR-safe GPU loops, and OS-aware geometric NVMe/`WorkingSetLedger` streaming.
6. **`D6: ShadowPriced-Residency-Ladder` (`vLLM` + `torch_memory_saver` + `SGLang` + `Magnitude` + `FlashInfer`)**:
   - Unifies KKT `s/B` shadow pricing across `ActiveKV`, `ToolWaitKV`, `ExpertBank`, `PrefixCache`, `SleepingModel` ($\lambda_m T_{\text{wake}}/W$), and rank-bucketed `AdapterSlots`, paired with VA-preserving L1/L2 VMM sleep/wake (`cudagraph_scratch` release + quiescent TP barriers), `GDSF` clock eviction, `LoRADrainer` + Cake MoE `(adapter, expert)` binning, and 8-SM Green Context spatial co-residency ($G > 1.12$).
7. **`D7: CriticalPath-Agent-Fabric` (`SGLang` + `vLLM` + `FlashInfer` + `Basalt` + `Strata`)**:
   - Couples `PLAS` critical-path MLFQ + bounded-window (`W=64`) LPM + monotone newest-evict/oldest-restore swap, Soft-Hold + async host KV offload ($\rho < 1$, stabilizing $\rho_{\text{eff}} = \rho(1 + m\kappa) < 1$), TPOT-safe canonical-grid prefill chunking ($C^*$), refcounted CoW + `Cascade Attention` ($P > P^*$), `CacheBlend` non-prefix selective recompute, and `Gate G11-B` single-hop `Bridge-then-Heal` Scout$\to$Reasoner escalation.
8. **`D8: CCD-Tiled-Hybrid-Expert-Fabric` (`SGLang kt-kernel` + `llama.cpp` + `vLLM` + `Strata` + `RustingStrata` + `Magnitude`)**:
   - Partitions large MoE + multimodal models across discrete GPU VRAM and x86-64 host DDR using the token-density crossover $M_e^* = b_w / [2 \cdot \text{BW}_{\text{PCIe}}(1/F_{\text{CPU}} - 1/F_{\text{GPU}})]$: cold experts with $M_e \le M_e^*$ execute on P-core-pinned CCD/NUMA worker pools (`M <= M*_AMX` packed `AVX-512 VNNI`/`VBMl` `VPSHUFB` GEMV; `M > M*_AMX` `AMX-INT8`/`AMX-BF16` with `TILERELEASE`; `>= ceil(BW_DDR/BW_GMI)` CCD span + `1.5 µs` hierarchical barriers), dense experts ($M_e > M_e^*$) stream over PCIe overlapped with shared experts, `MOVNTDQA + _mm_mfence()` guards WC Vulkan BARs while cached host mailboxes drive CUDA pinned rings, and compute-bound `AMX-BF16` ViT prefill + host `PLE` row gather run concurrently off VRAM, enforced by Gate `G12`.
9. **`D9: ZeroCopy-UMA-NAX-Engine` (`MLX` + `uzu` + `llama.cpp` + `Strata` + `TensorFold` + `vLLM Metal` + `Magnitude`)**:
   - Unifies Apple Silicon `g13..g18` execution: 4-stage quantized linear ladder (`qmv` $\to$ `qmv_mma`/`qmv_nax` `M<=16` $\to$ `qmm_splitk_nax` $\to$ public MPP `qmm_int_nax` `M>=32` / M6 `igemm8x16x16`), `[64, 4E)` MoE sort-gap elimination + single-dispatch `MoeMega` (`Apple9+`, `batch<=32`) with `>=64B` `BypassL1L2=3` cold expert streaming, `RHT-INT8` `QK^T` + `log2(v_scale)` unsigned `UINT8` `igemm` $PV$ (zero NAX 10-bit TF32 bias + zero 3-launch quantized SDPA materialization), packed varlen ragged batching (`3.02×`), first-fit `<=32` `MTLResidencySet`s + default-on `100 ms` keepalive + `QD>=8` `F_NOCACHE` `pread` CLOCK/`FSR` MoE/PLE streaming (`5.07–7.43×`, zero UMA CPU offload), bimodal phone-vs-Mac ANE ViT + `VisionFeatureCache`, and TB5 `jaccl` UC-QP RDMA TP ($\alpha < \alpha^* \approx 25\ \mu\text{s}$), enforced by Gate `G13`.


