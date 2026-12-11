# MoE Dispatch Regimes, Single-Batch Overlap & Out-of-Core Slot Cache Reference

Distilled from [`docs/cross-pollination/async-pipeline-kv-lifecycle-and-moe.md`](../../../../docs/cross-pollination/async-pipeline-kv-lifecycle-and-moe.md) and [`docs/cross-pollination/cold-start-npu-disaggregation-and-sampling.md`](../../../../docs/cross-pollination/cold-start-npu-disaggregation-and-sampling.md).

## 1. End-to-End MoE Sublayer Optimization Checklist

| Stage | Baseline Bottleneck | SOTA / Beyond-SOTA Mechanism | Provenance |
| :--- | :--- | :--- | :--- |
| **1. Router & Top-K** | `6–8` tiny ops/layer (`~330` graph nodes/step on 48-layer MoE) | **18-variant Warp-Per-Token `TOPK_MOE`** (`softmax`/`sigmoid`/`sqrt_softplus` + bias + DeepSeek group-topk + argsort + renorm + scale in FP32 regs) + prologue-fused multi-row router GEMV & dedup | `llama.cpp #25267,#31615`, `TRT-Edge moeSigmoidGroupTopkKernels.cu`, `TensorFold #5471` (`+8.0%`) |
| **2. Input Quantization** | Quantizing `[T * top_k, H]` redundantly | Quantize `[T, H]` **once** (`FP4`/`Q8_K` + `bsums`), then gather/broadcast indices | `llama.cpp #25441` (`-61%`) |
| **3. Expert `gate+up` & `down`** | Separate `gate`/`up` launches + fixed `64/128` PoT tiles spill hot experts | **Horizontal `W_gate \|\| W_up (+ shared_gate \|\| shared_up)` + in-reg `SwiGLU`** (up to 6 ops) + unsorted `gather_qmv` ($R < 64$) $\to$ sorted `tn8..128` + `N72,80` + `BN=64` | `llama.cpp #26779,#31898` (`+10–12.4%`), `TRT-Edge nvfp4DualGemmPlugin`/`e649dadc`, `mlx-core #4508,#4853`, `FlashInfer #7961` |
| **4. Shared Expert + Combine** | Unordered FP16 `atomicAdd` + 3 AllReduces/block | Deterministic `0..top_k-1` FP32 sum + local `routed + shared` add before collective + Pre-norm Row Reduce-Scatter | `TRT-Edge 23aa9e4d`, `llama.cpp #26490`, `TensorFold #2977` (`-41%` bytes) |
| **5. Comm-Compute Overlap** | TBO batch-halving starves Tensor Cores | **Single-Batch Overlap (`SBO`)**: Shared Expert $\parallel$ `Dispatch`; per-`block_m` atomic flag streams `Combine` tiles during `Down` GEMM | `SGLang #9660`, `FlashInfer #6346` (`-48%` latency) |
| **6. Out-of-Core Streaming** | `mmap` thrashing + host router sync | In-graph `ClassLRU` ($H=128$) / union CLOCK + layer-$l+1$ hidden-state forecast + `8 MiB` `io_uring` `O_DIRECT` + CPU miss share $F^*$ | `llama.cpp #31233,#33963,#30966`, `TensorFold #3667,e396771f` |

## 2. MoE Router Fusion, Horizontal `Gate+Up` Block Fusion & CI Gates

1. **18-Variant Warp-Per-Token `TOPK_MOE` Router Kernel (`llama.cpp #25267, #31615`, `TRT-Edge moeSigmoidGroupTopkKernels.cu`)**:
   - **Fused Chain**: `gating_fn` (`softmax` / `sigmoid` / `sqrt_softplus`) $\to$ optional `expert_bias` add (used for selection only, while un-biased scores weight outputs on DeepSeek-V3/Nemotron!) $\to$ `n_group` top-2 group-score sum & mask $\to$ warp-shuffle bitonic/register `top_k` argsort $\to$ optional `clamp` / `renormalize` $\to$ `routed_scaling_factor` multiply.
   - **Impact & Invariants**: Eliminates **~330 tiny graph nodes per decode step** on 48-layer MoEs (`6–7` launches/layer $\to 1$), avoids intermediate `[T, E]` HBM traffic, and keeps Phase-1 graph topology **100% batch-size-independent** (`llama.cpp #29986`). Always compute router logits in **FP32** after **symmetric `T_wire` local pre-rounding** (`#22299`) so TP ranks never diverge on near-tied experts.
   - **Prologue Speculative Extension (`TensorFold #5471`)**: Piggyback multi-row speculative tree router GEMV (`[W_verify, E]`) + 1-thread/slot active-expert bitmask deduplication onto the tail of the preceding `RMSNorm`/rotation kernel (**+8.0% tok/s**).
2. **Horizontal `Gate + Up (+ Shared Expert) + SwiGLU` Fusion & Fusion-Count Regression Gate**:
   - **Mechanism**: Concatenate contiguous `W_gate || W_up` per expert (and `shared_gate || shared_up` when matching dtype/quant, fusing up to **6 ops** in `llama.cpp #26779, #31898` and `nvfp4DualGemmPlugin` in `TRT-Edge`) so quantized input `x_q` is read once, column tiles double in width (**+10–12.4% at `B = 2..8`**), and `SwiGLU`/`GeGLU` executes in registers before writing `[R, I]`.
   - **Mandatory Fusion-Count CI Gate (`TRT-Edge e649dadc`, `llama.cpp test-fusion.cpp`)**: Refactoring activations to token-major layout in `TRT-Edge v0.11.0` (`e649dadc`) silently broke pattern matching for `nvfp4DualGemmPlugin` while keeping outputs functionally valid! Every CI suite must assert exact expected counts of fused `TOPK_MOE` and `DualGemm`/`MUL_MAT_ID+GLU` nodes in built graphs across decode and prefill shapes.

