# MoE Dispatch Regimes, Single-Batch Overlap & Out-of-Core Slot Cache Reference

Distilled from [`docs/cross-pollination/async-pipeline-kv-lifecycle-and-moe.md`](../../../../docs/cross-pollination/async-pipeline-kv-lifecycle-and-moe.md) and [`docs/cross-pollination/cold-start-npu-disaggregation-and-sampling.md`](../../../../docs/cross-pollination/cold-start-npu-disaggregation-and-sampling.md).

## 1. End-to-End MoE Sublayer Optimization Checklist

| Stage | Baseline Bottleneck | SOTA / Beyond-SOTA Mechanism | Provenance |
| :--- | :--- | :--- | :--- |
| **1. Router & Top-K** | Separate tiny GEMV + sort launch | Piggyback multi-row router GEMV + 1-thread/slot active-expert dedup onto prior norm/rotation kernel | `TensorFold #5471` (`+8.0%`) |
| **2. Input Quantization** | Quantizing `[T * top_k, H]` redundantly | Quantize `[T, H]` **once** (`FP4`/`Q8_K` + `bsums`), then gather/broadcast indices | `llama.cpp #25441` (`-61%`) |
| **3. Expert `gate+up` & `down`** | Fixed `64/128` PoT tiles spill hot experts & waste narrow cols | Unsorted `gather_qmv` ($R < 64$) $\to$ sorted `tn8,16,24,32,48,64,72,80,128` + `BN=64` narrow-col tiles | `mlx-core #4508,#4853`, `FlashInfer #7961`, `TRT-Edge e649dadc` |
| **4. Shared Expert + Combine** | Unordered FP16 `atomicAdd` + 3 AllReduces/block | Deterministic `0..top_k-1` FP32 sum + local `routed + shared` add before collective + Pre-norm Row Reduce-Scatter | `TRT-Edge 23aa9e4d`, `llama.cpp #26490`, `TensorFold #2977` (`-41%` bytes) |
| **5. Comm-Compute Overlap** | TBO batch-halving starves Tensor Cores | **Single-Batch Overlap (`SBO`)**: Shared Expert $\parallel$ `Dispatch`; per-`block_m` atomic flag streams `Combine` tiles during `Down` GEMM | `SGLang #9660`, `FlashInfer #6346` (`-48%` latency) |
| **6. Out-of-Core Streaming** | `mmap` thrashing + host router sync | In-graph `ClassLRU` ($H=128$) / union CLOCK + layer-$l+1$ hidden-state forecast + `8 MiB` `io_uring` `O_DIRECT` + CPU miss share $F^*$ | `llama.cpp #31233,#33963,#30966`, `TensorFold #3667,e396771f` |
