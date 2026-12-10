# Async Host-Device Overlap & Pre-Softmax Sampling Reference Matrix

Distilled from [`docs/cross-pollination/async-pipeline-kv-lifecycle-and-moe.md`](../../../../docs/cross-pollination/async-pipeline-kv-lifecycle-and-moe.md) and [`docs/cross-pollination/cold-start-npu-disaggregation-and-sampling.md`](../../../../docs/cross-pollination/cold-start-npu-disaggregation-and-sampling.md).

## 1. Host-Device Overlap Mechanisms by Runtime Architecture

| Runtime Style | Step $t \to t+1$ Token Relay | KV / Pos Metadata Update | Host Completion Wait |
| :--- | :--- | :--- | :--- |
| **Python Lazy DAG (`mlx-lm`)** | Unevaluated symbolic tensor passed to `step_fn(y)`; queue async DAG eval of `next_y` before scalar readback | Capacity-padded KV + device-resident scalar offset (`#5061`) | C++ `StreamThread` + Metal `addCompletedHandler` (`MAX_ACTIVE_TASKS=10`) |
| **Python Eager Server (`SGLang` / `vLLM`)** | Dual-stream `FutureMap` negative slots (`-slot_idx`) + `TVM-FFI` (`1–2 µs`) | In-graph Triton metadata hooks (`#32219`) + NumPy block-table diffs (`#25266`) | Dedicated D2H copy stream event for batch $N-1$ while batch $N$ runs |
| **Native C++/Zig (`LiteRT-LM` / `TensorFold` / `llama.cpp`)** | `Sampler::HandlesInput()` GPU subgraph writing `(tok, pos+1, mask)` | Static `ggml_cgraph` / 512-node CUDA Graph / 128-op `VkCommandBuffer` | iOS ARM64 `LDAXR/WFE`; Linux `50–200 µs` spin; WebGPU `EM_ASYNC_JS` `mapAsync()` |

## 2. Readout & Constrained-Decoding Fast-Path Checklist

1. **Non-final prefill chunks**: Exit layer $L-1$ immediately after KV/recurrent state write (unless drafter taps $L-1$ or `prompt_logprobs=True`).
2. **Final prefill chunk**: Slice hidden state to row `[-1:]` *before* `attn_o_proj`, final FFN/MoE, final `RMSNorm`, and `lm_head`.
3. **Grammar bitmask (`XGrammar` / `llguidance`)**: Write bitmask on C++ threadpool into pinned UVA (`cudaHostAllocMapped` / `MTLStorageModeShared`), read each 32-bit word once on GPU (`__ctz` for sparse CPU scan), and graft deterministic forced token runs (`{"name": "`) directly into the verify batch.
4. **Pre-Softmax order**: `Grammar Bitmask -> Log-Space min_p (max + ln min_p) -> Radix/Min-Heap Top-K -> FP32 Softmax over K survivors -> Gumbel-Max / Top-P`.
