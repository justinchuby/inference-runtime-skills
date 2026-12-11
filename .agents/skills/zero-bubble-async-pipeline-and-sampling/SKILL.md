---
name: zero-bubble-async-pipeline-and-sampling
description: Eliminate host-device synchronization bubbles via 1-step-ahead async queuing (FutureMap / async_eval / HandlesInput), peel non-output prompt logits before o_proj/lm_head, run pre-softmax O(V) threshold/radix sampling, and overlap zero-copy grammar bitmasks.
surprise_score: 5.9
surprise_tier: 2
effectiveness_score: 7.3
effectiveness_tier: 3
---

# Zero-Bubble Async Pipeline, Logit Peeling & Pre-Softmax Sampling

## When to Use

Load this skill when GPU/NPU utilization drops between decode steps, Python/CPU scheduling overhead limits tok/s, prefill OOMs on large (`128K–256K`) vocabularies, or Top-K / Top-P / `min_p` / JSON grammar sampling takes `>0.1 ms/step`:

- **GPU idle gaps (`150 µs – 4 ms`) between tokens** visible in Nsight Systems, Metal System Trace, or browser DevTools.
- **Unconditional `.item()` / `.cpu()` / logprob formatting** stalls the decode loop by `-20% to -30%`.
- **Prefill VRAM spikes by `1–4 GB`** materializing `[B, chunk_len, V]` logits when only the final prompt token is sampled.
- **$O(V \log V)$ full-vocab sort or full-vocab Softmax** bottlenecks `150K–256K`-vocab models (`Qwen3`, `Gemma-4`) or structured JSON/CFG decoding copies megabyte bitmasks every step.

Deep-dive reference: [`references/async-overlap-and-sampling-matrix.md`](references/async-overlap-and-sampling-matrix.md), [`docs/cross-pollination/async-pipeline-kv-lifecycle-and-moe.md`](../../../docs/cross-pollination/async-pipeline-kv-lifecycle-and-moe.md), and [`docs/cross-pollination/cold-start-npu-disaggregation-and-sampling.md`](../../../docs/cross-pollination/cold-start-npu-disaggregation-and-sampling.md).

## Quantitative Crossovers & Equations

1. **Zero-Bubble 1-Step-Ahead Condition**:
   $$\text{GPU Bubble} = \max\!\left(0,\; T_{\text{host\_prep}}(t+1) + T_{\text{wakeup\_sync}}(t) - T_{\text{device}}(t)\right) = 0 \quad \text{iff step } t+1 \text{ is enqueued BEFORE waiting on step } t.$$
   - Eliminates `150–600 µs` Python dispatch (`SGLang` **+10–30%**, `mlx-lm b43194c`), `150–400 µs` XNU sleep (`LiteRT-LM` ARM64 `WFE` **+15–25%**), and `>= 4 ms` browser `setTimeout` clamp (`LiteRT-LM` WebGPU `mapAsync` **-4 ms/tok**).

2. **Unread Prompt-Chunk & Pre-`o_proj` Elision Savings (`TensorFold #2941` × `llama.cpp #33734` × `mlx-lm 24fefe3`)**:
   For a prompt of length $L$ processed in chunks of size $C$ with vocabulary $V$:
   - Peeling `hidden[-1:]` before `lm_head` saves `2 * B * (C - 1) * V` bytes (`~1.5 GB` at $C=4096, V=152\text{K}$).
   - Exiting layer $L_{\text{last}}$ **immediately after KV/recurrent writes** on all non-final chunks (and slicing to output-bearing rows *before* last-layer `attn_o_proj` + FFN on the final chunk) cuts TTFT by **-3.9% to -11.7%**.

3. **Pre-Softmax Threshold / Radix Sampling Complexity (`FlashInfer #3461` × `LiteRT-LM 4dcc05f8` × `mlx-lm f79dba7`)**:
   - `min_p` in log-space needs **zero Softmax and zero sort**: mask $\ell_i < \ell_{\max} + \ln(p_{\min})$ in $O(V)$.
   - Selecting `top_k` ($k \le 1024 \ll V$) via GPU radix-select (`top_k_cub`) or SIMD 4-lane min-heap root threshold $\tau$ (`AllFalse(Gt(v, tau))` skips `>99.9%` of 256K vocab) **before** computing `exp`/Softmax over $k$ survivors yields **2×–4.8× faster sampling**.

## Step-by-Step Optimization Recipe

1. **Enqueue Step $t+1$ *before* synchronizing Step $t$**:
   - **Lazy Symbolic DAG Runtimes**: Construct `next_y = step_fn(y)` symbolically over unevaluated device-tensor handles, submit asynchronous graph evaluation of `next_y` first, and only then read step $t$'s scalar token (`mlx-lm generate.py`). Store `KVCache.offset` as a device-resident scalar tensor so variable-accept speculation stays async without host graph breaks.
   - **Eager Dual-Stream Python (`PyTorch`)**: Schedule batch $N+1$ on `schedule_stream` using negative `FutureMap` slot indices (`-slot_idx`), resolved on-device via CUDA event wait after `forward_stream` finishes batch $N$ (`SGLang #11210`); upload only flat NumPy block-table **diffs** (`vLLM #25266`). Above `2,000 tok/s`, call `gc.freeze()` + `gc.disable()` (with manual periodic collection) and bind C++ kernels via `TVM-FFI` (`1–2 µs` vs `15 µs` `pybind11`).
   - **Native C++/Zig (`CUDA/Metal/Vulkan/WebGPU`)**: Chain an on-device input-staging kernel (`Sampler::HandlesInput()`, `LiteRT-LM faba3507`) writing `(sampled_tok, pos+1, mask)` directly into step $t+1$'s device buffers; submit step $t+1$ before awaiting step $t$'s 4-byte `int32` readback.
2. **Replace OS kernel-sleep waits with low-latency completion primitives**:
   - iOS/macOS Metal: signal an atomic flag in `addCompletedHandler` + `__sev()` and wait via ARM64 `LDAXR` / `WFE` / `CLREX` (`LiteRT-LM 39889f6f`, **+15–25%**).
   - Linux/Windows Vulkan/PCIe: spin-poll `50–200 µs` in userspace before falling back to `SYNC_FD`/futex sleep (`llama.cpp #34027`, **+54% TP tok/s**).
   - Browser WebGPU/Wasm: `await buffer.mapAsync()` directly via `EM_ASYNC_JS` microtasks, never `emscripten_sleep(1)` (`LiteRT-LM fd03d1c3`, **-4 ms/tok**).
3. **Peel unread prompt tokens *before* last-layer `o_proj`, FFN, and `lm_head`**:
   - When `prompt_logprobs` is disabled: on non-final prefill chunks, stop the final transformer block right after writing `K, V` (or recurrent state); on the final chunk, slice hidden states to `[-1:]` before `attn_o_proj` + MLP + `RMSNorm` + `lm_head` (`llama.cpp #33734`, `TensorFold #2941`).
   - On `TP >= 2` greedy/top-k decode, compute shard-local `(max_val, local_id)` over $V / R$ columns on each GPU and exchange `8–512 bytes` instead of gathering `[B, V]` logits (`TensorFold b00f466b`, **+5.22% decode**).
4. **Move sampling, bitplane seed screening & grammar masking on-device, pre-Softmax**:
   - **Single-Kernel Sorting-Free Gumbel-Rejection (`uzu UnifiedSampling`)**: Fuse `GrammarBitmask -> Temperature -> MinP -> TopK -> TopP -> GumbelMax` in **1 GPU kernel with `0` scratch buffers** (`~1.1` passes over logits via ternary-pivot binary search + Gumbel-max rejection)!
   - **Bitplane Vocab Seed Pass (`Strata vhead_bitplane`)**: On `256K` vocabs, read only the **MSB bitplane (`1.5 µs`)** to upper-bound logits and evaluate full `lm_head` rows on `~0.6%` (`~1,500`) survivors!
   - **Zero-Copy Grammar Masks (`vLLM #71717`, `LiteRT-LM`)**: Read host-mapped UVA bitmasks once via `__ctz` (`-80..300 µs/step`), or apply $O(1)$ `OverlayTokenLogitMask` sparse exemptions over dense `[-inf]` ranges on CPU/NPU without touching `256K` floats (`llama.cpp #25532`).

### Reference 1-Step-Ahead Pipeline & Pre-Softmax `min_p`

```python
# Zero-bubble 1-step-ahead async decode loop (enqueue step t+1 BEFORE syncing step t!)
def generate_zero_bubble(step_fn, prompt_y, max_tokens: int):
    y = step_fn(prompt_y)
    async_submit(y)                     # Kick off token 0 on GPU/NPU
    for _ in range(max_tokens):
        next_y = step_fn(y)             # Symbolic / FutureMap(-slot) / HandlesInput()
        async_submit(next_y)            # Enqueue step t+1 BEFORE waiting on step t!
        tok_id = y.read_scalar_int32()  # 4-byte readback overlaps with step t+1 execution
        yield tok_id
        y = next_y

# Log-space min_p + Top-K BEFORE Softmax (zero full-vocab exp(), zero O(V log V) sort)
def pre_softmax_filter(logits, min_p: float, top_k: int):
    thresh = logits.max(dim=-1, keepdim=True) + math.log(min_p)  # Stay in FP16/BF16!
    masked = where(logits >= thresh, logits, -float("inf"))
    top_vals, top_idx = radix_topk(masked, k=top_k)              # O(V) radix/min-heap
    probs = softmax_fp32(top_vals)                               # exp() on k << V items only!
    return top_idx, probs
```

## Cross-Engine Evidence

| Runtime | Commit / PR | Mechanism | Measured Result |
| :--- | :--- | :--- | :--- |
| `SGLang` | `#11210`, `#14096`, `#49263` | Dual-stream `FutureMap` + removing hidden logprob sync + `gc.disable()` | **+10–30%** E2E serving throughput |
| `LiteRT-LM` | `faba3507`, `39889f6f`, `fd03d1c3`, `4dcc05f8` | `HandlesInput()` + ARM64 `WFE` + WebGPU `mapAsync` + Highway Top-K | **+15–25%** iOS decode, **-4 ms/tok** WebGPU, **4.8×** CPU Top-K |
| `FlashInfer` & `vLLM` | `#3461`, `#1641`, `vllm #71717` | `top_k_first` radix sampling + `TVM-FFI` + UVA host grammar bitmasks | **2–4×** sampler speed; **-80..300 µs/step** structured output |
| `TensorFold` & `llama.cpp` | `#2941`, `b00f466b`, `#33734` | Non-final chunk early-exit + pre-`o_proj` slice + TP sharded argmax | **-3.9% to -11.7%** TTFT; **+5.22%** TP decode |
| `mlx-lm` | `b43194c`, `24fefe3`, `f79dba7` | 1-step-ahead lazy DAG queue + `prompt[:-1]` peel + $O(V)$ `min_p` | Zero-bubble Metal pipeline + `-1.5 GB` prefill peak RAM |

## Anti-Patterns & Reverted Traps

- **Hidden scalar syncs in streaming/logging code (`mlx-lm #1950`, `SGLang #14096`)**: Calling `.item()`, `.tolist()`, or `any(tok in stop_ids)` on GPU tensors before enqueueing step $t+1$ silently destroys overlap (`-30%` tok/s).
- **Overlapping two back-to-back prefill (`EXTEND`) batches (`SGLang #11856`)**: Prefill already saturates GPU compute; pipelining prefill $N+1$ ahead of prefill $N$ delays batch $N$'s TTFT with zero throughput gain. Drain `last_batch` when both are prefill.
- **Missing `tensor.record_stream(forward_stream)` across dual streams (`SGLang #34076`)**: Causes silent allocator use-after-free corruption when `schedule_stream` frees buffers still read by `forward_stream`.
- **Upcasting FP16/BF16 logits to FP32 across full vocab on unified memory (`mlx-lm`)**: Doubles memory traffic and regresses sampling up to **35×**; keep log-space thresholds in native precision and cast only $k$ survivors to FP32.

## Verification Contract

1. Capture a 32-step decode trace (Nsight Systems / Metal System Trace / Perfetto) and assert **inter-step GPU idle gap `< 15 µs`** and **zero `[B, V]` D2H copies**.
2. Assert exact token parity with `prompt_logprobs=False` pre-`o_proj` slicing vs full-chunk evaluation, and verify `prompt_logprobs=True` automatically disables unread-row elision.
3. Verify statistical distribution parity (chi-squared / KL $< 10^{-3}$) of `top_k_first` + log-space `min_p` against a reference FP64 full-vocab Softmax sampler.
