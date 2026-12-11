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
### Mental Model (First Principles)

Generating each token depends on the previous token, but the graphics processor can use that result directly without asking the host to read it first. Waiting for even four bytes of output can leave the accelerator idle because the host has not submitted the next step. Fix three separate problems: output readback, next-step metadata that depends on accepted tokens, and moving scores for the whole vocabulary. A vocabulary score here is a logit, and most prompt rows never need any vocabulary scores at all. In a timeline, inspect inter-token holes, copy and synchronization calls, and bytes read or written by the vocabulary projection and sampler.

Use when a graphics processing unit (GPU) or neural processing unit (NPU) sits idle between decode steps, or when input processing (prefill) runs out of video memory because unread logits are materialized.
Also use for slow sampling over large vocabularies, output grammar masks, and speculative decoding (generate candidate tokens, verify them with the target).
Start with a trace that separates host submission, forward compute, device sampling, copy, and host result consumption.
Implementation guide: [Async Overlap and Sampling Matrix](references/async-overlap-and-sampling-matrix.md).

## Quantitative Crossovers & Equations

**Queue starvation.** Let $t$ be the decode step index (unitless), $T_d$ the duration of step $t$ device work, $T_s$ the elapsed time until step $t+1$'s host submission is ready, and $T_m$ the elapsed time until its prerequisites can be consumed (all in µs from step $t$ start). Its exposed gap is $\max(0,\max(T_s,T_m)-T_d)$ before additional launch overhead. If $T_d=800$, $T_s=350$, $T_m=800$, no gap; if the host waits until 800 then spends 350 preparing and submitting, the gap is 350 µs. Submit ahead **and** finish enough of the dependency chain in time; call order alone is not sufficient. For utilization use the union of busy intervals across selected device streams, not their sum.

**Unread score bytes.** Let $B$ be the number of prompt rows batched at each position, $C$ prompt chunk length in tokens, $V$ vocabulary size in tokens, and $b$ bytes per score. Cropping from $C$ rows to one per sequence avoids $bB(C-1)V$ output bytes. At $B=1$, $C=4096$, $V=152{,}000$, $b=2$, that is 1.24 GB (1.16 GiB) before intermediates. Each non-final chunk can omit the final language-model vocabulary projection (`lm_head`) entirely; if its last-layer outputs are truly unread, skip more than the head.

**Device output.** For $R$ output-bearing rows, FP32 (32-bit floating-point) logits cost $4RV$ bytes; signed 32-bit token IDs (`int32`) cost $4R$ bytes. For five rows and $V=131{,}072$, this is 2.5 MiB vs 20 bytes (plus separately requested metadata). With tensor parallelism (TP) across two GPUs sharding *vocabulary rows*, exchange a 4-byte score and 4-byte global ID per row per rank for greedy reduction, not all the logits.

**Skip full-vocabulary softmax when valid.** Let $\ell_i$ be token $i$'s processed, temperature-scaled logit and $\ell_{\max}$ its row maximum (both unitless), and $p_{\min}$ the unitless minimum probability *relative to the maximum*. Because the normalization cancels, keep $\ell_i\ge\ell_{\max}+\ln p_{\min}$ in a linear scan (no sort or full-vocabulary exponentials). For $\ell_{\max}=6$ and $p_{\min}=0.1$, the cutoff is 3.6974. For top-$k$, where $k$ is the number of retained tokens, $V=262{,}144$ and $k=40$ mean 6,554× fewer exponentials in the normalization stage, not 6,554× overall speed.

## Step-by-Step Optimization Recipe

1. **Break the output wait.** Keep sampled IDs on device and queue step $t+1$ before consuming the host result of step $t$. In lazy Apple MLX, build against the unevaluated tensor handle and `mx.async_eval` the next token/side outputs before `.item()`; use two bounded banks. In SGLang eager execution `FutureMap` (`#11210`) uses negative placeholder IDs `-slot` (reserve zero) resolved by a device gather after a forward-stream event. Native `Sampler::HandlesInput()` writes sampled ID, next position and mask into device inputs; bypass for unsafe single-bank state or mandatory host per-layer embedding lookup.
2. **Make step-dependent metadata device-owned.** vLLM `#25266` uploads only flat NumPy block-table edits into persistent GPU tables. Speculative Draft → Verify → Extend needs length increments, accepted KV (key/value) slot remapping, mask updates, FlashMLA (fast multi-head latent attention) block tables, and recurrent Mamba or Gated DeltaNet indices **inside** graph-captured Triton hooks (`#32219`, `#56601`); a host acceptance count cancels the benefit. Fence the shared pool against write-after-read (WAR); `record_stream` keeps allocator-owned storage live and does not replace dependency events.
3. **Make host work cheap, not critical.** On Metal ARM64 use a release-store completion callback with signal event (`SEV`); loop on load-acquire exclusive (`LDAXR`) and wait for event (`WFE`), then clear the exclusive monitor (`CLREX`). On WebGPU use `EM_ASYNC_JS` to await the JavaScript `GPUBuffer.mapAsync()` promise, not nested timer polling. Flush OpenCL producers before waiting and bound Vulkan spin before blocking. Where measured, TVM foreign function interface (TVM-FFI) calls the C++ implementation via a stable C application binary interface (ABI), about 1–2 µs per dispatch on tested paths. Freeze long-lived Python garbage collector (GC) objects; disable cyclic collection only with explicit cycle breaking and a safe collection cadence.
4. **Peel one prompt token first; then prove last-layer liveness.** Feed `prompt[:-1]` in chunks without requesting logits; feed `prompt[-1:]` once to obtain the first generated token's logits. With no prompt log probabilities or other output readers, exit non-final chunks after the last block's required KV/recurrent writes. On the final chunk crop output-bearing rows *after attention but before* the attention output projection (`o_proj`), multilayer perceptron (MLP), final normalization and `lm_head`. DFlash can tap intermediate outputs and leave the final layer unread; Multi-Token Prediction (MTP) using each final-layer output prevents elision.
5. **Cut vocabulary head reads without changing the target.** For TP greedy merge shard-local `(max_val, global_id)` with the reference tie rule. Strata `vhead_bitplane` uses a lossless tiled 4-bit high plane (`hi_tiled`), 8-bit integer (INT8) tensor-core upper bounds, and a 1.5 µs exact `seed_best` pass; score surviving rows using reference arithmetic and keep equal-bound rows unless tie-safe. Magnitude `q2g64` coarse top-64 + exact rescoring is an **approximate proposal head**, not a proven exact greedy shortener; use exact target verification and preserve the proposal law in stochastic acceptance.
6. **Sample where logits live.** Static multi-output GPU sampling (`llama.cpp #25532`) returns `int32` IDs for all active verify rows. FlashInfer `top_k_first` radix-selects before exponentiation/normalization where the declared filter order permits; on host use Highway single-instruction multiple-data (SIMD) threshold-pruned min-heap with scalar tie, not-a-number (NaN), and negative-zero parity. `min_p` can be log-space. uzu `UnifiedSampling` reuses counter-based Philox noise through Gumbel-rejection passes; prove the acceptance mask and ties match the reference and exact fallback.
7. **Lease grammar masks.** A pinned Unified Virtual Addressing (UVA) bitmask is `[R, ceil(V/32)]` unsigned 32-bit words. Write rows under an exclusive producer lease; publish addresses after host writes are visible; read each mapped word once inside sampling; recycle after device completion. Invalid tail bits are zero. Overlap grammar construction with model forward where dependencies allow and transfer only IDs plus requested log probabilities.

### Naive (Slow/Broken) vs. Optimized (Fast/Exact)

```python
# Naive: full score transfer and host-only sequence lengths serialize the queue.
while active:
    logits = forward(input_ids, cpu_lengths).cpu()
    token, accepted = host_sample_and_verify(logits)
    input_ids, cpu_lengths = host_update(token, accepted)
```

```python
# Optimized: dependencies are submitted, not synchronously read by the host.
current = submit_first(prompt_tail, device_metadata)
for step in range(step_limit):
    following = None
    queue_output_copy(current.ids, current.requested_logprobs)
    if step + 1 < step_limit:
        # Fixup consumes accepted counts and commits only legal state on device.
        following = submit_next(current.device_handle, current.device_commit_event)
    outputs = wait_for_small_result(current)
    emit_committed(outputs)
    if outputs.stop:
        if following is not None:
            cancel_or_discard_and_drain(following)
        break
    current = following
```

## Cross-Engine Evidence

| Runtime / source | Fixture evidence (not a guarantee) |
|---|---|
| SGLang `#11210`, `#14096`, `#32219`, `#56601`; vLLM `#25266` | 10–30% throughput gains in overlap fixtures; in-graph fixups removed a roughly 0.5 ms acceptance-length device-to-host seam. |
| LiteRT-LM `faba3507`, `39889f6f`, `fd03d1c3`, `4dcc05f8` | Input chaining; iPhone 15 Pro +15–25%; browser timer change about −4 ms/token; Highway top-40 0.177 → 0.037 ms. |
| TensorFold `#2941`, `b00f466b`; llama.cpp `#33734`, `#25532`; mlx-lm `24fefe3` | Early exit −3.88% at 32K and −9.2% to −11.7% in drafted cases; TP=2 greedy +5.22% with matching token digest; static multi-output readback. |
| Strata `vhead_bitplane`; Magnitude `q2g64`; Basalt `c6fb553e` | 100.000% fixture argmax match at about half head bandwidth; coarse proposal traffic 3–7× lower in Magnitude; separate proxy variant was 3× slower on a small secondary GPU and reverted. |
| FlashInfer `#3461`, `#1641`; vLLM `#71717`; uzu `UnifiedSampling` | 2–4× GPU sampler improvement; grammar save 80–300 µs/step; ~1–1.2 streaming passes in favorable distributions with zero sort and zero global scratch bytes. |

## Anti-Patterns & Reverted Traps

- `.item()`, `.cpu()`, `.tolist()`, stop-token tests, or unrequested log probability formatting on the forward path can synchronize even when output is small. Copy requested fields asynchronously and format after submit.
- Do not blindly run ahead with two compute-heavy prefill batches (SGLang `#11856`): drain the first result before launching the second if queueing delays first-token emission.
- A ready event does not extend buffer lifetime. Fence shared-table overwrites; hold output, grammar and metadata generations until every reader finishes, including on cancellation.
- Keep graph shapes fixed by capacity and runtime length, not growing key/value tensor views. Keep native logit storage where safe, widen reductions or near-boundary checks, and avoid sending the entire vocabulary through FP32 unnecessarily (fixture upcast regression up to 35×).
- `top_p` (retain enough mass to reach a probability threshold) is not just `min_p`; changing filter order, denominator or tie rules changes distribution. Zero/signed zero, NaN and fully masked rows need a reference policy.

## Verification Contract

1. Trace at least 32 warm steps plus cold capture and mixed-length traffic. Verify enqueue-before-read, no synchronous metadata read, no full vocabulary device-to-host copies, and report idle gaps (below 15 µs is a tuning target, not a guarantee).
2. With zero, partial and full speculative acceptance, compare positions, page maps, RNG (random-number generator) counters, committed IDs, and terminal state against serial execution; force stop, cancellation, reuse and cross-stream pressure.
3. Compare unread prompt paths with full prefill, including requested prompt probabilities, draft final taps, ragged final rows, and cache readback. Require identical greedy IDs/tie choice and exact state where claimed.
4. Compare sampler masks, ranking and categorical frequencies against a 64-bit floating-point reference; cover extreme temperatures, ties, NaN, negative zero, grammar boundaries and all-masked rows. Test distribution separately from seeded reproducibility and record the fallback frequency.
