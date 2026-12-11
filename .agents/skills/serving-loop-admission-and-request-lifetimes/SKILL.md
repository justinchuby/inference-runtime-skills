---
name: serving-loop-admission-and-request-lifetimes
description: Enforce multi-resource credit admission, coalesce streaming SSE deltas after immediate first-token flush, and gate cancel-to-reclaim slot reuse on hardware completion fences.
surprise_score: 8.2
surprise_tier: 3
effectiveness_score: 8.4
effectiveness_tier: 4
---

# Serving loop, credit admission and request lifetimes

## When to Use
### Mental Model (First Principles)

Prefill reads the prompt; decode advances generation. A slot links one request to physical resources: key/value (KV) attention memory, pinned host buffers that direct memory access (DMA) can touch, and in-flight work. A browser going away frees none of those by itself. A lease is permission for an asynchronous operation to touch storage until a completion fence proves it is done.

Use this when healthy streams stall behind uploads or slow readers, host framing starves the device step thread, or canceled requests keep memory charged. Time to first token (TTFT) means arrival to first **visible** content delta at the client, not the first model step, HTTP headers, an SSE (Server-Sent Events) role announcement, or hidden reasoning. Break down the path in the [credit and lease playbook](references/credit-admission-sse-coalescing-and-slot-leases.md); see `docs/checklists/serving-api-semantics.md` for wire rules.

## Quantitative Crossovers & Equations

One atomic admission transaction requires `used[i] + need[i] <= cap[i]` for **each** of `input_bytes`, `queued_tokens`, `kv_bytes`, and `pinned_bytes`. For KV pages of 128 tokens at 128 KiB per token, 3,073 reserved tokens consume 25 pages or 400 MiB before scales. Do not book the same prefix pages twice, or count an evictable prefix hit as a reservation.

For stable admitted traffic, Little's Law gives `live_requests = admitted_rate * mean_residence`; include draining in residence. At 24 requests/s and 180 ms mean residence expect 4.32 on average; size the actual caps from burst and lease tails, not that mean.

At 3,200 output tokens/s and 200 microseconds of fixed host work per frame, one token/frame costs 0.64 CPU cores. Six tokens/frame reduces the fixed term to about 0.107 cores, before parsing, wakeups and bytes-dependent work. That is a model, not a latency or syscall guarantee; count actual writes and syscalls separately.

## Step-by-Step Optimization Recipe

### Naive (Slow/Broken) vs. Optimized (Fast/Exact)

```text
# Naive: unbounded enqueue, socket write on each step, recycle on disconnect.
queue.push(request); step_and_write_to_socket(slot); on_disconnect(free_slot)

# Optimized: ownership belongs to the scheduler; transport consumes events.
ticket = reserve_all_or_refuse(input_bytes, queued_tokens, kv_bytes, pinned_bytes)
submit_with_leases(ticket)
publish_sendable_deltas_to_bounded_ring(ticket)
stop_submit_and_publish(ticket)
retire_only_after_all_last_access_fences(ticket)
```

1. **Split by ownership and cost.** Ingress owns HTTP, tokenization, template/media work and timers. A native or IPC (interprocess communication) scheduler owns queues, accelerator submission and lease retirement. Use bounded typed messages; benchmark one actor in-process against ZeroMQ or a shared-memory ring before introducing another copy.
2. **Reject before expensive work.** `400` means invalid or unsupported request; `413` means a static size ceiling; `429` plus an honest `Retry-After` for temporary capacity/quota pressure; `503` for unready or quarantined service. Once headers are committed, use the stream error contract instead. Reserve output growth or extend credits before enqueueing more work; leave terminal/control space outside data saturation.
3. **Flush first, then coalesce.** Immediately queue the first sendable visible delta for socket flush. For later deltas, flush at the earliest of `k` ready tokens, 10 ms after the oldest sendable delta, or a terminal event. Keep valid text and structured tool/logprob ordering. A bounded outbound byte ring absorbs short stalls; a per-request timeout cancels persistently slow readers without blocking the GPU step thread.
4. **Linearize lifetime.** `queued -> admitted -> running -> draining -> reclaimed`; cancellation may enter draining early. Stop publication and new submission once. Record last-use fences for CUDA Graph execution, DMA and remote direct memory access (RDMA). Healthy completion and errors use one retirement path. Never recycle uncertain storage until the backend proves quiescence or a worker is safely isolated and torn down.
5. **Account in the owner.** Release queued-work credits as work starts or is discarded; release KV/pinned credits only after their last leases end. Log the first exhausted dimension, queue age, occupancy and cancel-to-reclaim time. Use [next-step submission](../../../skills/common/zero-bubble-async-pipeline-and-sampling/SKILL.md) and [tool-wait scheduling](../../../skills/common/multi-agent-program-scheduling-and-tool-wait-kv/SKILL.md) for adjacent device and workflow problems.

## Cross-Engine Evidence

| Runtime | Evidence and scope |
|---|---|
| TensorRT-Edge-LLM `471d34d` | FastAPI frontend with bounded admission and native C++ cancellation; `inja` is for templates, not HTTP. |
| TensorFold `bafe90a`, `23e3ee58b` | Refuses at lane-host admission before speculative reads or target work can affect healthy requests. |
| vLLM V1; SGLang | ZeroMQ frontend/core split and Rust routing layer, respectively; neither proves a language-only rewrite pays. |
| mlx-lm `f2b0c47`, `6fe0ce4`; LiteRT-LM `79da172` | Model-swap thread cleanup and Server V2; disconnect cancellation in the LiteRT-LM stream. |

## Anti-Patterns & Reverted Traps

- Never put blocking socket writes, partial text parsing, media decoding or JSON serialization on the device step thread.
- Never share a single credit pool across dissimilar resources or treat a request's cancellation flag as proof its DMA has stopped.
- Never hide client-visible burst gaps behind average TPOT (time per output token) or treat publishing a first delta to a ring as observing it on the client.
- Never retry a partially emitted response on another worker as if it were the same stream.

## Verification Contract

Apply **G19** and the [five gates](../../../skills/common/five-gate-verification-and-negative-results/SKILL.md). Replay open-loop bursts, slow readers, deadline expiry, model swaps and disconnect between GPU submit and completion. Require zero live-slot collisions and return to the known idle pool baseline after healthy drain. Quarantined bytes must stay visibly charged until proven safe. Track client p99 TTFT/ITL (inter-token latency), reject reasons, ring occupancy, peak credits and cancel-to-reclaim p99. For coalescing, sweep 1/2/4/8 tokens and retain only policies that preserve first-token flush and meet client tail targets. Use the [simulator](scripts/serving_admission_and_lease_sim.py) for explicit positive and negative controls, not production throughput predictions.
