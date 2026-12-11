---
name: router
description: Classify inference bottlenecks from traces, then select the matching engine mechanism and hardware-specific skill.
surprise_score: 1.0
surprise_tier: 1
effectiveness_score: 2.3
effectiveness_tier: 1
---

# Inference optimization router

## When to Use
### Mental Model (First Principles)

An inference runtime turns input into pieces called tokens, reads the prompt in a prefill pass, and then generates one new token at a time during decode. A large language model (LLM) stores each prompt token's attention keys and values in a key/value (KV) cache so it can reuse them later. A vision-language model (VLM) also runs a media encoder, whose hundreds of patch rows can keep matrix hardware busy even for one image. If a decoder streams 4 GB of weights per step over a 200 GB/s memory link, weight reads alone take at least 20 milliseconds. A profiler can tell whether time is going to memory traffic, saturated math hardware, empty gaps between launches, or page faults.

Start with the [novice primer](references/genai-perf-primer-for-novices.md), then run the **First 20 Minutes** triage before touching any kernel:
- **No runnable engine or no golden parity witness:** follow [the runtime subsystem build order](references/runtime-subsystem-map-and-build-order.md), establish layer-by-layer parity via [new-model-bring-up-and-golden-parity](../../../skills/common/new-model-bring-up-and-golden-parity/SKILL.md) and [the bring-up checklist](../../../docs/checklists/new-model-bring-up.md), and size memory/bandwidth envelopes with [the capacity and roofline worksheet](references/capacity-and-roofline-feasibility-worksheet.md).
- **Runnable engine with verified parity:** capture a cold interval-union trace, normalize counters (marking missing hardware counters `unverified` rather than guessing bandwidth saturation), check [the architecture-to-engine atlas](references/model-architecture-to-engine-atlas.md), [kernel engineering 101](references/kernel-engineering-101.md), and [end-to-end worked recipes](../../../docs/checklists/end-to-end-worked-recipes.md), then pick **1 Common + 1 Platform** skill.

When a ported optimization underperforms or timings look noisy, audit [hardware caching and alignment](../../../docs/checklists/hardware-caching-and-alignment.md), [profiling and timing pitfalls](../../../docs/checklists/profiling-and-timing-pitfalls.md), [modern attention and sparse indexers](../../../docs/checklists/modern-attentions-and-sparse-indexers.md), [serving API semantics](../../../docs/checklists/serving-api-semantics.md), [untrusted loader hardening](../../../docs/checklists/untrusted-model-and-loader-hardening.md), [sustained edge performance](../../../docs/checklists/sustained-edge-performance.md), and [RISC-V RVV and IME](../../../docs/checklists/riscv-rvv-and-ime-checklist.md).
Use [the composite playbook](references/beyond-sota-composites.md) when multiple independently measured bottlenecks interact.
The integrated collection has **36 skills: 1 Router + 23 Common + 12 Platform**.

## Quantitative Crossovers & Equations

Arithmetic intensity `I = F / B` counts floating-point operations `F` per byte `B` moved through the limiting level of memory.
The roofline ridge `I_r = P / W` divides peak compute `P` (operations/s) by bandwidth `W` (bytes/s).
Example: 20 trillion operations/s and 200 GB/s imply `I_r = 100` operations/byte; a kernel at 4 operations/byte is bandwidth-limited on that roofline.
The stronger bound is `time >= max(F/P, B/W)`, not the sum if work and transfers overlap.

Device busy time is the union length of execution intervals, not their sum.
For `[0,6]` and `[4,8]` microseconds on two streams in a 10-microsecond step, busy time is 8 microseconds and the bubble fraction is 20%.
Investigate host submission or synchronization when gaps consistently exceed about 10% of wall time; do not infer overlap from separate averages.
If bandwidth is 80% of sustainable peak, a fixed-byte rewrite can save at most 20% of that kernel's elapsed time under this bound.
Example: a kernel occupying half the step can save at most 10% of total latency without moving fewer bytes.

| Observation | First intervention |
|---|---|
| `M = 1` token row and streaming weights | Vector dot, packed weights, one-copy kernel ladder |
| `M = 2–24` and low compute-unit occupancy | Narrow matrix tiles; sweep medium shapes and reduction splitting |
| Efficient arithmetic, memory near capacity | Budget per tenant, layer, cache, expert and media lease |
| 5–10 microsecond gaps around small launches | Queue next work early, then fuse or capture dependency-safe graphs |
| Peak memory during loading exceeds steady state | Instrument repack high water and classify unified memory |
| Long prompt with page faults or tool waits | Model residency, offload and tail-latency fairness before kernel tuning |
| Dense image/audio encoder plus random per-layer embeddings | Separate compute placement from lookup placement |

## Step-by-Step Optimization Recipe

### Naive (Slow/Broken) vs. Optimized (Fast/Exact)

```text
# Naive: one data point, one hardware label.
choose_kernel(marketing_name, warm_single_layer_average)

# Optimized: preserve the numerical contract before selecting a candidate.
working_set = classify_bytes_and_lifetimes(model, request_trace)
phase = dominant_interval_and_resource(working_set, device_counters)
capability = probe(vendor, driver, instruction_support, coherency, memory_budget)
candidates = select_by(phase, capability, shapes, format, accuracy_contract)
choose_only_after_cold_serving_and_correctness_gates(candidates)
```

Default to the first matching issue, then check dependent stages for shifted bottlenecks.
Group-query attention (GQA) shares key/value heads; multi-head latent attention (MLA) stores a compressed joint representation.
Sliding-window attention (SWA) reads only a local range; mixture of experts (MoE) picks a subset of feed-forward blocks per token.
Low-Rank Adaptation (LoRA) attaches small weight updates; unified memory architecture (UMA) shares physical memory but not necessarily memory mappings.

### Common skills (23)

- [m-regime-matmul-and-quant-ladders](../../../skills/common/m-regime-matmul-and-quant-ladders/SKILL.md) — projection shape and precision dispatch.
- [adaptive-speculative-decoding](../../../skills/common/adaptive-speculative-decoding/SKILL.md) — draft, verify, block diffusion and bypass cost.
- [hybrid-recurrent-and-sparse-attention](../../../skills/common/hybrid-recurrent-and-sparse-attention/SKILL.md) — bounded recurrent state and ancestor-only verification.
- [radix-kv-prefix-and-swa-caching](../../../skills/common/radix-kv-prefix-and-swa-caching/SKILL.md) — prefix trees, bounded windows and reuse.
- [memory-arbitration-elastic-kv-and-expert-tiering](../../../skills/common/memory-arbitration-elastic-kv-and-expert-tiering/SKILL.md) — capacity budgets and exchange.
- [kv-quantization-and-tail-accuracy](../../../skills/common/kv-quantization-and-tail-accuracy/SKILL.md) — KV bytes and long-context quality.
- [attention-kernel-scheduling-and-split-kv](../../../skills/common/attention-kernel-scheduling-and-split-kv/SKILL.md) — tile dispatch, index selection and partial merge.
- [zero-bubble-async-pipeline-and-sampling](../../../skills/common/zero-bubble-async-pipeline-and-sampling/SKILL.md) — hide control work and sampling.
- [moe-routing-and-out-of-core-streaming](../../../skills/common/moe-routing-and-out-of-core-streaming/SKILL.md) — expert bins, deduplication and storage.
- [liveness-safe-graph-fusion-and-arenas](../../../skills/common/liveness-safe-graph-fusion-and-arenas/SKILL.md) — lifetimes and planned allocation.
- [determinism-batch-invariance-and-autotuning](../../../skills/common/determinism-batch-invariance-and-autotuning/SKILL.md) — repeatability and register decoding.
- [five-gate-verification-and-negative-results](../../../skills/common/five-gate-verification-and-negative-results/SKILL.md) — quality, performance and failure history (`G1..G21`).
- [multi-agent-program-scheduling-and-tool-wait-kv](../../../skills/common/multi-agent-program-scheduling-and-tool-wait-kv/SKILL.md) — goodput while requests wait for tools.
- [multi-model-residency-lora-and-sleep-wake](../../../skills/common/multi-model-residency-lora-and-sleep-wake/SKILL.md) — adapter, test-time adaptation and model lifecycle.
- [multimodal-vision-audio-and-ple-disaggregation](../../../skills/common/multimodal-vision-audio-and-ple-disaggregation/SKILL.md) — encoders, per-layer embedding lookups and generative heads.
- [new-model-bring-up-and-golden-parity](../../../skills/common/new-model-bring-up-and-golden-parity/SKILL.md) — strict weight mapping, layer bisection and golden parity (`G16`).
- [tokenizer-template-and-streaming-text-io](../../../skills/common/tokenizer-template-and-streaming-text-io/SKILL.md) — pretokenizer identity, UTF-8/stop frontiers and template parity (`G15`).
- [positional-encoding-and-numerical-stability](../../../skills/common/positional-encoding-and-numerical-stability/SKILL.md) — rotary layouts, high-precision phase reduction and finite guards (`G17`).
- [offline-quantization-and-calibration](../../../skills/common/offline-quantization-and-calibration/SKILL.md) — activation Hessians, rare-expert quotas and Pareto bit budgets (`G18`).
- [serving-loop-admission-and-request-lifetimes](../../../skills/common/serving-loop-admission-and-request-lifetimes/SKILL.md) — credit admission, stream coalescing and fence-gated slot drain (`G19`).
- [cluster-pd-and-epd-disaggregation](../../../skills/common/cluster-pd-and-epd-disaggregation/SKILL.md) — priced prefill/decode splits, shard remapping and orphan leases (`G21`).
- [constrained-decoding-and-logit-processors](../../../skills/common/constrained-decoding-and-logit-processors/SKILL.md) — left-factored grammars, partial-UTF-8 masks and draft-ancestry penalties.
- [embedding-rerank-and-pooling-serving](../../../skills/common/embedding-rerank-and-pooling-serving/SKILL.md) — pooling contracts, bidirectional masks, Matryoshka renormalization and zero-KV prefill.

### Platform skills (12 across seven tracks)

| Track | Skill names |
|---|---|
| NVIDIA CUDA | `blackwell-sm100-vs-sm120-kernels`, `cuda-graphs-pdl-and-virtual-kv`, `sub-20us-pcie-roce-and-nvswitch-collectives` |
| Apple Metal | `metal-simdgroup-nax-and-quant-kernels`, `unified-memory-residency-and-command-encoders` |
| AMD ROCm | `rdna-cdna-wmma-and-vgpr-discipline` |
| Vulkan, Intel and WebGPU | `intel-xe2-sycl-and-webgpu-streaming`, `vulkan-coopmat-command-batching-and-tp` |
| Mobile neural processing and Arm | `arm-kleidiai-sme-sve-and-big-little-scheduling`, `heterogeneous-npu-disaggregation-and-zero-copy` |
| Host operating system and storage | `tiered-nvme-uma-and-os-vm-streaming` |
| x86 CPU | `x86-avx512-amx-numa-and-hybrid-moe` |

## Cross-Engine Evidence

TensorFold #1741 is a concrete routing failure: a 2.6x warm-tile win became a 6.7% multi-stream loss with cold weights.
llama.cpp and MLX independently demonstrate shape-specific dispatch; ExecuTorch and LiteRT-LM demonstrate static arenas and explicit buffer ownership.
Strata measured 2.5x for eight-bit floating-point KV on one CUDA path while finding regressions on AMD and Apple.
Treat each result as provenance for a falsifiable starting hypothesis, not a feature claim for the target runtime.

## Anti-Patterns & Reverted Traps

- Never add overlapping stream durations to estimate device utilization.
- Never identify matrix instructions by product branding alone; NVIDIA Blackwell data-center and consumer targets expose different instructions.
- Never apply Apple's zero-copy memory mapping rule to every integrated GPU.
- Never profile a live full-model shared-memory service with a forced multi-pass capture; use an isolated layer fixture.
- Never infer accuracy from mean cosine, or predict service speed from one warm shape.

## Verification Contract

Record prompt/decode/media shapes, model revision, clock settings, driver, memory budget and the pre-change trace.
Sweep both sides of each measured crossover with cold and warm working sets.
Apply the [five gates](../../../skills/common/five-gate-verification-and-negative-results/SKILL.md), including `G9..G21` across tenant isolation, multimodal coordinate fidelity, text I/O, Day-0 parity, rotary precision, Pareto calibration, serving slot leases, untrusted containers, and disaggregated state handoffs.
If multiple stages changed, compare each stage and complete request separately; report only observed gains.
