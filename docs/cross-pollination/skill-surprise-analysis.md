# What surprised an inference-runtime engineer?

**36 skills, 1.0–9.8/10.** Mean **7.89**, median **8.15**, population SD **1.63**. Platform averaged **8.92** vs **7.65** for Common (`n=23`) and **1.0** for the single Router. 10 of 12 Platform skills and 7 of 23 Common skills land in Tier 4 (`17` total). Common gets its highest scores from precision/RoPE phase drift, KV quantization, tokenizer/text-I/O traps, cluster `P/D` wire pricing, day-0 bring-up parity, offline calibration, and lifecycle/scheduling inversions rather than from hidden ISA behavior.

![36-Skill Surprise Distribution](../diagrams/skill-surprise-distribution.svg)

> **Canonical machine-readable dataset:** [`skills/surprise_scores.json`](../../skills/surprise_scores.json) (also persisted in every `SKILL.md` frontmatter via `surprise_score`, `surprise_tier`, `effectiveness_score`, and `effectiveness_tier`). Companion effectiveness & 2×2 quadrant audit: [`skill-effectiveness-and-quadrant-analysis.md`](skill-effectiveness-and-quadrant-analysis.md).

## Scope, calibration, and evidence

Audits all 36 tracked `SKILL.md` files on `main`: `1` Router, `23` Common, and `12` Platform across `7` hardware tracks (`cuda-nvidia`, `apple-silicon-metal`, `amd-rocm-hip`, `vulkan-intel-xpu-webgpu`, `mobile-npu-arm-cpu`, `host-os-storage-io`, and `x86-cpu`), alongside the [Wave 3 14-runtime synthesis](wave3-14-runtime-synthesis.md), [Wave 4 multi-agent & multi-model synthesis](multi-agent-and-multi-model-serving.md), [Wave 5 x86-64 CPU, MoE & multimodal synthesis](x86-cpu-moe-and-multimodal-synthesis.md), [Wave 6 Apple Silicon / Metal / MLX synthesis](mlx-metal-moe-and-multimodal-synthesis.md), and the [Wave 9 Missing-Guides Roadmap](missing-guides-roadmap.md).

The 14 engine/family labels are TensorRT-Edge-LLM, TensorFold, llama.cpp, mlx-lm, MLX, LiteRT-LM, SGLang, vLLM, FlashInfer, ExecuTorch, uzu, Basalt, Strata/RustingStrata (one family), and Magnitude. This is an audit of the skill corpus, not fourteen independent reproductions.

**Comparator:** a seasoned inference systems engineer implementing a runtime from scratch. Expected labels cover standard patterns (even when useful); surprising labels require a genuine reversal, non-obvious mechanism, or hidden correctness failure. Each distinct documented mechanism is labeled below; repeated explanations, sample code, threshold variants, and validation of the same mechanism are not counted as separate inventions. A wrapper is not credited for every surprise in the skills it routes to or validates.

**Score:** S1 conventional-wisdom reversal (35%), S2 undocumented silicon/compiler/OS (25%), S3 algorithmic non-obviousness (20%), S4 silent-trap severity (20%). Per axis, 0–2 means routine/absent, 3–5 a workload caveat, 6–8 a substantial non-obvious mechanism or consequence, and 9–10 a sharp, documented reversal, highly specific hidden mechanism, major rewrite, or catastrophic failure as appropriate. Composite rounded half-up to a tenth, then tiered; equal scores are ordered by skill ID. The scale is anchored by the mostly organizational Router and by the strongest platform skill, not rescaled to force equal tier sizes.

**Evidence:** `SKILL.md` cross-engine tables, named source/commit anchors and reverted-trap sections are corpus evidence. A local source/diff check corroborates a mechanism only where explicitly noted; no hardware runs or performance claims were independently reproduced. Thresholds, approximation tolerances, speedups and inferred causes are workload/device-specific, not prescribing defaults (hence `calibrate:` markers for hardware-dependent crossovers). Wave 4's offload/cascade estimates are decision models with byte scope, transfer direction and launch overhead assumptions; the exact-heal and combined residency designs are composite architectures paired with falsifiable acceptance gates (`G9–G11`).

## What was expected vs. surprising

**Expected baseline:** roofline-first dispatch, GQA KV reuse and packing, chunked prefill, radix/LRU/CoW, async I/O and stable graph addresses, cold-vs-warm benchmarking, fixed reduction order, workload-aware accuracy, and specializing kernels per actual device rather than marketing family. These are engineering prerequisites, not discoveries.

**Surprising:** standard improvements reverse sign once they interact with another layer: kernel time changes the draft controller, fair scheduling expands the paused-KV working set, algebraic precision changes distributed routing, and a valid-looking PTX wait or wired allocation becomes wrong at the compiler or OS boundary. Strong Common skills change the algorithm (integer PV, reverse-K MLA, value-density memory arbitration); Platform skills more often explain an otherwise invisible device/driver failure.

## Full ranking

| Tier | Composite range | Count |
|---|---:|---:|
| 1 · Foundational / Expected | 0.0–4.4 | 2 |
| 2 · Nuanced Crossovers | 4.5–6.4 | 3 |
| 3 · Counterintuitive Traps | 6.5–8.2 | 14 |
| 4 · Paradigm-Shifting / Folklore-Breaking | 8.3–10.0 | 17 |

| Rank | Skill | Layer | Score | Tier | S1 | S2 | S3 | S4 | Flagship |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| 1 | [metal-simdgroup-nax-and-quant-kernels](#metal-simdgroup-nax-and-quant-kernels) | Platform | **9.8** | 4 | 9.8 | 10.0 | 9.5 | 9.7 | Hidden AIR INT8 + 64B rule |
| 2 | [cuda-graphs-pdl-and-virtual-kv](#cuda-graphs-pdl-and-virtual-kv) | Platform | **9.6** | 4 | 10.0 | 10.0 | 7.8 | 10.0 | Read hoisted above PDL wait |
| 3 | [sub-20us-pcie-roce-and-nvswitch-collectives](#sub-20us-pcie-roce-and-nvswitch-collectives) | Platform | **9.4** | 4 | 9.7 | 9.2 | 8.7 | 9.9 | Negative zero can deadlock |
| 4 | [unified-memory-residency-and-command-encoders](#unified-memory-residency-and-command-encoders) | Platform | **9.2** | 4 | 10.0 | 9.8 | 6.3 | 9.8 | 56.3x from residency sharding |
| 5 | [blackwell-sm100-vs-sm120-kernels](#blackwell-sm100-vs-sm120-kernels) | Platform | **9.1** | 4 | 9.3 | 10.0 | 7.5 | 9.3 | Blackwell splits at TMEM |
| 6 | [kv-quantization-and-tail-accuracy](#kv-quantization-and-tail-accuracy) | Common | **9.0** | 4 | 9.6 | 8.1 | 9.6 | 8.6 | FP8 reverses by GPU |
| 7 | [tiered-nvme-uma-and-os-vm-streaming](#tiered-nvme-uma-and-os-vm-streaming) | Platform | **8.9** | 4 | 9.5 | 9.3 | 6.8 | 9.3 | Live VRAM budget beats startup |
| 8 | [positional-encoding-and-numerical-stability](#positional-encoding-and-numerical-stability) | Common | **8.9** | 4 | 9.4 | 8.4 | 8.6 | 9.0 | BF16 RoPE loses whole radians |
| 9 | [rdna-cdna-wmma-and-vgpr-discipline](#rdna-cdna-wmma-and-vgpr-discipline) | Platform | **8.9** | 4 | 9.3 | 9.1 | 7.5 | 9.1 | Exact INT8, drifting BF16 |
| 10 | [heterogeneous-npu-disaggregation-and-zero-copy](#heterogeneous-npu-disaggregation-and-zero-copy) | Platform | **8.8** | 4 | 9.4 | 9.0 | 6.8 | 9.4 | COW restores prime dimensions |
| 11 | [x86-avx512-amx-numa-and-hybrid-moe](#x86-avx512-amx-numa-and-hybrid-moe) | Platform | **8.8** | 4 | 9.1 | 8.5 | 8.3 | 9.0 | Cold experts stay near RAM |
| 12 | [vulkan-coopmat-command-batching-and-tp](#vulkan-coopmat-command-batching-and-tp) | Platform | **8.7** | 4 | 9.2 | 9.2 | 6.4 | 9.4 | Waste shared memory to go faster |
| 13 | [tokenizer-template-and-streaming-text-io](#tokenizer-template-and-streaming-text-io) | Common | **8.6** | 4 | 9.2 | 7.6 | 8.2 | 9.2 | 69 pre-tokenizers + O(N^2) stops |
| 14 | [liveness-safe-graph-fusion-and-arenas](#liveness-safe-graph-fusion-and-arenas) | Common | **8.5** | 4 | 9.3 | 7.6 | 7.5 | 9.3 | madvise reverts patch |
| 15 | [cluster-pd-and-epd-disaggregation](#cluster-pd-and-epd-disaggregation) | Common | **8.5** | 4 | 9.2 | 7.8 | 8.2 | 8.6 | 512 MiB KV wire vs 114× MLA |
| 16 | [new-model-bring-up-and-golden-parity](#new-model-bring-up-and-golden-parity) | Common | **8.4** | 4 | 9.0 | 7.0 | 8.0 | 9.5 | Shape-erased goldens lie |
| 17 | [offline-quantization-and-calibration](#offline-quantization-and-calibration) | Common | **8.3** | 4 | 8.8 | 7.2 | 8.4 | 8.7 | English-only amax clips CJK/JSON |
| 18 | [serving-loop-admission-and-request-lifetimes](#serving-loop-admission-and-request-lifetimes) | Common | **8.2** | 3 | 8.6 | 7.6 | 7.8 | 8.7 | Cancel without fence corrupts DMA |
| 19 | [memory-arbitration-elastic-kv-and-expert-tiering](#memory-arbitration-elastic-kv-and-expert-tiering) | Common | **8.1** | 3 | 8.6 | 6.5 | 9.4 | 8.0 | All layers share a VMM page |
| 20 | [arm-kleidiai-sme-sve-and-big-little-scheduling](#arm-kleidiai-sme-sve-and-big-little-scheduling) | Platform | **8.1** | 3 | 8.4 | 8.2 | 8.6 | 7.1 | More SME threads, less speed |
| 21 | [constrained-decoding-and-logit-processors](#constrained-decoding-and-logit-processors) | Common | **8.1** | 3 | 8.6 | 6.8 | 8.2 | 8.8 | Sibling drafts poison penalties |
| 22 | [multi-model-residency-lora-and-sleep-wake](#multi-model-residency-lora-and-sleep-wake) | Common | **8.1** | 3 | 8.3 | 6.0 | 9.3 | 9.0 | Bridge once; heal exact KV |
| 23 | [multi-agent-program-scheduling-and-tool-wait-kv](#multi-agent-program-scheduling-and-tool-wait-kv) | Common | **8.0** | 3 | 9.5 | 3.9 | 9.1 | 9.4 | Fairness can collapse goodput |
| 24 | [multimodal-vision-audio-and-ple-disaggregation](#multimodal-vision-audio-and-ple-disaggregation) | Common | **7.9** | 3 | 8.4 | 6.2 | 8.5 | 8.6 | Pre-RoPE prune + bimodal ViT |
| 25 | [moe-routing-and-out-of-core-streaming](#moe-routing-and-out-of-core-streaming) | Common | **7.8** | 3 | 8.7 | 5.6 | 7.6 | 9.1 | One ULP splits TP ranks |
| 26 | [hybrid-recurrent-and-sparse-attention](#hybrid-recurrent-and-sparse-attention) | Common | **7.8** | 3 | 8.7 | 4.1 | 9.5 | 9.0 | Sparse softmax hurts retrieval |
| 27 | [intel-xe2-sycl-and-webgpu-streaming](#intel-xe2-sycl-and-webgpu-streaming) | Platform | **7.8** | 3 | 8.0 | 8.5 | 7.0 | 7.2 | Grid order rescues KV reuse |
| 28 | [adaptive-speculative-decoding](#adaptive-speculative-decoding) | Common | **7.7** | 3 | 9.5 | 3.5 | 8.7 | 8.7 | Faster verify, slower decode |
| 29 | [attention-kernel-scheduling-and-split-kv](#attention-kernel-scheduling-and-split-kv) | Common | **7.7** | 3 | 8.3 | 5.0 | 9.7 | 8.1 | Reverse K, zero V loads |
| 30 | [embedding-rerank-and-pooling-serving](#embedding-rerank-and-pooling-serving) | Common | **7.6** | 3 | 8.2 | 6.2 | 7.4 | 8.5 | Crop-then-renorm + 0-KV prefill |
| 31 | [determinism-batch-invariance-and-autotuning](#determinism-batch-invariance-and-autotuning) | Common | **6.9** | 3 | 7.1 | 4.5 | 7.9 | 8.3 | One kernel, exact Split-K |
| 32 | [radix-kv-prefix-and-swa-caching](#radix-kv-prefix-and-swa-caching) | Common | **6.2** | 2 | 7.3 | 2.5 | 7.6 | 7.4 | Replay answer after `<think>` |
| 33 | [zero-bubble-async-pipeline-and-sampling](#zero-bubble-async-pipeline-and-sampling) | Common | **5.9** | 2 | 6.3 | 4.0 | 6.2 | 7.3 | Skip final-block prompt work |
| 34 | [m-regime-matmul-and-quant-ladders](#m-regime-matmul-and-quant-ladders) | Common | **5.7** | 2 | 6.3 | 3.6 | 6.4 | 6.5 | W4A4 loses at small M |
| 35 | [five-gate-verification-and-negative-results](#five-gate-verification-and-negative-results) | Common | **4.0** | 1 | 3.5 | 2.5 | 3.8 | 6.8 | Cosine misses scale drift |
| 36 | [router](#router) | Router | **1.0** | 1 | 1.5 | 0.5 | 0.5 | 1.3 | UMA label hides four paths |

## Top 15 counterintuitive findings

Findings are ordered by the size of the conceptual reversal and its deployment risk, not by their parent skill's weighted rank.

1. **A correct-looking PDL wait can still read stale activations.** A compiler-scheduled load from a supposedly read-only input can precede `ACQBULK`; a separate SM100 macro omission can emit no wait at all. Inspect final SASS and trace loads to their pointer origins, not just PTX. Basalt's corpus audit names `check_pdl_order.py` and `8973f6cc`.
2. **Wiring more memory can turn one decode step into a page storm.** A single large Metal residency set reportedly fell to 0.39 tok/s where sharded sets reached 21.96 tok/s. Excluding already-backed user mappings matters too. The local mlx diffs corroborate [sharding](https://github.com/ml-explore/mlx/pull/4211) and [mapping exclusion](https://github.com/ml-explore/mlx/pull/4883), not the measured factor.
3. **Apple AIR exposes integer matrix hardware not surfaced in public MSL.** The uzu forensics identify direct integer NAX AIR linkage and streaming hints with a 64-byte per-simdgroup coalescing condition. A separate [llama.cpp Metal change](https://github.com/ggml-org/llama.cpp/pull/33533) makes a small FP8 table viable on the prefill path. Neither result implies a fast FP8 KV inner loop on every Metal target.
4. **Discarding private mapped pages can undo in-memory NPU shape specialization.** Reclaiming original weights can restore on-disk prime shape sentinels. [LiteRT-LM df33afed](https://github.com/google-ai-edge/LiteRT-LM/commit/df33afed) disables that reclaim path for magic-number models; the guard is about dirty pages, not only the patched bytes.
5. **More numerical precision can split MoE tensor-parallel ranks.** Preserving the local operand in FP32 while rounding peer values through wire precision breaks rank equivalence. [llama.cpp symmetric wire rounding](https://github.com/ggml-org/llama.cpp/pull/22299) is source-confirmed; the corpus also documents a distinct negative-zero arrival sentinel hazard that can hang collectives.
6. **Same Blackwell name, incompatible kernel architecture.** The corpus distinguishes SM100/110 TMEM and tcgen05 from SM120/121 register-file MMA. The same playbook also records TMA row-width, GeForce accumulator-rate, and ARM64 compiler allocation surprises; don't infer any of these from the product family name.
7. **FP8 KV can lose precisely where the cache ought to save bandwidth.** The Strata corpus reports CUDA 2.5x versus RDNA4 −17% and M5 Max −12% on the selected paths. The operative comparison is bytes avoided versus unpack cost, not the format name.
8. **Value dequantization can move into the exponent for integer PV.** uzu's quantized attention uses a base-2 scale offset to encode scaled **numerator** weights for unsigned matrix ops. Keep the denominator from ordinary QK weights; naïvely shifting the normalized logits changes attention.
9. **A faster verifier can slow an adaptive decoder.** The TensorFold corpus records a 5.9% kernel win, a drop from 3.08 to 2.98 tokens per round, and a 3.2% two-stream throughput loss. In a separate out-of-core regime, wider trees can amplify expert misses independently of verify time.
10. **Fair interleaving can collapse goodput.** Wave 4's Laws 1–3 explain why more concurrent paused KV sets can move utilization above stability, and why host write-through can be a prerequisite to program fairness. The reported 14x collapse and 7x LPM p99 are workload/corpus claims, not constants.
11. **Process MLA K backward to load no separate V tile.** When V is a view of the latent part of K, the last K tile is already the data needed by PV. The local llama.cpp `fattn-mma-f16.cuh` reuse branch corroborates the alias; it doesn't apply to unrelated K and V buffers.
12. **Sparse virtual KV can still waste a page per layer.** Basalt's `PooledKv::add_cells` groups 16-byte positions across layers into a shared 2 MiB granule; it is the physical layout that avoids per-layer minimum backing and allows zero idle slot backing.
13. **Approximate cross-model state can be a latency bridge, not the new truth.** Strata's corpus anchor projects inverse-RoPE KV and recurrent state before replaying a small target tail. Wave 4 proposes exact background healing and a second-hop prohibition; those are safeguards to validate, not an already-measured serving result.
14. **Reserving useless shared memory can make Vulkan attention faster.** Dummy LDS limits workgroups per WGP on the cited RDNA path, trading occupancy for fewer cache/register conflicts. The related Adreno spill cliff and RADV/LLPC codegen workarounds make across-driver defaults unsafe.
15. **More ARM threads can make SME slower.** Physical shared matrix units, not logical CPUs, set the useful worker count. Use per-kernel worker pools; the same CPU can still benefit from more workers for ordinary SIMD operations.

## The foundational end of the ranking

At **1.0**, `router` is an index and bottleneck triage workflow; its best surprises belong in the destination skills. At **4.0**, the five-gate contract adds practical guards for scale drift and machine-code ordering to a standard benchmarking pipeline. The next three—matmul dispatch (**5.7**), async/sampling (**5.9**), and radix/SWA caching (**6.2**)—are mostly familiar designs, with localized exceptions: a low-bit precision cliff, final-layer prefill elision, and positional repair after reasoning is removed.

## Technique-by-technique ledger

### metal-simdgroup-nax-and-quant-kernels

**9.8/10 · Tier 4 · Platform / apple-silicon-metal** — Multiple independent reversals, hidden execution paths and a major algorithmic register rewrite justify the top anchor; the private ABI and benchmark figures remain device/compiler specific. Source: [SKILL.md](../../skills/platforms/apple-silicon-metal/metal-simdgroup-nax-and-quant-kernels/SKILL.md).

- **[Expected Baseline]** Dispatch by generation, dtype and M; route GEMV, narrow streaming MMA, larger Split-K GEMM and narrow-expert tiles separately.
- **[Expected Baseline]** Share KV across GQA heads, partition FlashDecode when underfilled, and audit spill/resource limits before launch.
- **[Surprising / Counterintuitive]** Direct AIR exposes integer NAX modes omitted by public MSL (plus MLX `#4831` public MPP INT8 `qmm_int_nax` at `M>=32`); `Apple9+` `BypassL1L2=3` loads require `>=64 B` sector coalescing and `>=320 KiB` in-flight.
- **[Surprising / Counterintuitive]** A 512-byte threadgroup FP8 lookup (`8fe6fb6`, `+30.8%` M2 Ultra / `+5.2%` M5 Max) accelerates native Metal FP8 prefill after `#33533` removed the `75.6×` CPU fallback cliff (`290 -> 2` splits).
- **[Surprising / Counterintuitive]** More unroll on newer dynamic-cache chips can crash older fixed-register launch shapes; multi-simdgroup scratch alias needs full-threadgroup barriers on both transitions.
- **[Surprising / Counterintuitive]** A finite inverse and reordered recurrence lower GDN register pressure; coupling MoE sort strictly to grouped GEMM eliminates the `[64, 4E)` dead zone.
- **[Surprising / Counterintuitive]** GPU+ANE decode splitting loses to GPU-only when synchronization and numeric drift dominate; isolated encoder delegation is a different regime.

**Flagship evidence:** uzu forensics documents AIR mangling and `>=64 B` `BypassL1L2=3` rules; llama.cpp `#33533` (`75.6×` CPU fallback elimination) + `8fe6fb6` (`+30.8%` M2 Ultra isolated 512 B LUT) and mlx `#4831`/`#5074` confirm Metal FP8, MPP INT8 NAX, and GDN kernels.

### cuda-graphs-pdl-and-virtual-kv

**9.6/10 · Tier 4 · Platform / cuda-nvidia** — A near-ceiling reversal, compiler and silent corruption judgment; graph diagnostics/taint are sharp but the mathematical novelty is lower than Metal's. Source: [SKILL.md](../../skills/platforms/cuda-nvidia/cuda-graphs-pdl-and-virtual-kv/SKILL.md).

- **[Expected Baseline]** Eager-warm kernels before capture, key by stable shape/pointer/rank, update graph inputs via device metadata, and share scratch when lifetimes permit.
- **[Expected Baseline]** Reserve stable virtual KV addresses then add physical pages; use async pools for transient scratch and an existing slab for tiny metadata.
- **[Surprising / Counterintuitive]** A valid-looking source/PTX PDL wait can be bypassed by compiler scheduling/cache loads from a restrict-qualified input; audit final SASS and trace pointer provenance.
- **[Surprising / Counterintuitive]** A Blackwell build can compile its CUTLASS dependent-grid wait to zero instructions if the SM100 macro isn't enabled.
- **[Surprising / Counterintuitive]** Breaking a large graph into roughly 512-node chunks with a dummy root can be faster than a monolith; small metadata buffers can lose to generic async allocation.
- **[Surprising / Counterintuitive]** A graph launch hides the faulting node; a debug node latch translates an opaque replay failure to a graph location.

**Flagship evidence:** Corpus Basalt audit 8973f6cc (check_pdl_order.py, ACQBULK parameter-bank taint), TensorFold #3652 and FlashInfer #2716/#2780. Source-level wait existence is not proof of machine-code ordering.

### sub-20us-pcie-roce-and-nvswitch-collectives

**9.4/10 · Tier 4 · Platform / cuda-nvidia** — Two distinct correctness traps can hang ranks; the proposed transport knees, negative-zero handling and FTZ behavior must be interpreted per implementation. Source: [SKILL.md](../../skills/platforms/cuda-nvidia/sub-20us-pcie-roce-and-nvswitch-collectives/SKILL.md).

- **[Expected Baseline]** Choose transport by payload, P2P/NUMA topology and available fabric; use one-shot small collectives and RS+AG for larger payloads.
- **[Expected Baseline]** Pipeline host staging with copy engines, fuse networking into ready GEMM tiles, and reduce communication by doing local sums and shard-local argmax first.
- **[Surprising / Counterintuitive]** A floating comparison of negative zero cannot distinguish arrival sentinels from valid zero; preserve bit identity and canonicalize payloads across the FTZ path.
- **[Surprising / Counterintuitive]** Cast local and remote operands through the same wire dtype and reduce in fixed rank order: preserving extra local precision can create rank divergence.
- **[Surprising / Counterintuitive]** Use cache-line-aligned payload+epoch instead of a separate flag and zeroing pass; pinned DMA rings can win when baseline P2P is unexpectedly unavailable.
- **[Surprising / Counterintuitive]** Switch to row Reduce-Scatter before MoE prefill, so router/shared computations consume only their logical rows.

**Flagship evidence:** Corpus vLLM/SGLang Lamport sentinel and FlashInfer #1749; local llama.cpp f3c3e0e9a demonstrates symmetric local wire rounding. TensorFold #2279/#3125 are corpus P2P anchors.

### unified-memory-residency-and-command-encoders

**9.2/10 · Tier 4 · Platform / apple-silicon-metal** — An extreme, source-corroborated reversal plus OS/driver detail, rather than a fundamentally novel encoder algorithm. Source: [SKILL.md](../../skills/platforms/apple-silicon-metal/unified-memory-residency-and-command-encoders/SKILL.md).

- **[Expected Baseline]** Reuse command resources, bound in-flight descriptors, track precise hazards, and synchronize queues before teardown.
- **[Expected Baseline]** Pre-register pinned RDMA buffers, choose topology-aware transport and symmetric wire numerics, and prefer sparse backing for unused KV.
- **[Surprising / Counterintuitive]** Breaking up one residency set rescued a 56.3x reported cliff; include only dynamic buffers, not already-backed mmap weights.
- **[Surprising / Counterintuitive]** XNU may unwire idle allocations, so explicit renewal can prevent turn-boundary faults; a blocking completion wait may demote the host from performance cores.
- **[Surprising / Counterintuitive]** Use exact byte-range hazard tracking and bounded topological lookahead to keep an untracked encoder open; sparse placement and native archive compression improve other startup/residency costs.
- **[Surprising / Counterintuitive]** Resource-descriptor caps force command-buffer splits even when the compute graph is valid; TB5 UC RDMA with QoS-pinned pollers changes the small-message latency regime.

**Flagship evidence:** Local mlx 09ebe730b (PR #4211) introduces residency sharding and 1b3744cfb (PR #4883) excludes user buffers. LiteRT-LM 39889f6f confirms nonblocking sampled-token wait; the XNU causation and numeric cliffs are reported by the corpus.

### blackwell-sm100-vs-sm120-kernels

**9.1/10 · Tier 4 · Platform / cuda-nvidia** — Exceptional architectural and compiler specificity; the diagnostic rules hold more strongly than numerical TMA or FP16 crossovers across all SKUs. Source: [SKILL.md](../../skills/platforms/cuda-nvidia/blackwell-sm100-vs-sm120-kernels/SKILL.md).

- **[Expected Baseline]** Dispatch on actual SM features, compile architecture-specific targets, pipeline data movement and MMA, and validate final ISA and spills.
- **[Expected Baseline]** Align repacked payload/scale planes, reuse tile data, and scope fast-math to tested operations rather than global state math.
- **[Surprising / Counterintuitive]** SM100/110 exposes TMEM/tcgen05, whereas SM120/121 has zero TMEM and a different warp-synchronous MMA path; Thor also changes cluster capability.
- **[Surprising / Counterintuitive]** A 1 KiB TMA row can cost more than half bandwidth; repacking aligned wider rows can recover most of it.
- **[Surprising / Counterintuitive]** Consumer and workstation SKUs with the same SM can have different FP32-accumulate rates, but the faster FP16 mode can overflow deep models.
- **[Surprising / Counterintuitive]** aarch64 nvcc/ptxas reportedly had an ASLR-sensitive register-allocation lottery; compare binaries before claiming a code or tile gain.
- **[Surprising / Counterintuitive]** Pace L2 prefetch with a device timer to leave bandwidth for foreground work; use DSMEM radix, SwapAB and direct bit unpack when their shapes actually fit.

**Flagship evidence:** Corpus: TensorRT-Edge-LLM 471d34d6/e649dadc/5136119f, FlashInfer #2586, llama.cpp #20612, TensorFold fad7e142. The first and third TensorRT objects are release commits in the local clone, not isolated benchmark diffs.

### kv-quantization-and-tail-accuracy

**9.0/10 · Tier 4 · Common / cross-runtime** — Big reversal across backends, plus algebra and silent long-tail/rollback failures; not a universal property of FP8 formats. Source: [SKILL.md](../../skills/common/kv-quantization-and-tail-accuracy/SKILL.md).

- **[Expected Baseline]** Quantize cache selectively, dispatch by actual unpack bandwidth, preserve deterministic rounding, and test low-bit formats against representative long-context tasks.
- **[Expected Baseline]** Alias K/V or use V-only storage only when the model shares values; measure long-tail KL, retrieval, code and JSON rather than single-needle recall alone.
- **[Surprising / Counterintuitive]** FP8 cache was reported as 2.5x on CUDA but 17% slower on RDNA4 and 12% slower on M5 Max; memory savings do not guarantee a decode win.
- **[Surprising / Counterintuitive]** Orthogonal post-RoPE Hadamard spreads outliers without changing dot products; use higher precision for keys than values and optional 1-bit QJL residual for key dot errors.
- **[Surprising / Counterintuitive]** Fold Value scale into base-2 PV numerator weights to use unsigned integer matrix ops; preserve the unmodified softmax denominator, and gate lazy rescaling numerically.
- **[Surprising / Counterintuitive]** Defer quantization past the speculative verify window so rejected positions rewind in FP16; don't rotate existing K==V storage if doing so breaks the value-only path.
- **[Surprising / Counterintuitive]** Absorb static KV affine transforms into model projections at load time; avoid scale math in the decode loop.

**Flagship evidence:** Strata capability-gated KV auto-dispatch is the corpus cross-SKU benchmark anchor; uzu attention/rht_int8 and corpus forensics commits 7e1c4dc5/99eb721a anchor integer PV. Do not equate fold of PV weights with normalizing modified logits.

### rdna-cdna-wmma-and-vgpr-discipline

**8.9/10 · Tier 4 · Platform / amd-rocm-hip** — A strong numeric reversal and several driver/ISA specifics. Treat 8 KiB, row and bandwidth targets as measured tuning points. Source: [SKILL.md](../../skills/platforms/amd-rocm-hip/rdna-cdna-wmma-and-vgpr-discipline/SKILL.md).

- **[Expected Baseline]** Separate RDNA wave-width/matrix intrinsics from CDNA MFMA; repack narrow tiles, audit register spills and LDS usage, and drain work before recycling on cancel.
- **[Expected Baseline]** Stream shared KV once across packed verify/GQA rows, choose Stream-K when the wave underfills, and keep scale multiplication in an FP32 epilogue.
- **[Surprising / Counterintuitive]** Integer WMMA and the dot baseline can match exactly, while 1-ULP BF16 WMMA drift perturbs recurrent speculation and makes the faster path lose.
- **[Surprising / Counterintuitive]** A software FP8 cache decode and higher launch-cost adaptive dispatch can lose to simpler HIP paths; Vulkan can beat ROCm on an APU in the cited test.
- **[Surprising / Counterintuitive]** 64 MiB weight slabs reduce TLB/page-walk overhead; map the whole HIP VMM range before zeroing to avoid KFD lock stalls.
- **[Surprising / Counterintuitive]** mmap/host-pinned weights on an APU can duplicate memory or snoop bandwidth; a fixed wave32 mask corrupts the upper half of a CDNA wave.

**Flagship evidence:** Corpus: TensorFold 40328547 and 57805d5f (the local 57805d5f object is a release-notes commit, not independent proof of the 6.2% result); llama.cpp 153d324bc confirms the iGPU allocator-policy change.

### tiered-nvme-uma-and-os-vm-streaming

**8.9/10 · Tier 4 · Platform / host-os-storage-io** — Several opaque OS policy shifts cause large cliffs; the bus equation and rolling-buffer mechanisms are relatively standard. Source: [SKILL.md](../../skills/platforms/host-os-storage-io/tiered-nvme-uma-and-os-vm-streaming/SKILL.md).

- **[Expected Baseline]** Bypass page cache when streaming has no reuse; use aligned direct reads, completion queues and pinned bounded rings.
- **[Expected Baseline]** Account for shared buses, reserve RAM watermarks, adapt chunk sizes, and track live budget plus hysteresis before growing arenas.
- **[Surprising / Counterintuitive]** WDDM can silently page hot weights after another app claims VRAM; low process priority combined with heavy pinning can trigger an additional priority-inversion cliff.
- **[Surprising / Counterintuitive]** APST wake or XNU idle unwiring can dominate the first token of the next turn; scoped keepalives trade power/I/O for latency.
- **[Surprising / Counterintuitive]** Geometric reads start the first layer sooner without starving sustained NVMe; the chosen ratio and cap are hardware tuning, not constants.
- **[Surprising / Counterintuitive]** WSL2 host mounts and RAM pinning can change feasible streaming tiers; RADV heap spills can migrate apparently device-local work; exclude generated caches from background indexing/backup where supported.
- **[Surprising / Counterintuitive]** CPU and GPU miss work cannot add bandwidth on UMA; direct vs buffered I/O changes DRAM traffic as well as storage bandwidth.

**Flagship evidence:** Corpus Magnitude 1e5c83d5 and Basalt #2115/WorkingSetLedger tie the WDDM and pinning cases to code references; TensorFold #3667 anchors direct I/O. Thresholds like two-thirds of free RAM are empirical.

### heterogeneous-npu-disaggregation-and-zero-copy

**8.8/10 · Tier 4 · Platform / mobile-npu-arm-cpu** — A source-confirmed OS surprise can silently undo an accelerator workaround; other mechanics largely apply established staging and cache principles. Source: [SKILL.md](../../skills/platforms/mobile-npu-arm-cpu/heterogeneous-npu-disaggregation-and-zero-copy/SKILL.md).

- **[Expected Baseline]** Use accelerator roles and shape buckets, precompile/cache by model, role and driver, and free delegate fallback weights and encoder scratch when dead.
- **[Expected Baseline]** Share weights across signatures/LoRA and dedup by content; hand off hardware buffers without staging, throttle background queues and gate accuracy.
- **[Surprising / Counterintuitive]** Reclaiming private dirty FlatBuffer pages can silently restore fabricated prime AOT dimensions; protect entire modified pages, not merely modified bytes.
- **[Surprising / Counterintuitive]** Static signatures can patch prime sentinel dimensions at deployment while keeping one physical weight bank; role-less caching can overwrite a sibling's binary.
- **[Surprising / Counterintuitive]** On uncached DMA buffers, read strided from cached source and write sequentially; symmetric transpose access patterns are not symmetric in cost.
- **[Surprising / Counterintuitive]** Quantized NPU KV zero is the storage-domain zero point, not byte zero; ring visibility must follow actual valid tokens.
- **[Surprising / Counterintuitive]** Compute-heavy NPU prefill need not imply NPU decode; safe zero-copy handoff or a static multi-signature path changes the crossover.

**Flagship evidence:** LiteRT-LM df33afed local diff disables original-buffer madvise when magic numbers are used; corpus 789428b7 and 258f40e6 provide shape and role-cache context.

### x86-avx512-amx-numa-and-hybrid-moe

**8.8/10 · Tier 4 · Platform / x86-cpu** — Measured cache-budget reversal between host-RAM cold-expert execution and PCIe weight DMA, plus silent `int16` dot saturation, Linux `XCOMP_PERM` tile gating, and `MOVNTDQA` WC BAR streaming. Source: [SKILL.md](../../skills/platforms/x86-cpu/x86-avx512-amx-numa-and-hybrid-moe/SKILL.md).

- **[Expected Baseline]** Feature-gate kernels, prepack weights into VNNI tiles, and tune vector/GEMM dispatch by actual shape.
- **[Expected Baseline]** Bind workers and pages independently, measure socket and link bandwidth, and keep immutable weights local.
- **[Surprising / Counterintuitive]** When VRAM is tight, running cold experts in host RAM beats importing their weights over PCIe (`24.2 -> 47.6 tok/s` at `6,464 MiB` cache); increasing GPU cache capacity reverses the exact same CPU split (`65.5 -> 54.1 tok/s` at `19,392 MiB`).
- **[Surprising / Counterintuitive]** A model-wide token count hides underfilled per-expert tiles (`128` tokens at top-8 across `256` experts averages `4` rows per expert), making `AMX` lose to `AVX-512 VNNI` unless gated on per-expert $M_e$.
- **[Surprising / Counterintuitive]** `AMX` presence is neither required for `AVX-512 BF16` (Zen 4/5 achieve `2.64x` prefill without `AMX`) nor sufficient without OS `ARCH_REQ_XCOMP_PERM` and `_tile_release()`.
- **[Surprising / Counterintuitive]** `VPMADDUBSW` (`u8 x s8 -> s16`) silently saturates `int16` (`> 32,767`) before `int32` widening, and `vpsignb` wraps `w = -128`.

**Flagship evidence:** `llama.cpp #30966` (`1.97x` win at `6.4 GiB` cache reversing to `-17.4%` at `19.4 GiB`), `#24806` (`2.64x` Zen 4 `AVX-512 BF16` prefill), `#10714` (`AMX` backend), and `SGLang #11425` (`kt-kernel` hybrid MoE).

### vulkan-coopmat-command-batching-and-tp

**8.7/10 · Tier 4 · Platform / vulkan-intel-xpu-webgpu** — Under-occupancy as a positive optimization and vendor compiler hazards are genuinely surprising; transfer and bounded batching alone are not. Source: [SKILL.md](../../skills/platforms/vulkan-intel-xpu-webgpu/vulkan-coopmat-command-batching-and-tp/SKILL.md).

- **[Expected Baseline]** Batch command buffers, add barriers on true hazards and route by vendor/driver/architecture; check scratch and subgroup/row occupancy.
- **[Expected Baseline]** Use specializations unless measured driver behavior warrants a different variant; cap submissions and spin budgets against OS watchdogs.
- **[Surprising / Counterintuitive]** Deliberate dummy LDS can cap occupancy and improve FlashAttention throughput where more workgroups thrash registers/cache.
- **[Surprising / Counterintuitive]** Coopmat row doubling can reverse from a UMA win into a discrete spill; large Adreno shapes can hit a reported 40x spill/driver-reset cliff.
- **[Surprising / Counterintuitive]** Explicit fused coopmat op, compiled-out dead loads and uniform zero initialization sidestep distinct RADV/LLPC codegen pathologies.
- **[Surprising / Counterintuitive]** Chunked GPU polls with conditional rendering and write-combining staging avoid watchdog resets; short host polling may beat sleep in multi-GPU decode.
- **[Surprising / Counterintuitive]** Pure Vulkan cooperative matrices can outperform ROCm on the cited APU; host-mapped iGPU weight policy can still double residency.

**Flagship evidence:** Corpus llama.cpp ggml-vulkan.cpp:1510/1580 and 277fc1220, Magnitude #374–#385 and RustingStrata src/gpu.rs; local llama.cpp 153d324bc only corroborates the iGPU mmap policy.

### liveness-safe-graph-fusion-and-arenas

**8.5/10 · Tier 4 · Common / cross-runtime** — Two independent silent corruption paths plus an OS-policy reversal; the three-arena pattern and normal liveness analysis are not novel by themselves. Source: [SKILL.md](../../skills/common/liveness-safe-graph-fusion-and-arenas/SKILL.md).

- **[Expected Baseline]** Separate graph normalization from scheduling; model views as byte-offset constraints and check cycles/liveness before fusion.
- **[Expected Baseline]** Preplan metadata/activations/temporary arenas, reuse weight banks across buckets, interleave stream reservations and release unused fallback weights.
- **[Expected Baseline]** Repack weights in bounded windows, dedup identical tensors, detach lazy state, and cache compiled plans by buffer capacity rather than dynamic length.
- **[Surprising / Counterintuitive]** Reclaiming a private dirty mapping can silently revert patched tensor shapes to on-disk sentinels.
- **[Surprising / Counterintuitive]** UMA needs different policies by coherency and mapping: Apple mmap may save copies, non-Metal iGPU mmap can double memory, Tegra managed memory can fault-stall, and mobile needs shared hardware buffers.
- **[Surprising / Counterintuitive]** Erasing no-op views can expose fusion but hide lifetime dependencies; explicit alloc_dep edges prevent live-input overwrites.
- **[Surprising / Counterintuitive]** Sparse residency and submodel roles can matter more than nominal RSS at startup; zero-copy resources are not zero-hazard.

**Flagship evidence:** LiteRT-LM df33afed locally disables original-weight madvise for models with magic-number configs; llama.cpp 153d324bc locally confirms iGPU mmap gating. The 1.02x RSS bound assumes bounded staging and no other overhead.

### arm-kleidiai-sme-sve-and-big-little-scheduling

**8.1/10 · Tier 3 · Platform / mobile-npu-arm-cpu** — Good silicon reversal and integer quantization detail; typically a performance cliff rather than silent system failure. Source: [SKILL.md](../../skills/platforms/mobile-npu-arm-cpu/arm-kleidiai-sme-sve-and-big-little-scheduling/SKILL.md).

- **[Expected Baseline]** Pin synchronized work to capable cores, use SIMD table lookup and vector threshold screening, and only pack L2 panels once enough rows amortize their cost.
- **[Expected Baseline]** Repack weight layout once, calibrate thread counts by backend and verify output under the selected precision path.
- **[Surprising / Counterintuitive]** Cap SME workers by physical shared SMCUs rather than logical or even big-core count; extra workers can make the matrix pipeline slower.
- **[Surprising / Counterintuitive]** An integer rational Hadamard normalization can enable fast per-channel 8da4w where naive per-channel quantization fails on outliers.
- **[Surprising / Counterintuitive]** An x16 SME2 kernel can stride through compatible x8 RHS layouts rather than storing weights twice; SVE high-bit split avoids scalar unpacking.
- **[Surprising / Counterintuitive]** The fastest worker pool can deliberately exclude little cores and keep non-SME kernels on more workers than SME matmul.

**Flagship evidence:** Corpus llama.cpp #26169/SMCU and ExecuTorch dd34e8da. The throughput knee and physical-topology discovery path vary by device/OS.

### memory-arbitration-elastic-kv-and-expert-tiering

**8.1/10 · Tier 3 · Common / cross-runtime** — Granularity and marginal valuation are the novel synthesis; the KKT optimum assumes smooth/convex-like marginal curves and real pages remain discrete. Source: [SKILL.md](../../skills/common/memory-arbitration-elastic-kv-and-expert-tiering/SKILL.md).

- **[Expected Baseline]** Reserve virtual addresses before capture, lazily back physical pages, and prefer live KV demand to elastic caches.
- **[Expected Baseline]** Track heat/reuse; account for DMA/remap cost and use hysteresis plus watermarks before migrating pages.
- **[Surprising / Counterintuitive]** Interleave tiny cells across layers in one physical granule; sparse VA alone still burns per-layer page minimums and idle-slot memory.
- **[Surprising / Counterintuitive]** Put expert, prefix and draft pools in the same marginal seconds-saved-per-byte auction; donate cold expert pages to growing active KV.
- **[Surprising / Counterintuitive]** Pricing reserve from observed turn growth can beat apparently prudent max-context headroom by preserving repeat-hit prefix slabs.
- **[Surprising / Counterintuitive]** HIP can stall or corrupt when zeroing before the whole range is mapped; a sparse address is not proof of safe initialization.

**Flagship evidence:** Corpus: Basalt kv_pool.cu PooledKv::add_cells/set_unmapped (2 MiB / 16 B), Magnitude serving_heap.rs/#389 and vLLM #56492. Zero idle backing is a layout property, distinct from whole-process VRAM use.

### multi-model-residency-lora-and-sleep-wake

**8.1/10 · Tier 3 · Common / cross-runtime** — Strong offload state-machine and handoff ideas; co-residency/GDSF principles themselves are established, and the composed bridge gate is less mature. Source: [SKILL.md](../../skills/common/multi-model-residency-lora-and-sleep-wake/SKILL.md).

- **[Expected Baseline]** Batch LoRA shrink/expand, share base weights, rank-bucket heterogeneous adapters, keep graph tables fixed and prefetch cold adapters without starving them.
- **[Expected Baseline]** Rank evictions by size, reload cost and frequency; schedule wake I/O by deadlines and budget host-wide UMA use.
- **[Surprising / Counterintuitive]** Fall back through shadow-prefill, target host/disk restore and exact prefill; on a calibrated cold path project RoPE and recurrent state, replay target tail, then heal exactly before another bridge.
- **[Surprising / Counterintuitive]** Bin by adapter and expert jointly, communicate the low-rank intermediate under TP, and split a hot adapter into a merged replica when rank/dispatch overhead beats its residency cost.
- **[Surprising / Counterintuitive]** Keep VA/topology while unmapping weights, KV and graph-private scratch; stale NCCL registrations, missing repack/scales/drafter state and ROCm VA reuse break wake even when pointers survive.
- **[Surprising / Counterintuitive]** Price idle wake as ski rental, rank pinned copies by expected reload time saved per byte, and time-slice two decode workloads instead of sharing the same bandwidth bottleneck.

**Flagship evidence:** Strata q4_cache_bridge.cpp:517–1072 (3b4c803c4) is the corpus projection anchor. Wave 4 Law 9/B31/G11 proposes exact healing and a second-hop prohibition; treat them as design and test targets, not upstream benchmark results.

### multi-agent-program-scheduling-and-tool-wait-kv

**8.0/10 · Tier 3 · Common / cross-runtime** — Severe scheduler inversion and a useful queueing model; bounded-LPM/CoW are known techniques, and most physics is workload rather than silicon. Source: [SKILL.md](../../skills/common/multi-agent-program-scheduling-and-tool-wait-kv/SKILL.md).

- **[Expected Baseline]** Use refcounts, copy-on-write, async host/storage tiers and recompute fallback; cap compiled grammar memory and keep a lightweight cursor per request.
- **[Expected Baseline]** Age waiting requests, maintain tenant and weight/version isolation across cache layers, and protect decode TPOT via bounded prefill chunks.
- **[Surprising / Counterintuitive]** Fairer interleaving can collapse goodput once paused KV sets exceed HBM; install host write-through first and reason about one-way vs round-trip offload and miss-amplified utilization.
- **[Surprising / Counterintuitive]** Global longest-prefix-match can starve cold cohorts; make prefix affinity a bounded tie-break behind critical-path attained service rather than prioritizing leaf calls.
- **[Surprising / Counterintuitive]** Evict the newest active session and restore the oldest swapped session to avoid a swap limit cycle; use observed allocation pressure to price soft-hold survival.
- **[Surprising / Counterintuitive]** Take semantic and periodic recurrent snapshots, prohibit interior forks, and snap prefill quanta to a canonical numerical grid.
- **[Surprising / Counterintuitive]** Coalesce identical cold fan-out with zero follower slabs, share prefix reads via LSE cascade only above its cost knee, and repair reordered tool chunks selectively after key re-RoPE.
- **[Surprising / Counterintuitive]** Side-caches and immutable adapter/weight/numerics identity must share the same isolation contract; bounded grammar caches and sparse subtree skip protect host RSS and wasted work.

**Flagship evidence:** Wave 4 Laws 1–5, B16–B24, G9–G10; corpus source anchors SGLang HiRadixCache/#48409, Basalt session_engine.cpp:1789 and FlashInfer cascade.py:303. The reported 14x/7x figures are not independently reproduced.

### multimodal-vision-audio-and-ple-disaggregation

**7.9/10 · Tier 3 · Common / cross-runtime** — Multiple sharp cross-modality reversals: deterministic Per-Layer Embeddings (`PLE`) behave nothing like routed MoE, compacting pruned VLM tokens silently warps 3D-mRoPE spatial geometry, and phone-vs-desktop ANE crossover reverses sign across Apple SoCs. Source: [SKILL.md](../../skills/common/multimodal-vision-audio-and-ple-disaggregation/SKILL.md).

- **[Expected Baseline]** Batch image/audio tiles, overlap preprocessing with inference, and cache content-addressed media embeddings separately from text KV.
- **[Expected Baseline]** Use hardware zero-copy handles (`AHardwareBuffer`, `DMA-BUF`, `IOSurface`) across camera/NPU/GPU boundaries and evict idle encoder arenas before LLM prefill.
- **[Surprising / Counterintuitive]** Per-Layer Embeddings (`PLE`) are token-ID deterministic: prefetch all `L` layer rows at step `t` via zero-sync `cudaHostRegisterMapped` (`+18.4%` E2E) or deduplicate unique prompt token IDs on UMA (`+38.7%` prefill on M5 Max) rather than routing them through MoE LRU caches.
- **[Surprising / Counterintuitive]** Pruning `75–89%` of visual tokens requires keeping original un-compacted `(t, h, w)` 3D-mRoPE coordinates; re-indexing surviving tokens to `0..K-1` collapses bounding-box and OCR localization.
- **[Surprising / Counterintuitive]** Mobile ANE wins `8×` on phone ViTs (`A18 Pro`) while tying or losing on wide desktop `M5 Max` GPUs and stalling inside `[75, 1205)` ANE batch buckets; audio encoders also require exact `conv1/conv2` tail parity across chunk boundaries and FP16/FP32 protection on post-projection norms (`W4` audio clip collapse).

**Flagship evidence:** TensorFold `cb860a0d` (`+18.4%` mapped-host PLE) & `736522e7` (`+38.7%` M5 Max unique-ID PLE gather), TensorRT-Edge-LLM Eagle2/Qwen-VL `mRoPE` pruning (`2.6×` TTFT), LiteRT-LM `72695230` (`3–3.7×` audio Mel-STFT), and ExecuTorch `#15636` (`15×` AMX-BF16 ViT).

### hybrid-recurrent-and-sparse-attention

**7.8/10 · Tier 3 · Common / cross-runtime** — Counterintuitive retrieval loss plus correctness hazards establish the high score; most novelty is algorithmic rather than OS/ISA dependent. Source: [SKILL.md](../../skills/common/hybrid-recurrent-and-sparse-attention/SKILL.md).

- **[Expected Baseline]** Lay out recurrent state contiguously on the reduction axis; save one live bank, mask producer/consumer consistently, and checkpoint irreversible state at valid boundaries.
- **[Expected Baseline]** Use sparse routing only above measured length/selection crossovers; deduplicate indexers and share latent gathers across prefix/query groups.
- **[Surprising / Counterintuitive]** Per-tile small maxima do not bound total mass; global Skip-Softmax degraded hybrid retrieval in the corpus, requiring a per-layer mass-share gate.
- **[Surprising / Counterintuitive]** Ancestor-masked triangular/WY verification and a compact replay tape replace branch-by-branch copies of recurrent state.
- **[Surprising / Counterintuitive]** Multiplicative reset does not clear NaNs; recycled slots require actual writes and identical producer/consumer activity predicates.
- **[Surprising / Counterintuitive]** Grouped vs tiled GDN head pairing can silently permute semantics with all tensor shapes still valid.
- **[Surprising / Counterintuitive]** Absorb MLA weights for compressed one-query decode, but uncompress for compute-bound prefill; use a nilpotent Neumann inverse and right-to-left decay order to shrink register state.
- **[Surprising / Counterintuitive]** Use BF16 high+low splits for near-FP32 MMA state updates, or FP64 inverse RoPE and calibrated recurrent projections for a cross-model state bridge.

**Flagship evidence:** Corpus: TensorRT-Edge-LLM 471d34d6/bb8a1d18, llama.cpp #31913, mlx #5074 and Strata Cache Bridge. Local mlx 7666ea571 confirms GDN kernel work, not the whole portability claim.

### intel-xe2-sycl-and-webgpu-streaming

**7.8/10 · Tier 3 · Platform / vulkan-intel-xpu-webgpu** — Strong cache/ISA/browser behavior across Intel Xe2 DPAS/L2 scheduling and browser WebGPU promise wakeup, though with narrower blast radius than silent multi-rank or memory-ordering bugs; cache locality as a general principle is expected. Source: [SKILL.md](../../skills/platforms/vulkan-intel-xpu-webgpu/intel-xe2-sycl-and-webgpu-streaming/SKILL.md).

- **[Expected Baseline]** Repack SOA weights, select subgroup/GRF modes, size browser buffers within limits, stream monotonically and reuse bind groups.
- **[Expected Baseline]** Double-buffer scalar readback and overlap submit/await; avoid mirroring full model weights into Wasm memory.
- **[Surprising / Counterintuitive]** Remapping grid axes can make query rows share a hot L2 slice instead of re-reading the whole KV set per row.
- **[Surprising / Counterintuitive]** The reported DPAS internal precision differs from architectural float; explicit long-K flushes and boundary tests matter.
- **[Surprising / Counterintuitive]** Dual integer DPAS implements Q2_K scale and offset without FP16 unpack because the bounded 4b times 2b product fits int8.
- **[Surprising / Counterintuitive]** A nominal 1 ms emscripten sleep can become a 4 ms nested-timer clamp; awaiting the mapping promise avoids it.

**Flagship evidence:** TensorFold `9952ca533` (`#2595`, `+23% @ 32K, +33% @ 131K` `(rows, heads, slices)` Xe2 L2 grid ordering) and `8a1302e10` / `e8acff2b1` (`+39.8%–42.2% @ 121K` 16-subgroup Split-KV merge), alongside local LiteRT-LM `fd03d1c3` confirming the WebGPU `EM_ASYNC_JS` `mapAsync` timer fix.

### moe-routing-and-out-of-core-streaming

**7.8/10 · Tier 3 · Common / cross-runtime** — Significant numerical/distributed severity alongside concrete load-shape and shared-bus reversals. Source: [SKILL.md](../../skills/common/moe-routing-and-out-of-core-streaming/SKILL.md).

- **[Expected Baseline]** Route on actual token–expert pairs, deduplicate active experts and quantize once before scatter; sort only above the overhead knee.
- **[Expected Baseline]** Use resident slot maps and eviction, direct I/O outside RAM, and overlap copies, compute and communication when buses permit.
- **[Surprising / Counterintuitive]** Symmetric wire rounding is mandatory for TP MoE: local full precision can make identical ranks choose different experts or hang.
- **[Surprising / Counterintuitive]** Non-power-of-two N72/N80 avoids a second hot-expert weight wave, narrow BN=64 avoids unused columns, and SwapAB fills the smaller MMA dimension.
- **[Surprising / Counterintuitive]** Resident fused MoE avoids tiny sort launches; adaptive mid-regime dispatch can win on CUDA and lose on HIP; small-batch single-batch overlap beats halving the tile for TBO.
- **[Surprising / Counterintuitive]** Fixed FP32 combine plus local shared-expert sum removes a collective; row Reduce-Scatter avoids replicating downstream token work.
- **[Surprising / Counterintuitive]** Look ahead from post-attention plus shared-expert features; piggyback deadline-droppable expert prefetch in the existing copy descriptor.
- **[Surprising / Counterintuitive]** CPU assist can overlap a discrete bus but steals bandwidth on UMA; variable-size permanent STQ homes avoid padding every expert to the largest one.

**Flagship evidence:** llama.cpp local f3c3e0e9a (PR #22299) explicitly rounds the local rank through wire precision for equivalence; the follow-on router hang is described by the corpus. FlashInfer #7961 and TensorFold #3667 are corpus anchors.

### adaptive-speculative-decoding

**7.7/10 · Tier 3 · Common / cross-runtime** — One of the strongest direct reversals; width/expert-union and sampler invariants score high for algorithm, with little undocumented silicon. Source: [SKILL.md](../../skills/common/adaptive-speculative-decoding/SKILL.md).

- **[Expected Baseline]** Balance accepted tokens against draft plus verify cost; sweep batch, context, entropy and draft depth, with a warmup-aware EMA circuit breaker.
- **[Expected Baseline]** Keep sensitive draft layers in higher precision, move tree metadata/grammar checks onto the device, mask unused slots and test draft vs plain distribution parity.
- **[Surprising / Counterintuitive]** A reported 5.9% faster verifier shifted the adaptive depth heuristic and cut served two-stream throughput by 3.2%.
- **[Surprising / Counterintuitive]** The distinct-expert union of a wide tree can multiply SSD/PCIe misses about 14x; cap width from a miss-aware model, not just target FLOPs.
- **[Surprising / Counterintuitive]** Serial draft can win on low entropy; one-pass diffusion or parallel reuse of the native MTP layer can win on chat. Low-rank correction and n-gram fallback need little extra storage.
- **[Surprising / Counterintuitive]** Two-stage coarse/exact vocabulary screening or a target-vocab map avoids scanning all weights; truncating the draft vocabulary too far can make speculation a net loss.
- **[Surprising / Counterintuitive]** Draft/target rollback depths differ by one; share token-keyed Gumbel noise only with the right sampling contract, and reject mismatched logits/probability spaces.
- **[Surprising / Counterintuitive]** Euler-tour skip can remove a whole rejected grammar subtree; forced grammar text can enter verification without drafting it. FP16 atomic combine can flip greedy acceptance.

**Flagship evidence:** TensorFold corpus forensics records #3305 and the 3.08-to-2.98 tokens/round shift. Local LiteRT-LM 952bf286 confirms adaptive speculation, not the TensorFold benchmark.

### attention-kernel-scheduling-and-split-kv

**7.7/10 · Tier 3 · Common / cross-runtime** — The alias-by-loop-order and exact interval guard are unusually elegant; not every dispatch threshold or sparse win generalizes. Source: [SKILL.md](../../skills/common/attention-kernel-scheduling-and-split-kv/SKILL.md).

- **[Expected Baseline]** Count effective GQA query rows, pick vector/matrix tiles by occupancy and dtype, reuse KV across query heads, and partition Split-KV by resident work.
- **[Expected Baseline]** Pad graph scratch, mask empty splits, use fixed chunks for deterministic merges, and fuse sinks/softcap/query scale/output gate in the epilogue.
- **[Surprising / Counterintuitive]** Reverse absorbed MLA's K slice order to leave the shared K/V latent in SRAM and eliminate separate global V loads.
- **[Surprising / Counterintuitive]** Small quantized-KV decode can run faster on vector dots than matrix cores; GQA packing changes the crossover.
- **[Surprising / Counterintuitive]** Sparse attention loses below an index+gather byte-cost threshold; streaming online top-k avoids the full L-by-L score matrix, and mathematical permutation invariance can remove index sorting.
- **[Surprising / Counterintuitive]** Use outward-rounded low-precision dot intervals to refine only ambiguous top-k boundaries at higher precision without losing exact selection.
- **[Surprising / Counterintuitive]** Skip causally unreachable SWA outputs or non-readout KV-sharing layers; bypass identity TMEM merge rescaling when the scale is exactly one.

**Flagship evidence:** Local llama.cpp fattn-mma-f16.cuh has the V_is_K_view load-reuse path; the corpus also cites Basalt qsa_interval.cu, Strata LSA and uzu RadixTopKSmall. The headline removes separate V loads only when K and V actually alias.

### determinism-batch-invariance-and-autotuning

**6.9/10 · Tier 3 · Common / cross-runtime** — The strongest surprise is a launch-free deterministic reduction and hidden placement dependence, not the fact that floating-point addition is nonassociative. Source: [SKILL.md](../../skills/common/determinism-batch-invariance-and-autotuning/SKILL.md).

- **[Expected Baseline]** Fix reduction ordering, Split-KV chunk size and row-class dispatch; detect dtype, backend and epilogue changes across batch sizes.
- **[Expected Baseline]** Persist tuned settings by capability fingerprint plus shape/dtype; rotate cold weights and reject wins within jitter; use exact-reference tolerances.
- **[Expected Baseline]** Prefer cheap register-local bit unpack over a shared LUT when its access pattern serializes or spills; NEON register lookup and AVX2 ternary sign tricks are routine SIMD tools.
- **[Surprising / Counterintuitive]** Associative integer accumulation or a last-arriver ordered CTA epilogue can preserve exact Split-K without a second reduction launch.
- **[Surprising / Counterintuitive]** Exact row classes alone cannot save invariance when a growing KV pool silently moves a GPU expert to a CPU accumulator.
- **[Surprising / Counterintuitive]** Tie dequant error to storage resolution instead of a universal FP16 epsilon; distinguish this heuristic from a correctness proof.
- **[Surprising / Counterintuitive]** Branchless E2M1 subnormal scaling, lop3 magic bias and reversed-tape ALU trellis replace hot LUT gathers with arithmetic.
- **[Surprising / Counterintuitive]** Repeated warm L2/LLC tuning can select a cold-serving loser; cache rotation should cover bytes as well as a minimum layer count.

**Flagship evidence:** Corpus: TensorFold splitk_det/acq_rel epilogue; FlashInfer fixed_split_size; Basalt row_class/STQ; Magnitude ROTATION_LAYERS and uzu QtipGaussian. Integer exactness presumes no overflow and compatible scale factoring.

### radix-kv-prefix-and-swa-caching

**6.2/10 · Tier 2 · Common / cross-runtime** — Strong positional and template insight, with largely conventional cache structures and little hidden hardware behavior. Source: [SKILL.md](../../skills/common/radix-kv-prefix-and-swa-caching/SKILL.md).

- **[Expected Baseline]** Use a salted, model/media/position-aware radix cache; match prefixes, trim trimmable supersets, and restore associated draft state.
- **[Expected Baseline]** Protect reusable entries via cost-aware SLRU/TTL, tier cold pages to storage, align prefill to page boundaries, and recycle SWA beyond its window.
- **[Expected Baseline]** Reserve draft slack or save overwritten SWA ring entries; share model-native KV and co-schedule encoder eviction with LLM scratch.
- **[Surprising / Counterintuitive]** Render three synthetic template probes, snapshot before reasoning, keep stripped pages ephemeral, then replay only the visible answer to restore positions and next-turn cache reuse.
- **[Surprising / Counterintuitive]** Boundary checkpoints allow a live transition from thinking to answering without restarting the turn, where the template semantics permit it.
- **[Surprising / Counterintuitive]** Growing slice views can cause per-token recompilation; compile against padded capacity with a device/scalar offset.
- **[Surprising / Counterintuitive]** Quantize old global KV with post-RoPE Hadamard and TQ4 rather than spending dequantization on tiny SWA rings; share value-only storage on compatible layers.
- **[Surprising / Counterintuitive]** Prune visual tokens without compacting their original 3D mRoPE coordinates; ordinary sequence compaction changes the model's positional geometry.

**Flagship evidence:** Local mlx-lm 2105aaf (PR #911) confirms server caching work; the three-phase replay composite is triangulated by corpus anchors vLLM #43797 and LiteRT-LM c3724b0d, not by the mlx-lm commit alone.

### zero-bubble-async-pipeline-and-sampling

**5.9/10 · Tier 2 · Common / cross-runtime** — Most overlap and sampling primitives are expected; skip boundaries, wakeup costs and synchronization failures raise severity rather than ISA novelty. Source: [SKILL.md](../../skills/common/zero-bubble-async-pipeline-and-sampling/SKILL.md).

- **[Expected Baseline]** Enqueue the next step before host readback; use event/stream dependencies, device counters, compact metadata diffs, and avoid scalar/logprob synchronizations.
- **[Expected Baseline]** Avoid materializing unused prompt logits and vocabulary all-gathers; select top-k before softmax, and keep sampling and grammar masks on device.
- **[Expected Baseline]** Manage GC/FFI overhead and express buffer ownership on both streams; measure overlap and test sampling parity.
- **[Surprising / Counterintuitive]** A nonfinal chunk can stop inside the final transformer block immediately after its state write; peel to one row before final output projection and FFN even on the final chunk.
- **[Surprising / Counterintuitive]** Negative FutureMap indices, symbolic lazy evaluation, and device sampler input staging encode the next-token dependency without a host scalar round trip.
- **[Surprising / Counterintuitive]** WFE completion and direct browser mapAsync bypass unexpectedly costly platform wakeups; spinning briefly can beat a semaphore sleep on the measured TP path.
- **[Surprising / Counterintuitive]** Two saturated prefills can worsen TTFT without increasing throughput; full-vocab FP32 upcast on UMA can make tiny-looking sampling overhead dominant.
- **[Surprising / Counterintuitive]** A logit-space min-p threshold avoids softmax; sort-free fused Gumbel rejection, bitplane head screening, and zero-copy/sparse grammar overlays reduce different passes.

**Flagship evidence:** TensorFold #2941, llama.cpp #33734 and mlx-lm 24fefe3 are corpus anchors for early exit. Local LiteRT-LM fd03d1c3 directly replaces the timer poll; mlx-lm b43194c confirms async submission.

### m-regime-matmul-and-quant-ladders

**5.7/10 · Tier 2 · Common / cross-runtime** — The row ladder and packing are expected, while the small-$M$ `W4A4` precision/speed reversal (`M >= 1,024` prefill gate) and clean integer ZP/Hadamard rewrites add distinct value. Source: [SKILL.md](../../skills/common/m-regime-matmul-and-quant-ladders/SKILL.md).

- **[Expected Baseline]** Use bandwidth-floor GEMV for one row, narrow MMA for few rows, deterministic Split-K when the grid underfills, and large async MMA for compute-heavy prefill.
- **[Expected Baseline]** Calibrate by chip and dtype with cold layers; split aligned payload and scale planes, palette repeated metadata, and keep measured outlier projections at higher precision.
- **[Expected Baseline]** Share packed weights and fused activation quantization across compatible siblings; compress the draft head separately.
- **[Surprising / Counterintuitive]** More aggressive W4A4 can make small-M decode both slower and less accurate; sharing its physical weight layout with W4A16/W4A8 avoids storing two copies.
- **[Surprising / Counterintuitive]** Hoist asymmetric zero points into activation block sums to keep inner MMA symmetric; apply group scales after FP32 accumulation to avoid BF16 double rounding.
- **[Surprising / Counterintuitive]** Use a rational 408/577 integer butterfly normalization instead of hiding the odd Hadamard scale in dynamic quantization.
- **[Surprising / Counterintuitive]** A warm-L2 tile win reversed in 16-stream serving; intermediate M tile occupancy, rather than a universal row threshold, determined the real winner.

**Flagship evidence:** Corpus: Basalt W4A4 decode results, TensorRT-Edge-LLM 471d34d6, TensorFold #1741 and ExecuTorch dd34e8da. mlx commit ba8c005c1 confirms the affine 3–16 row bridge, not a universal W4A4 cutoff.

### five-gate-verification-and-negative-results

**4.0/10 · Tier 1 · Common / cross-runtime** — Good experimental hygiene is foundational; use of final assembly and task-tail gates is consequential but largely imported from other skills. Source: [SKILL.md](../../skills/common/five-gate-verification-and-negative-results/SKILL.md).

- **[Expected Baseline]** Check final codegen, spills and runtime limits; isolate microbenchmarks before testing end-to-end.
- **[Expected Baseline]** Interleave cold/warm ABBA runs to control drift; exercise batch and context regimes; record reproducible receipts and failed ideas.
- **[Expected Baseline]** Pair cosine with norms, tail KL and workload-specific quality; test repeat, concurrency, resume, TP and draft invariance.
- **[Surprising / Counterintuitive]** A teacher-forced cosine pass can conceal substantial multiplicative drift, and a passing state comparison can conceal an MoE expert tie flip; check norm and route/output boundaries.
- **[Surprising / Counterintuitive]** A source/PTX wait can pass a static check while the final SASS load crosses it; final machine-code taint audit is a distinct check.
- **[Surprising / Counterintuitive]** Cold rotating weights and retuning the draft controller catch “faster kernel, slower serving” acceptance traps that a kernel speed gate misses.

**Flagship evidence:** TensorRT-Edge-LLM 471d34d6 and TensorFold #3652/#3305 are the skill's references; the scale-blindness identity is analytical and not the same as independently verifying the reported incidents.

### router

**1.0/10 · Tier 1 · Router / routing** — The router organizes already-earned discoveries; dispatch alone creates no new algorithm, ISA fact, or correctness invariant. Source: [SKILL.md](../../skills/router/SKILL.md).

- **[Expected Baseline]** Measure interval-union device busy time, attribute idle time to launch/sync, and use roofline and Amdahl reasoning before optimizing.
- **[Expected Baseline]** Detect capabilities and symptoms, then dispatch to common and platform playbooks; calibrate matrix, attention, speculation, MoE, memory and transport crossovers.
- **[Expected Baseline]** Validate specialist selections with cold/warm serving, reproducible routing, peak RSS and dual numerical checks.
- **[Surprising / Counterintuitive]** A unified-memory marketing label hides opposite mmap policies; architecture and driver tuple matter more than brand.
- **[Surprising / Counterintuitive]** Avoid multi-pass profiling of live capacity-constrained UMA systems; the measurement can change the memory regime being measured.

**Flagship evidence:** Router sections “Six Universal Runtime Crossovers” and “Anti-Patterns”; upstream mmap auto-policy is visible in llama.cpp commit 153d324bc (PR #26081). The Apple/Jetson/mobile comparison is corpus synthesis.

### positional-encoding-and-numerical-stability

**8.9/10 · Tier 4 · Common / common** — Combines subtle IEEE-754 phase-ulp loss, fast-math tanh drift, and deceptive 20-token coherent RoPE permutation failures. Source: [SKILL.md](../../skills/common/positional-encoding-and-numerical-stability/SKILL.md).

- **[Expected Baseline]** Match adjacent-pair NORM vs half-split NEOX RoPE layouts to Q/K weight permutations and include YaRN mscale temperature.
- **[Expected Baseline]** Clamp or widen FP16 residual/embedding streams that exceed 65,504.
- **[Surprising / Counterintuitive]** BF16 angle phase `pos * inv_freq` reaches 2 radians of ulp error at angle 256 and 512 radians at 65,536; even FP32 drifts 0.125 rad at 1M tokens.
- **[Surprising / Counterintuitive]** NORM vs NEOX mismatch without Q/K permutation generates plausible text for ~20 tokens before collapsing, masquerading as a sampler bug.
- **[Surprising / Counterintuitive]** `--use_fast_math` rational `tanh` approximations break logit softcapping and shift greedy tokens.

**Flagship evidence:** TensorFold `ergo_rope64.zig`, `ea07e1482` & `3175e268b`; llama.cpp `#30206`/`#31683`; mlx-lm `#1014`/`#1990`; TRT-Edge `ropeCache.cpp`.

### tokenizer-template-and-streaming-text-io

**8.6/10 · Tier 4 · Common / common** — Exposes hidden quadratic host bottlenecks, prompt-injection boundaries, and 69-variant pre-tokenizer fragmentation. Source: [SKILL.md](../../skills/common/tokenizer-template-and-streaming-text-io/SKILL.md).

- **[Expected Baseline]** Buffer incomplete multi-byte UTF-8 sequences during streaming detokenization and merge config/tokenizer EOS sets.
- **[Expected Baseline]** Render multi-turn chat templates identically to reference Jinja implementations.
- **[Surprising / Counterintuitive]** llama.cpp requires 108 vocabulary hashes mapped to 69 distinct pre-tokenizer regexes; reusing a Llama-3 regex on Tekken/Qwen silently corrupts token IDs.
- **[Surprising / Counterintuitive]** Per-token whole-output stop/`<think>`/`<tool_call>` rescanning turns 32K reasoning traces quadratic (TensorFold `d5cca5aa0` frontier cursors fix to $O(1)$).
- **[Surprising / Counterintuitive]** User prompts must mask only control added tokens (`<|im_end|>`), never content added tokens (TensorFold `0bfae768a`).

**Flagship evidence:** llama.cpp `#17786`/`#29638`/`#30960`/`#33820`, TensorFold `d5cca5aa0`/`0bfae768a`/`682169e24`, LiteRT-LM `b5391c5c`, and mlx-lm `#1414`.

### cluster-pd-and-epd-disaggregation

**8.5/10 · Tier 4 · Common / common** — Sharp quantitative reversal against naive "always disaggregate" hype, plus subtle RDMA lease/MR teardown and hybrid-state wire rules. Source: [SKILL.md](../../skills/common/cluster-pd-and-epd-disaggregation/SKILL.md).

- **[Expected Baseline]** Separate compute-heavy prefill and media encoding from latency-sensitive decode pools and overlap layerwise KV RDMA.
- **[Expected Baseline]** Support heterogeneous tensor-parallel degrees ($TP_P \ne TP_D$) via shard gather/split.
- **[Surprising / Counterintuitive]** Unpriced dense GQA KV wire transfer (512 MiB for 4K tokens on `32L × 8KV × 128` BF16) easily loses to tuned colocated chunked prefill on `<25 GB/s` links.
- **[Surprising / Counterintuitive]** Decode-side radix caches must pull only missing suffix ranges (`#19746`), and hybrid SWA+GDN models must ship only the $W$-token ring + recurrent terminal state.
- **[Surprising / Counterintuitive]** Early decode-slot reservation starves D-pool HBM under prefill jitter, whereas late reservation deadlocks without bounded prefill hold leases.

**Flagship evidence:** DistServe OSDI'24, vLLM NIXL & `#41567` Mooncake EPD, SGLang `#19746` & EPD, TensorFold `b363573`/`0e70008`, and mlx `1ba7f96`/`c22548b`.

### new-model-bring-up-and-golden-parity

**8.4/10 · Tier 4 · Common / common** — High blast-radius protection and counterintuitive weight-fold / shape-erasure traps across every new architecture port. Source: [SKILL.md](../../skills/common/new-model-bring-up-and-golden-parity/SKILL.md).

- **[Expected Baseline]** Compare candidate hidden states layer-by-layer against a teacher-forced reference at real model dimensions.
- **[Expected Baseline]** Validate op kernels independently before full-graph integration.
- **[Surprising / Counterintuitive]** Flattened cosine/NMSE comparators pass transposed GQA/GDN head maps and `0.0 * NaN` padded rows; shape-and-stride-aware manifests are mandatory.
- **[Surprising / Counterintuitive]** Folding `RMSNorm(1+w)` offline preserves low-bit weight dynamic range, whereas folding `weight * scale` destroys sub-4-bit quantization buckets.
- **[Surprising / Counterintuitive]** Synthetic toy dimensions hide head-group modular arithmetic bugs and RoPE partial-dimension boundary errors.

**Flagship evidence:** llama.cpp `HOWTO-add-model.md`, `#29802`/`#33451`/`#34008`, TensorFold `985e26ceb` & `214f1dc90`, and mlx-lm `#1898`/`#1990`.

### offline-quantization-and-calibration

**8.3/10 · Tier 4 · Common / common** — Strong mathematical elegance (Lagrange Pareto BPW mixer + paired rotations) and major real-world calibration traps. Source: [SKILL.md](../../skills/common/offline-quantization-and-calibration/SKILL.md).

- **[Expected Baseline]** Use activation-aware calibration (`imatrix`, AWQ, GPTQ) and keep embeddings, router gates, and sensitive down/SSM projections at higher bit-widths.
- **[Expected Baseline]** Evaluate quantized checkpoints on task/KL gates rather than perplexity alone.
- **[Surprising / Counterintuitive]** English-only FP8/NVFP4 calibration clips CJK, code, and JSON activations outside static `amax` envelopes (TRT-Edge `zh_en_mixed` fix).
- **[Surprising / Counterintuitive]** Mis-indexing GPTQ Cholesky error propagation across column groups (mlx-lm `9974d3f`) silently discards cross-group Hessian compensation.
- **[Surprising / Counterintuitive]** Speculative drafters require `SplitCal` (separate `T=0` greedy and `T>0` sampled calibration) and `--nextn` MTP `imatrix` collection.

**Flagship evidence:** llama.cpp `#14891`/`#15550`/`3f8af15a7`, mlx-lm `9974d3f` (`#1880`), TensorFold `4919351e4`/`46da3e018` (EXL3/SplitCal), and TRT-Edge `zh_en_mixed`.

### serving-loop-admission-and-request-lifetimes

**8.2/10 · Tier 3 · Common / common** — Critical async hardware-lifetime vs network-disconnect race plus high-leverage credit admission and coalescing. Source: [SKILL.md](../../skills/common/serving-loop-admission-and-request-lifetimes/SKILL.md).

- **[Expected Baseline]** Reject overload at ingress with HTTP `429` + `Retry-After` and isolate HTTP/JSON serialization from the GPU step thread.
- **[Expected Baseline]** Cancel aborted client streams promptly so decode compute is not wasted.
- **[Surprising / Counterintuitive]** Generation counters alone cannot safely reclaim a disconnected request's KV or pinned buffers while CUDA Graphs, copy engines, or RDMA writes are still in flight.
- **[Surprising / Counterintuitive]** Flushing token 1 immediately preserves TTFT while coalescing subsequent tokens by `min(k tokens, 10 ms)` slashes host framing CPU 5–8× without perceptible jitter.
- **[Surprising / Counterintuitive]** Admitting requests by count instead of 4-resource credits (input, queued tokens, KV, pinned DMA) lets a single burst kill healthy in-flight peers.

**Flagship evidence:** TRT-Edge `471d34d`, TensorFold `bafe90a`/`23e3ee58b`/`c26ad7eea`, LiteRT-LM `79da172`, mlx-lm `f2b0c47`/`6fe0ce4`, vLLM V1 ZMQ, and SGLang router.

### constrained-decoding-and-logit-processors

**8.1/10 · Tier 3 · Common / common** — Subtle interaction between speculative tree topology and stateful logit processors, plus partial-UTF-8 byte-mask and left-factoring traps. Source: [SKILL.md](../../skills/common/constrained-decoding-and-logit-processors/SKILL.md).

- **[Expected Baseline]** Compile JSON schemas to pushdown/trie token masks and scope constraints to `<tool_call>` spans so `<think>` stays unconstrained.
- **[Expected Baseline]** Apply repetition/frequency/presence penalties in FP32 before temperature and top-k/top-p/min-p.
- **[Surprising / Counterintuitive]** Applying repetition or DRY penalties across the flat draft buffer lets rejected sibling branches penalize accepted tokens, collapsing speculative acceptance.
- **[Surprising / Counterintuitive]** Multi-byte UTF-8 characters split across byte-fallback tokens fail naive codepoint grammars unless the automaton tracks partial UTF-8 byte states.
- **[Surprising / Counterintuitive]** Unfactored JSON object schemas trigger exponential stack branching, and hostile recursive schemas crash workers without explicit recursion caps.

**Flagship evidence:** llama.cpp `108f73adf` (`#29557`), `cbaadc929` (`1.5×`), `48c9f08b7` (`#31153`), LiteRT-LM `llg_constraint_provider.cc`, TensorFold `glm-repetition-penalty.md`, and mlx-lm `9df9689`.

### embedding-rerank-and-pooling-serving

**7.6/10 · Tier 3 · Common / common** — High silent-recall-loss blast radius (padding/EOS/MRL/FP16 log-odds) paired with clean zero-KV architectural simplification. Source: [SKILL.md](../../skills/common/embedding-rerank-and-pooling-serving/SKILL.md).

- **[Expected Baseline]** Bypass KV cache allocation and autoregressive sampling on embedding/rerank requests, using length-bucketed ragged prefill.
- **[Expected Baseline]** Support `CLS`, `MEAN`, `LAST`, and reranker linear/`lm_head` projections.
- **[Surprising / Counterintuitive]** Matryoshka (`MRL`) embeddings must be sliced to `d_target` AFTER full projection and THEN L2-renormalized; normalizing only before slicing breaks cosine ranking.
- **[Surprising / Counterintuitive]** `LAST`-token pooling returns pad garbage under right-padding if indexed at `seq_len - 1` instead of the last non-pad terminal EOS token, while causal vs bidirectional masks vary by checkpoint.
- **[Surprising / Counterintuitive]** LLM-based yes/no rerankers suffer catastrophic log-odds cancellation in FP16 and must widen the two target vocabulary rows to FP32 before `log_softmax`.

**Flagship evidence:** llama.cpp pooling types, TensorFold `qwen3-embedding-metal.md` & `qwen3-reranker-hip.md`, and LiteRT-LM `22fbf148`.
