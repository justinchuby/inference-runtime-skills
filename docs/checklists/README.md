# Inference runtime engineering checklists

Start with the [bottleneck router][Router] ("First 20 Minutes": no runnable engine / no parity witness $\to$ [Subsystem Build Order][BuildOrder] + [Day-0 Model Bring-Up][Bring-up] + `inference_budget.py`; runnable engine $\to$ cold interval-union trace $\to$ `trace_to_route.py` + [Feasibility Worksheet][Worksheet] $\to$ `route.py`; new to rooflines or KV paging? read the [Novice GenAI Performance Primer][Primer] and [Model Block Atlas][Atlas]), then pick a device **and** a workload below. Before blaming math kernels or publishing numbers, verify your toolchain, memory geometry, attention/indexer contracts, lifecycle/security boundaries, and harness against the cross-cutting playbooks:
- **[Cross-backend compiler, shader & toolchain flags](compiler-and-shader-flags.md)** (`sm_100a`/`sm_120a`, MSVC `AVX-512` macros, `-fno-finite-math-only`, Metal 4 `NAX`, `ocloc` GRF modes, RADV `#if` stripping).
- **[Hardware-aware caching, alignment & memory layout](hardware-caching-and-alignment.md)** (planar `128 B`/`16 B` split structs, `32 B`/`64 B` sector coalescing, `>=2 KiB` `TMA` + `SWIZZLE_128B`, `4 KiB` L1D set-conflict padding, `(rows, heads, slices)` L2 grids, `PooledKv` VMM cells, `alignas(128)` & `16 KiB` zero-copy).
- **[Reliable GenAI profiling, timing & benchmarking pitfalls](profiling-and-timing-pitfalls.md)** (`ROTATION_LAYERS` cold-LLC rule, async queue vs sync-in-loop traps, stream interval union, UMA `ncu` OOM guard, locked-clock `ABBA`, speculative controller coupling, `TTFT`/`TPOT p99`/OS page-cache separation).
- **[Modern attention & sparse indexers: an engine builder's guide](modern-attentions-and-sparse-indexers.md)** (`MLA` vs `V3.2 DSA` vs `V4.1 CSA2/CED` `2,668`-token skip horizon, `Qwen 4` / `Qwen 3.8` `QSA` `1×TF32->3×TF32` & `LSA` / `QSAROWS` / `AttnWinDev`, `GDN` vs `KDA` & head-pairing ABIs, `MoBA` vs `NSA` vs `DSA` vs `QSA`, `Gemma 4` `K==V` & shared-KV anchors, `ERNIE-5.5` `HCA`, `Inkling 2` loops/`AttnRes`, and `Qwen GR` vs Sinkhorn `mHC`).
- **[Day-0 new model bring-up (`N0–N9`)](new-model-bring-up.md)** & **[End-to-end worked sizing & porting recipes](end-to-end-worked-recipes.md)** (`diff_inference_trace.py` `G16` bisection, zero-leftover weight checks, `Qwen3-30B-A3B` `2×` roofline proof, `Gemma 4` memory-capped bring-up, plus [Kernel Engineering 101][Kernel101]).
- **[Untrusted model, container & request hardening (`G20`)](untrusted-model-and-loader-hardening.md)** & **[Serving API wire semantics (`G19`)](serving-api-semantics.md)** (checked `u64` `safetensors`/`GGUF`/`.litertlm` bounds, `safetensors_header_fuzz.py` 40-case corpus, no-pickle boundary, SSE coalescing, `finish_reason`/`usage`/`logprobs` parity).
- **[Sustained edge `tok/J`, thermal controllers & UI coexistence](sustained-edge-performance.md)** & **[RISC-V `RVV 1.0` & SpacemiT `IME1/IME2` CPU checklist](riscv-rvv-and-ime-checklist.md)** (whole-window `J/tok`, hysteretic DVFS/chunk throttling under `60/120 Hz` frame budgets, VLA `RVV` vs `IME2` tile repack).

The row and column link to checklists with the mechanism, expected gain, exclusion regime and verification gate. The three moves in each cell are ranked starting points for that pairing, not measured head-to-head rankings; skip any move whose prerequisites fail.

**Priority:** P0 = highest leverage or foundational; P1 = next measured win; P2 = tail optimization or silent-bug guard. **Gain:** reported numbers are scoped upstream/corpus comparisons, not reproduced here; model numbers are byte ratios or conditional estimates, and targets are acceptance criteria. `1.00× budgeted` means no speed benefit is assumed. Never multiply gains across overlapping critical paths. `[Expected]` describes a standard mechanism; `[Trap/Surprising]` highlights a reversal, portability trap or correctness hazard, independent of gain size.

## Device × scenario quick jump

| Device | [S1 · BS=1 decode][S1] | [S2 · MoE][S2] | [S3 · Multimodal][S3] | [S4 · Long context][S4] | [S5 · Agent / tool waits][S5] | [S6 · Models / LoRA][S6] |
|---|---|---|---|---|---|---|
| [D1 · x86-64 CPU][D1] | Packed GEMV · local row dispatch · physical-core team | Quantize once · per-expert GEMM knee · NUMA-local records | Blocked vision attention · fused SIMD frontend · PLE row gather | L2/GQA-aware paged KV · MLA query split · global-only KV quant | Soft-hold KV · bounded DAG fairness · prefix coalescing | Shared base/rank buckets · GDSF in RAM · time-slice BW-heavy models |
| [D2 · dGPU + x86, VRAM short][D2] | CPU/GPU miss makespan · direct next-step relay · cold-union speculation cap | In-place miss scoring · VRAM/DDR5/NVMe tiers · direct I/O | Host PLE rows · dynamic ViT lease · fuse media preprocessing | Protect active KV · trim SWA safely · backend-gated KV quant | Host write-through · bounded lookahead · uncached disk tier | Price L1/L2 wakes · reclaim graph scratch · size/cost-based eviction |
| [D3 · NVIDIA CUDA][D3] | SM-specific narrow kernels · warmed graphs · adaptive speculation | Actual-route tiles · fused quantize/scatter · topology collectives | Bucket vision prefill · retire encoder arenas · peel text output rows | VMM-backed KV · tiled sparse top-k · compressed MLA decode | One coalesced prefill · async host KV · critical-path scheduling | VA-preserving sleep · rank buckets/Cake · complementary placement |
| [D4 · Apple Silicon][D4] | `qmv_mma`/`qmv_nax` (`M<=16`) · `WFE` + varlen (`3.02×`) · spec breaker | Couple `do_sort==grouped_qmm` · `MoeMega` · `F_NOCACHE` `pread` (`5.07–7.43×`) | Bimodal ANE vs GPU ViT · `VisionFeatureCache` · stream PLE rows | Fused `RHT-INT8` + `log2(v_scale)` `PV` · sparse KV · GQA Split-KV | Prefix CoW/cascade · default-on residency keepalive · replay answer | Host-wide memory budget · GDSF · time-slice saturated decode |
| [D5 · AMD HIP/Vulkan][D5] | FP16 KV on RDNA4 · thin-row vector dots · batch dispatch | INT8 WMMA/MFMA by rows · quantize once · keep UMA singly resident | Vision-sized coopmat · release encoder workspace · fused host frontend | KV dtype gate · shared multi-row KV walks · sparse top-k | Soft-hold within budget · bounded prefill slices · scoped cache keys | Budget-aware evictions · rank-grouped LoRA · quiesce before HIP VMM wake |
| [D6 · Xe2 / WebGPU][D6] | Direct `mapAsync` on web · integer DPAS on Xe2 · narrow readout | Per-expert row dispatch · coalesced staging · bounded weight windows | Shape-bucketed encoder · preserve patch coordinates · no Wasm weight mirror | Xe2 L2-friendly grid · deterministic merge · global KV budgeting | Coalesce prefix producers · bound schema cache · chunk prefill | One shared base · rank buckets · bounded GPU-buffer staging |
| [D7 · NPU + ARM][D7] | Cached NPU signatures · packed `8da4w` fallback · prime/big affinity | Quantize once · bucket true expert rows · CPU/accelerator split only if priced | Role-key compile cache · shared hardware buffers · retire encoder arenas | Static bucket contract · protected KV tails · checkpoint recurrent state | Scoped prefix keys · replay retained answer · budget prefill quanta | Shared signature weights · immutable adapter identities · host-wide budgets |
| [D8 · RISC-V CPU][D8] | VLA `RVV 1.0` packed GEMV · `vlenb` probing · physical-hart team | Quantize once · `IME1/IME2` tile knee by `M_e` · NUMA/cluster locality | Blocked vision attention · SIMD pixel/FFT frontend · host PLE gather | L2-tiled paged KV · deterministic Split-KV · FP64 RoPE phase | Soft-hold KV · bounded grammar cache · prefix reuse | Shared base weights · GDSF in RAM · rank-bucketed LoRA |

**x86 & RISC-V quick links:** [Xeon AMX & Xeon 6 MRDIMM: SPR / EMR / GNR][D1a] · [AMD EPYC / Ryzen: Zen 4 / Zen 5][D1b] · [Intel P+E client: Alder / Raptor / Arrow Lake][D1c] · [RISC-V `RVV 1.0` & `IME1/IME2`][D8] ([full RISC-V checklist](riscv-rvv-and-ime-checklist.md)). Xe2 is an Intel **GPU** path; it is not the x86 backend. **Lifecycle, Serving & Disaggregation:** [S7 · Bring-Up, Text I/O, RoPE, Calibration, Serving, `P/D`, Grammars & Embeddings][S7].

For x86, start with packed SIMD GEMV and measure DRAM traffic at one token before tuning AMX. In the cited llama.cpp runs, Xeon AMX scheduling improved prompt throughput ~1.40× but left decode ~1.00×. MoE uses rows **per expert**, not the global batch, to choose a tiled kernel.

## Canonical skills by route

Read the skill set for the selected row and column. The device pages cover platform-specific feature gates; the scenario pages link the skills beside each crossover.

| Device | First skills | Scenario | First skills |
|---|---|---|---|
| [D1 · x86][D1] | [x86 CPU], [Matmul], [Tuning], [Attention] | [S1 · Decode][S1] | [Speculation], [Async], [Matmul] |
| [D2 · PCIe + host][D2] | [x86 CPU], [MoE], [OS I/O], [Memory] | [S2 · MoE][S2] | [MoE], [Matmul], [OS I/O] |
| [D3 · CUDA][D3] | [CUDA ISA], [CUDA graphs], [Collectives] | [S3 · Multimodal][S3] | [Multimodal], [Arenas], [Prefix], [NPU] |
| [D4 · Metal][D4] | [Metal kernels], [Metal residency], [KV] | [S4 · Long context][S4] | [Attention], [Recurrent], [KV] |
| [D5 · HIP / Vulkan][D5] | [AMD kernels], [Vulkan], [KV] | [S5 · Agent work][S5] | [Agents], [Prefix], [Memory] |
| [D6 · Xe2 / WebGPU][D6] | [Xe2 and WebGPU], [Attention], [Async] | [S6 · Models / LoRA][S6] | [Multi-model], [Memory], [Arenas] |
| [D7 · NPU / ARM][D7] | [NPU], [ARM kernels], [Arenas] | [S7 · Lifecycle / Serving][S7] | [Bring-up], [Text I/O], [RoPE], [Calibration], [Serving], [P/D], [Grammar], [Embeddings] |
| [D8 · RISC-V][D8] | [RISC-V](riscv-rvv-and-ime-checklist.md), [Matmul], [Tuning] | All | [Verification] |

**Compare like for like.** Record the target ISA and shipped codegen, cold microbench, teacher-forced cosine/norm/tail-KL, and cold/warm ABBA serving results at fixed quality and memory budget. Use TTFT (time to first token), TPOT (time per output token), throughput, and peak/backed bytes as separate metrics. Apply `G9` for cache identity, `G10` for tool-loop fairness, `G11` for sleep/wake and state bridging, `G12` for x86-64 ISA/CCD/hybrid-MoE compliance, `G13` for Apple Silicon UMA residency, NAX TF32 bias & MoE `[64, 4E)` regime compliance, `G14` for multimodal vision/audio/PLE disaggregation & coordinate-safe pruning, `G15` for text I/O & template parity, `G16` for Day-0 golden model parity (`diff_inference_trace.py`), `G17` for RoPE layout & FP64 phase precision, `G18` for offline calibration & Pareto BPW mixing, `G19` for serving credit admission & 5-state fence drain, `G20` for 40-rule untrusted container hardening (`safetensors_header_fuzz.py`), and `G21` for cluster `P/D` & `E/P/D` wire goodput & lease parity; see [Verification].

[D1]: by-device.md#d1-x86-64-cpus
[D1a]: by-device.md#d1a-intel-xeon-amx-spr--emr--gnr
[D1b]: by-device.md#d1b-amd-epyc--ryzen-zen-4--zen-5
[D1c]: by-device.md#d1c-intel-client-hybrid-pe-alder--raptor--arrow-lake
[D2]: by-device.md#d2-discrete-pcie-gpu--x86-64-host-vram--model
[D3]: by-device.md#d3-nvidia-cuda
[D4]: by-device.md#d4-apple-silicon-unified-memory
[D5]: by-device.md#d5-amd-rocmhip-and-zero-rocm-vulkan-14
[D6]: by-device.md#d6-intel-xe2-syclesimd-and-browser-webgpu-wasm32
[D7]: by-device.md#d7-mobile-npu--armv9-cpu-android--ios--edge
[D8]: by-device.md#d8-risc-v-cpus-rvv-10-and-spacemit-ime1ime2
[S1]: by-scenario.md#s1-single-stream-low-latency-decode-bs1-speculative--zero-bubble
[S2]: by-scenario.md#s2-sparse-moe-in-vram-hybrid-gpu--x86-ddr5-three-tier-nvme
[S3]: by-scenario.md#s3-multimodal-vlm-vision-audio-plen-gram-tables
[S4]: by-scenario.md#s4-long-context-32k1m-and-hybrid-recurrent--sparse-attention
[S5]: by-scenario.md#s5-multi-agent-tool-use-dags-and-think-reasoning
[S6]: by-scenario.md#s6-multi-model-and-multi-lora-serving
[S7]: by-scenario.md#s7-model-lifecycle-calibration-serving-pd-disaggregation-grammars-and-embeddings
[Agents]: ../../skills/common/multi-agent-program-scheduling-and-tool-wait-kv/SKILL.md
[AMD kernels]: ../../skills/platforms/amd-rocm-hip/rdna-cdna-wmma-and-vgpr-discipline/SKILL.md
[Arenas]: ../../skills/common/liveness-safe-graph-fusion-and-arenas/SKILL.md
[ARM kernels]: ../../skills/platforms/mobile-npu-arm-cpu/arm-kleidiai-sme-sve-and-big-little-scheduling/SKILL.md
[Async]: ../../skills/common/zero-bubble-async-pipeline-and-sampling/SKILL.md
[Atlas]: ../../skills/router/references/model-architecture-to-engine-atlas.md
[Attention]: ../../skills/common/attention-kernel-scheduling-and-split-kv/SKILL.md
[Bring-up]: ../../skills/common/new-model-bring-up-and-golden-parity/SKILL.md
[BuildOrder]: ../../skills/router/references/runtime-subsystem-map-and-build-order.md
[Calibration]: ../../skills/common/offline-quantization-and-calibration/SKILL.md
[Collectives]: ../../skills/platforms/cuda-nvidia/sub-20us-pcie-roce-and-nvswitch-collectives/SKILL.md
[CUDA graphs]: ../../skills/platforms/cuda-nvidia/cuda-graphs-pdl-and-virtual-kv/SKILL.md
[CUDA ISA]: ../../skills/platforms/cuda-nvidia/blackwell-sm100-vs-sm120-kernels/SKILL.md
[Embeddings]: ../../skills/common/embedding-rerank-and-pooling-serving/SKILL.md
[Grammar]: ../../skills/common/constrained-decoding-and-logit-processors/SKILL.md
[Kernel101]: ../../skills/router/references/kernel-engineering-101.md
[KV]: ../../skills/common/kv-quantization-and-tail-accuracy/SKILL.md
[Matmul]: ../../skills/common/m-regime-matmul-and-quant-ladders/SKILL.md
[Memory]: ../../skills/common/memory-arbitration-elastic-kv-and-expert-tiering/SKILL.md
[Metal kernels]: ../../skills/platforms/apple-silicon-metal/metal-simdgroup-nax-and-quant-kernels/SKILL.md
[Metal residency]: ../../skills/platforms/apple-silicon-metal/unified-memory-residency-and-command-encoders/SKILL.md
[MoE]: ../../skills/common/moe-routing-and-out-of-core-streaming/SKILL.md
[Multi-model]: ../../skills/common/multi-model-residency-lora-and-sleep-wake/SKILL.md
[Multimodal]: ../../skills/common/multimodal-vision-audio-and-ple-disaggregation/SKILL.md
[NPU]: ../../skills/platforms/mobile-npu-arm-cpu/heterogeneous-npu-disaggregation-and-zero-copy/SKILL.md
[OS I/O]: ../../skills/platforms/host-os-storage-io/tiered-nvme-uma-and-os-vm-streaming/SKILL.md
[P/D]: ../../skills/common/cluster-pd-and-epd-disaggregation/SKILL.md
[Prefix]: ../../skills/common/radix-kv-prefix-and-swa-caching/SKILL.md
[Primer]: ../../skills/router/references/genai-perf-primer-for-novices.md
[Recurrent]: ../../skills/common/hybrid-recurrent-and-sparse-attention/SKILL.md
[RoPE]: ../../skills/common/positional-encoding-and-numerical-stability/SKILL.md
[Router]: ../../skills/router/SKILL.md
[Serving]: ../../skills/common/serving-loop-admission-and-request-lifetimes/SKILL.md
[Speculation]: ../../skills/common/adaptive-speculative-decoding/SKILL.md
[Text I/O]: ../../skills/common/tokenizer-template-and-streaming-text-io/SKILL.md
[Tuning]: ../../skills/common/determinism-batch-invariance-and-autotuning/SKILL.md
[Verification]: ../../skills/common/five-gate-verification-and-negative-results/SKILL.md
[Vulkan]: ../../skills/platforms/vulkan-intel-xpu-webgpu/vulkan-coopmat-command-batching-and-tp/SKILL.md
[Worksheet]: ../../skills/router/references/capacity-and-roofline-feasibility-worksheet.md
[x86 CPU]: ../../skills/platforms/x86-cpu/x86-avx512-amx-numa-and-hybrid-moe/SKILL.md
[Xe2 and WebGPU]: ../../skills/platforms/vulkan-intel-xpu-webgpu/intel-xe2-sycl-and-webgpu-streaming/SKILL.md
