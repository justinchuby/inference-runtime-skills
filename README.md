# inference-runtime-skills

State-of-the-art LLM, VLM, audio, and multimodal inference runtime optimization skills distilled from forensic commit-history, tip-of-`main` source audits, and `Claude Opus 5.5` adversarial review across **14 production engines** (`28` skills: `1` Router + `15` Common + `12` Platform across `7` platform tracks), paired with a **[Novice GenAI Performance Primer](skills/router/references/genai-perf-primer-for-novices.md)**, **[Device × Scenario Best-Practice Checklists (`docs/checklists/`)](docs/checklists/README.md)**, **[Modern Attention & Sparse Indexers Guide](docs/checklists/modern-attentions-and-sparse-indexers.md)**, **[Compiler & Shader Flags Playbook](docs/checklists/compiler-and-shader-flags.md)**, **[Hardware Caching & Alignment Playbook](docs/checklists/hardware-caching-and-alignment.md)**, and **[Profiling & Timing Pitfalls Playbook](docs/checklists/profiling-and-timing-pitfalls.md)**.

Every skill in this repository is an executable engineering playbook backed by concrete commit SHAs, roof-line crossover equations, hardware micro-architectural invariants, runnable stdlib Python diagnostic scripts, and documented reverted traps ("what failed in production and why").

---

## Architecture: Common Principles × Platform Execution

Inference optimization fails in two predictable ways: applying generic high-level advice that violates target ISA/driver physics, or writing hyper-specialized kernels whose gains are erased by host bubbles, cache eviction, or broken speculative acceptance.

This suite separates **algorithmic & runtime laws** from **hardware/ISA/driver physics** using **progressive disclosure**: every `SKILL.md` is strictly bounded (`50–320` lines, `<= 3,500` est tokens) around novice-accessible **"What & How-To"** execution, while self-contained `references/*.md` playbooks (`>= 120` lines each) and `docs/` preserve exhaustive commit tables, derivations, and 14-engine forensics so coding agents never suffer context bloat:

```mermaid
flowchart TD
    Profile["1. Classify Bottleneck via AGENTS.md / scripts/route.py<br/>(BW vs Launch/Sync vs Compute vs Capacity vs Cold-Start vs Multi-Agent/Model)"]
    Common["2. Load Common Skill (skills/common/* — 15 skills)<br/>Cross-engine crossover equations, invariants & advisor scripts"]
    Platform["3. Compose Platform Skill (skills/platforms/&lt;target&gt;/* — 12 skills)<br/>ISA tile shapes, residency APIs, OS I/O, driver & compiler traps"]
    Gate["4. Execute Verification Contract (Gates 1-5 + G9-G14)<br/>(ISA/SASS PDL Audit -> Cold-LLC Microbench -> Dual/Tail-KL Accuracy -> ABBA Serve -> Receipt)"]
    Forensics["docs/forensics/*, docs/cross-pollination/* & docs/checklists/*<br/>Commit + Tip-of-main provenance across 14 engines"]

    Profile --> Common --> Platform --> Gate
    Forensics -.-> Common
    Forensics -.-> Platform
```

1. **Decision Router ([`AGENTS.md`](AGENTS.md), [`skills/router/SKILL.md`](skills/router/SKILL.md), [`scripts/route.py`](scripts/route.py) & [`docs/checklists/`](docs/checklists/README.md))**: Programmatic multi-dimensional routing (`(vendor, driver, uma, arch, model_features, os, symptom)`) across all **28 skills**, the [Novice GenAI Performance Primer](skills/router/references/genai-perf-primer-for-novices.md), [Device × Scenario Checklists](docs/checklists/README.md), [Modern Attention & Sparse Indexers](docs/checklists/modern-attentions-and-sparse-indexers.md), [Compiler & Shader Flags](docs/checklists/compiler-and-shader-flags.md), [Hardware Caching & Alignment](docs/checklists/hardware-caching-and-alignment.md), [Profiling & Timing Pitfalls](docs/checklists/profiling-and-timing-pitfalls.md), and [Beyond-SOTA Composites + Chimera `D1..D10`](skills/router/references/beyond-sota-composites.md).
2. **Common Skills (`skills/common/` — 15 Skills)**: Hardware-agnostic engine-implementation playbooks covering $M$-regime matmul & quantization ladders, MoE-aware adaptive speculative decoding, hybrid recurrent/sparse attention (`TreeVerify`, `Cache Bridge`), radix/`<think>` KV lifecycle, KKT `s/B` memory arbitration (`ExpertBank <-> KV <-> Prefix <-> Sleep`), rotated KV quantization & Gate `G3` tail accuracy, attention Split-KV & `VEC`-vs-MMA scheduling, zero-bubble async pipelining & sorting-free sampling, MoE routing & out-of-core streaming, liveness-safe graph fusion, associative `int32` determinism + bit-unpack ALU cookbook, the 5-gate + `G9..G14` verification contract, **multi-agent `PLAS` DAG scheduling & tool-wait KV lifecycle**, **multi-model VA-preserving VMM sleep/wake, rank-bucketed Multi-LoRA & `GDSF` residency**, and **[multimodal vision/audio/TTS/PLE disaggregation (`multimodal_and_ple_advisor.py`)](skills/common/multimodal-vision-audio-and-ple-disaggregation/SKILL.md)**.
3. **Platform-Specific Skills (`skills/platforms/` — 12 Skills across 7 Tracks)**:
   - `skills/platforms/cuda-nvidia/` — Blackwell [`SM100/110` vs `SM120/121` + `%globaltimer` L2 pace](skills/platforms/cuda-nvidia/blackwell-sm100-vs-sm120-kernels/SKILL.md), [CUDA Graphs + SASS `ACQBULK` PDL audit + `cuMemMap`](skills/platforms/cuda-nvidia/cuda-graphs-pdl-and-virtual-kv/SKILL.md), and [sub-20 µs PCIe/RoCE/NVSwitch collectives + FTZ-safe Lamport](skills/platforms/cuda-nvidia/sub-20us-pcie-roce-and-nvswitch-collectives/SKILL.md).
   - `skills/platforms/apple-silicon-metal/` — [Metal `g13..g18` `qmv_mma`/`qmm_int_nax`, `[64, 4E)` MoE `MoeMega`, `.ll` AIR `igemm` + `>=64 B` `BypassL1L2`, and `RHT-INT8` `log2(v_scale)` `PV` (`apple_metal_mlx_and_uma_advisor.py`)](skills/platforms/apple-silicon-metal/metal-simdgroup-nax-and-quant-kernels/SKILL.md) and [`<=32` sharded `MTLResidencySet`s + default-on `100 ms`/`5 ms` keepalive, `3.02×` varlen ragged batching, `RangeSet<u64>` encoder, `LDAXR/WFE` & TB5 `jaccl`](skills/platforms/apple-silicon-metal/unified-memory-residency-and-command-encoders/SKILL.md).
   - `skills/platforms/amd-rocm-hip/` — [RDNA3/4 & CDNA3 INT8 WMMA, RDNA4 FP16 KV default, `64 MiB` `WeightArena` & VMM map-before-zero](skills/platforms/amd-rocm-hip/rdna-cdna-wmma-and-vgpr-discipline/SKILL.md).
   - `skills/platforms/vulkan-intel-xpu-webgpu/` — [Zero-ROCm RDNA3/Strix Halo Vulkan 1.4 `coopmat`, `(vendor, UMA, arch)` register rules & TDR-safe GPU loops](skills/platforms/vulkan-intel-xpu-webgpu/vulkan-coopmat-command-batching-and-tp/SKILL.md) plus [Intel Xe2 DPAS/SOA `Q2_K` & WebGPU streaming](skills/platforms/vulkan-intel-xpu-webgpu/intel-xe2-sycl-and-webgpu-streaming/SKILL.md).
   - `skills/platforms/mobile-npu-arm-cpu/` — [Disaggregated NPU prefill + storage-domain KV zero-point init + `AHardwareBuffer` zero-copy](skills/platforms/mobile-npu-arm-cpu/heterogeneous-npu-disaggregation-and-zero-copy/SKILL.md) plus [`smidr_el1` SME SMCU cap, `SME2` `base+2*nr` packer & 1-reg `vqtbl1q_s8`](skills/platforms/mobile-npu-arm-cpu/arm-kleidiai-sme-sve-and-big-little-scheduling/SKILL.md).
   - `skills/platforms/x86-cpu/` — [x86-64 `AVX2`/`AVX-VNNI`/`AVX-512`/`AMX` $M$-dispatch, `VPMADDUBSW` & `TILERELEASE` guards, Zen 4/5 CCD `GMI` span & `1.5 µs` barriers, $M_e^*$ + $L/(L+kR)$ hybrid GPU+x86 MoE, and `AMX-BF16` `ViT` + host `PLE`](skills/platforms/x86-cpu/x86-avx512-amx-numa-and-hybrid-moe/SKILL.md).
   - `skills/platforms/host-os-storage-io/` — [Geometric NVMe ramp, Linux `io_uring`, macOS `F_NOCACHE` `pread` (`5.07–7.43×`) & `100 ms` wire renewal, Windows WDDM/`WorkingSetLedger` & APST keepalive](skills/platforms/host-os-storage-io/tiered-nvme-uma-and-os-vm-streaming/SKILL.md).
4. **Forensic Provenance, Checklists & Visual Routers ([`docs/forensics/`](docs/forensics/README.md), [`docs/cross-pollination/`](docs/cross-pollination/README.md), [`docs/checklists/`](docs/checklists/README.md), [`docs/diagrams/`](docs/diagrams/README.md))**: 16 forensic & tip-of-`main` reports across 14 engines, 15 cross-runtime, `Opus 5.5`, surprise, effectiveness, & roadmap syntheses, Device × Scenario practitioner checklists + [Compiler & Shader Flags](docs/checklists/compiler-and-shader-flags.md) + [Modern Attention & Sparse Indexers](docs/checklists/modern-attentions-and-sparse-indexers.md), and 11 Mermaid architectural decision trees + 2 SVG rating dashboards.

---

## Expected vs. Surprising & Measured Effectiveness: 28-Skill Ratings

Independent evaluation passes rated all **28 skills** along two orthogonal axes — **Surprise** (`S1` conventional-wisdom reversal `35%`, `S2` undocumented silicon/compiler/OS behavior `25%`, `S3` algorithmic elegance `20%`, `S4` silent-trap blast radius `20%`) and **Measured Effectiveness** (`E1` typical end-to-end gain `35%`, `E2` peak bottleneck-regime gain `25%`, `E3` workload breadth `20%`, `E4` silent-failure prevention `20%`). Every `SKILL.md` frontmatter persists `surprise_score`, `surprise_tier`, `effectiveness_score`, and `effectiveness_tier`, backed by [`skills/surprise_scores.json`](skills/surprise_scores.json), [`docs/cross-pollination/skill-surprise-analysis.md`](docs/cross-pollination/skill-surprise-analysis.md), and [`docs/cross-pollination/skill-effectiveness-and-quadrant-analysis.md`](docs/cross-pollination/skill-effectiveness-and-quadrant-analysis.md):

![28-Skill Surprise vs Effectiveness Quadrant Dashboard](docs/diagrams/skill-surprise-vs-effectiveness.svg)

![28-Skill Surprise Distribution](docs/diagrams/skill-surprise-distribution.svg)

- **Surprise (`1.0–9.8 / 10`, mean `7.76`, median `8.1`, `12` Tier-4 skills)**: **Platform skills average `8.92`** (`10/12` in **Tier 4**, `mean S2 = 9.23` from undocumented ISA/compiler/OS behavior, including `x86-avx512-amx-numa-and-hybrid-moe` at `8.8`), **Common skills average `7.29`** (`n=15`, including `multimodal-vision-audio-and-ple-disaggregation` at `7.9`), and **`router` anchors `1.0`**.
- **Effectiveness (`2.3–9.1 / 10`, mean `7.40`, median `7.9`, `8` Tier-4 skills)**: Led by `m-regime-matmul-and-quant-ladders` (`9.1`), `adaptive-speculative-decoding` (`8.9`), `memory-arbitration-elastic-kv-and-expert-tiering` (`8.8`), `radix-kv-prefix-and-swa-caching` (`8.6`), and `tiered-nvme-uma-and-os-vm-streaming` (`8.5`), with `multimodal-vision-audio-and-ple-disaggregation` at `8.2` (`Rank #9`). Across all 28 skills `r = +0.651`, but **inside the high-surprise cohort (`S >= 7.5`, `n=22`) `r = -0.348`** — the most surprising silicon bugs (`ACQBULK` hoisting, `-0.0` Lamport deadlock) are narrow correctness guards rather than the broadest throughput levers.
- **4-Quadrant Portfolio (`S >= 7.5`, `E >= 7.5` cutoffs)**: **16 Hidden Goldmines** (counterintuitive *and* massive end-to-end throughput/capacity wins) · **2 Core Pillars** (expected fundamentals delivering the largest universal speedups: `m-regime-matmul-and-quant-ladders`, `radix-kv-prefix-and-swa-caching`) · **6 Subtle Traps & Guards** (surgical correctness/hardware-boundary skills) · **4 Foundations & Plumbing** (routing, async overlap, determinism, verification).

---

## Symptom-to-Skill Lookup Table

| Observed Symptom / Bottleneck | Primary Common Skill (`skills/common/`) | Target Platform Skill (`skills/platforms/`) | Key Diagnostic / Mechanism |
|---|---|---|---|
| **Small-batch (`M=2..24`) cliff** during speculative verify, MTP, or small concurrent batches | `m-regime-matmul-and-quant-ladders` | `cuda-nvidia/blackwell-sm100-vs-sm120-kernels`<br>`apple-silicon-metal/metal-simdgroup-nax-and-quant-kernels`<br>`amd-rocm-hip/rdna-cdna-wmma-and-vgpr-discipline` | Multi-tier dispatch (`GEMV -> small-tile MMA -> 32x32 -> Stream-K`); W4A16 decode vs W4A4 prefill on shared weights |
| **Speculative decoding slows down** on chat/reasoning or collapses at concurrency $c \ge 32$ | `adaptive-speculative-decoding` | `cuda-nvidia/cuda-graphs-pdl-and-virtual-kv`<br>`apple-silicon-metal/metal-simdgroup-nax-and-quant-kernels` | EAGLE-3/4 vs single-pass DFlash2 predictability crossover; DDTree LSE budget; EMA survival profitability gate |
| **Hybrid GDN / Mamba2 + Attention** corrupts state on tree verify, NaNs on reset, or regresses quality with sparse softmax | `hybrid-recurrent-and-sparse-attention` | `cuda-nvidia/blackwell-sm100-vs-sm120-kernels`<br>`apple-silicon-metal/metal-simdgroup-nax-and-quant-kernels`<br>`amd-rocm-hip/rdna-cdna-wmma-and-vgpr-discipline` | Read-only ancestor-masked recurrent verify; `fill(0)` reset law; softmax-mass-share gate $r = m/s < 0.3$; MLA `L==1` absorption |
| **Multi-turn agentic / `<think>` TTFT spikes** or KV cache OOM on long sliding-window + global layers | `radix-kv-prefix-and-swa-caching` | `cuda-nvidia/cuda-graphs-pdl-and-virtual-kv`<br>`mobile-npu-arm-cpu/heterogeneous-npu-disaggregation-and-zero-copy` | Bidirectional radix superset trim; `<think>` trace KV eviction; bounded SWA ring reclamation; Walsh-Hadamard KV rotation |
| **GPU idle bubbles between tokens**, high prefill VRAM spikes on 150K+ vocab, or slow Top-K/min-p/JSON grammar sampling | `zero-bubble-async-pipeline-and-sampling` | `apple-silicon-metal/unified-memory-residency-and-command-encoders`<br>`vulkan-intel-xpu-webgpu/intel-xe2-sycl-and-webgpu-streaming`<br>`mobile-npu-arm-cpu/arm-kleidiai-sme-sve-and-big-little-scheduling` | Host-ahead $t+1$ async queue (`FutureMap` / `async_eval`); 1-token prefill logit peel; $O(V)$ threshold-pruned sampling; UVA bitmasks |
| **MoE prefill/decode slow** or **model exceeds VRAM/RAM** causing `mmap` page-fault stalls | `moe-routing-and-out-of-core-streaming` | `cuda-nvidia/blackwell-sm100-vs-sm120-kernels`<br>`vulkan-intel-xpu-webgpu/vulkan-coopmat-command-batching-and-tp`<br>`mobile-npu-arm-cpu/heterogeneous-npu-disaggregation-and-zero-copy` | `B*L*top_k >= 64` expert sort crossover; broadcast quantize+scatter dedup; CLOCK/`ClassLRU` expert cache + `O_DIRECT`/`io_uring` |
| **2–3× startup RAM spike**, silent view corruption after fusion, or warm microbench wins losing in live multi-stream serving | `liveness-safe-graph-fusion-and-arenas` | `apple-silicon-metal/unified-memory-residency-and-command-encoders`<br>`mobile-npu-arm-cpu/heterogeneous-npu-disaggregation-and-zero-copy` | Two-phase structural + runtime fusion; `alloc_dep` liveness edges; in-place startup weight arena repack + `MADV_DONTNEED` |
| **Multi-GPU Tensor/Expert Parallelism** bottlenecked by 100–300 µs collective latency on decode | `liveness-safe-graph-fusion-and-arenas` | `cuda-nvidia/sub-20us-pcie-roce-and-nvswitch-collectives`<br>`apple-silicon-metal/unified-memory-residency-and-command-encoders`<br>`vulkan-intel-xpu-webgpu/vulkan-coopmat-command-batching-and-tp` | 64B cache-line arrival tokens + symmetric `T_wire` rounding; NVSwitch `multimem.red`; ConnectX-7 fused NVFP4+AR; TB5 `jaccl` RDMA |
| **30–70s NPU cold start**, Android LMKd kills, or ARM CPU multi-threading scaling negatively | `five-gate-verification-and-negative-results` | `mobile-npu-arm-cpu/heterogeneous-npu-disaggregation-and-zero-copy`<br>`mobile-npu-arm-cpu/arm-kleidiai-sme-sve-and-big-little-scheduling` | On-device NPU compile cache (`30x`); single-delegate arena drop (`-3 GB`); `smidr_el1` physical SME SMCU cap; prime/big core pinning |
| **KV vs Cached-Expert VRAM Thrash** or `context/2` prefix cache wipe on MoE serving | `memory-arbitration-elastic-kv-and-expert-tiering` | `host-os-storage-io/tiered-nvme-uma-and-os-vm-streaming`<br>`apple-silicon-metal/unified-memory-residency-and-command-encoders` | KKT shadow-price `s/B` arbiter (`memory_arbiter_advisor.py`); `PooledKv` 16B VMM cells; `KvElastic` 2 MiB cold-expert donation |
| **Quantized KV PPL / tool-JSON collapse** or `FP8` KV slower than FP16 on RDNA4 / Apple Metal | `kv-quantization-and-tail-accuracy` | `amd-rocm-hip/rdna-cdna-wmma-and-vgpr-discipline`<br>`apple-silicon-metal/metal-simdgroup-nax-and-quant-kernels` | Rotated `SealKV` (`lag=32 > W_verify`); RHT-INT8 + `log2(v_scale)` logit absorption; capability-gated KV router; Opus Gate `G3` |
| **Multi-agent tool-wait `14×` KV thrash**, greedy-LPM starvation, sub-agent fan-out BW waste, or cross-tenant prefix leak | `multi-agent-program-scheduling-and-tool-wait-kv` | `cuda-nvidia/cuda-graphs-pdl-and-virtual-kv`<br>`host-os-storage-io/tiered-nvme-uma-and-os-vm-streaming` | Soft-Hold + async host offload ($\rho < 1$); `PLAS` MLFQ + `W=64` LPM; CoW + `Cascade Attention`; `CacheBlend`; Gate `G9` salted keys |
| **Multi-model HBM thrash / CUDA Graph destroy**, cold-LoRA starvation, or `10–30 s` Scout$\to$Reasoner escalation stall | `multi-model-residency-lora-and-sleep-wake` | `cuda-nvidia/cuda-graphs-pdl-and-virtual-kv`<br>`host-os-storage-io/tiered-nvme-uma-and-os-vm-streaming` | Rank-bucketed Multi-LoRA + `LoRADrainer` + Cake MoE; VA-preserving VMM sleep/wake; `GDSF` eviction; `8-SM` Green Contexts; `Cache Bridge` |
| **Decode GQA Tensor Cores slower than scalar** or `O(N^2)` sparse-attention indexer OOM | `attention-kernel-scheduling-and-split-kv` | `cuda-nvidia/blackwell-sm100-vs-sm120-kernels`<br>`vulkan-intel-xpu-webgpu/vulkan-coopmat-command-batching-and-tp` | `VEC` vs MMA GQA crossover (`GQA > 4`); occupancy Split-KV; zero-materialization `LSA` indexer (`160x` lower VRAM) |
| **Non-deterministic outputs across batch sizes** or warm-L2 autotuner picks losing tiles | `determinism-batch-invariance-and-autotuning` | `cuda-nvidia/blackwell-sm100-vs-sm120-kernels`<br>`vulkan-intel-xpu-webgpu/vulkan-coopmat-command-batching-and-tp` | Associative `int32` Split-K + RNE no-FMA epilogue; `ROTATION_LAYERS = 4` cold-LLC autotuner + $\alpha=8$ noise yardstick |
| **x86-64 CPU decode/prefill underperforms**, hybrid GPU+x86 MoE stalls on PCIe/barriers, or CPU `ViT`/`PLE` starves LLM | `moe-routing-and-out-of-core-streaming` | `x86-cpu/x86-avx512-amx-numa-and-hybrid-moe`<br>`host-os-storage-io/tiered-nvme-uma-and-os-vm-streaming` | `AMX` `XCOMP_PERM` + `TILERELEASE` (`M >= M*_AMX`); Zen 4 `EVEX-256` & `GMI` CCD span; $M_e^*$ + $L/(L+kR)$ hybrid MoE; `AMX-BF16` `ViT` + host `PLE` |
| **VLM / Omni / Audio / Streaming TTS TTFT spikes**, multi-turn image re-encoding, or `28+ GB` PLE table OOM | `multimodal-vision-audio-and-ple-disaggregation` | `mobile-npu-arm-cpu/heterogeneous-npu-disaggregation-and-zero-copy`<br>`apple-silicon-metal/unified-memory-residency-and-command-encoders`<br>`x86-cpu/x86-avx512-amx-numa-and-hybrid-moe` | Salted `VisionFeatureCache` + lease eviction; bimodal phone ANE (`8×`) vs Mac GPU ViT; 3D-mRoPE DART pruning; chunked Whisper/Codec-AR overlap; host/SSD PLE gather + Gate `G14` |
| **Silent accuracy drift, PDL race, register spill, or benchmark noise** masquerading as a speedup | `five-gate-verification-and-negative-results` | `cuda-nvidia/cuda-graphs-pdl-and-virtual-kv`<br>`amd-rocm-hip/rdna-cdna-wmma-and-vgpr-discipline` | 5-Gate + `G9..G14` contract: SASS `ACQBULK` PDL audit, cold-LLC microbench, canonical `dual_accuracy_gate.py` tiers, ABBA serve |

---

## Runtime Coverage (14 Production Engines Analyzed)

Deep commit-history and tip-of-`main` forensics live in [`docs/forensics/`](docs/forensics/README.md), paired with 15 cross-runtime syntheses, `Claude Opus 5.5` adversarial & gap-roadmap audits, and Chimera `D1..D10` architectures in [`docs/cross-pollination/`](docs/cross-pollination/README.md) and 11 visual decision diagrams in [`docs/diagrams/`](docs/diagrams/README.md):

| Runtime / Repository | Analyzed Scope & History | Primary Hardware Targets | Signature Optimization Contributions Distilled |
|---|---|---|---|
| **[`NVIDIA/TensorRT-Edge-LLM`](docs/forensics/tensorrt-edge-llm.md)** | `v0.4.0` (`4e97b81f`) $\to$ post-`v0.12.1` (`e2ade51c`) + MLPerf `0.5.0`/`0.9.1` | Jetson Thor (`SM110`), DGX/RTX Spark (`SM121`), RTX 50 (`SM120`), B200 (`SM100`), Orin (`SM87`) | **18.97×** decode (`NVFP4` + `Domino`/`DFlash2` + `DDTree`), **6.4×** MLPerf Edge-Agentic (read-only GDN tree verify + snapshot reuse), `W2A16` 74B-in-24GB, zero-copy startup weight arena, GPU-free CuTe DSL AOT |
| **[`ashhart/TensorFold`](docs/forensics/tensorfold.md)** | `origin/main` @ `bc3a21ed7` + 116 ABBA receipts & 43-entry optimization ledger | CUDA (`SM80–121`), HIP (`gfx1030–1201`), Metal (`M1–M5` NAX), Vulkan, Intel `Xe2`, Hexagon | Strict `token_sha256` determinism across 5 invariants, 5-gate `tf-kernel-contract`, `16x128` small-$M$ tiles (**4.1×**), 0-bit-exact RDNA INT8 WMMA (**+44.8%**), CLOCK expert streaming, cold vs warm L2 tile paradox |
| **[`ggml-org/llama.cpp` & `ggml`](docs/forensics/llama-cpp.md)** | 13,180+ commits through `4f70dda5` | x86 AVX-512/AMX, ARM NEON/SVE/SME, CUDA/HIP, Metal 3/4, Vulkan `coopmat`, SYCL, Hexagon, OpenVINO | `block_q8_K.bsums` zero-point hoisting, 4-tier `MMVQ -> MMQ-few -> MMQ -> MMF`, macOS `F_NOCACHE` MoE spill (**5.07–7.43×** `#34226`), Metal `F8_E4M3` (`#33533` **75.6×** fallback elim + **+30.8%** 512B LUT), 2-phase fusion + `alloc_dep` |
| **[`ml-explore/mlx-lm`](docs/forensics/mlx-lm.md)** | 1,006 commits through `3c5fda5c` (+ pre-split `mlx-examples`) | Apple Silicon (`M1–M5` Ultra, single-node & TB5 cluster) | Double-buffered `mx.async_eval` zero-bubble loop, 1-token prefill logit peel, `fp32` promotion guard (**35×**), DSA `blocked_topk` + absorbed MLA (**3.69×**, `-51 GB`), trimmable/checkpointed hybrid radix cache |
| **[`ml-explore/mlx` (Core)](docs/forensics/mlx-core.md)** | `origin/main` @ `c22548bf9` | Apple Metal (`M1–M6` NAX) & CUDA (`SM70–SM121` / Spark) | Sharded `MTLResidencySet` (**56.3×** @ 512 GB), `qmv_mma`/`qmv_nax` $M \in [3,16]$ (**3.4×**), `32x32` small-$M$ Steel GEMM, untracked persistent command encoder, TB5 `jaccl` RDMA (**8.9 µs**), `cudaMallocAsync` split (**7.9×**) |
| **[`google-ai-edge/LiteRT-LM`](docs/forensics/litert-lm.md)** | 3,425 commits through `71edb0efa` | QNN HTP, NeuroPilot, EdgeTPU, CoreAI, OpenVINO, OpenCL/Vulkan/Metal/WebGPU, ARM CPU | On-device NPU compile cache (**30×** cold start), single-delegate `-3 GB` RAM drop, metadata-gated NEON HW ring-KV/PLE, Highway SIMD pruned Top-K (**4.8×**), ARM64 `WFE` event wait, WebGPU `EM_ASYNC_JS` `mapAsync` |
| **[`sgl-project/sglang`](docs/forensics/sota-ecosystem.md)** | GitHub commit/PR history through late 2026 | NVIDIA H100/B200/GB200, AMD MI300X, multi-node RDMA/NVSwitch | Threadless dual-stream overlap (`FutureMap` GPU slot relay), 3-graph zero-sync MTP/DFlashSpec-V2, `HiRadixCache` + NIXL decode-side prefix tree, Single-Batch Overlap (SBO) |
| **[`vllm-project/vllm`](docs/forensics/vllm-multi-agent-and-multi-model.md)** | GitHub V1 commit/PR history through late 2026 + `torch_memory_saver` | NVIDIA Hopper/Blackwell (`B200`/`B300`), ROCm, TPU, CPU | VA-preserving L1/L2 VMM sleep/wake (`cudagraph_scratch` unmap), `-1` sentinel Multi-LoRA + immutable KV keys, `KVConnector` async offload, adaptive speculation + UVA grammar bitmasks |
| **[`flashinfer-ai/flashinfer`](docs/forensics/sota-ecosystem.md)** | GitHub commit/PR history through late 2026 | NVIDIA SM80–SM100/SM120 | Cascade Attention online-LSE `merge_states`, Cake joint `(adapter, expert)` MoE LoRA (**1.65×**), 8-SM Green Contexts, absorbed MLA 2-CTA cluster (**2.82 TB/s**), persistent MegaMoE |
| **[`pytorch/executorch`](docs/forensics/sota-ecosystem.md)** | GitHub commit/PR history through `v0.7.8` / late 2026 | Android/iOS ARM KleidiAI, Apple Metal/CoreML, Vulkan `coopmat`, Qualcomm Hexagon | Greedy-by-size AOT liveness arena packing (**-50% RSS**, zero-malloc execute), shared `Program` constant segment multi-model, SpinQuant `8da4w` KleidiAI (**2.6×** decode), `TQ4` codebook KV |
| **[`trymirai/uzu`](docs/forensics/uzu.md)** | Full Rust/Metal/Vulkan/CPU repository & commit forensics | Apple Silicon (`M1–M6` `.ll` AIR `agx3`), Qualcomm Adreno Vulkan, x86/ARM CPU | Direct `.ll` AIR `igemm16x16x16.fp` + `BypassL1L2=3`, Metal 4 `MTLHeapType::Placement` + `RangeSet<u64>`, RHT-INT8 + `log2(v_scale)` integer `PV` + FA-4 lazy rescale, subtree-masked WY `TreeVerify`, Gumbel-rejection `UnifiedSampling` |
| **[`Basalt` (`jesdga95` + `aesoteric-labs`)](docs/forensics/basalt.md)** | Dual-fork CUDA/UMA/MoE commit & kernel forensics | NVIDIA `SM80–SM121`, Windows WDDM, Linux `io_uring`, NVMe | `PooledKv::add_cells` (`0 B` idle VMM slots), `CellCache` ownership-bitmask CoW, SASS `ACQBULK` PDL taint audit, 4-boundary semantic `<think>` checkpoints + live `</think>` latch, `WorkingSetLedger` + APST keepalive |
| **[`Strata` & `RustingStrata`](docs/forensics/strata-and-rustingstrata.md)** | Full CUDA/HIP/Metal/Vulkan commit & tip-of-`main` forensics | CUDA, AMD RDNA4 (`gfx1201`), Apple M-series, Vulkan `coopmat2` | `KvElastic` 2 MiB cold-expert VMM donation (**5.27×–6.78×** @ 128K–262K), `SealKV` `lag=32 > W_verify`, capability-gated KV (`RDNA4 -17%` FP8 trap), `FP64` RoPE + $A \cdot S \cdot B$ GDN `Cache Bridge`, `.stratapc` NVMe prefix cache |
| **[`magnitudedev/magnitude` & `Seismic`](docs/forensics/magnitude.md)** | Full Rust/Vulkan/Metal/CUDA commit & tip-of-`main` forensics | RDNA3/`Strix Halo` Vulkan 1.4, Apple Metal, CUDA, Windows/Linux NVMe | KKT `s/B` shadow-price `serving_heap.rs` (`#389` observed-turn pricing), Laplace prefix worth $w_i$ + `forkable_at` (**59.4×** warm TTFT), zero-ROCm RDNA3/Strix Halo Vulkan `coopmat` (**632 vs 500 tok/s**), `100 ms` `MTLResidencySet` renewal |

---

## Installing Skills for Coding Agents

Skills follow the open `SKILL.md` directory convention (`<skill-name>/SKILL.md` + `references/` + `scripts/`), mirrored once in this repository under [`.agents/skills/`](.agents/skills/README.md). Use the cross-platform stdlib installer [`scripts/install_skills.py`](scripts/install_skills.py) to install either the full suite or selected skills into external target repositories or global agent folders (**GitHub Copilot**, **Claude Code**, and **OpenAI Codex**) across Linux, macOS, and Windows:

```bash
git clone https://github.com/justinchuby/inference-runtime-skills.git
cd inference-runtime-skills

# List all 28 Router, Common, and Platform skills (or route programmatically via scripts/route.py)
python scripts/install_skills.py --list
python scripts/route.py --vendor nvidia --driver cuda --arch sm120 --model-features moe,spec --symptom bw
python scripts/route.py --vendor apple --driver metal --uma --model-features vlm,ple --symptom ttft

# Option A: Install into an external target runtime repository (.github/skills, .claude/skills, .agents/skills)
python scripts/install_skills.py --target-repo /path/to/your-runtime --agent all

# Option B: Install globally (~/.copilot/skills, ~/.claude/skills, ~/.codex/skills)
python scripts/install_skills.py --global --agent all

# Option C: Install only specific skills
python scripts/install_skills.py --target-repo /path/to/your-runtime \
  --skill m-regime-matmul-and-quant-ladders \
  --skill blackwell-sm100-vs-sm120-kernels
```

> **Tip:** Copy [`AGENTS.md`](AGENTS.md) (or reference it from your runtime's root `AGENTS.md` / `CLAUDE.md`) so agents automatically route profiling symptoms to the right Common + Platform skill pair before writing code.

---

## Repository Validation & Integrity Tests

Every `SKILL.md`, relative link, heading anchor, and bundled Python CLI advisor/audit script is verified by [`scripts/validate_repo.py`](scripts/validate_repo.py) and [`tests/test_repo_integrity.py`](tests/test_repo_integrity.py) using only the Python 3.10+ standard library (plus `pytest` for unit tests):

```bash
# Validate all skill frontmatter, required sections, relative Markdown links/anchors, and script --help / --self-test
python scripts/validate_repo.py

# Run unit tests covering validator rules, edge cases, and live repository integrity
python -m pytest
```

