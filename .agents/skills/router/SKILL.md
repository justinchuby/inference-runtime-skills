---
name: router
description: Classify LLM/VLM/audio inference bottlenecks, auto-detect hardware ISA and UMA memory quadrant, and dispatch to the exact Common + Platform optimization skill pair and Beyond-SOTA composite recipe.
surprise_score: 1.0
surprise_tier: 1
effectiveness_score: 2.3
effectiveness_tier: 1
---

# router — Hardware, UMA Quadrant & Bottleneck Decision Router

## When to Use

Load this skill **first** whenever optimizing, profiling, porting, or auditing an inference runtime across the **14-engine synthesis** (`TensorRT-Edge-LLM`, `TensorFold`, `llama.cpp`, `mlx-lm`, `mlx`, `LiteRT-LM`, `SGLang`, `vLLM`, `FlashInfer`, `ExecuTorch`, `trymirai/uzu`, `Basalt`, `Strata`/`RustingStrata`, and `magnitudedev/magnitude`) when the bottleneck class or `(vendor, driver, UMA, arch)` trap is not yet isolated.

- Run `python scripts/route.py --vendor <v> --driver <d> --uma <u...> --arch <a> --model-features <f> --os <os> --symptom <s>` (or live host probe `python skills/router/scripts/detect_hardware_and_runtime.py --symptom <class>`) to emit the exact `skills/common/*` + `skills/platforms/*` load order across all **27 skills** (`1` Router + `14` Common + `12` Platform across `7` tracks), annotated with both `surprise_score` and `effectiveness_score`.
- Consult [references/beyond-sota-composites.md](references/beyond-sota-composites.md), [docs/cross-pollination/wave3-14-runtime-synthesis.md](../../../docs/cross-pollination/wave3-14-runtime-synthesis.md), [docs/cross-pollination/multi-agent-and-multi-model-serving.md](../../../docs/cross-pollination/multi-agent-and-multi-model-serving.md), [docs/cross-pollination/x86-cpu-moe-and-multimodal-synthesis.md](../../../docs/cross-pollination/x86-cpu-moe-and-multimodal-synthesis.md), [docs/cross-pollination/mlx-metal-moe-and-multimodal-synthesis.md](../../../docs/cross-pollination/mlx-metal-moe-and-multimodal-synthesis.md), and [docs/checklists/README.md](../../../docs/checklists/README.md) for cross-runtime composites (`D1..D9`) and Device × Scenario checklists.
- Visual decision trees live in [docs/diagrams/README.md](../../../docs/diagrams/README.md) and canonical verification gates (`G1–G13`) in [master-negative-result-ledger.md](../../../skills/common/five-gate-verification-and-negative-results/references/master-negative-result-ledger.md).

## Quantitative Crossovers & Equations

### 1. Roofline & Interval-Union Law (Bound Before Building)

$$\text{GPU Busy} = \left|\bigcup_{s} [t_{\text{start}, s}, t_{\text{end}, s}]\right|, \qquad \text{Bubble Fraction} = \frac{T_{\text{wall}} - \text{GPU Busy}}{T_{\text{wall}}}$$

- **Launch/Sync Bound**: $\text{Bubble Fraction} > 0.10 \implies$ fix host overlap & graphs/encoders **before** touching kernel math.
- **Bandwidth Ceiling**: If a kernel hits $\ge 80\%$ peak DRAM/HBM BW and takes fraction $f$ of step time, any math/schedule rewrite without reducing **bytes moved** caps end-to-end gain at $< 0.20 \cdot f$.

### 2. Six Universal Runtime Crossovers

| Axis | Threshold / Crossover | Route To |
|---|---|---|
| **Dense / Quantized $M$-Regime** | $M=1$ GEMV $\to$ $M \in [2,24]$ small-tile MMA $\to$ $M \in [17,128]$ split-$K$ / `32x32` $\to$ $M > 128$ TMA/NAX/Stream-K | [m-regime-matmul-and-quant-ladders](../../../skills/common/m-regime-matmul-and-quant-ladders/SKILL.md) |
| **Speculative Drafter** | $\bar{\alpha} \ge 0.72 \implies$ EAGLE-3/4 + DDTree; $\bar{\alpha} < 0.72 \implies$ 1-pass `DFlash2`; $c \ge 32$ or $\tau_{\text{EMA}} < 1.35 \implies$ bypass | [adaptive-speculative-decoding](../../../skills/common/adaptive-speculative-decoding/SKILL.md) |
| **Hybrid Recurrent + Sparse** | Non-trimmable GDN/SSM $\implies$ read-only ancestor-masked verify + `fill(0)`; Skip-Softmax only if $r = m/s < 0.30$; MLA absorb at $L=1$ | [hybrid-recurrent-and-sparse-attention](../../../skills/common/hybrid-recurrent-and-sparse-attention/SKILL.md) |
| **MoE Token Routing** | $N_{\text{routed}} = B \cdot L \cdot k < 16 \implies$ unsorted resident grid; $16 \dots 64 \implies$ `N24/48/72/80` wave tile; $\ge 64 \implies$ expert sort + dedup | [moe-routing-and-out-of-core-streaming](../../../skills/common/moe-routing-and-out-of-core-streaming/SKILL.md) |
| **4-Quadrant UMA Memory** | **Q1 Apple**: `mmap` + $\le 32$ `MTLResidencySet`; **Q2 Linux/Win iGPU (`Strix Halo`/Arc)**: **disable `mmap`**; **Q3 Orin/Thor**: `cudaMalloc` + `fread`; **Q4 Mobile NPU**: 3-arena + `AHardwareBuffer` | [liveness-safe-graph-fusion-and-arenas](../../../skills/common/liveness-safe-graph-fusion-and-arenas/SKILL.md) |
| **Multi-GPU Collectives** | Payload $\le 256\text{ KB}$ decode `AllReduce`: NCCL-free `64 B` cache-line tokens / `multimem.red` / TB5 `jaccl` (`< 20 µs`) + symmetric `T_wire` rounding | [sub-20us-pcie-roce-and-nvswitch-collectives](../../../skills/platforms/cuda-nvidia/sub-20us-pcie-roce-and-nvswitch-collectives/SKILL.md) |

## Step-by-Step Optimization Recipe

1. **Route via Multi-Dimensional `(vendor, driver, UMA, arch, features, os, symptom)` CLI**:
   ```bash
   # Multi-dimensional programmatic router across all 26 skills
   python scripts/route.py --vendor amd --driver vulkan --uma --arch gfx1151 \
     --model-features moe,kv-quant --os linux --symptom capacity

   # Or probe live host hardware / simulate presets
   python skills/router/scripts/detect_hardware_and_runtime.py --symptom bw
   python skills/router/scripts/detect_hardware_and_runtime.py --simulate jetson-thor --symptom speculative --json
   ```
   Choose `--symptom` from observed profiler signals (`bw`, `launch`, `compute`, `capacity`, `cold-start`, or domain shortcuts `speculative`, `moe`, `hybrid`, `kv-quant`, `attention`, `memory-arbiter`, `determinism`, `io-streaming`, `tp`, `accuracy`, `multi-agent`, `tool-wait`, `multi-model`, `lora-skew`, `multi-tenant-leak`).
2. **Load the Matching Common Skill (`skills/common/*` — 14 Skills)**:
   - Kernel math / `calibrate:` $M$-dispatch / `W4A4` decode ban: [m-regime-matmul-and-quant-ladders](../../../skills/common/m-regime-matmul-and-quant-ladders/SKILL.md)
   - Speculative decoding + MoE $U(m)$ coupon-collector penalty: [adaptive-speculative-decoding](../../../skills/common/adaptive-speculative-decoding/SKILL.md)
   - Hybrid GDN/Mamba2 (`TreeVerify`, `GdnHeadPairing`, `Cache Bridge`): [hybrid-recurrent-and-sparse-attention](../../../skills/common/hybrid-recurrent-and-sparse-attention/SKILL.md)
   - Prefix radix / 3-probe `<think>` compaction / chained isolation keys: [radix-kv-prefix-and-swa-caching](../../../skills/common/radix-kv-prefix-and-swa-caching/SKILL.md)
   - KKT `s/B` memory arbitration (`ExpertBank <-> KV <-> Prefix <-> Sleep`): [memory-arbitration-elastic-kv-and-expert-tiering](../../../skills/common/memory-arbitration-elastic-kv-and-expert-tiering/SKILL.md)
   - Rotated KV quant (`SealKV`, `RHT`+`log2(v_scale)`, capability KV router, Gate `G3`): [kv-quantization-and-tail-accuracy](../../../skills/common/kv-quantization-and-tail-accuracy/SKILL.md)
   - `VEC` vs Tensor Core GQA crossover, Split-KV, `LSA` zero-mat indexer: [attention-kernel-scheduling-and-split-kv](../../../skills/common/attention-kernel-scheduling-and-split-kv/SKILL.md)
   - Async step $t+1$ overlap / Gumbel-rejection `UnifiedSampling`: [zero-bubble-async-pipeline-and-sampling](../../../skills/common/zero-bubble-async-pipeline-and-sampling/SKILL.md)
   - MoE routing (`Mixed(1+K+F)`, `MonoMoE SwapAB`, `BW_shared`): [moe-routing-and-out-of-core-streaming](../../../skills/common/moe-routing-and-out-of-core-streaming/SKILL.md)
   - Two-phase graph fusion / `alloc_dep` / startup arenas: [liveness-safe-graph-fusion-and-arenas](../../../skills/common/liveness-safe-graph-fusion-and-arenas/SKILL.md)
   - Associative `int32` Split-K determinism, `alpha=8` autotuning & bit-unpack ALU: [determinism-batch-invariance-and-autotuning](../../../skills/common/determinism-batch-invariance-and-autotuning/SKILL.md)
   - 5-Gate contract + canonical `dual_accuracy_gate.py` tiers + `G9..G11`: [five-gate-verification-and-negative-results](../../../skills/common/five-gate-verification-and-negative-results/SKILL.md)
   - Multi-agent `PLAS` DAG scheduling, Soft-Hold/Offload KV, CoW + `Cascade`, `CacheBlend`: [multi-agent-program-scheduling-and-tool-wait-kv](../../../skills/common/multi-agent-program-scheduling-and-tool-wait-kv/SKILL.md)
   - Rank-bucketed Multi-LoRA, VA-preserving VMM sleep/wake, `GDSF`, `Bridge-then-Heal`: [multi-model-residency-lora-and-sleep-wake](../../../skills/common/multi-model-residency-lora-and-sleep-wake/SKILL.md)
3. **Compose the Target Platform Skill (`skills/platforms/<track>/*` — 12 Skills across 7 Tracks)**:
   - **NVIDIA CUDA**: [blackwell-sm100-vs-sm120-kernels](../../../skills/platforms/cuda-nvidia/blackwell-sm100-vs-sm120-kernels/SKILL.md), [cuda-graphs-pdl-and-virtual-kv](../../../skills/platforms/cuda-nvidia/cuda-graphs-pdl-and-virtual-kv/SKILL.md), [sub-20us-pcie-roce-and-nvswitch-collectives](../../../skills/platforms/cuda-nvidia/sub-20us-pcie-roce-and-nvswitch-collectives/SKILL.md)
   - **Apple Silicon Metal**: [metal-simdgroup-nax-and-quant-kernels](../../../skills/platforms/apple-silicon-metal/metal-simdgroup-nax-and-quant-kernels/SKILL.md), [unified-memory-residency-and-command-encoders](../../../skills/platforms/apple-silicon-metal/unified-memory-residency-and-command-encoders/SKILL.md)
   - **AMD ROCm / HIP**: [rdna-cdna-wmma-and-vgpr-discipline](../../../skills/platforms/amd-rocm-hip/rdna-cdna-wmma-and-vgpr-discipline/SKILL.md)
   - **Vulkan / Intel Xe2 / WebGPU**: [vulkan-coopmat-command-batching-and-tp](../../../skills/platforms/vulkan-intel-xpu-webgpu/vulkan-coopmat-command-batching-and-tp/SKILL.md), [intel-xe2-sycl-and-webgpu-streaming](../../../skills/platforms/vulkan-intel-xpu-webgpu/intel-xe2-sycl-and-webgpu-streaming/SKILL.md)
   - **Mobile NPU & ARM CPU**: [heterogeneous-npu-disaggregation-and-zero-copy](../../../skills/platforms/mobile-npu-arm-cpu/heterogeneous-npu-disaggregation-and-zero-copy/SKILL.md), [arm-kleidiai-sme-sve-and-big-little-scheduling](../../../skills/platforms/mobile-npu-arm-cpu/arm-kleidiai-sme-sve-and-big-little-scheduling/SKILL.md)
   - **Host OS & Storage I/O**: [tiered-nvme-uma-and-os-vm-streaming](../../../skills/platforms/host-os-storage-io/tiered-nvme-uma-and-os-vm-streaming/SKILL.md)
   - **x86-64 CPU, MoE & Multimodal**: [x86-avx512-amx-numa-and-hybrid-moe](../../../skills/platforms/x86-cpu/x86-avx512-amx-numa-and-hybrid-moe/SKILL.md)
4. **Apply Cross-Runtime Composites & Verify**:
   - Check [references/beyond-sota-composites.md](references/beyond-sota-composites.md) for synergistic server $\leftrightarrow$ edge combinations and Chimera `D1..D8`.
   - Enforce all 5 gates in [five-gate-verification-and-negative-results](../../../skills/common/five-gate-verification-and-negative-results/SKILL.md).

## Cross-Engine Evidence

- **NVIDIA TensorRT-Edge-LLM + SGLang + vLLM**: Combining `NVFP4`/`W4A16`, `DFlash2`/`DDTree`, zero-clone GDN tree verify, and zero-bubble `FutureMap` delivers **6.4×–18.97×** end-to-end throughput gains ([docs/cross-pollination/master-blueprint.md](../../../docs/cross-pollination/master-blueprint.md)).
- **llama.cpp + MLX + TensorFold + LiteRT-LM + ExecuTorch**: Converged independently on 4-tier $M$-dispatch, `alloc_dep` view safety, 4-Quadrant UMA rules, and $O(V)$ threshold-pruned sampling across CUDA, Metal, ROCm, Vulkan, SYCL, NPU, and ARM SME/KleidiAI ([docs/forensics/README.md](../../../docs/forensics/README.md)).

## Anti-Patterns & Reverted Traps

- **Optimizing Kernel Math While Launch- or Sync-Bound**: Rewriting GEMV for `+10%` kernel speed while Python/driver sync bubbles consume `35%` of wall time yields `< 3%` E2E movement.
- **Treating Brand Names ("Blackwell", "Unified Memory", "ARMv9") as Uniform Targets**: Applying `SM100` `tcgen05` to `SM120` GeForce, Apple `mmap` assumptions to Linux `Strix Halo` iGPUs, or logical core counts to shared ARM SME `SMCU` units causes immediate failures or `2–50×` regressions.
- **Accepting Single-Layer Warm Microbenchmarks or Single-Metric Cosine Checks**: Always require cold/warm multi-layer ABBA serving benchmarks and dual `cosine + norm_ratio` verification.

## Verification Contract

1. Run `python scripts/route.py --self-test` and `python skills/router/scripts/detect_hardware_and_runtime.py --self-test` before selecting kernels or allocator strategies:
   ```bash
   python scripts/route.py --self-test
   python skills/router/scripts/detect_hardware_and_runtime.py --self-test
   python scripts/validate_repo.py
   ```
2. Record pre-change interval-union GPU/CPU/NPU busy time and peak RSS baseline (never attach multi-pass `ncu` to a live full-model unified-memory server on Q3 Tegra/Thor or Q2 Spark).
3. Require every downstream code change to pass all 5 gates in [five-gate-verification-and-negative-results](../../../skills/common/five-gate-verification-and-negative-results/SKILL.md) using canonical `dual_accuracy_gate.py --tier {lossless,quantized,aggressive_lowbit}` before merge.
