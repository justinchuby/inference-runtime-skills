---
name: router
description: Classify LLM/VLM/audio inference bottlenecks, auto-detect hardware ISA and UMA memory quadrant, and dispatch to the exact Common + Platform optimization skill pair and Beyond-SOTA composite recipe.
---

# router — Hardware, UMA Quadrant & Bottleneck Decision Router

## When to Use

Load this skill **first** whenever optimizing, profiling, porting, or auditing an inference runtime (`TensorRT-Edge-LLM`, `llama.cpp`, `MLX`, `vLLM`, `SGLang`, `LiteRT-LM`, `ExecuTorch`, `TensorFold`, or custom CUDA/HIP/Metal/Vulkan/SYCL/NPU/CPU engines) when the bottleneck class or hardware-specific trap is not yet isolated.

- Run `python skills/router/scripts/detect_hardware_and_runtime.py --symptom <class>` to probe host CPU/GPU/NPU capabilities, classify the **4-Quadrant UMA Memory Law**, and emit the exact `skills/common/*` + `skills/platforms/*` load order.
- Consult [references/beyond-sota-composites.md](references/beyond-sota-composites.md) when combining techniques across server and edge engines to surpass single-runtime SOTA.
- Visual decision trees live in [docs/diagrams/README.md](../../docs/diagrams/README.md) and the 10-engine synthesis in [docs/cross-pollination/master-blueprint.md](../../docs/cross-pollination/master-blueprint.md).

## Quantitative Crossovers & Equations

### 1. Roofline & Interval-Union Law (Bound Before Building)

$$\text{GPU Busy} = \left|\bigcup_{s} [t_{\text{start}, s}, t_{\text{end}, s}]\right|, \qquad \text{Bubble Fraction} = \frac{T_{\text{wall}} - \text{GPU Busy}}{T_{\text{wall}}}$$

- **Launch/Sync Bound**: $\text{Bubble Fraction} > 0.10 \implies$ fix host overlap & graphs/encoders **before** touching kernel math.
- **Bandwidth Ceiling**: If a kernel hits $\ge 80\%$ peak DRAM/HBM BW and takes fraction $f$ of step time, any math/schedule rewrite without reducing **bytes moved** caps end-to-end gain at $< 0.20 \cdot f$.

### 2. Six Universal Runtime Crossovers

| Axis | Threshold / Crossover | Route To |
|---|---|---|
| **Dense / Quantized $M$-Regime** | $M=1$ GEMV $\to$ $M \in [2,24]$ small-tile MMA $\to$ $M \in [17,128]$ split-$K$ / `32x32` $\to$ $M > 128$ TMA/NAX/Stream-K | [m-regime-matmul-and-quant-ladders](../common/m-regime-matmul-and-quant-ladders/SKILL.md) |
| **Speculative Drafter** | $\bar{\alpha} \ge 0.72 \implies$ EAGLE-3/4 + DDTree; $\bar{\alpha} < 0.72 \implies$ 1-pass `DFlash2`; $c \ge 32$ or $\tau_{\text{EMA}} < 1.35 \implies$ bypass | [adaptive-speculative-decoding](../common/adaptive-speculative-decoding/SKILL.md) |
| **Hybrid Recurrent + Sparse** | Non-trimmable GDN/SSM $\implies$ read-only ancestor-masked verify + `fill(0)`; Skip-Softmax only if $r = m/s < 0.30$; MLA absorb at $L=1$ | [hybrid-recurrent-and-sparse-attention](../common/hybrid-recurrent-and-sparse-attention/SKILL.md) |
| **MoE Token Routing** | $N_{\text{routed}} = B \cdot L \cdot k < 16 \implies$ unsorted resident grid; $16 \dots 64 \implies$ `N24/48/72/80` wave tile; $\ge 64 \implies$ expert sort + dedup | [moe-routing-and-out-of-core-streaming](../common/moe-routing-and-out-of-core-streaming/SKILL.md) |
| **4-Quadrant UMA Memory** | **Q1 Apple**: `mmap` + $\le 32$ `MTLResidencySet`; **Q2 Linux/Win iGPU (`Strix Halo`/Arc)**: **disable `mmap`**; **Q3 Orin/Thor**: `cudaMalloc` + `fread`; **Q4 Mobile NPU**: 3-arena + `AHardwareBuffer` | [liveness-safe-graph-fusion-and-arenas](../common/liveness-safe-graph-fusion-and-arenas/SKILL.md) |
| **Multi-GPU Collectives** | Payload $\le 256\text{ KB}$ decode `AllReduce`: NCCL-free `64 B` cache-line tokens / `multimem.red` / TB5 `jaccl` (`< 20 µs`) + symmetric `T_wire` rounding | [sub-20us-pcie-roce-and-nvswitch-collectives](../platforms/cuda-nvidia/sub-20us-pcie-roce-and-nvswitch-collectives/SKILL.md) |

## Step-by-Step Optimization Recipe

1. **Auto-Detect Hardware & Classify Bottleneck**:
   ```bash
   # Probe live host hardware, UMA quadrant, and prioritized skill pair
   python skills/router/scripts/detect_hardware_and_runtime.py --symptom bw

   # Or emit machine-readable JSON / simulate target deployment hardware
   python skills/router/scripts/detect_hardware_and_runtime.py --simulate jetson-thor --symptom speculative --json
   python skills/router/scripts/detect_hardware_and_runtime.py --simulate strix-halo --symptom moe
   ```
   Choose `--symptom` from observed profiler signals:
   - `bw`: DRAM/HBM read `> 65%` peak, math pipe `< 25%` SOL (`BS=1..4` decode, long-KV GQA/MLA).
   - `launch`: Timeline gaps `> 5–10 µs`, `.item()`/`cudaStreamSynchronize`/`mapAsync` stalls, high CPU driver overhead.
   - `compute`: Math pipe saturated or CTA grid `< 0.5 * N_SM` on prefill / speculative verify (`M=4..64`).
   - `capacity`: OS page faults, `MTLResidencySet` eviction cliff, `2×` `mmap` RSS spike, MoE > VRAM, or KV OOM.
   - `cold-start`: `> 10 s` NPU compilation, PTX driver JIT hang, or startup weight repack spike.
   - Domain shortcuts: `speculative`, `moe`, `hybrid`, `tp`, `accuracy`.
2. **Load Exactly One Common Skill (`skills/common/*`)**:
   - Kernel math / quantization: [m-regime-matmul-and-quant-ladders](../common/m-regime-matmul-and-quant-ladders/SKILL.md)
   - Speculative decoding: [adaptive-speculative-decoding](../common/adaptive-speculative-decoding/SKILL.md)
   - Hybrid GDN/Mamba2 / MLA / sparse attention: [hybrid-recurrent-and-sparse-attention](../common/hybrid-recurrent-and-sparse-attention/SKILL.md)
   - Prefix / `<think>` / SWA / rotated KV cache: [radix-kv-prefix-and-swa-caching](../common/radix-kv-prefix-and-swa-caching/SKILL.md)
   - Async step $t+1$ overlap / logit peel / $O(V)$ sampling: [zero-bubble-async-pipeline-and-sampling](../common/zero-bubble-async-pipeline-and-sampling/SKILL.md)
   - MoE routing / expert & PLE out-of-core streaming: [moe-routing-and-out-of-core-streaming](../common/moe-routing-and-out-of-core-streaming/SKILL.md)
   - Two-phase graph fusion / `alloc_dep` / startup arenas: [liveness-safe-graph-fusion-and-arenas](../common/liveness-safe-graph-fusion-and-arenas/SKILL.md)
3. **Compose the Target Platform Skill (`skills/platforms/<track>/*`)**:
   - **NVIDIA CUDA**: [blackwell-sm100-vs-sm120-kernels](../platforms/cuda-nvidia/blackwell-sm100-vs-sm120-kernels/SKILL.md), [cuda-graphs-pdl-and-virtual-kv](../platforms/cuda-nvidia/cuda-graphs-pdl-and-virtual-kv/SKILL.md), [sub-20us-pcie-roce-and-nvswitch-collectives](../platforms/cuda-nvidia/sub-20us-pcie-roce-and-nvswitch-collectives/SKILL.md)
   - **Apple Silicon Metal**: [metal-simdgroup-nax-and-quant-kernels](../platforms/apple-silicon-metal/metal-simdgroup-nax-and-quant-kernels/SKILL.md), [unified-memory-residency-and-command-encoders](../platforms/apple-silicon-metal/unified-memory-residency-and-command-encoders/SKILL.md)
   - **AMD ROCm / HIP**: [rdna-cdna-wmma-and-vgpr-discipline](../platforms/amd-rocm-hip/rdna-cdna-wmma-and-vgpr-discipline/SKILL.md)
   - **Vulkan / Intel Xe2 / WebGPU**: [vulkan-coopmat-command-batching-and-tp](../platforms/vulkan-intel-xpu-webgpu/vulkan-coopmat-command-batching-and-tp/SKILL.md), [intel-xe2-sycl-and-webgpu-streaming](../platforms/vulkan-intel-xpu-webgpu/intel-xe2-sycl-and-webgpu-streaming/SKILL.md)
   - **Mobile NPU & ARM CPU**: [heterogeneous-npu-disaggregation-and-zero-copy](../platforms/mobile-npu-arm-cpu/heterogeneous-npu-disaggregation-and-zero-copy/SKILL.md), [arm-kleidiai-sme-sve-and-big-little-scheduling](../platforms/mobile-npu-arm-cpu/arm-kleidiai-sme-sve-and-big-little-scheduling/SKILL.md)
4. **Apply Cross-Runtime Composites & Verify**:
   - Check [references/beyond-sota-composites.md](references/beyond-sota-composites.md) for synergistic server $\leftrightarrow$ edge combinations (`CAPE-Spec`, `PC-PMML`, `SVH-VCA`, `Elastic-Quadrant-VMM`).
   - Enforce all 5 gates in [five-gate-verification-and-negative-results](../common/five-gate-verification-and-negative-results/SKILL.md).

## Cross-Engine Evidence

- **NVIDIA TensorRT-Edge-LLM + SGLang + vLLM**: Combining `NVFP4`/`W4A16`, `DFlash2`/`DDTree`, zero-clone GDN tree verify, and zero-bubble `FutureMap` delivers **6.4×–18.97×** end-to-end throughput gains ([docs/cross-pollination/master-blueprint.md](../../docs/cross-pollination/master-blueprint.md)).
- **llama.cpp + MLX + TensorFold + LiteRT-LM + ExecuTorch**: Converged independently on 4-tier $M$-dispatch, `alloc_dep` view safety, 4-Quadrant UMA rules, and $O(V)$ threshold-pruned sampling across CUDA, Metal, ROCm, Vulkan, SYCL, NPU, and ARM SME/KleidiAI ([docs/forensics/README.md](../../docs/forensics/README.md)).

## Anti-Patterns & Reverted Traps

- **Optimizing Kernel Math While Launch- or Sync-Bound**: Rewriting GEMV for `+10%` kernel speed while Python/driver sync bubbles consume `35%` of wall time yields `< 3%` E2E movement.
- **Treating Brand Names ("Blackwell", "Unified Memory", "ARMv9") as Uniform Targets**: Applying `SM100` `tcgen05` to `SM120` GeForce, Apple `mmap` assumptions to Linux `Strix Halo` iGPUs, or logical core counts to shared ARM SME `SMCU` units causes immediate failures or `2–50×` regressions.
- **Accepting Single-Layer Warm Microbenchmarks or Single-Metric Cosine Checks**: Always require cold/warm multi-layer ABBA serving benchmarks and dual `cosine + norm_ratio` verification.

## Verification Contract

1. Run `python skills/router/scripts/detect_hardware_and_runtime.py --self-test` and inspect hardware/quadrant classification before selecting kernels or allocator strategies:
   ```bash
   python skills/router/scripts/detect_hardware_and_runtime.py --self-test
   python scripts/validate_repo.py
   ```
2. Record pre-change interval-union GPU/CPU/NPU busy time and peak RSS baseline (never attach multi-pass `ncu` to a live full-model unified-memory server on Q3 Tegra/Thor or Q2 Spark).
3. Require every downstream code change to pass all 5 gates in [five-gate-verification-and-negative-results](../common/five-gate-verification-and-negative-results/SKILL.md) (`ISA/Spill Audit -> Microbench -> Dual Cosine + Norm-Ratio Gate -> Cold/Warm ABBA Serve -> Receipt`) before merge.
