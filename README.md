# inference-runtime-skills

State-of-the-art LLM, VLM, and multimodal inference runtime optimization skills distilled from forensic commit-history and kernel analysis across **10 production engines**.

Every skill in this repository is an executable engineering playbook backed by concrete commit SHAs, roof-line crossover equations, hardware micro-architectural invariants, runnable stdlib Python diagnostic scripts, and documented reverted traps ("what failed in production and why").

---

## Architecture: Common Principles × Platform Execution

Inference optimization fails in two predictable ways: applying generic high-level advice that violates target ISA/driver physics, or writing hyper-specialized kernels whose gains are erased by host bubbles, cache eviction, or broken speculative acceptance.

This suite separates **algorithmic & runtime laws** from **hardware/ISA/driver physics** using **progressive disclosure**: every `SKILL.md` is strictly bounded (`90–320` lines) around practical **"What & How-To"** execution, while exhaustive commit tables, mathematical derivations, and full 10-engine forensics live in `references/` and `docs/` so coding agents never suffer context bloat:

```mermaid
flowchart TD
    Profile["1. Classify Bottleneck in AGENTS.md<br/>(BW vs Launch/Sync vs Compute vs Capacity vs Cold-Start)"]
    Common["2. Load Common Skill (skills/common/*)<br/>Cross-engine crossover equations, invariants & advisor scripts"]
    Platform["3. Compose Platform Skill (skills/platforms/&lt;target&gt;/*)<br/>ISA tile shapes, residency APIs, driver & compiler traps"]
    Gate["4. Execute 5-Gate Verification Contract<br/>(ISA/Spill Audit -> Microbench -> Dual Accuracy -> Cold/Warm ABBA -> Receipt)"]
    Forensics["docs/forensics/*<br/>Commit-level provenance across 10 engines"]

    Profile --> Common --> Platform --> Gate
    Forensics -.-> Common
    Forensics -.-> Platform
```

1. **Decision Router ([`AGENTS.md`](AGENTS.md) & [`skills/router/SKILL.md`](skills/router/SKILL.md))**: Fast triage (`detect_hardware_and_runtime.py`) from observed profiler/serving symptoms and 4-Quadrant UMA laws to exact Common + Platform skill pairs and [Beyond-SOTA Composite Architectures](skills/router/references/beyond-sota-composites.md).
2. **Common Skills (`skills/common/`)**: 8 hardware-agnostic skills covering $M$-regime matmul & quantization ladders, adaptive speculative decoding, hybrid recurrent/sparse attention, radix/SWA KV caching, zero-bubble async pipelining & $O(V)$ sampling, MoE routing & out-of-core streaming, liveness-safe graph fusion & arenas, and the 5-gate verification contract.
3. **Platform-Specific Skills (`skills/platforms/`)**: 10 deep hardware/ISA/driver skills across 5 backend families:
   - `skills/platforms/cuda-nvidia/` — Blackwell [`SM100/110` vs `SM120/121`](skills/platforms/cuda-nvidia/blackwell-sm100-vs-sm120-kernels/SKILL.md), [CUDA Graphs + PDL + `cuMemMap`](skills/platforms/cuda-nvidia/cuda-graphs-pdl-and-virtual-kv/SKILL.md), and [sub-20 µs PCIe/RoCE/NVSwitch collectives](skills/platforms/cuda-nvidia/sub-20us-pcie-roce-and-nvswitch-collectives/SKILL.md).
   - `skills/platforms/apple-silicon-metal/` — [Metal `simdgroup_matrix` vs M5 `NAX` & LUT `F8_E4M3`](skills/platforms/apple-silicon-metal/metal-simdgroup-nax-and-quant-kernels/SKILL.md) and [sharded `MTLResidencySet`, untracked encoders & TB5 `jaccl`](skills/platforms/apple-silicon-metal/unified-memory-residency-and-command-encoders/SKILL.md).
   - `skills/platforms/amd-rocm-hip/` — [RDNA3/4 & CDNA3 0-bit-exact INT8 WMMA, BF16 recurrent drift guards & VGPR discipline](skills/platforms/amd-rocm-hip/rdna-cdna-wmma-and-vgpr-discipline/SKILL.md).
   - `skills/platforms/vulkan-intel-xpu-webgpu/` — [32-col Q4 repack, 128-dispatch `VkCommandBuffer` batching & `coopmat`](skills/platforms/vulkan-intel-xpu-webgpu/vulkan-coopmat-command-batching-and-tp/SKILL.md) plus [Intel Xe2 DPAS/L2 KV grids & WebGPU streaming](skills/platforms/vulkan-intel-xpu-webgpu/intel-xe2-sycl-and-webgpu-streaming/SKILL.md).
   - `skills/platforms/mobile-npu-arm-cpu/` — [Disaggregated NPU prefill + GPU/CPU decode & `AHardwareBuffer` zero-copy](skills/platforms/mobile-npu-arm-cpu/heterogeneous-npu-disaggregation-and-zero-copy/SKILL.md) plus [`smidr_el1` SME SMCU cap, KleidiAI `8da4w` & big.LITTLE pinning](skills/platforms/mobile-npu-arm-cpu/arm-kleidiai-sme-sve-and-big-little-scheduling/SKILL.md).
4. **Forensic Provenance & Visual Routers ([`docs/forensics/`](docs/forensics/README.md), [`docs/cross-pollination/`](docs/cross-pollination/README.md), [`docs/diagrams/`](docs/diagrams/README.md))**: 7 engine commit-history forensics, 6 cross-runtime syntheses, and 6 Mermaid architectural decision trees.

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
| **Silent accuracy drift, PDL race, register spill, or benchmark noise** masquerading as a speedup | `five-gate-verification-and-negative-results` | `cuda-nvidia/cuda-graphs-pdl-and-virtual-kv`<br>`amd-rocm-hip/rdna-cdna-wmma-and-vgpr-discipline` | 5-Gate contract: ISA/PDL/spill audit, isolated microbench, dual cosine + norm-ratio gate, cold/warm ABBA serve, signed receipt |

---

## Runtime Coverage (10 Production Engines Analyzed)

Deep commit-history forensics live in [`docs/forensics/`](docs/forensics/README.md), paired with 6 cross-runtime syntheses & Beyond-SOTA architectures in [`docs/cross-pollination/`](docs/cross-pollination/README.md) and 6 visual decision diagrams in [`docs/diagrams/`](docs/diagrams/README.md):

| Runtime / Repository | Analyzed Scope & History | Primary Hardware Targets | Signature Optimization Contributions Distilled |
|---|---|---|---|
| **[`NVIDIA/TensorRT-Edge-LLM`](docs/forensics/tensorrt-edge-llm.md)** | `v0.4.0` (`4e97b81f`) $\to$ post-`v0.12.1` (`e2ade51c`) + MLPerf `0.5.0`/`0.9.1` | Jetson Thor (`SM110`), DGX/RTX Spark (`SM121`), RTX 50 (`SM120`), B200 (`SM100`), Orin (`SM87`) | **18.97×** decode (`NVFP4` + `Domino`/`DFlash2` + `DDTree`), **6.4×** MLPerf Edge-Agentic (read-only GDN tree verify + snapshot reuse), `W2A16` 74B-in-24GB, zero-copy startup weight arena, GPU-free CuTe DSL AOT |
| **[`ashhart/TensorFold`](docs/forensics/tensorfold.md)** | `origin/main` @ `bc3a21ed7` + 116 ABBA receipts & 43-entry optimization ledger | CUDA (`SM80–121`), HIP (`gfx1030–1201`), Metal (`M1–M5` NAX), Vulkan, Intel `Xe2`, Hexagon | Strict `token_sha256` determinism across 5 invariants, 5-gate `tf-kernel-contract`, `16x128` small-$M$ tiles (**4.1×**), 0-bit-exact RDNA INT8 WMMA (**+44.8%**), CLOCK expert streaming, cold vs warm L2 tile paradox |
| **[`ggml-org/llama.cpp` & `ggml`](docs/forensics/llama-cpp.md)** | 13,180 commits through `39e074877` | x86 AVX-512/AMX, ARM NEON/SVE/SME, CUDA/HIP, Metal 3/4, Vulkan `coopmat`, SYCL, Hexagon, OpenVINO | `block_q8_K.bsums` zero-point hoisting, 4-tier `MMVQ -> MMQ-few -> MMQ -> MMF`, Metal 4 LUT `F8_E4M3` (**75×** PP), `smidr_el1` SME SMCU cap, 2-phase graph fusion + `alloc_dep`, sub-20 µs P2P |
| **[`ml-explore/mlx-lm`](docs/forensics/mlx-lm.md)** | 1,006 commits through `3c5fda5c` (+ pre-split `mlx-examples`) | Apple Silicon (`M1–M5` Ultra, single-node & TB5 cluster) | Double-buffered `mx.async_eval` zero-bubble loop, 1-token prefill logit peel, `fp32` promotion guard (**35×**), DSA `blocked_topk` + absorbed MLA (**3.69×**, `-51 GB`), trimmable/checkpointed hybrid radix cache |
| **[`ml-explore/mlx` (Core)](docs/forensics/mlx-core.md)** | `origin/main` @ `c22548bf9` | Apple Metal (`M1–M6` NAX) & CUDA (`SM70–SM121` / Spark) | Sharded `MTLResidencySet` (**56.3×** @ 512 GB), `qmv_mma`/`qmv_nax` $M \in [3,16]$ (**3.4×**), `32x32` small-$M$ Steel GEMM, untracked persistent command encoder, TB5 `jaccl` RDMA (**8.9 µs**), `cudaMallocAsync` split (**7.9×**) |
| **[`google-ai-edge/LiteRT-LM`](docs/forensics/litert-lm.md)** | 3,425 commits through `71edb0efa` | QNN HTP, NeuroPilot, EdgeTPU, CoreAI, OpenVINO, OpenCL/Vulkan/Metal/WebGPU, ARM CPU | On-device NPU compile cache (**30×** cold start), single-delegate `-3 GB` RAM drop, metadata-gated NEON HW ring-KV/PLE, Highway SIMD pruned Top-K (**4.8×**), ARM64 `WFE` event wait, WebGPU `EM_ASYNC_JS` `mapAsync` |
| **[`sgl-project/sglang`](docs/forensics/sota-ecosystem.md)** | GitHub commit/PR history through late 2026 | NVIDIA H100/B200/GB200, AMD MI300X, multi-node RDMA/NVSwitch | Threadless dual-stream overlap (`FutureMap` GPU slot relay), 3-graph zero-sync MTP/DFlashSpec-V2, `HiRadixCache` + NIXL decode-side prefix tree, Single-Batch Overlap (SBO) |
| **[`vllm-project/vllm`](docs/forensics/sota-ecosystem.md)** | GitHub commit/PR history through late 2026 | NVIDIA Hopper/Blackwell (`B200`/`B300`), ROCm, TPU, CPU | GPU Model Runner V2 (block-table delta diffs + Triton sampler), confidence-scheduled adaptive speculation (avoids `-33%` high-$c$ collapse), DFlash2 bilinear candidate selector, zero-copy UVA grammar bitmasks |
| **[`flashinfer-ai/flashinfer`](docs/forensics/sota-ecosystem.md)** | GitHub commit/PR history through late 2026 | NVIDIA SM80–SM100/SM120 | Cascade Attention online-LSE `merge_states`, POD-Attention SM co-scheduling, absorbed MLA 2-CTA cluster (**2.82 TB/s** H100), Blackwell 3D-TMA `nvfp4_quantize` (**6.7 TB/s**), persistent MegaMoE (`multimem.red` + GIN RDMA) |
| **[`pytorch/executorch`](docs/forensics/sota-ecosystem.md)** | GitHub commit/PR history through `v0.7.8` / late 2026 | Android/iOS ARM KleidiAI, Apple Metal/CoreML, Vulkan `coopmat`, Qualcomm Hexagon | Greedy-by-size AOT liveness arena packing (**-50% RSS**, zero-malloc execute), SpinQuant `8da4w` KleidiAI (**2.6×** decode, **4.3×** prefill), integer Walsh-Hadamard (`408/577`), TurboQuant 4-bit codebook KV |

---

## Installing Skills for Coding Agents

Skills follow the open `SKILL.md` directory convention (`<skill-name>/SKILL.md` + `references/` + `scripts/`), indexed in [`.agents/skills/README.md`](.agents/skills/README.md). Use the cross-platform stdlib installer [`scripts/install_skills.py`](scripts/install_skills.py) to install either the full suite or selected skills into **GitHub Copilot**, **Claude Code**, and **OpenAI Codex** across Linux, macOS, and Windows:

```bash
git clone https://github.com/justinchuby/inference-runtime-skills.git
cd inference-runtime-skills

# List all available Router, Common, and Platform skills
python scripts/install_skills.py --list

# Option A: Install into a target runtime repository (.github/skills, .claude/skills, .agents/skills)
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

