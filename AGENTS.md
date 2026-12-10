# AGENTS.md — Inference Optimization Router (14 Engines · 24 Skills)

Classify bottlenecks **before** changing kernels, memory, or schedulers (`python scripts/route.py`), load **one Common skill** + **one Platform skill**, and enforce [`five-gate-verification-and-negative-results`](skills/common/five-gate-verification-and-negative-results/SKILL.md).

## 1. Bottleneck Classification Protocol

| Regime | Diagnostic Signals | Crossover Metric | Primary Route |
|---|---|---|---|
| **A. Memory-BW**<br>*(BS=1..4, KV, MoE)* | Math `< 25%` SOL, DRAM `> 65%` peak | $I = \frac{2MKN}{\text{Bytes}} < I_{\text{ridge}}$ | `m-regime-matmul-and-quant-ladders` + `kv-quantization-and-tail-accuracy` + `adaptive-speculative-decoding` |
| **B. Launch / Sync**<br>*(Small, MoE, TP)* | Gaps `> 5–10 µs`; `.item()` / `waitUntilCompleted` / `mapAsync` | $T_{\text{wall}} - \|\bigcup_i [t_{s,i}, t_{e,i}]\| > 0.10 T_{\text{wall}}$ *(union!)* | `zero-bubble-async-pipeline-and-sampling` + `liveness-safe-graph-fusion-and-arenas` + Graph/TP skill |
| **C. Compute / Wave**<br>*(Prefill, verify)* | Math saturated *or* `< 50%` occupancy (`128x128` on small $M$/$N$) | $\lceil M/B_M \rceil \lceil N/B_N \rceil < N_{\text{SM}}$ or $O(S^2)$ | `attention-kernel-scheduling-and-split-kv` + `hybrid-recurrent-and-sparse-attention` + Kernel skill |
| **D. Capacity / VM**<br>*(MoE > VRAM, UMA)* | Page faults, `MTLResidencySet` unwire, Linux/Win UMA `mmap` `2×` RSS | $\text{Working Set} > 0.90 \cdot \text{Budget}$ or `s/B` skew | `memory-arbitration-elastic-kv-and-expert-tiering` + `moe-routing-and-out-of-core-streaming` + `tiered-nvme-uma-and-os-vm-streaming` |
| **E. Cold-Start**<br>*(NPU, JIT, repack)* | First-token dominated by AOT/JIT compile or weight staging | $T_{\text{init}} > 2 \times T_{\text{seq\_read}}$ | `liveness-safe-graph-fusion-and-arenas` + `determinism-batch-invariance-and-autotuning` + NPU/AOT skill |

## 2. Seven Non-Negotiable Optimization Laws

1. **Interval-Union Roofline & UMA Profiler Safety**: Measure busy time as the **union of stream intervals**, never the sum. Never attach multi-pass `ncu` replay to a live full-model UMA server (`Jetson Thor`, `DGX Spark`); profile 1-layer fixtures.
2. **4-Regime `calibrate:` $M$-Dispatch & Strict `W4A4` Decode Ban**: Dispatch `M=1` GEMV $\to$ small-$M$ MMA (`calibrate:` `2..33` by `(chip, dtype)`) $\to$ Split-$K$ / `32x32` $\to$ large-$M$ TMA/NAX/Stream-K. **Never run `W4A4` on decode** (`+50%` KLD; gate `W4A4` at `M >= 1,024` prefill).
3. **Two-Phase Graph Fusion & `alloc_dep` Safety**: Phase 1 (Structural) depends only on shapes/dtypes and adds `alloc_dep` view edges; Phase 2 (Runtime) switches kernels by $M$ without mutating CUDA Graphs or command buffers.
4. **Queue Step $t+1$ First & Price MoE Speculation**: Enqueue step $t+1$ (`FutureMap`, `async_eval`, `LDAXR/WFE`) before reading token $t$. On out-of-core MoE, clamp tree size $m$ by unique-expert misses $U(m) = E(1 - (1 - k/E)^m)$.
5. **Hybrid State Trimmability & `fill(0)` Law**: KV trims (`offset -= n`); GDN/SSM requires read-only ancestor-masked `TreeVerify` + ring checkpoints. Reset state/masked consumers via **`fill(0)` / `memset(0)`** (`0.0 * NaN = NaN`); detect `<think>` via template-diff probes.
6. **`(Vendor, Driver, UMA, Arch)` Physics Over Brand Names**:
   - **Blackwell**: `SM100/110` (`tcgen05` + TMEM + `>=2KB` TMA) $\ne$ `SM120/121` (`mma.sync`, GeForce halved FP32-acc); audit PDL at **SASS `ACQBULK`** (`audit_ptx_pdl_and_spills.py`).
   - **KV Quant & UMA**: `--kv fp8` wins `2.5×` on CUDA but **regresses RDNA4 `-17%` & M5 `-12%`**. macOS (`Q1`) uses `mmap` + `100 ms` `MTLResidencySet` renewal; Linux/Win UMA (`Q2`) must **disable `mmap`** and clamp WDDM budgets.
   - **ARM / Mobile**: Cap SME threads via `smidr_el1` `SMCU`s, exclude `A510/A520`, and init unused NPU KV slots to `round(-zero_point)`, never `0`.
7. **Cold-LLC ABBA & Canonical Accuracy Tiers**: Rotate `>= 4` weight replicas (`ROTATION_LAYERS = 4`), enforce `dual_accuracy_gate.py --tier {lossless,quantized,aggressive_lowbit}` (`--kl-p99`, `--storage-noise-rms`), and run Gate `G3` on KV quant.

## 3. Complete 24-Skill Dispatch Map

- **Router (`1`)**: [`router`](skills/router/SKILL.md) — `python scripts/route.py` & `detect_hardware_and_runtime.py` + [Composites & Chimera `D1..D5`](skills/router/references/beyond-sota-composites.md) + [Diagrams](docs/diagrams/README.md).
- **Common (`12` in `skills/common/`)**:
  1. [`m-regime-matmul-and-quant-ladders`](skills/common/m-regime-matmul-and-quant-ladders/SKILL.md) (`matmul_regime_advisor.py`)
  2. [`adaptive-speculative-decoding`](skills/common/adaptive-speculative-decoding/SKILL.md) (`spec_decode_advisor.py`)
  3. [`hybrid-recurrent-and-sparse-attention`](skills/common/hybrid-recurrent-and-sparse-attention/SKILL.md)
  4. [`radix-kv-prefix-and-swa-caching`](skills/common/radix-kv-prefix-and-swa-caching/SKILL.md)
  5. [`memory-arbitration-elastic-kv-and-expert-tiering`](skills/common/memory-arbitration-elastic-kv-and-expert-tiering/SKILL.md) (`memory_arbiter_advisor.py`)
  6. [`kv-quantization-and-tail-accuracy`](skills/common/kv-quantization-and-tail-accuracy/SKILL.md)
  7. [`attention-kernel-scheduling-and-split-kv`](skills/common/attention-kernel-scheduling-and-split-kv/SKILL.md)
  8. [`zero-bubble-async-pipeline-and-sampling`](skills/common/zero-bubble-async-pipeline-and-sampling/SKILL.md)
  9. [`moe-routing-and-out-of-core-streaming`](skills/common/moe-routing-and-out-of-core-streaming/SKILL.md)
  10. [`liveness-safe-graph-fusion-and-arenas`](skills/common/liveness-safe-graph-fusion-and-arenas/SKILL.md)
  11. [`determinism-batch-invariance-and-autotuning`](skills/common/determinism-batch-invariance-and-autotuning/SKILL.md)
  12. [`five-gate-verification-and-negative-results`](skills/common/five-gate-verification-and-negative-results/SKILL.md) (`dual_accuracy_gate.py`)
- **Platform (`11` in `skills/platforms/`)**:
  - `cuda-nvidia/`: [`blackwell-sm100-vs-sm120-kernels`](skills/platforms/cuda-nvidia/blackwell-sm100-vs-sm120-kernels/SKILL.md), [`cuda-graphs-pdl-and-virtual-kv`](skills/platforms/cuda-nvidia/cuda-graphs-pdl-and-virtual-kv/SKILL.md) (`audit_ptx_pdl_and_spills.py`), [`sub-20us-pcie-roce-and-nvswitch-collectives`](skills/platforms/cuda-nvidia/sub-20us-pcie-roce-and-nvswitch-collectives/SKILL.md)
  - `apple-silicon-metal/`: [`metal-simdgroup-nax-and-quant-kernels`](skills/platforms/apple-silicon-metal/metal-simdgroup-nax-and-quant-kernels/SKILL.md), [`unified-memory-residency-and-command-encoders`](skills/platforms/apple-silicon-metal/unified-memory-residency-and-command-encoders/SKILL.md)
  - `amd-rocm-hip/`: [`rdna-cdna-wmma-and-vgpr-discipline`](skills/platforms/amd-rocm-hip/rdna-cdna-wmma-and-vgpr-discipline/SKILL.md)
  - `vulkan-intel-xpu-webgpu/`: [`vulkan-coopmat-command-batching-and-tp`](skills/platforms/vulkan-intel-xpu-webgpu/vulkan-coopmat-command-batching-and-tp/SKILL.md), [`intel-xe2-sycl-and-webgpu-streaming`](skills/platforms/vulkan-intel-xpu-webgpu/intel-xe2-sycl-and-webgpu-streaming/SKILL.md)
  - `mobile-npu-arm-cpu/`: [`heterogeneous-npu-disaggregation-and-zero-copy`](skills/platforms/mobile-npu-arm-cpu/heterogeneous-npu-disaggregation-and-zero-copy/SKILL.md), [`arm-kleidiai-sme-sve-and-big-little-scheduling`](skills/platforms/mobile-npu-arm-cpu/arm-kleidiai-sme-sve-and-big-little-scheduling/SKILL.md)
  - `host-os-storage-io/`: [`tiered-nvme-uma-and-os-vm-streaming`](skills/platforms/host-os-storage-io/tiered-nvme-uma-and-os-vm-streaming/SKILL.md)

## 4. Repository Authoring Invariants

1. Every `SKILL.md` (`50–320` lines, `<= 3,500` est tokens) must have valid frontmatter, all 6 required `##` sections, and progressive-disclosure links to `references/` or `docs/`.
2. Every CLI script uses **only Python 3.10+ stdlib**, exits `0` on `--help` & `--self-test`, and emits actionable errors; validate with `python scripts/validate_repo.py` and `python -m pytest`.
