# Agent Skill Discovery Index (`.agents/skills`)

This repository organizes skills using **two-tier progressive disclosure** so coding agents load a compact, actionable `SKILL.md` (`90–320` lines focused on **What & How-To**) without context bloat, consulting `references/` and `docs/` only when deep commit tables or derivations are required.

## Entrypoint Routing Order

1. Start at root [`AGENTS.md`](../../AGENTS.md) or [`skills/router/SKILL.md`](../../skills/router/SKILL.md) (`python skills/router/scripts/detect_hardware_and_runtime.py --symptom <class>`) to classify the active bottleneck, probe hardware ISA / UMA memory quadrant, and review [Beyond-SOTA Composites](../../skills/router/references/beyond-sota-composites.md).
2. Load **one** matching Common skill under `skills/common/<skill>/SKILL.md` for universal equations, state-machine invariants, and diagnostic CLI scripts.
3. Load **one** matching Platform skill under `skills/platforms/<platform>/<skill>/SKILL.md` for ISA tile rules, residency APIs, and compiler/driver traps.
4. Validate changes against [`five-gate-verification-and-negative-results`](../../skills/common/five-gate-verification-and-negative-results/SKILL.md) before claiming speedups.

## Complete 19-Skill Catalog

### Router (`1` Skill)
- [`router`](../../skills/router/SKILL.md) — Hardware ISA & 4-Quadrant UMA auto-detection (`detect_hardware_and_runtime.py`) + symptom-to-skill dispatch + [Beyond-SOTA Composites](../../skills/router/references/beyond-sota-composites.md).

### Common Hardware-Agnostic Skills (`8` Skills)
- [`m-regime-matmul-and-quant-ladders`](../../skills/common/m-regime-matmul-and-quant-ladders/SKILL.md) — 4-tier $M$-dispatch, shared-weight W4A16/W4A4, `bsums` hoisting, `W2A16` super-scales (`matmul_regime_advisor.py`).
- [`adaptive-speculative-decoding`](../../skills/common/adaptive-speculative-decoding/SKILL.md) — EAGLE-3/4 vs 1-pass `DFlash2`, `DDTree` online-LSE tree budget, EMA survival gate, `64K` draft vocab (`spec_decode_advisor.py`).
- [`hybrid-recurrent-and-sparse-attention`](../../skills/common/hybrid-recurrent-and-sparse-attention/SKILL.md) — Read-only ancestor-masked GDN/Mamba2 tree verify, `fill(0)` reset law, $r = m/s < 0.3$ sparse gate, absorbed MLA & DSA.
- [`radix-kv-prefix-and-swa-caching`](../../skills/common/radix-kv-prefix-and-swa-caching/SKILL.md) — Bidirectional superset-trim radix trie, 3-phase `<think>` KV eviction, SWA modulo rings, Walsh-Hadamard `TQ4` KV.
- [`zero-bubble-async-pipeline-and-sampling`](../../skills/common/zero-bubble-async-pipeline-and-sampling/SKILL.md) — Step $t+1$ host-ahead async overlap, 1-token prefill logit peel, $O(V)$ threshold-pruned sampling, UVA bitmasks.
- [`moe-routing-and-out-of-core-streaming`](../../skills/common/moe-routing-and-out-of-core-streaming/SKILL.md) — $N_{\text{routed}} \ge 64$ sort crossover, `N24/48/72/80` wave tiles, broadcast quantize+scatter dedup, CLOCK/`ClassLRU` + `O_DIRECT`.
- [`liveness-safe-graph-fusion-and-arenas`](../../skills/common/liveness-safe-graph-fusion-and-arenas/SKILL.md) — Two-phase structural + runtime graph fusion, `alloc_dep` view safety, zero-copy weight arena repack + `MADV_DONTNEED`.
- [`five-gate-verification-and-negative-results`](../../skills/common/five-gate-verification-and-negative-results/SKILL.md) — 5-gate verification contract, dual cosine + norm-ratio gate (`dual_accuracy_gate.py`), negative-result catalog.

### Platform-Specific Hardware Skills (`10` Skills across `5` Tracks)
- **NVIDIA CUDA**: [`blackwell-sm100-vs-sm120-kernels`](../../skills/platforms/cuda-nvidia/blackwell-sm100-vs-sm120-kernels/SKILL.md), [`cuda-graphs-pdl-and-virtual-kv`](../../skills/platforms/cuda-nvidia/cuda-graphs-pdl-and-virtual-kv/SKILL.md) (`audit_ptx_pdl_and_spills.py`), [`sub-20us-pcie-roce-and-nvswitch-collectives`](../../skills/platforms/cuda-nvidia/sub-20us-pcie-roce-and-nvswitch-collectives/SKILL.md)
- **Apple Silicon Metal**: [`metal-simdgroup-nax-and-quant-kernels`](../../skills/platforms/apple-silicon-metal/metal-simdgroup-nax-and-quant-kernels/SKILL.md), [`unified-memory-residency-and-command-encoders`](../../skills/platforms/apple-silicon-metal/unified-memory-residency-and-command-encoders/SKILL.md)
- **AMD ROCm / HIP**: [`rdna-cdna-wmma-and-vgpr-discipline`](../../skills/platforms/amd-rocm-hip/rdna-cdna-wmma-and-vgpr-discipline/SKILL.md)
- **Vulkan / Intel Xe2 / WebGPU**: [`vulkan-coopmat-command-batching-and-tp`](../../skills/platforms/vulkan-intel-xpu-webgpu/vulkan-coopmat-command-batching-and-tp/SKILL.md), [`intel-xe2-sycl-and-webgpu-streaming`](../../skills/platforms/vulkan-intel-xpu-webgpu/intel-xe2-sycl-and-webgpu-streaming/SKILL.md)
- **Mobile NPU & ARM CPU**: [`heterogeneous-npu-disaggregation-and-zero-copy`](../../skills/platforms/mobile-npu-arm-cpu/heterogeneous-npu-disaggregation-and-zero-copy/SKILL.md), [`arm-kleidiai-sme-sve-and-big-little-scheduling`](../../skills/platforms/mobile-npu-arm-cpu/arm-kleidiai-sme-sve-and-big-little-scheduling/SKILL.md)

## Flat Installation into Target Repositories or Global Agent Folders

Use [`scripts/install_skills.py`](../../scripts/install_skills.py) (stdlib Python, Linux/macOS/Windows) to expose every skill as a flat `<skill-name>/SKILL.md` entrypoint under `.github/skills`, `.claude/skills`, and `.agents/skills` (or `~/.copilot/skills`, `~/.claude/skills`, `~/.codex/skills`):

```bash
# List all skills in the suite
python scripts/install_skills.py --list

# Install into another inference engine repository (auto-symlinks on Unix/DevMode, copies otherwise)
python scripts/install_skills.py --target-repo /path/to/your-inference-engine --agent all

# Install globally for GitHub Copilot, Claude Code, and OpenAI Codex
python scripts/install_skills.py --global --agent all
```
