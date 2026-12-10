# Agent Skill Discovery Index (`.agents/skills`)

This repository organizes skills using **two-tier progressive disclosure** so coding agents load a compact, actionable `SKILL.md` (`50–320` lines, `<= 3,500` est tokens focused on **What & How-To**) without context bloat, consulting `references/` and `docs/` only when deep commit tables or derivations are required.

## Entrypoint Routing Order

1. Start at root [`AGENTS.md`](../../AGENTS.md), [`scripts/route.py`](../../scripts/route.py), or [`skills/router/SKILL.md`](../../skills/router/SKILL.md) (`python scripts/route.py ...` or `python skills/router/scripts/detect_hardware_and_runtime.py --symptom <class>`) to classify the active bottleneck, probe `(vendor, driver, UMA, arch)`, and review [Beyond-SOTA Composites & Chimera `D1..D7`](../../skills/router/references/beyond-sota-composites.md).
2. Load **one** matching Common skill under `skills/common/<skill>/SKILL.md` for universal equations, state-machine invariants, and diagnostic CLI scripts.
3. Load **one** matching Platform skill under `skills/platforms/<platform>/<skill>/SKILL.md` for ISA tile rules, residency APIs, OS I/O physics, and compiler/driver traps.
4. Validate changes against [`five-gate-verification-and-negative-results`](../../skills/common/five-gate-verification-and-negative-results/SKILL.md) (`dual_accuracy_gate.py --tier {lossless,quantized,aggressive_lowbit}`) before claiming speedups.

## Complete 26-Skill Catalog (14 Engines Distilled)

### Router (`1` Skill)
- [`router`](../../skills/router/SKILL.md) — Multi-dimensional `(vendor, driver, UMA, arch, features, os, symptom)` dispatch (`scripts/route.py`, `detect_hardware_and_runtime.py`) + [Beyond-SOTA Composites & Chimera `D1..D7`](../../skills/router/references/beyond-sota-composites.md).

### Common Hardware-Agnostic Skills (`14` Skills)
- [`m-regime-matmul-and-quant-ladders`](../../skills/common/m-regime-matmul-and-quant-ladders/SKILL.md) — 4-tier `calibrate:` $M$-dispatch, strict `W4A4` decode ban (`>= 1,024`), `bsums` hoisting, `W2A16` super-scales (`matmul_regime_advisor.py`).
- [`adaptive-speculative-decoding`](../../skills/common/adaptive-speculative-decoding/SKILL.md) — EAGLE-3/4 vs `DFlash2`/`DMTP`, MoE $U(m)$ coupon-collector penalty, `DDTree`, `CoupledDraft`, `dead_until` grammar skip (`spec_decode_advisor.py`).
- [`hybrid-recurrent-and-sparse-attention`](../../skills/common/hybrid-recurrent-and-sparse-attention/SKILL.md) — Subtree-masked WY `TreeVerify`, consumer-mask `fill(0)` law, `GdnHeadPairing`, $A \cdot S \cdot B$ `Cache Bridge`, $r = m/s < 0.3$ gate.
- [`radix-kv-prefix-and-swa-caching`](../../skills/common/radix-kv-prefix-and-swa-caching/SKILL.md) — Chained-key bidirectional radix trie, 3-probe `<think>` span + 4-boundary semantic checkpoints, Laplace worth $w_i$ + `.stratapc` NVMe KV.
- [`memory-arbitration-elastic-kv-and-expert-tiering`](../../skills/common/memory-arbitration-elastic-kv-and-expert-tiering/SKILL.md) — KKT `s/B` shadow-price arbiter (`ExpertBank <-> KV <-> Prefix <-> Sleep`), `PooledKv` 16B cells, `KvElastic` 2 MiB VMM donation (`memory_arbiter_advisor.py`).
- [`kv-quantization-and-tail-accuracy`](../../skills/common/kv-quantization-and-tail-accuracy/SKILL.md) — `SealKV` `lag=32 > W_verify`, RHT-INT8 + `log2(v_scale)` integer `PV` + FA-4 lazy rescale, capability-gated KV (`RDNA4 -17%` FP8 trap), Opus Gate `G3`.
- [`attention-kernel-scheduling-and-split-kv`](../../skills/common/attention-kernel-scheduling-and-split-kv/SKILL.md) — `VEC` vs Tensor Core GQA (`GQA > 4`), occupancy Split-KV, `160x` zero-materialization `LSA` indexer, reverse-`K` MLA `tile_K==tile_V`.
- [`zero-bubble-async-pipeline-and-sampling`](../../skills/common/zero-bubble-async-pipeline-and-sampling/SKILL.md) — Step $t+1$ host-ahead async overlap, 1-token logit peel, sorting-free Gumbel-rejection `UnifiedSampling`, `vhead_bitplane` Seed Pass.
- [`moe-routing-and-out-of-core-streaming`](../../skills/common/moe-routing-and-out-of-core-streaming/SKILL.md) — `Mixed(1+K+F)` foresight rows, `MonoMoE SwapAB`, `RouterLookahead v2`, persistent `MoeMega`, `BW_shared` UMA contention law.
- [`liveness-safe-graph-fusion-and-arenas`](../../skills/common/liveness-safe-graph-fusion-and-arenas/SKILL.md) — Two-phase structural + runtime graph fusion, `alloc_dep` view safety, zero-copy weight arena repack + `MADV_DONTNEED`.
- [`determinism-batch-invariance-and-autotuning`](../../skills/common/determinism-batch-invariance-and-autotuning/SKILL.md) — Associative `int32` Split-K + RNE no-FMA epilogue, `ROTATION_LAYERS = 4` cold-LLC autotuner + $\alpha=8$ yardstick, register bit-unpack ALU cookbook.
- [`five-gate-verification-and-negative-results`](../../skills/common/five-gate-verification-and-negative-results/SKILL.md) — 5-gate + `G9..G11` verification contract, canonical `dual_accuracy_gate.py` tiers (`--kl-p99`, `--storage-noise-rms`), negative-result catalog.
- [`multi-agent-program-scheduling-and-tool-wait-kv`](../../skills/common/multi-agent-program-scheduling-and-tool-wait-kv/SKILL.md) — `PLAS` critical-path MLFQ + `W=64` LPM, Soft-Hold/Offload tool-wait KV ($\rho < 1$), CoW + `Cascade`, `CacheBlend`, Gate `G9` salted isolation (`agent_scheduler_and_kv_advisor.py`).
- [`multi-model-residency-lora-and-sleep-wake`](../../skills/common/multi-model-residency-lora-and-sleep-wake/SKILL.md) — Rank-bucketed Multi-LoRA + `LoRADrainer` + Cake MoE, VA-preserving VMM sleep/wake (`\tau_{\text{sleep}}`), `GDSF` eviction, `8-SM` Green Contexts, `Bridge-then-Heal` (`multi_model_agent_advisor.py`).

### Platform-Specific Hardware & OS Skills (`11` Skills across `6` Tracks)
- **NVIDIA CUDA**: [`blackwell-sm100-vs-sm120-kernels`](../../skills/platforms/cuda-nvidia/blackwell-sm100-vs-sm120-kernels/SKILL.md), [`cuda-graphs-pdl-and-virtual-kv`](../../skills/platforms/cuda-nvidia/cuda-graphs-pdl-and-virtual-kv/SKILL.md) (`audit_ptx_pdl_and_spills.py`), [`sub-20us-pcie-roce-and-nvswitch-collectives`](../../skills/platforms/cuda-nvidia/sub-20us-pcie-roce-and-nvswitch-collectives/SKILL.md)
- **Apple Silicon Metal**: [`metal-simdgroup-nax-and-quant-kernels`](../../skills/platforms/apple-silicon-metal/metal-simdgroup-nax-and-quant-kernels/SKILL.md), [`unified-memory-residency-and-command-encoders`](../../skills/platforms/apple-silicon-metal/unified-memory-residency-and-command-encoders/SKILL.md)
- **AMD ROCm / HIP**: [`rdna-cdna-wmma-and-vgpr-discipline`](../../skills/platforms/amd-rocm-hip/rdna-cdna-wmma-and-vgpr-discipline/SKILL.md)
- **Vulkan / Intel Xe2 / WebGPU**: [`vulkan-coopmat-command-batching-and-tp`](../../skills/platforms/vulkan-intel-xpu-webgpu/vulkan-coopmat-command-batching-and-tp/SKILL.md), [`intel-xe2-sycl-and-webgpu-streaming`](../../skills/platforms/vulkan-intel-xpu-webgpu/intel-xe2-sycl-and-webgpu-streaming/SKILL.md)
- **Mobile NPU & ARM CPU**: [`heterogeneous-npu-disaggregation-and-zero-copy`](../../skills/platforms/mobile-npu-arm-cpu/heterogeneous-npu-disaggregation-and-zero-copy/SKILL.md), [`arm-kleidiai-sme-sve-and-big-little-scheduling`](../../skills/platforms/mobile-npu-arm-cpu/arm-kleidiai-sme-sve-and-big-little-scheduling/SKILL.md)
- **Host OS & Storage I/O**: [`tiered-nvme-uma-and-os-vm-streaming`](../../skills/platforms/host-os-storage-io/tiered-nvme-uma-and-os-vm-streaming/SKILL.md)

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
