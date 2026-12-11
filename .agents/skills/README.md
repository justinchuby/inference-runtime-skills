# Agent Skill Discovery Index (`.agents/skills`)

This repository organizes skills using **two-tier progressive disclosure** so coding agents load a compact, actionable `SKILL.md` (`50–320` lines, `<= 3,500` est tokens focused on **What & How-To**) without context bloat, consulting `references/` and `docs/` only when deep commit tables or derivations are required.

## Entrypoint Routing Order

1. Start at root [`AGENTS.md`](../../AGENTS.md), [`scripts/route.py`](../../scripts/route.py), or [`skills/router/SKILL.md`](../../skills/router/SKILL.md) (`python scripts/route.py ...` or `python skills/router/scripts/detect_hardware_and_runtime.py --symptom <class>`) to classify the active bottleneck, probe `(vendor, driver, UMA, arch)`, and review [Beyond-SOTA Composites & Chimera `D1..D7`](../../skills/router/references/beyond-sota-composites.md).
2. Load **one** matching Common skill under `skills/common/<skill>/SKILL.md` for universal equations, state-machine invariants, and diagnostic CLI scripts.
3. Load **one** matching Platform skill under `skills/platforms/<platform>/<skill>/SKILL.md` for ISA tile rules, residency APIs, OS I/O physics, and compiler/driver traps.
4. Validate changes against [`five-gate-verification-and-negative-results`](../../skills/common/five-gate-verification-and-negative-results/SKILL.md) (`dual_accuracy_gate.py --tier {lossless,quantized,aggressive_lowbit}`) before claiming speedups.

## Complete 26-Skill Catalog (14 Engines Distilled · Ranked Surprise Metadata)

Every skill carries `surprise_score` (`0.0–10.0`) and `surprise_tier` (`1–4`) in its YAML frontmatter, validated against [`skills/surprise_scores.json`](../../skills/surprise_scores.json) (full Expected-vs-Surprising ledger in [`docs/cross-pollination/skill-surprise-analysis.md`](../../docs/cross-pollination/skill-surprise-analysis.md); visual dashboard in [`docs/diagrams/skill-surprise-distribution.svg`](../../docs/diagrams/skill-surprise-distribution.svg)).

| Category / Track | Skill | Surprise | Tier | Core Optimization Mechanisms & Bundled Advisors |
|---|---|---:|---:|---|
| **Router** | [`router`](../../skills/router/SKILL.md) | `1.0` | `1` | Multi-dimensional `(vendor, driver, UMA, arch, features, os, symptom)` dispatch (`scripts/route.py`, `detect_hardware_and_runtime.py`) + [Beyond-SOTA Composites `D1..D7`](../../skills/router/references/beyond-sota-composites.md). |
| **Common** | [`kv-quantization-and-tail-accuracy`](../../skills/common/kv-quantization-and-tail-accuracy/SKILL.md) | `9.0` | `4` | `SealKV` `lag=32 > W_verify`, RHT-INT8 + `log2(v_scale)` integer `PV` + FA-4 lazy rescale, capability-gated KV (`RDNA4 -17%` FP8 trap), Opus Gate `G3`. |
| **Common** | [`liveness-safe-graph-fusion-and-arenas`](../../skills/common/liveness-safe-graph-fusion-and-arenas/SKILL.md) | `8.5` | `4` | Two-phase structural + runtime graph fusion, `alloc_dep` view safety, zero-copy weight arena repack + COW-safe `MADV_DONTNEED`. |
| **Common** | [`memory-arbitration-elastic-kv-and-expert-tiering`](../../skills/common/memory-arbitration-elastic-kv-and-expert-tiering/SKILL.md) | `8.1` | `3` | KKT `s/B` shadow-price arbiter (`ExpertBank <-> KV <-> Prefix <-> Sleep`), `PooledKv` 16B cells, `KvElastic` 2 MiB VMM donation (`memory_arbiter_advisor.py`). |
| **Common** | [`multi-model-residency-lora-and-sleep-wake`](../../skills/common/multi-model-residency-lora-and-sleep-wake/SKILL.md) | `8.1` | `3` | Rank-bucketed Multi-LoRA + `LoRADrainer` + Cake MoE, VA-preserving VMM sleep/wake ($\tau_{\text{sleep}}$), `GDSF` eviction, `8-SM` Green Contexts, `Bridge-then-Heal` (`multi_model_agent_advisor.py`). |
| **Common** | [`multi-agent-program-scheduling-and-tool-wait-kv`](../../skills/common/multi-agent-program-scheduling-and-tool-wait-kv/SKILL.md) | `8.0` | `3` | `PLAS` critical-path MLFQ + `W=64` LPM, Soft-Hold/Offload tool-wait KV ($\rho < 1$), CoW + `Cascade`, `CacheBlend`, Gate `G9` salted isolation (`agent_scheduler_and_kv_advisor.py`). |
| **Common** | [`hybrid-recurrent-and-sparse-attention`](../../skills/common/hybrid-recurrent-and-sparse-attention/SKILL.md) | `7.8` | `3` | Subtree-masked WY `TreeVerify`, consumer-mask `fill(0)` law, `GdnHeadPairing`, $A \cdot S \cdot B$ `Cache Bridge`, $r = m/s < 0.3$ gate. |
| **Common** | [`moe-routing-and-out-of-core-streaming`](../../skills/common/moe-routing-and-out-of-core-streaming/SKILL.md) | `7.8` | `3` | `Mixed(1+K+F)` foresight rows, `MonoMoE SwapAB`, symmetric TP wire rounding, persistent `MoeMega`, `BW_shared` UMA contention law. |
| **Common** | [`adaptive-speculative-decoding`](../../skills/common/adaptive-speculative-decoding/SKILL.md) | `7.7` | `3` | EAGLE-3/4 vs `DFlash2`/`DMTP`, MoE $U(m)$ coupon-collector penalty, `DDTree`, `CoupledDraft`, `dead_until` grammar skip (`spec_decode_advisor.py`). |
| **Common** | [`attention-kernel-scheduling-and-split-kv`](../../skills/common/attention-kernel-scheduling-and-split-kv/SKILL.md) | `7.7` | `3` | `VEC` vs Tensor Core GQA (`GQA > 4`), occupancy Split-KV, `160x` zero-materialization `LSA` indexer, reverse-`K` MLA `tile_K==tile_V`. |
| **Common** | [`determinism-batch-invariance-and-autotuning`](../../skills/common/determinism-batch-invariance-and-autotuning/SKILL.md) | `6.9` | `3` | Associative `int32` Split-K + RNE no-FMA epilogue, `ROTATION_LAYERS = 4` cold-LLC autotuner + $\alpha=8$ yardstick, register bit-unpack ALU cookbook. |
| **Common** | [`radix-kv-prefix-and-swa-caching`](../../skills/common/radix-kv-prefix-and-swa-caching/SKILL.md) | `6.2` | `2` | Chained-key bidirectional radix trie, 3-probe `<think>` span + 4-boundary semantic checkpoints, Laplace worth $w_i$ + `.stratapc` NVMe KV. |
| **Common** | [`zero-bubble-async-pipeline-and-sampling`](../../skills/common/zero-bubble-async-pipeline-and-sampling/SKILL.md) | `5.9` | `2` | Step $t+1$ host-ahead async overlap, 1-token logit peel, sorting-free Gumbel-rejection `UnifiedSampling`, `vhead_bitplane` Seed Pass. |
| **Common** | [`m-regime-matmul-and-quant-ladders`](../../skills/common/m-regime-matmul-and-quant-ladders/SKILL.md) | `5.7` | `2` | 4-tier `calibrate:` $M$-dispatch, strict `W4A4` decode ban (`>= 1,024`), `bsums` hoisting, `W2A16` super-scales (`matmul_regime_advisor.py`). |
| **Common** | [`five-gate-verification-and-negative-results`](../../skills/common/five-gate-verification-and-negative-results/SKILL.md) | `4.0` | `1` | 5-gate + `G9..G11` verification contract, canonical `dual_accuracy_gate.py` tiers (`--kl-p99`, `--storage-noise-rms`), negative-result catalog. |
| **Platform · Metal** | [`metal-simdgroup-nax-and-quant-kernels`](../../skills/platforms/apple-silicon-metal/metal-simdgroup-nax-and-quant-kernels/SKILL.md) | `9.8` | `4` | Direct `.ll` AIR `igemm` + 64B `BypassL1L2`, Metal 4 512B `F8_E4M3` LUT, `qmv_mma`/`qmv_nax`, M1/M2 vs M3–M5 register-diet rules. |
| **Platform · CUDA** | [`cuda-graphs-pdl-and-virtual-kv`](../../skills/platforms/cuda-nvidia/cuda-graphs-pdl-and-virtual-kv/SKILL.md) | `9.6` | `4` | SASS `ACQBULK` PDL taint audit (`audit_ptx_pdl_and_spills.py`), 512-node chunked CUDA Graphs, `cuMemMap` virtual KV, `<16 KB` metadata slab. |
| **Platform · CUDA** | [`sub-20us-pcie-roce-and-nvswitch-collectives`](../../skills/platforms/cuda-nvidia/sub-20us-pcie-roce-and-nvswitch-collectives/SKILL.md) | `9.4` | `4` | 64B PCIe arrival tokens, FTZ-safe `-0.0` Lamport clear, NVSwitch `multimem.red`, symmetric `T_wire` rounding, ConnectX-7 fused NVFP4+AR. |
| **Platform · Metal** | [`unified-memory-residency-and-command-encoders`](../../skills/platforms/apple-silicon-metal/unified-memory-residency-and-command-encoders/SKILL.md) | `9.2` | `4` | `<=32` sharded `MTLResidencySets` (`56.3×`), `100 ms` wire renewal, untracked `RangeSet<u64>` command encoder, ARM64 `WFE`, TB5 `jaccl` RDMA. |
| **Platform · CUDA** | [`blackwell-sm100-vs-sm120-kernels`](../../skills/platforms/cuda-nvidia/blackwell-sm100-vs-sm120-kernels/SKILL.md) | `9.1` | `4` | `SM100/110` (`tcgen05` + TMEM + `>=2 KB` TMA) vs `SM120/121` (register `mma.sync`, zero TMEM), NVML GeForce FP32-acc gate, `%globaltimer` pace. |
| **Platform · ROCm** | [`rdna-cdna-wmma-and-vgpr-discipline`](../../skills/platforms/amd-rocm-hip/rdna-cdna-wmma-and-vgpr-discipline/SKILL.md) | `8.9` | `4` | 0-bit-exact INT8 WMMA vs 1-ULP BF16 recurrent drift, RDNA4 FP16/K8V4 KV default (`-17%` FP8 trap), `64 MiB` `WeightArena`, VMM map-before-zero. |
| **Platform · Host/IO** | [`tiered-nvme-uma-and-os-vm-streaming`](../../skills/platforms/host-os-storage-io/tiered-nvme-uma-and-os-vm-streaming/SKILL.md) | `8.9` | `4` | Geometric NVMe ramp, `io_uring`/IOCP direct I/O, live WDDM/`WorkingSetLedger` clamps, APST keepalive, macOS `100 ms` renewal, `BW_shared` UMA pricing. |
| **Platform · NPU/ARM** | [`heterogeneous-npu-disaggregation-and-zero-copy`](../../skills/platforms/mobile-npu-arm-cpu/heterogeneous-npu-disaggregation-and-zero-copy/SKILL.md) | `8.8` | `4` | Role-keyed `30×` NPU binary cache, prime magic-number AOT patching + COW page guard, storage-domain KV zero-point init, `AHardwareBuffer` zero-copy. |
| **Platform · Vulkan** | [`vulkan-coopmat-command-batching-and-tp`](../../skills/platforms/vulkan-intel-xpu-webgpu/vulkan-coopmat-command-batching-and-tp/SKILL.md) | `8.7` | `4` | Dummy-LDS occupancy cap, `(vendor, UMA, arch)` register rules, zero-ROCm RDNA3/Strix Halo `coopmat`, RADV/LLPC workarounds, TDR-safe GPU loops. |
| **Platform · NPU/ARM** | [`arm-kleidiai-sme-sve-and-big-little-scheduling`](../../skills/platforms/mobile-npu-arm-cpu/arm-kleidiai-sme-sve-and-big-little-scheduling/SKILL.md) | `8.1` | `3` | `smidr_el1` physical SME SMCU thread cap, KleidiAI `8da4w` + rational `408/577` FHT, `SME2` `base+2*nr` reuse, Highway Top-K, big/prime core pinning. |
| **Platform · Xe2/Web** | [`intel-xe2-sycl-and-webgpu-streaming`](../../skills/platforms/vulkan-intel-xpu-webgpu/intel-xe2-sycl-and-webgpu-streaming/SKILL.md) | `7.8` | `3` | `(rows, heads, slices)` L2-hot KV grid, 27-bit DPAS precision guard + dual-INT8 `Q2_K`, 4 MiB offset-sorted WebGPU streaming, direct `EM_ASYNC_JS` `mapAsync`. |

## Flat Installation into Target Repositories or Global Agent Folders

Within this repository, `.agents/skills/` is the single checked-in flat mirror. Use [`scripts/install_skills.py`](../../scripts/install_skills.py) (stdlib Python, Linux/macOS/Windows) to install skills into external target repositories (`.github/skills`, `.claude/skills`, `.agents/skills`) or global agent directories (`~/.copilot/skills`, `~/.claude/skills`, `~/.codex/skills`):

```bash
# List all skills in the suite
python scripts/install_skills.py --list

# Install into another inference engine repository (auto-symlinks on Unix/DevMode, copies otherwise)
python scripts/install_skills.py --target-repo /path/to/your-inference-engine --agent all

# Install globally for GitHub Copilot, Claude Code, and OpenAI Codex
python scripts/install_skills.py --global --agent all
```
