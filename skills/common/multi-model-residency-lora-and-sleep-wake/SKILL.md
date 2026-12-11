---
name: multi-model-residency-lora-and-sleep-wake
description: Multiplex base models and LoRA adapters via rank-bucketed Multi-LoRA + Cake MoE binning, VA-preserving VMM sleep/wake, ski-rental residency, GDSF eviction, Green Context co-residency, and Scout-to-Reasoner Cache Bridge handoff.
surprise_score: 8.1
surprise_tier: 3
effectiveness_score: 7.7
effectiveness_tier: 3
---

# Multi-Model Residency, Batched Multi-LoRA & VMM Sleep/Wake

## When to Use

Load this skill when building or tuning an inference runtime that serves **multiple LoRA adapters, bursty multi-model catalogs exceeding HBM/UMA, co-resident encoder/verifier/prefill + decode pipelines, or multi-model Scout$\to$Reasoner agent escalation**:

- **Many fine-tuned variants share one base checkpoint**, or cold adapters starve indefinitely when GPU adapter slots fill (`max_loras` skip starvation), or one wide-rank adapter pads all slots.
- **Idle models waste HBM** or cold model reloads destroy captured CUDA Graphs (`cudaGraphExec_t`), leak `4–12 GiB` graph scratch pools, crash NCCL collectives, or corrupt speculative drafters.
- **Co-locating two decode engines on one GPU halves KV capacity with `0%` throughput gain**, or count-based LRU evicts a `70 GiB` reasoner for a `0.4 GiB` embedder.
- **Escalating a `32K–256K` trajectory from a fast Scout model to a heavy Reasoner** incurs a `10–30 s` full re-prefill stall.

Deep-dive references: [`references/multi-lora-and-vmm-sleep-wake-internals.md`](references/multi-lora-and-vmm-sleep-wake-internals.md), [`references/co-residency-gdsf-and-cross-model-handoff.md`](references/co-residency-gdsf-and-cross-model-handoff.md), and [`docs/cross-pollination/multi-agent-and-multi-model-serving.md`](../../../docs/cross-pollination/multi-agent-and-multi-model-serving.md).

## Quantitative Crossovers & Equations

Let $W$ be base weight bytes, $A$ be distinct active adapters of rank $r_a$ with adapted-module byte factor $\beta$, $T_{\text{wake}}$ be wake reload latency, and $f_{\text{rent}}$ be shadow HBM rent per byte-second:

1. **Batched Multi-LoRA Overhead & Break-Even (`Law 6`)**:
   $$\psi = \frac{\sum_{a=1}^A r_a \cdot \beta}{W}, \qquad \sum_{a=1}^A r_a \lesssim \frac{W}{\beta}$$
   Segmented shrink/expand ($Y_i = X_i W + s_{a_i}(X_i A_{a_i}) B_{a_i}$) stays hidden behind base-weight streaming while $\psi \ll 1$. When a single hot adapter exceeds traffic share $p_{a^*} > p_{\text{knee}}$ where shrink/expand kernel tax exceeds merged-replica rent, split $a^*$ onto merged quantized weights.

2. **Ski-Rental Sleep Timeout ($\tau_{\text{sleep}}$) & L1 Pinned-RAM Knapsack (`Law 7`)**:
   $$\tau_{\text{sleep}} = \frac{(c + w) \cdot T_{\text{wake}}}{W \cdot f_{\text{rent}}} \quad \left(\text{keep in HBM iff } \frac{1}{\lambda_{\text{arr}}} < \tau_{\text{sleep}}\right), \qquad V_{\text{pin}}(m) = \frac{\lambda_m \bigl(T_{L2}(m) - T_{L1}(m)\bigr)}{W_{\text{host}}(m)}$$
   Rank sleeping checkpoints for L1 pinned host DRAM (`Level 1` PCIe DMA wake) vs L2 NVMe/network reload (`Level 2` `0 B` host RAM) by $V_{\text{pin}}(m)$, and schedule concurrent wakes on the shared PCIe/NVMe link via **Earliest-Deadline-First (`EDF`)**.

3. **Spatial Co-Residency Complementarity ($G$) & `GDSF` Clock Eviction (`Law 8`)**:
   $$G = \frac{\sum_i \max(c_i, m_i)}{\max\!\left(\sum_i c_i,\; \sum_i m_i\right)}, \qquad H(m) = L_{\text{clock}} + \text{freq}(m) \cdot \frac{T_{\text{load}}(m)}{W(m)}$$
   Co-locate distinct models spatially iff **$G > 1.12$** (compute-bound ViT/verifier/prefill $c_1 \gg m_1$ + bandwidth-bound decode $m_2 \gg c_2$); two decode-bound models yield $G \approx 1.00$ and must time-slice via VMM sleep/wake instead. Evict multi-model catalogs by `GDSF` clock $H(m)$, never unweighted count-LRU.

## Step-by-Step Optimization Recipe

1. **Build rank-bucketed, starvation-free Batched Multi-LoRA (`Law 6`)**:
   - Pre-sort batch token rows stably by `adapter_slot` (`-1` sentinel for unadapted base rows) into fixed-address graph metadata tensors **before** replaying captured CUDA/HIP Graphs.
   - Partition HBM adapter slots into discrete rank buckets (`{8, 16, 32, 64}`) instead of padding all slots to $\max_a r_a$. Under Tensor Parallelism, AllGather the `[M, r]` shrink intermediate on column-parallel layers and fuse base + LoRA into a single AllReduce on row-parallel layers.
   - On routed MoE layers, bin `(adapter_id, expert_id)` jointly (`Cake`), dispatching `BGMV` for `< 4` routes/bin and `TMA GEMM` for `>= 4` routes/bin. Prevent cold-adapter starvation via a bounded-wait `LoRADrainer` + side-stream `LoRAOverlapLoader`, and key KV blocks by immutable `(canonical_adapter_uid, adapter_version)`.
2. **Implement VA-preserving VMM Sleep/Wake with quiescent barriers (`Law 7`, `Gate G11`)**:
   - Allocate tagged `weights`, `kv_cache`, and **graph-private scratch pools** via virtual address reservations (`cuMemAddressReserve`; on ROCm, retain a placeholder VA + guard granule across unmap).
   - Sleep sequence: `quiesce_inflight_requests -> collective_rank_barrier -> optional_D2H_L1_backup -> cuMemUnmap + cuMemRelease (weights, kv_cache, graph_scratch)` while keeping `cudaGraphExec_t` topology intact (re-registering or disabling graph-pinned NCCL handles).
   - Two-phase wake: `map_weights -> in_place_reload_and_repack + refresh_derived_FP8_scales + verify_or_reload_drafter -> map_kv_cache -> increment weight_reload_epoch`.
3. **Gate spatial co-residency on $G > 1.12$ (`8-SM` Green Contexts) and evict via `GDSF` (`Law 8`)**:
   - Partition SMs on **8-SM boundaries** (`SM90`/`SM100` CUDA Green Contexts) only for orthogonal compute+bandwidth pairs; share content-addressed multimodal encoder outputs; and on UMA (`Apple Metal`, `Linux APU`), enforce **one host-wide wired-memory budget** across all co-resident engines.
4. **Escalate Scout$\to$Reasoner context via the 5-tier Handoff & `Bridge-then-Heal` ladder (`Law 9`)**:
   - Prefer `Shadow Delta-Prefill -> Host Prefix Reload+Delta -> Scoped Disk Reload+Delta -> Exact Re-Prefill`. When $L \ge 32\text{K}$ and target KV is cold, run calibrated `Cache Bridge` (**IEEE `FP64` inverse RoPE** $\to$ multi-layer ridge + target token embedding $E_T(\text{id}_t)$ $\to$ forward RoPE + **two-sided linear $A \cdot S \cdot B$ GDN state map** + **12-token native tail replay**) for immediate token 1, then **heal exact target KV asynchronously before any second bridge hop**.
5. **Run the 8-subcommand Multi-Model & Agent CLI Advisor**:
   - Execute `python skills/common/multi-model-residency-lora-and-sleep-wake/scripts/multi_model_agent_advisor.py --self-test` and evaluate `lora`, `sleep`, `coreside`, `tool-wait`, `chunk`, `fanout`, `schedule`, and `keycheck`.

## Cross-Engine Evidence

| Runtime | Commit / Module | Mechanism | Measured / Verified Effect |
| :--- | :--- | :--- | :--- |
| `vLLM V1` & `torch_memory_saver` | `cumem.py`, `#59909`, `#67787`, `#59335`, `f6795684` | VA-preserving L1/L2 sleep + graph-scratch release; `-1` base LoRA sort; immutable LoRA KV hash | Sub-second L1 wake keeping CUDA Graphs intact; eliminates `4–12 GiB` sleep leak |
| `FlashInfer` | `#5727` (`vllm_lora` Cake), `green_ctx.py` | Joint `(adapter, expert)` MoE binning (`>=4 -> TMA GEMM`); 8-SM aligned Green Contexts | **1.37×–1.65×** routed MoE Multi-LoRA speedup on H100, B200 & GB300 |
| `SGLang` | `#19820` (`LoRADrainer`, `LoRAOverlapLoader`) | Bounded-wait slot drain + async side-stream adapter H2D DMA | Eliminates unbounded cold-adapter queue starvation under Zipf skew |
| `Strata` | `3b4c803c4` (`q4_cache_bridge.cpp:517-1072`) | `FP64` inv-RoPE + ridge + $E_T(\text{id}_t)$ + $A \cdot S \cdot B$ GDN map + 12-tok tail replay | Migrates live long-context hybrid QSA+GDN state across models with `0` full re-prefill |
| `ExecuTorch` & `LiteRT-LM` | `73f5b20d`, `4d4fd6e5` | Shared read-only `Program` constant segment across sessions; rank-0 LoRA zero-init guard | Multi-session edge co-residency without duplicating base weights or NaN poisoning |

## Anti-Patterns & Reverted Traps

- **Never unmap weights/KV while omitting CUDA Graph private scratch pools (`vLLM #59909`) or leaving `NCCL_GRAPH_REGISTER=1` handles stale (`#54108`)**: Leaks `4–12 GiB` HBM during sleep or crashes post-wake TP collectives.
- **Never stream replacement weights into Level-2 woken buffers without re-packing quantized layouts, refreshing derived FP8 scales (`#61240`), and preserving/reloading speculative drafter weights (`#62405`)**: Produces immediate `NaN`s or silent accuracy collapse.
- **Never skip waiting cold-LoRA requests indefinitely when `active_loras == max_loras` (`Opus B25`) or pad all slots to a single `r=128` outlier (`B26`)**: Starves tail tenants and wastes `4–8×` adapter HBM/SRAM.
- **Never co-locate two memory-bandwidth-bound decode models on one GPU (`G ~ 1.0`) or let co-resident UMA processes independently wire `>50%` RAM (`B29`)**: Halves KV pool capacity and triggers macOS/Linux swap thrash.
- **Never chain approximate cross-model `Cache Bridge` hops (`A -> B -> C`) without exact target KV healing (`B31`)**: Approximation error compounds as $1 - (1 - \varepsilon)^k$.

## Verification Contract

1. **Gate `G11-A` (20-Cycle Sleep/Wake & Weight-Reload Torture)**: Cycle `active -> drain+barrier -> sleep(L1 & L2) -> peer model -> wake + reload -> CUDA graph replay + TP + drafter` 20 times; assert sleeping HBM $\le 64\text{ MiB}$, `0` NCCL/HIP/drafter errors, incremented `weight_reload_epoch`, and `G2` logit parity.
2. **Gate `G11-B` (`Cache Bridge` Fidelity & Single-Hop Guard)**: On `>= 32K` Scout$\to$Reasoner handoffs, assert token-1 TTFT $\le 0.15 \times T_{\text{prefill}}$, top-20 KL p99 $\le 0.02$, RULER/tool-JSON within `1.0 pt` of exact target prefill, and hard rejection of `bridged -> bridged` 2-hop chains before background heal.
3. **Gate `G9/G10` (Multi-LoRA Fairness & Isolation)**: Under 12 Zipf-skewed adapters (`r in {8, 64}`), verify cold-adapter p99 TTFT $\le 2.5\times$ median (`LoRADrainer`) and `0` cross-adapter KV hits after slot eviction/reuse.
