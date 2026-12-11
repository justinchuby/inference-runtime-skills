---
name: memory-arbitration-elastic-kv-and-expert-tiering
description: Arbitrate physical VRAM/UMA dynamically across MoE expert caches, growing KV caches, prefix caches, and speculative scratch via marginal s/B shadow pricing, side-by-side PooledKv VMM cells, and 2 MiB cold-expert page donation.
surprise_score: 8.1
surprise_tier: 3
effectiveness_score: 8.8
effectiveness_tier: 4
---

# Dynamic Memory Arbitration, Elastic KV & Expert Tiering

## When to Use

Load this skill whenever multiple runtime subsystems compete for a fixed physical VRAM or unified-memory budget—especially long-context MoE serving (`Model + MaxKV > VRAM`), multi-turn agentic sessions, or variable-concurrency servers:

- **Fixed boot-time pool partitions starve either MoE decode, KV growth, or sleeping models**: pre-reserving `256K` KV leaves expert slots cold at short context, while pinning cold experts causes OOM as context grows.
- **Virtual Memory (`cuMemMap` / HIP VMM) wastes `40×–64×` physical VRAM on idle batch slots** when mapping `2 MiB` physical granules per `(layer, head_kind)` tensor.
- **Prefix caches thrash (`0%` multi-turn hit rate)** because the allocator prices KV reserve from `max_context / 2` instead of observed live turn length (`Magnitude #389`).
- **Apple Silicon or Vulkan heaps spike RSS on unvisited KV pages** or oscillate physical `2 MiB` / `64 MiB` pages back and forth across turn boundaries.

Deep-dive reference: [`references/elastic-vmm-and-shadow-pricing-matrix.md`](references/elastic-vmm-and-shadow-pricing-matrix.md), [`docs/cross-pollination/wave3-14-runtime-synthesis.md`](../../../docs/cross-pollination/wave3-14-runtime-synthesis.md), and [`docs/cross-pollination/multi-agent-and-multi-model-serving.md`](../../../docs/cross-pollination/multi-agent-and-multi-model-serving.md).

## Quantitative Crossovers & Equations

Let $M_{\text{phys}}$ be total physical device memory partitioned into fixed granules $\Delta$ (`2 MiB` VMM pages or `64 MiB` `ServingHeap` slabs) across consumers $i \in \{\text{ActiveKV}, \text{ExpertBank}, \text{PrefixCache}, \text{ToolWaitKV}, \text{SleepingModel}, \text{AdapterSlots}, \text{DraftVerify}\}$ with allocations $\sum_i x_i \le M_{\text{phys}}$:

1. **Universal Value-Density (`s/B`) KKT Optimality Condition (`Magnitude serving_heap.rs` × `Opus B2, B16`)**:
   Define each consumer's marginal latency-saved per byte $\mu_i(x_i) = -\partial T_{\text{turn}} / \partial x_i$ (`seconds / byte`):
   $$\mu_{\text{expert}}(e) = \frac{p_{\text{hit}}(e) \cdot (\tau_{\text{host}} - \tau_{\text{vram}})}{B_{\text{expert}}}, \quad
     \mu_{\text{prefix}}(c) = \frac{p_{\text{reuse}}(c) \cdot T_{\text{prefill}}(c)}{B_{\text{block}}(c)}, \quad
     \mu_{\text{sleep}}(m) = \frac{\lambda_m \cdot T_{\text{wake}}(m)}{W(m)}$$
   Tool-wait unpinned KV bids $\mu_{\text{tool}}(s) = P_{\text{return}}(\Delta t) \cdot \min(T_{\text{pf}}, T_{\text{reload}})/B_{\text{kv}}$ and rank-bucketed LoRA slots bid $\lambda_a T_{\text{load},a}/B_{\text{slot}}(r_a)$ ([multi-model-residency-lora-and-sleep-wake](../../../skills/common/multi-model-residency-lora-and-sleep-wake/SKILL.md)). At equilibrium, every non-saturated elastic pool shares equal marginal shadow price $\lambda^*$: $\mu_i(x_i^*) = \lambda^*$, while `ActiveKV` holds hard priority up to observed live token demand.

2. **Anti-Thrash Migration Hysteresis Gate (`Opus B2`)**:
   Reassign granule $\Delta$ from donor $j$ to recipient $i$ over horizon $H$ steps (`H >= 16`) iff net saved time strictly exceeds remap + DMA cost $C_{\text{mig}}$:
   $$\bigl(\mu_i(x_i) - \mu_j(x_j)\bigr) \cdot \Delta \cdot H > C_{\text{mig}}(\Delta), \qquad C_{\text{mig}}(\Delta) = T_{\text{unmap+map}}(\Delta) + \frac{\Delta}{\text{BW}_{\text{tier}}}$$

3. **Observed-Turn KV Reserve vs Static `context / 2` Trap (`Magnitude #389`)**:
   $$\text{KV}_{\text{reserve}} = \max\!\left(B_{\text{live\_kv}},\ \widehat{B}_{\text{observed\_turn}}\right) \ll \frac{L_{\max}}{2} \cdot b_{\text{tok}}$$
   Sizing KV reserve from `L_max / 2` evicted `PrefixCache` slabs on `Qwen3.5-35B-A3B` (`128K` max ctx); switching to observed-turn pricing unlocked **22.7× faster Turn-7 TTFT** (`1.53s -> 0.067s`).

4. **Side-by-Side `PooledKv` Granule Packing (`Basalt kv_pool.cu`)**:
   Packing all $L_{\text{attn}}$ layers' `16 B` position cells side-by-side inside a single virtual address span packs $\lfloor 2\text{ MiB} / (L_{\text{attn}} \cdot B_{\text{cell}}) \rfloor$ token positions across **all layers** into one `2 MiB` physical VMM granule (`0 B` idle batch-slot VRAM vs `160–240 MiB` wasted by per-layer VMM!).

## Step-by-Step Optimization Recipe

1. **Reserve full virtual address spans upfront; back with physical pages only on demand**:
   - Pre-reserve `[max_ctx]` virtual VA at init (`cuMemAddressReserve` on CUDA, `hipMemAddressReserve` on ROCm, `MTLHeapType::Placement` sparse heaps on Metal 4 (`uzu`), `ExtensibleKVCache` in `vLLM #56492`) so base pointers remain **100% invariant across captured CUDA Graphs**.
2. **Use side-by-side `PooledKv` layout instead of per-layer VMM allocations**:
   - Interleave all attention layers' per-position cells (`16 B` `NVFP4`/`Q8`/`Q4` cells) inside shared `2 MiB` VMM granules (`Basalt PooledKv::add_cells`). Call `set_unmapped(live_tokens)` on sequence completion or slot idle to return physical pages immediately (`0 B` idle cost).
3. **Donate cold-expert VRAM granules elastically to growing KV (`KvElastic` + `s/B` Heap)**:
   - Track per-expert frequency (`CLOCK` / `ClassLRU`) and per-prefix reuse (`TLRU` / `s/B` bid). When `ActiveKV` crosses a `2 MiB` / `64 MiB` boundary, evict the lowest-$\mu_j$ cold expert or stale prefix slab (`Strata KvElastic`: **5.27×–6.78×** speedup at `128K–262K` context) rather than failing admission or spilling hot KV to PCIe RAM.
   - Enforce hysteresis `(mu_in - mu_out) * Delta * H > C_mig` (`H >= 16` decode steps) and `512 MiB` OS working-set watermarks (`Basalt #2115`) so single-turn spikes never trigger page ping-pong.
4. **Price multi-turn KV reserve from observed turn footprints, never `max_context / 2`**:
   - Maintain an EMA of actual per-turn token growth $\widehat{B}_{\text{turn}}$ (`Magnitude #389`) so `PrefixCache` and `ExpertBank` retain physical slabs during short-turn agentic loops while cleanly yielding granules if a long turn arrives.
5. **Run the Memory Arbiter CLI Advisor before fixing pool caps**:
   - Execute `python skills/common/memory-arbitration-elastic-kv-and-expert-tiering/scripts/memory_arbiter_advisor.py --vram-mib 24576 --active-kv-mib 4096` to compute exact marginal `s/B` shadow prices, granule splits, and hysteresis gates.

### Reference `s/B` Granule Rebalance Loop

```python
def rebalance_granule(pools, granule_bytes: int, horizon_steps: int, mig_cost_s: float) -> bool:
    # ActiveKV demand is satisfied first; elastic pools bid marginal seconds-saved-per-byte (s/B)
    richest_need = max(pools, key=lambda p: p.marginal_s_per_byte_next_add(granule_bytes))
    poorest_held = min((p for p in pools if p.evictable_bytes >= granule_bytes),
                       key=lambda p: p.marginal_s_per_byte_last_held(granule_bytes))
    gain_s = (richest_need.mu_add - poorest_held.mu_drop) * granule_bytes * horizon_steps
    if richest_need is not poorest_held and gain_s > mig_cost_s:
        poorest_held.donate_granule_to(richest_need, granule_bytes)  # cuMemUnmap -> cuMemMap
        return True
    return False
```

## Cross-Engine Evidence

| Runtime | Commit / Module | Mechanism | Measured Result |
| :--- | :--- | :--- | :--- |
| `Magnitude` | `serving_heap.rs`, `#389` | `64 MiB` universal `s/B` arbiter + observed-turn KV pricing | **22.7×** faster Turn-7 TTFT (`1.53s -> 0.067s`); zero static pool tuning |
| `Strata` | `KvElastic` VMM donor | `2 MiB` cold-expert VMM stage lend to growing KV + reclaim on reset | **5.27×–6.78×** decode speedup at `128K–262K` on 16–24 GB GPUs |
| `Basalt` | `kv_pool.cu` (`PooledKv`) | Side-by-side `16 B` all-layer cells per `2 MiB` VMM granule + `set_unmapped` | **0 B** idle batch-slot VRAM (eliminates `40×–64×` per-layer VMM waste) |
| `vLLM` | `#56492` (`ExtensibleKVCache`) | Pre-reserved VA + post-graph `cuMemMap` physical KV growth | Elastic KV expansion without recapturing CUDA Graphs |
| `uzu` | `metal/placement_heap` | Metal 4 `MTLHeapType::Placement` sparse page-table KV mapping | Zero physical UMA backing for unvisited max-context KV pages |

## Anti-Patterns & Reverted Traps

- **Never allocate separate `2 MiB` `cuMemCreate` granules per `(layer, K/V)` tensor for small cells**: 60 layers × 2 tensors × `2 MiB` burns `240 MiB` minimum even for 16 tokens (`Basalt` `PooledKv` discovery). Pack all layers side-by-side in one pooled virtual span.
- **Never reserve KV headroom using `max_context / 2` heuristics**: On `128K–1M` context models, `max_context / 2` permanently evicts `PrefixCache` and `ExpertBank` slabs even during `2K`-token turns (`Magnitude #389`).
- **Never zero VMM regions *before* mapping every granule across the span on ROCm/HIP**: Calling `hipMemset` on partially mapped virtual ranges corrupts page state (`Strata 5173db096` — map all target granules before zeroing!).
- **Never swap `2 MiB` pages on single-step marginal ties (`H = 1`)**: Without `(mu_in - mu_out) * Delta * H > C_mig`, bursty MoE router skew causes `cuMemMap` TLB shootdown thrash every turn.

## Verification Contract

1. **Pointer-Stability & Zero-Idle-VRAM Gate**: Capture CUDA/HIP Graphs at startup, grow `ActiveKV` from `1K -> 128K` via cold-expert granule donation, then reset sequences and assert `0` graph recaptures and `0 B` idle slot physical backing.
2. **Multi-Turn Workload Replay Gate (`Opus G1`)**: Replay an interleaved trace (short tool-call turns + cached prefixes + one `128K` turn) and verify both p50/p99 TTFT and decode `tok/s` beat fixed boot-time pool splits with `< 1%` granule remap overhead.
3. **Accuracy Gate**: Pass `quantized` or `lossless` tier in [`dual_accuracy_gate.py`](../../../skills/common/five-gate-verification-and-negative-results/scripts/dual_accuracy_gate.py) across `grow -> shrink -> regrow` VMM cycles with `0xff` NaN-poisoned unmapped-tail canary checks.
