---
name: unified-memory-residency-and-command-encoders
description: Prevent 56x macOS Metal residency thrashing via <=32 sharded MTLResidencySets + default-on idle keepalive, pack varlen ragged batches (3.02x), reorder 64-node byte-range hazards, route bimodal ANE vs GPU ViT, and scale TB5 RDMA (jaccl) MoE/dense clusters.
surprise_score: 9.2
surprise_tier: 4
effectiveness_score: 8.4
effectiveness_tier: 4
---

# Apple Unified Memory Residency, Command Encoders, Bimodal ANE & TB5 RDMA

## When to Use

Load this skill whenever optimizing memory residency, Metal command encoding, ragged batching, Apple Neural Engine (`ANE`) multimodal routing, host wakeup latency, or multi-Mac Thunderbolt 5 (`TB5`) inference on macOS / iOS (`M1–M6`, `A17–A19`, `Mac Studio` clusters; complements [liveness-safe-graph-fusion-and-arenas](../../../skills/common/liveness-safe-graph-fusion-and-arenas/SKILL.md) and [zero-bubble-async-pipeline-and-sampling](../../../skills/common/zero-bubble-async-pipeline-and-sampling/SKILL.md)):

- **Catastrophic `-98%` throughput collapse (`21.96 -> 0.39 tok/s`)** near `iogpu.wired_limit_mb`, or **`15×` post-idle TTFT / `78.9%` paused-decode stalls** when XNU silently unwires idle `MTLResidencySet` pages between turns (`Magnitude #318`, `TensorFold`).
- **Multi-request continuous batching wastes `3×` prefill/decode compute** on left-padded rectangular batches (`mlx-lm BatchGenerator` vs `vLLM Metal` packed varlen).
- **CPU encoding / barrier overhead across 60–100 layers**, crashes at Metal's `500,000` resource-descriptor limit, or **`15–25%` iOS decode loss** from XNU `waitUntilCompleted` P$\to$E core demotion (`LiteRT-LM`).
- **Choosing ANE vs Metal GPU for ViT/audio encoders**, or **TB5 RDMA Tensor Parallelism (`TP`) vs Reverse-Rank Pipeline Parallelism (`PP`)** for dense vs sparse MoE models.

Deep-dive reference: [references/metal-residency-encoder-and-tb5-matrix.md](references/metal-residency-encoder-and-tb5-matrix.md), [mlx-and-metal-fastpath-and-effectiveness.md](../../../docs/forensics/mlx-and-metal-fastpath-and-effectiveness.md), and [mlx-metal-moe-and-multimodal-synthesis.md](../../../docs/cross-pollination/mlx-metal-moe-and-multimodal-synthesis.md).

## Quantitative Crossovers & Equations

1. **First-Fit Sharded `MTLResidencySet` & Idle Wire Keepalive (`mlx-core #4211, #4883`, `Magnitude d21dd16`, `TensorFold`)**:
   macOS evicts `MTLResidencySet`s **all-or-nothing**. First-fit sharding across $S \le 32$ sets obeys:
   $$S \le 32, \qquad \text{Cap}(\text{Set}_i) = \max\!\left(64\text{ MiB},\ 0.05 \cdot \text{RecommendedMaxWorkingSetSize}\right)$$
   - Restores **`0.39 -> 21.96 tok/s` (`56.3×`)** on a 305 GB model (`512 GB` M3 Ultra); **exclude caller-owned/no-copy `mmap` (`bytesNoCopy`) and oversized single buffers** (`#4883`). Uncapping `ExpertBank` to `recommendedMaxWorkingSetSize` adds **`+69.9%` decode** (`Magnitude #383`).
   - **Default-on idle keepalive (`model > 0.50 * RAM`)**: XNU unwires idle GPU sets after seconds of chat pause (`MLX resident.cpp:52` leaves refresh off by default!). Periodic keepalive (`Magnitude d21dd16` `100 ms` worker, `llama.cpp` `5 ms` `requestResidency` tick for `3 min` + 1B dummy blit, `TensorFold` idle keepalive) cuts post-idle TTFT **`15×` (`1.95–2.61 s -> 0.13–0.15 s`)**.

2. **Bimodal ANE vs Metal GPU Multimodal Crossover (`LiteRT-LM`, `uzu`, `TensorFold #643`)**:
   Per-layer unfused ANE working set $W_{\text{ANE}}(L) = 8Ld + 2HL^2$ spills ANE SRAM (`~24–32 MiB`) quadratically above $L_{\text{spill}}$, whereas Flash-style Metal GPU attention streams $O(Ld)$:
   - **Phones (`A17/A18 Pro`, 6-core GPU vs 16-core ANE)**: ANE wins **`~8×`** (`61.8 ms vs 487.8 ms` on `A18 Pro`, `LiteRT-LM`).
   - **Max/Ultra Macs (`40–80` GPU cores)**: Standalone ANE wins only inside a narrow mid-$L$ band (`L in [75, 1205)` at `d=1024, H=16`) or when **overlapped concurrently with live GPU decode** (`0.04` vs `3.36` decode tokens lost). Enforce `B_ane_fp16 + B_model <= 0.70 * RAM` (`TensorFold #643`: unmanaged CoreML weights caused `62 GB` swap) and gate FP16 precision drift (`-0.01%` decode / `-75%` TTFT @ 5.6K on M1 Ultra column split).

3. **Thunderbolt 5 RDMA (`jaccl`) TP vs Reverse-Rank PP Break-Even $\alpha^*$ (`mlx-core`, `mlx-lm`)**:
   With $N$ nodes, active step weights $W_{\text{active}}$ (`20 GB` MoE vs `400 GB` dense), fabric $\text{BW}_{\text{mem}}$, and $2L_{\text{layers}}$ `AllReduce`s per step ($2(N-1)\alpha$ latency):
   $$\alpha^* \approx \frac{T_{\text{single}}(1 - 1/N)}{4 L_{\text{layers}} (N - 1) - N}, \qquad T_{\text{single}} = \frac{W_{\text{active}}}{\text{BW}_{\text{mem}}}$$
   - **Dense `400 GB` (`M3 Ultra`)**: $\alpha^* \approx 547\ \mu\text{s}$ — both TB5 RDMA (`8.9 µs`) and TCP win with TP.
   - **Sparse MoE `20 GB` active (`816B-A42B`)**: $\alpha^* \approx \mathbf{25\ \mu\text{s}}$ — TCP (`~300 µs`) collapses TP below 1-node speed, whereas TB5 UC-QP RDMA scales **`15.74` (2-PP) $\to$ `24.99` (2-TP) $\to$ `36.73 tok/s` (4-TP)**. Reverse-Rank PP (`last layers on rank 0`) gives **`1.8×` 64K TTFT** (`35 -> 63 tok/s`) and capacity scaling, never `BS=1` decode speed.

## Step-by-Step Optimization Recipe

1. **First-Fit `<= 32` Residency Shards + Default-On Idle Keepalive + Safe Teardown**:
   - Pack dynamic KV, activations, and wired `ExpertBank` into `<= 32` `MTLResidencySet`s (`max(64 MiB, 5% rec_ws)` per set), excluding `bytesNoCopy` `mmap` buffers; synchronize all `MTLCommandQueue`s before lowering wired limits (`mlx-lm a72e31d`).
   - Run an automatic keepalive worker (`5–100 ms` `requestResidency` bounded by a `3 min` idle timeout) whenever resident bytes exceed `50%` of RAM.
2. **Byte-Range Untracked Single Encoder + 64-Node DAG Lookahead + Packed Varlen Batching**:
   - Allocate buffers with `MTLHazardTrackingModeUntracked`, track `[offset, offset+len)` byte ranges (`uzu` `MTL4ComputeCommandEncoder` `RangeSet<u64>` or `llama.cpp` `mem_ranges`) rather than coarse whole-`MTLBuffer` sets, and run a **64-node greedy topological reorder** (`ggml-metal-common.cpp:384–573`, `-30–50%` barriers/token). Auto-split command buffers at **`450,000`** cumulative descriptors (Metal ceiling: `500,000`).
   - For continuous batching (`BS > 1`), pack ragged `cu_seqlens` tokens into paged KV (`vLLM Metal 7c93bc0`: **`3.02×` faster**, `10.99 -> 3.64 s`, vs left-padded `BatchGenerator`).
3. **ARM64 `LDAXR / WFE` Completion (`LiteRT-LM 39889f6f`) & `VisionFeatureCache`**:
   - Signal an atomic word + `__sev()` inside `addCompletedHandler:` and wait in userspace via `LDAXR` + `WFE` + `CLREX` so XNU/CLPC never demotes the decode thread from P-cores to E-cores (**`+15–25%` decode** measured on iPhone 15 Pro `A17 Pro`).
   - Cache vision/audio embeddings by content hash (`mlx-vlm VisionFeatureCache` **`6.1×`** multi-turn VLM; `LiteRT-LM` **`10.4×`** audio reuse) before routing encoders between ANE and Metal GPU.
4. **TB5 `jaccl` UC-QP RDMA (`mlx-core #3927, #4824`)**:
   - Elevate RDMA pollers to `QOS_CLASS_USER_INTERACTIVE`, pre-register `ibv_reg_mr` rings striped across dual TB5 cables, use **TP** when $\alpha < \alpha^*$ (mandatory RDMA for MoE!), and **chunked Reverse-Rank PP** for long-prefill or slow-link topologies.

### Reference First-Fit Residency Sharder & Byte-Range Hazard Tracker

```cpp
size_t assign_residency_set(std::vector<size_t>& set_bytes, size_t alloc_bytes, size_t rec_ws) {
  const size_t cap = std::max<size_t>(64ULL << 20, rec_ws / 20); // max(64 MiB, 5% rec_ws)
  for (size_t i = 0; i < set_bytes.size(); ++i)
    if (set_bytes[i] + alloc_bytes <= cap) { set_bytes[i] += alloc_bytes; return i; }
  if (set_bytes.size() < 32) { set_bytes.push_back(alloc_bytes); return set_bytes.size() - 1; }
  auto it = std::min_element(set_bytes.begin(), set_bytes.end()); // Spill to emptiest of 32 sets
  *it += alloc_bytes;
  return static_cast<size_t>(it - set_bytes.begin());
}
```

## Cross-Engine Evidence

| Runtime | Commit / PR | Mechanism | Measured Result |
| :--- | :--- | :--- | :--- |
| `mlx-core` & `Magnitude` | `#4211`, `#4883`, `d21dd16`, `#383` | `<=32` first-fit `MTLResidencySet` + `100 ms` keepalive + uncapped `ExpertBank` | **56.3×** (`0.39->21.96 tok/s`); fixes `78.9%` paused decode; **+69.9%** MoE |
| `TensorFold` & `llama.cpp` | `idle_keepalive`, `ggml-metal` | Default-on idle wire keepalive (`5 ms`/dummy blit) + 64-node byte-range reorder | **15×** post-idle TTFT (`2.61->0.13 s`); `-30–50%` Metal barriers/tok |
| `vLLM Metal` & `mlx-vlm` | `7c93bc0`, `30d5ef6` | Packed varlen ragged attention + paged KV; `VisionFeatureCache` LRU | **3.02×** batched serving (`10.99->3.64 s`); **6.1×** multi-turn VLM |
| `LiteRT-LM` & `mlx-lm` | `39889f6f`, `#3927/#4824`, `909c081` | `LDAXR/WFE` wait (`A17 Pro`), `A18 Pro` ANE ViT, TB5 `jaccl` TP & Reverse-Rank PP | **+15–25%** phone decode; **8×** phone ANE ViT; **36.73 tok/s** 4-node 816B TP |

## Anti-Patterns & Reverted Traps

- **Leaving `MTLResidencySet` idle refresh disabled on `> 50%` RAM models (`MLX resident.cpp:52`, `Magnitude #318`)**: XNU silently unwires GPU pages during user reading pauses, causing `1.9–2.6 s` re-fault spikes on the next turn.
- **Left-padded rectangular batching (`mlx-lm BatchGenerator`)**: Wastes attention/MLP FLOPs and KV bandwidth on pad tokens (**`3.02×` slower** than packed varlen).
- **Routing desktop-Mac decode or `L > L_spill` ViT to CoreML/ANE, or exceeding `70%` RAM with unmanaged ANE weights (`TensorFold #643`)**: Triggers quadratic ANE SRAM spills, FP16 drift, and `62 GB` macOS swap storms.
- **Running sparse MoE Tensor Parallelism over TCP (`alpha ~ 300 µs > alpha* ~ 25 µs`)**: `120+` per-step `AllReduce`s overwhelm `W_active` savings; require TB5 RDMA (`~9 µs`) or fall back to PP.

## Verification Contract

1. Validate residency sharding, ANE vs GPU encoder crossovers, and TB5 $\alpha^*$ break-even via `apple_metal_mlx_and_uma_advisor.py`:
   ```bash
   python skills/platforms/apple-silicon-metal/metal-simdgroup-nax-and-quant-kernels/scripts/apple_metal_mlx_and_uma_advisor.py \
     uma-residency --chip m3ultra --model-gb 305 --kv-gb 12 --idle-ms 2000 --json
   python skills/platforms/apple-silicon-metal/metal-simdgroup-nax-and-quant-kernels/scripts/apple_metal_mlx_and_uma_advisor.py \
     tb5-cluster --chip m3ultra --nodes 4 --model-gb 400 --active-gb 20 --json
   ```
2. Assert `vm_stat` `pageins == 0` and `< 5%` Turn-2 TTFT regression after a `5 s` idle pause on a `75–85%` RAM model, plus `0` `MTL_DEBUG_LAYER=1` untracked hazard errors (`< 450,000` descriptors/CB).

