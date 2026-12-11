---
name: sub-20us-pcie-roce-and-nvswitch-collectives
description: Replace 40-150 us NCCL small-payload latency in Tensor/Expert Parallelism using 64B PCIe cache-line arrival tokens, 4-chunk Copy-Engine DMA rings, NVSwitch multimem.red + Lamport clear, ConnectX-7 RoCE fused NVFP4+AllReduce, and symmetric T_wire rounding.
surprise_score: 9.4
surprise_tier: 4
effectiveness_score: 6.9
effectiveness_tier: 3
---

# Sub-20 µs PCIe, RoCE & NVSwitch Tensor/Expert Collectives

## When to Use

Load this skill whenever multi-GPU Tensor Parallelism (`TP=2..8`) or Expert Parallelism (`EP`) spends `> 20%` of decode latency inside `ncclAllReduce` / `ncclAllToAll`, or when MoE ranks diverge/hang across GPUs (pairs with [moe-routing-and-out-of-core-streaming](../../../skills/common/moe-routing-and-out-of-core-streaming/SKILL.md)):

- **Small-message decode collectives (`8 KB – 256 KB`) pay `40–150 µs` NCCL protocol overhead** per `AllReduce` (`80–160` collectives/token = `4–15 ms` wasted per token!).
- **PCIe peer-to-peer (`P2P` BAR1) is disabled by IOMMU/virtualization** or SM-driven P2P copies starve compute warps.
- **MoE Expert-Router top-$k$ diverges across TP ranks** due to non-associative ring-allreduce or asymmetric local-vs-wire FP16 rounding.
- **Two-node edge clusters (`2× DGX Spark` / `2× Jetson Thor`) over `200 GbE` ConnectX-7 RoCE** bottleneck on separate GEMM + network `AllReduce` launches.

Deep-dive matrix: [references/collective-transport-matrix.md](references/collective-transport-matrix.md) and [docs/cross-pollination/quantization-graph-fusion-and-collectives.md](../../../docs/cross-pollination/quantization-graph-fusion-and-collectives.md).

## Quantitative Crossovers & Equations

1. **Payload-Size Transport Crossover (`8 KB` – `16 MB`)**:
   $$B_{\text{msg}} = 2 \cdot M \cdot H \implies \begin{cases}
   B_{\text{msg}} \le 256\text{ KB (NVSwitch):} & \text{1-shot PTX } \texttt{multimem.ld\_reduce} + \texttt{multimem.st} \text{ + Lamport clear (`4–8 µs`).} \\
   B_{\text{msg}} \le 512\text{ KB (PCIe P2P):} & \text{NCCL-free 64B cache-line sequence-tagged tokens (`8–18 µs`).} \\
   B_{\text{msg}} \le 2\text{ MB (No P2P / IOMMU):} & \text{Pinned host staging + 4-chunk Copy-Engine DMA ring.} \\
   B_{\text{msg}} > 2\text{ MB (Prefill):} & \text{2-shot Reduce-Scatter + AllGather or MoE Row Reduce-Scatter (`-41%` bytes).}
   \end{cases}$$

2. **Mandatory Symmetric Wire-Precision Law (`TS-SWC`, `llama.cpp #22299` × `TensorFold`)**:
   Every TP rank $r \in \{0..R-1\}$ **must compute identical bit-exact router inputs** before MoE gating:
   $$y_i = \bigoplus_{r=0}^{R-1} \text{cast}_{T_{\text{wire}}}\!\left(y_i^{(r)}\right) \quad \text{accumulated in fixed rank order } 0 \to R-1 \text{ in FP32}.$$
   Never keep rank $r$'s local partial in FP32 while receiving peer partials in BF16/FP16 — the 1-ULP asymmetry flips borderline MoE `top_k` selections and hangs/corrupts subsequent layers!

## Step-by-Step Optimization Recipe

1. **NVLink / NVSwitch (`SM90/SM100`): 1-Stage vs 2-Stage `512/256 KiB` Crossover + FTZ-Safe Lamport Clear (`FlashInfer #1749`, `vLLM`, `SGLang`)**:
   - Dispatch **1-stage All-to-All / `multimem` broadcast** for small decode payloads (`<= 256 KiB` on TP4, `<= 512 KiB` on TP8) to halve barrier count, switching to **2-stage `multimem.ld_reduce` + `multimem.st` Reduce-Scatter + AllGather** above `256/512 KiB` (`vLLM trtllm_allreduce_fusion`).
   - **Lamport `-0.0` FTZ Guard (`vLLM`, `SGLang`)**: When using `-0.0` (`0x8000` BF16 / `0x80000000` FP32) as the Lamport empty-slot sentinel to eliminate trailing barriers, **compare raw integer bits (`__float_as_uint(val) == 0x80000000u`) and map incoming `-0.0` payload outputs to `+0.0` before writing** — standard float `val == -0.0f` or FTZ (`Flush-to-Zero`) silently treats valid `0.0` activations as "not arrived" and deadlocks!
2. **PCIe Workstations (`2×–8× RTX / L40S`): 64-Byte Cache-Line Sequence Tokens (`TensorFold #2279, #3125`)**:
   - Bypass NCCL for decode payloads `<= 512 KB`: split payload into **64-byte PCIe cache-line packets** where the final 4 bytes carry a monotonically increasing `uint32_t step_epoch` tag (or pack `FP14` data + `2-bit` rolling flag per `uint16_t`).
   - Spin-poll peer BAR1/pinned slots with `ld.volatile.global.u32` / `ld.acquire.sys.global` — zero separate flag barrier, zero buffer-clear pass!
   - When IOMMU blocks BAR1 P2P, pipeline **4 chunks across async Copy Engines (`cuMemcpyDtoHAsync` + `cuMemcpyHtoDAsync`)** through NUMA-local pinned host rings (`TensorFold #3125`).
3. **2-Node ConnectX-7 `200 GbE` RoCE (`Spark` / `Thor`): Fuse `NVFP4` GEMM + RDMA `AllReduce` (`TRT-Edge 5136119f`)**:
   - Embed GPUDirect RDMA / UCX / IBGDA `put_nbi` tile signaling directly into `o_proj` and `down_proj` epilogues so completed output tiles cross the `200 GbE` NIC while trailing GEMM tiles are still computing (`~1.8×` 2-node scaling).
4. **Cut Collective Count & Volume Algebraically (`TensorFold #2977, b00f466b`, `llama.cpp #26490`)**:
   - Delay shared-expert reduction to sum `y_routed_local + y_shared_local` **once** (`3 -> 2` collectives/layer).
   - On MoE prefill (`M >= 128`), replace `AllReduce` with **Row Reduce-Scatter (`-41%` fabric bytes, `+26.5–33.9%` PP)** so post-attention RMSNorm, router, and shared expert run on $M / R$ rows per GPU!
   - On vocab readout (`lm_head`), reduce shard-local `(max_logit, token_id)` (`8 bytes/rank`) instead of gathering `[B, V]` logits (**+5.22%** decode).

### Reference 64B Tagged PCIe Packet & Symmetric `T_wire` Reduction

```cpp
struct alignas(64) TaggedPcieLine {
  uint16_t payload_bf16[30]; // 60 bytes (30 BF16 activations pre-rounded to wire type!)
  uint32_t step_epoch;       // 4 bytes monotonic sequence tag — eliminates separate barrier & zeroing!
};
static_assert(sizeof(TaggedPcieLine) == 64, "Must match exact 64B PCIe root-complex cache line");

// Deterministic rank-0..R-1 FP32 accumulation over identically wire-rounded BF16 partials
__device__ __nv_bfloat16 reduce_symmetric_wire(const __nv_bfloat16* rank_vals, int num_ranks) {
  float acc = 0.0f;
  #pragma unroll
  for (int r = 0; r < num_ranks; ++r) {
    acc += __bfloat162float(rank_vals[r]); // Local rank WAS ALSO cast through __nv_bfloat16 first!
  }
  return __float2bfloat16_rn(acc);
}
```

## Cross-Engine Evidence

| Runtime | Commit / PR | Mechanism | Measured Result |
| :--- | :--- | :--- | :--- |
| `TensorFold` | `#2279`, `#3125`, `#2977`, `b00f466b` | PCIe 64B tokens + 4-chunk CE DMA ring + MoE Row-RS + local argmax | **`< 15 µs` PCIe AR**, **+33.9% TP PP** (`-41%` bytes), **+5.22%** decode |
| `FlashInfer` & `vLLM` | `#1749`, `#6346` | NVSwitch `multimem` Lamport AR + GIN/NVLS persistent `MegaMoE` | **Sub-10 µs** decode AR; **-48%** 8×B200 MoE latency |
| `TensorRT-Edge-LLM` | `5136119f` | ConnectX-7 `200 GbE` RoCE fused `NVFP4` GEMM + AllReduce (`TP=2`) | **~1.8×** 2-node scaling on `DGX Spark` / `Jetson Thor` |
| `llama.cpp` | `#22299`, `#26490` | Symmetric `T_wire` pre-rounding + delayed shared-expert AR | **0 router divergences** over 100K MoE tokens; `-33%` MoE AR calls |

## Anti-Patterns & Reverted Traps

- **Calling `ncclAllReduce` on `< 128 KB` PCIe decode tensors**: Wastes `40–120 µs` per call (`> 6 ms/tok` on 80-layer models) in LL128/Ring protocol state machines.
- **Accumulating `float_local + float(bf16_remote)` before MoE routers (`llama.cpp #22299`)**: Guarantees eventual rank split-brain and collective deadlock on `Qwen3-MoE` / `DeepSeek-V3`.
- **SM-copying across PCIe without P2P BAR1**: Causes uncoalesced `32B` root-complex thrashing; switch to 4-chunk async Copy-Engine pinned rings (`#3125`).

## Verification Contract

1. Run a `10,000`-token `TP=2/4` greedy decode soak on an MoE model asserting **bit-identical `token_sha256` across all ranks (`rank 0 == rank k`) and vs `TP=1`**.
2. Measure standalone `32 KB` `AllReduce` inside a captured CUDA Graph and verify latency `< 20 µs` on PCIe Gen4/5 (`< 10 µs` on NVSwitch):
   ```bash
   # Inspect PCIe P2P BAR1 topology & IOMMU status before selecting transport
   nvidia-smi topo -m
   nvidia-smi topo -p2p r
   # Profile graph-captured collective duration in Nsight Systems
   nsys profile --trace=cuda,nvtx --cuda-graph-trace=node ./bench_tp_allreduce --bytes 32768
   ```
3. **Verify MoE prefill Row Reduce-Scatter** reduces cross-GPU bytes by `>= 38%` relative to pre-router `AllReduce` and passes `dual_accuracy_gate.py --tier lossless` ([five-gate-verification-and-negative-results](../../../skills/common/five-gate-verification-and-negative-results/SKILL.md)).
