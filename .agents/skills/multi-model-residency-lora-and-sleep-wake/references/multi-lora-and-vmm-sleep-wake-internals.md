# Batched Multi-LoRA Internals & VA-Preserving VMM Sleep/Wake Mechanics

## 1. Five-Regime Multi-Model & Adapter Architecture Matrix

| Regime | Sharing Granularity | Memory Footprint ($N$ Models) | Switch Latency | Optimal Workload |
|---|---|---|---|---|
| **1. Batched Multi-LoRA** | Shared frozen base weights + rank-bucketed adapter pool | $W_{\text{base}} + \sum_{s=1}^{S_{\text{gpu}}} B_{\text{slot}}(r_s)$ | `0 ms` (in-batch) / `< 2 ms` async H2D slot swap | Dozens to thousands of fine-tunes on 1 backbone (`\psi << 1`) |
| **2. VA-Preserving VMM Sleep/Wake (`L1` / `L2`)** | Dedicated Virtual Address ranges sharing physical `2 MiB` HBM handles | Active $W_a$ in HBM; `L1` sleeping in pinned RAM, `L2` `0 B` RAM | `L1`: `0.2–0.8 s` PCIe DMA; `L2`: `1.5–6 s` NVMe/net + repack | Bursty RL rollouts (`actor <-> critic <-> ref`), multi-checkpoint serving (`1/\lambda > \tau_{\text{sleep}}`) |
| **3. Spatial Co-Residency (`Green Contexts`)** | Partitioned SMs (`8-SM` multiples) + isolated HBM pools | $\sum_i (W_i + B_{\text{KV},i}) \le M_{\text{phys}}$ | `0 ms` (simultaneous) | Orthogonal profiles ($G > 1.12$): ViT/audio encoder, reward verifier, or prefill + decode |
| **4. Multi-Process / Node `GDSF` Router** | Independent engine workers managed by central `GDSF` broker | $\sum_{m \in \text{Resident}} W_m \le M_{\text{cluster}}$ | `0 ms` warm / $T_{\text{load}}(m)$ cold | Heterogeneous architectures, isolation-critical enterprise catalogs |
| **5. Disaggregated `EPD` Pipeline** | Dedicated Encoder $\to$ Prefill $\to$ Decode pools over NIXL/RDMA/DMA-BUF | Specialized per phase (`W4A4` prefill vs `W4A8/W4A16` decode) | `< 5 ms` KV/embedding transfer | High-throughput multimodal & long-context clusters or NPU-prefill + GPU-decode SoCs |

---

## 2. Batched Multi-LoRA Kernel & Scheduler Implementation Checklist

1. **Graph-Safe Token-to-Adapter Pre-Sorting (`vLLM #67787` `0c4fe706`)**:
   - Maintain fixed-address device metadata arrays: `sorted_token_ids[M_pad]`, `adapter_slot_ids[S_max]`, `adapter_token_start[S_max + 1]`.
   - Map unadapted base-model tokens to sentinel `-1`: they participate in the dense base GEMM $X W$ and are excluded from `adapter_token_start` ranges so shrink/expand launches zero wasted CTAs on base rows.
   - Guard rank-`0` / disabled module slices with explicit zero-skip predicates (`LiteRT-LM 4d4fd6e5`) so uninitialized adapter buffers never inject `NaN`s.
2. **Tensor-Parallel Communication Folding (`vLLM base_linear.py:180-310`)**:
   - **Column-Parallel Linear (`QKV`, `gate_up`)**: Shard $A$ along input $K$ if needed or replicate $A$, AllGather the tiny `[M, r]` intermediate (`r <= 64 << N`), then expand locally per TP shard.
   - **Row-Parallel Linear (`o_proj`, `down_proj`)**: Compute local shrink + expand on sharded input $K_p$, sum into the unreduced base output buffer, and execute **one** TP AllReduce over `[M, N]`.
3. **Routed MoE Multi-LoRA (`FlashInfer #5727` Cake)**:
   - Standard MoE LoRA iterates sequentially over adapters or experts, starving SMs. Jointly histogram `(adapter_slot, expert_id)` pairs across the `M * top_k` routed tokens:
     - Bins with `1..3` tokens $\to$ fused vector-matrix `BGMV` kernel.
     - Bins with `>= 4` tokens $\to$ grouped `TMA` Tensor Core GEMM (`1.37–1.65×` end-to-end speedup on Hopper/Blackwell).
4. **Bounded-Wait `LoRADrainer` (`SGLang #19820`)**:
   - Track `oldest_wait_s` for requests whose adapter is absent from HBM. Once `oldest_wait_s > T_drain` (e.g., `250 ms`), freeze admission of requests bound to the lowest-`GDSF` HBM slot, prefetch the incoming adapter into a staging slot on `lora_copy_stream`, and swap slot pointers atomically when active `ref_cnt` hits `0`.

---

## 3. VA-Preserving VMM Sleep/Wake State Machine (`Gate G11-A`)

```text
[ACTIVE]
   │ 1. Quiesce: stop admitting new steps; finish or swap in-flight steps
   │ 2. Collective Barrier: synchronize all TP/PP/EP ranks (#58712)
   │ 3. Optional L1 Backup: async D2H copy `weights` -> pinned host knapsack
   │ 4. Unmap Physical Backing: cuMemUnmap + cuMemRelease on tags:
   │      {"weights", "kv_cache", "cudagraph_scratch"} (#59909)
   │    Keep cuMemAddressReserve VA ranges & cudaGraphExec_t alive!
   │    (On ROCm: keep placeholder VA + guard granule, #68090)
   ▼
[SLEEPING (Residual HBM <= 64 MiB)]
   │ 5. Map Weights VA: cuMemCreate + cuMemMap -> exact prior `weights` VA
   │ 6. Populate Weights:
   │      - L1 Wake: H2D cudaMemcpyAsync from pinned host RAM
   │      - L2 Wake: stream checkpoint + run in-place Marlin/NVFP4/FP8 repack
   │                 + recompute derived quantization scales (#61240)
   │                 + verify/reload frozen EAGLE/MTP drafter weights (#62405)
   │ 7. Re-bind Collectives: refresh NCCL graph buffer registrations if used (#54108)
   │ 8. Map KV & Scratch VAs: cuMemCreate + cuMemMap -> exact `kv_cache` + `scratch` VAs
   │ 9. Bump `weight_reload_epoch += 1` (invalidating any stale unsalted caches)
   ▼
[ACTIVE (Zero CUDA Graph Recapture)]
```
