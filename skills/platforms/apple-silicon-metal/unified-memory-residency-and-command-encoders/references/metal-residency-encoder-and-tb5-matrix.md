# Apple Metal Residency, Command-Buffer Limits, Bimodal ANE & `jaccl` TB5 Reference

Distilled from [mlx-and-metal-fastpath-and-effectiveness.md](../../../../../docs/forensics/mlx-and-metal-fastpath-and-effectiveness.md), [mlx-metal-moe-and-multimodal-synthesis.md](../../../../../docs/cross-pollination/mlx-metal-moe-and-multimodal-synthesis.md), [mlx-core.md](../../../../../docs/forensics/mlx-core.md), and [litert-lm.md](../../../../../docs/forensics/litert-lm.md).

## 1. Operational Knobs, Keepalives & Limits on macOS / iOS

| Subsystem | Hard Limit / Threshold | Production Mechanism & Verified Source |
| :--- | :--- | :--- |
| **`iogpu.wired_limit_mb`** | Default `~67%` (`<=36 GB`) to `~75%` (`>36 GB`) of RAM | Raise to `85–90%` RAM on dedicated Mac Studio nodes; uncap wired `ExpertBank` to `recommendedMaxWorkingSetSize` (`Magnitude #383`: **`+69.9%` decode**); sync all queues before lowering (`mlx-lm a72e31d`) |
| **`MTLResidencySet` Sharding** | `32` sets per `MTLCommandQueue` | First-fit shard at `max(64 MiB, 5% rec_ws)` across `<= 32` sets (`mlx-core #4211`: **`56.3×`** `0.39 -> 21.96 tok/s`); **exclude `bytesNoCopy` `mmap` & oversized buffers** (`#4883`) |
| **Idle Residency Keepalive** | XNU unwires GPU pages after `~1–5 s` idle (`MLX resident.cpp:52` default off!) | Enable automatically when `model > 50% RAM`: `Magnitude d21dd16` (`100 ms` worker, fixes `#318` `78.9%` paused decode), `llama.cpp` (`5 ms` tick for `3 min` + 1B dummy blit), `TensorFold` (**`15×` post-idle TTFT** `2.61 -> 0.13 s`) |
| **Command Encoder & Hazard Tracking** | `500,000` bindings / `MTLCommandBuffer` | `MTLHazardTrackingModeUntracked` + byte-range tracking (`uzu` `MTL4` `RangeSet<u64>` / `llama.cpp` 64-node greedy DAG reorder `-30–50%` barriers); split CB at `450,000` bindings |
| **Batched Ragged Serving** | Left-padding wastes `~3×` prefill/decode | Pack varlen `cu_seqlens` + paged KV (`vLLM Metal 7c93bc0`: **`3.02×`** `10.99 -> 3.64 s` vs `mlx-lm BatchGenerator`) |
| **Host Wait Primitive** | XNU `waitUntilCompleted` demotes P$\to$E cores (`150–400 µs`) | `LDAXR` + `WFE` + `CLREX` woken by `__sev()` in `addCompletedHandler:` (`LiteRT-LM 39889f6f`: **`+15–25%` decode** on iPhone 15 Pro `A17 Pro`) |
| **Bimodal ANE vs Metal ViT** | ANE SRAM spill above $L_{\text{spill}}$ (`8Ld + 2HL^2 > SRAM`); `B_ane + B_model <= 0.70 * RAM` | **Phones (`A18 Pro`)**: ANE **`~8×`** (`61.8 vs 487.8 ms`); **Max/Ultra Macs**: ANE only for mid-$L$ (`[75, 1205)`) or **concurrent-decode overlap** (`0.04 vs 3.36` tokens lost), gated on FP16 parity (`TensorFold #643`) |
| **TB5 RDMA (`jaccl`) TP vs PP** | MoE $\alpha^* \approx 25\ \mu\text{s}$ vs Dense $\alpha^* \approx 547\ \mu\text{s}$ | `QOS_CLASS_USER_INTERACTIVE` + UC-QP RDMA (`8.9 µs`): 816B-A42B scales **`15.74` (2-PP) $\to$ `24.99` (2-TP) $\to$ `36.73 tok/s` (4-TP)**; Reverse-Rank PP gives **`1.8×` 64K TTFT** |

