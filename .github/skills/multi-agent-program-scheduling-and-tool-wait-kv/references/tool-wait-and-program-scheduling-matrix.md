# Tool-Wait KV Lifecycle & Program-Aware DAG Scheduling Matrix

## 1. Four-Regime Tool-Wait KV Decision Table

| Regime | Quantitative Condition | Runtime Mechanism | Provenance Evidence |
|---|---|---|---|
| **1. Active Hold (Pinned HBM)** | $T_{\text{tool}} < T_{\text{pin}} \approx 0.25\, T^*$ and free HBM $> B_{\text{headroom}}$ | Keep KV blocks mapped at `ref_cnt >= 1`; zero copy, zero restore latency. | Interactive sub-100 ms local function / sandbox hooks |
| **2. Soft-Hold + Async L2 Write-Through** | $P_{\text{surv}}(T_{\text{tool}}) \ge 0.35$ and $\rho_{\text{load}} = b R_{\text{pf}}/\text{BW}_{\text{host}} < 1$ | Drop `ref_cnt -> 0` (retaining block hashes in Laplace-worth / `T-LRU` queue) while side-stream DMA writes dirty tail blocks to pinned host DRAM. Hit in HBM = `0 ms`; evicted = host restore only. | `SGLang` `HiRadixCache` write-through; `vLLM V1` `OffloadingConnector` (`#63919`); `Magnitude` Laplace $w_i$ |
| **3. Proactive Host / Scoped NVMe Evict** | $T_{\text{tool}} \ge T^*$ under HBM contention, $\rho < 1$ | Flush dirty tail blocks to L2 pinned RAM (or geometry-verified L3 NVMe store aligned to `64 KiB` `O_DIRECT` granules when host RAM is full) and return HBM pages immediately; prefetch on tool-return webhook if lead $\ge B/\text{BW}$. | `Basalt` `conversation_store.cpp` (`43e47bd0`); `RustingStrata` `.stratapc`; `SGLang` `UnifiedRadixCache` L3 |
| **4. Drop & Recompute** | $\rho \ge 1$ (e.g., ultra-compact MLA KV over slow PCIe Gen3 / network storage with idle prefill FLOPs) | Release blocks without DMA write; re-prefill from token IDs on resume. | Compute-rich / narrow-link edge or MLA `b < 36 KB/tok` on slow links |

### Worked Model Preset Examples (PCIe Gen5 x16 `56 GB/s` Effective)

| Model Architecture | KV Bytes / Token ($b$) | Prefill $R_{\text{pf}}$ (`tok/s`) | $\rho = 2 b R_{\text{pf}} / \text{BW}$ | $T^*$ @ `32K` Context | Optimal Policy for `8 s` Tool Call |
|---|---:|---:|---:|---:|---|
| Dense `70B` GQA-8 (`FP16`, 80L) | `327,680 B` | `6,500` | **`0.076` (`13×` faster swap)** | `0.38 s` | Soft-Hold + immediate async L2 write-through |
| Hybrid `35B-A3B` (`K8V4` + `GDN` `[128,128]`) | `49,152 B` + `24 MiB` `S_rec` | `18,000` | **`0.032` (`31×` faster swap)** | `0.09 s` | Soft-Hold + boundary `GDN` snapshot (`forkable_at` endpoint) |
| DeepSeek MLA (`FP8` `576B/L`, 61L) | `35,136 B` | `24,000` | **`0.030` (`33×` faster swap)** | `0.04 s` | Soft-Hold (`1.12 GiB` @ 32K survives long in HBM) + L2 backup |

---

## 2. Program-Level Attained-Service (`PLAS` / `ATLAS`) Scheduler Algorithm

Standard per-request schedulers (`FCFS`, per-call `SJF`, or unbounded `LPM`) fail on multi-agent DAGs because:
1. A fast leaf call in a 10-agent fan-out whose sibling is blocked on a 15 s web search yields **zero program completion speedup**, yet steals HBM/FLOPs from a nearly finished single-agent workflow (`Opus B18`).
2. Unbounded `LPM` starves cold-prefix workflows by `7×` p99 (`SGLang #48409`, `Opus B17`).

### Engine Implementation Contract
1. **Workflow Metadata**: Every request carries `(workflow_id, call_id, parent_call_ids[])`. Maintain `workflow_service_ms[workflow_id]` (or critical-path service `crit_ms[call_id] = max(crit_ms[p] for p in parents) + self_ms`).
2. **Discretized Non-Preemptive Quanta**: Bucket `crit_ms` into $K = 4$ exponentially spaced queues (`Q0: <250 ms`, `Q1: <1 s`, `Q2: <4 s`, `Q3: >=4 s`) so within each bucket, bounded prefix-affinity sorting (`W = 64`) coalesces shared prefixes without inverting workflow priority.
3. **Starvation Guard**: Any request waiting $> T_{\text{age}} = 25\text{ s}$ promotes to `AgingTier = 0` (strict FIFO ahead of `Q0`).
4. **Monotone Swap Preemption (`Basalt` Law)**: Maintain monotonic admission counter `t0`. If live HBM exceeds `high_watermark`:
   - Pick victim $v = \arg\max_{s \in \text{Active}} t_0(s)$ (**newest admitted**) and async-swap its KV + recurrent state to pinned RAM.
   - Before admitting new `waiting` work, if `Swapped` is non-empty and headroom permits, restore $r = \arg\min_{s \in \text{Swapped}} t_0(s)$ (**oldest swapped**).
5. **TPOT-Safe Chunked Prefill + Canonical Yield**: Cap hybrid-batch prefill tokens per step to $C^*$ snapped down to canonical batch-invariance grid size (`256` or `512`), yielding between chunks when a waiting short prompt satisfies $2 L_{\text{short}} \le L_{\text{long}}$.
