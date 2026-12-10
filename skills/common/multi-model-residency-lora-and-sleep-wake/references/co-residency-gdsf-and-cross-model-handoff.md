# Spatial Co-Residency, `GDSF` Eviction & Cross-Model Context Handoff (`Scout -> Reasoner`)

## 1. Spatial Co-Residency & CUDA Green Context Partitioning (`Law 8`, `Opus B29`)

### When Spatial Sharing Wins vs. Loses
Let workload $i$ consume normalized compute fraction $c_i = \text{Compute}_i / \text{PeakCompute}$ and bandwidth fraction $m_i = \text{BW}_i / \text{PeakBW}$:
$$G = \frac{\sum_i \max(c_i, m_i)}{\max(\sum_i c_i, \sum_i m_i)}$$
- **Anti-Pattern ($G \approx 1.00$)**: Co-locating two autoregressive decode models (`c_1 = 0.08, m_1 = 0.85` and `c_2 = 0.10, m_2 = 0.85`) yields $G = \frac{0.85 + 0.85}{\max(0.18, 1.70)} = 1.00$. Both models contend on L2/HBM channels while each loses half its KV cache budget! Use **time-sliced VMM Sleep/Wake** or **batched Multi-LoRA** instead.
- **High-Gain Pairings ($G = 1.25\text{--}1.67$)**:
  1. **Vision / Audio Encoder ($c_1 = 0.80, m_1 = 0.25$) + LLM Decode ($c_2 = 0.10, m_2 = 0.80$)** $\implies G = \frac{1.60}{1.05} = \mathbf{1.52\times}$.
  2. **Dense Chunked Prefill / PRM Verifier ($c_1 = 0.85, m_1 = 0.30$) + Decode Worker ($c_2 = 0.12, m_2 = 0.78$)** $\implies G = \frac{1.63}{1.08} = \mathbf{1.51\times}$.

### Hardware Partitioning Rules
- **NVIDIA Hopper / Blackwell (`SM90` / `SM100`)**: Carve SMs via `cuGreenCtxCreate` (`CUdevSmResource`) aligned strictly to **8-SM cluster boundaries** (`FlashInfer green_ctx.py`) so Warpgroup / `tcgen05` cluster launches never straddle partitions or stall behind long prefill kernels.
- **Unified Memory (`Apple Metal`, `Linux Strix Halo / GB10`)**: Never let $N$ co-resident processes independently query physical RAM and wire `70%` each! Expose a single shared-memory / daemon budget broker enforcing $\sum_{p=1}^N B_{\text{wired}}(p) \le B_{\text{UMA\_safe}}$, and keep total `MTLResidencySet` count $\le 32$ across the host.

---

## 2. GreedyDual-Size-Frequency (`GDSF`) Model & Adapter Eviction (`Opus B30`)

Maintain a monotonic virtual aging clock $L_{\text{clock}}$ (initialized to `0.0`):
1. On every hit or admission of model/adapter $m$ with weight footprint $W(m)$ (`GiB`) and measured cold-load + repack duration $T_{\text{load}}(m)$ (`s`), update:
   $$\text{freq}(m) \leftarrow \gamma \cdot \text{freq}(m) + 1, \qquad H(m) \leftarrow L_{\text{clock}} + \text{freq}(m) \cdot \frac{T_{\text{load}}(m)}{W(m)}$$
2. When free capacity $< W(m_{\text{new}})$, evict $m^* = \arg\min_m H(m)$, set $L_{\text{clock}} \leftarrow H(m^*)$, and repeat until $m_{\text{new}}$ fits.
- **Why `GDSF` Dominates Count-LRU**: If $m_A$ is a `70 GiB` reasoner taking `14 s` to load/repack ($T/W = 0.20\text{ s/GiB}$) and $m_B$ is a `0.5 GiB` classifier streamed over NVMe in `0.025 s` ($T/W = 0.05\text{ s/GiB}$), `GDSF` preserves high-reload-cost-per-byte and high-reuse models while naturally aging out stale giants via $L_{\text{clock}}$.

---

## 3. Five-Tier Scout $\to$ Reasoner Context Handoff & `Strata Cache Bridge` (`Law 9`, `Gate G11-B`)

When an agent workflow runs cheap turns on Scout $S$ (e.g., fast hybrid/flash model) and escalates hard turns at context length $L$ to Reasoner $T$:

| Tier | Preconditions | Handoff Latency | Fidelity |
|---|---|---|---|
| **1. Shadow Delta-Prefill** | Shared tokenizer/chat template; $p_{\text{esc}} > C_{\text{pf},T}(\Delta L) / C_{\text{saved}}$; idle prefill slack on $T$ | $\Delta L / R_{\text{pf},T}$ (`< 50 ms`) | **Exact (`0` KL)** |
| **2. Host-RAM Target Prefix + Delta** | $T$ processed turn $k - m$ earlier and retained L2 host KV | $L_{\text{hit}} b_T / \text{BW}_{\text{host}} + (L - L_{\text{hit}}) / R_{\text{pf},T}$ | **Exact (`0` KL)** |
| **3. Scoped NVMe Target Prefix + Delta** | Geometry-matched `.stratapc` / scoped disk KV exists and $b_T R_{\text{pf},T}/\text{BW}_{\text{disk}} < 1$ | $L_{\text{hit}} b_T / \text{BW}_{\text{disk}} + (L - L_{\text{hit}}) / R_{\text{pf},T}$ | **Exact (`0` KL)** |
| **4. Full Exact Target Re-Prefill** | Short context ($L \le 8\text{K}$) or uncalibrated model pair | $L / R_{\text{pf},T}$ | **Exact (`0` KL)** |
| **5. Live `Cache Bridge` + Async Heal** | Long context ($L \ge 32\text{K}$), `0` prior $T$ KV, offline-calibrated $(S \to T)$ bridge passing `G11-B` | **$O(L)$ lightweight projection + `12`-tok replay (`< 0.15x` prefill)** | **`KL p99 <= 0.02` (`1` hop max before heal)** |

### Exact `Cache Bridge` Mathematical Pipeline (`Strata 3b4c803c4`, `q4_cache_bridge.cpp:517-1072`)
1. **Attention / QSA Key-Value Translation ($O(L)$)**:
   - Un-rotate source rotary dimensions at position $p$ in **IEEE `FP64`** ($k^0_{s,t} = R_S(-a_S(p)) k_{s,t}$, matching the source engine's exact angle rounding mode).
   - Project concatenated $\nu$ nearest source layers plus target token embedding $e_t = E_T(\text{id}_t)$:
     $$\widehat{k}^0_{l,t} = W_l^K \bigl[k^0_{s_1,t}; \dots; k^0_{s_\nu,t}; e_t\bigr] + b_l^K, \qquad \widehat{v}_{l,t} = W_l^V \bigl[v_{s_1,t}; \dots; v_{s_\nu,t}; e_t\bigr] + b_l^V$$
   - Apply target forward RoPE $R_T(a_T(p))\widehat{k}^0_{l,t}$ and rebuild pooled sparse-indexer envelopes (`IxPooledBuilder`).
2. **Recurrent `GDN` State Translation ($O(1)$ in Sequence Length)**:
   - Apply a **learned two-sided linear matrix transformation** across key and value head dimensions (explicitly mapping tiled `vh % HK` vs grouped `vh / VPK` head pairing):
     $$S'_{l,q,u} = \sum_{v=0}^{\text{VPK}_S - 1} A_{l,q,u,v}\, S_{s(l),q,v}\, B_{l,q,u,v}, \qquad A \in \mathbb{R}^{d_{k,T} \times d_{k,S}},\; B \in \mathbb{R}^{d_{v,S} \times d_{v,T}}$$
3. **Mandatory Native Tail Replay & `SegmentTable` Single-Hop Guard**:
   - Replay the final $r = \max(12, h_{\text{conv}}, h_{\text{PLE}})$ tokens natively through $T$ to populate short-conv (`3`-step) and PLE (`9`-step) windows.
   - Tag translated spans `bridged` in `SegmentTable`; schedule background exact $T$ prefill to replace `bridged -> native`, and **forbid bridging a `bridged` span to a third model** before healing completes.
