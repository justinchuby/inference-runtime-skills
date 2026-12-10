# Hybrid Recurrent State, Absorbed MLA & Sparse Attention Reference Matrix

Distilled from [`docs/cross-pollination/speculative-and-hybrid-attention.md`](../../../../docs/cross-pollination/speculative-and-hybrid-attention.md) and [`docs/cross-pollination/attention-uma-and-register-diet.md`](../../../../docs/cross-pollination/attention-uma-and-register-diet.md).

## 1. State Algebra Classification Across Layer Types

| Layer Type | Memory Growth | Prefix Trimmable? | Speculative Tree Verify Rule | Checkpoint / Eviction Rule |
| :--- | :--- | :--- | :--- | :--- |
| **Full Global Attention KV** | $O(L)$ | **Yes** (`offset` slice / page free) | Causal ancestor mask over shared prefix + tree suffix | Bidirectional Radix superset trim + Hadamard `TQ4` / `FP8` |
| **Absorbed MLA (`c_kv + k_pe`)** | $O(L)$ (`576` dims, `-75%` vs GQA) | **Yes** | `L_q <= 4`: absorbed MQA (`W_uk` folded); `L_q > 4`: uncompressed chunk FA | Store compressed `[512 + 64]` latent only; never cache uncompressed `K, V` |
| **Sliding-Window Attention (`SWA`)** | $O(W)$ bounded ring | **Window-only** (`[L-W, L)`) | Size ring to **`W + DraftSlack`** (`+64`) or save/restore overwritten slots | Reclaim pages `< L - W` immediately; snapshot only `W` ring slots at checkpoints |
| **Recurrent (`GDN` / `Mamba2` / `KDA` + `Conv1d`)** | $O(1)$ fixed `[HV, V, K]` | **No** (non-invertible) | **Read-only `S_0` + ancestor bitmask** during verify; commit accepted path via `rs_replay` | Snapshot **live half only** at `C_pre` / turn boundaries; `memset(0)` on recycle |

## 2. `MassGuarded-Cascade-DSA` 3-Stage Long-Context Pipeline

1. **Stage 1 (Prefix-Shared Sparse Indexer)**: Group sequences sharing Radix node $P$; run `blocked_topk` once over $[0..P)$ and per-sequence on $[P..L_b)$.
2. **Stage 2 (Warp Ballot Compaction + Density Fallback)**: Compact block indices with `__ballot_sync` + `__popc`. If `selected > total / 4` or $L_b \le 2048$, jump directly to dense FlashAttention; otherwise fire PDL into Stage 3.
3. **Stage 3 (SRAM-Shared Latent Gather + Calibrated Skip-Softmax)**: Load each indexed latent/KV tile once into SMEM across all `GQA * T_verify` query rows; skip `V` tile loads only on layers where offline calibration confirmed $r_l = m_{\text{non-sink}} / s_{\text{total}} < 0.30$.
