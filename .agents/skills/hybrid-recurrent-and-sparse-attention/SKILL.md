---
name: hybrid-recurrent-and-sparse-attention
description: Optimize hybrid GDN/Mamba2/KDA recurrent state alongside MLA and sparse/full attention using zero-clone ancestor-masked tree verification, fill(0) NaN-safe resets, [Pool,HV,V,K] layout, L==1 MLA absorption, and mass-share-guarded Skip-Softmax.
surprise_score: 7.8
surprise_tier: 3
effectiveness_score: 7.9
effectiveness_tier: 3
---

# Hybrid Recurrent State & Sparse/Latent Attention

## When to Use

Load this skill when working on **hybrid recurrent + attention models** (`Qwen3.5/3.8`, `Nemotron-H/Super`, `GLM-5`, `Jamba`, `Kimi Linear`), **Multi-Head Latent Attention (MLA)** (`DeepSeek-V2/V3/R1`), or **Dynamic Sparse / Skip-Softmax Attention** (`DSA`, `QSA`):

- **Speculative tree verification (`M=16..64`) on GDN/Mamba2 OOMs or stalls** because naive implementations clone `[HV, K, V]` recurrent state per tree branch.
- **Intermittent `NaN` explosions on recycled hybrid state slots** or sequence resets.
- **Naive threshold Skip-Softmax causes `-18%` LongBench accuracy collapse** on hybrid models whose sparse global-attention layers have flat softmax distributions.
- **MLA decode KV cache consumes 50–70+ GB** or MLA chunked prefill regresses compute by re-running absorbed MQA across multi-token queries.

Deep-dive reference: [`references/hybrid-state-and-attention-matrix.md`](references/hybrid-state-and-attention-matrix.md), [`docs/cross-pollination/speculative-and-hybrid-attention.md`](../../../docs/cross-pollination/speculative-and-hybrid-attention.md), and [`docs/cross-pollination/attention-uma-and-register-diet.md`](../../../docs/cross-pollination/attention-uma-and-register-diet.md).

## Quantitative Crossovers & Equations

1. **MLA Weight-Absorption Crossover (`L_q == 1` vs `L_q > 1`) (`mlx-lm #758`, `FlashInfer`)**:
   - **Decode (`L_q == 1`, or small speculative verify $L_q \le 4$ with high GQA)**: Absorb `embed_q = q_nope @ W_uk^T` (`[B, H, 1, 512]`) and `v_up` into `o_proj`, attending directly over compressed latent `c_kv` (`576` dims vs unpacked `K+V`) $\implies$ **2.57× decode speedup**, **-71.3 GB KV RAM**.
   - **Prefill / Chunked Extend (`L_q > 1` compute-bound)**: Uncompress `K, V` per chunk (`512` dims/head < `576` absorbed!) and run hardware FlashAttention.

2. **Offline Softmax-Mass-Share Gate for Skip-Softmax (`TRT-Edge 471d34d6`)**:
   In hybrid models (`3:1` GDN:Attention), global attention layers carry dense, flat retrieval distributions. Skipping `V`-tile loads solely on `exp2(m_tile - m_running) < tau` drops massive probability mass. Enable Skip-Softmax on layer $l$ **if and only if** both runtime max-diff and offline/online non-sink mass share hold:
   $$r_l = \frac{m_{\text{non-sink}}}{s_{\text{total}}} < 0.30 \quad \text{and} \quad 2^{\,m_{\text{tile}} - m_{\text{running}}} < \tau(L_{\text{kv}})$$
   Layers failing $r_l < 0.30$ must stay dense (avoids `-18%` LongBench cliff while preserving `+15–25%` attention speedup on spiky layers).

3. **Sparse Block Indexer Compaction Gate (`llama.cpp #33682`, `mlx-lm #2013`)**:
   $$\text{Dispatch sparse gather/FA iff } L_{\text{kv}} > 2048 \quad \text{and} \quad B_{\text{selected}} \le \frac{1}{4} B_{\text{total}}; \quad \text{else run zero-overhead dense FA.}$$

4. **6-Multiply Neumann Intra-Chunk Inverse (`mlx-core #5074`)**:
   For strictly lower-triangular $A \in \mathbb{R}^{C \times C}$ ($C = 32$, $A^{32} = 0$), compute $(I + A)^{-1}$ via repeated squaring:
   $$(I + A)^{-1} = (I - A)(I + A^2)(I + A^4)(I + A^8)(I + A^{16})$$
   paired with right-to-left associative decay reorder (`64 -> 8` state registers/thread, eliminating register spill).

## Step-by-Step Optimization Recipe

1. **Transpose persistent recurrent state to `K`-contiguous `[Pool, HV, V, K]` (`SGLang #20283`)**:
   - Making reduction axis `K` (`128`/`256`) unit-stride enables coalesced `float4` / 128-bit vector loads during `S @ k` and `S += outer(v, k)` (**+25–40%** recurrent kernel bandwidth).
   - Store only **one live state bank** (never copy dead ping-pong halves into prefix checkpoints: `-50%` snapshot RAM, `TensorFold d3e06e76`).
2. **Implement Zero-Clone Subtree-Masked WY `TreeVerify` + `DeltaTape`/`rs_replay` (`TRT-Edge bb8a1d18`, `uzu`, `Magnitude`)**:
   - **Never clone `S_0` across $M_{\text{tree}}$ branches**. Run subtree-masked WY `TreeVerify`: Warp 0 computes the masked triangular inverse $(I + A \odot M_{\text{tree}})^{-1}$ via registers while Warps `1..16` concurrently stream `H_0` tiles (`uzu` Metal/CUDA `tree_verify`), or record a lightweight `DeltaTape`/`SsmTape` of `(k_norm, log_decay, beta, v)` (`Magnitude`) and replay `[0..A_prev)` inside the next round's prologue (`rs_replay`, `llama.cpp #31669`).
   - **Enforce `GdnHeadPairing` Contract (`Strata`)**: Verify model config explicitly before fusing QKV$\to$GDN heads — `Qwen3.5` uses **`Grouped` (`repeat_interleave`, `k_h = v_h * K / V`)**, whereas `Gemma-4` / `Nemotron-H` use **`Tiled` (`v_h % K`)**; mixing them silently scrambles heads with zero shape errors!
3. **Enforce the Single-Predicate Consumer-Mask `fill(0)` Law (`llama.cpp #31913`, `vLLM #35219`, `Opus B7`)**:
   - **Never decay-reset recurrent state via `state *= 0.0f`** (`0.0 * NaN == NaN`!).
   - Derive recurrent/conv state zeroing **from the exact same boolean predicate** that skips the upstream RMSNorm/QKV producer (`if (!slot_active) memset(slot, 0)`): if producer and consumer predicates diverge on padded speculative/mixed batches, uninitialized scratch `NaN`s poison persistent state!
   - Always `memset(..., 0)` recycled unified-pool blocks (`ChainAllocator` / `CanonicalKVCaches`) before binding GDN/Mamba slots.
4. **Upgrade hybrid chunked prefill (`bf16_hi + bf16_lo`) & Cross-Model `Cache Bridge` (`llama.cpp #33868`, `Strata`)**:
   - Decompose FP32 state as `s_hi = bf16(S)`, `s_lo = bf16(S - float(s_hi))` for 3-MMA Tensor Core updates. For instant Scout$\to$Reasoner context handoff, `Strata Cache Bridge` (`3b4c803c4`) un-rotates RoPE in **IEEE FP64**, applies multi-layer ridge + target token embedding $E_T(\text{id}_t)$, maps GDN states in $O(1)$ via a **learned two-sided linear map $A \cdot S \cdot B$**, and replays the final `12` tokens natively ([multi-model-residency-lora-and-sleep-wake](../../../skills/common/multi-model-residency-lora-and-sleep-wake/SKILL.md)).
5. **Deduplicate Sparse Indexers across shared prefixes & SRAM-share latent gathers**:
   - Score `DSA` / `QSA` lightning indexers **once per shared Radix prefix node** across concurrent streams (`-22.2%` latency at `1M` ctx, `TensorFold 1ed0204b`), compact active blocks via warp `__ballot_sync` + `__popc`, and load each selected `[BK=32, 576]` latent tile **once into SMEM/TMEM** across all folded `GQA * T_verify` query heads (`mlx-lm #2027`).

### Reference Read-Only GDN Tree Verify & `NaN`-Safe Pool Recycle

```cpp
// Zero-clone speculative tree verification over [Pool, HV, V, K] recurrent state
void gdn_verify_and_stage_replay(
    const float* __restrict__ S0,        // [HV, V, K] read-only base state (K unit-stride!)
    const uint32_t* ancestor_bits,       // [T_exec, ceil(T_exec/32)] packed DDTree bitmask
    const GdnStepTuple* tree_tuples,     // (k_norm, log_g, beta, v) for all T_exec candidates
    GdnStepTuple* replay_ring,           // Committed in next round's prologue once A_accepted is known
    float* out_attn, int T_exec);

// Mandatory unified-pool block recycle law: NEVER use `state *= 0.0f` (0.0f * NaN == NaN!)
void recycle_pool_block_for_recurrent_slot(void* block_ptr, size_t byte_len, cudaStream_t s) {
  cudaMemsetAsync(block_ptr, 0, byte_len, s); // Scrubs attention KV padding NaNs deterministically
}
```

## Cross-Engine Evidence

| Runtime | Commit / PR | Mechanism | Measured Result |
| :--- | :--- | :--- | :--- |
| `TensorRT-Edge-LLM` | `bb8a1d18`, `471d34d6` | Read-only GDN tree verify + $r = m/s < 0.3$ Skip-Softmax gate | **6.4×** MLPerf agentic throughput; `0` bytes branch-clone VRAM |
| `mlx-lm` & `mlx-core` | `#758`, `#2013`, `#5074` | `L==1` MLA absorption + `sparse_mla_attend` + Neumann GDN | **2.57×–3.69×** decode, **-71.3 GB** KV, `8×` fewer GDN registers |
| `SGLang` & `vLLM` | `#20283`, `#35219` | `[N, HV, V, K]` GDN layout + unified pool recycle zeroing | Eliminates GDN stride bottleneck & cross-pool `NaN` crashes |
| `llama.cpp` | `#31669`, `#31913`, `#33868` | `rs_replay` static ring + `fill(0)` + `bf16_hi/lo` 3-MMA GDN | Zero graph realloc on tree verify + FP32-grade Tensor Core prefill |
| `TensorFold` | `1ed0204b`, `d3e06e76` | Cross-stream shared DSA prefix scoring + dead-half elision | **-22.2%** `1M`-context step latency; **-22%** recurrent cache RAM |

## Anti-Patterns & Reverted Traps

- **Trimming recurrent state like KV cache (`mlx-lm`, `SGLang`)**: Attention KV is O(1) position-trimmable; GDN/Mamba state is **non-trimmable** ($S_t$ cannot invert $S_{t-k}$). Only restore recurrent state at exact saved boundary checkpoints (`C_pre`, turn boundaries, or modulo-$W$ SWA landmarks).
- **Enabling Skip-Softmax globally on hybrid models (`TRT-Edge 471d34d6`)**: Regresses LongBench by `-18%`; always gate per layer on $r_l = m/s < 0.30$.
- **Running sparse gather kernels when selected blocks $> 25\%$ (`llama.cpp #33682`)**: Indirection overhead loses to dense FlashAttention; dynamically branch to dense FA above `n_kv / 4`.
- **1-ULP BF16 WMMA drift in recurrent state updates (`TensorFold 57805d5f`)**: Mixing RDNA4 BF16 WMMA verify with `v_dot2` 1-row decode shifts greedy trajectories (`-6.2%` code tok/s); use `bf16_hi + bf16_lo` or exact accumulator parity.

## Verification Contract

1. Test pool slot recycling by poisoning freed KV blocks with `0x7FC00000` (`qNaN`), allocating a GDN/Mamba request, and asserting zero `NaN`s in output logits.
2. Assert bit-identical recurrent state after `[Draft 16-node tree -> Accept k -> rs_replay]` vs `k` sequential 1-token steps (`max_abs_diff < 1e-5`).
3. Validate teacher-forced 4-layer Gate 3 (`dual_accuracy_gate.py --tier quantized`) plus LongBench / RULER parity before enabling Skip-Softmax on any layer.
