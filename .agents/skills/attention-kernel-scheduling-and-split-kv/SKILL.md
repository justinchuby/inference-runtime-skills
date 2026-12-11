---
name: attention-kernel-scheduling-and-split-kv
description: Schedule decode and prefill attention across scalar/VEC vs Tensor-Core/coopmat paths, occupancy-aware Split-KV, byte-budget sparse/exact indexers (1xTF32->3xTF32, LSA, RadixTopK), and zero-V-load reverse-K MLA.
surprise_score: 7.7
surprise_tier: 3
effectiveness_score: 8.1
effectiveness_tier: 3
---

# Attention Kernel Scheduling, Split-KV & Sparse/Exact Indexers

## When to Use

Load this skill whenever profiling or implementing FlashAttention, Paged/Split-KV decode, Multi-Head Latent Attention (`MLA`), or long-context sparse/exact top-$k$ indexers (`DSA`, `QSA`, `LSA`):

- **Tensor-Core / `coopmat` FlashAttention is *slower* than vector/scalar kernels at `M=1..2` decode** on quantized KV caches (`llama.cpp fattn.cu:761`, `ggml-vulkan.cpp:1510`).
- **Fixed `split_kv` under-fills SMs/WGP/GPU cores at `BS=1`** or explodes tree-attention `merge_states` launch overhead during speculative verification.
- **Sparse top-$k$ attention (`DSA`/`QSA`) slows down medium context (`L < 8K–16K`)** or allocates multi-GiB `[B, H, L, L]` score buffers during prefill (`Strata LSA` `40 GiB -> 250 MiB`).
- **DeepSeek MLA or Gemma/Qwen hybrid models waste HBM/SRAM** loading redundant `V` tiles, computing causally unreachable prompt chunks, or launching unfused sink/softcap/gate kernels.

Deep-dive reference: [`references/attention-dispatch-indexers-and-mla.md`](references/attention-dispatch-indexers-and-mla.md), [`docs/forensics/tip-of-main-silent-baselines.md`](../../../docs/forensics/tip-of-main-silent-baselines.md), and [`docs/cross-pollination/wave3-14-runtime-synthesis.md`](../../../docs/cross-pollination/wave3-14-runtime-synthesis.md).

## Quantitative Crossovers & Equations

1. **Vector (`VEC` / `FA_SCALAR`) vs Matrix (`MMA` / `coopmat`) Decode Crossover (`llama.cpp fattn.cu:761` × `ggml-vulkan.cpp:1510` × `Opus B8`)**:
   At `M = 1..2` with quantized KV (`Q4`/`Q8`/`K8V4`), Tensor-Core / `coopmat` tiles (`16×16`) pad `87.5%–93.75%` of query rows with zeros *and* pay software dequant-to-FP16 staging. Prefer `VEC` (`dp4a`/dot-product scalar lanes) **unless GQA query-packing amortizes the matrix tile**:
   $$\text{Use Matrix } (\texttt{MMA}/\texttt{coopmat}) \text{ at } M \le 2 \iff (M \cdot g_{\text{GQA}} > 4) \ \land\ (D_{\text{head}} \ge 256 \ \lor\ L_{\text{kv}} \ge 8192)$$

2. **Occupancy-Guided Split-KV Partitioning (`FlashInfer` × `mlx-core sdpa_split` × `Intel Xe2`)**:
   Given $W_{\text{base}} = B \cdot H_{\text{kv}} \cdot \lceil (M \cdot g_{\text{GQA}}) / B_Q \rceil$ base CTAs on $N_{\text{SM}}$ streaming multiprocessors:
   $$n_{\text{split}} = \min\!\left(\left\lfloor \frac{L_{\text{kv}}}{L_{\min\_\text{chunk}}} \right\rfloor,\ \max\!\left(1,\ \left\lceil \frac{k_{\text{occ}} \cdot N_{\text{SM}}}{W_{\text{base}}} \right\rceil\right)\right), \quad L_{\min\_\text{chunk}} \in [256, 1024]$$
   Under CUDA Graphs, pad output scratch to `max_splits` and mask empty splits in-kernel (or use `fixed_split_size` when batch-invariance is required).

3. **Byte-Budget Sparse / Exact Indexer Gate (`Opus B3` × `Basalt QSA` × `Strata LSA`)**:
   Sparse top-$k$ attention beats dense FlashAttention iff total index + gathered-KV bytes plus top-$k$ selection latency beat dense KV reads:
   $$L_{\text{kv}} > L_{\text{sparse}}^* = \frac{k \cdot b_{\text{kv}} + T_{\text{topk}} \cdot \text{BW}_{\text{dram}}}{b_{\text{kv}} - b_{\text{idx}}}$$
   Below $L_{\text{sparse}}^*$ (typically `4K–16K`), bypass the indexer completely and run dense Split-KV.

4. **Reverse-`K` MLA Shared-Memory `V` Aliasing (`llama.cpp fattn-mma-f16.cuh` `BS-12`)**:
   In absorbed MLA (`D_K = 576 = 512_{\text{nope}} + 64_{\text{rope}}`, `D_V = 512` sharing the exact `512` `nope` prefix of `K`), iterate $K$ sub-chunks **backward** (`576 -> 0`): compute the `64`-dim `rope` slice first, then stream the `512`-dim `nope` slice into SRAM so **`tile_V` aliases `tile_K` in shared memory (`0` global `V` loads!)**.

## Step-by-Step Optimization Recipe

1. **Dispatch `VEC` vs `MMA` by effective GQA query rows $(M \cdot g_{\text{GQA}})$ and KV dtype**:
   - Fold GQA heads ($g_{\text{GQA}} = H_q / H_{\text{kv}}$) into the query-row dimension (`M_eff = M * g_GQA`) so one KV load feeds all query heads in the group (`mlx-core qmul`, `uzu` single-query GQA sparse tile packing cutting register pressure `126 -> 110` GPRs).
   - Route `M_eff <= 4` with quantized KV (`L_kv < 8192`, `D < 256`) to `dp4a`/SIMD `VEC` decode; switch to `MMA`/`coopmat`/`NAX` above the crossover.
2. **Eliminate indexer memory explosions & sorting overhead on Sparse / Exact Attention**:
   - **Zero-materialization chunked prefill (`Strata LSA`)**: Tile `Lightning` / `DSA` indexer scores in `256`-row chunks directly into online top-$k$ buffers (**`40 GiB -> 250 MiB`, `160×` VRAM reduction** at `128K`).
   - **Unsorted Radix Top-$k$ (`uzu RadixTopKSmall<sorted=false>`)**: FlashAttention is permutation-invariant over selected KV indices—skip sorting top-$k$ indices (**4.7× faster** top-$k$ selection; on `SM90/100`, fuse 8-CTA DSMEM cluster radix select).
   - **Exact Zero-Loss Pruning (`Basalt` / `Strata` `1xTF32 -> 3xTF32` Interval QSA)**: Compute fast `1xTF32` upper/lower IEEE outward-rounded (`__fmaf_ru` / `__fmaf_rd`) dot-product intervals; refine *only* ambiguous boundary blocks in `3xTF32` (**+30% decode at `>770K` ctx with `0` missed top-$k$ tokens**).
3. **Exploit Causal-Horizon & Readout-Only Prefill Skips**:
   - **Causal-horizon prompt skip (`Basalt`)**: When prompt length exceeds final-readout SWA chain horizon (e.g., `2,668` tokens on hybrid SWA stacks), skip computing unreachable early-chunk SWA outputs (**-50% prefill attention FLOPs**).
   - **`ReadoutStep` KV-shared layer skip (`uzu`)**: On KV-shared upper layers during non-final prefill chunks where neither KV nor logits are consumed downstream, skip the attention projection entirely.
   - **SM100 `alpha == 1.0f` fast path (`FlashInfer`)**: Gate `merge_states` sink/scale rescaling on exact `alpha != 1.0f` to avoid redundant TMEM/register rescale passes.
4. **Fuse Attention Epilogue Modifiers in Registers**:
   - Fuse **attention sinks** (init online-softmax running `m_i = sink_logit`, `l_i = 1.0f`), **`tanh` logit softcapping**, **log-length query scaling**, and **head-wise sigmoid output gating** directly inside the attention kernel—never materialize `[B, H, M, L]` scores or launch post-attention gate bandwidth passes.

### Reference Attention Regime & Sparse Gate Selector

```cpp
enum class AttnPath { VecDecode, MatrixSplitKv, SparseIndexMatrix };

AttnPath select_attention_path(int M, int gqa_ratio, int D, int L_kv,
                               bool quant_kv, float b_kv, float b_idx, float topk_bytes_equiv, int k_sparse) {
  const int M_eff = M * gqa_ratio;
  if (b_idx > 0.0f && L_kv * (b_kv - b_idx) > (k_sparse * b_kv + topk_bytes_equiv)) {
    return AttnPath::SparseIndexMatrix; // Sparse top-k wins byte-budget gate!
  }
  if (quant_kv && M <= 2 && !(gqa_ratio > 4 && (D >= 256 || L_kv >= 8192))) {
    return AttnPath::VecDecode;         // dp4a/SIMD VEC beats padded 16x16 MMA!
  }
  return AttnPath::MatrixSplitKv;
}
```

## Cross-Engine Evidence

| Runtime | Commit / File | Mechanism | Measured Result |
| :--- | :--- | :--- | :--- |
| `llama.cpp` | `fattn.cu:761`, `fattn-mma-f16.cuh` | `VEC` vs `MMA` quant-KV gate + reverse-`K` MLA SRAM `V` aliasing | Avoids 2–3× small-GQA `MMA` regression; **0 global `V` loads** on MLA |
| `Strata` | `LSA` chunked indexer | Tile-streamed `256`-row Lightning Indexer into online top-$k$ | **`40 GiB -> 250 MiB` (`160×` VRAM cut)** on `128K` DSA prefill |
| `Basalt` | `qsa_interval.cu`, horizon skip | Outward-rounded `1xTF32 -> 3xTF32` exact QSA + `2,668`-tok causal skip | **+30%** exact decode `>770K` ctx; **-50%** SWA prefill FLOPs |
| `uzu` | `RadixTopKSmall`, GQA sparse pack | `<sorted=false>` radix select + single-query GQA tile (`126->110` GPR) | **4.7×** faster top-$k$ + eliminates Metal/Vulkan occupancy drop |
| `mlx-core` & `FlashInfer` | `#2481` (`sdpa_split`), `#858` (POD) | Occupancy-scaled 2-pass Flash-Decoding + prefill/decode SM co-schedule | **2.20×–6.5×** single-stream decode; bubble-free mixed batches |

## Anti-Patterns & Reverted Traps

- **Never force Tensor-Core / `coopmat` FlashAttention at `M=1, GQA<=4` on quantized KV**: Dequantizing into shared memory to feed `14/16` empty MMA rows loses badly to `dp4a`/`VEC` (`llama.cpp fattn.cu:761`).
- **Never sort sparse-attention top-$k$ token indices unless downstream paged loads require coalescing**: Online softmax is associative/commutative up to FP32 rounding; sorting wastes `3.7×` extra passes (`uzu`).
- **Never materialize full `[B, H, L_q, L_kv]` indexer logits during prefill**: At `L=128K`, FP16 logits require `32–64 GiB` (`Strata LSA` fixed to `250 MiB` via row-chunked online top-$k$).
- **Never load `V` separately in absorbed DeepSeek MLA kernels when `V` is a prefix of `K`**: Forward `K` iteration overwrites `nope` with `rope` in SRAM; **reverse `K` iteration** leaves `512`-dim `nope` live in SRAM as `tile_V` for free (`llama.cpp`).

## Verification Contract

1. **Crossover Benchmark Sweep**: Benchmark `VEC` vs `MMA` across `GQA in {1, 2, 4, 8}`, `D in {128, 256, 576}`, and `L_kv in {512, 4096, 32768}` with cold L2 rotation before locking backend dispatch thresholds.
2. **Exact-Interval Recall Gate**: For interval-pruned `QSA`, assert `100.00%` top-$k$ set equality against brute-force `FP64`/`3xTF32` reference across adversarial near-tie key vectors.
3. **Accuracy & Sink/Softcap Parity Gate**: Pass `lossless` (for Split-KV / reverse-`K` MLA / interval QSA) or `quantized` tier in [`dual_accuracy_gate.py`](../../../skills/common/five-gate-verification-and-negative-results/scripts/dual_accuracy_gate.py) across `n_split = 1, 7, 32` including non-zero attention sinks and softcap layers.
