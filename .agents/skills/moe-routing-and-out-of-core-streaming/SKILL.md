---
name: moe-routing-and-out-of-core-streaming
description: Optimize Mixture-of-Experts (MoE) and Per-Layer Embeddings (PLE) via Zipf-safe 3-regime token-sort gating, broadcast quantize-once scatter, non-PoT single-wave tiles (N24/48/72/80 + 64-col), deterministic FP32 top-k reduction, and in-graph CLOCK/ClassLRU O_DIRECT streaming.
surprise_score: 7.8
surprise_tier: 3
effectiveness_score: 8.0
effectiveness_tier: 3
---

# MoE Routing, Skew-Safe Tiling & Out-of-Core Streaming

## When to Use

Load this skill whenever optimizing sparse Mixture-of-Experts (`Qwen3-MoE`, `DeepSeek-V3`, `GPT-OSS-120B`, `Nemotron-3-Super`, `Gemma-4-26B-A4B`, `Kimi-K2`) or large Per-Layer Embedding (`PLE`) models, either in-VRAM or out-of-core (`Model > VRAM/RAM`):

- **Small-batch MoE decode (`BS=1..8`) is slower with token sorting** due to radix-sort + permute/unpermute kernel launches, or **unfused MoE router chains (`~330` tiny ops/step)** and split `gate`/`up` launches bottleneck launch latency.
- **Zipfian hot experts spill into a 2nd weight-streaming wave** (e.g., an expert receiving `65–80` tokens executes two `64`-row tiles, re-reading 100% of expert weights!), or token-major reshapes silently break horizontal `Gate + Up (+ Shared)` DualGEMM fusion.
- **Greedy speculative decoding (`AL`) or multi-GPU Tensor Parallelism diverges** on MoE layers due to 1-ULP `atomicAdd` / ring-allreduce expert-router flips.
- **Out-of-core MoE or PLE thrashing OS page cache (`mmap`)** drops NVMe throughput by `5×–10×` or breaks async GPU decode loops.

Deep-dive reference: [`references/moe-regimes-and-slot-cache-matrix.md`](references/moe-regimes-and-slot-cache-matrix.md), [`docs/cross-pollination/async-pipeline-kv-lifecycle-and-moe.md`](../../../docs/cross-pollination/async-pipeline-kv-lifecycle-and-moe.md), and [`docs/cross-pollination/quantization-graph-fusion-and-collectives.md`](../../../docs/cross-pollination/quantization-graph-fusion-and-collectives.md).

## Quantitative Crossovers & Equations

Let $R = B \cdot L \cdot k_{\text{top}}$ be actual routed `(token, expert)` pairs across $E$ experts:

1. **Three-Regime MoE Dispatch Crossover**:
   $$R = B \cdot L \cdot k_{\text{top}} \implies \begin{cases}
   R \le 16 \text{ (or } < 64 \text{ discrete):} & \text{Skip token sort \& skip act-quant; direct } \texttt{gather\_qmv} \text{ (W4A16/W2A16).} \\
   16 < R \le 640: & \text{Quantize } x \text{ ONCE } \to \text{resident-grid / adaptive-tile sorted } \texttt{gather\_qmm}. \\
   R > 640: & \text{Device radix-sort } + \text{global atomic tile queue } + \text{per-tile SBO overlap.}
   \end{cases}$$

2. **Broadcast Activation Quantization & Horizontal `Gate || Up (+ Shared)` Fusion (`llama.cpp #25441, #26779, #31898`, `TRT-Edge nvfp4DualGemmPlugin`)**:
   Quantizing hidden state $x_t$ **once** before broadcasting to $k_{\text{top}}$ experts cuts activation quantization work by $(1 - 1/k_{\text{top}})$ (**-61% MoE input quant time** at $k_{\text{top}} = 8$). Concatenating `W_gate || W_up` (plus `shared_gate || shared_up`, fusing up to **6 ops** with an in-register `SwiGLU`/`GeGLU` epilogue) halves activation reads, doubles column-tile utilization (**+10–12.4% at `B = 2..8`**), and eliminates intermediate `[R, 2I]` HBM writes before the `SwiGLU` activation.

3. **Zipf-Safe Single-Weight-Wave Tile Set (`FlashInfer #7961` × `mlx-core #4554, #4853` × `TRT-Edge e649dadc`)**:
   Never size MoE tiles from uniform mean load $R / E$ (`llama.cpp` revert `#28551` — hot experts get `8×–12×` mean load!). Select per-expert token tile $B_M \in \{8, 16, 24, 32, 48, 64, 72, 80, 128\}$ so $65\text{--}80$ tokens execute in **1 weight wave (`N72`/`N80`)** instead of 2 `N64` waves, and use **`BN = 64` column tiles** whenever $N_{\text{expert}} \equiv 64 \pmod{128}$ (**2.3×–3.8× speedup**).

4. **Out-of-Core `O_DIRECT`, Shared-UMA Bus Law & Exact STQ Permanent Homes (`Opus B12`, `Magnitude`, `aesoteric-labs/basalt`)**:
   - **Discrete PCIe vs Shared UMA (`Opus B12`)**: On discrete PCIe GPUs, splitting fraction $F^*$ of cache-miss experts onto CPU (`KleidiAI`/`AVX-512`) overlaps independent buses (`TensorFold #3667`, **+84.8% SSD decode**). On **UMA (`Apple`, `Strix Halo`, `DGX Spark`, `Tegra`)**, CPU + GPU + NVMe DMA share **one physical `BW_shared`**:
     $$T_{\text{UMA\_MoE}} \ge \frac{\text{Bytes}_{\text{GPU}} + \text{Bytes}_{\text{CPU\_miss}} + 2 \cdot \text{Bytes}_{\text{NVMe\_DMA}}}{\text{BW}_{\text{shared}}}$$
     Never run miss-experts on CPU threads while the UMA GPU is already DRAM-saturated!
   - **Exact Per-Expert Variable-Length Homes (`aesoteric-labs/basalt`)**: Allocate permanent HBM/VRAM slots using **exact per-expert byte lengths** (`variable-rate STQ`) rather than `max(expert_bytes) * E` worst-case padding (**saves `40–50 GiB` HBM3e** on `1T` Kimi-K2.5!).

## Step-by-Step Optimization Recipe

1. **Fuse 18-Variant `TOPK_MOE` Router, Horizontal `Gate+Up+SwiGLU` & Pre-Scatter Quant**:
   - Collapse the entire MoE gating chain (`softmax` / `sigmoid` / `sqrt_softplus` + expert routing bias + DeepSeek top-2 group-score masking + `top_k` warp register argsort + clamp/renormalize + output scale — **18 template variants**) into **1 warp-per-token FP32 register kernel** (`llama.cpp #25267, #31615` eliminating **~330 graph nodes/step** on 48-layer MoEs; `TRT-Edge moeSigmoidGroupTopkKernels.cu`), or piggyback multi-row speculative router GEMV + active-expert dedup onto the preceding norm/rotation prologue (`TensorFold #5471`: **+8.0% tok/s**). Keep Phase-1 router/MoE graph structure **100% batch-size-independent** (`llama.cpp #29986`) and compute router logits in **FP32 after symmetric `T_wire` TP rounding** (`#22299`).
   - Quantize each token's input `x` (`FP4`/`Q8_K` + `bsums`) **once** `[T, H]` before indexing/scattering across `top_k` experts (`llama.cpp #25441`), and horizontally fuse contiguous `W_gate || W_up` (+ `shared_gate || shared_up`, up to **6 ops** in `llama.cpp #26779, #31898` **+10–12.4%**; `TRT-Edge nvfp4DualGemmPlugin`) with in-register `SwiGLU`/`GeGLU` epilogue.
2. **Dispatch per-expert adaptive tiles (`MonoMoE SwapAB`, `MoeMega`, `N72/N80` + Vendor Gate)**:
   - Keep $R \le 32$ on persistent `MoeMega` (`uzu`: fuses `RouterTopK -> Gather -> GateUp -> SiLU -> Down -> ScatterAdd` in 1 kernel with threadgroup barriers, saving `4–5` dispatches/layer), `Strata MonoMoE` **Weight-Major `SwapAB`** (`mma(W_tile, X_tile)` so tiny token counts `1..16` pack along the `8`-wide MMA operand rather than wasting `75–93%` of `16/64`-row tiles!), or `SM120/121` resident-grid MoE (`TRT-Edge 5136119f`).
   - Add `N24/N48/N72/N80` wave-saving tiles (`FlashInfer #7961`) and `BN = 64` narrow-column tiles (`mlx-core #4853`). **Vendor divergence (`Strata #6791`)**: enable mid-regime adaptive per-expert kernel switching on **CUDA** (`+12%`), but keep it **OFF on AMD ROCm/HIP** (`hipModuleLaunchKernel` dispatch cost exceeds small-expert savings!).
3. **Enforce Deterministic FP32 `top_k` Reduction & Algebraic Collective Cuts**:
   - Write `down_proj` partials to `[T, top_k, H]` and sum in **fixed `0 .. top_k - 1` order in FP32** — never unordered FP16/BF16 `atomicAdd` (`TRT-Edge 23aa9e4d`).
   - Sum `y_routed_local + y_shared_local` **before** TP `AllReduce` (`3 -> 2` collectives/block, `llama.cpp #26490`), use **Row Reduce-Scatter** on MoE prefill (**-41% fabric bytes, +33.9% PP**, `TensorFold #2977`), and overlap communication at small batches via **Single-Batch Overlap (`SBO`, `SGLang #9660`)**.
4. **Build Out-of-Core Streaming on Non-Stalling `Mixed(1+K+F)` Foresight & `RouterLookahead v2`**:
   - Maintain a GPU-resident `expert_id -> slot_id` table (`ClassLRU` `CRF` $H=128$, `llama.cpp #33963`) paired with [memory-arbitration-elastic-kv-and-expert-tiering](../../../skills/common/memory-arbitration-elastic-kv-and-expert-tiering/SKILL.md).
   - **Probe $x_{\text{post\_attn}} + x_{\text{shared}}$ (`Strata RouterLookahead v2`)** to predict layer $l+1$'s experts (`~85–92%` recall) and embed **`F` non-stalling foresight prefetch rows (`Mixed(1+K+F)`, `Magnitude`)** directly inside layer $l$'s copy descriptor — if NVMe/RAM DMA misses layer $l+1$'s deadline, drop or CPU-assist without stalling the GPU queue!

### Reference Skew-Safe MoE Dispatch & Deterministic FP32 Combine

```cpp
// 3-regime MoE dispatch + non-PoT wave-saving tile selector + deterministic FP32 combine
int pick_expert_m_tile(int routed_rows) {
  for (int tile : {8, 16, 24, 32, 48, 64, 72, 80, 128}) {
    if (routed_rows <= tile) return tile; // 65..80 rows run in 1 N72/N80 wave, not 2 N64 waves!
  }
  return 128;
}

void dispatch_moe_layer(const half* x, int B, int L, int top_k, half* y_out) {
  const int R = B * L * top_k;
  if (R <= 16) {
    launch_unsorted_gather_qmv_w4a16(x, B * L, top_k, y_out); // Skip radix-sort & act-quant!
    return;
  }
  Q8Act x_q = quantize_activations_once(x, B * L);            // Quantize [B*L, H] ONCE (-61%)
  ExpertBuckets b = group_by_expert_gpu(x_q, B * L, top_k);
  launch_adaptive_grouped_qmm(x_q, b, /*allow_bn64=*/true);   // Signals per-tile SBO flag
  // Deterministic 0..top_k-1 FP32 reduction + local shared-expert add BEFORE TP AllReduce:
  combine_topk_fp32_plus_shared(b.partials, /*shared_local=*/y_shared, top_k, y_out);
}
```

## Cross-Engine Evidence

| Runtime | Commit / PR | Mechanism | Measured Result |
| :--- | :--- | :--- | :--- |
| `mlx-core` & `mlx-lm` | `#4508`, `#4554`, `#4853` | `N >= 64` sort gate + NVFP4 `gather_qmm` + `64-col` narrow MoE | **8.25–11.09×** MoE prefill; **2.3–3.8×** narrow-expert decode |
| `TensorRT-Edge-LLM` | `e649dadc`, `5136119f`, `23aa9e4d` | `tn8..tn128` grouped TMA + `640`-row resident MoE + FP32 top-k sum | Graph-safe Blackwell MoE + exact greedy speculative `AL` |
| `FlashInfer` / `vLLM` / `SGLang` | `#7961`, `#6346`, `sglang #9660` | `N72/N80` wave tiles + persistent GIN/NVLS `MegaMoE` + tile `SBO` | **-24% to -48%** MoE layer latency on B200 / 8×H200 |
| `TensorFold` | `#2977`, `#3667`, `#5471`, `408e537a`, `e396771f` | MoE row reduce-scatter + prologue router dedup + `io_uring` `O_DIRECT` + SSD PLE | **+33.9% TP PP** (`-41%` bytes); **+8.0%** router; **7.4×** I/O; **+84.8%** SSD tok/s |
| `llama.cpp` | `#25267`, `#31615`, `#26779`, `#31898`, `#25441`, `#33963` | 18-variant `TOPK_MOE` + 6-op `Gate+Up+Shared+GLU` + quant-once + `ClassLRU` | **-330 ops/step**; **+10–12.4%** `B=2..8`; **-61%** input quant; zero-D2H graph |

## Anti-Patterns & Reverted Traps

- **Breaking horizontal `Gate+Up` (`DualGemm`) fusion via token-major reshapes without a CI fusion-count gate (`TRT-Edge e649dadc`, `ExecuTorch #25695`)**: Inserting non-canonical `view`/`reshape` ops before MLP projections silently caused the graph compiler to emit separate `gate` and `up` GEMMs, regressing prefill — always assert fused `DualGemm`/`MUL_MAT_ID+GLU`/`TOPK_MOE` op counts in CI (`llama.cpp test-fusion.cpp`).
- **Sizing static MoE tiles from average density $R / E$ (`llama.cpp` revert `#28551`)**: Zipfian routing concentrates $30\%+$ of tokens onto 2–4 hot experts, causing overflow or catastrophic padding waste.
- **Splitting small decode batches ($B = 16..64$) for Two-Batch Overlap (`TBO`)**: Halving $B$ starves `wgmma`/`tcgen05` `64`-row tiles; use **Single-Batch Overlap (`SBO`)** instead (`SGLang #9660`).
- **Using buffered OS `mmap` for out-of-core MoE/PLE when `model > RAM` (`llama.cpp #33698`, `TensorFold 408e537a`)**: Evicts active GPU/Metal working sets and causes page-fault storms; switch to `O_DIRECT` / `F_NOCACHE` + explicit slot caches.
- **Asymmetric TP local vs wire rounding before MoE router (`llama.cpp #22299`)**: 1-ULP rank divergence routes borderline tokens to different experts at layer $l+1$ and hangs/corrupts TP; always pre-round local partials through `T_wire` and accumulate in canonical rank order `0..R-1`.

## Verification Contract

1. Assert `token_sha256` bit-identity across `BS=1` vs `BS=16` (`solo == concurrent`) and `TP=1` vs `TP=2/4` (`rank 0 == rank k`) over 256 greedy tokens on an MoE model.
2. Enforce a **Fusion-Count Regression Gate** (`TRT-Edge e649dadc` / `llama.cpp test-fusion.cpp`): inspect the compiled engine/graph and assert exact expected counts of fused `TOPK_MOE` routers and horizontal `Gate+Up(+Shared)+SwiGLU` (`DualGemm`) ops across both decode and prefill buckets (`0` silent topology fallbacks across `ubatch` sizes, `#29986`).
3. Sweep routed token counts $R \in \{4, 8, 16, 32, 64, 72, 128, 640, 2048\}$ under synthetic Zipfian skew ($s = 1.2$) and verify zero wave-spill regressions at `65..80` tokens/expert.
4. On out-of-core runs (`VRAM = 0.5 * model_bytes`), verify zero OS page-cache growth (`RSS` flat within `<= 64 MiB` I/O ring budget) and zero D2H syncs on `ClassLRU`/CLOCK slot hits.
