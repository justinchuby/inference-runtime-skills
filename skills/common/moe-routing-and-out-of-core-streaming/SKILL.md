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
### Mental Model (First Principles)

A mixture-of-experts (MoE) layer picks a few small networks per token instead of using every weight. The chain is **Router → Top-K → Gather → Gate/Up → SwiGLU (Swish-gated linear unit) → Down → Weighted Combine**. When one or two tokens share an expert, moving its weights and launching kernels can cost more than the arithmetic. Sorting too early pays overhead without reuse, but a very busy expert can reread its full weights if it spills into a second tile. In a profiler, count tiny launches, rows per expert, bytes per weight pass and time waiting for expert transfers before changing the kernels.

- Use for both in-memory experts and models larger than video random-access memory (VRAM) or host random-access memory (RAM), including large per-layer embedding (PLE) tables. Prefill ingests prompt tokens; decode generates new tokens; speculative verification processes several candidate rows at once.
- If out-of-core, first compare required versus prefetched reads and count late arrivals; high cache hit rate does not guarantee low exposed input/output (I/O) latency.
- If greedy tokens drift under batching or tensor parallelism (TP, model math split across devices), first inspect the router's ties, reductions and wire rounding rather than tuning tiles.
- The [implementation matrix](references/moe-regimes-and-slot-cache-matrix.md) has layouts, numerical rules, storage fallbacks and device-specific cases.

## Quantitative Crossovers & Equations

**Routing load.** `B` is sequences in the batch, `L` new rows per sequence, `T = B * L` real token rows (sum the actual lengths for ragged input), `E` the count of routed experts, `k` experts selected per token. There are `R = T * k` assignments. Let `m_e` be the measured rows for expert `e`.

- Independent uniform top-`k` subsets give an unconditional mean `R/E` including empty experts, and an expected mean among selected experts of `(R/E) / (1 - (1 - k/E)^T)`. For `B=64`, `L=1`, `E=256`, top-4 gives **1 row per expert** unconditionally and about **1.575** among nonempty experts; top-8 gives **2** and about **2.30**. These are averages, not upper bounds; real Zipf-like routing concentrates load.
- Tiny `R <= 16` (some unsorted vector paths win until `R < 64`): use direct quantized-weight matrix–vector gather (`gather_qmv`) without sorting or activation quantization. Intermediate work: quantize once if profitable, use a small resident grid or sorted grouped quantized matrix–matrix kernel (`gather_qmm`). Large work: grouped tiles and a device queue; on the SM120/121 Blackwell implementation, `R <= 640` uses a resident phase barrier, `R > 640` a producer/consumer queue. These are fixture dispatch edges, not universal.
- Sort only when `sort_time + permute_time + grouped_time < direct_time`, all in seconds and including the inverse mapping. In the MLX `[64,4E)` dead zone the sort occurred without grouped execution; require `do_sort == use_grouped_qmm`. With `E=256` this avoids a sort-only band at `R=64..1023` on that dispatch.

**Weight waves and quantization.** `B_M` is token rows/tile and `B_N` its output columns; `ceil(m_e/B_M)` estimates weight passes absent reuse through cache. For 73 rows, `N64` (a kernel name for a token tile) takes two waves, `N80` one; choose `N24/48/72/80` where supported. `B_N=64` covers the tail of 704 columns (`5 * 128 + 64`) without padding another 128. Quantizing the input once rather than per route avoids `1 - 1/k` of quantized input elements (87.5% for `k=8`); llama.cpp `#25441` measured **61% less input-quantization time**, not 87.5% less layer time.

**Offload crossover.** On a discrete Peripheral Component Interconnect Express (PCIe) device, compare host compute for `m_e` rows to weight copy plus GPU (graphics processing unit) compute. For CPU (central processing unit) and GPU effective rates `F_CPU`, `F_GPU` in operations/s, weight bytes per element `b_w`, and effective `BW_PCIe` in bytes/s, the compute-bound marginal threshold is `M_e* = b_w / (2 * BW_PCIe * (1/F_CPU - 1/F_GPU))`. At 0.5 B/weight, 1.5 trillion operations/s CPU and 22 GB/s link (GB = billion bytes), with much faster GPU math it is about 17 rows. For isolated misses also include start-up, activation transfers and RAM read time.

With unified memory architecture (UMA) CPU, GPU and storage contend for `BW_shared` (measured bytes/s). Lower bound: `step_s >= (GPU_bytes + CPU_miss_bytes + staged_storage_bus_bytes) / BW_shared`. If staging writes and rereads are excluded from the first two counts, 2 MiB (mebibytes, `2^20` bytes each) of staged payload can add 4 MiB of bus traffic; never double count. At 1,000 GB/s, 400 MB (million bytes) of already-accounted GPU/CPU traffic alone costs at least 0.4 ms. Do not expect CPU execution to hide GPU misses on a saturated shared fabric.

## Step-by-Step Optimization Recipe

1. **Fuse routing without changing the model.** llama.cpp `#25267/#31615` uses 18 `TOPK_MOE` variants: a warp (GPU lockstep lane group) per token runs softmax, sigmoid or square-root softplus (`sqrt_softplus`), optional selection bias, DeepSeek sum-of-top-two group scores and group mask, then stable top-k, clamp/normalize and scaling as specified. Selection bias must not contaminate unbiased output weights. Keep structural graph matching independent of batch (`#29986`); select kernels by shape later.
   - Use a single fused CPU router projection/vector selection pass to avoid thread barriers, or TensorFold `#5471`'s multi-row router in the normalization/rotation prologue, with expert deduplication (**+8%** fixture).
2. **Fuse math and fix the layout.** Quantize `[T,D]` once (`D` hidden columns), then index it by token for all routes. Fused Gate+Up+Shared_Gate+Shared_Up plus routed/shared SwiGLU can replace six ops (`#26779/#31898`, **+10–12.4%** fixture). Keep gate/up intermediates in registers before down projection. In continuous integration (CI), count fused `DualGemm` layers; token-major reshaping silently broke matching (`e649dadc`). A true CPU level-2 cache (L2) or GPU static RAM (SRAM) path keeps only `[BLOCK_M,I_tile=256]` Gate+Up→SiLU (sigmoid-weighted linear unit) results then accumulates Down into a private output tile. Entire-batch scratch under one fused operator is **not** L2-resident.
3. **Dispatch by actual load and hardware.** Small unsorted paths include MonoMoE `SwapAB`, placing weights first in `mma(W,X)` (matrix multiply-accumulate) so tiny token counts occupy the narrow operand, and uzu `MoeMega`, a single persistent dispatch for up to 32 token rows on supported devices. For skew, select tiles from actual counts; use the SM120 phase/queue split only with its residency conditions. Strata `#6791` mid-coverage **expert residency swaps** gained up to **9% on CUDA** (NVIDIA GPU platform) and lost **7.8% on AMD ROCm**; do not misread this as a universal kernel tile result.
4. **Preserve canonical combine and shrink collectives.** Store partials by `[token, route_slot, hidden]`; multiply by gate weight and sum exactly in slot order `0..k-1` in 32-bit floating point (FP32), with one final cast. For TP, pre-round local partials through the same wire type `T_wire` as remote and accumulate in rank order (`#22299`). Where algebra permits, add local routed + shared expert contributions before AllReduce (sum across all ranks), **3→2** reductions/block. Keep prompt rows sharded through normalization with Row Reduce-Scatter (`#2977`: **−41%** fabric bytes, **+33.9%** prefill throughput fixture). Single-Batch Overlap (SBO, `#9660`) streams each completed Down tile into combine while the rest compute; Two-Batch Overlap (TBO) can starve rows by splitting a small batch.
5. **Stream exact data, never predicted routing.** Use a device-resident expert→slot map with completion leases over the union of active rows. Start with CLOCK second-chance or `ClassLRU` (#31233/#33963), whose combined recency/frequency (CRF) score uses a 128-token half-life. Magnitude `Mixed(1+K+F)` runs `1` exact row, `K` candidate rows to verify and `F` non-stalling forecast rows; the latter can miss and issue prefetch requests but never commit results. Strata `RouterLookahead v2` predicts with `x_post_attn + alpha*x_shared` (post-attention vector plus scaled shared-expert residual; centered kernel alignment, CKA, was 0.91 in its fixture). Route required misses exactly by demand transfer or a validated CPU implementation.
6. **Bound storage and slot bytes.** Use explicit asynchronous reads for oversubscribed expert/PLE data (`O_DIRECT` on Linux, `F_NOCACHE` on macOS, unbuffered on Windows). Deduplicate PLE token IDs, gather the active window only when the model allows, and lease its slots until device completion. Pack immutable variable-bitrate trellis-quantized (`STQ`) expert homes by each expert's exact bytes plus required alignment, not worst-case stride; keep size-classed swap slots. `aesoteric-labs/basalt` saved **40–50 GiB** of high-bandwidth memory (HBM3e) in reported packs.
   - Reserve I/O credits for exact demand before issuing forecasts; a stale forecast may be dropped, an exact miss may not.

### Naive (Slow/Broken)

```text
for token, route in all_routes:
    w = fault_in_expert(route.expert)
    atomic_add_half(y[token], run_expert(w, quantize(x[token])) * route.weight)
```

### Optimized (Fast/Exact)

```text
routes = fused_router(x)                        # stable (token, slot, expert, weight)
lease = exact_slots_for_union(routes.experts)   # ready before any consumer reads
mode = choose_by_counts_and_measured_cost(routes)
act = quantize_once(x) if mode.needs_quant else x
partials = down_after_fused_gate_up(act, routes, lease, mode)
for token in real_tokens:
    y[token] = cast(sum_fp32_in_slot_order(partials[token], routes.weights[token]))
release_on_gpu_completion(lease)
```

## Cross-Engine Evidence

| Runtime / anchor | Fixture evidence or implementation contract |
|---|---|
| llama.cpp `#25267/#31615/#29986`, `#26779/#31898`, `#25441` | ~330 router nodes removed per 48-layer step, batch-independent structural fusion, +10–12.4% at `B=2..8` and −61% input quant time in separate fixtures. |
| TensorRT-Edge-LLM `e649dadc`, `5136119f`, `23aa9e4d` | `tn8..tn128` grouped variants, resident/queue split, DualGemm layer-count check and deterministic top-k reduction. |
| MLX `#4508/#4554/#4853` | 8.25–11.09× NVFP4 (NVIDIA 4-bit floating-point) MoE prefill and 2.3–3.8× narrow-column kernel fixture; gate sort with grouped support. |
| FlashInfer `#7961/#6346`, vLLM `#62603`, SGLang `#9660` | N72/N80, persistent distributed MegaMoE and per-tile SBO; −48% layer latency on 8×H200 and −24.2% on a separate B200 fixture. |
| TensorFold `#2977/#3667/#5471/#1462` | −41% prompt fabric bytes / +33.9% prefill, +84.8% SSD expert decode, +8% router prologue, +38.7% batched Darwin SSD PLE; independent results. |

## Anti-Patterns & Reverted Traps

- Never install a tile from uniform mean occupancy (`#28551` reverted); assert overflow and skew behavior. Launch sort only with the grouped consumer, not by shape alone.
- Do not force dynamic four-bit activation quantization in tiny decode; the changed rounding can destabilize expert choice and speculative acceptance. Sorting can also hide a broken top-k slot order.
- Avoid asymmetric TP conversion, half-precision `atomicAdd`, and unmasked padded rows. Fixed-order local combine alone does not make different TP widths identical.
- Avoid buffered file mapping (`mmap`) on a thrashing out-of-core workload; do not all-offload misses to CPU, count shared UMA buses twice or evict leased experts to fit a forecast.
- Do not transplant CUDA adaptive swapping to ROCm without contention measurements, or replace SBO by TBO when half-batches do not fill the matrix tiles.
- Do not serialize host submission to ask whether a cache hit completed; make dependencies device-visible and measure the graph's actual replay path.

## Verification Contract

1. Compare exact route IDs, top-k slot weights, pre-cast sums, a hash of 256 greedy tokens and fixed-seed tokens against the same numeric reference. Run solo vs concurrent and TP=1/2/4, checking rank agreement, ties, padding and speculative acceptance length (AL, accepted tokens/round); block any unsupported exactness claim.
2. Count expected fused router/DualGemm layers and lifetime dependencies across decode and prefill buckets; trace actual kernel selection and absence of sort-only launches. Sweep `R=4,8,16,32,64,72,128,640,641,2048` and skew `65..80` rows/expert, recording tile spill and transfers.
3. Stress GPU-to-host synchronization, pinned I/O and resident set size (RSS), dropped forecasts and cache leases at half model capacity. Compare streamed outputs with fully resident outputs. Start with a bounded 64 MiB staging fixture; report process RSS and operating-system (OS) file-cache growth separately.
4. Report warm/cold median and tail latency, prefill/decode tokens/s, bytes by tier, collective bytes and interval-union busy time. Roll back optional fusion, offload or streaming if the complete workload loses or quality changes.
