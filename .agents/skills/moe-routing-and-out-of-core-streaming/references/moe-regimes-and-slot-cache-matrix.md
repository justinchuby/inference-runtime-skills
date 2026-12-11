# MoE Dispatch, Deterministic Combine and Out-of-Core Slot Cache

## 1. Start with the layer and measure its traffic

Mixture-of-experts (MoE) uses `k` selected expert networks per token, out of `E` routed experts. Run the exact chain **Router → Top-K → Gather → Gate/Up → SwiGLU → Down → Weighted Combine**. A shared expert is an additional, generally always-on path, not one of the `k` choices.

| Buffer | Shape and purpose |
|---|---|
| Hidden input `X` | `[T,D]`: `T` real token rows, `D` hidden columns. `T=B*L` for `B` sequences and `L` new positions each; sum real lengths for ragged input. |
| Router weights/scores | Weights `[D,E]`; scores conceptually `[T,E]`. The fast path keeps scores in lane registers where hardware permits. |
| Routes | `[T,k]` pairs of expert ID and weight; maintain original `route_slot` even when physically grouped. |
| Expert weights | `W_gate` and `W_up` `[D,I]`, `W_down` `[I,D]`; `I` intermediate columns, plus scale/packing metadata. |
| Expert activation | `SiLU(XW_gate) * (XW_up)`, where `SiLU(z) = z * sigmoid(z)` is the sigmoid-weighted linear unit and the product is SwiGLU. Apply model-defined clipping or other activation exactly. |
| Partial outputs | `[T,k,D]` conceptual layout; per-route Down result before its final gate weight. Use an invertible permutation if the physical layout is grouped. |
| Output | `[T,D]`; reduce weighted routes in slot order and combine the shared contribution at its model-defined location. |

- Record per-kernel launches and gaps, row-count histogram and peak, expert-weight bytes loaded, tile waves, cache misses, transfer deadlines, and observed board/host bandwidth. Label prompt prefill (ingest), decode (generation) and candidate verification separately.
- For a layer, `R=T*k` valid assignments, `m_e=count(routes==expert e)` token rows, `sum(m_e)=R`; a padded or inactive row is not a real route. Expert parallelism (EP) distributes experts across processors, tensor parallelism (TP) splits tensor math across peers.
- Under independent uniform top-`k` subsets across tokens, `m_e` is binomial with per-row probability `k/E`. Its expectation is `mean(m_e)=R/E`, `P(m_e>0)=1-(1-k/E)^T`, and the conditional mean is `mean(m_e)/P(m_e>0)`. With `B=T=64`, `E=256`, top-4 has 1 row unconditionally and about 1.575 rows among nonempty experts; top-8 has 2 and about 2.30 rows. Values above two can and do occur.
- In the same model the expected distinct experts across a `T`-row window is `E*(1-(1-k/E)^T)`. For `T=8`, `E=128`, `k=8`, expect about 52 distinct experts rather than eight. Use the actual union for leases; the formula is only a capacity estimate.
- Real Zipf-like (power-law) load is not uniform; the mean does not bound the hottest expert. llama.cpp `#28551` reverted an average-width tile selector; capture max and percentiles as well as mean.

## 2. Implement the router and projection fusions

1. Build a scalar exact reference: project in the intended operation/type order, apply only the configured score function, then perform bias, group selection, top-k, normalization, clamping and scaling as the original model specifies.
2. llama.cpp `#25267/#31615` uses 18 `TOPK_MOE` compiled variants (not 18 extra launches). Typical functions are softmax, sigmoid or square-root softplus (`sqrt_softplus`, `sqrt(log(1+exp(z)))` evaluated stably).
3. Keep separate selection scores and output weights. DeepSeek-style correction bias is used to select experts; the contribution uses the **unbiased** gate probability, then model-specified renormalization/scaling. Do not copy the biased score into the output weight.
4. For DeepSeek grouped routing, partition experts, sum the top two selection scores in each group, select the configured number of groups, mask all others and top-k within survivors. Do not reinterpret “top two within each group” as “pick only two groups.”
5. Define reference tie-breaking per model and stable slot order; use the same comparison on all devices. Test ties, near ties, equal group scores, all masked/padded rows and normalization where the denominator is zero or underflows.
6. Map one warp (GPU lockstep lane group) per row where profitable (`TOPK_MOE` / TensorRT-Edge-LLM `moeSigmoidGroupTopkKernels.cu`). Use lane shuffles or register sorting, keep intermediate scores off high-bandwidth memory (HBM), and emit only route IDs and weights. The cited 48-layer fixture removed about 330 graph nodes/step; that is not 330 deleted launches on every implementation.
7. Phase 1 structural fusion is batch independent (`#29986`): match operation sequence, dtype (data type), stride and alias/liveness; add early-read allocation dependencies (`alloc_dep`) when fused lifetimes change. Phase 2 chooses the kernel on runtime shape without rewriting graph topology or reallocating its inputs.
8. TensorFold `#5471`: run the multi-row router matrix–vector projection (GEMV) in spare workgroups of the preceding normalization/rotation prologue, then parallel dedup into an active-expert bitset. Only set valid, generation-scoped bits. Reported **+8.0%** tokens/s on its speculative Metal fixture.
9. CPU (central processing unit) port: project row-wise and perform register-vector softmax/sigmoid/group-top-k on the owning worker, use local selection buffers, then publish compact routes once. Do not wake the full pool for each tiny op or allocate a layer-wide score buffer for decode. This is a proposed fusion in the x86 synthesis, not evidence that every CPU backend already implements it.
10. Quantize `X[T,D]` **once** for any path that needs quantization, preserving row scales and block sums (`Q8_K` plus `bsums`, or the supported floating-point 4-bit format). Gather indices into it; do not quantize `[R,D]` after duplicated gathers. At `k=8`, 87.5% fewer elements enter quantization; the measured input-quant time reduction was 61% (`#25441`).
11. Horizontally pack `W_gate || W_up` per expert in compatible formats. Also pack `W_shared_gate || W_shared_up` if the shared path's dtype and layout match. Load the common input once, compute Gate+Up and Shared Gate+Up plus two SwiGLU activations (up to six fused ops, `#26779/#31898`).
12. Compute the SwiGLU epilogue in registers before materializing `[R,I]`, not writing `[R,2I]` out and reading it back. At `R=128`, `I=2,048`, two-byte elements, `[R,2I]` is 1 MiB written plus a possible 1 MiB read avoided (MiB = `2^20` bytes); Down may still need the `[R,I]` buffer.
13. TensorRT-Edge-LLM `nvfp4DualGemmPlugin` and llama.cpp `MUL_MAT_ID+GLU` (`test-fusion.cpp`): require the expected fused layers in continuous integration (CI), not just passing outputs. `e649dadc` documents token-major reshape breaking the builder's matcher and regressing Thor prefill. Record layer counts at build and actual execution across prompt and decode shapes.

### Real CPU level-2 cache (L2) or GPU static RAM (SRAM) tiling

- SGLang CPU's fused operator allocates `ic1[R,2I]` and `ic2[R,I]`; it executes full Gate/Up, activation, then Down passes. This is not a single cache tile despite being one entry point. At `T=4096,k=8,I=2048` and two-byte elements those intermediates hold about 403 MB (MB = million bytes); writing and reading once costs about 805 MB per layer if spilled.
- Give one worker or thread block ownership of `[BLOCK_M,D]` output with `BLOCK_M` token rows. Iterate `I_tile=256` intermediate columns (tune by cache and panel layout). Keep gate/up/scales and only the active `[BLOCK_M,I_tile]` in private or shared fast memory.
- Baseline BF16 (bfloat16, 2 B) activation tile and FP32 (32-bit floating-point, 4 B) output accumulator footprint is `BLOCK_M*I_tile*2 + BLOCK_M*D*4` bytes. At `BLOCK_M=32,D=7168` this is 16 KiB plus 896 KiB (`KiB=1024 B`), before packed weights and temporaries; use measured effective L2, not its nameplate.

```text
for expert, row_block in assigned_blocks:
    out = zero_fp32(BLOCK_M, D)
    for i in intermediate_tiles_ascending(width=256):
        g, u = dual_projection(X[row_block], W_gate[:,i], W_up[:,i])
        h = model_cast(silu(g) * u)
        out = ordered_down_accumulate(out, h, W_down[i,:])
    write_one_partial_per_route_slot(out)
```

- Keep all `I` tiles under one output owner where possible. If split across workers, reduce partial accumulators in fixed order; verify that split/cast policy meets the numeric reference. Include weight panels and occupancy in capacity estimates for CPU L2 or GPU SRAM.
- Disable the tiled path in tiny decode if whole activations fit in cache and per-tile overhead dominates. Gate Advanced Matrix Extensions (AMX) and other vector/matrix instructions on available hardware, operating-system permission and measured per-expert reuse; one global average can route hot and cold experts incorrectly.

## 3. Dispatch by rows, actual skew and the backend

| Regime / seed values | Path | Check before shipping |
|---|---|---|
| Tiny `R <= 16`; some implementations direct until `R < 64` | Unsorted quantized-weight matrix–vector (`gather_qmv`) or fused resident decode. `W4A16` uses 4-bit weights and 16-bit activations; `W2A16` uses 2-bit weights and 16-bit activations. | No sort/permute kernels or dynamic activation quant unless proven profitable and exact under the chosen contract. |
| Middle, starting between `R=16` and `64` | Quantize input once if needed, count rows and enable small grouped (`gather_qmm`) or resident-grid tiles. | Cost of grouping and inverse mapping must be repaid. Grouping and resident-grid selection are independent decisions. |
| Large routed batch | Count/sort device routes, run grouped matrix–matrix tiles via persistent queue, and overlap completed tiles with combine. | Split by actual expert counts; handle tail blocks, masked routes and backpressure. |

- Sort cost criterion: `t_sort + t_perm_in + t_grouped + t_perm_out < t_direct`, all in seconds and for the complete selected layout. Example: `8 + 4 + 30 + 4 = 46 µs` loses to a `40 µs` direct path; `22 µs` grouped makes it `38 µs`, a small win to validate (µs = microsecond).
- MLX trap: sorting once `R>=64` while `gather_qmm_rhs` groups only at `R//E>=4` means `[64,4E)` sorts for no grouped benefit. Compute `use_grouped_qmm` from measured capability and cost, set `do_sort==use_grouped_qmm`, pass sorted metadata to Gate/Up/Down and unpermute once.
- Implement stable scatter `grouped[index_at_expert] = (expert,token,route_slot)`. Verify histogram/prefix-sum bounds, exact route cardinality, and source/target lifetime across duplicate token rows.
- Pick row tile `B_M` from the measured `m_e` and supported candidates (for example 8, 16, 24, 32, 48, 64, 72, 80, 128 rows); cap it by occupancy/register pressure. Weight pass estimate without cache reuse is `ceil(m_e/B_M)`. With 72 rows, two passes at 64 or one at `N72`; with 73–80 rows, `N80` can still fit one weight wave.
- Non-power-of-two `N24/N48/N72/N80` denote token tiles in those kernels, not output columns everywhere. `B_N=64` is a separate **column** tile: 704 columns split as `5*128+64`; use a narrow tile for the 64-column remainder rather than 128 padded columns. Apply only if strides/layout and backend support it.
- MonoMoE `SwapAB` (Strata): transpose the multiply convention to `mma(W_tile,X_tile)` (matrix multiply-accumulate), putting weights on the wide operand and scarce tokens on the narrow one. An 8-token tile avoids 75% padding of a 32-token tile at 8 rows; one token still has inactive lanes.
- uzu `MoeMega`: one persistent Metal dispatch for `T <= 32` in its supported batch path. Router, group/gather, shared and routed Gate/Up, epilogue, Down and ordered combine use resident workers and queues, `coherent(device)` phase barriers, and generation-safe waits. Use staged groups above the tested crossover or when the barrier cannot guarantee concurrent progress. It is not distributed FlashInfer `MegaMoE`.
- SM120/121 (NVIDIA Blackwell device variants) TensorRT-Edge-LLM `5136119f`: resident phase-barrier implementation up to 640 routed rows with restricted layouts/launch residency; above 640 use the global producer/consumer atomic tile queue. SM100/110 variants use different matrix/addressing machinery; Thor `e649dadc` has grouped `tn8..tn128` and a fixed grid with invalid tiles suppressed.
- A persistent barrier is safe only when every required producer can be scheduled with all waiters present. Verify launch bounds for each device, including register and shared-memory resource changes. The queue's atomics schedule work, not the floating-point reduction order.
- Record the SM120/121 mechanism without copying its 4-bit-weight/4-bit-activation mode as a general decode choice. Use the higher-precision activation path for low-row decode; only test aggressive 4-bit activations in calibrated compute-heavy prefill with a quality gate.
- Strata `#6791` concerns online **expert residency swapping** at mid coverage (~15–65% resident), not a portable result for adaptive tile dispatch. The measured aggressive policy gained **+5.7% to +9.0% CUDA**, regressed **−7.8% ROCm/HIP** on `gfx1100` under copy-engine (SDMA) contention. Benchmark host launch costs independently before enabling per-expert kernel switches.

## 4. Canonical combine, communication and overlap

1. Materialize Down outputs in a deterministic slot layout `[T,k,D]` (grouped layout is fine with the correct inverse index). Write only assigned slots; mask invalid routes before any load and avoid stale partials.
2. For each token/column start an FP32 accumulator at zero, multiply by that slot's router weight, and add in `0..k-1` order. Use the reference multiply/add contraction policy and cast once. TensorRT-Edge-LLM `23aa9e4d` repaired FP16 (16-bit floating-point) atomics that changed greedy/speculative outcomes.
3. TP peers pre-round every local partial through `T_wire` (the fabric dtype; e.g., FP32 → BF16 → FP32), then sum in canonical rank order. llama.cpp `#22299` applies the remote conversion even to local pieces; otherwise a one-unit-in-last-place perturbation can flip a later router tie. Rank identity at one TP width does not by itself prove width invariance.
4. If routed and shared linear outputs have the same TP shard semantics and readiness, sum them locally before one collective sum (AllReduce). `#26490`: `3 → 2` reductions per block. Verify rounding/order and gated shared-expert contributions, not just algebra.
5. Row Reduce-Scatter sums rank partials while leaving each rank only its assigned full-width output rows. Keep intervening operations row-local so there is no immediate all-gather that erases the win. TensorFold `#2977` TP=2 fixture `5.81 → 3.43 MiB/token`, **−41%** fabric bytes and **+26.5–33.9%** cold prompt prefill throughput.
6. Single-Batch Overlap (SBO, SGLang `#9660`): overlap the dense shared branch with routed dispatch receive; make Down tiles independently visible to Combine Send via flags. Two-Batch Overlap (TBO) bisects a batch: e.g., 64 rows becomes 32 per half and can starve a 64-row tile even before expert skew.
7. Tile flag protocol: Down stores payload, then releases `{epoch,tile_ready}`; the consumer acquires the matching epoch before sending or reading. Keep ring buffers until transport completion, make partial contributions arrive in any transport order but reduce in canonical slot order, and clear or generation-tag flags on reuse.
8. FlashInfer `#6346/#7961/#10075` and vLLM `#62603` add persistent cooperative MegaMoE using GPU-Initiated Networking and remote direct memory access (RDMA), with NVLink Switch reduction on supported systems. The reported **−48%** on 8×H200 and **−24.2%** on B200 were separate layer-latency fixtures, not a generic SBO improvement.

## 5. Device slot cache and exact streaming

- Use tiers: pinned device slots for hot experts, bounded/staged host DRAM (dynamic random-access memory) for remaining warm weights, Non-Volatile Memory Express (NVMe) cold records. Keep one stable expert→slot map for the graph rather than repacking all expert bases per token.
- Slot record: `expert_id, model_and_format_key, byte_offset, capacity_B, valid_B, state, generation, pin_count, last_use_fence, recency_or_class`. Maintain a separate in-flight read table so duplicate misses join one load.
- State machine: `EMPTY → LOADING → READY → RETIRING → EMPTY`. Publication requires memory visibility and actual ready bytes; never point the canonical route at a forecast that has only started loading.
- Lease the **union** of required experts for every active verify/prefill row in the window. Plan the admission and increment pins before allowing eviction. Release using the last GPU event for the entire lease. If the union is larger than cache, partition exact work into bounded waves and keep route output slots stable.
- CLOCK second chance: advance a hand over eligible slots, clear recently-used bits on first encounter, evict a subsequent unreferenced candidate only if its pin count is zero and its fence completed. Bound the scan; if all slots are leased, serialize at a known event or use a demand fallback.
- llama.cpp `#31233` `ClassLRU` has eight logarithmic least-recently-used buckets over combined recency/frequency `CRF(t) = sum(2^(-(t - t_i)/H))`; `t` and visits `t_i` are token-clock counts, `H=128` tokens is a half-life. At 128 tokens an old contribution is 0.5; at 256 it is 0.25.
- `ClassLRU` uses shared precomputed 32-bit floating-point thresholds and matched fused multiply-add rounding for CPU and CUDA. Test threshold boundaries and keep token epochs stable. In-graph lookup/eviction and pinned-host copy `#33963` avoided device-to-host synchronization on the small-batch (`B <= 8`) path. This is not direct SSD execution inside every device graph.
- TensorFold Fluid Subgraph Residency (FSR) uses CLOCK plus GPU-completion union leases and C3 next-layer forecasts. Its published SSD expert decode fixture (`#3667`) was `3.29 → 6.08` tokens/s (**+84.8%**) on a 32 GiB Mac and matched 256/256 reference tokens; that is not the independent PLE benchmark.

```text
need = unique_experts(exact_routes_for_active_window)
protected = pin_resident_matches(need)
for expert in demand_order(need - protected):
    admit_or_join_exact_read(expert, victim=unleased_fenced_slot)
    if no_victim: run_exact_wave_or_validated_cpu_fallback(expert)
offer_spare_io_credits_to_forecasts(after_reserving_demand_credits=True)
launch_when_required_bytes_are_visible()
retire_window_leases_on_completion()
```

- Magnitude `Mixed(1+K+F)`: `1` exact row, `K` tentative verify rows that must compute with all required experts, and `F` trailing guess-chain rows that **never wait** for misses. Front rows may skip absent experts, publish IDs into a low-priority prefetch ring, and have **no** authority to commit tokens or state.
- Exact guesses can still have wrong downstream routing when prior skipped experts changed hidden state. Treat future IDs as requests, not guaranteed predictions. Its counterfactual `Shadows` estimate marginal exposed I/O stall saved by depth versus wasted copies and cap verify width at the expert-union VRAM knee.
- Strata `RouterLookahead v2`: forecast next-layer or two-layer-ahead routes from `x_pred = x_post_attn + alpha*x_shared`; vectors in hidden columns, `alpha` dimensionless/fitted. Fold root-mean-square normalization (RMSNorm) scale into FP32 router weights, use a latest-job mailbox to replace stale forecasts, and protect `ForesightSwap` source and target generations with completion/hold leases (`#2134`).
- Centered kernel alignment (CKA) of 0.91 is a measured representation similarity, not a routing recall guarantee. Measure recall, on-time accurate reads, wasted bytes and demand latency; compare against TensorFold's preceding-hidden-state forecast and no forecast.
- Use a latest request per layer and reserve demand credits; harmless drop policy applies to *forecast work only*. If an expert needed by exact routing missed the deadline, fetch or run validated CPU math before consuming it. Never bias the selected expert to avoid a miss on an exact path.

## 6. Place hybrid execution by topology

- Discrete links: compare CPU computation in place vs moving a missing blob to GPU (graphics processing unit) over Peripheral Component Interconnect Express (PCIe). Let `m_e` rows share weights, `D,I` be hidden/intermediate columns, `b_w` bytes/weight, `b_a` bytes/activation. Three expert matrices contain `B_e=3*D*I*b_w` payload bytes and use approximately `6*m_e*D*I` operations.
- `T_gpu = B_e/BW_link + 6*m_e*D*I/F_gpu`; `T_cpu ≈ t_start + 2*m_e*D*b_a/BW_link + max(B_e/BW_ddr, 6*m_e*D*I/F_cpu)`. Times are seconds, `BW_link` and `BW_ddr` (host double-data-rate memory) measured bytes/s, `F_cpu/F_gpu` effective operations/s, `t_start` submission/doorbell seconds. Measure each term when overlaps invalidate the model.
- Compute-bound marginal crossover after amortizing activation and setup: `M_e* = b_w / (2*BW_link*(1/F_cpu - 1/F_gpu))` if `F_gpu>F_cpu`. Example: `0.5 B`, `22 GB/s`, `1.5e12 op/s` and much faster GPU yields `17` rows (`GB=10^9 B`). This is not the standalone threshold, which must include startup and CPU DDR floor.
- Equal-size tiny misses on independent servers: with PCIe/GPU service `L` and CPU service `R_cpu` in expert bytes/s, balance `bytes_GPU/L ≈ bytes_CPU/R_cpu`; ideal PCIe share `L/(L+R_cpu)`. Strata fitted `L/(L+c*R_cpu)` using dimensionless `c` for software/compute costs. At `L=25,R_cpu=30 GB/s`, ideal GPU share is 45.5%, not “all misses to CPU”.
- Group work per expert rather than moving its weights once per token; for the verify window measure one-hit misses vs weights shared by multiple rows. Prefer physical workers near the attached link on systems with non-uniform memory access (NUMA). Device-visible sequence/generation mailboxes avoid per-layer blocking host synchronizations; include fences and finite watchdog-safe waiting.
- Unified memory architecture (UMA) CPU/GPU/storage share `BW_shared` bytes/s. Bound `step_s >= (GPU_bytes + CPU_miss_bytes + DMA_bus_bytes)/BW_shared`; direct memory access (DMA) may stage a 2 MiB read as 2 MiB write plus 2 MiB reread, so count twice **only** if both actually use the fabric and neither is in the first two terms.
- Example: 600 MB of GPU weight traffic + 200 MB CPU misses + 100 MB staged payload written and reread is 1,000 MB on the bus, at least 2 ms at 500 GB/s (versus 1.2 ms for GPU bytes alone). Do not use the discrete split to “add” bandwidth on saturated UMA.
- Strata's zero-copy expert GPU reads over PCIe lost to triple-buffered DMA (`4.18` vs `2.91 ms`, `11.8` vs `14.1 GB/s` in a prefill fixture). Test explicit staging before leaning on mapped host memory; several outstanding transfers may be needed to sustain link throughput.

## 7. Files, variable-length homes and per-layer embeddings

- On Linux open uncached `O_DIRECT` reads with an `io_uring` completion ring where available; align request offset, length and buffers to filesystem/device requirements. Keep stable buffers until storage and device copy both finish. Use unbuffered overlapped reads on Windows; use a `pread` worker pool with `F_NOCACHE` and controlled readahead on macOS, where ordinary memory mapping can fault serially.
- Merge neighboring records into bounded 1–8 MiB reads where latency allows; borrow queue slots from forecasts before delaying demand. Do not block a working completion ring behind a demand waiting for that ring's release. Validate partial/error reads and handle unsupported filesystems with bounded buffered reads and `POSIX_FADV_DONTNEED` where supported.
- Measure queue depth (QD, outstanding I/O requests), bytes actually served and time in device DMA. TensorFold reported 7.4× (`4.7 GB/s` vs `640 MB/s`) for coalesced versus small strided reads, and separately `7.81 GB/s` on its fixed-buffer `io_uring` fixture. Neither number is model speedup.
- llama.cpp `#33698` found buffered faults thrashing when unpinned expert bytes exceeded roughly `1.2×` estimated RAM in its model. It used a 64 MiB staging ring; tune to budget and topology. macOS `#34226`: cache-bypassing expert reads gave **5.07× M2 Pro / 7.43× M4 Max** decode in the reported fixtures.
- Avoid storage sleep spikes on time-critical demand: Basalt `PleReader::set_keepalive` measured autonomous power state transition (APST) wake spikes at 5–30 ms, and tested periodic direct reads. Gate such polling by observed sleep stalls and budget/power, not by default.
- For immutable mixed-rate trellis-quantized (`STQ PAIR1`) experts, create a directory of actual bytes by expert and per-tensor offsets, format, scales and alignment. `home[e+1] = align_up(home[e] + expert_bytes[e], alignment_B)` in bytes. Parse and validate each range before dispatch.
- Example: three immutable blobs of 4, 6 and 8 MiB are 18 MiB instead of `3*8=24` MiB at MiB alignment. Uniform stride is still suitable for mutable arbitrary-rate swap slots, or use explicit size classes. Keep packed home addresses stable and validate generation when pointed to a movable slot.
- `aesoteric-labs/basalt` `134f0a33` / `88652021` reduces footprint by **40–50 GiB HBM3e** (third-generation extended HBM) in its `1.5–4.0` bits/weight STQ packs. Detailed receipts name DeepSeek-V4.1 on H200/B200; do not attribute exact savings to every trillion-parameter model.
- Per-layer embeddings (PLE) store token-specific data by layer, conceptually `[vocab,layer,embedding_width]`. Deduplicate token IDs across active rows, read offsets in order, gather/dequantize only requested rows, and scatter through the recorded inverse map.
- For sliding-window attention (SWA) PLE only when the model explicitly permits it, bound positions to `[max(0,t-W+1),t]` (`t` last position, `W` window length in tokens); mask sentinel IDs before looking up rows. LiteRT-LM `647215ff` shrinks this lookup; global PLE must not be blindly truncated.
- Use resident hot rows + exact SSD misses under a bounded staging budget. TensorRT-Edge-LLM `471d34d6`: CLOCK slot cache with reserved zero-pad slot and transactional pinning of all active IDs; 64 MiB I/O budget. LiteRT CPU-side PLE lookup can break device submission overlap (`a24de838`); put lookup and gather on-device where practical.
- TensorFold `#1462`: batched Darwin SSD PLE reported **+38.7%** decode (`75.8→105.1` tokens/s) and **3.2×** cold 2K-token TTFT (time to first token). This is separate from the FSR expert fixture. Cache-bypassing explicit reads are not mandatory for a small warm table that does not cause pressure.
- uzu's `256 × (11/5)^n` is a **token-chunk** ramp for overlapped embedding/n-gram lookups and GPU prefill, not SSD read sizes. At 55 µs I/O/token and 125 µs GPU/token, chunk `n+1` can be at most `125/55≈2.27` times chunk `n` to hide I/O in this model; sequence `256,563,1239` is a seed, not a universal tuning rule.

## 8. Bring-up and acceptance checklist

- First make all-resident CPU/GPU reference outputs correct. Compare router IDs and weights, per-route Down values and final canonical pre-cast sums. Inject near ties and masked/padded rows; prove the fast path never publishes NaN (not-a-number) from unused rows.
- Confirm bit or tolerance contract across active row counts, solo vs concurrent, TP widths and rank agreement. Use exact 256-token greedy hashes and fixed-seed tokens when claiming exactness; verify candidate acceptance length, not just token/s. Re-check quantized paths on quality-sensitive workloads.
- Log expected and observed compiled fused-layer counts, live alias dependencies and actual selected dispatch. Sweep `R=4,8,16,32,63,64,72,128,640,641,2048`, nonempty/empty groups and deliberate hot experts receiving 65–80 rows. Use a skewed test (e.g. power-log exponent 1.2) and independent small adversarial exact histograms.
- Assert no sort-only work, no `[R,2I]` round trip when fused, and no missed one-wave specialization where its selection rule predicts a win. Log intermediate bytes, thread occupancy, cache traffic and register spills; a launch count alone does not measure reuse.
- Force simultaneous cache misses, active-union overflow, recycled generations, partial reads, forecast misses, unsupported direct I/O, and late tile-ready flags. Exact demand must complete without a deadlock, slot alias or use-before-ready. Prove cache hits require no host synchronization on the promised graph path.
- In constrained mode (e.g. 50% VRAM budget), trace physical slot/staging accounting, process resident set size (RSS), OS page-cache growth, device stalls and miss transfer bytes independently. Compare with all-resident outputs and price donations against active KV pages rather than an unbounded “hot” cache.
- Measure in baseline/candidate/candidate/baseline order with cold and warm repeats, plus idle→burst. Report median and 99th-percentile step latency, prompt/generation rates and exposed collective and I/O time. Calculate busy time as the union of concurrent intervals, not their sum.
- Keep negative receipts: over-eager sort, mean-width tiling, unconditionally enabled ROCm swaps, low-row TBO, unsafe local wire rounding and saturating UMA CPU offload were different failure modes. Keep independent fallbacks and thresholds for each; do not trade away arithmetic correctness for a faster microbenchmark.

## 9. Implementation fixtures with expected observations

### A. Routing, grouping and numerical fixtures

1. Synthetic grouped router: for group A with selection scores `[0.90, 0.10, 0.05]` and group B with `[0.60, 0.59, 0.02]`, the group sums are `1.00` and `1.19`. If one group survives, B wins even though A has the highest individual expert score.
2. Give the same fixture unbiased scores for group B `[0.5, 0.2, 0.02]`, choose two experts and renormalize; the contribution weights are approximately `[0.7143,0.2857]`, not `[0.5042,0.4958]` from the biased scores.
3. If an engine supports normalized, unnormalized and clamped routing, make separate model fixtures; agreement on the normalized variant does not cover the others. Test softmax before vs after top-k only where the algebra and selected operation order permit it.
4. Route `token0→[(expert 2,slot 0),(expert 1,slot 1)]` and `token1→[(expert 1,slot 0),(expert 2,slot 1)]`. Stable grouped order writes `(token0,slot1),(token1,slot0)` for expert 1 and `(token0,slot0),(token1,slot1)` for expert 2.
5. Deliberately reverse the completion order of those groups; reconstructed outputs must remain identical. Compare both pair identity and the final weighted result so mistakenly swapped equal weights cannot hide an indexing bug.
6. FP32 demonstration with already-weighted contributions `[16777216,1,-16777216]`: left-to-right rounded accumulation yields 0, summing the large opposite values first yields 1. This is an edge fixture for order, not a model error bound.
7. Test a wire conversion near a rounding midpoint with one local and one remote shard per rank. Check the converted values on both ranks before reduction. Where AllReduce was delayed past the shared branch, also compare the final router input and next-layer expert IDs.
8. A tile-ready flag must not be sufficient for buffer reuse: delay the reader asynchronously across the next decode step and verify the writer selects another ring slot or waits for the correct completion epoch.

### B. Quantized layout and residency fixtures

- Check packed weight directory entries against file size with checked arithmetic; the last read must cover scale metadata without reading into the next incompatible record. A truncated direct read must not yield a ready slot.
- In-place conversion and read scheduling are different stages. Charge staging bytes for source and destination if simultaneous repack expands storage; release source pages only after the conversion fence.
- Where a hardware-specific packed tile requires aligned dimensions, pad storage with valid zeros or dispatch a shape-safe fallback. Bounds-check real routes before reading expert IDs, not after computing `base + id * stride`.
- For `[T,k,D]` partials, selected `T=64,k=8,D=4096` with 2 B/output uses exactly 4 MiB. If a custom kernel writes 4 B/partial, it needs 8 MiB. Budget the extra scratch before claiming residency wins.
- For a skewed histogram including 1, 16, 64, 72, 80 and 256 rows in different experts, compare per-expert selection to one uniform tile. Log weight reads and padding separately; the best tile may be smaller if a bigger one loses concurrent resident blocks.
- If quantization scales are token-specific, stamp them by original row index and test after forward/inverse permutations. If scales are expert-format-specific, group compatible consumers or retain distinct quantization formats rather than broadcasting an incompatible code.
- Use a reference single-expert GEMV with the same format as a straightforward fallback. Verify modified depacking, scale application and SwiGLU rounding independently before trying persistent scheduling.
- For Linux/Windows unified integrated GPUs, file cache plus driver/system allocations can double the peak resident bytes (llama.cpp `#26081`). Measure both copies; explicit loads with early source-page retirement can prevent a budget violation.

### C. Slot exhaustion and bandwidth fixtures

- Start with two slots and window `{A,B}`. Pin both, request forecast C, and assert C does not invalidate either existing map or wait on its own forecast. After the completion event, CLOCK may take one if neither is still leased.
- Next demand `{A,C,D}` with the same two slots. Split into exact waves, ensure C/D dedup applies only to identical keys, and leave all route results available until the single ordered combine.
- Force a canceled load for C to race with a new load for C in a different generation. A late I/O completion must either be joined by the correct claim or discarded; it must not overwrite D in a recycled physical slot.
- Reconstruct the cache at model swap or routing regime change. Reuse an existing physical handle only after clearing its old expert key and verifying byte capacity and generation. Do not fast-path “same expert ID” without its model and format identity.
- For a 64 MiB staging cap and 8 MiB buffers, at most eight such buffers fit before metadata/extra copies. Reserve slots for demand rather than spending all eight on hints; measure whether bytes or queue credits exhaust first.
- Use separate completion for OS read, any conversion and device upload. If the device stalls, I/O workers must stop taking buffers rather than allocate unbounded replacements. If I/O stalls, exact dispatch must not spin unboundedly in a persistent kernel waiting for an unscheduled producer.
- Where CPU executes an exact miss, verify its activation crossing and output rounding against the GPU backend before mixing partials. Prefer a smaller supported cutoff until the measured makespan for a CPU/GPU split beats both pure choices.
- Sweep hit rates, startup delay and link utilization while keeping the route trace fixed. Include a saturated UMA run; enabling parallel CPU misses should be rejected if it lengthens exposed device waits even when CPU computation looks faster.
- Time disk stages with cold OS cache (or uncached reads) and hot data separately. Log signed deadline slack in time units so a forecast counted as “hit” but arriving after demand is visible in the report.

### D. Source receipts to keep separate

| Anchor | Report as |
|---|---|
| MLX `#4508/#4554` | NVFP4 (NVIDIA 4-bit floating-point) quantized prefill fixture, 8.25–11.09×. |
| MLX `#4853` | 64-column narrow expert kernel fixture, 2.3–3.8×. |
| llama.cpp `#26779/#31898` | Gate+Up+Shared+SwiGLU fusion, +10–12.4% at `B=2..8` in the cited fixtures. |
| llama.cpp `#31233/#33963` | Combined recency/frequency cache and graph-native pinned-host loads; do not substitute hit rate for decode rate. |
| TensorFold `#5471`, `#3667`, `#1462` | Multi-row router, SSD expert FSR and separately SSD PLE; do not sum gains measured in separate fixtures. |
| Strata `#6791` | Online residency adaptation, not a universal tile kernel speedup. |
| uzu `#1292/#1350/#1358` | Persistent `MoeMega` reported +8–15% end-to-end decode in its supported small-batch path. |
