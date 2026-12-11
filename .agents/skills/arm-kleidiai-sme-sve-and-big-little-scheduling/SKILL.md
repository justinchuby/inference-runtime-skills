---
name: arm-kleidiai-sme-sve-and-big-little-scheduling
description: Maximize ARM64/x86 CPU LLM inference via smidr_el1 physical SME SMCU thread capping, KleidiAI 8da4w + SpinQuant rational 408/577 FHT, SVE bit-split Q5_K, B>=32 gated L2-tiled GEMM, Highway SIMD Top-K, and big/prime core thread pinning.
surprise_score: 8.1
surprise_tier: 3
effectiveness_score: 7.9
effectiveness_tier: 3
---

# Arm CPU quantized kernels, matrix extensions, and core placement

## When to Use

### Mental Model (First Principles)

Generating one token usually means reading a large set of weights to multiply it by one input row.
Reading those same weights for many prompt rows at once makes better use of the processor's math hardware.
On some chips, several processor cores share one matrix unit, so adding threads can make that part slower.
When a team waits together at the end of each operation, the slowest core sets the pace.
Choose the layout, instructions, and worker team for the operation actually running, then check that the model still gives the right answers.

Use for Arm64 (64-bit Arm) CPU inference or host work around an accelerator. Profile Armv8.2–v9.2 class targets such as Snapdragon Oryon, Apple M1–M5/A17–A19, AWS Graviton and Dimensity `big.LITTLE` (fast and efficiency cores). These are families, not feature flags. Watch for slow single-row decode, expensive packing at small row counts, unsupported instructions, and fast cores stuck at a thread barrier.

KleidiAI supplies small, hardware-specific matrix multiplication kernels. NEON (Arm Advanced SIMD, single instruction, multiple data) works on 128-bit vectors; SVE (Scalable Vector Extension) and SVE2 add variable-length vectors; SME (Scalable Matrix Extension) and SME2 add streaming mode and matrix accumulators. Check hardware **and operating-system** support on the workers that will execute each instruction.

Use the [ISA and scheduling cookbook](references/arm-isa-kleidiai-and-core-pinning.md), [matrix regime skill](../../../skills/common/m-regime-matmul-and-quant-ladders/SKILL.md), or [x86 CPU skill](../../../skills/platforms/x86-cpu/x86-avx512-amx-numa-and-hybrid-moe/SKILL.md) for a different instruction set.

## Quantitative Crossovers & Equations

| Decision | Calculate and measure |
| --- | --- |
| Pick a matrix regime | `A[M,K] × W[K,N] → Y[M,N]`; `M` counts input rows, `K` reduction elements and `N` output columns. Use a direct GEMV (matrix-vector multiply) at `M=1`, test small GEMM (matrix-matrix multiply) for `M>1`, and try packed 256×256 level-2 cache panels around `M=32–64` for complex K/IQ formats (`#27851`). If panel setup is `40 µs` and saves `1.25 µs/row`, break-even is 32 rows, not a universal cutoff. |
| Price the weight stream | `step_ms ≥ 1000 × weight_bytes / effective_bytes_per_second` when weights must come from memory. A 440 MB (million byte) stream at 22 GB/s takes at least 20 ms/step. Verify packed residency, not the precision printed on the model file. |
| Size the SME team | `SME_workers ≤ min(eligible_workers, physical_SMCUs)` where SMCU is a Streaming Mode Compute Unit. With 8 threads and 2 SMCUs, `8 >= 4*2` flags high contention: use at most 2 streaming workers; retain all 8 eligible workers for non-SME work. The `threads >= 4*SMCUs`/roughly 3× contention warning is a reported tuning trigger, not the dispatch code or a universal speedup. |
| Normalize integer rotations | Fast Hadamard transform (FHT) has `l = log2(N_h)` sum/difference stages on `N_h` elements. Normalize its signed 32-bit output `x` using `x >> (l/2)` for even `l`; for odd `l`, `((x*408)/577) >> (l/2)` (integer division and shift). At `N_h=128`, `x=1131` maps to `99`; widen before multiplying unless bounds prove 32-bit safety, and preserve signed rounding. |

## Step-by-Step Optimization Recipe

1. **Build two worker budgets.** Intersect the process's allowed CPU set with verified prime/big cores, excluding Cortex-A510/A520 from synchronous GEMV barriers. Use OS-visible per-core capacity/topology, not fixed core IDs; test a small single-worker fallback when affinity is restricted. Linux `smidr_el1` (SME identification register) sysfs data distinguishes shared and private matrix units; count physical SMCUs in the eligible set. On Darwin, validate per-performance-level `cpusperl2` (cores per level-2 cache) clustering on the actual model; this is a topology proxy. Cap only SME workers, and let non-SME kernels use the ordinary eligible pool. Unknown SMCU count → use a conservative measured team or fall back. Never trust a feature banner to prove a kernel ran.
2. **Dispatch by instructions and layout.** Feature-gate `sdot` (signed 8-bit dot products into 32-bit lanes), `i8mm` (8-bit integer matrix multiply, `smmla` via `vmmlaq_s32`), SVE/SVE2, and SME/SME2 `FMOPA`/`SMOPA` (floating/signed integer outer-product accumulate into a matrix tile). Key repacking on kernel family, blocking and vector length (VL). Probe the executing worker's VL in bytes and test change across migration/context switches; on affected Android kernels route to NEON (as LiteRT-LM's Highway patch does). Do not infer SVE I8MM from NEON I8MM. SME streaming VL can differ from ordinary SVE VL.
3. **Pack the model once; pack each activation row as needed.** `8da4w` means dynamic per-token INT8 (8-bit integer) activation and 4-bit weight; the evidenced export uses symmetric group-32 weights. Pack to the selected KleidiAI ABI (application binary interface: layout, strides and element types); per-channel and groupwise weights are not interchangeable. SpinQuant folds learned orthogonal Cayley rotations `R1/R2` into weights offline and applies online `R3/R4` FHT where exported. Perform the rational normalization **before** dynamic activation quantization; folding the missing factor into the quantizer causes clipping. Direct layout reuse is kernel-specific: ExecuTorch's brain floating point 16-bit (BF16) SME2 path uses an existing left-hand-side (LHS) x16 packer and a right-hand-side (RHS) x16 packer at `base + 2*nr` bytes after zeroing `4*nr` bias bytes (`nr` output columns per tile).
4. **Remove low-bit work from the inner loop.** For IQ4_NL (nonlinear four-bit lookup codes), use `vqtbl1q_s8` (16-byte NEON register lookup) on low/high nibbles, then `vdotq_s32` for dot accumulation. For Q5_K (five-bit ggml block quantization), keep the low-nibble dot and high-bit plane dot separate on supported SVE (`c053e54d6`), preserving the signed correction and scales. Precompute activation block sums for affine weight offsets. For a short-row affine path, test pre-dividing INT8 codes by power-of-two `C` and restoring `C*s` in the 32-bit floating (FP32) epilogue (`s` = activation scale). Example `q=64, C=8, s=0.02` → pack `8`, rescale by `0.16` → `1.28`. `M=1..15`, **+26.3–31.6%** is ExecuTorch `#26183` on M2 Ultra **GPU**, not a CPU gain.
5. **Specialize boundary work only when attested.** LiteRT-LM `fd79fb15` gates handwritten NEON on model metadata. `HWKVCacheUpdate` stores attention key/value (KV) ring spans with `vst1q` (128-bit vector store) or two contiguous copies; a ring export requires a validated updater. Commit only valid rows. With a PLE (per-layer embedding) window of `W` tokens, gather `[t-W+1..t]` in INT4, `wi8` (8-bit weight) or INT16 layouts (`647215ff`); buffer only the window and handle sentinel IDs before table indexing. Example `t=1000, W=128` → rows for token positions `873..1000`.
6. **Treat readout and waits as kernels.** In multi-token prediction (MTP), load a dynamic INT8 drafter and call only the chosen output head; FP16 (16-bit floating) can silently expand to FP32, adding the 440 MB/step stream (`c31744fe`). For Top-K (keep the `k` largest logits, or token scores), use Highway SIMD to skip four vectors if none beats the min-heap root. `k=1` just needs argmax; validate ties, non-finites and scalar tails. For iOS GPU completion, `LDAXR` (acquire exclusive load) + `WFE` (wait for event) pairs with a callback's release store + `SEV` (send event). Clear the reservation with `CLREX`; provide a bounded or blocking fallback under delay and never use naked polling.

Tune prefill and decode teams separately. A wider team can help a dense prompt, but decode may already saturate memory bandwidth with only a few workers.

### Naive (Slow/Broken) vs. Optimized (Fast/Safe)

```text
# Naive: every core uses the advertised "best" ISA for every row.
team = pool(all_logical_cpus)
for op in step: team.run(pack_panel_each_call(op), sme2_matmul); team.barrier()
```

```text
# Optimized: feature, topology, layout and row count are independent checks.
big = allowed_cpus & verified_prime_big_cpus
isa = detect_and_validate_on_workers(big)
kernel = choose(isa, op.quant_format, op.M, actual_vl, cold_served_cost)
weights = packed_bank.get_or_pack_once(op.weights, kernel.layout_key)
team = tune(big, op.phase, max_workers=kernel.is_sme ? physical_smcus(big) : len(big))
if kernel.is_sme and not team.is_valid: use_validated_vector_kernel()
else: run_disjoint_tiles(team, kernel, weights, pack_rows_if_needed(op.input))
```

## Cross-Engine Evidence

| Evidence | What was measured or verified |
| --- | --- |
| ExecuTorch `dd34e8da`, Snapdragon 8 Gen 3 | SpinQuant/KleidiAI **2.6× decode**; Llama 3.2 1B **4.3× prefill**, 3B **−49.8% RSS** (resident set size), compared with BF16. These maxima are from different model sizes. |
| llama.cpp `kleidiai.cpp` at `dfeea5200`; `#30808`; issue `#26547` | That source revision contains `smidr_el1` topology dispatch; `#30808` itself adds SVE256 Q8_0 kernels, not the original SME cap. Check actual kernel selection: oversubscription may switch decode to NEON entirely instead of running capped SME. |
| llama.cpp `#31736` and `#27851` | Q5_K bit-split **1.7–1.8× single-thread / 1.5–1.6× multithread** generation on Graviton3; L2 panel benefit measured at large batches, not `M=1` (`256×256` is a tested tile). |
| LiteRT-LM `c31744fe`, `4dcc05f8`, `39889f6f` | INT8 MTP **2.7–3×**, **190→71 ms/frame** and **−415 MB peak RSS**; Top-K `k=40` **0.177→0.037 ms (4.8×)** at `256K` vocabulary; event wait avoids reported **15–25%** iPhone 15 Pro decode penalty. |
| TensorFold `#4266`, Qualcomm Arm CPU | Exact Ling-3.0-tiny decode **5.08→0.73 tokens/s**, four vs. eight spinning workers on the same four fast cores; not a digital signal processor result. |
| Magnitude `cpu/attention_decode.rs` | Code: last-arrival worker merges softmax partitions per `(row, kv_head)` and quantizes the output while hot in level-1 cache; port only with publication ordering and a complete merge. |

## Anti-Patterns & Reverted Traps

- **Counting logical cores as SME units or tuning only total threads.** Sharing one matrix pipe and spinning across a slow core are separate bottlenecks. Measure active SME workers, ordinary workers, migration, barrier tails and clocks.
- **Using architecture strings or compiler support as runtime SVE evidence.** Heterogeneous Android kernels can report SVE but corrupt vector length on a context switch. Gate features, actual VL and ABI separately; keep a baseline NEON path.
- **Using a generic low-bit layout or eager panel unpack at `M=1`.** Incompatible nibble order, bias prefixes or group scales corrupt the answer. Repeated `vld4q` four-register deinterleaving also regressed Arm on the measured path (`0bf7cf1b2`); benchmark simpler loads and rearrangement.
- **Taking GPU evidence as a CPU speedup or ignoring precision promotion.** Keep a higher-precision fallback for cancellation and overflow. Verify FP16/INT8 is resident storage, not only an export datatype.
- **Skipping model metadata or using a raw byte reset for quantized KV.** Layout/zero-point conventions and wrap behavior are model-specific. Keep windowed PLE/RoPE (rotary position embedding) positions consistent on prefill and verify.

## Verification Contract

1. Sweep rows `1,2,4,15,16,31,32,64,128` and relevant thread counts on cold-served and warm requests. Compare target-scale models and rotate large weight replicas to defeat the last-level cache; use A/B/B/A interleaved runs at comparable temperature. Record tokens/s, TTFT (time to first token), p99 (99th percentile) barrier wait in ms, clock and power.
2. Compare each format and kernel against forced-token fake-quant (emulated quantization) tensors for four layers; check bit parity for layout-only changes and both cosine similarity and output norm for arithmetic changes. Test signed minima, zero rows, ragged tiles, saturation and cancellation. Plant bad scale, bad tail and incorrect accumulation controls and require rejection.
3. Log per-worker core, effective mask, active kernel, actual vector length, SME cap and fallback reasons. Verify `4*SMCUs` stress and the unchanged non-SME pool, SVE save/restore after scheduling, and pinned vs all-core performance under contention. Audit no hidden FP32 weight bank and no hot-path allocation.
4. Exercise ring wraps, speculative rejection and masked PLE sentinels. For Top-K, compare stable token IDs and scores against a scalar oracle. For event wait, test completion before/after wait, unrelated wakes, timeout/failure/cancellation, and flag lifetime; confirm no missed wake and measure sustained power as well as latency.
