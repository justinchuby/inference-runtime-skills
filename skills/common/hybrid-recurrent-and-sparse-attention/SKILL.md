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
### Mental Model (First Principles)
An attention layer keeps past key and value rows, so dropping the last few rows can undo a speculative append.
A recurrent layer instead overwrites a fixed summary of the past; moving a cursor cannot recover the previous summary.
Copying that summary for every possible future spends memory and bandwidth on branches that will almost all be thrown away.
Read one stable summary during verification, then advance it only along the chosen path; use separate rules for sliding-window overwrites and sparse attention.
In a profiler, look for branch-sized state copies, strided loads, register spills, or an indexer that scans more bytes than the attention operation it was meant to help.

- Use for hybrid models with Gated DeltaNet (GDN), Kimi Delta Attention (KDA), Mamba2 state-space layers, and short depthwise convolution (ShortConv), or for Multi-Head Latent Attention (MLA), Dynamic Sparse Attention (DSA), Qwen Sparse Attention (QSA), and Skip-Softmax.
- Inspect when recycled device buffers produce not-a-number (NaN) values, long-context retrieval drops, or one-row decode disagrees with batched verification.
- The [implementation matrix](references/hybrid-state-and-attention-matrix.md) defines ownership, branch-safe kernels, and checkpoint and profiling fixtures; pair it with the [modern attention and sparse indexers guide](../../../docs/checklists/modern-attentions-and-sparse-indexers.md) for `Qwen 4 QSA`/`GDN` (`GR`), `DeepSeek V3.2 DSA` / `V4.1 CSA2`, `Kimi KDA`, `Gemma 4 K==V`, `ERNIE HCA`, and `Inkling 2` checkpoint contracts.

## Quantitative Crossovers & Equations

### State size, indexing, and replay
Store append-only attention key/value (KV) tensors as `[L,H,D]` per tensor: `L` token rows, `H` heads and `D` elements per head. Trim a logical pointer or page length while retaining the visible prefix. Sliding-window attention (SWA) overwrites: reserve `W + F` rows for a window `W` tokens and up to `F` staged rows, or save the overwritten rows.

GDN's fixed state is `[H_v,D_v,D_k]`: `H_v` value heads, `D_v` value channels, `D_k` key channels. KDA uses similar state with channelwise decay; Mamba2 has model-specific state axes, and ShortConv stores only the tap history. All overwrite their state. A 32-bit floating-point (FP32) state with `64×128×128` elements occupies 4 MiB per layer; cloning it for 64 nodes costs 256 MiB per layer. With 30 layers, one base is 120 MiB before convolution or metadata; zero-clone removes branch copies, not per-node scratch.

For one GDN head, call the prior state matrix `S`, decay `g` and update gate `β` (unitless), normalized key `k` (`D_k` elements) and value `v` (`D_v` elements). In one common convention `X = g S`, then `S_next = X + β (v - X k) kᵀ`. Replay the model's actual gate placement, order, and casts. With one channel, `S=2`, `g=.5`, `β=.5`, `k=1`, `v=3` gives `X=1`, `S_next=2`; the result is not a history buffer.

### Chunk inverse, latent absorption, and sparsity
- **Masked chunk solve.** In a chunk of `C` rows, `A` is the strictly lower-triangular, dimensionless key-interaction matrix (zero between siblings), `I` the identity, and `A^C=0`. Thus `(I+A)^−1 = I−A+A²−…+(-A)^(C−1)`. For `C=2` and `A[1,0]=.25`, the inverse has `-.25` there and ones on the diagonal. For `C=32`, the product `(I−A)(I+A²)(I+A⁴)(I+A⁸)(I+A¹⁶)` gives the same inverse; it is an identity, not a literal count of the six multiplies in the specialized MLX kernel.
- **Absorption crossover.** `L_q` is query rows per request. At `L_q=1`, fold the key up-projection into the non-rotary query and the value expansion into the output projection; cache 512 latent and 64 rotary channels per token in the DeepSeek fixture. At two bytes per element that is 1,152 bytes/token/layer. Multi-row absorbed verification can still win with high Grouped-Query Attention (GQA) reuse; benchmark 2–4 rows. For compute-bound prefill or chunked extend, expand per chunk and use fused dense attention when faster; never persist the expanded copies solely for this path.
- **Density and mass gates are different.** Start by testing compact sparse gather when `L_kv` (live KV tokens) is `>2048` and selected blocks are at most a quarter of visible blocks, e.g. 16 of 128. Dense fallback must preserve the checkpoint's sparse semantics (same selected-set mask), or be explicitly qualified as a different model path. For optional Skip-Softmax, let `r=m/s`, where `m` is non-sink exponential weight sum and `s` total sum on the same scale; use the offline starting gate `r<.30`. At runtime also require `2^(a-b) < τ(L_kv)`, where `a` is tile max and `b` running max in base-2 logit units, and `τ` is a dimensionless calibrated threshold. Example: `m=20,s=100` passes offline; `a-b=-8` gives `.003906` and passes a `.005` threshold. Neither gate proves exact softmax or bounds aggregate skipped mass by itself.

## Step-by-Step Optimization Recipe

1. **Give each layer a state contract.** Track per-layer lengths, physical capacity, active banks, and producer completion. Prefix caches may slice pure global KV but must restore recurrent/ShortConv at exact endpoints or replay from an earlier checkpoint. SWA needs still-live window rows. Co-publish target/draft KV, sparse-index sidecars and recurrent state atomically.
2. **Make reduction loads contiguous.** Use `[Pool,HV,V,K]` for GDN (`Pool` physical slots, `HV=H_v`, `V=D_v`, `K=D_k`), with key axis contiguous. Vectorize aligned loads; translate external layouts once. With `HK` query/key heads and `VPK=HV/HK` value heads per key head, `GdnHeadPairing` is Tiled `vh % HK` vs Grouped `vh / VPK` (integer quotient, `vh` value head index). Read the imported layout, not just model name. Round in-round ShortConv taps to the cached brain floating-point 16-bit (BF16) precision before the dot product; `cold == resumed` at that boundary.
3. **Choose a zero-clone verifier.**
   - uzu subtree-masked WY (compact triangular transform) `TreeVerify`: warp 0 uses single instruction, multiple data (SIMD) for the 16×16 inverse; warps 1–16 prefetch state and run matrix multiply-accumulates (MMAs). Three `simd_shuffle` hops handle four-tap convolution.
   - TensorRT-Edge's 919-line `gdnTreeChunkKernels.cu`: 64 ancestor-masked nodes with read-only base, then accepted vector replay. llama.cpp `rs_replay` (`#31669`): one base plus an `n_pend` accepted-step ring, replayed at the next prologue.
   - vLLM `#51674` `fused_gdn_decode_post_conv_mtp` rewinds linear Multi-Token Prediction (MTP) recurrence inside the kernel, not arbitrary trees. Magnitude logs `DeltaTape`/`SsmTape` forward innovations; SGLang `#24954` donates finished slots to the prefix tree without copying.
4. **Zero at the consumer boundary, not by multiplying.** Share one predicate between the projection/normalization producer and all recurrent consumers. `memset(0)` or `fill(0)` actual bytes before any masked kernel reads recycled cross-type buffers or unproduced rows; predicate off persistent writes. Skip clearing pages proven unreachable, not those masked via arithmetic. Snapshot only `cur`, with parity recorded; the `1-cur` bank must be fully written before any read.
5. **Optimize one chunk kernel at a time.** Use `hi=bf16(x)`, `lo=bf16(x−fp32(hi))` for an FP32 operand `x`, accumulating `hi×hi + hi×lo + lo×hi` in FP32 for three-MMAs (llama.cpp `#33868`). In MLX `#5074`, use masked Neumann plus right-to-left decay contraction to shrink live registers. Compare both to serial teacher-forced state; three-MMAs improve precision, not bitwise equivalence by theorem. Profile persistent FlashInfer `qwen_3_5_gdn_block` (“frost”) for launch-bound decode/MTP.
6. **Share sparse work with a valid cache key.** DSA prefix scores can be shared across streams only when query/indexer inputs, positions, visible prefix, and parameters agree or when the shared computation is query-independent. Merge per-lane suffix results; use ballot and population count to compact, then stage selected `[32,576]` latent tiles once per group in on-chip memory. Calibrate mass gates per layer and prefill/decode bin; keep diffuse retrieval layers dense. A learned cross-model cache bridge is separately accuracy-gated, not exact prefix reuse.

### Naive (Slow/Broken) vs. Optimized (Fast/Exact)

```python
# Naive: one full matrix copy per branch; rejected rows and stale NaNs leak.
branch_states = [base.copy() for _ in tree]
inactive_slot *= 0.0
base = branch_states[-1]  # Last packed row is not the winning branch.
```

```python
# Optimized: no branch writes to base; canonical model updates on the winner.
for slot in slots:
    if recycled_across_types(slot) or not active(slot):
        zero_bytes(slot.consumer_storage)  # Ordered after old owner, before use.
outputs, steps = verify_read_only(base, conv_tail, tree.ancestor_bits, tree.rows)
for node in accepted_chain(outputs):       # Parent before child; empty is valid.
    base, conv_tail = canonical_step(base, conv_tail, steps[node])
publish_state_after_commit(base, conv_tail)
```

## Cross-Engine Evidence

| Runtime / evidence | Mechanism and measured fixture (not a guarantee) |
|---|---|
| uzu `#1387–1389`, TensorRT-Edge `bb8a1d18` | uzu avoided up to 41% small matrix-unit inverse penalty. Edge's 6.4× Thor agentic result stacked quantization, prefix headroom and tree verify; not a kernel-only speedup. |
| SGLang `#20283`, `#20627`, `#24954`; vLLM `#35219`, `#51674` | K-minor GDN layout had 16–32× wider contiguous transactions (not 32× throughput); packed decode folds six ops; donated slots and pre-zeroed byte arenas prevent reuse failures. |
| llama.cpp `#31669`, `#31913`, `#33868`; MLX `#5074` | Static replay ring, real zero-fill, split BF16 prefill. MLX GDN `1.99 → 1.32 ms` (1.51×), live intermediate state `64 → 8` floats/thread. |
| mlx-lm `#758`, `#839`, `#2013`, `#2027` | Absorbed MLA 2.57× and −71.3 GB at 16K; shared sparse gather 3.69× at 128K, separate fixture. |
| TensorFold `d3e06e76`, `1ed0204b` | Dead-half elision saved 68 MiB/rank/turn (~22% total cache); 1M-token DSA index reuse `98.47 → 76.56 ms` (~22.2%, also reported −22.7%). |

## Anti-Patterns & Reverted Traps

- **Pointer rewind is not recurrent rollback.** Do not reuse the tentative ShortConv tail on reject or allow tree siblings to share live writes. Never dereference a recurrent state checkpoint at an interior prefix.
- **Zero times NaN is not zero.** `#35219` is recurrent-to-attention stale bits; `#31913` is multiplicative reset; `23aa9e4d` is unsafe padded tree rows; `4d4fd6e5` is an uninitialized rank-zero adapter buffer. Test each hazard instead of assuming clean allocator memory.
- **State shape is not head pairing.** Wrong layout showed cosine similarity `.41 → .008` with finite outputs. RDNA4 BF16 verify matrix arithmetic vs one-row dot order showed one-unit-in-last-place drift and −6.2% code throughput (`57805d5f`).
- **Do not skip all global layers or assume compaction always pays.** Hybrid LongBench lost up to 18.2% with indiscriminate Skip-Softmax. Dense selection can be faster above 25% density; do not silently change a trained sparse attention law.

## Verification Contract

1. Poison free blocks and unproduced scratch (e.g. FP32 quiet-NaN `0x7FC00000` or `0xFF` bytes); exercise mixed dtype reuse, dummy padding, empty slots, disabled adapter and all mask transitions. Assert no non-finite leakage and intact guard bands.
2. Teacher-force every branch depth and compare per-layer outputs plus committed recurrent matrix, tap history, bank parity, and KV metadata to a serial oracle. Require bytes for exact replacements; compare against an explicit numeric tolerance (fixture `max_abs_diff < 1e-5`) for reordered arithmetic and test greedy token hashes separately.
3. Compare cached continuation with cold replay at every fork and ring wrap. Check zero accept, partial accept, full accept, cancellation, finishing with a deferred replay, and near-tied logits for solo vs mixed batches.
4. Gate approximate paths on short and long retrieval (LongBench and RULER), per-layer mass and missed-block metrics, and nonregression in time per token. Save capacity, peak bytes, copy count, spill counters, and stage timings; confirm the chosen fast path really ran.
