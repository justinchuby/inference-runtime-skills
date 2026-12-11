---
name: liveness-safe-graph-fusion-and-arenas
description: Fuse operators without aliasing live buffers; constrain startup memory with stable graphs and planned arenas.
surprise_score: 8.5
surprise_tier: 4
effectiveness_score: 8.4
effectiveness_tier: 4
---

# Liveness-safe fusion and arenas

## When to Use
### Mental Model (First Principles)

A model step is a graph of operations, and each operation reads tensors produced by earlier ones. A view is a different way to index existing bytes, so it remains live until every reader of those bytes has finished. Writing and then rereading a 4 MiB intermediate adds 8 MiB of traffic, at least 10.5 microseconds at 800 GB/s. Fusing operations can remove that traffic, but sharing memory too early can silently overwrite another branch. Look for many small launches, copy traffic, or peak memory far above model size before changing the planner.

Start with the [full fusion and memory playbook](references/fusion-liveness-and-uma-quadrants.md).

## Quantitative Crossovers & Equations

Root mean square normalization (RMSNorm) rescales a row: `y_i = r_i*w_i / sqrt(sum(r_j^2)/H + eps)`.
Here `r` is the sum of input and residual, `w` is learned per-channel scale, `H` is row width in elements, and `eps` avoids division by zero.
Example: for `r=[3,4], w=[1,1], eps=0`, the denominator is `sqrt(12.5)` and the result is about `[0.849,1.131]`.
Avoiding five to seven full tensor transfers saves `(5..7)*M*H*b` bytes, with `M` token rows and `b` bytes per element.
Example: `M=64, H=4096, b=2` saves 2.5–3.5 MiB if those transfers would otherwise go to device memory.

Peak resident set size (RSS) includes resident operating-system pages. For loading weights, aim for `base_resident + final_weights + stream_window + unavoidable_scratch`.
Example: 4 GiB final weights plus an 8 MiB window alone yields about 1.002x weight size; the measured 1.02x family of results is not an allowance for arbitrary allocator or graph scratch.

| Level | Fuse |
|---|---|
| 1 | Residual add, RMSNorm and scale while still emitting the live residual |
| 2 | Level 1 plus FP4/Q8 (four-bit float/eight-bit quantized) companion activations and optional fast Walsh–Hadamard transform (FWHT) |
| 3 | Query/key normalization, scale, rotary positional embedding (RoPE), view, cache scatter and optional eight-bit float (FP8) encoding |
| 4 | Small Sinkhorn `mHC` row/column normalization (`DeepSeek-V4`, `GLM-5.3-Flash`) and 4-stream Gated Residual (`GR`) mixing/readout chains (`Qwen4`, `FlashNext`) |

## Step-by-Step Optimization Recipe

### Naive (Slow/Broken) vs. Optimized (Fast/Exact)

```text
# Naive: specialize the graph by current token rows, then free a view's root.
reserve(fuse_by_live_batch(graph, M))
reclaim(view.base, after_view_creation)

# Optimized: keep topology and byte lifetimes stable.
structure = identify_contiguous_single_consumer_patterns(graph)
for fusion in structure:
    preserve_external_outputs_and_add_alloc_dep(fusion)
arena = reserve_with_fork_join_lifetimes(structure)
for op in original_execution_order:
    choose_compute_kernel(op, M, supported_strides).run(arena)
```

Run batch-independent `STRUCTURAL` matching (`llama.cpp #29986`) before reservation; let runtime `try_fuse` choose a profitable implementation without changing arena addresses.
Require `use_count == 1` (`#34163`) for elided intermediates; add `alloc_dep` edges (`#27301`) for live roots and outstanding reads. Erase views only after recording offset, stride and aliases.
Interleave branch reservations where lifetime proof allows; restore original order for compute-time fusion matching and preserve fences for asynchronous streams.
Preplan metadata, activations and per-operation scratch as three separate arenas.
Stream, repack and evict immutable intervals; deduplicate verified identical submodels by byte length and SHA-256 content digest.
Detach evaluated lazy graph state from its parents; compile by capacity, not by current slice length.

## Cross-Engine Evidence

- llama.cpp #28024/#29393 reports 4.2–4.8% end-to-end residual fusion gains; its audited CPU path covered only 32-bit floating-point (F32) norm-plus-scale, not the full BF16/add chain.
- FlashInfer #2233 (`add_rmsnorm_fp4quant`, 7.6 to 4.4 microseconds, 1.74x), TensorRT-Edge-LLM `rmsnorm_quant`, and TensorFold `8eb95ea2` (8-warp FWHT+norm) drop the dynamic activation-quant crossover to one row.
- FlashInfer #1924 measured 5.7x (0.031 ms) for its QK-Norm/RoPE/KV-cache kernel; llama.cpp #26767/#34163 guards against multiple consumers.
- llama.cpp #26578 addressed 32% of profiled Sinkhorn `mHC` decode operation time; TensorFold `ee13555c` gated wide 4-stream `GR` readout fusion at `M>=768`, measuring −40% at 3,072 rows and a loss at 256.
- ExecuTorch view erasure and three arenas, MLX capacity-keyed plans, and LiteRT-LM staged loading attack different parts of the same memory lifecycle.

## Anti-Patterns & Reverted Traps

- Never infer liveness from creation order: fork/join views and asynchronous readers may extend it.
- Never evict dirty copy-on-write (COW) private metadata pages with `MADV_DONTNEED`; later faults can restore obsolete on-disk tensor shapes.
- Unified memory architecture (UMA) does not mean every runtime should memory-map weights. Coherent Apple, desktop integrated GPU, noncoherent Tegra and mobile accelerator paths need separate policies.
- Never drop fallback weights unless delegation is complete and no loader can still reference them.

## Verification Contract

Prove structural topology and reservations stay stable over changing row counts.
Test single-use/extra-consumer twins, diamonds, noncontiguous views, in-place aliasing and allocation dependencies under poisoned scratch.
Count heap allocations after initialization and sample high-water resident memory per phase.
Verify fusion count and full numerical parity, then independently measure bytes, launches and end-to-end impact.
