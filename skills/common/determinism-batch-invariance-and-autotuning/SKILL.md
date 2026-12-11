---
name: determinism-batch-invariance-and-autotuning
description: Make reduction order and byte decoding explicit, then tune only on workload-representative cold and warm shapes.
surprise_score: 6.9
surprise_tier: 3
effectiveness_score: 4.3
effectiveness_tier: 1
---

# Deterministic reductions and kernel calibration

## When to Use
### Mental Model (First Principles)

An engine adds many products to form each token score. Sixteen-bit or 32-bit floating point (FP16 or FP32) rounds intermediate results, so regrouping additions when the batch changes can flip a close winning token. When four blocks finish in a different order, atomically adding their floats does not guarantee the same order of rounding. Similarly, a 32 MiB weight tensor that fits in a 64 MiB cache on a test loop can miss on every layer in real serving. Look for changing token hashes, different reduction grids, spill loads, or wins that vanish when the profiler uses cold weights.

Use the [bit-unpack and calibration cookbook](references/determinism-tuning-and-bit-unpack-cookbook.md).

Use a scalar oracle for any new format before touching inline assembly.
Separate dequantization parity from the approximate model-quality contract: a lossy format can still have an exact decoder.
Record compiler and target versions alongside the measured spill and instruction counts.

## Quantitative Crossovers & Equations

Split-K divides the dot-product reduction dimension `K` among blocks. Sum compatible unscaled signed integer partials in `int32` only if all intermediate sums fit.
With signed codes bounded by 127 and `K=4096`, even `4096*127*127=66,064,384` fits below signed 32-bit maximum `2,147,483,647`.
Floating example: in FP32, `(1e8 + 1) - 1e8` yields 0 but `(1e8 - 1e8) + 1` yields 1. Preserve the reduction order and arithmetic variant if tokens must match bitwise.

For cold tuning use `R >= max(4, ceil(2*C/B))`, with `C` last-level cache capacity and `B` bytes per invocation of weights.
Example: `C=64 MiB`, `B=16 MiB`, gives at least eight rotations, not four.
A candidate improving 100 microseconds to 97.5 microseconds wins only 2.5%; require a stable improvement above 3% before replacing the default.

The storage-resolution yardstick perturbs an input up and down one representable step with probability `p=1/24` each.
For equal step `d`, the variance is `2*p*d^2=d^2/12`; the real gate uses measured output root-mean-square (RMS) movement `b`, not raw input variance.
Example: candidate RMS difference `e=0.003` and `b=0.0005` give `r=e/b=6`, under the gate `r<=8`; explicitly handle `b=0`.

## Step-by-Step Optimization Recipe

### Naive (Slow/Broken) vs. Optimized (Fast/Exact)

```text
# Naive: a different split count for another batch; add floats on arrival.
atomic_add_float(output[row], tile_partial)

# Optimized: choose canonical split positions and publish in fixed slots.
partials[epoch, row, split_index] = deterministic_chunk(row, split_index)
if release_acquire_arrival_is_last(epoch, row):
    total = sum_in_index_order_with_declared_rounding(partials[epoch, row])
    publish_output(total)
```

Use exact integer accumulation where scale groups permit it, or use fixed increasing split order for floats.
Use acquire-release device-scope arrival (`atom.add.acq_rel.gpu` on NVIDIA) after all writes; explicitly enforce round-to-nearest-even (RNE) and no accidental fused multiply-add (FMA) contraction when required by the reference.
For Split-KV (split key/value attention), hold `fixed_split_size` and the merge order constant when peers join or leave.
Use canonical prompt/decode row classes for matrix geometry and route expert numerics consistently across residency changes.

For sub-byte dequantization, write a scalar bit oracle, decode into registers with the exact code layout, then confirm instruction selection.
Verify NVFP4 (NVIDIA four-bit floating point) scale restoration by `16384.0h` separately from STQ PAIR1 (paired trellis encoding) subnormal handling by `4096.0h`.
Key tuning receipts by capabilities, driver, device counts and cache pressure, and tune subprocesses on rotating weight sets.
For example, select the vector byte shuffler only after probing its instruction support and measuring the fallback on the same row shape.

## Cross-Engine Evidence

- TensorFold `4df765a` serializes cluster-rank accumulation; its last-arriver mechanism avoids launching a separate reduction without using float arrival order.
- FlashInfer uses fixed KV chunk sizes; Basalt and Magnitude preserve canonical shape classes.
- Magnitude uses `ROTATION_LAYERS=4` and the one-storage-step input perturbation.
- uzu synthesizes trellis weights in registers; TensorFold's TFQ6 projects with byte-parallel hash arithmetic; llama.cpp uses hardware byte and bit shuffles on supported hosts.

## Anti-Patterns & Reverted Traps

- Disable unintended FMA contraction only in the kernel path whose numerical contract requires it, not globally.
- Never assume overflow-free integer associativity when sums cross group scale domains.
- Do not equate BF16 exponent-bit conversion with FP16; `0x4300` encodes 128 in BF16, not in FP16.
- On affected Arm64 CUDA build combinations, changing address-space layout randomization (ASLR) changed register allocation; isolate `setarch -R` as a reproducible build workaround, not a serving default.

## Verification Contract

Compare logits and token hashes across solo, padded batch, prompt chunks, resumed prefix and speculative verification.
Prove no race when two epochs use workspace, and test overflow near true code extremes.
Sweep every legal nibble, signed zero, non-finite duties, odd tails and lane permutations against format-specific byte oracles.
Measure cold and warm calibration repeats and record actual binary spill counts and output-noise yardsticks.
