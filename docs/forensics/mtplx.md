# MTPLX forensic audit

**Source snapshot:** [3657ab9c106bcea5ec00a9b6b76f9f363c34407b](https://github.com/youssofal/MTPLX/tree/3657ab9c106bcea5ec00a9b6b76f9f363c34407b), the MTPLX 3.0.1 release commit dated 2026-12-11. The README labels the performance results below MTPLX 3.0.0. This is a source audit. No full-model or device benchmark was reproduced.

## Transfer first

| Priority | Mechanism | Engineering decision |
|---|---|---|
| 1 | Transactional native speculative round | Record the draft, verify, decision and commit boundary once the standalone paths pass parity. Return a compact receipt with an explicit row path, pending token, RNG advancement and committed state epoch. |
| 2 | Small-width verifier with row-stability proof | Tune short verify batches using the exact single-row lane ownership and reduction order as the strict reference. Record which shapes and drivers pass. |
| 3 | Conditional survival × measured round cost | Choose depth once per round, learn only tested positions, separate context and cost classes, and periodically re-probe widths. |
| 4 | Activation-side affine correction reuse | For small affine-4 verify batches, evaluate precomputing activation sums once per quant group. Measure the added launch and scratch across the whole round. |

## Round ABI and ownership

MTPLX's typed ABI separates profile, slot inputs, buffer extents, dispatch flights, exact decision and publication. The decision carries ordered row indices and per-state publication epochs. It tracks consumed inputs, emitted tokens, RNG advances, and the token pending the next forward independently. These distinctions matter in tree verification, where a winning branch can be physically noncontiguous, and in chain verification, where a sampled correction may be emitted without being evaluated yet.

The whole-round prototype is opt-in and fixed-width in the inspected Python entry. It batches draft, verify, decision and commit into a replayable command buffer for admitted rounds. Broader V3 capabilities are represented by a separate coordinator. Do not infer their realized request coverage from the ABI. The tracker labels native and fallback rounds and records decline reasons.

The recurrent commit selects the final captured state if every row survives. A shorter prefix uses tape replay from the input recurrent state and the accepted convolution tail. The replay's first-use proof compares against stock commit at every admitted keep count. KV writes use explicit windows, which makes it possible to restore the cursor without copying historical KV when no old committed row was overwritten.

In the sampled whole-round prototype, a device FP32 prediction is confirmed against the host's FP64 sampling law. A disagreement is undone and rerun with the same uniforms; only draws actually consumed by the accepted path advance the RNG. This has a host seam and should not be used as evidence that sampled rounds are always host-free.

Sources: [round program and confirmation](https://github.com/youssofal/MTPLX/blob/3657ab9c106bcea5ec00a9b6b76f9f363c34407b/mtplx/round_program.py#L1), [publication ABI](https://github.com/youssofal/MTPLX/blob/3657ab9c106bcea5ec00a9b6b76f9f363c34407b/mtplx/engine/contracts.py#L1119), [round coverage accounting](https://github.com/youssofal/MTPLX/blob/3657ab9c106bcea5ec00a9b6b76f9f363c34407b/mtplx/engine/round_coverage.md), [targeted tests](https://github.com/youssofal/MTPLX/blob/3657ab9c106bcea5ec00a9b6b76f9f363c34407b/tests/test_v3_tree_verify_and_round_program_cpu.py).

## Row stability and affine-4 verification

A fused verify kernel must be judged against the plain decoder's reduction, especially when near ties or a sampler cutoff turn small logit differences into token changes. The row-stable quantized kernel compares batched results with row-by-row execution; its fallback preserves the row-level contract. Keep the proof keyed to code, device, layout and relevant shapes.

The cross-row prototype hoists the activation-only sum used for affine bias correction out of each output tile. The inline and table paths deliberately use the same reduction order. Their parity is separate from parity against stock MLX, whose reduction may differ. This experimental route is explicitly gated and the source limits geometry and dtypes. Decide whether to adopt it by comparing warmed whole-round results and the effect on verifier dispatch, not by copying a width threshold.

Sources: [row-stable verification](https://github.com/youssofal/MTPLX/blob/3657ab9c106bcea5ec00a9b6b76f9f363c34407b/mtplx/row_stable_verify.py#L446), [cross-row affine-4 implementation](https://github.com/youssofal/MTPLX/blob/3657ab9c106bcea5ec00a9b6b76f9f363c34407b/mtplx/verify_crossrow.py#L48), [cross-row tests](https://github.com/youssofal/MTPLX/blob/3657ab9c106bcea5ec00a9b6b76f9f363c34407b/tests/test_verify_crossrow.py).

## Adaptive depth

The opt-in controller scores a candidate depth by expected commits per measured round cost. An acceptance observation updates only rows reached up to the first rejection. Context buckets keep short and long attention costs separate. Cold compile outliers are reconfirmed; stale widths are occasionally tested; a faster phase tracker can react before the main estimator settles. A warmed process seed shares training statistics, not request state. The literal defaults are tuned choices, not portable requirements.

Lookup-copy is another proposal lane to price. The controller compares observed throughput and backs off after misses. Select the lane before sampling, represent a deterministic copy as a point-mass proposal, and apply ordinary exact target correction. The synthetic controller tests establish behavior on constructed traces. They do not demonstrate a production speedup.

Sources: [conditional update and cost recording](https://github.com/youssofal/MTPLX/blob/3657ab9c106bcea5ec00a9b6b76f9f363c34407b/mtplx/adaptive_ev_depth.py#L1526), [next-round selection](https://github.com/youssofal/MTPLX/blob/3657ab9c106bcea5ec00a9b6b76f9f363c34407b/mtplx/adaptive_ev_depth.py#L1670), [simulated and law checks](https://github.com/youssofal/MTPLX/blob/3657ab9c106bcea5ec00a9b6b76f9f363c34407b/tests/test_adaptive_ev_depth.py).

## Benchmark receipt and provenance

The project README reports up to 274 tok/s in its lossless setting, 235 tok/s across a 34K-token answer, up to 300 tok/s in opt-in S-Mode, and up to 10,000 tok/s prefill on physical M5 Ultra for its Qwen4 Bare Speed pack in MTPLX 3.0.0. The pack is a Hadamard-rotated 4-bit checkpoint with BF16 stream and uses DFlash2 speculation in the documented default. Sampling settings are temperature 1.0, top-p 0.95 and top-k 20. These figures are upstream results with a specific pack and runner. They do not establish naked autoregressive throughput, VM expectations or a single technique's contribution. The project's lossless mode describes its verifier relative to the chosen target execution. That label does not establish numerical equivalence to original full-precision weights.

The project uses Apache 2.0 with a NOTICE that identifies components carrying upstream attribution. This audit summarizes mechanisms. Evaluate attribution and per-file notices separately if porting implementation.

Sources: [model, mode and benchmark claims](https://github.com/youssofal/MTPLX/blob/3657ab9c106bcea5ec00a9b6b76f9f363c34407b/README.md#L15), [pack and drafter](https://github.com/youssofal/MTPLX/blob/3657ab9c106bcea5ec00a9b6b76f9f363c34407b/README.md#L186), [license](https://github.com/youssofal/MTPLX/blob/3657ab9c106bcea5ec00a9b6b76f9f363c34407b/LICENSE), [NOTICE](https://github.com/youssofal/MTPLX/blob/3657ab9c106bcea5ec00a9b6b76f9f363c34407b/NOTICE).

[Commit-by-commit history and coverage](mtplx-commit-history.md) tracks superseded paths, negative results, and published ancestry.
