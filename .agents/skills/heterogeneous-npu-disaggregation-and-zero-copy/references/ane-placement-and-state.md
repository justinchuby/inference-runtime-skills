# Deciding which work belongs on the Apple Neural Engine

Use this procedure when a projection compiles but the model slows down, a long prompt causes a memory jump, or a short input silently changes devices.
Make one decision per phase and graph boundary.
Record the chip, OS, compiler, runtime, weight format, power mode and input distribution.
Separate observations about Core ML, Core AI and experimental direct ANE bindings.
An optimization seen through one interface needs a fresh capability check through another.

## 1. Establish where the work ran

Start with three builds from identical weights and inputs.

| Build | What it controls |
| --- | --- |
| CPU reference | Correctness and host cost |
| Best available CPU/GPU path without ANE | Actual alternative at the target batch size |
| Same request with ANE allowed | Change in placement, transfers and wall time |

Capture a per-operation plan where available and correlate it with a runtime trace for the same request.
Keep the requested compute units, planned placement and observed execution in separate fields.
Mark missing execution evidence as unknown.
A system-wide power rise can come from another process.
A quiet CPU can mean either accelerator is doing the work.
Repeat with a deliberate fallback and check that the instrumentation distinguishes the two paths.

If a subgraph works in isolation, bisect by exporting increasingly long prefixes.
Preserve dimensions, input values and output precision at each cut.
Re-export the complete graph after finding a suspect boundary.
A new output may change fusion or introduce a transfer.
Treat a prefix result as a diagnostic and rerun the deployed graph.

For a proposed rewrite of a broadcast add, enumerate the aligned operand axes.
Check scalar, channel-only, singleton spatial and unequal-rank inputs against the original operation.
Use asymmetric values so swapping two equally sized axes changes the result.
Reject the rewrite if the replacement cannot express any admitted broadcast.
Retest placement and outputs on each supported OS.

Historical examples include [prefix placement](https://github.com/hollance/neural-engine/commit/acaa1eb54ff8487c5790790a7457dcbd9e2f6e69), [broadcast replacement](https://github.com/hollance/neural-engine/commit/06a7632ebb14a0e4d62ac0f63c054d80577817bf), [profiling](https://github.com/hollance/neural-engine/commit/bb1fd305b85b0b881a6cbb7348bdb51e5c843f3b) and [power observation](https://github.com/hollance/neural-engine/commit/784ef3037789badc0ab87e3d78e91b446b2c27e7).
The [upsampling](https://github.com/hollance/neural-engine/commit/1f428e6a437e489887b49ce3cc5e4ee06b17eb9c) and [deconvolution](https://github.com/hollance/neural-engine/commit/111047a4ceb8b28924457a5744a4cc9e76c276ac) corrections illustrate why an old operator list should expire.

Sweep nearby widths even if every entry stays on the accelerator.
A [fixed-shape prefill sweep](https://github.com/Anemll/anemll-forge/commit/171157edc9af1b72e769efae4087a9efaccf7efc) reports 4,148 rows/s at 480 rows and 3,663 at 512 on M5 Max.
The query extent also changed, so isolate that dimension before blaming a specific hardware limit.
The earlier [mask rewrite](https://github.com/Anemll/anemll-forge/commit/75fe507548810650ddbe5146a40b77259f88259b) removed an explicit tile by broadcasting.
Check per-row causal visibility before using the same rewrite.

## 2. Price a projection at its real boundary

Let M count useful independent rows ready at submission.
Use M=1 for a single stream waiting for its next sampled token.
For verification, count every evaluated row and separately count the committed tokens.
A padded tensor of width 64 carrying one token still has M=1.
Never feed future autoregressive tokens merely to fill the tile.

Hold K and N fixed for each projection and sweep M over the production shapes.
Include square, expanding and contracting projections.
Compare three weight paths.

| Path | One-time cost | Repeated cost to track |
| --- | --- | --- |
| Dynamic weights | Allocate staging buffers | Transpose, cast, lock, pack and publish weights |
| Pre-staged buffers | Populate each resident buffer | Select the correct layer, synchronize and read activations |
| Constants in compiled graph | Compile and load each specialization | Bind inputs, execute and make outputs visible |

Compare equivalent 1×1 convolution and matrix multiplication lowerings only after checking bias, axis order, group count and precision.
Use a non-square fixture with a different sentinel in every row and column.
Record compilation, successful execution, numerical parity and speed as four separate outcomes.
Run a second input through the same executable to expose cached-output mistakes.

Measure from producer completion to the dependent consumer seeing a usable result.
Include activation packing, queue delay, dispatch, completion, layout repair and readback when required.
Keep overlapping intervals on a timeline and count the wall interval once.
Use batched matrix multiplication on the control device when M rows are available together.
Also report repeated vector calls if that is the shipping implementation.

For a fixed route with additional cold cost C and warm savings S per invocation, the first profitable integer count is floor(C/S)+1 for C ≥ 0 and S > 0.
If S ≤ 0, warming the cache cannot pay for a positive C.
For example, 120 ms of compilation and 0.4 ms saved per call need 301 calls to win.
If only one quarter of requests use that shape once, budget roughly 1,204 requests before eviction.
For mixed shapes sum savings by actual invocation count and subtract all reloads.

[Dynamic staging](https://github.com/ncdrone/rustane/commit/ff7408f9c1f0091f52ddf325521cb844a612b751) exposed weight traffic in a single-row decode path.
[Pre-staging](https://github.com/ncdrone/rustane/commit/e2313acb68d28cba61b0084471d61bd73972da6e) moves that cost into memory and initialization.
[Asymmetric builds](https://github.com/ncdrone/rustane/commit/5263a97e1beaa4018c375d351ad745b76165fa41) led to a [constant matmul probe](https://github.com/ncdrone/rustane/commit/7192ec7f417aa34bd5273694bee8de1500165d35).
The [single-row diagnostic](https://github.com/ncdrone/rustane/commit/55c3ae1cc847d81617cfa82c458182993e684d30) reports one shared gate winning while aggregate tested projections lose.
The [batch sweep](https://github.com/ncdrone/rustane/commit/a00de373abcf6a912aebc8a511a7dc83ae81f95c) times repeated CPU vector calls against an ANE batch without consuming its output.
Use it to choose experiments and remeasure before setting any threshold.

## 3. Bound attention by the actual visible keys

Separate the query count, physical cache capacity and key extent touched by the graph.
Inventory the compiled entry points in every layer group for each required mode.
Take the intersection across groups before scheduling a narrower variant.
Check the actual mask layout and binding strides within each group.
A logical slice can still cause a full-width copy in the backend.

For contiguous, zero-based absolute indexing, let p be the first write and q the number of distinct consecutive slots needed.
A width w covers those writes if p+q ≤ w.
Also prove every visible historical key is in range.
For a tree, ring or remapped cache, derive the read and write sets from its actual mapping.
A count of accepted draft tokens cannot establish the storage used during verification.

```text
required = union(visible_key_slots, physical_write_slots)
eligible = intersection(available_widths(group, mode) for group in groups)
for width in sorted(eligible):
    if all(0 <= slot < width for slot in required):
        if bindings_and_masks_match(width) and fits_budget(width):
            return width
return validated_general_path_or_explicit_error()
```

At width 1024 with eight contiguous writes, 1016 fits and 1017 needs another entry.
Test the two cases plus an input with a masked hole below the end.
Remove one function from one group and ensure selection declines that width before the first write.
Poison unused slots and compare against a full-width masked run from an independent state snapshot.
Compare logits, selected tokens, updated bytes and the first continuation after rollback.
Exercise all rejected, partially accepted and fully accepted drafts.
A shadow run on already modified state invalidates the comparison.

The [sliced verifier](https://github.com/Anemll/anemll-forge/commit/91fafa26f597040bc2fba4550870155e668eca29) reuses larger-entry state with smaller masks.
A [follow-up](https://github.com/Anemll/anemll-forge/commit/03d234adaa30f23fde1986ac94dd6585711bc96c) accounts for native widths, context caps and missing compiled variants.
Treat the narrower entry as optional even when the artifact name advertises it.

## 4. Account for owners at every transition

Record the executable identity alongside the live state and scratch allocations.
Run small → medium → large → small twice, then repeat with a snapshot held.
After each transition, wait for outstanding readers and sample retained bytes.
Look for old executable objects holding the last invocation's buffers.
Dropping a host cache variable alone may leave those allocations alive.
Release obsolete bindings only after completion and after preserving every live state version.
Check whether reloading before destruction returns the same retained object.
Measure both the recovered footprint and the first call on re-entry.

Keep the producing stride and layout with every deferred state update.
A [scheduler fix](https://github.com/Anemll/anemll-forge/commit/fcd9d6a502e0b5c341162c1ca47a3d0d6d671fbf) drains a 16-row update before entering an eight-row batch.
Test solo → batch → solo with a pending update and compare the recurrent state after each transition.
Retain several distinct executables simultaneously when testing resource limits.
A [compile stress loop](https://github.com/ncdrone/rustane/commit/3389db91d8a8a7623360daa6b22960932d5b4a28) that drops each executable cannot establish the live capacity.

Warm artifacts from the same loader identity as the serving process.
Record package digest, specialization, precision, compilation mode and runtime version.
Test a different launcher, a missing variant and an incompatible artifact.
On a confirmed load failure, invalidate only the affected owned entry and bound retries.
Preserve cancellation and report repeated failures with the package and selected shape.

See [retained function buffers](https://github.com/Anemll/anemll-forge/commit/b30a33490fd795cdd437e951064fb01fa73fc699), [loader identity and recovery](https://github.com/Anemll/anemll-forge/commit/00dc30d149e3ae7a99b8f3f681214fc49ecaece6) and [compiler process selection](https://github.com/Anemll/anemll-forge/commit/46241d972aaaa907e5474138bac6a51599ae89e5).
These observations concern particular Core AI builds.

## 5. Make the deployment decision

Alternate control and candidate in both orders under the same power and thermal conditions.
Report cold startup, prompt tokens per second, first-token latency and steady inter-token latency separately.
Include useful committed tokens per second, memory high-water mark and energy per committed token when available.
Verify that the intended path ran in the timed build with diagnostic synchronization disabled.
Log numerical tolerances and the first divergent row before looking at speed.
Keep a faster isolated projection experimental if full requests regress or the memory budget fails.
Recheck the decision after an OS upgrade, weight repack or change in prompt distribution.
