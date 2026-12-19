# AMD dispatch decisions in llama.cpp

Nine targeted patches from ggml-org/llama.cpp supplement the ROCm library histories.
Search terms were `RDNA`, `gfx1151`, `Strix Halo` and `Radeon`.
The links pin historical implementations. All timings are upstream reports.
The experiments below test whether the decisions transfer to another runtime.

## Separate legality, policy and observed implementation

A tile can compile for a device and still be illegal for a particular head grouping.
Even a legal tile can lose to a simpler path on another driver.
Log the selected specialization and the exact reason for declining each competing candidate.

| Patch | Evidence from the diff | Regression fixture |
| --- | --- | --- |
| [e38ea719](https://github.com/ggml-org/llama.cpp/commit/e38ea719bd29defbd8e5d11b5e1d799572cea45a) | The 576-wide attention tile path only has certain column variants. The selector rejects GQA ratios indivisible by four for this path. | Sweep ratios 2, 3, 4, 6, 8. Include a different head width as a control. Require either a valid alternative or an explicit unsupported result. |
| [9eb67f8f](https://github.com/ggml-org/llama.cpp/commit/9eb67f8feac7cb6485163827b4295f219862861a) | Sparse mask compaction varies work per thread with query columns and distinguishes aligned and boundary cases. | Compare densified attention at one and multiple query columns with a partially masked last tile. Check that a compacted index cannot expose a hidden key. |
| [70c4e158](https://github.com/ggml-org/llama.cpp/commit/70c4e1582e37e4fd94104eb09301711a0f2675bc) | The Vulkan cooperative integer path checks support, shared memory and quantization format. Some RDNA4 formats retain the float path. | Record arithmetic actually issued for each packing, including the dequantization fallback. |
| [9fb86cce](https://github.com/ggml-org/llama.cpp/commit/9fb86cce2c8904b3f414ea22ceb41afeeaa873ca) | The wave32 conversion using a floating-point bias becomes conditional on RDNA3 and the proprietary AMD driver. RADV takes the alternative. | Hold the GPU and shader inputs fixed across drivers. Independently time both conversion variants and compare scaled output. |

The last change reports 526 → 567 prompt tokens/s at 4096 tokens on a Radeon 890M with RADV and Q4_0.
That comparison is within one driver. It cannot establish a ranking between drivers or predict decode speed.
A tuning key needs the compiler and driver in addition to the instruction set.

## Separate dense width from routed work

| Patch | What the selector actually sees | Test |
| --- | --- | --- |
| [bc81d47a](https://github.com/ggml-org/llama.cpp/commit/bc81d47aba663383dc8827bd3bc8c4a35f735d16) | HIP vector-versus-matrix dispatch on CDNA uses generation and quant family. The Q4_K vector cap is two on CDNA1 and three in the branch tuned for CDNA2. | Exercise rows 1–8 with Q4_K and Q4_0. Recheck the matrix path is eligible after vector rejection. |
| [4dd6dd4b](https://github.com/ggml-org/llama.cpp/commit/4dd6dd4b96f32eb53a91d659bbff8b37bbd282b9) | Selected gfx115x format and width pairs use 64 rows and 128 threads in place of 128 rows and 256 threads. The author attributes the win to fitting a second workgroup in local memory. | Include J=96 as a negative control alongside 64 and 128. Collect LDS, resident groups, spill traffic and complete dispatch time. |
| [fccf7166](https://github.com/ggml-org/llama.cpp/commit/fccf7166fb4c797567cf30d795828106031127b7) | HIP extends the estimated per-expert width rule to RDNA3.5, leaving the dense rule alone. | Hold total assignments fixed and move from balanced to skewed routing. Measure the busiest expert and the total padded rows. |
| [2cdae802](https://github.com/ggml-org/llama.cpp/commit/2cdae802e4b460ba4d38573ab14a418d340ef104) | Vulkan RDNA3 uses four rows in a batched vector path above four columns. Indexed matvec has its own row choice. | Test 4 and 5 columns separately from indexed matvec. Record which family actually executes. |
| [d20426bb](https://github.com/ggml-org/llama.cpp/commit/d20426bbbe32dde9c352e954d305105b0e3dd1f8) | The Vulkan narrow matrix path distinguishes cooperative matrix variants and excludes indexed multiplication. | Cross 4/5, 8/9 and 32/33 columns. Compare against a build or run with the narrow path disabled. |

The gfx1151 tile report separates 100 dense cases (median +2.1%) and five indexed cases (median +8.0%).
Those are operation-level measurements on selected shapes. Keep the unaffected formats in an end-to-end replay.

## A routing counterexample

With 32 tokens, one expert per token and four local experts, both distributions below give an estimated width of eight.
Assume each expert receives an independent set of eight-row tiles and empty experts consume none.

| Assignments | Tiles | Filled slots | Wasted slots |
| --- | ---: | ---: | ---: |
| 8, 8, 8, 8 | 4 | 32/32 | 0 |
| 29, 1, 1, 1 | 7 | 32/56 | 24 |

Run the [expert tile estimator](../../skills/platforms/amd-rocm-hip/rdna-cdna-wmma-and-vgpr-discipline/scripts/expert_tile_fill.py) on the counts after routing and rank exchange.
Replay the exact token-to-expert map for timing, including sorting, gather and output reduction.
Row utilization alone cannot select a winner because weight reuse, tile count and synchronization also change.
