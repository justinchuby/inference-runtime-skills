# AMD inference dispatch and the lifetime of a tuning decision

## Evidence boundary

The standalone [hipBLASLt retirement](https://github.com/ROCm/hipBLASLt/commit/3a609b06926c8227e753b62087555e1f435bf2d4) points to ROCm/rocm-libraries.
For the GitHub REST commits endpoint, use the following starting SHAs, three pages of 100 entries per row, and the indicated path filter.
This is a targeted investigation. The 900 entries were a subject index searched for routing, tuning, cache and correctness changes.

| History | Starting commit | Path |
| --- | --- | --- |
| ROCm/aiter | [main](https://github.com/ROCm/aiter/commit/1c7856f86c54ffc2eabdd85d08d2db130b524799) | Entire repository |
| ROCm/hipBLASLt | [develop_deprecated](https://github.com/ROCm/hipBLASLt/commit/3a609b06926c8227e753b62087555e1f435bf2d4) | Entire repository |
| ROCm/rocm-libraries | [develop](https://github.com/ROCm/rocm-libraries/commit/e081a989b518faae7dec03e8ad608632876fb5d6) | `projects/hipblaslt` |

Also query the monorepo from the same SHA with path `projects/hipblaslt/library/src/amd_detail/rocblaslt/src/UserDrivenTuningParser.cpp` (11 records).
The sections below examine selected patch hunks from 15 commits including the retirement notice, with source checks on the pinned tips.
No hardware measurements were performed. An upstream branch may contain features absent from a packaged ROCm build.

## Attention has two opportunities to recover parallelism

**First decide whether to split history.** In the [gfx1201 patch](https://github.com/ROCm/aiter/commit/0cc2c381c7861f35285e34aa13e9823ea620937a), the unified attention dispatcher reads the key-length cutoff and program-count divisor from a device configuration.
The regression fixture models 64 compute units, a target of 256 programs and divisor 16.
The following results apply to that fixture after earlier route checks.

| Maximum key length | Number of 2D programs | Route |
| ---: | ---: | --- |
| 2048 | 16 | 2D |
| 2049 | 15 or 16 | 3D split |
| 2049 | 17 | 2D |

The [dispatcher](https://github.com/ROCm/aiter/blob/1c7856f86c54ffc2eabdd85d08d2db130b524799/aiter/ops/triton/attention/unified_attention.py#L754-L784) uses a strict greater-than test for the grid and an inclusive upper bound for key length.
Sliding windows and deterministic execution have additional rules.
Sweep both dimensions independently and measure the reduction and scratch traffic along with the attention kernel.
A one-dimensional context threshold misses the long-context case where enough heads or requests already fill the GPU.

**Then examine the merge.** The [gfx950 MLA patch](https://github.com/ROCm/aiter/commit/5edd1368147915832f4d129dccc166c27f2211c9) partitions the value dimension across blocks and reduces a tile of partial outputs with log-sum-exp weights.
It addresses the underfilled merge left after the history split.
The [production branch](https://github.com/ROCm/aiter/blob/1c7856f86c54ffc2eabdd85d08d2db130b524799/aiter/mla.py#L3277-L3285) checks the architecture, a split-count bound and a sequence-count × head-count limit of 2048.
That number counts workgroups here and keys in the Radeon example above.
The simpler full-width vector candidate in `op_tests/test_mla_stage2_merge.py` lost its advantage at larger split counts under register pressure.
Check mixed empty and nonempty sequences, compare every output row, then measure end-to-end latency with both merge variants.

**Test indexing and scales independently.**

- [Grouped-query indexing](https://github.com/ROCm/aiter/commit/abdabfb0970b760f71f97f33f11657fecb153c9a) fixes `csrc/cpp_itfs/pa/pa.cuh` and related paths. A workgroup starts at its KV head index times the full query group size. Using the per-loop tile width overlaps groups when the group spans multiple iterations. Require at least two KV heads, distinct query data per head, a ratio above 16 and a sentinel for unwritten outputs.
- [FP8 MLA scale regression](https://github.com/ROCm/aiter/commit/8b3b4b624e01e91618f453bb0479b2bb1e6e1ddc) changes a gfx942 binary and the reference in `op_tests/test_mla.py`. Vary query and KV scales independently. Check both the score path and the value amplitude against dequantized inputs. Unit scales hide a missing output rescale. This evidence comes from test changes and binary replacement, without a source-level audit of the binary.

## Select MoE stages as a pair

The [FlyDSL and Opus padding fix](https://github.com/ROCm/aiter/commit/1c7856f86c54ffc2eabdd85d08d2db130b524799) computes how many intermediate columns stage one may omit from the actual stage-two reader in `aiter/moev2/segments/flydsl.py`.
The producer can leave a tail uninitialized while a later layout consumes every column or skips only whole tiles.
For each live row require the consumer's physical read set to be covered by initialized producer output or separately initialized padding.
Nominally zero weights cannot neutralize a NaN in that tail.

Record the resolved tile after overrides, layout, bias and both kernel IDs.
Compare tuned and fallback pairs at widths one below, at and one above each tile boundary.
Poison scratch between calls, swap the second stage and require parity with a dense reference under identical routing.
Use `op_tests/test_moe_2stage.py --padded-stage1` as a regression lead on the tested gfx950 path.
Do not infer Radeon support from this fixture.

## A tuning result needs identity, validity and a search budget

The old [offline parser](https://github.com/ROCm/hipBLASLt/commit/daab9b3c0e0c445bdc425f9e9a7977489e5988b4) extracts a solution index from a benchmark row.
The monorepo series shows how an implementation can evolve that format into managed replay.

| Change | Consequence for a runtime |
| --- | --- |
| [Validate recorded names](https://github.com/ROCm/rocm-libraries/commit/ed988203a8de2375bbafb90eb1e66286023dc49e) | Simulate a library change that reuses the same numeric index for a different kernel. Reject the stale mapping. |
| [Version the store](https://github.com/ROCm/rocm-libraries/commit/faea76a5cdecff611dd052e796fa3c6b92261c5f) | Check schema before interpreting datatype fields. Exercise malformed, future and legacy rows in one file. |
| [Replay managed entries](https://github.com/ROCm/rocm-libraries/commit/115e23c27257d723c832b733998dfdebaf40b2ad) | Verify current solution support and available workspace. Replay the same problem under a smaller allocation limit. |
| [Tune unseen shapes](https://github.com/ROCm/rocm-libraries/commit/4520a58d89b737c919d06efb6fc3b85d25c6d0d3) | Count the blocked first call separately and budget by observed reuse. Cold, rare shapes may never repay the search. |
| [Persist partial results](https://github.com/ROCm/rocm-libraries/commit/54350d2f515c6da9366187950210208bd7a5e49f) | Retain search budget, workspace and completion status. Revisit an unfinished winner when a larger search is possible. |
| [Explore during ordinary calls](https://github.com/ROCm/rocm-libraries/commit/00243b012cf8ef44ff1217b019d044dad14d5743) | Count eligible dispatches and measured probes separately. Graph replay can bypass selection. |

The [managed parser](https://github.com/ROCm/rocm-libraries/blob/e081a989b518faae7dec03e8ad608632876fb5d6/projects/hipblaslt/library/src/amd_detail/rocblaslt/src/TuningCacheStore.cpp#L446-L475) reads leading dimensions, batch strides and epilogue fields.
Keep legacy benchmark imports distinct from richer managed records.
Test equal M/N/K with different layouts, then vary the epilogue and workspace independently.
Check which kernel actually ran and its output before attributing any improvement to a cache hit.

The [online eligibility check](https://github.com/ROCm/rocm-libraries/blob/e081a989b518faae7dec03e8ad608632876fb5d6/projects/hipblaslt/library/src/amd_detail/rocblaslt/src/tensile_host.cpp#L4327-L4334) excludes fused all-to-all and adaptive compute-unit counts.
The [probe path](https://github.com/ROCm/rocm-libraries/blob/e081a989b518faae7dec03e8ad608632876fb5d6/projects/hipblaslt/library/src/amd_detail/rocblaslt/src/OnlineTuner.cpp#L126-L153) avoids spending exploration budget on captured work that cannot yield a measurement.
Run eager and captured workloads with the same shapes and compare candidate counts.
Never allow collective ranks to explore incompatible operation sequences independently.

Two more failure modes occur outside the runtime lookup.

- The [activation code cache fix](https://github.com/ROCm/rocm-libraries/commit/b429d47afaf2326a95042872b9e3596d54a1abbc) includes target ISA and wavefront size in generated-code reuse. Compile two targets in both orders in one process and compare each result against an isolated build.
- The [instruction-cache rotation option](https://github.com/ROCm/rocm-libraries/commit/a5d9c79efe930e737aeda429a99cb1ae83bfb470) cycles code-object copies in hipblaslt-bench. Cross warm and rotated instructions with warm and rotated data. Include additional code memory and compare winners against a real alternating layer trace.
