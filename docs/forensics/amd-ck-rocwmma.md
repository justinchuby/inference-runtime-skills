# AMD matrix and attention dispatch across Radeon and Instinct

[Composable Kernel](https://github.com/ROCm/composable_kernel) and [rocWMMA](https://github.com/ROCm/rocWMMA) moved development to [ROCm/rocm-libraries](https://github.com/ROCm/rocm-libraries/tree/180efbf43c3de5442954626a69bf7903b4785e16/projects).
Use `projects/composablekernel` for CK paths below and `projects/rocwmma` for rocWMMA.

## Scope and reproduction

At the linked snapshot, screen the first 100 GitHub REST commit records for each project path. Select changes affecting attention dispatch, memory reuse, precision or their tests. Compare the following 18 patches against their first parents, concentrating on the relevant files and hunks. Four older changes (persistent forward, grouped lengths, Pack-GQA and page prefetch) came from additional FMHA searches and were verified as ancestors. The 200 path records and four extra commits have distinct SHAs. The history sample spans different periods because CK changes more frequently.

```sh
repo=ROCm/rocm-libraries
pin=180efbf43c3de5442954626a69bf7903b4785e16
for project in composablekernel rocwmma
do
    gh api "repos/$repo/commits?sha=$pin&path=projects/$project&per_page=100" \
      --jq '.[] | [.sha, (.commit.message | split("\n")[0])] | @tsv'
done
# For any linked SHA inspect files[].patch, or diff the parent locally for truncated patches.
```

These commits establish behavior at introduction. Examples and generated code need separate proof of inclusion in a shipped binary. No GPU timings were reproduced here.

## Match the dispatch key to the work

- **Check ragged inputs before choosing a persistent kernel.** [8c20d709](https://github.com/ROCm/rocm-libraries/commit/8c20d709e19f1aa208492140c114f2aba1956844) changes grouped FMHA selection in `example/ck_tile/01_fmha/codegen/ops/fmha_fwd.py` and its backward counterpart to use maximum lengths in affected predicates. [93a60972](https://github.com/ROCm/rocm-libraries/commit/93a60972531f264b713169869b17840f951ca6f8) tries persistent V3 for maximum query length above one with V2 fallback on a negative result in the generated forward entry. Trace the actual selected symbol at query lengths 1 and 2, then mix one long request with many short ones and move it through every batch position. A single long sequence changes eligibility even when the median stays at one.
- **Distinguish packing from scheduling.** [5dcaa45c](https://github.com/ROCm/rocm-libraries/commit/5dcaa45cfd116b67f58f4c245e34d96d1e8c72bb) folds multiple query heads sharing one KV head into the query length in `fmha_fwd_runner.hpp`. Its example checks for unmasked, unbiased batch inputs with compatible permutations, no effective-length overrides and no MX scaling. A causal mask derived from the folded row index could expose the wrong key positions. Use different sentinels per query head, force each unsupported condition separately and verify rejection by this path.
- **Estimate the working set with shared heads.** [95affb30](https://github.com/ROCm/rocm-libraries/commit/95affb308f30bb787d90ead1b9ff84a8cc179be9) in `fmha_fwd_head_grouping.hpp` counts unique KV heads for two-byte K/V on selected gfx110, gfx115 and gfx120 targets. The gfx110 and gfx115 estimate includes Q/O traffic. Its grouping logic preserves complete query groups. Sweep divisors of the KV head count at fixed useful tokens and record cache reads, launch count and latency. Test ALiBi slopes independently since their per-head offsets differ from dense bias. Isolate this from the same patch's grid-dimension read changes.
- **Select the LDS layout per tile.** [96720f67](https://github.com/ROCm/rocm-libraries/commit/96720f67020b20eb0bd9560f572e04ef03f559b9) separates K and V in local data share (LDS) for eligible RDNA paths in `block_fmha_pipeline_qr_ks_vs.hpp` to remove reuse barriers. Other cases including gfx9 retain shared storage. Compare barriers saved against extra LDS per block and the number of resident blocks. [82f57c37](https://github.com/ROCm/rocm-libraries/commit/82f57c3768602c435e10906bc78c965ef2571bb8) adds gfx1100 FP16/BF16 batch-prefill instances for head widths 64 and 96 with 64 query rows in `dispatcher/codegen/fmha/instance_gen.py`. Compare to the padded width-128 path on identical inputs, including one-row tails. Keep the generator's validation and emitted instances in agreement.

## Validate the whole paged path

[ce3e67b2](https://github.com/ROCm/rocm-libraries/commit/ce3e67b2a634e01ef85b4482feb17ae1983828ba) bounds speculative V page-table reads in `fmha_batch_prefill_kernel.hpp` and the async pipeline. The final page index is floor((length−1)/page_size) for positive lengths. A mask on later arithmetic cannot protect an earlier table lookup. Check length zero separately because clamping to slot zero still requires a readable entry or a skipped load.

[db06da3c](https://github.com/ROCm/rocm-libraries/commit/db06da3ca534a8199348349b0c2bff6d36bb3d7f) introduces a gfx1100 head-width-128 split-KV path for a 32-row tile spanning two 16-row pages. The generator tests require the short-page variant to satisfy `32 <= 2 * page_size` and `page_size % 16 == 0`. The combine stage merges partial output and log-sum-exp. Matching it on page size and other options already consumed upstream could discard a valid plan.

Run `test/ck_tile/fmha/test_fmha_fwd_splitkv_codegen.py` and inspect the GPU cases in `test_fmha_fwd_splitkv_gfx1100.cpp`. Add nonadjacent physical pages, lengths 15/16/17 and 31/32/33, one and multiple splits, and a rejected page geometry. Protect the table boundary with a memory checker and compare against contiguous reference output. Log both the split and combine kernels.

## Count every cost of kernel fusion and work redistribution

- [bfcf25fa](https://github.com/ROCm/rocm-libraries/commit/bfcf25fa18b2a0197e5b18b4b8b5f81f13ba5781) in `samples/community/simple_gemm_swiglu.cpp` reuses activation fragments for gate and up projections with separate accumulators. Its documented targets include gfx942 and gfx1201. Compare against two GEMMs plus activation and a single concatenated GEMM plus activation. Inspect register spills and include packing. The sample uses FP16 input/output and FP32 computation. Packed low-bit inference needs separate validation.
- [6054c511](https://github.com/ROCm/rocm-libraries/commit/6054c511441e7a12e45eae523bd509ac96610051) in `samples/community/simple_gemm_streamk.cpp` distributes K iterations across workers. The sample clears an FP32 workspace of 4MN bytes, uses atomic adds and runs a final conversion. Include all three costs. Compare tile counts just below, exactly at and just above a multiple of the resident worker count. Keep M and N multiples of 64 and K a multiple of 16 for the sample. Test run-to-run drift from reduction order.
- [91923f81](https://github.com/ROCm/rocm-libraries/commit/91923f811b0dadc2966b66bda2be0a14f256c0de) rejects split-K with overwriting TDM epilogues and protects asynchronous LDS consumption in `tdm_multi_d_epilogue.hpp` on gfx1250. A valid reduction needs an accumulating destination or an explicit partial buffer. Test rejection before launch and poison shared storage on reuse. Check target support separately before transferring this mechanism to any Radeon or Instinct path.

## Treat the compiler and test runner as part of correctness

[293bfff5](https://github.com/ROCm/rocm-libraries/commit/293bfff585158ad91106065a2fe9b599ab66c23b) strengthens builtin operand typing in `library/include/rocwmma/internal/{mfma,wmma}_impl.hpp`. [0b96eaf9](https://github.com/ROCm/rocm-libraries/commit/0b96eaf924589627b986a1a0a72546ce4993a072) addresses a gfx9 half-compute template regression and adds a regression suite. Build representative fragment combinations per compiler and target, then check actual device execution. [a2fa88ed](https://github.com/ROCm/rocm-libraries/commit/a2fa88ed14f8d94c3f8cd4938e2849791b17cfca) adds launch checks in DLRM, GEMM and unit harnesses. [404d1bc4](https://github.com/ROCm/rocm-libraries/commit/404d1bc4f1f08a0d9d5907c23d4b84f1878184f0) covers the regression example. Verify both launch status and completion before reading outputs.

[c05650e8](https://github.com/ROCm/rocm-libraries/commit/c05650e8a0c545df7555e2526560568c73ba4f20) changes signed INT8 WMMA accumulation on affected gfx11 and gfx12 variants to wrap on 32-bit overflow and fixes unsigned inputs at BlockK 8 on selected targets. Use `test/regression/int8_mma_overflow.cpp` and `wmma_uint8.cpp` as patterns. Exercise both overflow directions with an explicit modulo reference and unsigned values above 127. Check saturation separately if the runtime contract requires it.

[a55a505c](https://github.com/ROCm/rocm-libraries/commit/a55a505cf537fa42393ebf52e20c43761b1de804) restores gfx11 FMHA test admission in CK's `test/ck_tile/fmha/CMakeLists.txt`. [bd4da658](https://github.com/ROCm/rocm-libraries/commit/bd4da6582949103a3333938bd32b02f784b1640f) excludes the downstream MXFP4 sorting test on gfx942. Publish compiled, launched, passed and skipped cases per architecture. A green job with zero eligible cases leaves the target unverified.
