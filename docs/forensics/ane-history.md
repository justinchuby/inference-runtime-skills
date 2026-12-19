# Apple Neural Engine history and deployment decisions

Use the [ANE placement and state procedure](../../skills/platforms/mobile-npu-arm-cpu/heterogeneous-npu-disaggregation-and-zero-copy/references/ane-placement-and-state.md) to test a candidate on your own device.
The linked histories cover 1,138 unique commits across the branch and tag snapshots below.
They include research branches, merges, withdrawals and documentation changes.
The numbers below come from upstream records. This review ran no hardware benchmarks.

| History | Default branch | All refs | Question |
| --- | --- | ---: | --- |
| [Anemll Forge](anemll-forge-history.md) | main · 120 | 600 | Does each group expose the requested width and release its previous buffers? |
| [Rustane](rustane-history.md) | master · 63 | 452 | Does the projection still win after paying for the entire producer-to-consumer path? |
| [Neural Engine](neural-engine-history.md) | master · 86 | 86 | What evidence distinguishes requested compute units from actual placement? |

## How the evidence fits together

**Start with observed placement.** Neural Engine documents how an isolated operation and a full graph can land on different devices.
If the full graph changes placement, record which boundary moved before optimizing the operator.
Treat an operator list as a collection of test cases scoped to its software generation.

**Try dense prefill and independent verifier rows first.** Rustane's experimental K2 log reports a shared gate moving from 719 to 412 µs while aggregate projection time moved from 2,998 to 5,848 µs on ANE versus CPU.
See the [single-row record](https://github.com/ncdrone/rustane/commit/55c3ae1cc847d81617cfa82c458182993e684d30) and the [batch timing loop](https://github.com/ncdrone/rustane/commit/a00de373abcf6a912aebc8a511a7dc83ae81f95c).
The batch comparison uses serial CPU matrix-vector calls and omits output consumption on the ANE side.
A deployment decision needs an equally batched control and the next real consumer.
A single ready token cannot use the same amortization as a batch of independent requests.

**Keep the verifier's two dimensions separate.** More query rows may amortize dispatch while a wider key extent adds unnecessary work.
Forge's experimental sliced verification reuses a larger cache with a smaller mask.
The later width filter checks which variants actually exist across chunks.
Hold the row count fixed and vary visible key extent, then reverse the sweep.
For each run record useful accepted tokens, latency, retained bytes and replay parity.
A graph that wins in isolation can lose once the runtime retains several old context buffers.

## Reproducing coverage

For each repository take the commit IDs in the table below as roots.
Use `git rev-list --stdin` with one full ID per line in a complete clone and compare the unique set to the corresponding history table.
Use `git merge-base --is-ancestor COMMIT DEFAULT_TIP` to check default-branch ancestry.
Reachability alone does not establish that a feature remains enabled.
For merge commits compare parent trees and avoid counting inherited work as an additional experiment.
These are the refs advertised by the clones at review time. Deleted branches and unpublished changes are outside the snapshot.

| Repository | Branch or tag | Commit |
| --- | --- | --- |
| Anemll/anemll-forge | `origin/RDMA` | [583264a3c3](https://github.com/Anemll/anemll-forge/commit/583264a3c377e623adc5cfb29f39b1cf871cf4c6) |
| Anemll/anemll-forge | `origin/RDMA-tp2` | [73fcad35dc](https://github.com/Anemll/anemll-forge/commit/73fcad35dcc711d0ed0405fe563a9cf881481212) |
| Anemll/anemll-forge | `origin/bonsai-2.5` | [990f8dc01f](https://github.com/Anemll/anemll-forge/commit/990f8dc01f3a07747c0fbe37e81994551224834e) |
| Anemll/anemll-forge | `origin/c1-ane` | [20818aec45](https://github.com/Anemll/anemll-forge/commit/20818aec4525df2ff803094de6e9f18d383ba815) |
| Anemll/anemll-forge | `origin/codex/attention-compute-docs` | [a13b4c7cb6](https://github.com/Anemll/anemll-forge/commit/a13b4c7cb6ea548e05dfb900a671a96ac5107e4d) |
| Anemll/anemll-forge | `origin/codex/release-02-quantization-source` | [4adbde2efb](https://github.com/Anemll/anemll-forge/commit/4adbde2efb2f12a5a517d2b582ca9d75a25a3f1f) |
| Anemll/anemll-forge | `origin/continous-batching` | [7d29d93668](https://github.com/Anemll/anemll-forge/commit/7d29d93668564c6a685168c5255294c33295db9f) |
| Anemll/anemll-forge | `origin/cursor/jeff-decision-ane-85f5` | [114c4261cf](https://github.com/Anemll/anemll-forge/commit/114c4261cf977b11a24eaadc95503904406637a1) |
| Anemll/anemll-forge | `origin/cursor/jeff-lora-stream` | [82a193d686](https://github.com/Anemll/anemll-forge/commit/82a193d686c3bdd9d5671818e1d861a20868b4e7) |
| Anemll/anemll-forge | `origin/cursor/jeff-prefix-cache` | [6a5ce45f5b](https://github.com/Anemll/anemll-forge/commit/6a5ce45f5b77bc6970f4c121d425380ba60eb983) |
| Anemll/anemll-forge | `origin/cursor/jeff-serve-demo-055e` | [1a9a132d1a](https://github.com/Anemll/anemll-forge/commit/1a9a132d1a627ad98b2681e16e3570fdc425f9fc) |
| Anemll/anemll-forge | `origin/cursor/jeff-snake-lora-055e` | [df7089ec06](https://github.com/Anemll/anemll-forge/commit/df7089ec06c5abae079b6a4b14cde2ad5bcb9eff) |
| Anemll/anemll-forge | `origin/cursor/llkvapprox-qwen38-27b-5564` | [4d877fb59d](https://github.com/Anemll/anemll-forge/commit/4d877fb59d1da984a421f2ed91568b12cff79837) |
| Anemll/anemll-forge | `origin/cursor/oqe-kl-compare-0cdf` | [86b17c30ac](https://github.com/Anemll/anemll-forge/commit/86b17c30ac1a6d1096e301681f1bdf3aa65dc483) |
| Anemll/anemll-forge | `origin/cursor/qwen35-stock-ane` | [9816aca4d0](https://github.com/Anemll/anemll-forge/commit/9816aca4d006f1053a1fccc459da87e9c3d2c1ac) |
| Anemll/anemll-forge | `origin/fix-coreai-cache-key-force-compile` | [00dc30d149](https://github.com/Anemll/anemll-forge/commit/00dc30d149e3ae7a99b8f3f681214fc49ecaece6) |
| Anemll/anemll-forge | `origin/kv8-int8-research` | [e671153780](https://github.com/Anemll/anemll-forge/commit/e671153780fd786731b5a1c1a16dd723f7ec2554) |
| Anemll/anemll-forge | `origin/main` | [271d74358a](https://github.com/Anemll/anemll-forge/commit/271d74358a936c9bbe73b565beeaa928abc08304) |
| Anemll/anemll-forge | `origin/qwen4-35B` | [2fed77d954](https://github.com/Anemll/anemll-forge/commit/2fed77d954e334bbbb0b0e172c53abf348c66b26) |
| Anemll/anemll-forge | `origin/v8-gpu-ane-prefill` | [f2d9d7c7f6](https://github.com/Anemll/anemll-forge/commit/f2d9d7c7f6e6b971dea7a4eee447b4405640e8c2) |
| Anemll/anemll-forge | `v0.1.4` | [2faffb9133](https://github.com/Anemll/anemll-forge/commit/2faffb913322bfdcf63db9931a3e712c2af86ad7) |
| ncdrone/rustane | `origin/1t-moe-infer` | [da49037eac](https://github.com/ncdrone/rustane/commit/da49037eacaf0e6f376cd7613671ff4db3d6ec6a) |
| ncdrone/rustane | `origin/ane-utilization` | [7118a9adf2](https://github.com/ncdrone/rustane/commit/7118a9adf24fd62717c6d32cf76043d3753528e5) |
| ncdrone/rustane | `origin/auto-max` | [00f8cf20f3](https://github.com/ncdrone/rustane/commit/00f8cf20f32b2625be23c27b6f27bf6a49a0e2b6) |
| ncdrone/rustane | `origin/claude/pmetal-training-analysis-OV2U8` | [177823fecc](https://github.com/ncdrone/rustane/commit/177823feccf0633201d70bb855dccc4d0fb7e3de) |
| ncdrone/rustane | `origin/leaderboard` | [80232c494a](https://github.com/ncdrone/rustane/commit/80232c494adb3ee85642226054eb5f7ebbb5e67c) |
| ncdrone/rustane | `origin/m3-ultra` | [02eb867767](https://github.com/ncdrone/rustane/commit/02eb867767dbbe2a302a8e247884d6d86b6c9877) |
| ncdrone/rustane | `origin/master` | [c4224474a3](https://github.com/ncdrone/rustane/commit/c4224474a342c53b8346878195304336aaac24b5) |
| ncdrone/rustane | `origin/rustane-infer` | [0ecf93bdce](https://github.com/ncdrone/rustane/commit/0ecf93bdcea15efc3d22947e2748e8b28aa52ea3) |
| ncdrone/rustane | `origin/scale-merge` | [4fcc357fc4](https://github.com/ncdrone/rustane/commit/4fcc357fc4fbd0805af51c1b87eb24ef12c5c23b) |
| ncdrone/rustane | `origin/train-1024` | [37286bb4b8](https://github.com/ncdrone/rustane/commit/37286bb4b8fb87ed01022baa8d1da1b1a643fd69) |
| ncdrone/rustane | `origin/v2/ane-training` | [04edf789f3](https://github.com/ncdrone/rustane/commit/04edf789f34048cc0d51ad5f4102b21861e9e84c) |
| ncdrone/rustane | `768-optimization-alpha` | [a5dbd6f280](https://github.com/ncdrone/rustane/commit/a5dbd6f28081dc3f68083b0af51a85fa9adc7d30) |
| ncdrone/rustane | `auto-max-768-100ms` | [00f8cf20f3](https://github.com/ncdrone/rustane/commit/00f8cf20f32b2625be23c27b6f27bf6a49a0e2b6) |
| ncdrone/rustane | `pre-ane-utilization-v1` | [37286bb4b8](https://github.com/ncdrone/rustane/commit/37286bb4b8fb87ed01022baa8d1da1b1a643fd69) |
| hollance/neural-engine | `origin/master` | [beef0000ab](https://github.com/hollance/neural-engine/commit/beef0000ab38df4807acef6dc331ddc97525b897) |
