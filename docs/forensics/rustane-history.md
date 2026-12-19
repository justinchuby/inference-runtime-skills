# Rustane history and ANE placement decisions

The default branch at [c422447](https://github.com/ncdrone/rustane/commit/c4224474a342c53b8346878195304336aaac24b5) contains 63 commits. The most informative projection experiments live on `1t-moe-infer` at [da49037](https://github.com/ncdrone/rustane/commit/da49037eacaf0e6f376cd7613671ff4db3d6ec6a). Keep their results separate from shipped checkpoint inference. This review covers 452 distinct commits reachable from 11 remote branches and three tags. Each row uses commit metadata, changed paths and a first-parent patch sample. Selected benchmark loops received detailed review. No hardware results were reproduced here.

## Decisions to take into a runtime

1. **Measure bytes rewritten per useful row.** The dynamic projection log [ff7408f](https://github.com/ncdrone/rustane/commit/ff7408f9c1f0091f52ddf325521cb844a612b751) reports severe weight staging overhead. Follow [e2313ac](https://github.com/ncdrone/rustane/commit/e2313acb68d28cba61b0084471d61bd73972da6e) and [3860606](https://github.com/ncdrone/rustane/commit/3860606b624b992b3a5fe738654aea92b2ccc421) by timing a pool of per-layer surfaces staged at warmup. Meter cold setup, live bytes, lock time, activation writes, dispatch and output extraction separately. Alternate layers and change weight versions to catch stale bindings. Verify at tiny widths with sentinel padding and a CPU oracle. The source reports silent bad results at narrow widths in this path. Derive a width guard per lowering.
2. **Compile the same asymmetric projection two ways.** Compare embedded convolution [5263a97](https://github.com/ncdrone/rustane/commit/5263a97e1beaa4018c375d351ad745b76165fa41) with embedded matrix multiplication [7192ec7](https://github.com/ncdrone/rustane/commit/7192ec7f417aa34bd5273694bee8de1500165d35) and include a CPU baseline improved as in [8293e5a](https://github.com/ncdrone/rustane/commit/8293e5a93daae29aab7dc5eeb4e1e3e6e92bafa8). Check logical orientation with nonuniform weights and compare all useful rows before timing. The single-row report [55c3ae1](https://github.com/ncdrone/rustane/commit/55c3ae1cc847d81617cfa82c458182993e684d30) favors only the shared gate among the tested projections. Time the full chain with intervening device boundaries before splitting it.
3. **Rebuild the crossover experiment.** In [a00de37](https://github.com/ncdrone/rustane/commit/a00de373abcf6a912aebc8a511a7dc83ae81f95c) the ANE arm stages activations and runs a warmed graph, while the CPU loops over single-row calls. The timing loop omits ANE output consumption and numerical comparison. Retest against a single batched CPU GEMM and a resident GPU implementation at equal useful widths. Charge layout conversion, output dependencies and padding. Treat the reported crossover as a sweep hint. Never infer decode throughput from the wider cases.
4. **Count simultaneous live graphs.** In [3389db9](https://github.com/ncdrone/rustane/commit/3389db91d8a8a7623360daa6b22960932d5b4a28) the stress loop compiles the same small shape up to 150 times and drops each returned executable. To size a baked-weight deployment, retain distinct layer executables, track memory and revisit early graphs after loading later ones. Repeat across a cold restart and record compiler and OS versions.
5. **Test the handoff into cached decoding.** Start from [1281720](https://github.com/ncdrone/rustane/commit/1281720cd73d93b2c8326c45efa412e549f8e893) and compare full-prefix logits with incremental Metal KV output across prompt lengths and vocabulary block tails. Record the backend actually selected, the first cached token, steady decode, and sampling costs. Treat selection thresholds as local heuristics.
6. **Control the expert workload.** Compare uncached reads [e522651](https://github.com/ncdrone/rustane/commit/e522651c531d8313859b7fe40a6d7c7d155e698c) with pooled hits [e94edde](https://github.com/ncdrone/rustane/commit/e94edde397edcf7b323595728c446d85e1475a0b) under the same routing trace and memory pressure. Include evictions and staging writes. Exclude fanout changes [f3ab7b0](https://github.com/ncdrone/rustane/commit/f3ab7b010f3b8c9446c6b822b4b9dc1f09e0782c) from equivalent-work speedups. Check shader bounds [2e367e2](https://github.com/ncdrone/rustane/commit/2e367e22356ab3fad8c30e85092a0d2f169701c1) and precision [247815f](https://github.com/ncdrone/rustane/commit/247815f753ad81bb27dba0a111873f93e4906559) before timing.

## Commit ledger

Review used commit context, changed paths and first-parent patch excerpts for each row, with deeper inspection of the experiments above. Rows summarize first-parent changes in reverse Git log order. The scope column marks reachability from the pinned master. The file is one touched path for navigation. Merges, repeated patches and log-only entries provide provenance and do not add independent measurements.

| Commit | Scope | Observation | Example path |
|---|---|---|---|
| [a04105c](https://github.com/ncdrone/rustane/commit/a04105c7db589385dc087b4c3221fb2bef2dfc0f) | master | Set up Rust workspace and hybrid design | `crates/ane-bridge/src/lib.rs` |
| [55ce16b](https://github.com/ncdrone/rustane/commit/55ce16b8b086edb265ec0a7ae515a8cd06addc26) | master | Separate development notes from results | `.gitignore` |
| [a5d0566](https://github.com/ncdrone/rustane/commit/a5d05661e59f21fe935aff3eec979ea8ff06f67d) | master | Add project attribution and licensing | `.gitignore` |
| [6dfc31e](https://github.com/ncdrone/rustane/commit/6dfc31e01a31afdefd5e1a3df94f64607f31976b) | master | Describe accelerator roles and capacity estimates | `CREDITS.md` |
| [941f126](https://github.com/ncdrone/rustane/commit/941f126b59c5f065c40a8756c90b75a9a10c07bc) | master | Wire ANE probes and measure conversion paths | `crates/ane-bridge/src/lib.rs` |
| [21724a7](https://github.com/ncdrone/rustane/commit/21724a7becb6ee43b2873d57a56a41ee1a215c01) | master | Compare isolated convolution utilization with fused expectations | `results/INDEX.md` |
| [c6fbf04](https://github.com/ncdrone/rustane/commit/c6fbf0487d965749fa1e82caed8e67983d103d0c) | master | Probe surface staging under concurrent load | `crates/ane-bridge/tests/bench_iosurface_staging.rs` |
| [aa80a15](https://github.com/ncdrone/rustane/commit/aa80a1528f422cf15fee99b1f106447a47633a33) | master | Assemble training forward and backward paths | `crates/engine/src/bin/train.rs` |
| [7739a56](https://github.com/ncdrone/rustane/commit/7739a56c0c0001da16e56edfd59b042e7db135db) | master | Move scratch allocation outside kernel calls | `crates/engine/src/full_model.rs` |
| [9d6adc9](https://github.com/ncdrone/rustane/commit/9d6adc9f120daf7d257c68cf19f57ddb0ce64d7e) | master | Stage into surfaces while accumulating gradients | `crates/engine/src/full_model.rs` |
| [4837faf](https://github.com/ncdrone/rustane/commit/4837fafda66bb6c44c469194eafc97a81814f0f6) | master | Offload optimizer state updates to Metal | `crates/engine/src/bin/train.rs` |
| [68189f6](https://github.com/ncdrone/rustane/commit/68189f66e0c2140f577a460aacf98a200064b55a) | master | Rearrange transposed weights and vectorize CPU work | `crates/engine/src/cpu/rmsnorm.rs` |
| [09aa9d1](https://github.com/ncdrone/rustane/commit/09aa9d1c95e079db89701fcb9c1aa39d7db4e69b) | master | Batch loss calculation and split timing | `crates/engine/src/cpu/cross_entropy.rs` |
| [761bcc4](https://github.com/ncdrone/rustane/commit/761bcc4df07270a9f14077f030ddde70720ee820) | master | Reuse workspace across overlapped staging | `crates/engine/src/bin/train.rs` |
| [7cf9469](https://github.com/ncdrone/rustane/commit/7cf946993433cdb2bbfe2cb1e4f9dd9e0596fb99) | master | Integrate CPU and workspace changes | `crates/ane-bridge/src/lib.rs` |
| [4b4af53](https://github.com/ncdrone/rustane/commit/4b4af5391354c8d659fecaaf0866ecd766d13081) | master | Overlap host preparation with device execution | `crates/engine/src/layer.rs` |
| [ed964d9](https://github.com/ncdrone/rustane/commit/ed964d95c31731326018b2b91e652363f7c02c88) | master | Integrate asynchronous execution | `crates/engine/src/layer.rs` |
| [859b21f](https://github.com/ncdrone/rustane/commit/859b21f2aff60002b012b58b06d38382372098fe) | master | Track trials in a structured log | `system/experiments.tsv` |
| [d5e884d](https://github.com/ncdrone/rustane/commit/d5e884d87ca1a4f3f681c0f9a96b1f4dd87be522) | master | Stream experiment output | `system/optimize-loop.sh` |
| [1620c03](https://github.com/ncdrone/rustane/commit/1620c03ceb511ba286315fd2bb4300d159d4daf8) | master | Control loop shutdown | `system/stop-loop.sh` |
| [b67d6b4](https://github.com/ncdrone/rustane/commit/b67d6b4884f8632e8631fc70e81426ef99e3edf6) | side | Vectorize reciprocal in SiLU | `crates/engine/src/cpu/vdsp.rs` |
| [8d5373b](https://github.com/ncdrone/rustane/commit/8d5373bbecebefd8633c74a3d0174ae781b0a864) | master | Bound experiment duration | `system/intercept.sh` |
| [d3a67fc](https://github.com/ncdrone/rustane/commit/d3a67fcb1e1dfdaae52751e12e1dfaf8c6478fba) | side | Integrate activation vectorization | `crates/engine/src/cpu/vdsp.rs` |
| [423810a](https://github.com/ncdrone/rustane/commit/423810a6f97ba9646e9f3a4c1f336c46e54d8e45) | side | Parameterize starting revision | `system/optimize-loop.sh` |
| [9286ada](https://github.com/ncdrone/rustane/commit/9286adae59d43f09b5cfd1a9237d670c3c6ad9ee) | side | Automate result publication | `system/optimize-loop.sh` |
| [4526225](https://github.com/ncdrone/rustane/commit/4526225b058a8f0ddaae15f94e7cf73914835ca7) | side | Check working tree on timeout | `system/optimize-loop.sh` |
| [40ae175](https://github.com/ncdrone/rustane/commit/40ae1752ba0f27ba6cae2c6f9724326fc20b752d) | side | Separate exploratory and promoted branches | `system/optimize-loop.sh` |
| [2540b55](https://github.com/ncdrone/rustane/commit/2540b55000b393fee7a49235ae04ba91ae8fd869) | side | Narrow process termination scope | `system/intercept.sh` |
| [03aa51e](https://github.com/ncdrone/rustane/commit/03aa51e84e278788b5bb840385725ea200686770) | side | Remove expensive agent setting | `system/optimize-loop.sh` |
| [e42b7f8](https://github.com/ncdrone/rustane/commit/e42b7f892734769fdb1abcfb4cfc8e427fecc0ec) | side | Restore a lower effort setting | `system/optimize-loop.sh` |
| [f82264b](https://github.com/ncdrone/rustane/commit/f82264be939968ad45fdb85365cd0fc3082f199c) | side | Isolate branch creation and process selection | `system/optimize-loop.sh` |
| [d06f1d3](https://github.com/ncdrone/rustane/commit/d06f1d3d7bd0e55cf4c37a46f8de548a6fac3129) | side | Compute sigmoid during independent work | `crates/engine/src/layer.rs` |
| [22eddc2](https://github.com/ncdrone/rustane/commit/22eddc2ac934af98e1b653a35d99170f3b74f90d) | side | Reuse optimizer scalar bindings | `crates/engine/src/full_model.rs` |
| [87fea7a](https://github.com/ncdrone/rustane/commit/87fea7ae4a837261148f42485b0119f7d3c2dc95) | side | Change softcap behavior, requiring semantic checks | `crates/engine/src/full_model.rs` |
| [114e367](https://github.com/ncdrone/rustane/commit/114e367061896b42b9a36d8f51f9a548badd6ad2) | side | KV backward staging produced no gain | `system/experiments.tsv` |
| [eca82c0](https://github.com/ncdrone/rustane/commit/eca82c0d42355437ab10baddfe8418e4cdec0653) | side | Extend experiment time allowance | `system/optimize-loop.sh` |
| [7a40f22](https://github.com/ncdrone/rustane/commit/7a40f2267160d12fde10a7678c8f3b57a725fc24) | side | Extend allowance again | `system/optimize-loop.sh` |
| [02f9317](https://github.com/ncdrone/rustane/commit/02f9317fc646ee991129f897363c5a7baf60ef3a) | side | In-place SAXPY did not shorten the step | `system/experiments.tsv` |
| [2605273](https://github.com/ncdrone/rustane/commit/2605273eca3a12e4e0d1a141d6c547ef7e321b6e) | side | Concurrent transpose staging showed no gain | `system/experiments.tsv` |
| [2e8573e](https://github.com/ncdrone/rustane/commit/2e8573e8a459f32d9f89872fe6a4ecc6f3991826) | side | Earlier value-gradient work was neutral | `system/experiments.tsv` |
| [a8cc5a2](https://github.com/ncdrone/rustane/commit/a8cc5a2bcccbe4ac0b7392ed36c24bd2536a0f0a) | side | Fusing residual addition into normalization was neutral | `system/experiments.tsv` |
| [6cc53d4](https://github.com/ncdrone/rustane/commit/6cc53d4fd0f0d4919e3f50ab2bf36a505de774d5) | side | Track watchdog by PID | `system/intercept.sh` |
| [76b1561](https://github.com/ncdrone/rustane/commit/76b15613413d233c370c645a8cf74f22b9210ef6) | side | Correct background PID capture | `system/optimize-loop.sh` |
| [02cef60](https://github.com/ncdrone/rustane/commit/02cef60cde86ebef72705fb5aae7e042c2e6e741) | side | Expose loop status | `system/intercept.sh` |
| [b7bba17](https://github.com/ncdrone/rustane/commit/b7bba17bda6ad177436021b30423b27381a62ab6) | side | Distinguish coding and benchmark phases | `system/optimize-loop.sh` |
| [b51c7b7](https://github.com/ncdrone/rustane/commit/b51c7b76281967f45bbd0ff178291d9826dfc793) | side | Extend experiment time allowance | `system/optimize-loop.sh` |
| [cb87b9c](https://github.com/ncdrone/rustane/commit/cb87b9c182d09ff37fe5e2bcebd2dba970426b4d) | side | Extend allowance again | `system/optimize-loop.sh` |
| [f196e6a](https://github.com/ncdrone/rustane/commit/f196e6a51954d6bcb8bc6a9486f069cc69c0a64e) | side | Track watchdog by PID | `system/intercept.sh` |
| [eeaf7de](https://github.com/ncdrone/rustane/commit/eeaf7dec8063568fffc78f484e2dbd4192cae2f5) | side | Correct background PID capture | `system/optimize-loop.sh` |
| [abcd436](https://github.com/ncdrone/rustane/commit/abcd43651c48c5461ab0bff9e19a818b5c883485) | side | Expose loop status | `system/intercept.sh` |
| [aea9492](https://github.com/ncdrone/rustane/commit/aea94922f83b5fa310b07ed66389749c4ea94ea1) | side | Distinguish coding and benchmark phases | `system/optimize-loop.sh` |
| [9615a99](https://github.com/ncdrone/rustane/commit/9615a99d0e5b42a88b1f5d83732067d645859402) | side | Overlap gradient dispatch with query backward and test stale buffers | `crates/engine/src/layer.rs` |
| [d49ca19](https://github.com/ncdrone/rustane/commit/d49ca19431827e2b907d78959e8836402eb33a33) | side | Integrate backward overlap checks | `crates/engine/src/layer.rs` |
| [6912071](https://github.com/ncdrone/rustane/commit/691207173656e753713c24e5303c7180a2f5a66e) | side | Many vector passes failed to help SiLU | `system/experiments.tsv` |
| [14c896f](https://github.com/ncdrone/rustane/commit/14c896f85b75b8e57ce1634c6f48270cdafba55a) | side | Pipe output through FIFO | `system/optimize-loop.sh` |
| [a4b0f14](https://github.com/ncdrone/rustane/commit/a4b0f141cc80416d5a7277dcd89ca6fd742ef08b) | side | Revise model and watchdog controls | `system/optimize-loop.sh` |
| [8cd62d5](https://github.com/ncdrone/rustane/commit/8cd62d5284876d819da8ca19205c623bc9d7cc22) | side | Repair background execution monitoring | `system/optimize-loop.sh` |
| [5fcbde2](https://github.com/ncdrone/rustane/commit/5fcbde2b2403cdb1aaed600c07821e91150394cf) | side | Carry status into loop | `system/optimize-loop.sh` |
| [ae07b5f](https://github.com/ncdrone/rustane/commit/ae07b5fdb338e3c955eef7ad5ab68e7b478dbde7) | side | Update streaming with FIFO | `system/optimize-loop.sh` |
| [0e3fc95](https://github.com/ncdrone/rustane/commit/0e3fc959871a73c583a5f7dec5a18f8167e99785) | side | Shift forward staging between dispatch windows | `crates/engine/src/layer.rs` |
| [5ccf8b1](https://github.com/ncdrone/rustane/commit/5ccf8b122a889c961bb63345700ea30e15e874f8) | side | Replace Metal optimizer with fused CPU work | `crates/engine/src/cpu/adam.rs` |
| [1ca6aff](https://github.com/ncdrone/rustane/commit/1ca6aff946914eeccf2069dc42c6c49908f5a5c2) | side | Partition optimizer updates across threads | `crates/engine/src/full_model.rs` |
| [455e435](https://github.com/ncdrone/rustane/commit/455e435ef0ac1c45bae5f610be6a4a1321e2f155) | side | Parallelize gradient norm reduction | `crates/engine/src/full_model.rs` |
| [14c9227](https://github.com/ncdrone/rustane/commit/14c9227bc8ce0dd3c6e2e7d7adda6e42941b2f55) | side | Read FFN channels only at first use | `crates/engine/src/full_model.rs` |
| [1ca7635](https://github.com/ncdrone/rustane/commit/1ca7635b418e5848687d353771791d5997b2f10a) | side | Reschedule down projection weight gradient | `crates/engine/src/layer.rs` |
| [2cd8956](https://github.com/ncdrone/rustane/commit/2cd895663d28d36e26bc84e573b65dbfb52b0070) | side | Reschedule first FFN weight gradient | `crates/engine/src/layer.rs` |
| [8539710](https://github.com/ncdrone/rustane/commit/853971057bff88ffa94c43fc60a040bceaf9dae3) | side | Early attention weight staging was neutral | `system/experiments.tsv` |
| [a4c4192](https://github.com/ncdrone/rustane/commit/a4c419245772f37d1a945a639120f2e49e5b4a2f) | side | Overlapping third gradient with staging regressed | `system/experiments.tsv` |
| [ca7e435](https://github.com/ncdrone/rustane/commit/ca7e43515c38a9c9c1c53822eb0527328a66a21e) | side | Early transposed staging slowed execution | `system/experiments.tsv` |
| [54e5e75](https://github.com/ncdrone/rustane/commit/54e5e757ffb1b78c3f1256a421aee2630868493f) | side | Postponing attention reads offered no gain | `system/experiments.tsv` |
| [7c31b4d](https://github.com/ncdrone/rustane/commit/7c31b4d2f198b15d393ed9b9d51e6386ab09e3c4) | side | Larger exponential batches did not help | `system/experiments.tsv` |
| [c5f5ff6](https://github.com/ncdrone/rustane/commit/c5f5ff65b64ec20df644d24656ee6860d3db95d6) | side | Tune three-way optimizer split | `crates/engine/src/full_model.rs` |
| [27afb7f](https://github.com/ncdrone/rustane/commit/27afb7f0dd58bec6736b536de2ce19b8db87365a) | side | Document repeated training failures | `AGENTS.md` |
| [57b5efe](https://github.com/ncdrone/rustane/commit/57b5efe732c39fd48fb5c8470d1218125c49c3be) | side | Record already-hidden gradients | `AGENTS.md` |
| [6cf7517](https://github.com/ncdrone/rustane/commit/6cf75172a1f2f5e035e201e156efec2fd6265b26) | side | Track architectural work by phase | `system/project.sh` |
| [816f2bb](https://github.com/ncdrone/rustane/commit/816f2bba18a5ab943dbec3afa7217a5de7f6682b) | side | Visualize experiment progress | `system/dashboard.sh` |
| [da9e128](https://github.com/ncdrone/rustane/commit/da9e1281c0631fb7c5c19b7247d1316cc670742e) | side | Resize dashboard and limit redraw | `system/dashboard.sh` |
| [23500e8](https://github.com/ncdrone/rustane/commit/23500e8ffc2440e8cb5a0a7800aceb0c56da13a0) | side | Record redundant pretranspose caching | `AGENTS.md` |
| [3d472f5](https://github.com/ncdrone/rustane/commit/3d472f5db4e9b5b22fb4ed0905c7cf8462a6f2ec) | side | Split monitoring panels | `system/dashboard.sh` |
| [fc55f21](https://github.com/ncdrone/rustane/commit/fc55f21904fbb0bd7f16c9f528ad60c39068cd25) | side | Preserve progress across shell scopes | `system/dashboard.sh` |
| [54c441c](https://github.com/ncdrone/rustane/commit/54c441c9b2dd7fe0c9d493092ad9ddfbc6574256) | side | Show ordered project stages | `system/dashboard.sh` |
| [2d27fa7](https://github.com/ncdrone/rustane/commit/2d27fa7b703819c36a26a77af9fe2c68eb97477c) | side | Correct terminal formatting | `system/dashboard.sh` |
| [4df566f](https://github.com/ncdrone/rustane/commit/4df566fbd800f2a27465d8d59ac2765b920f3a93) | side | Preserve caller during phase transition | `system/project.sh` |
| [d89971c](https://github.com/ncdrone/rustane/commit/d89971c5a3beaf2626ac4971513a6b0db6f326d9) | side | Separate benchmark validation from implementation | `system/bench-agent.sh` |
| [623cecc](https://github.com/ncdrone/rustane/commit/623cecceb6d5fc8b21f9db7ccd869c548ae89c29) | side | Integrate accumulated training and tooling changes | `crates/engine/src/cpu/adam.rs` |
| [3e74669](https://github.com/ncdrone/rustane/commit/3e746695510dc9096ae32dc6e87a2e198df3fc87) | side | Document promotion discipline | `AGENTS.md` |
| [16716a9](https://github.com/ncdrone/rustane/commit/16716a90902365ce23a970cd16da85f6c612fb97) | side | Retry promotions and check prerequisites | `system/bench-agent.sh` |
| [00f8cf2](https://github.com/ncdrone/rustane/commit/00f8cf20f32b2625be23c27b6f27bf6a49a0e2b6) | side | Record failed large fusions | `AGENTS.md` |
| [64d9d4d](https://github.com/ncdrone/rustane/commit/64d9d4d32ab35964397d196e0bcf90f011bbbcd3) | side | Parameterize larger training shape | `crates/engine/src/model.rs` |
| [7bc121b](https://github.com/ncdrone/rustane/commit/7bc121b9b6f3e046c350aa4d2633e1df08425514) | side | Reuse benchmark across shapes | `crates/engine/tests/bench_step_time.rs` |
| [abe9fa8](https://github.com/ncdrone/rustane/commit/abe9fa87b1fd16d2866592f6fbcb81eccda8f705) | side | Probe recompilation cost separately | `crates/engine/tests/bench_recompile.rs` |
| [402dfc6](https://github.com/ncdrone/rustane/commit/402dfc6697e3ce931c643400a76bf735175cf6a0) | side | Adjust optimizer partition for larger shapes | `crates/engine/src/bin/train.rs` |
| [43d9e42](https://github.com/ncdrone/rustane/commit/43d9e4260fa49a02beebc51e3d4f38d038d5f719) | side | Filter dashboard entries | `system/dashboard.sh` |
| [c977e8e](https://github.com/ncdrone/rustane/commit/c977e8e955d2fada334290282f42ca07d4b3fa21) | side | Initialize branch selection before checks | `system/project.sh` |
| [0ce6235](https://github.com/ncdrone/rustane/commit/0ce623558747017a749d2373d422745ad2b48c3d) | side | Adapt test harness to larger training shape | `crates/engine/src/bin/train.rs` |
| [29ca99e](https://github.com/ncdrone/rustane/commit/29ca99e48c723ae7ac3ce4c65693fdcb4f4251f2) | side | Rebalance optimizer onto four threads | `crates/engine/src/full_model.rs` |
| [a5dbd6f](https://github.com/ncdrone/rustane/commit/a5dbd6f28081dc3f68083b0af51a85fa9adc7d30) | side | Extra norm workers failed to help | `system/experiments.tsv` |
| [48e7b3c](https://github.com/ncdrone/rustane/commit/48e7b3c2403bf458ef7efbf1dd25d3a37a0ce227) | side | Background convolution compilation did not pay off | `crates/engine/src/full_model.rs` |
| [b7b4474](https://github.com/ncdrone/rustane/commit/b7b44744f532545ed29d30faedcd82b9516c8e21) | side | Record pipeline constraints | `.gitignore` |
| [baa5bc8](https://github.com/ncdrone/rustane/commit/baa5bc8037bc622e4c6e13459cb6b1a90ba37dba) | side | Probe overhead across configurations | `crates/engine/tests/sweep_configs.rs` |
| [092bc6a](https://github.com/ncdrone/rustane/commit/092bc6ae45f9970c1f21232670ba35a38c372c5d) | side | Extend shape sweep to find limits | `crates/engine/tests/sweep_configs.rs` |
| [4eee9c1](https://github.com/ncdrone/rustane/commit/4eee9c1741b3c8a39cb141222e415a28066cfc1f) | side | Introduce staged experiment orchestration | `system/context-index.toml` |
| [ffa338b](https://github.com/ncdrone/rustane/commit/ffa338b390ef9b98fe7a4602b80f88573ece4cbb) | side | Monitor active work | `system/phase-runner.sh` |
| [30474ab](https://github.com/ncdrone/rustane/commit/30474abdfa961572fa2e27bf9f2854accb6368b9) | side | Validate stage outputs | `system/phase-runner.sh` |
| [ccce41b](https://github.com/ncdrone/rustane/commit/ccce41b4312a4f2aea5ae23fab94ddb9c63f53ef) | side | Correct shell variable scope | `system/phase-runner.sh` |
| [0260f75](https://github.com/ncdrone/rustane/commit/0260f75ea819db08f5a542aa28c1625a0d6cc63c) | side | Isolate worktree branch | `system/phase-runner.sh` |
| [583bd66](https://github.com/ncdrone/rustane/commit/583bd6628abb699ce58589f71c19407a9dd65a59) | side | Simplify timeout supervision | `system/phase-runner.sh` |
| [1ac36da](https://github.com/ncdrone/rustane/commit/1ac36da6b032aecd5bbdce4c4d3af5da36189780) | side | Tune planning overhead | `system/phase-runner.sh` |
| [37d36dd](https://github.com/ncdrone/rustane/commit/37d36dd50c7a0464df8d14f9814c4767bc1c3861) | side | Allocate layer-specific weight surfaces | `crates/engine/src/layer.rs` |
| [04edf78](https://github.com/ncdrone/rustane/commit/04edf789f34048cc0d51ad5f4102b21861e9e84c) | side | Time full weight refresh separately | `crates/engine/src/layer.rs` |
| [92a4e5b](https://github.com/ncdrone/rustane/commit/92a4e5b5eaa9de076c594c75a9901682058d47fe) | side | Reuse cached requests in training | `crates/engine/src/bin/train.rs` |
| [9b4cd31](https://github.com/ncdrone/rustane/commit/9b4cd318be86b2879c1d8e365658be1676989d6a) | side | Expose schedule knobs | `crates/engine/src/bin/train.rs` |
| [177823f](https://github.com/ncdrone/rustane/commit/177823feccf0633201d70bb855dccc4d0fb7e3de) | side | Estimate alternative pretraining costs | `results/pmetal_training_analysis.md` |
| [37286bb](https://github.com/ncdrone/rustane/commit/37286bb4b8fb87ed01022baa8d1da1b1a643fd69) | side | Scale training sweep and fix logits | `crates/engine/src/bin/train.rs` |
| [7118a9a](https://github.com/ncdrone/rustane/commit/7118a9adf24fd62717c6d32cf76043d3753528e5) | side | Probe direct ANE evaluation | `crates/engine/src/kernels/dyn_matmul.rs` |
| [a54d52e](https://github.com/ncdrone/rustane/commit/a54d52e01537be9f3aa434e04631ad92ca23dbbb) | master | Vectorize reciprocal in SiLU | `crates/engine/src/cpu/vdsp.rs` |
| [a69ace2](https://github.com/ncdrone/rustane/commit/a69ace2b87d91ae8d7dc22a3dd40cc9fc3413f7f) | master | Compute sigmoid during independent work | `crates/engine/src/layer.rs` |
| [dd58106](https://github.com/ncdrone/rustane/commit/dd581065d05121a71a1d19e15245ce787e7eac5d) | master | Reuse optimizer scalar bindings | `crates/engine/src/full_model.rs` |
| [70320b7](https://github.com/ncdrone/rustane/commit/70320b7ada5d3b2838987a18a8a27700e31d612c) | master | Change softcap behavior, requiring semantic checks | `crates/engine/src/full_model.rs` |
| [63f2fe3](https://github.com/ncdrone/rustane/commit/63f2fe3718778cd3da8701b9ae13d12488b988b3) | master | Overlap gradient dispatch with query backward and test stale buffers | `crates/engine/src/layer.rs` |
| [1dde75a](https://github.com/ncdrone/rustane/commit/1dde75afe66eccabd64f113624f97a4fbf82577d) | master | Shift forward staging between dispatch windows | `crates/engine/src/layer.rs` |
| [34f9f1a](https://github.com/ncdrone/rustane/commit/34f9f1a0a268afdba59436943fb7e606cea45c90) | master | Replace Metal optimizer with fused CPU work | `crates/engine/src/cpu/adam.rs` |
| [05d9ea1](https://github.com/ncdrone/rustane/commit/05d9ea1aa6146df8cf92ed7e47c90c8bea9dbdb7) | master | Partition optimizer updates across threads | `crates/engine/src/full_model.rs` |
| [c2ca148](https://github.com/ncdrone/rustane/commit/c2ca1483911462cbfc90ad7e3e218b5d91fc40f9) | master | Parallelize gradient norm reduction | `crates/engine/src/full_model.rs` |
| [c4a65b2](https://github.com/ncdrone/rustane/commit/c4a65b259d6603b6dae888281415405a1e1ba183) | master | Read FFN channels only at first use | `crates/engine/src/full_model.rs` |
| [355f2c2](https://github.com/ncdrone/rustane/commit/355f2c25aeb41a1961f33836539052dce260e8f1) | master | Reschedule down projection weight gradient | `crates/engine/src/layer.rs` |
| [56c4666](https://github.com/ncdrone/rustane/commit/56c4666ea088c3a16f71c3f358bb78f5e959477e) | master | Reschedule first FFN weight gradient | `crates/engine/src/layer.rs` |
| [2d7838a](https://github.com/ncdrone/rustane/commit/2d7838a34761a583b18d39d2e69b7d30c2da550a) | master | Tune three-way optimizer split | `crates/engine/src/full_model.rs` |
| [2be0a88](https://github.com/ncdrone/rustane/commit/2be0a88b3153c84bbe5318b76667d2ba5bdb5d44) | master | Reuse cached requests in training | `crates/engine/src/bin/train.rs` |
| [041a11d](https://github.com/ncdrone/rustane/commit/041a11da69140c2630de298d422913c4219185ae) | master | Expose schedule knobs | `crates/engine/src/bin/train.rs` |
| [fd2dd56](https://github.com/ncdrone/rustane/commit/fd2dd564c703d0a8fb724b18f01a5d087750d917) | master | Scale training sweep and fix logits | `crates/engine/src/bin/train.rs` |
| [c34b61e](https://github.com/ncdrone/rustane/commit/c34b61e0dc5883873623e4d617dd599b2d551e59) | master | Probe direct ANE evaluation | `crates/engine/src/kernels/dyn_matmul.rs` |
| [2d067a5](https://github.com/ncdrone/rustane/commit/2d067a51bd83c75119ca389b2a7abc48309e4bae) | master | Track loss evolution across configurations | `crates/engine/src/model.rs` |
| [53bc310](https://github.com/ncdrone/rustane/commit/53bc3101ea4727d437b7b5089e43081b527a341e) | master | Add larger finite-loss checks | `crates/engine/tests/bench_param_sweep.rs` |
| [e3e5a8a](https://github.com/ncdrone/rustane/commit/e3e5a8aa3a71f4aff4a1910aba55d72d0fce1f37) | master | Separate results by training size | `results/2026-03-18_1830_param-sweep.md` |
| [eb5a9a4](https://github.com/ncdrone/rustane/commit/eb5a9a42b2fdf5b61b656bc72b6a1979e38d613b) | master | Probe forward-only finite outputs | `crates/engine/tests/bench_fwd_only_scale.rs` |
| [41145c1](https://github.com/ncdrone/rustane/commit/41145c17aec6b467c28a31029e179472eb98a6d7) | master | Check full training feasibility independently | `crates/engine/tests/bench_param_sweep.rs` |
| [38b93b1](https://github.com/ncdrone/rustane/commit/38b93b1e51a229f919ac9e86688ac6f5fc41f14e) | master | Pin external ANE dependency | `.gitignore` |
| [bca08ec](https://github.com/ncdrone/rustane/commit/bca08ec79369ffb5d0a2c1189f70bc7d52d051fa) | master | Integrate scaling experiments | `crates/engine/src/bin/train.rs` |
| [4fcc357](https://github.com/ncdrone/rustane/commit/4fcc357fc4fbd0805af51c1b87eb24ef12c5c23b) | side | Document training capacity | `README.md` |
| [a421b79](https://github.com/ncdrone/rustane/commit/a421b79897176a4169d59ad50f3c61d20a32ffe1) | master | Carry capacity documentation to parallel branch | `README.md` |
| [6fe2546](https://github.com/ncdrone/rustane/commit/6fe25463e0f0d7a027d9843a8e147c52d0b2e79e) | master | Integrate capacity notes | `README.md` |
| [9d822b8](https://github.com/ncdrone/rustane/commit/9d822b88d36044a76ad0a9a5722514198b5226a5) | master | Expand hardware estimates | `README.md` |
| [7f53ac6](https://github.com/ncdrone/rustane/commit/7f53ac66658939e2686479ad10e6106e7f7d69b4) | master | Integrate hardware table | `README.md` |
| [7f938ee](https://github.com/ncdrone/rustane/commit/7f938ee1579f4e9ae1c88af614f0ff41c218a844) | master | Document platform testing | `CONTRIBUTING.md` |
| [6bb9f37](https://github.com/ncdrone/rustane/commit/6bb9f3793cb9e6e149b0b18b6f16c3fea79a0883) | master | Integrate contributor guidance | `CONTRIBUTING.md` |
| [ac4dd07](https://github.com/ncdrone/rustane/commit/ac4dd074c35edbb1587c7a1225e8dadf5687db2b) | master | Package reproducible benchmark targets | `Makefile` |
| [bd9842b](https://github.com/ncdrone/rustane/commit/bd9842b1f0b39b1aa67fac022c4a73f2993e20d3) | master | Integrate benchmark commands | `Makefile` |
| [7fc0070](https://github.com/ncdrone/rustane/commit/7fc0070b5ca02556ae79e77624bd7bf282e266d7) | side | Use matrix RoPE and refresh executables | `crates/engine/src/bin/train.rs` |
| [3e1146b](https://github.com/ncdrone/rustane/commit/3e1146b8cec81abf00d9b72a0841ff7d2f867d67) | master | Explain benchmark modes | `README.md` |
| [9af4c6e](https://github.com/ncdrone/rustane/commit/9af4c6ec016bf382a9be00de91a57523f7157ba2) | side | Retune executable refresh cadence | `crates/engine/src/bin/train.rs` |
| [7e9530e](https://github.com/ncdrone/rustane/commit/7e9530e56f96ff89ab773129d8e58734e822e2bd) | side | Integrate hardware-specific training changes | `crates/engine/src/bin/train.rs` |
| [959bd24](https://github.com/ncdrone/rustane/commit/959bd24e3071494f79caeb2e6bfcc5a26a87b9ef) | master | Integrate benchmark documentation | `README.md` |
| [b32dd4f](https://github.com/ncdrone/rustane/commit/b32dd4f047b9d5686c0a1233b7225a06c823575d) | side | Support training restart and separate kernel sets | `crates/engine/src/bin/train.rs` |
| [8ac7504](https://github.com/ncdrone/rustane/commit/8ac7504f6cc676d99a63c3d4aecdd8ebb34d97f2) | master | Introduce community reporting | `crates/engine/src/bench_result.rs` |
| [80232c4](https://github.com/ncdrone/rustane/commit/80232c494adb3ee85642226054eb5f7ebbb5e67c) | master | Move backend out of tree | `leaderboard/site/index.html` |
| [ff83a8d](https://github.com/ncdrone/rustane/commit/ff83a8d54301df235937953cec5e62b2cab4ca89) | side | Integrate checkpoint and kernel changes | `crates/engine/src/bin/train.rs` |
| [c5e84a3](https://github.com/ncdrone/rustane/commit/c5e84a364982c1479d49263a315efdaa05a5dd96) | side | Split oversized fused feedforward graph | `crates/engine/src/kernels/ffn_fused.rs` |
| [f0fa1f7](https://github.com/ncdrone/rustane/commit/f0fa1f7dd7069d3db8344318e5394433fb097458) | side | Integrate decomposed FFN | `crates/engine/src/kernels/ffn_fused.rs` |
| [93044e5](https://github.com/ncdrone/rustane/commit/93044e5da9f92be97a4dc34542d65104728c30cc) | side | Scaffold routing and expert inference | `crates/expert-pager/src/lib.rs` |
| [0045778](https://github.com/ncdrone/rustane/commit/004577837337ab85bdd35f214edf3d668f8f2972) | side | Add expert cache and prefetch | `crates/expert-pager/src/convert.rs` |
| [2f2e374](https://github.com/ncdrone/rustane/commit/2f2e374823f5f01dbfc5afabeeb21c44953532e9) | side | Store compressed attention state | `crates/moe-kernels/src/lib.rs` |
| [5ec88d9](https://github.com/ncdrone/rustane/commit/5ec88d90daac2ca12b946499d881987a41f65d34) | side | Batch pipeline operations | `crates/moe-infer/src/bin/infer.rs` |
| [167e786](https://github.com/ncdrone/rustane/commit/167e786bdb615ebe29c1fc7742730ba75544c548) | side | Test low-bit palette encoding | `crates/quantize/src/lib.rs` |
| [9a568ec](https://github.com/ncdrone/rustane/commit/9a568eca5340492b9b5bac54fb4e5211225996b1) | master | Integrate reporting changes | `crates/engine/src/bench_result.rs` |
| [e51bb81](https://github.com/ncdrone/rustane/commit/e51bb810d0d23819a6aa10b597826b4bfd2ec12e) | side | Prototype tiered context and sparse attention | `crates/moe-kernels/src/lib.rs` |
| [2525b8e](https://github.com/ncdrone/rustane/commit/2525b8efdd1fb3dc320da080e4cf33d83642a942) | side | Add optimization harness | `system/optimize-infer.sh` |
| [a874757](https://github.com/ncdrone/rustane/commit/a87475751c85e636dee98b805f4df9d5dac80c5c) | side | Check quantization against real weights | `crates/moe-infer/tests/real_weights_validation.rs` |
| [78f589f](https://github.com/ncdrone/rustane/commit/78f589fd53d1721af45c897abe474aa3a37e5ad5) | side | Exercise actual routed weights | `crates/moe-infer/tests/e2e_qwen3_inference.rs` |
| [cd5a700](https://github.com/ncdrone/rustane/commit/cd5a700bee6b7f0e7e62f0442812a06448419e48) | side | Resolve safetensors dependency | `Cargo.lock` |
| [214516d](https://github.com/ncdrone/rustane/commit/214516db042ca4e9b96eb29a8f735e93c7413687) | side | Summarize MoE probes | `research/RESULTS-moe-1T.md` |
| [0e13175](https://github.com/ncdrone/rustane/commit/0e13175c84f354ce6527fb3cba10ccde16e471c8) | side | Integrate master into hardware branch | `crates/engine/src/bench_result.rs` |
| [3f144d1](https://github.com/ncdrone/rustane/commit/3f144d1efe70dc6a580df3fd1f949910780e8a61) | side | Repair benchmark output location | `crates/engine/src/bench_result.rs` |
| [fdb5d7e](https://github.com/ncdrone/rustane/commit/fdb5d7ead1415aa9fbd50a59933c4b67f66a6d7a) | side | Plan reference token comparison | `docs/superpowers/plans/2026-03-20-stage2-first-tokens.md` |
| [a021aad](https://github.com/ncdrone/rustane/commit/a021aadc13a9f6fdfa368113fb3189c57e48fe42) | side | Correct model metadata | `crates/moe-infer/src/bin/infer.rs` |
| [0f757ee](https://github.com/ncdrone/rustane/commit/0f757eeb2c5a241218b6860ad5699ef85b03108f) | side | Implement grouped attention and state updates | `crates/moe-infer/src/attention.rs` |
| [24996ba](https://github.com/ncdrone/rustane/commit/24996ba98873305f2be97bfc6c44c0d67c4aaccc) | side | Expose prompt generation | `crates/moe-infer/src/bin/infer.rs` |
| [101e289](https://github.com/ncdrone/rustane/commit/101e289c8ff3c2633a9b561f153eae2988c4446b) | side | Convert backbone and expert tensors | `scripts/convert_qwen3_moe.py` |
| [7a4804f](https://github.com/ncdrone/rustane/commit/7a4804f9c83a0c0fc38974b6b5f8bdb5b2bd3cd2) | side | Remove false dense-layer assumption | `crates/moe-infer/src/bin/infer.rs` |
| [bcb5d5f](https://github.com/ncdrone/rustane/commit/bcb5d5ff180ac9b2caaf2f0971fbc9b1558a0ebd) | side | Handle bfloat conversion | `scripts/convert_qwen3_moe.py` |
| [c179d68](https://github.com/ncdrone/rustane/commit/c179d68c7590685a38502055cfbd0ebd295ff421) | side | Group two FFN projections on device | `crates/engine/src/kernels/dyn_matmul.rs` |
| [94c1679](https://github.com/ncdrone/rustane/commit/94c167922b2879bb7814a7b434ad4ce92021a3d5) | side | Calculate sizes from shape and dtype | `crates/moe-infer/src/weights.rs` |
| [de6d2ba](https://github.com/ncdrone/rustane/commit/de6d2bad895a3be52cf7099a3d7f48b3f6a04d3f) | side | Adjust reference fixture location | `crates/moe-infer/tests/test_generation.rs` |
| [f4e7223](https://github.com/ncdrone/rustane/commit/f4e7223bd3c6f9a5223e49d210ba42100f42fd91) | side | Report token parity | `research/RESULTS-moe-1T.md` |
| [8a0b36b](https://github.com/ncdrone/rustane/commit/8a0b36b76571577fc1c62a848f2bcd129566fb66) | side | Clarify postmortem scope | `research/RESULTS-moe-1T.md` |
| [0d84c90](https://github.com/ncdrone/rustane/commit/0d84c9094e27e9bcdc83abea2b4a040aba33995c) | side | Plan accelerator placement | `docs/superpowers/plans/2026-03-20-stage3-ane-first-inference.md` |
| [3fe70b0](https://github.com/ncdrone/rustane/commit/3fe70b0e8975fc037fa4bb3f05dbe78ae79ab075) | side | Use BLAS attention and GPU GEMV | `crates/moe-infer/src/attention.rs` |
| [3dc9c16](https://github.com/ncdrone/rustane/commit/3dc9c1667c13059ab865bdb15c5f61a24c2cb9c2) | side | Factor scales before fused multiply-add | `crates/moe-kernels/src/dequant.rs` |
| [0ce7326](https://github.com/ncdrone/rustane/commit/0ce7326df77ffbff0528c66f97af3aa7fd110ab1) | side | Reuse Metal storage and convert earlier | `crates/moe-infer/src/attention.rs` |
| [9256bc5](https://github.com/ncdrone/rustane/commit/9256bc59dd9a6fdc4698d44b293347a1ab7b83da) | side | Separate prompt and decode costs | `crates/moe-infer/src/bin/infer.rs` |
| [2541b68](https://github.com/ncdrone/rustane/commit/2541b68ca599611a1cf978c6a1c3bf9196f9396f) | side | Batch attention projection work for prefill | `crates/moe-infer/src/attention.rs` |
| [0ecf93b](https://github.com/ncdrone/rustane/commit/0ecf93bdcea15efc3d22947e2748e8b28aa52ea3) | side | Record combined inference changes | `research/RESULTS-moe-1T.md` |
| [8d21209](https://github.com/ncdrone/rustane/commit/8d21209cb7c91ab162ad6e700d785f32e8eb47fe) | side | Time individual decode layers | `crates/moe-infer/src/generate.rs` |
| [13af373](https://github.com/ncdrone/rustane/commit/13af37382c8564a83f22b149453be4a660cb7a57) | side | Isolate submission overhead | `crates/moe-infer/tests/bench_metal_dispatch_latency.rs` |
| [e787917](https://github.com/ncdrone/rustane/commit/e7879176fac40aa5338e2adebefb5e6b9151b495) | side | Benchmark matrix multiplication for output projection | `crates/moe-infer/src/blas.rs` |
| [43d17da](https://github.com/ncdrone/rustane/commit/43d17da2e859671f22c098ca108c3649ca27edd4) | side | Tune rows per GPU workgroup | `crates/moe-kernels/src/dequant.rs` |
| [512aaf6](https://github.com/ncdrone/rustane/commit/512aaf6156f96e8497f2b7511f26ffcdb23f51c7) | side | Fuse paired projections and activation | `crates/moe-infer/src/generate.rs` |
| [709131c](https://github.com/ncdrone/rustane/commit/709131cc75a503632aa19bbc3d14b5e75086847c) | side | Share temporary buffers and submission | `crates/moe-infer/src/generate.rs` |
| [b478a61](https://github.com/ncdrone/rustane/commit/b478a618bf3a90d3fdc61a24ab4b0a072fdabc60) | side | Batch prompt output projection | `crates/moe-infer/src/generate.rs` |
| [13a3379](https://github.com/ncdrone/rustane/commit/13a337942a1d2a987edaf1a2ebe11efca58eb8d5) | side | Invoke cached execution directly | `crates/moe-infer/src/generate.rs` |
| [8b11a06](https://github.com/ncdrone/rustane/commit/8b11a065c0343b164acebb8bfe25218124ccbc6f) | side | Review stage results and open work | `research/RESULTS-moe-1T.md` |
| [5a34469](https://github.com/ncdrone/rustane/commit/5a34469d44ca0f42a94404f36b6a3f0773620a04) | side | Describe optimization tooling | `docs/superpowers/specs/2026-03-21-auto-infer-design.md` |
| [439a6c6](https://github.com/ncdrone/rustane/commit/439a6c602f0d304aee8ff5506b0edc25530d18b1) | side | Design latent attention scaling | `research/mla-1t/00-external-research-prompt.md` |
| [63e70d8](https://github.com/ncdrone/rustane/commit/63e70d80ea62d3f63f8dd92033d09bd06ba0e0da) | side | Implement automated inference loop | `system/experiments-infer.tsv` |
| [3cb3030](https://github.com/ncdrone/rustane/commit/3cb30309eee2fe9b76064ccc5f3b1b2ac5cb2d59) | side | Plan smaller MLA validation | `docs/superpowers/plans/2026-03-21-mla-deepseek-v2-lite.md` |
| [48484ea](https://github.com/ncdrone/rustane/commit/48484ea6230df472d8dd9455defcb1d1ca3e36d5) | side | Correct latent normalization plan | `docs/superpowers/plans/2026-03-21-mla-deepseek-v2-lite.md` |
| [40f9afd](https://github.com/ncdrone/rustane/commit/40f9afda78bcd30d9646322a60ce38f5f0d02e5f) | side | Select FFN splits and reuse cached state | `crates/engine/src/kernels/ffn_down_res.rs` |
| [5e39164](https://github.com/ncdrone/rustane/commit/5e39164c7d3d0aed2e94b4920c0bddad08140f19) | side | Configure MLA and reference conversion | `crates/moe-infer/src/config.rs` |
| [43df5f1](https://github.com/ncdrone/rustane/commit/43df5f1fc56d48fedbe7a7b5ab4ee6599dce7461) | side | Implement absorbed attention with scaled rotary positions | `crates/moe-infer/src/lib.rs` |
| [8c9af02](https://github.com/ncdrone/rustane/commit/8c9af0223fe1f2d76eef7d7583583fd804dde9dd) | side | Compare intermediate attention tensors | `crates/moe-infer/tests/test_mla_attention.rs` |
| [2830013](https://github.com/ncdrone/rustane/commit/2830013ecc1a59b671d186866e75b3b45176b2b2) | side | Convert weights in Rust | `crates/moe-infer/src/bin/convert_deepseek.rs` |
| [c9792d7](https://github.com/ncdrone/rustane/commit/c9792d7e83b28c479f67c4ca2edd6d202d1b202d) | side | Load latent projections | `crates/moe-infer/src/weights.rs` |
| [dc738ce](https://github.com/ncdrone/rustane/commit/dc738ce4e9e7e85d49f744591110afb1949e8f65) | side | Implement latent model generation | `crates/moe-infer/src/generate_v2.rs` |
| [07d332c](https://github.com/ncdrone/rustane/commit/07d332c68a206e861248337207962dc1dfc18d68) | side | Compare generation against reference | `crates/moe-infer/tests/test_v2_lite_generation.rs` |
| [8c1e5a4](https://github.com/ncdrone/rustane/commit/8c1e5a4e31fc3bac0f499abf27b694f94ebd65b3) | side | Extend low-rank query and routing | `crates/moe-infer/src/generate_v2.rs` |
| [a6ee8e7](https://github.com/ncdrone/rustane/commit/a6ee8e79921d1774a657ede5a7b63f16d3eb1121) | side | Repair benchmark and generation path | `crates/moe-infer/src/blas.rs` |
| [3935da9](https://github.com/ncdrone/rustane/commit/3935da907cd924b1646902f33df31969b06fdbbd) | side | Validate intermediate tensors through logits | `crates/moe-infer/tests/test_mla_layer_divergence.rs` |
| [a32ab0c](https://github.com/ncdrone/rustane/commit/a32ab0c9635070ef56aad0c18e47a3dc840b0fea) | side | Document failure localization | `research/mla-1t/model-comparison.md` |
| [1078877](https://github.com/ncdrone/rustane/commit/1078877fa282ccc67b0b5eface0422e607b4cb75) | side | Shrink forward-only workspace | `crates/engine/src/full_model.rs` |
| [4924bc2](https://github.com/ncdrone/rustane/commit/4924bc2fd10e9423a1b52df452659110ad175bf6) | side | Refresh dependency resolution | `Cargo.lock` |
| [a48bdf2](https://github.com/ncdrone/rustane/commit/a48bdf22d54c1eb5bc40ada757564e9e0ee4f67a) | side | Extend large training runs | `crates/engine/tests/bench_param_sweep.rs` |
| [082be48](https://github.com/ncdrone/rustane/commit/082be485cae6d5a3e137762adb205d7cfb5280a3) | side | Probe forward-only memory ceiling | `crates/engine/tests/bench_fwd_only_scale.rs` |
| [851e6c0](https://github.com/ncdrone/rustane/commit/851e6c0118d8875e27b8417f7e750c0e14c15417) | side | Plan out-of-core deployment | `docs/superpowers/plans/2026-03-21-deepseek-v3-execution.md` |
| [46223b6](https://github.com/ncdrone/rustane/commit/46223b6b34423612a6aa57465edf059213739e3f) | side | Integrate benchmark path correction | `crates/engine/src/bench_result.rs` |
| [e9cbf03](https://github.com/ncdrone/rustane/commit/e9cbf0300df82352b37794da8a59a6a837542fa3) | side | Integrate FFN execution changes | `crates/engine/src/full_model.rs` |
| [9da3697](https://github.com/ncdrone/rustane/commit/9da369799bd6c86115c94e3d071eb25db57e8373) | side | Borrow layer tensors instead of cloning | `crates/moe-infer/src/generate_v2.rs` |
| [6bb57e1](https://github.com/ncdrone/rustane/commit/6bb57e11095a9dec73eecc221abb34610d77266a) | side | Overlap expansion with computation | `crates/moe-infer/src/generate_v2.rs` |
| [a0c986a](https://github.com/ncdrone/rustane/commit/a0c986a8cc2d274e7088d102bf056b3a218cecda) | side | Parallelize half conversion | `crates/moe-infer/src/generate_v2.rs` |
| [676e5f5](https://github.com/ncdrone/rustane/commit/676e5f51984d827a16104f8acf1117a2776c08fa) | side | Reuse two conversion buffers | `crates/moe-infer/src/generate_v2.rs` |
| [c48dcb0](https://github.com/ncdrone/rustane/commit/c48dcb069c10b6c47ec3e4f93d58bdca350f5546) | side | Simplify to a single buffer | `crates/moe-infer/src/generate_v2.rs` |
| [9a5e7b9](https://github.com/ncdrone/rustane/commit/9a5e7b95d2bac33989c0151276e7e9c388b62199) | side | Advise and warm mappings | `crates/moe-infer/src/generate_v2.rs` |
| [437f7e7](https://github.com/ncdrone/rustane/commit/437f7e7af4dd757e81f341f9579e064f4cca63c0) | side | Restructure conversion for SIMD | `crates/moe-infer/src/generate_v2.rs` |
| [bc77037](https://github.com/ncdrone/rustane/commit/bc77037da5a97b354295ce58fff19dd981f96a17) | side | Time conversion separately | `crates/moe-infer/src/generate_v2.rs` |
| [277d88b](https://github.com/ncdrone/rustane/commit/277d88b3a5dd7cf058a0c9b89002b873c1dc2349) | side | Read experts by offset | `crates/expert-pager/src/lib.rs` |
| [6c6e65e](https://github.com/ncdrone/rustane/commit/6c6e65e4f23bb6040d9474585e18ee77ca6f3d0a) | side | Parallelize contiguous conversion chunks | `crates/moe-infer/src/generate_v2.rs` |
| [96ea20d](https://github.com/ncdrone/rustane/commit/96ea20d11b264b9b2c67e592d2f1a4ceb15e8be3) | side | Increase outstanding expert reads | `crates/moe-infer/src/generate_v2.rs` |
| [7031911](https://github.com/ncdrone/rustane/commit/7031911c62669ab33d6d673cbb6cb8b150bf8cab) | side | Retain staging allocation | `crates/moe-infer/src/generate_v2.rs` |
| [6af381b](https://github.com/ncdrone/rustane/commit/6af381b8265de73696ab226a57a38fa071949d58) | side | Pipeline next-layer conversion | `crates/moe-infer/src/generate_v2.rs` |
| [2d47877](https://github.com/ncdrone/rustane/commit/2d47877cce74d65c9ff974e6a715ea94d2e2d726) | side | Feed first layer through worker | `crates/moe-infer/src/generate_v2.rs` |
| [bf22b63](https://github.com/ncdrone/rustane/commit/bf22b631985598a1d49ad94c61ef314f2f0313bf) | side | Try serial expert loading | `crates/moe-infer/src/generate_v2.rs` |
| [0fbdc54](https://github.com/ncdrone/rustane/commit/0fbdc54a34dfa9d7d3507138c281ed0d54ad59e2) | side | Restore concurrent reads | `crates/moe-infer/src/generate_v2.rs` |
| [a9b85b5](https://github.com/ncdrone/rustane/commit/a9b85b51161e2dbc17b47b80d30981c0c520d3da) | side | Pin backbone mappings | `crates/moe-infer/src/generate_v2.rs` |
| [1894077](https://github.com/ncdrone/rustane/commit/18940776300dfc5e6bdf8ea29130f62e8b16487b) | side | Recover read queue depth | `crates/moe-infer/src/generate_v2.rs` |
| [801475a](https://github.com/ncdrone/rustane/commit/801475ad6405a7b38a665e166eab8913522fd65a) | side | Return to sequential decode | `crates/moe-infer/src/generate_v2.rs` |
| [c9c0585](https://github.com/ncdrone/rustane/commit/c9c058585bd4aaccec4b055246dc93a197e5fd32) | side | Read directly into disjoint staging spans | `crates/expert-pager/src/loader.rs` |
| [7e0d54e](https://github.com/ncdrone/rustane/commit/7e0d54e08dfca6796bff1ca97d72f6992f6c31d0) | side | Try half-weight matrix-vector multiply | `crates/moe-infer/src/blas.rs` |
| [59d1805](https://github.com/ncdrone/rustane/commit/59d1805010f2e3f115175713759397302c124f24) | side | Restore expanded BLAS route | `crates/moe-infer/src/generate_v2.rs` |
| [b1cac43](https://github.com/ncdrone/rustane/commit/b1cac43ea403f17607de7461b8d82cdd0deda6b2) | side | Collect comparative experiments | `system/experiments-infer.tsv` |
| [10aa90f](https://github.com/ncdrone/rustane/commit/10aa90f39f5af4f5b632dbb9fdb9e87779a722e9) | side | Consolidate conversion and loading | `crates/expert-pager/src/pool.rs` |
| [6a83e31](https://github.com/ncdrone/rustane/commit/6a83e31cf8f2a43dcdc4e920ad9b9a2a002e5b17) | side | Review serialization regression | `research/POST-MORTEM-v3-phase1.md` |
| [e43d7bb](https://github.com/ncdrone/rustane/commit/e43d7bbd4b384a19bc38ce349149c3e2e306beed) | side | Audit bottlenecks by subsystem | `research/AUDIT-v3-phase1-to-10toks.md` |
| [5f50acf](https://github.com/ncdrone/rustane/commit/5f50acf7d2bb74e3ac45edfe6cd54b3c67970b7a) | side | Budget projected bandwidth | `system/v3-10tps-architecture.md` |
| [eaba679](https://github.com/ncdrone/rustane/commit/eaba67959dd036ac3a930938ddc25a61115772d8) | side | Coordinate repeated experiments | `system/experiments-v3.tsv` |
| [2502bd6](https://github.com/ncdrone/rustane/commit/2502bd67e528fe16df2ea25ef6cba8271779d19c) | side | Widen halves using vector instructions | `crates/moe-infer/src/generate_v2.rs` |
| [ed4ece5](https://github.com/ncdrone/rustane/commit/ed4ece510d3e78a425039f760e524829fca8b8b8) | side | Review preconversion and MLA alternatives | `crates/moe-infer/tests/auto_manual_vs_blas_mla.rs` |
| [a8836fc](https://github.com/ncdrone/rustane/commit/a8836fc1d719aabd45bc2d5125552db1518cce41) | side | Reintroduce overlapping conversion | `crates/moe-infer/src/generate_v2.rs` |
| [0e57c2a](https://github.com/ncdrone/rustane/commit/0e57c2aed9f287a73f8f1c98d01c11323e4d4fb7) | side | Record attention batching trial | `system/experiments-v3.tsv` |
| [5aaf271](https://github.com/ncdrone/rustane/commit/5aaf2713cc02a7b88cf087133bddddb6a5085fe2) | side | Record direct half trial | `system/experiments-v3.tsv` |
| [4986fc6](https://github.com/ncdrone/rustane/commit/4986fc6e77e47693f3c8122fe3d750873c4a89ed) | side | Record normalization allocation trial | `system/experiments-v3.tsv` |
| [d924502](https://github.com/ncdrone/rustane/commit/d924502871c74f656923d44f8de2d50399efb93f) | side | Hide expert reads behind shared FFN | `crates/moe-infer/src/generate_v2.rs` |
| [a204dbb](https://github.com/ncdrone/rustane/commit/a204dbb5b7ff1ca40b40bc1809afeab9a351c34b) | side | Move conversion into FFN window | `crates/moe-infer/src/generate_v2.rs` |
| [de3f190](https://github.com/ncdrone/rustane/commit/de3f190735c3cf6df2a8e51684392b0c9f826647) | side | Share experiment state | `system/optimize-v3.sh` |
| [e161367](https://github.com/ncdrone/rustane/commit/e161367d7d503548c8e1b12c8d26d061a307bcd9) | side | Avoid broad process termination | `system/optimize-v3.sh` |
| [51d4bb1](https://github.com/ncdrone/rustane/commit/51d4bb18154c4b6d8f2a3982bef7209ecf91d0c4) | side | Correct worktree promotion | `system/optimize-v3.sh` |
| [56c467a](https://github.com/ncdrone/rustane/commit/56c467a08980cdca9a0485af655e7a611cc73aa2) | side | Integrate tuning harness | `system/optimize-v3.sh` |
| [23eb25c](https://github.com/ncdrone/rustane/commit/23eb25ca48facdec86d64ca3575c00c50d038636) | side | Collect branch measurements | `system/experiments-v3.tsv` |
| [a77d146](https://github.com/ncdrone/rustane/commit/a77d146ba1cd0a362a19b8bc448364ddd04ae33e) | side | Document result persistence | `system/system-lessons.md` |
| [b44a475](https://github.com/ncdrone/rustane/commit/b44a475eb79ceb44c4bcbdef2fa68da5f5d81186) | side | Track optimization plan | `system/v3-phase2-optimize.md` |
| [23fc18f](https://github.com/ncdrone/rustane/commit/23fc18fe20dc0239ea43a116913dd2f76813e952) | side | Metal and conversion overlap was neutral | `system/experiments-v3.tsv` |
| [7c149bb](https://github.com/ncdrone/rustane/commit/7c149bb5dc9024488261f2474c78271e075de0eb) | side | Per-head CPU concurrency was neutral | `system/experiments-v3.tsv` |
| [4e2881a](https://github.com/ncdrone/rustane/commit/4e2881a6972e0576e3c2cb684f6151ee7b46fe28) | side | Early first-layer conversion failed to help | `system/experiments-v3.tsv` |
| [71614a5](https://github.com/ncdrone/rustane/commit/71614a59b7a117a4257a93aaef5129ae905cd632) | side | Parallel gate and up failed to help | `system/experiments-v3.tsv` |
| [be14924](https://github.com/ncdrone/rustane/commit/be149240ada2e011e942b77323d95d2fd469a6c1) | side | Roll back parallel output projection | `system/experiments-v3.tsv` |
| [1d7be9e](https://github.com/ncdrone/rustane/commit/1d7be9efe49ede1ce78de1a0e8498f00f921c768) | side | Caching one layer was insufficient | `system/experiments-v3.tsv` |
| [5623b1d](https://github.com/ncdrone/rustane/commit/5623b1dc41364f8780b57d6338ea17e2daddadb8) | side | Discard mapped half output path | `crates/moe-infer/src/blas.rs` |
| [cc0c232](https://github.com/ncdrone/rustane/commit/cc0c232a95513f6575d2d8a8d9b37058724f6f1c) | side | Gate experiments by category | `system/experiments-v3.tsv` |
| [69aca7e](https://github.com/ncdrone/rustane/commit/69aca7ed4dce2539fc3dfab413c001a34ebeb0e2) | side | Keep dense layers converted | `crates/moe-infer/src/generate_v2.rs` |
| [93908b9](https://github.com/ncdrone/rustane/commit/93908b921d6e89ffd285cdbad4dabd85d79ea5aa) | side | Expose attention component timing | `crates/moe-infer/src/mla_attention.rs` |
| [fcaa603](https://github.com/ncdrone/rustane/commit/fcaa6034b1323801793dee5d99c0b1e24db83377) | side | Larger alignment alone did not help | `system/experiments-v3.tsv` |
| [6e041e9](https://github.com/ncdrone/rustane/commit/6e041e9340a109deca4c172b59b2de9986516836) | side | Batch score and value products | `crates/moe-infer/src/blas.rs` |
| [1cf9494](https://github.com/ncdrone/rustane/commit/1cf9494405e7eb4fa0b9cf9f10e4413ec88b3d6f) | side | Review half storage tradeoffs | `system/v3-gossip.md` |
| [1763449](https://github.com/ncdrone/rustane/commit/17634492638d077ff3990c358db90f19eb52d71e) | side | Preconverting small weights was neutral | `system/experiments-v3.tsv` |
| [0f230e4](https://github.com/ncdrone/rustane/commit/0f230e4b18beb802694c082f446a2d64bbe92ff5) | side | Simulate expert hit rates | `crates/moe-infer/src/generate_v2.rs` |
| [de719ee](https://github.com/ncdrone/rustane/commit/de719ee0f0385ae9d5171c80e755777a0b754e14) | side | Overlapping vocabulary projection was neutral | `system/experiments-v3.tsv` |
| [66f761e](https://github.com/ncdrone/rustane/commit/66f761e040c20657a45a6b47ed1e81e0f68c5be8) | side | Revert gate batching with copy cost | `system/experiments-v3.tsv` |
| [3412a0d](https://github.com/ncdrone/rustane/commit/3412a0d316898be41ab55d7e6281cde0771ab7d2) | side | Revert isolated GPU projection | `system/experiments-v3.tsv` |
| [aa377a6](https://github.com/ncdrone/rustane/commit/aa377a62aa8993c4e21bc110041510502e3c4363) | side | Plan architecture changes | `system/experiments-v3.tsv` |
| [559547b](https://github.com/ncdrone/rustane/commit/559547b6f0d5d88e849cae7f7cf2e44afb9b6ab8) | side | Reusing attention scratch was neutral | `system/experiments-v3.tsv` |
| [9f5af00](https://github.com/ncdrone/rustane/commit/9f5af0047fd36e8c2e007024e5ec2c02145cdec7) | side | Collect exploratory ANE implementation notes | `results/ane_host_2026-03-22/README.md` |
| [b64e9b0](https://github.com/ncdrone/rustane/commit/b64e9b00abe3772f32497dd5e579744eba73719a) | side | Normalization gain fell below noise | `system/experiments-v3.tsv` |
| [b85c4c3](https://github.com/ncdrone/rustane/commit/b85c4c3788c9debf2ac6d47091f0e0a3faa936cf) | side | Search iteration 30 records exhaustion without a new optimization | `system/experiments-v3.tsv` |
| [900d36b](https://github.com/ncdrone/rustane/commit/900d36b90f0ca9dffb614530ff758155ffe8dc07) | side | Search iteration 31 records exhaustion without a new optimization | `system/experiments-v3.tsv` |
| [902c6aa](https://github.com/ncdrone/rustane/commit/902c6aa66417a6b4b31352e54fe26f4972ba394a) | side | Search iteration 32 records exhaustion without a new optimization | `system/experiments-v3.tsv` |
| [2f14373](https://github.com/ncdrone/rustane/commit/2f14373def2a9921224329e62ad2025087654b0f) | side | Search iteration 33 records exhaustion without a new optimization | `system/experiments-v3.tsv` |
| [95835bd](https://github.com/ncdrone/rustane/commit/95835bd8dc6d94dbad443d4d15acf92807457600) | side | Search iteration 34 records exhaustion without a new optimization | `system/experiments-v3.tsv` |
| [0e9a718](https://github.com/ncdrone/rustane/commit/0e9a718b7d467a93d1d1bb2a4a90da6b65d5286e) | side | Search iteration 35 records exhaustion without a new optimization | `system/experiments-v3.tsv` |
| [8617336](https://github.com/ncdrone/rustane/commit/86173369d3b20f29ba73a88501dcf230b9ebae5c) | side | Search iteration 36 records exhaustion without a new optimization | `system/experiments-v3.tsv` |
| [0cfec28](https://github.com/ncdrone/rustane/commit/0cfec283e7385714de369e7dc9112aa0680fb806) | side | Search iteration 37 records exhaustion without a new optimization | `system/experiments-v3.tsv` |
| [bd905cf](https://github.com/ncdrone/rustane/commit/bd905cf954fa1e89fcd0089f7fa8cc9a5a5e9b68) | side | Search iteration 38 records exhaustion without a new optimization | `system/experiments-v3.tsv` |
| [e2b9fb6](https://github.com/ncdrone/rustane/commit/e2b9fb6972bb496376233c18f801c01dfe1c6362) | side | Search iteration 39 records exhaustion without a new optimization | `system/experiments-v3.tsv` |
| [041c70a](https://github.com/ncdrone/rustane/commit/041c70a419475c9b30cb74c9a78b035f7f464526) | side | Search iteration 40 records exhaustion without a new optimization | `system/experiments-v3.tsv` |
| [5d00ebb](https://github.com/ncdrone/rustane/commit/5d00ebb46be98149181eb52df79599f0cdd818df) | side | Search iteration 41 records exhaustion without a new optimization | `system/experiments-v3.tsv` |
| [4bba056](https://github.com/ncdrone/rustane/commit/4bba056fe8077d8bcb143e48c73b6cc4ed2ed7cd) | side | Search iteration 42 records exhaustion without a new optimization | `system/experiments-v3.tsv` |
| [52099d0](https://github.com/ncdrone/rustane/commit/52099d05c22234f7bdc4fe43aec4d5ec27905e90) | side | Search iteration 43 records exhaustion without a new optimization | `system/experiments-v3.tsv` |
| [e863794](https://github.com/ncdrone/rustane/commit/e863794baf9ae85726be68bbfd8d15f4d0cda389) | side | Search iteration 44 records exhaustion without a new optimization | `system/experiments-v3.tsv` |
| [6a7e511](https://github.com/ncdrone/rustane/commit/6a7e51131cac20d083d23512c07e23407023c458) | side | Search iteration 45 records exhaustion without a new optimization | `system/experiments-v3.tsv` |
| [fa688af](https://github.com/ncdrone/rustane/commit/fa688af0cacde146b1f0ca07b605372163433533) | side | Search iteration 46 records exhaustion without a new optimization | `system/experiments-v3.tsv` |
| [892dca3](https://github.com/ncdrone/rustane/commit/892dca34141493738dd241e91138e0ad91bfff7a) | side | Search iteration 47 records exhaustion without a new optimization | `system/experiments-v3.tsv` |
| [7cc6083](https://github.com/ncdrone/rustane/commit/7cc6083bca5022f5eeae10fbd0d66608d1ea8cde) | side | Search iteration 48 records exhaustion without a new optimization | `system/experiments-v3.tsv` |
| [66b2eb2](https://github.com/ncdrone/rustane/commit/66b2eb2dcc5ebec86bedeac725b78fcfa82ad4e0) | side | Search iteration 49 records exhaustion without a new optimization | `system/experiments-v3.tsv` |
| [d356475](https://github.com/ncdrone/rustane/commit/d35647568149dcc353abe486a34d6690d02d4b98) | side | Search iteration 50 records exhaustion without a new optimization | `system/experiments-v3.tsv` |
| [64561be](https://github.com/ncdrone/rustane/commit/64561be6b6bd41c736106c74075737c361e3d558) | side | Search iteration 51 records exhaustion without a new optimization | `system/experiments-v3.tsv` |
| [21ef2ba](https://github.com/ncdrone/rustane/commit/21ef2baec5f18a29cda31f117bc0b8c199f6b892) | side | Search iteration 52 records exhaustion without a new optimization | `system/experiments-v3.tsv` |
| [55993fe](https://github.com/ncdrone/rustane/commit/55993fe7a2d015f5ec71742518312b7bf542dd4f) | side | Search iteration 53 records exhaustion without a new optimization | `system/experiments-v3.tsv` |
| [422aa8b](https://github.com/ncdrone/rustane/commit/422aa8b98ea451d3def425a6b7d5a5530b5714d5) | side | Search iteration 54 records exhaustion without a new optimization | `system/experiments-v3.tsv` |
| [48540b9](https://github.com/ncdrone/rustane/commit/48540b9e5940908b59bd4aa5dd68f8cd937b16ea) | side | Search iteration 55 records exhaustion without a new optimization | `system/experiments-v3.tsv` |
| [1666809](https://github.com/ncdrone/rustane/commit/1666809bef8a84a95acc78ba1eb3ddd32fdd1713) | side | Search iteration 56 records exhaustion without a new optimization | `system/experiments-v3.tsv` |
| [7b2b940](https://github.com/ncdrone/rustane/commit/7b2b9407236799b896ce4c0845bbb50ad768b371) | side | Search iteration 57 records exhaustion without a new optimization | `system/experiments-v3.tsv` |
| [affd892](https://github.com/ncdrone/rustane/commit/affd892afdced56fe530e68efa68cbb0769dff69) | side | Search iteration 58 records exhaustion without a new optimization | `system/experiments-v3.tsv` |
| [e2f476e](https://github.com/ncdrone/rustane/commit/e2f476eeae6f643dac101a41bf2de7ea1f0d23f6) | side | Search iteration 59 records exhaustion without a new optimization | `system/experiments-v3.tsv` |
| [fdfaa86](https://github.com/ncdrone/rustane/commit/fdfaa86c9c0f5ee55eca7cf7f17efbfe9e1e441b) | side | Search iteration 60 records exhaustion without a new optimization | `system/experiments-v3.tsv` |
| [43a5acb](https://github.com/ncdrone/rustane/commit/43a5acb72a3e07d8f180cf01795cd98ba1c9634a) | side | Search iteration 61 records exhaustion without a new optimization | `system/experiments-v3.tsv` |
| [c89536e](https://github.com/ncdrone/rustane/commit/c89536eb54aebeaf99e68b7fa7b156d5988d7d7a) | side | Search iteration 62 records exhaustion without a new optimization | `system/experiments-v3.tsv` |
| [beaf222](https://github.com/ncdrone/rustane/commit/beaf222cef78cd999dee162ac6d1ef11a081d55c) | side | Remove stop verdict from control loop | `system/optimize-v3.sh` |
| [a47b5cc](https://github.com/ncdrone/rustane/commit/a47b5cc95e84b15fa0d3e0e02c610f16458f7da8) | side | Record another stalled search | `system/experiments-v3.tsv` |
| [6f6d409](https://github.com/ncdrone/rustane/commit/6f6d4092a01a2bb789602319efadfdeaf999c777) | side | Integrate runner recovery | `system/optimize-v3.sh` |
| [30b0f88](https://github.com/ncdrone/rustane/commit/30b0f88146f9c54d4df4214e73c9942460d6cd5e) | side | Extend exploratory compiler observations | `results/ane_host_2026-03-22/README.md` |
| [0ddf0c1](https://github.com/ncdrone/rustane/commit/0ddf0c11f202cf7b51c17cbbb5a291fb55def6d6) | side | Routing SAXPY was neutral | `system/experiments-v3.tsv` |
| [7ae1c9c](https://github.com/ncdrone/rustane/commit/7ae1c9cde0375ebf3f715b76c4b45754f4ce2fd2) | side | Skipping unused query work was neutral | `system/experiments-v3.tsv` |
| [3458242](https://github.com/ncdrone/rustane/commit/3458242c03c8feff57639ea894d4bf52e13541f7) | side | Map compiler stages | `results/ane_host_2026-03-22/ane_architecture_writeup_after_round_16.md` |
| [8e6d58c](https://github.com/ncdrone/rustane/commit/8e6d58cbb20e7c7908f00f0d567b61fe2f41b843) | side | Caching constant buffers was neutral here | `system/experiments-v3.tsv` |
| [bdfefac](https://github.com/ncdrone/rustane/commit/bdfefacb1600d378f48bcf86c9833234f67f2a46) | side | Roll back GPU shared expert | `system/experiments-v3.tsv` |
| [64a8137](https://github.com/ncdrone/rustane/commit/64a813725673ac7b8846e936fb8a50d682ba40c6) | side | Shared cache adjustment showed no speed gain | `system/experiments-v3.tsv` |
| [61c809e](https://github.com/ncdrone/rustane/commit/61c809e2a6cb32d01e0e5245bf921494a833f596) | side | GPU FFN overlap showed no gain | `system/experiments-v3.tsv` |
| [3f753b8](https://github.com/ncdrone/rustane/commit/3f753b8560eec05b165e1d3f31f8bbea39d97dd7) | side | Revert smaller workgroups | `system/experiments-v3.tsv` |
| [8349668](https://github.com/ncdrone/rustane/commit/8349668d7bcc7eefa179575058a3ca501325fa92) | side | Document request dispatch internals | `results/ane_host_2026-03-22/README.md` |
| [b104c0e](https://github.com/ncdrone/rustane/commit/b104c0e441aa425ba187a962b664191394c503fe) | side | Warmup weight concatenation showed no gain | `system/experiments-v3.tsv` |
| [c150581](https://github.com/ncdrone/rustane/commit/c150581ac7e874ba50b2e2aacb9e8f09fbd78c0b) | side | Score scaling fusion showed no gain | `system/experiments-v3.tsv` |
| [16e5bbc](https://github.com/ncdrone/rustane/commit/16e5bbc4bcaff1ba15dd374e728c1bccc571e175) | side | Single-row output GEMM was neutral here | `system/experiments-v3.tsv` |
| [fa60139](https://github.com/ncdrone/rustane/commit/fa60139c80fe24e03e0c79cc1cace52d21ebdcb2) | side | Vector SiLU showed no gain | `system/experiments-v3.tsv` |
| [f5642cb](https://github.com/ncdrone/rustane/commit/f5642cb10f4b41c9ad36f49e9c18bd03ff553d7a) | side | Synchronize trial records | `system/experiments-v3.tsv` |
| [fe9696c](https://github.com/ncdrone/rustane/commit/fe9696cc5bfe4936221e5a5b0d75b132eb8268aa) | side | Integrate tested V3 paths | `crates/moe-infer/src/blas.rs` |
| [a8fb8e0](https://github.com/ncdrone/rustane/commit/a8fb8e0fe4bd0420660d93179087a2cccafa9fc5) | side | Convert larger routed model | `crates/moe-infer/src/bin/convert_k2.rs` |
| [58cf7a3](https://github.com/ncdrone/rustane/commit/58cf7a3c4bd20577565241f8f1fd61728573dd8b) | side | Configure routing and rotary scaling | `crates/moe-router/src/lib.rs` |
| [f0d641f](https://github.com/ncdrone/rustane/commit/f0d641fe8398e21f91d78212f4ef5cdc065e7363) | side | Log expected tensor extents | `crates/moe-infer/src/weights.rs` |
| [bb08fa1](https://github.com/ncdrone/rustane/commit/bb08fa1fa65b2a34e8a01824046b5ba7896828e3) | side | Check expert file lengths | `crates/moe-infer/src/generate_v2.rs` |
| [3f4f717](https://github.com/ncdrone/rustane/commit/3f4f717b2142afe0d3e2f8af9befac5898cfb0dc) | side | Adjust ingestion for first-token test | `crates/moe-infer/src/generate_v2.rs` |
| [525cbc8](https://github.com/ncdrone/rustane/commit/525cbc876cd94543d84bb18a5732f4306a21b55c) | side | Restore multistream work | `crates/engine/src/bin/train.rs` |
| [b40bebc](https://github.com/ncdrone/rustane/commit/b40bebc1a61a420fcf5529020b60f84fce3e3a78) | side | Isolate failed forward runs | `crates/engine/src/bin/theory_runner.rs` |
| [fec8093](https://github.com/ncdrone/rustane/commit/fec8093e370728830ca10323eb0a8a1f2269adb1) | side | Set up model-specific optimizer | `crates/moe-infer/tests/bench_k2_tok_per_sec.rs` |
| [d139ed2](https://github.com/ncdrone/rustane/commit/d139ed231aa7b715ae5d4a586ccc423997e5786e) | side | Correct expert I/O selection | `crates/moe-infer/src/generate_v2.rs` |
| [96c5abe](https://github.com/ncdrone/rustane/commit/96c5abe3ca3e3b1bb01b69997b84afa572f81e0a) | side | Preserve shared contribution after thread join | `crates/moe-infer/src/generate_v2.rs` |
| [6a160fa](https://github.com/ncdrone/rustane/commit/6a160fac0cb401961bb3d6d4d7abdc7433e081ab) | side | Refresh experiment context | `AGENTS-K2.md` |
| [06afdd0](https://github.com/ncdrone/rustane/commit/06afdd0504c6a822c03a059a211e613d5d8297f7) | side | Attempt direct half decoding | `crates/moe-infer/src/generate_v2.rs` |
| [36e73ed](https://github.com/ncdrone/rustane/commit/36e73ed7086447b2c550f69c7fae736a974daaaf) | side | Undo slower half path | `crates/moe-infer/src/blas.rs` |
| [3bed6b9](https://github.com/ncdrone/rustane/commit/3bed6b922999cd37531b6d4e87daee76d34e4f42) | side | Review submission alternatives | `research/K2-DEEP-DIVE-2026-03-23.md` |
| [b22d7a3](https://github.com/ncdrone/rustane/commit/b22d7a32cd085461180eac1c570e29f310ae0ecf) | side | Time FFN accumulation | `crates/moe-infer/src/generate_v2.rs` |
| [d840bae](https://github.com/ncdrone/rustane/commit/d840baefbc325b9dd9a6f9489e3ec18f3524e06e) | side | Concurrent vocabulary projection was neutral | `system/experiments-k2.tsv` |
| [7bdfdbd](https://github.com/ncdrone/rustane/commit/7bdfdbd948c3e091548c98c2288ac027092ae486) | side | Connect expert pool | `crates/expert-pager/src/pool.rs` |
| [7a80774](https://github.com/ncdrone/rustane/commit/7a80774788d9b0b2974872902fcf3910e22cbdb5) | side | Allocate pool on demand | `crates/moe-infer/src/generate_v2.rs` |
| [6d0caa4](https://github.com/ncdrone/rustane/commit/6d0caa437acb21cf87812ffb71f54511a29c10dd) | side | Document I/O experiments | `.claude/scheduled_tasks.lock` |
| [4df42e2](https://github.com/ncdrone/rustane/commit/4df42e289a090592715975f7f536294f08fd38cc) | side | Integrate routing and I/O changes | `crates/expert-pager/src/pool.rs` |
| [5fb2a0c](https://github.com/ncdrone/rustane/commit/5fb2a0cf9d0af6518f9d153515609a3ee33f530b) | side | Bind staged data directly to Metal | `crates/moe-infer/src/generate_v2.rs` |
| [641a15c](https://github.com/ncdrone/rustane/commit/641a15c00bc6bf2a8e5d2d140879c0967bb66a47) | side | Integrate shared buffer dispatch | `crates/moe-infer/src/generate_v2.rs` |
| [fd53a2f](https://github.com/ncdrone/rustane/commit/fd53a2f8b8f96af0288e22e79377eb8356407d75) | side | Change runner pause policy | `system/optimize-k2.sh` |
| [c1f9d46](https://github.com/ncdrone/rustane/commit/c1f9d4667979bff8f21cb70d6fff0d9a07093013) | side | Integrate pause change | `system/optimize-k2.sh` |
| [f9187da](https://github.com/ncdrone/rustane/commit/f9187da61560403105d33f40fcfa46bb15d72fc1) | side | Raise iteration limit | `system/optimize-k2.sh` |
| [4365fe5](https://github.com/ncdrone/rustane/commit/4365fe5f6f18450c75b521a7deb08e0924f69435) | side | Integrate loop bound | `system/optimize-k2.sh` |
| [adecaf9](https://github.com/ncdrone/rustane/commit/adecaf94f854b975b93cbac6f22f5771ae91a071) | side | Disable expensive cache population | `crates/moe-infer/src/generate_v2.rs` |
| [83d739d](https://github.com/ncdrone/rustane/commit/83d739dfc86462e0f0851202bf742aad1dec56c2) | side | Default to uncached expert route | `crates/moe-infer/src/generate_v2.rs` |
| [15b4687](https://github.com/ncdrone/rustane/commit/15b46876f3ee5fdeb37b2787943a6ec7dd24452e) | side | Reuse scalar GPU buffers | `crates/moe-infer/src/generate.rs` |
| [c57bca6](https://github.com/ncdrone/rustane/commit/c57bca6c90ca2791aef91bd723a29837ab31d568) | side | Record parallel head experiment | `crates/moe-infer/src/generate_v2.rs` |
| [8321d8c](https://github.com/ncdrone/rustane/commit/8321d8cb7b10c83cf0e4eac02d2df3ff14b3b85d) | side | Test scoped concurrency for reads | `crates/moe-infer/src/generate_v2.rs` |
| [2e367e2](https://github.com/ncdrone/rustane/commit/2e367e22356ab3fad8c30e85092a0d2f169701c1) | side | Repair fused shader cache bounds | `crates/moe-kernels/src/dequant.rs` |
| [218ecbc](https://github.com/ncdrone/rustane/commit/218ecbcd1cf651c5bdfe80f760e17929d2963c97) | side | Half cache for down projection was neutral | `system/experiments-k2.tsv` |
| [a2231aa](https://github.com/ncdrone/rustane/commit/a2231aa9cae002aa1d0e7197823de966daddadb2) | side | Read advice and half caching were neutral | `crates/moe-infer/tests/auto_prefetch_rdadvise.rs` |
| [f75d458](https://github.com/ncdrone/rustane/commit/f75d458eae83a04c4c8406065d2debc11d4c7234) | side | Splitting reads remained neutral | `crates/moe-infer/tests/auto_split_pread_pipeline.rs` |
| [7bf3556](https://github.com/ncdrone/rustane/commit/7bf355636958c283774981ccaf954f5a960628f7) | side | Revert larger workgroups | `system/experiments-k2.tsv` |
| [db5a9eb](https://github.com/ncdrone/rustane/commit/db5a9eba880a65a8a39659adb0d70fcdd8cdf541) | side | Revert half output projection | `system/experiments-k2.tsv` |
| [e522651](https://github.com/ncdrone/rustane/commit/e522651c531d8313859b7fe40a6d7c7d155e698c) | side | Bypass file cache on expert reads | `crates/expert-pager/src/loader.rs` |
| [247815f](https://github.com/ncdrone/rustane/commit/247815f753ad81bb27dba0a111873f93e4906559) | side | Remove precision-losing shared scratch | `crates/moe-kernels/src/dequant.rs` |
| [6af4283](https://github.com/ncdrone/rustane/commit/6af42837c0fa81b3bf881341cbe66d2f271ad399) | side | Drop redundant layer and norm copies | `crates/moe-infer/src/generate_v2.rs` |
| [9bd65bf](https://github.com/ncdrone/rustane/commit/9bd65bfbd93a3e5a0c14199920580a47b3bcfea5) | side | Splitting reads still neutral without cache | `crates/expert-pager/src/loader.rs` |
| [a45bf05](https://github.com/ncdrone/rustane/commit/a45bf0585634060044fa8ee2eb7203afcce63bec) | side | Discard competing MLA conversion | `crates/moe-infer/src/generate_v2.rs` |
| [7838ef0](https://github.com/ncdrone/rustane/commit/7838ef0ce772965f67ab101bf46ea6bfc397b59e) | side | Reject full expanded residency | `crates/moe-infer/tests/auto_precache_all_layers.rs` |
| [804fa9c](https://github.com/ncdrone/rustane/commit/804fa9cbe18b61b82764ce006be4ce6a22c2bdb5) | side | Correct multistream accounting | `crates/engine/tests/bench_forward_multistream.rs` |
| [7d8cbd3](https://github.com/ncdrone/rustane/commit/7d8cbd316be33b9339df3e093d36b42004709b6a) | side | Import parallel attention work | `crates/engine/src/bench_result.rs` |
| [e7afaa6](https://github.com/ncdrone/rustane/commit/e7afaa68da9f3d751d287ae102bbe1a3dbdd74c2) | side | Back out multistream integration | `crates/engine/src/bench_result.rs` |
| [f3ab7b0](https://github.com/ncdrone/rustane/commit/f3ab7b010f3b8c9446c6b822b4b9dc1f09e0782c) | side | Expose routing fanout, changing semantics | `crates/moe-infer/src/generate_v2.rs` |
| [54650a9](https://github.com/ncdrone/rustane/commit/54650a9025804ebebf9003515ae161e100795a3b) | side | Integrate exploratory ANE notes | `crates/engine/src/bench_result.rs` |
| [d7b6d58](https://github.com/ncdrone/rustane/commit/d7b6d58505c96bd83000eea0829c2558fe813a62) | side | Reject speculative expert reads | `crates/moe-infer/tests/auto_expert_speculation.rs` |
| [8f96703](https://github.com/ncdrone/rustane/commit/8f967032bef50feb8a8c1325a840a98b7a7b3669) | side | Revert standalone GPU output GEMV | `crates/moe-infer/src/generate_v2.rs` |
| [2d6d88d](https://github.com/ncdrone/rustane/commit/2d6d88de41851063bc8dd0bf7de62c28eee5d023) | side | Sweep fanout separately from batching | `system/experiments-k2.tsv` |
| [7256501](https://github.com/ncdrone/rustane/commit/7256501c513e2d237c214c55bfe98b4e397e1b54) | side | Fuse latent scores and normalize in place | `crates/moe-infer/src/blas.rs` |
| [e94edde](https://github.com/ncdrone/rustane/commit/e94edde397edcf7b323595728c446d85e1475a0b) | side | Add staged pool hits and LRU eviction | `crates/expert-pager/src/pool.rs` |
| [8f299e3](https://github.com/ncdrone/rustane/commit/8f299e3cd7b29fd06422b3e5cd303c33ec7a2206) | side | Sweep expert capacity | `system/experiments-k2.tsv` |
| [17a344c](https://github.com/ncdrone/rustane/commit/17a344cd43c41917de58a9dcf402265a02d9c7d7) | side | Mix routing changes with pool tuning | `system/experiments-k2.tsv` |
| [e437da0](https://github.com/ncdrone/rustane/commit/e437da01545776f79714ab64d84e52a3991e1ed8) | side | Enable tuned pool | `crates/moe-infer/src/generate_v2.rs` |
| [d80628f](https://github.com/ncdrone/rustane/commit/d80628f8a3ed2dfaef524d5ef36bf3076067d306) | side | Estimate capacity from physical RAM | `crates/moe-infer/src/generate_v2.rs` |
| [029b361](https://github.com/ncdrone/rustane/commit/029b3613488cf29b92ba93ac26ec5c951db0a2ac) | side | Overlap cache population with GPU work | `crates/moe-infer/src/generate_v2.rs` |
| [5a5776d](https://github.com/ncdrone/rustane/commit/5a5776d0f244c9ef307edeeda9422ba5137f32a8) | side | Document prefill and caching experiments | `crates/moe-infer/src/generate_v2.rs` |
| [21e3467](https://github.com/ncdrone/rustane/commit/21e34673ed17b4c14ff275ab56bd53c0034ea30a) | side | Integrate selected routed changes | `crates/expert-pager/src/pool.rs` |
| [8a421dd](https://github.com/ncdrone/rustane/commit/8a421dd5c5966d54379f3d0bd59ca1c7e6294c8d) | side | Exclude local coordination files | `.gitignore` |
| [080be30](https://github.com/ncdrone/rustane/commit/080be30e96e51eeb9bc183907fc03a54bcbc22c2) | side | Construct dynamic convolution projections | `crates/moe-kernels/src/mla.rs` |
| [29a92e9](https://github.com/ncdrone/rustane/commit/29a92e9939936fd0349797fa1cae3e15677764f8) | side | Allocate latent projection executables | `crates/moe-infer/src/ane_mla.rs` |
| [fb9222b](https://github.com/ncdrone/rustane/commit/fb9222be3fb8c6e31aebacb6f9368702e7575edb) | side | Connect accelerated projection path | `crates/moe-infer/src/generate_v2.rs` |
| [8c4fd1f](https://github.com/ncdrone/rustane/commit/8c4fd1f6f2634df3f677042c776c2aa2c1d8e80b) | side | Check graph count and padded widths | `crates/moe-infer/tests/auto_ane_compile_budget.rs` |
| [aebc736](https://github.com/ncdrone/rustane/commit/aebc73669f40eaa50d96aed4f869ca8262455172) | side | Verify staging orientation | `crates/moe-infer/tests/auto_ane_mla_e2e.rs` |
| [6137a7d](https://github.com/ncdrone/rustane/commit/6137a7de6a2022c1dee69df0ae870882229cbb03) | side | Check surface alignment and pipeline integration | `crates/moe-infer/src/generate_v2.rs` |
| [89fe54b](https://github.com/ncdrone/rustane/commit/89fe54b3af52da91c20d96663b8a14efadf9df2d) | side | Add accelerated shared FFN | `crates/moe-infer/src/ane_mla.rs` |
| [f853c22](https://github.com/ncdrone/rustane/commit/f853c223adaa925f3bcce4aa2f6fd455e0a906e1) | side | Exercise error recovery | `crates/moe-infer/tests/auto_ane_fallback.rs` |
| [a9f2448](https://github.com/ncdrone/rustane/commit/a9f244800f76c1b5755895350101759b684b3290) | side | Record unmeasured infrastructure | `system/experiments-k2.tsv` |
| [ce63adc](https://github.com/ncdrone/rustane/commit/ce63adcedb254922f9766a916264b727b1c5ca8d) | side | Compare hardware output with reference | `crates/moe-infer/src/ane_mla.rs` |
| [f916d76](https://github.com/ncdrone/rustane/commit/f916d768b43a56886430750cbb3e8d8db014f65c) | side | Separate weight setup and activation calls | `crates/moe-infer/src/ane_mla.rs` |
| [8acf907](https://github.com/ncdrone/rustane/commit/8acf90784233b650b389d32bb2fe5b94f84e0926) | side | Write half values directly | `crates/ane-bridge/src/lib.rs` |
| [96f30d4](https://github.com/ncdrone/rustane/commit/96f30d475f8d149d188d19b3c897a1261b7a46b5) | side | Test bulk conversion | `crates/moe-infer/src/ane_mla.rs` |
| [f13977c](https://github.com/ncdrone/rustane/commit/f13977c8a4adabaaa52a97c2b356893d4afb8d22) | side | Pretranspose before contiguous copy | `crates/moe-infer/src/ane_mla.rs` |
| [cca1e75](https://github.com/ncdrone/rustane/commit/cca1e75c467cc61846e02c0dea8cc7172e67108a) | side | Skip unchanged layer weights | `crates/moe-infer/src/ane_mla.rs` |
| [ff7408f](https://github.com/ncdrone/rustane/commit/ff7408f9c1f0091f52ddf325521cb844a612b751) | side | Report repeated staging bottleneck | `system/experiments-k2.tsv` |
| [e2313ac](https://github.com/ncdrone/rustane/commit/e2313acb68d28cba61b0084471d61bd73972da6e) | side | Keep one input surface per layer | `crates/moe-infer/src/ane_mla.rs` |
| [3860606](https://github.com/ncdrone/rustane/commit/3860606b624b992b3a5fe738654aea92b2ccc421) | side | Move layer staging to warmup | `crates/moe-infer/src/ane_mla.rs` |
| [084d0b1](https://github.com/ncdrone/rustane/commit/084d0b14ce1db094bd9c9ef6e2aa8a955ad32a0e) | side | Read selected half outputs | `crates/ane-bridge/src/lib.rs` |
| [cbac5ea](https://github.com/ncdrone/rustane/commit/cbac5ea3b262d16a4d574886e7a01c7a8ad205a5) | side | Measure host and device phases | `crates/moe-infer/tests/profile_full_system.rs` |
| [d055476](https://github.com/ncdrone/rustane/commit/d0554764ec1859ca30c4df6b90e23c71c0ca1589) | side | Record component timing | `system/experiments-k2.tsv` |
| [3389db9](https://github.com/ncdrone/rustane/commit/3389db91d8a8a7623360daa6b22960932d5b4a28) | side | Probe compile counts on current stack | `crates/moe-infer/tests/auto_ane_compile_cache.rs` |
| [5263a97](https://github.com/ncdrone/rustane/commit/5263a97e1beaa4018c375d351ad745b76165fa41) | side | Test embedded convolution on asymmetric shapes | `crates/moe-kernels/src/mla.rs` |
| [7192ec7](https://github.com/ncdrone/rustane/commit/7192ec7f417aa34bd5273694bee8de1500165d35) | side | Change embedded lowering to matrix multiplication | `crates/moe-kernels/src/mla.rs` |
| [033e773](https://github.com/ncdrone/rustane/commit/033e773adc080451bf150e28d78e01235aa400c6) | side | Compare embedded dispatch to CPU | `crates/moe-infer/tests/auto_ane_baked_weights.rs` |
| [55c3ae1](https://github.com/ncdrone/rustane/commit/55c3ae1cc847d81617cfa82c458182993e684d30) | side | Report mixed single-row results | `system/experiments-k2.tsv` |
| [2a4a557](https://github.com/ncdrone/rustane/commit/2a4a55767239c78e2f947acda9fae73015cc06f2) | side | Compare CPU output projection kernels | `crates/moe-infer/src/blas.rs` |
| [278aa36](https://github.com/ncdrone/rustane/commit/278aa360d7b54c811643bde75b654a941a753de4) | side | Sweep CPU projection shapes | `crates/moe-infer/tests/auto_sgemm_vs_sgemv_sweep.rs` |
| [8293e5a](https://github.com/ncdrone/rustane/commit/8293e5a93daae29aab7dc5eeb4e1e3e6e92bafa8) | side | Select matrix kernels for compression and output | `crates/moe-infer/src/mla_attention.rs` |
| [dddde11](https://github.com/ncdrone/rustane/commit/dddde115e6c1671b8161ac6a2fcd12db188ae197) | side | Extend CPU kernel substitution | `crates/moe-infer/src/generate_v2.rs` |
| [3e4fa48](https://github.com/ncdrone/rustane/commit/3e4fa48bb36e88afa8be498a0fb299c24d966613) | side | Measure absorption and normalization | `crates/moe-infer/tests/auto_absorption_alternatives.rs` |
| [43925c8](https://github.com/ncdrone/rustane/commit/43925c83a89e65a5b82f75593def429e00ed029c) | side | Sweep shared projection batch width | `crates/moe-infer/tests/auto_ane_baked_dispatch_timing.rs` |
| [a00de37](https://github.com/ncdrone/rustane/commit/a00de373abcf6a912aebc8a511a7dc83ae81f95c) | side | Sweep five projections against serial CPU rows | `crates/moe-infer/tests/auto_ane_batch_all_projections.rs` |
| [cdfd944](https://github.com/ncdrone/rustane/commit/cdfd9443f6a049511df6960b3eaf89fe2cd8b658) | side | Compare paired and separate gate products | `crates/moe-infer/tests/auto_metal_dispatch_profiling.rs` |
| [5d3d204](https://github.com/ncdrone/rustane/commit/5d3d204592d01738969ebdb0ed5db9700d43890e) | side | Store gate and up for one matrix call | `crates/moe-infer/src/generate_v2.rs` |
| [5f651f1](https://github.com/ncdrone/rustane/commit/5f651f13e051b2821af3304127bfcf3a52a5288d) | side | Prepare GPU profiling | `crates/moe-infer/tests/auto_metal_kernel_profiling.rs` |
| [6225fb5](https://github.com/ncdrone/rustane/commit/6225fb569f511f28fd3940f95cba0ab40db98936) | side | Separate GPU timestamps from host elapsed | `crates/moe-kernels/src/dequant.rs` |
| [d3b2239](https://github.com/ncdrone/rustane/commit/d3b2239ce379f502e48933be71ee284066bd7636) | side | Record FFN bottleneck inventory | `AGENTS-K2.md` |
| [3b39991](https://github.com/ncdrone/rustane/commit/3b3999173f6d1a6f8614064a56ea43a2dbe41582) | side | Adjust runner target | `system/optimize-k2.sh` |
| [f035f12](https://github.com/ncdrone/rustane/commit/f035f127f0bf38bfd4e8248566ff3072655617d8) | side | Document contribution controls | `system/system-lessons.md` |
| [a28616b](https://github.com/ncdrone/rustane/commit/a28616bd25c5f68a365e490630cfc0b0f9965626) | side | Stop tracking experiment system | `system/experiments-infer.tsv` |
| [b07f6fb](https://github.com/ncdrone/rustane/commit/b07f6fbdf787243d40bd16c2d112ebc6d25f793f) | side | Exclude local assistant files | `.claude/scheduled_tasks.lock` |
| [da49037](https://github.com/ncdrone/rustane/commit/da49037eacaf0e6f376cd7613671ff4db3d6ec6a) | side | Remove planning artifacts | `docs/superpowers/plans/2026-03-20-ane-prefill.md` |
| [23d1567](https://github.com/ncdrone/rustane/commit/23d1567a47eb1f92aadee955a1ae172748fb7e0a) | master | Change SDPA, dynamic kernels and benchmark controls together | `crates/engine/src/bench_result.rs` |
| [1281720](https://github.com/ncdrone/rustane/commit/1281720cd73d93b2c8326c45efa412e549f8e893) | master | Add checkpoint generation, serving and decode parity fixtures | `crates/engine/src/bench_result.rs` |
| [0894135](https://github.com/ncdrone/rustane/commit/08941355d96061de56fe71083dc920157f5dd9c8) | master | Exclude local build artifacts | `.gitignore` |
| [6883b24](https://github.com/ncdrone/rustane/commit/6883b242bb7bf91c35b6b2e1e9e8bf2d0e73542d) | master | Add evaluation data and optimizer scaffolding | `crates/engine/src/bin/prepare_data.rs` |
| [02eb867](https://github.com/ncdrone/rustane/commit/02eb867767dbbe2a302a8e247884d6d86b6c9877) | side | Integrate larger hardware branch | `crates/engine/src/kernels/ffn_down_res.rs` |
| [c422447](https://github.com/ncdrone/rustane/commit/c4224474a342c53b8346878195304336aaac24b5) | master | Integrate checkpoint inference and training changes | `crates/engine/src/bench_result.rs` |
