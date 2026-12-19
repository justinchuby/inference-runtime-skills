# Anemll Forge • Apple Neural Engine and Metal

[Source](https://github.com/Anemll/anemll-forge) · main [271d7435](https://github.com/Anemll/anemll-forge/commit/271d74358a936c9bbe73b565beeaa928abc08304) (120 reachable) · 20 remote branches and one tag (600 unique commits across refs).
Scope marks reachability from the pinned main tip. The branches contain competing runtime designs. Read the rows as a reverse topological traversal, with parents first. Adjacent rows can belong to different branches.

## Decisions to test

- **Check the selected executable.** [8d0d5778](https://github.com/Anemll/anemll-forge/commit/8d0d57784fecd36caf79389d638a6a3953af9d88) declines to certify source-cache records when a compiled override exists. Record loaded artifact, OS, entry name, expected partition count and fallback regions. A recognized placement flag for one entry cannot establish placement for the entire model.
- **Sweep adjacent widths at fixed history.** [75fe5075](https://github.com/Anemll/anemll-forge/commit/75fe507548810650ddbe5146a40b77259f88259b) broadcasts a causal mask to avoid a rejected tile. [171157ed](https://github.com/Anemll/anemll-forge/commit/171157edc9af1b72e769efae4087a9efaccf7efc) still reports a throughput drop from 480 to 512 rows on M5 Max despite full placement at both widths and 2,048 history rows. Record useful prompt rows, padded rows, calls, wall time and parity. Treat internal tiling as a hypothesis.
- **Make cache layout an ABI.** [a90b1b7e](https://github.com/Anemll/anemll-forge/commit/a90b1b7e50bacea2341a93f63df1fdd2b98908eb) moves the token axis of keys to the inner dimension. [fed759c0](https://github.com/Anemll/anemll-forge/commit/fed759c09685d60800d3250285b56e96b00a1808) carries that choice through runtime state. Pair the producer and consumer, check prefix restore and test partial final tiles. Measure transpose savings against strided writes.
- **Follow ownership beyond a completed call.** [7916d988](https://github.com/Anemll/anemll-forge/commit/7916d988e0ac1f0a9d2073bebe43eec308be0483) clears raw and wrapped result maps on scope exit because a retained future pinned output surfaces. [3f181d9f](https://github.com/Anemll/anemll-forge/commit/3f181d9f57f8a074e7fd5832e00ef69d45a9c4f2) drops Metal views before reclaiming expert storage. Track live surfaces and wired bytes through soak, cancellation, shrink and regrowth. Fence readers before recycling backing.
- **Keep the producing stride with deferred updates.** [fcd9d6a5](https://github.com/Anemll/anemll-forge/commit/fcd9d6a502e0b5c341162c1ca47a3d0d6d671fbf) drains a pending 16-row recurrent update before entering an eight-row batched path. Exercise solo → batch → solo, rollback and cancellation. Compare state and next logits with isolated execution.
- **Price overlap on the critical path.** [80232c86](https://github.com/Anemll/anemll-forge/commit/80232c86a15bef23de6eeca0e27396f02c60d9ab) submits routed GPU work while shared experts run on ANE on a cache hit. [2f2fe34e](https://github.com/Anemll/anemll-forge/commit/2f2fe34e8ba9b619b6eb9485d55e12fca1936b07) selects GPU-only execution for a wider desktop profile. [80ebd9e0](https://github.com/Anemll/anemll-forge/commit/80ebd9e09441c1b60ffbae36dc3ec9497c9fbee4) revises a sustained mobile policy. Test fixed GPU, fixed hybrid and adaptive placement on the same trace, stratifying by cache hits, thermal state and elapsed time. Keep throughput per request separate from aggregate throughput.
- **Test a GPU-only control with device-side routing.** [3fc27274](https://github.com/Anemll/anemll-forge/commit/3fc27274b58a966f188c8cfbc8b9bd36157608bf) groups routes on GPU and dispatches indirectly. Count host waits, confirm every selected expert and compare the full prefill interval before attributing an advantage to offload.

## Commit ledger

Each patch was mechanically scanned against its first parent (empty tree for roots), with individual observations based on patch excerpts, changed files and commit context. The decisions above received deeper inspection. Counts are added and deleted text lines across the patch. The file is the basename with the most text churn, which can be a result log. Repeated changes on separate branches remain visible. No measurements were rerun.

| Commit | Scope | Observation | Largest change | + / − |
|---|---|---|---|---:|
| [5cda63cc](https://github.com/Anemll/anemll-forge/commit/5cda63cc54b84c9a8744941bab0a63162880b92d) | main | Port chunk builder and research harness | `qwen38_ane_chunk.py` | 25895 / 0 |
| [16402acb](https://github.com/Anemll/anemll-forge/commit/16402acbebca26491cae4b41ca0f72c1f5f218e2) | main | Download and smoke-test bundles | `hf_release.py` | 1038 / 5 |
| [04f91861](https://github.com/Anemll/anemll-forge/commit/04f91861ce264cfdbbb291aab1ab61afdd9055da) | main | Clarify Core AI deployment | `HUGGING_FACE.md` | 17 / 12 |
| [a23b087b](https://github.com/Anemll/anemll-forge/commit/a23b087b0584b1d88c26d584c85c56ac23beeb3d) | main | Track model derivation notices | `LICENSE` | 575 / 19 |
| [fd1ef179](https://github.com/Anemll/anemll-forge/commit/fd1ef17960759cec1822a0cf95619ff16a5bb508) | main | Archive calibration configuration | `mix25in_mixr.export-headers.json` | 12964 / 5 |
| [89db7ac3](https://github.com/Anemll/anemll-forge/commit/89db7ac31371a1d8e17e6f7168a1d01dd0188bfd) | main | Plan matched evaluation | `BENCHMARK_PLAN.md` | 27 / 1 |
| [db5748b8](https://github.com/Anemll/anemll-forge/commit/db5748b85333f4f0143f7b995d0711ef70e7c285) | main | Require target and drafter pairing | `test_drafter_release.py` | 1152 / 143 |
| [0677cf07](https://github.com/Anemll/anemll-forge/commit/0677cf07871c04a382c6ccb75d8f52ea3f159c60) | main | Inspect cached placement | `inspect_coreai_cache.py` | 238 / 1 |
| [8d0d5778](https://github.com/Anemll/anemll-forge/commit/8d0d57784fecd36caf79389d638a6a3953af9d88) | main | Reject unmatched graph records | `inspect_coreai_cache.py` | 53 / 13 |
| [90c14e49](https://github.com/Anemll/anemll-forge/commit/90c14e49557548df10661af4115dc874c53e6493) | main | Probe LUT width limits | `ane_caps_smoke.py` | 268 / 0 |
| [8406addb](https://github.com/Anemll/anemll-forge/commit/8406addb847e10c79a1ba7c98a8c1ce54b870d4d) | main | Retain backing through buffer reads | `coreai_buffer_lifetime_2026-09-29.json` | 482 / 12 |
| [519c9445](https://github.com/Anemll/anemll-forge/commit/519c9445bcb671b151cfdb3906376db6aa395278) | main | Separate cold compilation and live rate | `live-throughput-status.ts` | 1466 / 0 |
| [271bd591](https://github.com/Anemll/anemll-forge/commit/271bd591faffd08c708abb2e24b4c8c93f147c71) | main | Document reproduction | `README.md` | 271 / 58 |
| [117ded62](https://github.com/Anemll/anemll-forge/commit/117ded62a79806fa96554b5a34eb2d5c055b15eb) | main | Localize validation dependencies | `model.py` | 2541 / 278 |
| [5d0596b6](https://github.com/Anemll/anemll-forge/commit/5d0596b634ae9dbfc2ecd17ac24033b328fec8b2) | main | Manage server lifetime | `qwen38_server.sh` | 876 / 9 |
| [56867c2a](https://github.com/Anemll/anemll-forge/commit/56867c2a32d962fc23383586170559f15076316f) | side | Prototype approximate late KV | `kva_qwen38.py` | 1236 / 0 |
| [4d877fb5](https://github.com/Anemll/anemll-forge/commit/4d877fb59d1da984a421f2ed91568b12cff79837) | side | Report approximation limits | `RESULTS_KVA.md` | 290 / 0 |
| [f8b15b90](https://github.com/Anemll/anemll-forge/commit/f8b15b90866fd25146d99dd6a91908c55f38bb8e) | main | Quantize values separately | `KV_CACHE_QUANTIZATION_2026-10-02.md` | 919 / 82 |
| [6e0a85c1](https://github.com/Anemll/anemll-forge/commit/6e0a85c1ab0fa0d2a3ecdea37585b6563d949516) | main | Test download metadata | `test_hf_release.py` | 114 / 8 |
| [a8cea4f1](https://github.com/Anemll/anemll-forge/commit/a8cea4f19185a6a92fa57bba6276fa6e377f4094) | main | Add client preset | `settings.json` | 45 / 0 |
| [cc06e95b](https://github.com/Anemll/anemll-forge/commit/cc06e95b9d9b9c530bcd299c30243604d29ca2b5) | main | Scope retrieval pilot | `NIAH_PILOT_2026-10-03.md` | 20 / 2 |
| [107a49db](https://github.com/Anemll/anemll-forge/commit/107a49dbef93446577b828acca422f8dc27306cb) | main | Recheck pilot artifacts | `NIAH_PILOT_2026-10-03.md` | 14 / 12 |
| [a4eaa2b9](https://github.com/Anemll/anemll-forge/commit/a4eaa2b9e1701c996230768e8e9ff121663ad949) | main | Change graph and value-cache defaults | `m6_attn_compute.py` | 5301 / 54 |
| [4c1f82e2](https://github.com/Anemll/anemll-forge/commit/4c1f82e285cc472429ca26d7d89b0391c40c44a2) | main | Gate compile mode by SoC | `ANE_COMPILE_MODE_POLICY.md` | 461 / 11 |
| [00dc30d1](https://github.com/Anemll/anemll-forge/commit/00dc30d149e3ae7a99b8f3f681214fc49ecaece6) | main | Recover failed compilations | `coreai_compile_guide.py` | 199 / 29 |
| [176fad25](https://github.com/Anemll/anemll-forge/commit/176fad25396816b73af29f453bee10cdcbde5b7d) | main | Repair test imports | `test_server_wrapper.py` | 2 / 1 |
| [80f555f6](https://github.com/Anemll/anemll-forge/commit/80f555f68b01cc66e9571ec14b59d3b3b4999914) | main | Separate KV storage and arithmetic controls | `m6_int8_probe.py` | 985 / 79 |
| [a3c14011](https://github.com/Anemll/anemll-forge/commit/a3c14011c70283c0776ea2b68e4c85783d92234a) | main | Record compute experiments | `M6_COMPUTE_ACCELERATION_2026-10-03.md` | 153 / 0 |
| [aa7c3eeb](https://github.com/Anemll/anemll-forge/commit/aa7c3eebfd94b82e26a5f96df9e889ea2259d9f0) | main | Inspect attention operand ranges | `m6_attn_logit_stats.py` | 1776 / 49 |
| [5254aca3](https://github.com/Anemll/anemll-forge/commit/5254aca3ba9331f00b6754b948a8a044c3e35e5d) | main | Compare probability-value forms | `m6_attn_logit_stats.py` | 254 / 32 |
| [c5643baf](https://github.com/Anemll/anemll-forge/commit/c5643bafbae930d7ecb4d0347b7ea635fcc0b380) | main | Center scores by row maximum | `test_kv8_attention.py` | 30 / 3 |
| [3e3d6bcc](https://github.com/Anemll/anemll-forge/commit/3e3d6bcce910ef5cb3d5755b18e2713dc12b17a3) | main | Reduce FP8 operand magnitude | `m6_chunk_ab.py` | 21 / 7 |
| [dc4c1ace](https://github.com/Anemll/anemll-forge/commit/dc4c1acef14f137b0d21f9b8952812743e8d7824) | main | Override precision per layer | `qwen38_coreai_build.py` | 8 / 1 |
| [2eefeab4](https://github.com/Anemll/anemll-forge/commit/2eefeab40151c9fb564d861556d3e35ef6531645) | main | Explain lowered graph inspection | `ANE_HWX_MLIR_ANALYSIS.md` | 463 / 5 |
| [1036c2fa](https://github.com/Anemll/anemll-forge/commit/1036c2faff34168692e00595eff57c5f5eb7ce4b) | main | Record access constraints | `ANE_HWX_MLIR_ANALYSIS.md` | 14 / 1 |
| [16df1d8b](https://github.com/Anemll/anemll-forge/commit/16df1d8ba37ed66f18c30eb4d7313c495d5a16c2) | main | Test reporting compiled precision | `test_target_graph.py` | 27 / 4 |
| [21f31ea4](https://github.com/Anemll/anemll-forge/commit/21f31ea444689a14aa859a8c94ca37462d361599) | main | Expand startup labels | `qwen38_coreai_model.py` | 35 / 5 |
| [8fbe608a](https://github.com/Anemll/anemll-forge/commit/8fbe608a3728ccfe651dd9448e531a4d41df4026) | main | Bound ingestion by visible draft windows | `test_draft_ingest.py` | 124 / 6 |
| [9ec12972](https://github.com/Anemll/anemll-forge/commit/9ec129724e2554554cd6fd8d6c468ac1c64bc56d) | main | Correct verification denominator | `qwen38_server.py` | 4 / 4 |
| [e74ca762](https://github.com/Anemll/anemll-forge/commit/e74ca76276b82515028189eee6346886be430456) | main | Plan compaction measurement | `TODO.md` | 30 / 1 |
| [cae53845](https://github.com/Anemll/anemll-forge/commit/cae53845fed7774c3779d8b73bda56292c7d7617) | main | Trace recurring compaction | `TODO.md` | 17 / 4 |
| [6a9dccb6](https://github.com/Anemll/anemll-forge/commit/6a9dccb64fd735fadfcda1045bb0b066bc6e2538) | main | Check summary budgeting | `TODO.md` | 25 / 11 |
| [9323a2f8](https://github.com/Anemll/anemll-forge/commit/9323a2f843191f190abeb5bb60df39a42e5f4d0c) | main | Pair reasoning and sampling settings | `TODO.md` | 5 / 1 |
| [ef714f1b](https://github.com/Anemll/anemll-forge/commit/ef714f1b6f4976f480a2d882e3c7a82c1f321fe7) | main | Propose narrow entries | `TODO.md` | 17 / 1 |
| [1661c992](https://github.com/Anemll/anemll-forge/commit/1661c992da57e4a405dff6305ba0065e042d6c0c) | main | Report limited narrow-entry benefit | `TODO.md` | 22 / 13 |
| [754171aa](https://github.com/Anemll/anemll-forge/commit/754171aa3dcefaac4c898d9f86f1482ce15df667) | main | Check draft-window parity | `TODO.md` | 5 / 3 |
| [38568b38](https://github.com/Anemll/anemll-forge/commit/38568b3898a85916702da4543acee54c6d7e1708) | main | Document long-context FP8 failure | `M6_COMPUTE_ACCELERATION_2026-10-03.md` | 36 / 5 |
| [a90b1b7e](https://github.com/Anemll/anemll-forge/commit/a90b1b7e50bacea2341a93f63df1fdd2b98908eb) | main | Emit pretransposed keys | `test_kv8_attention.py` | 72 / 14 |
| [fed759c0](https://github.com/Anemll/anemll-forge/commit/fed759c09685d60800d3250285b56e96b00a1808) | main | Carry layout through cache runtime | `qwen38_kv_cache.py` | 127 / 23 |
| [29ad9783](https://github.com/Anemll/anemll-forge/commit/29ad97837a38ca81d452df9a41dc9521aea95557) | main | Overlap build and compilation | `coreai_compile.py` | 64 / 4 |
| [5d13f080](https://github.com/Anemll/anemll-forge/commit/5d13f080a26603deca2594f5488caf2152683a9d) | main | Match divergence evaluation inputs | `kl512_gguf.py` | 112 / 0 |
| [12f4e68e](https://github.com/Anemll/anemll-forge/commit/12f4e68e17cb4b6317e3386aa3563f24e949671d) | main | Measure transposed cache variant | `M6_COMPUTE_ACCELERATION_2026-10-03.md` | 35 / 20 |
| [a384610e](https://github.com/Anemll/anemll-forge/commit/a384610e1e68c89bc665b9758c9ad4e7eb5df32e) | main | Account for idle power | `M6_COMPUTE_ACCELERATION_2026-10-03.md` | 1 / 1 |
| [f468006b](https://github.com/Anemll/anemll-forge/commit/f468006b15067e0b9d5edcada7d1d69b782b37d1) | main | Unify research compile policy | `m6_attn_bench.py` | 59 / 27 |
| [65e264d9](https://github.com/Anemll/anemll-forge/commit/65e264d97e12becac23ee04ae6e1d48bc864f38a) | main | Resolve power tool location | `m6_compare_bench.py` | 5 / 1 |
| [ade89409](https://github.com/Anemll/anemll-forge/commit/ade89409fb0a44db386998c438431d3b1008152c) | main | Report alternative without FP8 | `M6_COMPUTE_ACCELERATION_2026-10-03.md` | 32 / 3 |
| [0b0ad3a6](https://github.com/Anemll/anemll-forge/commit/0b0ad3a68933bbf0cb5799ec0765c0014556a132) | main | Strip incompatible functions | `strip_functions.py` | 109 / 3 |
| [145c8876](https://github.com/Anemll/anemll-forge/commit/145c88763e774d6799afe3c4ce2437218818d9a5) | main | Derive chip-specific package | `soc_variant.py` | 207 / 20 |
| [4e196bff](https://github.com/Anemll/anemll-forge/commit/4e196bffebddc5717c73dbf3ab931fde48609c8c) | main | Introduce summary-only reasoning control | `qwen38_server.py` | 78 / 9 |
| [14bd9ba9](https://github.com/Anemll/anemll-forge/commit/14bd9ba92629d2a7bcb8417a46bca3c6646d9f16) | main | Report compaction savings | `TODO.md` | 7 / 8 |
| [f3073f2c](https://github.com/Anemll/anemll-forge/commit/f3073f2cd0d0a0eca31e256c02d58f25ad6dc882) | main | Retry stale drafter specialization once | `qwen38_server.py` | 10 / 1 |
| [c53e7bc7](https://github.com/Anemll/anemll-forge/commit/c53e7bc72d0fe822192b59ca6efce704276eab7f) | main | Print reasoning policy | `qwen38_server.py` | 2 / 1 |
| [82f456e7](https://github.com/Anemll/anemll-forge/commit/82f456e78c0eb444e7dde1178d00b64e3110f293) | main | Verify stripped package | `TODO.md` | 4 / 4 |
| [943be435](https://github.com/Anemll/anemll-forge/commit/943be4350bfda31dce7e366b9a2a8ca851be3394) | main | Default summaries to direct answers | `qwen38_server.py` | 24 / 14 |
| [6c2f6544](https://github.com/Anemll/anemll-forge/commit/6c2f654460c708135135fb7623e244506e981eb8) | main | Document runtime defaults | `README.md` | 44 / 0 |
| [9e82b6ad](https://github.com/Anemll/anemll-forge/commit/9e82b6ad458b99b9b240eff4f241f78991f4e538) | main | Publish layout metadata | `README.md` | 37 / 7 |
| [df12be49](https://github.com/Anemll/anemll-forge/commit/df12be49f59f2aaacd079bdea645bab6aaa5d683) | main | Generalize research paths | `TODO.md` | 3 / 3 |
| [a09e9e25](https://github.com/Anemll/anemll-forge/commit/a09e9e254f8b7617c6f841be7b0edcdb9dc001a9) | main | Diagnose missing conversion dependency | `test_soc_variant.py` | 32 / 6 |
| [a4370e30](https://github.com/Anemll/anemll-forge/commit/a4370e30a4223450ba37695a81b9cfc7edd2609a) | main | Rebuild from compressed export | `EXPORT.md` | 290 / 3 |
| [f0578ce4](https://github.com/Anemll/anemll-forge/commit/f0578ce4b15e91913882fa40f78ea532f2ba96df) | main | Include drafter reconstruction | `qwen38_small_checkpoint.py` | 112 / 20 |
| [e6711537](https://github.com/Anemll/anemll-forge/commit/e671153780fd786731b5a1c1a16dd723f7ec2554) | main | Clarify probability terminology | `README.md` | 58 / 32 |
| [3cc969da](https://github.com/Anemll/anemll-forge/commit/3cc969da5fa883599489d008286dda6230292cdf) | side | Assess decision readout | `JEFF_DECISION_ANE.md` | 146 / 0 |
| [0c059a2e](https://github.com/Anemll/anemll-forge/commit/0c059a2e1fb3d0472b6143706ef62f5f07694479) | side | Convert FP16 decision graph | `jeff_coreai.py` | 1226 / 18 |
| [119c6416](https://github.com/Anemll/anemll-forge/commit/119c64168a4d4e852862dc303865eacfd21dac7b) | side | Filter checkpoint tensors | `jeff_coreai.py` | 29 / 30 |
| [c8cf6f33](https://github.com/Anemll/anemll-forge/commit/c8cf6f333cb979f5e93393edc1a6cac3e0cea908) | side | Align tokenization with reference | `jeff_reference.py` | 337 / 55 |
| [93acfb91](https://github.com/Anemll/anemll-forge/commit/93acfb91b65961f2b939cd55c55afd9900f600c0) | side | Chain prefill calls | `jeff_coreai_runtime.py` | 127 / 111 |
| [a22a4577](https://github.com/Anemll/anemll-forge/commit/a22a45773c827aa80fdb4afd8279b7949dcbfe51) | side | Compare against saved reference | `jeff_coreai_smoke.py` | 123 / 33 |
| [46241d97](https://github.com/Anemll/anemll-forge/commit/46241d972aaaa907e5474138bac6a51599ae89e5) | side | Match compilation interpreter | `forge.py` | 22 / 2 |
| [d597e26a](https://github.com/Anemll/anemll-forge/commit/d597e26a56fb067d2b815885f5eacd1f8e1541f2) | side | Localize layerwise error | `jeff_reference.py` | 152 / 20 |
| [114c4261](https://github.com/Anemll/anemll-forge/commit/114c4261cf977b11a24eaadc95503904406637a1) | side | Report placement and precision | `JEFF_DECISION_ANE.md` | 133 / 41 |
| [dec730b3](https://github.com/Anemll/anemll-forge/commit/dec730b3349c2f2ae8a52b243b96c651194868db) | side | Serve local decisions | `jeff_serve.py` | 1519 / 15 |
| [14bfed47](https://github.com/Anemll/anemll-forge/commit/14bfed47b9273941ac682226bfad115576819308) | side | Record prompt latency | `JEFF_SERVE.md` | 16 / 2 |
| [1a9a132d](https://github.com/Anemll/anemll-forge/commit/1a9a132d1a627ad98b2681e16e3570fdc425f9fc) | side | Disclose automatic first query | `JEFF_SERVE.md` | 1 / 1 |
| [575776c0](https://github.com/Anemll/anemll-forge/commit/575776c0cd5d3f2df0b75739662152c04919e4d2) | side | Slice tied vocabulary projection | `qwen35_stock_ane.py` | 1173 / 0 |
| [3b1a6086](https://github.com/Anemll/anemll-forge/commit/3b1a608640125c4f92fce70dea64e8511b930e04) | side | Reuse evaluation surfaces | `qwen35_stock_ane.py` | 246 / 151 |
| [9816aca4](https://github.com/Anemll/anemll-forge/commit/9816aca4d006f1053a1fccc459da87e9c3d2c1ac) | side | Record stock model results | `RESULTS.md` | 100 / 0 |
| [24e28d4a](https://github.com/Anemll/anemll-forge/commit/24e28d4ac660340bfc5eb94990737d9d5f5c0ca8) | side | Snapshot common prefix | `jeff_coreai_runtime.py` | 795 / 73 |
| [12052982](https://github.com/Anemll/anemll-forge/commit/120529821cbd187a24c809adc450aff5ea21dcb1) | side | Expose snapshot lifecycle | `jeff_coreai_runtime.py` | 227 / 39 |
| [9c3c9e9d](https://github.com/Anemll/anemll-forge/commit/9c3c9e9d36aa1dd4b6c237332974781d9fe03443) | side | Fix benchmark import collision | `{jeff_prefix_cache.py => jeff_prefix_bench.py}` | 3 / 4 |
| [26aefaa3](https://github.com/Anemll/anemll-forge/commit/26aefaa30f5825d93c8fb9fb049a46a4f91b5156) | side | Reuse bridge outputs | `jeff_coreai_runtime.py` | 179 / 35 |
| [bde035ec](https://github.com/Anemll/anemll-forge/commit/bde035ec623718f52d8663d9b12ace5bbfc0ba88) | side | Check suffix parity | `JEFF_DECISION_ANE.md` | 27 / 3 |
| [75fe5075](https://github.com/Anemll/anemll-forge/commit/75fe507548810650ddbe5146a40b77259f88259b) | side | Broadcast causal mask | `qwen38_coreai_build.py` | 8 / 2 |
| [d1fbae17](https://github.com/Anemll/anemll-forge/commit/d1fbae17e0c00cdb2a086b3574437c4ec3b43251) | side | Benchmark wide entries | `jeff_wide_prefill.py` | 132 / 0 |
| [8fdb59cf](https://github.com/Anemll/anemll-forge/commit/8fdb59cfa8cbf417c8b438c9ac3d795d3f21d34d) | side | Report wide-entry results | `JEFF_DECISION_ANE.md` | 25 / 2 |
| [c2003e65](https://github.com/Anemll/anemll-forge/commit/c2003e65922d5f5f38ff4c02f9d47228d27d07fa) | side | Correlate width and placement | `jeff_width_sweep.py` | 207 / 0 |
| [6ed71d3f](https://github.com/Anemll/anemll-forge/commit/6ed71d3f3d79d1991856d96f8727c25d8b8115ff) | side | Stream adapter parameters | `jeff_lora_placement_probe.py` | 1271 / 31 |
| [56d09f49](https://github.com/Anemll/anemll-forge/commit/56d09f49a53847ed237ebc0737acb124b6d8b055) | side | Inspect dynamic multiply placement | `jeff_lora_stream.json` | 392 / 24 |
| [209d924e](https://github.com/Anemll/anemll-forge/commit/209d924eec9f677c4eb4337c5aa49ab08769e750) | side | Pack adapter inputs | `jeff_lora_snake.py` | 791 / 45 |
| [82a193d6](https://github.com/Anemll/anemll-forge/commit/82a193d686c3bdd9d5671818e1d861a20868b4e7) | side | Exercise adapter workflows | `jeff_lora_unsloth.py` | 655 / 1 |
| [171157ed](https://github.com/Anemll/anemll-forge/commit/171157edc9af1b72e769efae4087a9efaccf7efc) | side | Identify nonmonotonic width scaling | `JEFF_DECISION_ANE.md` | 47 / 2 |
| [0badc4c2](https://github.com/Anemll/anemll-forge/commit/0badc4c205f69cd3b54cddadd1cccd803aeee70a) | side | Calibrate activations | `jeff_coreai_build.py` | 287 / 15 |
| [bdce0fcd](https://github.com/Anemll/anemll-forge/commit/bdce0fcd742d898f4990d17edc8c340ddbe233f7) | side | Protect projections feeding rotation | `test_jeff_coreai.py` | 25 / 4 |
| [25fd94b7](https://github.com/Anemll/anemll-forge/commit/25fd94b7ac5177045c173891f2dd21cccaf97fb4) | side | Fold channel scales into weights | `jeff_coreai_build.py` | 89 / 40 |
| [6a5ce45f](https://github.com/Anemll/anemll-forge/commit/6a5ce45f5b77bc6970f4c121d425380ba60eb983) | side | Distinguish weight storage from arithmetic | `JEFF_DECISION_ANE.md` | 29 / 0 |
| [73287c71](https://github.com/Anemll/anemll-forge/commit/73287c7117db1a69fd772332abaf45aed5ebe7f2) | side | Select adapters live | `jeff_lora_train.py` | 1421 / 34 |
| [328a7f7d](https://github.com/Anemll/anemll-forge/commit/328a7f7ddf1c57326a934118957bb38e14ab59a8) | side | Separate readout training rate | `jeff_tetris.py` | 403 / 90 |
| [c6204dde](https://github.com/Anemll/anemll-forge/commit/c6204dde8c7be380dc384807f8df523d3e390064) | side | Report training accuracy | `JEFF_SERVE.md` | 23 / 0 |
| [3ffc3114](https://github.com/Anemll/anemll-forge/commit/3ffc3114f64bbb4283d25e32c4c2bd6aedd294bd) | side | Check decisions after deployment | `JEFF_SERVE.md` | 11 / 0 |
| [8dddb350](https://github.com/Anemll/anemll-forge/commit/8dddb350799a6ab0a2f42c1e78d956cac8fb7eb1) | side | Merge adapters before conversion | `jeff_demo.html` | 392 / 17 |
| [11b385f4](https://github.com/Anemll/anemll-forge/commit/11b385f4071bfd7a7aa51c95f88243595952bc94) | side | Restore manifest temperature | `jeff_peft_torch.py` | 180 / 9 |
| [c8ab20d3](https://github.com/Anemll/anemll-forge/commit/c8ab20d3204bc298d82d2146bd2ce5d28d6fad8c) | side | Compare converted and merged predictions | `JEFF_SERVE.md` | 32 / 3 |
| [443d1534](https://github.com/Anemll/anemll-forge/commit/443d1534023bae2bdfb49c4635b4c8a40da111a7) | side | Document selectable builds | `JEFF_SERVE.md` | 2 / 2 |
| [f29313af](https://github.com/Anemll/anemll-forge/commit/f29313af38e7546d351564160f277d42153c702e) | side | Flag surface exhaustion | `JEFF_SERVE.md` | 1 / 1 |
| [a6711e98](https://github.com/Anemll/anemll-forge/commit/a6711e9873d17b3d8c11fb7c11edee6261d5585c) | side | Bound log layout | `jeff_demo.html` | 34 / 11 |
| [feac4a54](https://github.com/Anemll/anemll-forge/commit/feac4a54a82956d0efc83df539b8c914d7d1478d) | side | Keep controls visible | `jeff_demo.html` | 98 / 35 |
| [6f73b881](https://github.com/Anemll/anemll-forge/commit/6f73b8816033158b332ef797d8be9be5ae925a77) | side | Add second demo workload | `jeff_demo.html` | 466 / 13 |
| [e2793982](https://github.com/Anemll/anemll-forge/commit/e279398202169c590428708c3a444d3ce7387480) | side | Report game evaluation | `JEFF_SERVE.md` | 16 / 1 |
| [e0d67343](https://github.com/Anemll/anemll-forge/commit/e0d6734397bacbcfe4098d83a849c295156e230b) | side | Update visual palette | `jeff_demo.html` | 29 / 10 |
| [4eedf043](https://github.com/Anemll/anemll-forge/commit/4eedf043e4668a021f2e54d58ffbe4afb97d9a1d) | side | Repair demo reset | `jeff_demo.html` | 336 / 23 |
| [7916d988](https://github.com/Anemll/anemll-forge/commit/7916d988e0ac1f0a9d2073bebe43eec308be0483) | side | Release call outputs and soak-test | `jeff_demo_soak.py` | 417 / 9 |
| [8d2220f8](https://github.com/Anemll/anemll-forge/commit/8d2220f8d02a83464f0f6b4efb8898ba39192ed9) | side | Test restart | `jeff_demo_browser.mjs` | 25 / 7 |
| [49c6ad3e](https://github.com/Anemll/anemll-forge/commit/49c6ad3e85385e083e2a4a12e2078d99a18c1638) | side | Retry occupied demo server | `jeff_demo_soak.py` | 15 / 4 |
| [7d202c1b](https://github.com/Anemll/anemll-forge/commit/7d202c1bfd59fc909b3540bd3fe0c168ba9eeb41) | side | Reformat timing | `jeff_demo.html` | 22 / 11 |
| [3425ee5b](https://github.com/Anemll/anemll-forge/commit/3425ee5bc9457e741b9cbaf8f08da58b0c334592) | side | Track average move latency | `jeff_demo.html` | 26 / 2 |
| [dafbd793](https://github.com/Anemll/anemll-forge/commit/dafbd793eb980b7f69ba00d10458772460bfa8c9) | side | Expose physical widths | `jeff_demo.html` | 27 / 5 |
| [fab5909d](https://github.com/Anemll/anemll-forge/commit/fab5909d0b37a7f47a3eaecb53992719ad859d2a) | side | Split end-to-end latency | `jeff_demo.html` | 6 / 2 |
| [0785dae1](https://github.com/Anemll/anemll-forge/commit/0785dae18da9b167d3e3d518ed85fd6f1a5b8842) | side | Add compiled width variants | `jeff_coreai_build.py` | 39 / 9 |
| [6a2da2f4](https://github.com/Anemll/anemll-forge/commit/6a2da2f432a963b65b277fd68bf7ec0d086d01d5) | side | Select narrowest fitting variant | `jeff_coreai_runtime.py` | 48 / 21 |
| [bc196243](https://github.com/Anemll/anemll-forge/commit/bc1962438240a2b4fe1557e01d612eff356931a5) | side | Expand trainer evaluation controls | `jeff_lora_train.py` | 73 / 15 |
| [a652767b](https://github.com/Anemll/anemll-forge/commit/a652767b94a3112f19585d32fadf0182bc304ffe) | side | Compare per-stage averages | `jeff_demo.html` | 68 / 4 |
| [6346125c](https://github.com/Anemll/anemll-forge/commit/6346125c97366eb089297203798be73284011814) | side | Align demo instrumentation | `jeff_demo.html` | 10 / 8 |
| [c7829bb5](https://github.com/Anemll/anemll-forge/commit/c7829bb592aeac77234c2ee43ae47d8472430ded) | side | Display useful rows versus calls | `jeff_demo_browser.mjs` | 21 / 5 |
| [df7089ec](https://github.com/Anemll/anemll-forge/commit/df7089ec06c5abae079b6a4b14cde2ad5bcb9eff) | side | Expose width planning policy | `jeff_coreai_runtime.py` | 125 / 14 |
| [e66a0153](https://github.com/Anemll/anemll-forge/commit/e66a0153931b11b3958ea705019ebfe11013e575) | main | Fold rotations for compressed weights | `rot1_fold.py` | 1412 / 70 |
| [55133907](https://github.com/Anemll/anemll-forge/commit/5513390753f0ade1abb3b17923dd14cc199e0e05) | main | Expose health metrics with origin checks | `test_server_cors.py` | 101 / 2 |
| [64da0cee](https://github.com/Anemll/anemll-forge/commit/64da0ceed0b4e3f70c96841a417029298482a320) | main | Check artifact revisions | `check_update_model.py` | 255 / 8 |
| [6c572a8a](https://github.com/Anemll/anemll-forge/commit/6c572a8a1cada0dd4dc3e1dcc2ad95ce0436a412) | main | Profile release deployment | `VALIDATION_M5_RELEASE_0_2.md` | 69 / 0 |
| [86b17c30](https://github.com/Anemll/anemll-forge/commit/86b17c30ac1a6d1096e301681f1bdf3aa65dc483) | side | Compare divergence against quantized peer | `run_compare.py` | 1559 / 0 |
| [450c9bab](https://github.com/Anemll/anemll-forge/commit/450c9babceecf8bf8888d7d18504c0b462857ba2) | main | Restore quantization recipe | `qat_corpus_prompts.json` | 4663 / 68 |
| [b48f3c01](https://github.com/Anemll/anemll-forge/commit/b48f3c01311561faeb83b2e754406df840d48ad9) | main | Guard scales and teacher precision | `test_quantization_training.py` | 73 / 11 |
| [4adbde2e](https://github.com/Anemll/anemll-forge/commit/4adbde2efb2f12a5a517d2b582ca9d75a25a3f1f) | main | Test training controls and calibration | `test_quantization_training.py` | 208 / 29 |
| [61351e61](https://github.com/Anemll/anemll-forge/commit/61351e61d51eef158754d82b8ae6c5a280beb92f) | main | Integrate training changes | `qat_corpus_prompts.json` | 4911 / 75 |
| [92b51ea8](https://github.com/Anemll/anemll-forge/commit/92b51ea840e58b46cfb8c2bb7e71ce73b71e0003) | side | Explain projection lowering | `QUANTIZATION.md` | 30 / 6 |
| [1da08364](https://github.com/Anemll/anemll-forge/commit/1da08364dd06dc89e168ee634276ccfe08cd9281) | side | Scope acceleration measurements | `QUANTIZATION.md` | 28 / 1 |
| [331b45e2](https://github.com/Anemll/anemll-forge/commit/331b45e2908644ce2f5ff16ae744eb2c063d7837) | side | Correct release attribution | `QUANTIZATION.md` | 3 / 3 |
| [8b07712a](https://github.com/Anemll/anemll-forge/commit/8b07712a9feeda887814dc8a2d504dcfbaa793bb) | side | Diagram cache encoding | `attention-precision.svg` | 94 / 8 |
| [e7d61f1f](https://github.com/Anemll/anemll-forge/commit/e7d61f1fb24f5cee16adc0684f906f1f5b931f0a) | side | Separate attention precision from W8A8 | `attention-precision.svg` | 57 / 49 |
| [3fecd354](https://github.com/Anemll/anemll-forge/commit/3fecd3549cf56be38eb69f78bd420d6638aa1374) | side | Explain blocked verification | `QUANTIZATION.md` | 52 / 7 |
| [f58a8f53](https://github.com/Anemll/anemll-forge/commit/f58a8f5308e2c31e0a8a7175ac0a6136de0df7cc) | side | Qualify block comparisons | `QUANTIZATION.md` | 2 / 0 |
| [a13b4c7c](https://github.com/Anemll/anemll-forge/commit/a13b4c7cb6ea548e05dfb900a671a96ac5107e4d) | side | Illustrate scale overhead | `vector-3bpw.svg` | 109 / 4 |
| [4e044586](https://github.com/Anemll/anemll-forge/commit/4e044586c932d753dd3cd81cc2c565badf7992b1) | main | Link paper | `README.md` | 2 / 0 |
| [0a547865](https://github.com/Anemll/anemll-forge/commit/0a547865026689847fc020e30240024bdf464183) | main | Convert only selected draft rows | `dflash2_coreai_drafter.py` | 8 / 3 |
| [b30a3349](https://github.com/Anemll/anemll-forge/commit/b30a33490fd795cdd437e951064fb01fa73fc699) | main | Free retired context cache | `qwen38_coreai_model.py` | 23 / 4 |
| [f52a8de1](https://github.com/Anemll/anemll-forge/commit/f52a8de120e12af4ac3e9098b90a1162562f0de4) | main | Read prefill width from manifest | `qwen38_coreai_model.py` | 16 / 14 |
| [b761075e](https://github.com/Anemll/anemll-forge/commit/b761075ec6269e31cb93a8e80c57757d5ca37f04) | main | Guard loops and lost logs | `qwen38_server.py` | 54 / 14 |
| [87fbad48](https://github.com/Anemll/anemll-forge/commit/87fbad48f37159bbdf5a31b57adfd890949bcbea) | main | Test minimum probability sampling | `test_server_sampling.py` | 90 / 7 |
| [7ed0a751](https://github.com/Anemll/anemll-forge/commit/7ed0a75140479fd1673831db5c137f066de4b752) | main | Probe per-entry footprint | `neural_mem.py` | 88 / 0 |
| [09405db4](https://github.com/Anemll/anemll-forge/commit/09405db4bf4831186ce8dc3de9512842813f05d3) | main | Find orphan specializations | `ane_cache_cleanup.py` | 131 / 0 |
| [c0cb79b1](https://github.com/Anemll/anemll-forge/commit/c0cb79b1b48f897f3298d0e05517e81c836b0ed4) | main | Include stale graph compilation directories | `ane_cache_cleanup.py` | 25 / 0 |
| [458ce317](https://github.com/Anemll/anemll-forge/commit/458ce317ebf5a25590bf435a4247eaeeb9f85356) | main | Propagate shutdown to children | `test_forge_child.py` | 132 / 2 |
| [5bdc153c](https://github.com/Anemll/anemll-forge/commit/5bdc153c8764592c8472c5c2715e8c46cd465e5d) | main | Detect failed specializations | `ane_cache_cleanup.py` | 69 / 14 |
| [15f58296](https://github.com/Anemll/anemll-forge/commit/15f58296c71b35b94ec9d3b1b25fb62a555447a4) | main | Extend context presets | `qwen38_pi_config.py` | 4 / 3 |
| [038a5107](https://github.com/Anemll/anemll-forge/commit/038a510753314c349df7514f113cf7598d9f8d41) | main | Avoid remote mapping for hot tables | `mapped_files.py` | 161 / 5 |
| [3921e714](https://github.com/Anemll/anemll-forge/commit/3921e7146ceebb1d99962d5723ca592a7d2f3e92) | main | Expose long-prefill progress | `qwen38_server.py` | 53 / 4 |
| [81de2f90](https://github.com/Anemll/anemll-forge/commit/81de2f9089321697182232d9b64cdfbe2dcb9b06) | main | Widen long verification tiles | `qwen38_coreai_build.py` | 9 / 2 |
| [fc54a106](https://github.com/Anemll/anemll-forge/commit/fc54a106d74b937550f3e9682cd9cc82da7d6126) | main | Update launcher test doubles | `test_launcher.py` | 3 / 3 |
| [95e1e191](https://github.com/Anemll/anemll-forge/commit/95e1e191ab312c796814f5800623714bca9f0873) | main | Share target vocabulary projection | `dflash2_coreai_drafter.py` | 41 / 10 |
| [1878f494](https://github.com/Anemll/anemll-forge/commit/1878f494abd8333ac3d77392c07edb5f2ceeacc1) | main | Adapt prompt tiles to capacity | `test_prefill_rows.py` | 226 / 42 |
| [f35a8a69](https://github.com/Anemll/anemll-forge/commit/f35a8a69e23fbd7c1b90a8741184eee9013d6fef) | main | Refresh context help | `qwen38_server.sh` | 4 / 2 |
| [9fd23805](https://github.com/Anemll/anemll-forge/commit/9fd238059db2c89edec19551f55d1f58ee20344b) | main | Profile large contexts by workload | `V02_192K_SWEEP_2026-10-18.md` | 165 / 0 |
| [c7db85b9](https://github.com/Anemll/anemll-forge/commit/c7db85b9079bc8b77f56ea2e993487fab81290c2) | main | Publish memory changes | `RELEASE_NOTES_v0.2.1.md` | 162 / 2 |
| [0affcef3](https://github.com/Anemll/anemll-forge/commit/0affcef395d35fed90625147edb5977af69af32f) | main | Pin interpreter identity | `RELEASE_NOTES_v0.2.1.md` | 1 / 1 |
| [49aa72c1](https://github.com/Anemll/anemll-forge/commit/49aa72c1de9cad73ac322308a391d3ab7a6333ec) | main | Prune entries above requested cap | `ctx_variant.py` | 286 / 0 |
| [b8ec08b3](https://github.com/Anemll/anemll-forge/commit/b8ec08b39579e2d5ada525fc197e0888c47754f5) | main | Explain capped compile workflow | `RELEASE_NOTES_v0.2.1.md` | 39 / 25 |
| [13a9eda8](https://github.com/Anemll/anemll-forge/commit/13a9eda80f3a7a4de9975addbed2a62e5e930a8e) | main | Document smoke procedure | `RELEASE_NOTES_v0.2.1.md` | 15 / 1 |
| [d86960a8](https://github.com/Anemll/anemll-forge/commit/d86960a88204194a4493330642944cbc15d56741) | main | Tabulate context memory | `RELEASE_NOTES_v0.2.1.md` | 19 / 9 |
| [c6922872](https://github.com/Anemll/anemll-forge/commit/c6922872ec0b7c52a9d33702c26a5209545eff6d) | main | Label memory section | `RELEASE_NOTES_v0.2.1.md` | 3 / 1 |
| [47f7dd11](https://github.com/Anemll/anemll-forge/commit/47f7dd1132784d3048d3d11a0a6ea1c67e979800) | main | Separate artifact and runtime revisions | `RELEASE_NOTES_v0.2.1.md` | 9 / 1 |
| [1d81ec46](https://github.com/Anemll/anemll-forge/commit/1d81ec4661e3515c09240c0caaa2f26625bab05d) | main | Compare capped throughput | `RELEASE_NOTES_v0.2.1.md` | 4 / 4 |
| [703131eb](https://github.com/Anemll/anemll-forge/commit/703131ebaa8fb43180926e2fbe4480ceaa445bdf) | main | Correct variant timing note | `ctx_variant.py` | 2 / 2 |
| [85501a15](https://github.com/Anemll/anemll-forge/commit/85501a15f520d88af8b070364b7ebf1196420da2) | side | Segment cache history | `m6_kv_state_check.py` | 909 / 18 |
| [d96b7ae6](https://github.com/Anemll/anemll-forge/commit/d96b7ae65e52b29f80389b5458662a35452f24b1) | side | Prototype mixed-engine prompt processing | `manifest_all64.json` | 22191 / 0 |
| [bbcd210b](https://github.com/Anemll/anemll-forge/commit/bbcd210b1f257dcf7acb67dce2763cfc1e8b3c80) | side | Test short prompts and cache reuse | `shortfix_check.py` | 852 / 58 |
| [63d03edc](https://github.com/Anemll/anemll-forge/commit/63d03edc6f5ebacab57c15895a1791aa64940da4) | side | Reduce host decode work | `test_server_decode.py` | 761 / 65 |
| [e1a15637](https://github.com/Anemll/anemll-forge/commit/e1a156376b39804f672a427b45e33902d0979a3d) | side | Default to contiguous history | `qwen38_coreai_model.py` | 2 / 0 |
| [9c18f068](https://github.com/Anemll/anemll-forge/commit/9c18f068ee3dfb5863d21b89820f72d38fec439e) | side | Preserve system state across summaries | `v8_server.py` | 249 / 33 |
| [f10960e1](https://github.com/Anemll/anemll-forge/commit/f10960e18e0fa481ce8791b98cbdc33fa249f72c) | side | Memoize matching and compare decode paths | `v8_server.py` | 149 / 0 |
| [000659b8](https://github.com/Anemll/anemll-forge/commit/000659b87caf134645e2f6147e91c4cd2fc89edc) | side | Probe alternate history attention | `decode_attn_flash2.swift` | 768 / 5 |
| [bbbb5858](https://github.com/Anemll/anemll-forge/commit/bbbb58583249710ed289f8a748be48f486afc9da) | side | Offload long verification history | `dec_kernels_r.metal` | 6230 / 1 |
| [9c110ec8](https://github.com/Anemll/anemll-forge/commit/9c110ec830de476aca0365fdb5662915e304e946) | side | Archive matched serving runs | `decode_kernel_and_bandwidth_runs.txt` | 7849 / 0 |
| [3aa9e4ae](https://github.com/Anemll/anemll-forge/commit/3aa9e4ae019901fc248059e14a3722842fafc268) | side | Explain hybrid schedule | `ARTICLE_ANE_GPU_M6.md` | 745 / 55 |
| [7f512029](https://github.com/Anemll/anemll-forge/commit/7f512029a9931cb1a50328f6bcb81b1dd0578cd3) | side | Revise coupling description | `ARTICLE_ANE_GPU_M6.md` | 91 / 16 |
| [3d96cb9c](https://github.com/Anemll/anemll-forge/commit/3d96cb9c452088708514edb7d54785ca9de0edd6) | side | Correct slide references | `README.md` | 1 / 1 |
| [0071a998](https://github.com/Anemll/anemll-forge/commit/0071a99801931d7969ffbc55d6b35f0f06930845) | side | Mark experimental deployment | `README.md` | 19 / 3 |
| [e413a6d9](https://github.com/Anemll/anemll-forge/commit/e413a6d987a97125ed60b68cdf53907588fb668e) | side | Probe palette lowering on one layer | `lut8_a8_L36.json` | 150 / 7 |
| [3ba2e001](https://github.com/Anemll/anemll-forge/commit/3ba2e001a68ecf90342124c7dc2929dcfa57171b) | side | Correct export availability | `ARTICLE_ANE_GPU_M6.md` | 17 / 10 |
| [8f15157b](https://github.com/Anemll/anemll-forge/commit/8f15157b3ca5773816a02785dbc4c5bdfb7c2678) | side | Inventory reproduction dependencies | `README.md` | 17 / 4 |
| [4170ddf2](https://github.com/Anemll/anemll-forge/commit/4170ddf28e8ce09a3c593960e3f0a1953fe45dee) | side | Classify generated inputs | `README.md` | 11 / 10 |
| [912925f7](https://github.com/Anemll/anemll-forge/commit/912925f7f0579c0918786267a7457f7abb36e597) | side | Update research links | `DECODE_GPU_ATTENTION.md` | 11 / 3 |
| [fe8de185](https://github.com/Anemll/anemll-forge/commit/fe8de185d7ff45e5663a21f2ecfd3d9e1f2ffe40) | side | Reuse score scratch and probe GPU wake cost | `iorep_channels_idle.txt` | 145999 / 228 |
| [0d648265](https://github.com/Anemll/anemll-forge/commit/0d6482657c509bacbd37dd519ef6b9c7e7ba6914) | side | Simulate tree verification | `chain_v1.json` | 6619 / 0 |
| [abe5f1f2](https://github.com/Anemll/anemll-forge/commit/abe5f1f2d62741098f0aabf0a6e27b552b49b372) | side | Serve branched candidates | `tree8_branched_v1.json` | 4368 / 11 |
| [1416fa04](https://github.com/Anemll/anemll-forge/commit/1416fa04fd0ca7ffbf387ad9581d96f71b2e68f1) | side | Profile wide verifier build | `build_p16.log` | 2528 / 22 |
| [6e9d5d27](https://github.com/Anemll/anemll-forge/commit/6e9d5d27e74e9736dbd3d713dab4af33edd780a6) | side | Compare replay yield with verifier cost | `replay_j3r3.json` | 5640 / 21 |
| [4825de3b](https://github.com/Anemll/anemll-forge/commit/4825de3b012b52111a6a1fd150bdf6bc49da7b88) | side | Expand replay distributions | `replay_mt-bench.json` | 4840 / 8 |
| [5db25a8b](https://github.com/Anemll/anemll-forge/commit/5db25a8b9a7031a13dbc8ac6715ac513a31ba0b1) | side | Check branched state tape | `tree8c_topc1.json` | 9681 / 21 |
| [0077cbc2](https://github.com/Anemll/anemll-forge/commit/0077cbc2e655e0cb2fb7cbab16a9c84234eb3bc0) | side | Sweep adapter quantization | `b7_adapter_lut4_gsm8k.json` | 5427 / 2 |
| [7af6c5b5](https://github.com/Anemll/anemll-forge/commit/7af6c5b5b7e8d7d12f42a2c572427f7cc3e3c3c6) | side | Price serial draft overhead | `b8_sched_J0-R0_gsm8k.json` | 14341 / 12 |
| [8b1070fe](https://github.com/Anemll/anemll-forge/commit/8b1070fed387e301a04771a48b6241a17210ffa3) | side | Estimate overlap alternatives | `c3_skip_all7_J1-R1_gsm8k.json` | 19999 / 8 |
| [e2909871](https://github.com/Anemll/anemll-forge/commit/e2909871dbc5e4f2564f0fc097ed1b420ea8de59) | side | Probe memory peaks and exact convolutions | `prefill_mem_alone.json` | 11088 / 7 |
| [ed6247df](https://github.com/Anemll/anemll-forge/commit/ed6247df253aafb54ef25839682d08d216d477d2) | side | Benchmark correction path | `d4_cap3.json` | 8495 / 0 |
| [caafd4a6](https://github.com/Anemll/anemll-forge/commit/caafd4a640254db003451f99a32c1bdcbf615515) | side | Record rejected adapter tradeoff | `e2_w4a8tok_J0-R0_gsm8k.json` | 17916 / 6 |
| [220c4841](https://github.com/Anemll/anemll-forge/commit/220c4841708126050baa19be3b33c58c8dc25497) | side | Compare broad trees and lookup | `s170_auto.json` | 10957 / 0 |
| [b735a67e](https://github.com/Anemll/anemll-forge/commit/b735a67e65784f7681cd037f52bc8183b0662faf) | side | Replay lookup on trajectories | `replay_sim.json` | 2665 / 0 |
| [e190ce53](https://github.com/Anemll/anemll-forge/commit/e190ce53e589953b59c4a9c7da1be4059d7b5f58) | side | Compare end-to-end verification policies | `u1_chainlk.reparsed.json` | 23386 / 8 |
| [55bb870e](https://github.com/Anemll/anemll-forge/commit/55bb870e647664fa9855bd934358fdcbd237d69d) | side | Change experimental serving default | `served_tree8_ca.json` | 2838 / 6 |
| [3692ad34](https://github.com/Anemll/anemll-forge/commit/3692ad348fedcf7ea665303ca4389e173b5587d7) | side | Investigate stale draft ring | `v8_server.pre_ringsnap.py` | 3189 / 3 |
| [8225c534](https://github.com/Anemll/anemll-forge/commit/8225c5346cf49d6211a790f6d1e58b81385e2359) | side | Repair snapshot restore | `ringfix_server_0731.log` | 975 / 3 |
| [6dfeb55f](https://github.com/Anemll/anemll-forge/commit/6dfeb55f9e83f06702290d1de6042fce43df3bd0) | side | Identify sampling bypass | `pi_decode.json` | 8150 / 0 |
| [fb0775bd](https://github.com/Anemll/anemll-forge/commit/fb0775bd3ebedcf0f9ccefeaae5d53bf3ed7a229) | side | Walk tree under sampled policy | `tree_s_ca.json` | 6563 / 27 |
| [1c4f8a95](https://github.com/Anemll/anemll-forge/commit/1c4f8a95514d6d2eb180fe35ce6d75484e416d1e) | side | Scrub stale cache rows | `lo_fresh_2k.json` | 4773 / 3 |
| [815416c5](https://github.com/Anemll/anemll-forge/commit/815416c50b4b47c756105cd29f3ff17732f901ea) | side | Clarify attention crossover | `REVIEW_PROMPT.md` | 13 / 9 |
| [959bac25](https://github.com/Anemll/anemll-forge/commit/959bac2555afcd0128c91ee97efe0fe1cd3a8d94) | side | Test transactional restore | `restore_fault_unit.py` | 305 / 19 |
| [a33006aa](https://github.com/Anemll/anemll-forge/commit/a33006aa1fc86b300273c0e310860c02dde6743f) | side | Reverse sampling trial order | `widths_summary.json` | 24774 / 3 |
| [0d2ac52b](https://github.com/Anemll/anemll-forge/commit/0d2ac52b00ffa32091d689ae27b769908e796028) | side | Record follow-up queue | `tasks.md` | 31 / 0 |
| [359c2c1e](https://github.com/Anemll/anemll-forge/commit/359c2c1e2419b8f4c16a8fdac462739617870525) | side | Report failed branch ranking | `tslog_s.json` | 10697 / 10 |
| [829731a5](https://github.com/Anemll/anemll-forge/commit/829731a5ee9e3174a7bea4106323cc65743063b4) | side | Condition lookup on yield | `lga_yield_sca.json` | 30523 / 6 |
| [a1100314](https://github.com/Anemll/anemll-forge/commit/a1100314006213601ecaf19e7df87c6bbd15c0eb) | side | Reverse lookup order | `long_agent_v1.json` | 30018 / 4 |
| [ef0375d0](https://github.com/Anemll/anemll-forge/commit/ef0375d0bdcb3818ff8e1c676a83b384ea395dff) | side | Adjust gate by context | `lcg_ctx_a_long.json` | 29797 / 11 |
| [38a964f1](https://github.com/Anemll/anemll-forge/commit/38a964f11bfe2d904b8653d038cd1095e8d6c938) | side | Test on disjoint sessions | `holdout_results.json` | 10713 / 0 |
| [23d71322](https://github.com/Anemll/anemll-forge/commit/23d713223d1af218c7c86f6c93b480ffd779bdee) | side | Separate reasoning spans | `sim.json` | 42925 / 8 |
| [6a3c564e](https://github.com/Anemll/anemll-forge/commit/6a3c564ebee2df8a4a8110336bae6a0a41c8ee15) | side | Summarize feasibility estimates | `README.md` | 145 / 0 |
| [76259392](https://github.com/Anemll/anemll-forge/commit/76259392b28c6e8f2e348cc6ab9f7ac9f1593988) | side | Record accelerator handoff stall | `dprof_g.json` | 4132 / 0 |
| [fa13026b](https://github.com/Anemll/anemll-forge/commit/fa13026b6e1c712f193f8b7e797bf576bec55d61) | side | Prototype tiled recurrence | `gdn_chunk.metal` | 1512 / 0 |
| [6d72c823](https://github.com/Anemll/anemll-forge/commit/6d72c823298c5729c129c318109330688801be55) | side | Prioritize decode probes | `dink_ab.sh` | 257 / 1 |
| [99a962cb](https://github.com/Anemll/anemll-forge/commit/99a962cbf10faeb96e663f8c150f11e67e1dc59d) | side | Reject tree policy variant | `dk_br_b_long7200.json` | 39784 / 0 |
| [0080c332](https://github.com/Anemll/anemll-forge/commit/0080c33228d3be09e125e5e368796f4907207db1) | side | Probe intermediate capacities | `rung_probe.json` | 940 / 4 |
| [91fafa26](https://github.com/Anemll/anemll-forge/commit/91fafa26f597040bc2fba4550870155e668eca29) | side | Build sliced verifier | `build_dec8t_chunk.py` | 986 / 0 |
| [cdb61814](https://github.com/Anemll/anemll-forge/commit/cdb6181479ba1991aa2e1b5dc4d832b4f2138ca2) | side | Stop at storage guard | `README.md` | 120 / 6 |
| [f9a21c7f](https://github.com/Anemll/anemll-forge/commit/f9a21c7f65118f0b9a0550c42b8e5655cc5fee43) | side | Test two intermediate rungs | `sl_sv_b_s7200.json` | 27798 / 1 |
| [f3f422bf](https://github.com/Anemll/anemll-forge/commit/f3f422bff2f6bffb47bb8532680fa7b2806466db) | side | Compare four rungs | `sl_kc2_g.json` | 27025 / 10 |
| [a7261b92](https://github.com/Anemll/anemll-forge/commit/a7261b9208946e445bbc3c9707897c6b9fa1bcb6) | side | Deploy sliced variant | `served_slice4.json` | 306 / 0 |
| [fb9a0abb](https://github.com/Anemll/anemll-forge/commit/fb9a0abbf28036884606f8f4b1e8a5dc1e245c22) | side | Describe branch-local verification | `TREE_VERIFY.md` | 261 / 0 |
| [05fa3bfd](https://github.com/Anemll/anemll-forge/commit/05fa3bfd9a282ac73692f631f65e3cc71ea0338d) | side | Remove pacing aside | `TREE_VERIFY.md` | 0 / 2 |
| [371aaf6c](https://github.com/Anemll/anemll-forge/commit/371aaf6cd5d167bb34121b02dca0f4c2d6b6580e) | side | Diagram cache slicing | `02-tree8-method.svg` | 1882 / 0 |
| [cd37af97](https://github.com/Anemll/anemll-forge/commit/cd37af97a6e4b518746e204546db0a230fc3a95c) | side | Trace related work | `TREE_VERIFY.md` | 96 / 12 |
| [d67fa588](https://github.com/Anemll/anemll-forge/commit/d67fa5881327a37975c3397b0e44689c33f914dd) | side | Add competing tree implementation | `TREE_VERIFY.md` | 11 / 0 |
| [b61f4e26](https://github.com/Anemll/anemll-forge/commit/b61f4e26b3eedb431ea40ccf47d187bdda240253) | side | Correct citation | `TREE_VERIFY.md` | 1 / 1 |
| [3ca26f26](https://github.com/Anemll/anemll-forge/commit/3ca26f262d16a9a4d2eb2402eff0b693647ca8a9) | side | Narrow novelty claims | `TREE_VERIFY.md` | 79 / 3 |
| [6ceef3d7](https://github.com/Anemll/anemll-forge/commit/6ceef3d73f0ea7e61fc1575813e62b7b73223315) | side | Revise evidence attribution | `02-tree8-method.svg` | 338 / 342 |
| [feaaf50c](https://github.com/Anemll/anemll-forge/commit/feaaf50c216f019a982b68be870cd77e16d8f54a) | side | Review untested options | `PAPER_SWEEP.md` | 59 / 0 |
| [dd809cde](https://github.com/Anemll/anemll-forge/commit/dd809cde9377ca9115b8471e3d2d5e6f6b669f5d) | side | Estimate offline yield ceiling | `probe_rescore.py` | 476 / 0 |
| [1c092a1a](https://github.com/Anemll/anemll-forge/commit/1c092a1a8f47d6641dc33f36763a674d1bcb355a) | side | Report engine occupancy | `PAPER_SWEEP.md` | 26 / 0 |
| [cd51b69c](https://github.com/Anemll/anemll-forge/commit/cd51b69ca18c1f5d3abb245b52dda304406e96d9) | side | Prepare speculative overlap probes | `dflash_stale_replay.py` | 164 / 0 |
| [bbc035b4](https://github.com/Anemll/anemll-forge/commit/bbc035b4c3b0612ada3e7d1c1e768ce9537982a1) | side | Automate paired measurement window | `window_22nov.sh` | 245 / 0 |
| [3da5db3b](https://github.com/Anemll/anemll-forge/commit/3da5db3bde7a55dea66861fd399c4fcceeeccda0) | side | Ensure unique result labels | `window_22nov.sh` | 15 / 15 |
| [4cb7aaa0](https://github.com/Anemll/anemll-forge/commit/4cb7aaa02519e3d36c39e86cc98e7a50a8f53853) | side | Check transition memory | `mem_old_g_w2.json` | 6175 / 0 |
| [10ef31d9](https://github.com/Anemll/anemll-forge/commit/10ef31d9c6cfbb003993e1f59a9b0f5d3ddbb05f) | side | Bound savings from commit fusion | `dflash_stale_replay.py` | 19 / 8 |
| [71657b9d](https://github.com/Anemll/anemll-forge/commit/71657b9dec0bb537f183d0364d7f40313609c3cb) | side | Simulate changed sampling | `truncate.json` | 131 / 0 |
| [f2f96e21](https://github.com/Anemll/anemll-forge/commit/f2f96e21bfd5296d10bdaa25b8c06f214210d3f1) | side | Replay stale features | `stale_cpu.json` | 246 / 0 |
| [d51fa684](https://github.com/Anemll/anemll-forge/commit/d51fa684fdc1cfd2fb6a5e4d0ab20166510781ae) | side | Plan relay training | `DFLOW_PLAN.md` | 142 / 0 |
| [e75f43aa](https://github.com/Anemll/anemll-forge/commit/e75f43aaf880a8a420ed5f0baa42eda1c70d1a23) | side | Qualify acceptance reasoning | `TREE_VERIFY.md` | 57 / 2 |
| [de4d2219](https://github.com/Anemll/anemll-forge/commit/de4d2219e65400b3ba58ab698e85f344e3664909) | side | Release obsolete GPU views | `memleak_new_r1.server.log` | 1996 / 1 |
| [d40a8c7e](https://github.com/Anemll/anemll-forge/commit/d40a8c7e6765225cab84a7f48f1a797d615883d6) | side | Package lifetime repair | `gpu_v8_f8q.pre_unwrap.swift` | 1639 / 2 |
| [f1ed21df](https://github.com/Anemll/anemll-forge/commit/f1ed21dfe344329eb227e84bd7b4771355d582a1) | side | Replay fixed candidate spine | `spine_replay.py` | 221 / 21 |
| [3a63f51f](https://github.com/Anemll/anemll-forge/commit/3a63f51feca8fa205adf36f9d936273f664fc9a5) | side | Package portable verifier | `gpu_tables_kit.py` | 1458 / 23 |
| [9f1e96f2](https://github.com/Anemll/anemll-forge/commit/9f1e96f22145494e7a52e052bd128ad99348a2f2) | side | Inventory deployment kit | `README.md` | 14 / 0 |
| [eeb8ab3f](https://github.com/Anemll/anemll-forge/commit/eeb8ab3fa4e8083b11dac92628c5908e1d511a49) | side | Link hybrid results | `README.md` | 11 / 2 |
| [c9ffb58a](https://github.com/Anemll/anemll-forge/commit/c9ffb58ae08e275a365dfe5fe69e35ee03de2c30) | side | Index tree research | `README.md` | 94 / 23 |
| [be1105aa](https://github.com/Anemll/anemll-forge/commit/be1105aa4c13671c26a733776860d720ce360a5f) | side | Automate staged deployment | `agent_deploy.sh` | 245 / 1 |
| [bb87b1f4](https://github.com/Anemll/anemll-forge/commit/bb87b1f40e664f9630c8fd41306a2d87c6abbe37) | side | Refresh measured article | `TREE_VERIFY.html` | 721 / 5 |
| [f5d5c553](https://github.com/Anemll/anemll-forge/commit/f5d5c553e35c24da4e1034ba32431f8c0f4c0a13) | side | Ship client profile | `live-throughput-status.ts` | 685 / 21 |
| [874bd524](https://github.com/Anemll/anemll-forge/commit/874bd5246296c0350481006fec224ebcc5297c7d) | side | Clarify hybrid explanation | `EXPLAINER_ANE_GPU_M6.html` | 235 / 17 |
| [a7ccdefe](https://github.com/Anemll/anemll-forge/commit/a7ccdefed5114e28bf8373c22514f88cea1bec60) | side | Record reasoning session | `pagoda_high_requests.txt` | 49 / 0 |
| [a64d09b0](https://github.com/Anemll/anemll-forge/commit/a64d09b00a1af647fd62a4061b3cf0d65de5f411) | side | Simplify explanation | `TREE_VERIFY_SIMPLE.html` | 320 / 205 |
| [40f09d71](https://github.com/Anemll/anemll-forge/commit/40f09d716b9629045b064dfd5dab5908e2498a57) | side | Publish probes and prompts | `gdn_chunk.metal` | 2261 / 0 |
| [4235c874](https://github.com/Anemll/anemll-forge/commit/4235c874fbfc426d6c38741e8651c49928b8d350) | side | Sequence reproduction steps | `ARTICLE_ANE_GPU_M6.md` | 19 / 12 |
| [b23a7a3a](https://github.com/Anemll/anemll-forge/commit/b23a7a3a632e3720ce48ad4b1ddf612659732215) | side | Add reproduction appendix | `TREE_VERIFY.html` | 20 / 2 |
| [b61ea2e1](https://github.com/Anemll/anemll-forge/commit/b61ea2e1fe86cc982cedec32aa649b89afb5f47e) | side | Clarify hardware title | `TREE_VERIFY_SIMPLE.html` | 11 / 9 |
| [c83498c1](https://github.com/Anemll/anemll-forge/commit/c83498c1baaf48e683e9d99706cc172ecb92d344) | side | Repair article navigation | `TREE_VERIFY_SIMPLE.html` | 4 / 2 |
| [353917da](https://github.com/Anemll/anemll-forge/commit/353917da254b1be56cdf43ce19cc66bbf04b4152) | side | Visualize acceptance | `TREE_VERIFY_SIMPLE.html` | 8 / 0 |
| [f4ea6e3b](https://github.com/Anemll/anemll-forge/commit/f4ea6e3bd9bf859c94eaecdb28f1d472a2e03a25) | side | Illustrate branch-local state | `TREE_VERIFY_SIMPLE.html` | 8 / 0 |
| [a85666ac](https://github.com/Anemll/anemll-forge/commit/a85666acc398d72401c2b134f88bb01c9b52ea8a) | side | Illustrate pruning | `TREE_VERIFY_SIMPLE.html` | 10 / 11 |
| [686d7bb1](https://github.com/Anemll/anemll-forge/commit/686d7bb1f6754e43986497e1aae644643168a599) | side | Show mask construction | `TREE_VERIFY_SIMPLE.html` | 194 / 87 |
| [5a044675](https://github.com/Anemll/anemll-forge/commit/5a044675d26a8189e3f9e01592db6547300ae3e6) | side | Add animation controls | `TREE_VERIFY.html` | 62 / 10 |
| [b0f6788b](https://github.com/Anemll/anemll-forge/commit/b0f6788bd8f3cb44392cff2001330f0000f6a3d0) | side | Index illustrations | `TREE_VERIFY_SIMPLE.html` | 11 / 11 |
| [20f426f7](https://github.com/Anemll/anemll-forge/commit/20f426f701427b2d3a97747f6085a5e018ea9ba7) | side | Refresh evidence identifiers | `README.md` | 9 / 9 |
| [1e20e308](https://github.com/Anemll/anemll-forge/commit/1e20e30882b743dc95276f675cadbea7fdf6148f) | side | Cite alternative decoder | `TREE_VERIFY.html` | 24 / 3 |
| [7e9627c5](https://github.com/Anemll/anemll-forge/commit/7e9627c5daca33c3845df5df0c5e3b1ee63c86c5) | side | Forward tree flags | `DEPLOY.md` | 13 / 2 |
| [27a48e8e](https://github.com/Anemll/anemll-forge/commit/27a48e8eda72b179260e89812b43840fa1b86d20) | side | Probe adapter side path | `base_r2k32k.json` | 9148 / 22 |
| [6215433e](https://github.com/Anemll/anemll-forge/commit/6215433ee1ff62b6cff919e2e69b2db373991855) | side | Split prompt layers between hosts | `e0_out.json` | 3599 / 0 |
| [d240d00a](https://github.com/Anemll/anemll-forge/commit/d240d00ac85f2b52fc7cda8d547b6c09f81d97cd) | side | Validate pipeline integration | `pp2_stage.py` | 4159 / 183 |
| [2394364d](https://github.com/Anemll/anemll-forge/commit/2394364d31ec3c735763388b5fe472219e6d9d7e) | side | Distribute tree branches | `dual_tree.py` | 19138 / 1 |
| [5f346783](https://github.com/Anemll/anemll-forge/commit/5f3467839216a485e33e69e9300be635af0d43e8) | side | Track per-request gain | `v7_smoke.json` | 488 / 9 |
| [62bb2acc](https://github.com/Anemll/anemll-forge/commit/62bb2accdb899ed28f756d89a5d988248381c1ca) | side | Separate distributed roles | `HANDOFF.md` | 251 / 0 |
| [e5319f56](https://github.com/Anemll/anemll-forge/commit/e5319f56ae25a5fb8349755606ebd822d089f746) | side | Review tensor split gates | `v7b_smoke.json` | 311 / 0 |
| [cfa1f924](https://github.com/Anemll/anemll-forge/commit/cfa1f924122b35797b3bcdfc7036d5a29f6316ea) | side | Reproduce attention stage | `review1_m6b.log` | 209 / 0 |
| [7d6f5caa](https://github.com/Anemll/anemll-forge/commit/7d6f5caa9a73660907fa795cf0458e13ae2d5aeb) | side | Smoke-test distributed parity | `forge_smoke.json` | 441 / 1 |
| [be9f4f49](https://github.com/Anemll/anemll-forge/commit/be9f4f490879b499115b2e323794ca725c3622e9) | side | Attribute socket delay | `tp2_arch3a_v2_stages.m` | 2811 / 3 |
| [193324c8](https://github.com/Anemll/anemll-forge/commit/193324c8dc79392b29b95408b64ff92ecde7f348) | side | Avoid duplicate watchdogs | `run_window1.sh` | 6 / 6 |
| [54549d13](https://github.com/Anemll/anemll-forge/commit/54549d1307557f499507fd53daa1318960a6f899) | side | Check shared-memory transport | `smoke.json` | 264 / 0 |
| [7aa756a4](https://github.com/Anemll/anemll-forge/commit/7aa756a40921ff5f4d1d5516812d7a5e0094045d) | side | Archive full-depth timing | `HANDOFF.md` | 584 / 0 |
| [99e47661](https://github.com/Anemll/anemll-forge/commit/99e4766126997bf713c0242a952afbd9427e3aa5) | side | Compare replica and shard modes | `dual_long.json` | 2513 / 1 |
| [49ea5681](https://github.com/Anemll/anemll-forge/commit/49ea568197f711bb99779c4fdfdb8b841cea5d92) | side | Review worker revisions | `HANDOFF.md` | 30 / 0 |
| [8b2631e4](https://github.com/Anemll/anemll-forge/commit/8b2631e4c9bcf6ec421a2f5221ce3816bcd760ea) | side | Report early interactive sessions | `v8_server_dual_20261125-1744.log` | 646 / 0 |
| [acc2d43b](https://github.com/Anemll/anemll-forge/commit/acc2d43b06915590ffb16ea6d1107fa1d50653a3) | side | Test worker failures | `B_long7.json` | 5326 / 0 |
| [2ae8a0a9](https://github.com/Anemll/anemll-forge/commit/2ae8a0a9c04708134bfacbb97fdc428e5056fab7) | side | Measure pipelined prompt path | `restore_smoke.json` | 844 / 0 |
| [169c369b](https://github.com/Anemll/anemll-forge/commit/169c369b6d889b02a68cb8164dcfc4b5926c303b) | side | Record flat larger tile | `restore_smoke.json` | 578 / 0 |
| [d6ac5394](https://github.com/Anemll/anemll-forge/commit/d6ac539440a5fd0ea1114ef3292062a2601bf446) | side | Compare ANE-only prefill | `restore_smoke.json` | 847 / 0 |
| [b8c46a25](https://github.com/Anemll/anemll-forge/commit/b8c46a2512a2d9b54646cb65700028af570f6bb7) | side | Summarize prefill progression | `HANDOFF.md` | 39 / 0 |
| [1b3b72cc](https://github.com/Anemll/anemll-forge/commit/1b3b72cc77529a8655d2e1eed11ddd2b9e6271aa) | side | Document measurement procedure | `HANDOFF.md` | 51 / 0 |
| [60d591cd](https://github.com/Anemll/anemll-forge/commit/60d591cdb90c5ce3d8a577e0c7ec5655ca95245f) | side | Recover evicted specialization | `repair_1300.sh` | 135 / 0 |
| [b2b49a20](https://github.com/Anemll/anemll-forge/commit/b2b49a206711c4ce83638e89a08d87598ed2dfa9) | side | Correct event timestamp | `HANDOFF.md` | 1 / 1 |
| [62f0adf6](https://github.com/Anemll/anemll-forge/commit/62f0adf69b11b2605c793aa2db1456f99ae856f4) | side | Record cleanup of older builds | `HANDOFF.md` | 13 / 0 |
| [9f060041](https://github.com/Anemll/anemll-forge/commit/9f060041f771ff79b2291a3e3411d6fd08c17c89) | side | Analyze first live trace | `v8_server_1816-1819.log` | 141 / 0 |
| [fea8acff](https://github.com/Anemll/anemll-forge/commit/fea8acffbc3762430844aa12a5d3199f4ed749ed) | side | Analyze second live trace | `v8_server_1828-1842.log` | 206 / 0 |
| [97d8acd9](https://github.com/Anemll/anemll-forge/commit/97d8acd9441c67a869b00ba284a949b92fbc3f59) | side | Archive successive distributed experiments | `run_c0_1100_v2.out` | 15143 / 0 |
| [16dc6597](https://github.com/Anemll/anemll-forge/commit/16dc659763f33908b64472d65b65c26d5cfb687c) | side | Aggregate served request traces | `v8_server_0048-0112.log` | 724 / 0 |
| [ac248334](https://github.com/Anemll/anemll-forge/commit/ac2483342dd546ccb5d75cac123ebbfbeeaad267) | side | Profile context sweep | `c1_profile_sweep.json` | 2376 / 0 |
| [304df623](https://github.com/Anemll/anemll-forge/commit/304df623a57546ef669b2ce667124c85dc858c86) | side | Archive adapter controls | `forge_proxy.py` | 1627 / 0 |
| [122075c8](https://github.com/Anemll/anemll-forge/commit/122075c8326f4ba374f75db86ccaa7232140e0f0) | side | Archive interactive game trace | `v8_server_0035-0435.log` | 204 / 0 |
| [3eb0b0e7](https://github.com/Anemll/anemll-forge/commit/3eb0b0e7d39f36e6f6d08703d9a734244cade444) | side | Archive second GPU-draft trace | `v8_server_0035-0448.log` | 390 / 0 |
| [1191275d](https://github.com/Anemll/anemll-forge/commit/1191275debf40d0f4824dbb5fef4904cb04b6612) | side | Summarize distributed findings | `paper.md` | 479 / 0 |
| [8e83bd09](https://github.com/Anemll/anemll-forge/commit/8e83bd093469a314e4cf9859edaeb46782342dfd) | side | Revise evidence after review | `paper.md` | 196 / 147 |
| [18fb8cf3](https://github.com/Anemll/anemll-forge/commit/18fb8cf35f4a739a978573dc036860022044b6b3) | side | Add per-host footprint | `model_card_README.md` | 334 / 13 |
| [20d13cf9](https://github.com/Anemll/anemll-forge/commit/20d13cf943e736611ff61622d0cddf34209e0da5) | side | Visualize decode phases | `decode_cycle.html` | 419 / 0 |
| [add93eb2](https://github.com/Anemll/anemll-forge/commit/add93eb26053982626bf34c3dc9f2a6c1ba2c7bb) | side | Correct timing storyboard | `storyboard.md` | 53 / 0 |
| [1316a116](https://github.com/Anemll/anemll-forge/commit/1316a1161857d299035b9d67bfe40366760944af) | side | Fit visualization to viewport | `decode_cycle.html` | 86 / 76 |
| [6c7c2cdf](https://github.com/Anemll/anemll-forge/commit/6c7c2cdffb7333da6da2701082ce3faf553ac66b) | side | Clarify capacity guidance | `decode_cycle.html` | 24 / 22 |
| [88cfd59d](https://github.com/Anemll/anemll-forge/commit/88cfd59d56168202d016a829226fa8ea952d614a) | side | Highlight active stage | `decode_cycle.html` | 28 / 0 |
| [058119b1](https://github.com/Anemll/anemll-forge/commit/058119b1b7fce4e5aa91dd7fc1f090fbba302f84) | side | Estimate combined host budget | `paper.md` | 13 / 0 |
| [e6ff2bf1](https://github.com/Anemll/anemll-forge/commit/e6ff2bf1f31aa0c0de5670c8becbea2a6bac2368) | side | Scale playback to measurements | `decode_cycle.html` | 1345 / 294 |
| [fcd2d72f](https://github.com/Anemll/anemll-forge/commit/fcd2d72f5e162e47ad214243556378af6855048a) | side | Identify hybrid mode | `decode_cycle.html` | 4 / 4 |
| [1ba88686](https://github.com/Anemll/anemll-forge/commit/1ba886869543a30ba436253c70c2b19a955589a9) | side | Match comparison workload | `paper.md` | 930 / 294 |
| [f9aaf2b3](https://github.com/Anemll/anemll-forge/commit/f9aaf2b3f82a78bceeb311c28a1493d9b4b64d49) | side | Simplify abstract | `paper.md` | 5 / 9 |
| [25e99aa1](https://github.com/Anemll/anemll-forge/commit/25e99aa163726e2547e526dd1b15488a8b8323da) | side | Separate methods from narrative | `paper.md` | 464 / 432 |
| [6e27ff0b](https://github.com/Anemll/anemll-forge/commit/6e27ff0be9e210d9c66ce6ce44c908a1ee994009) | side | Publish launch artifacts | `target_rank0_hf.sha256` | 6554 / 22 |
| [36a60659](https://github.com/Anemll/anemll-forge/commit/36a60659cc9d8fe4885ae7ea7389d099fc57047f) | side | Correct comparison wording | `paper.md` | 4 / 4 |
| [4dd5ad71](https://github.com/Anemll/anemll-forge/commit/4dd5ad71dcf399c7167d2fa6ee12559b43531740) | side | Link implementation branch | `model_card_README.md` | 28 / 23 |
| [fd64c44c](https://github.com/Anemll/anemll-forge/commit/fd64c44c535bdd66448f4a158d8a72404dd3098e) | side | Clarify sharding semantics | `one_mac_v8_dec8ts_c1.sha256` | 55 / 10 |
| [4631e086](https://github.com/Anemll/anemll-forge/commit/4631e086836a0538b55738ae3a4e14d36224db05) | side | Publish source tables | `decode_per_task_27nov.csv` | 77 / 0 |
| [583264a3](https://github.com/Anemll/anemll-forge/commit/583264a3c377e623adc5cfb29f39b1cf871cf4c6) | side | Stage shared release | `hf_upload_part1.log` | 44594 / 0 |
| [84dc7335](https://github.com/Anemll/anemll-forge/commit/84dc733541198220df8ec0e6f98181064fb9bc78) | main | Port segmented history | `m6_kv_state_check.py` | 909 / 18 |
| [776048c6](https://github.com/Anemll/anemll-forge/commit/776048c6b8b01fc25452b2d3de5512af8bc2cd9a) | main | Port host optimizations | `test_server_decode.py` | 761 / 65 |
| [0e41bb63](https://github.com/Anemll/anemll-forge/commit/0e41bb63c1009ab61f1ef1403c42af1b8f2bb8c9) | main | Set layout default | `qwen38_coreai_model.py` | 2 / 0 |
| [57c4fe64](https://github.com/Anemll/anemll-forge/commit/57c4fe64aebbfd900f8be3931ef867044bbd0019) | main | Load shared builds on accelerator path | `test_shared_packages.py` | 168 / 9 |
| [ba52cb77](https://github.com/Anemll/anemll-forge/commit/ba52cb77d4624f1b2f5a52c208fcd6eb11cb6ac6) | main | Document deployment choices | `README.md` | 26 / 0 |
| [9fe8cdfc](https://github.com/Anemll/anemll-forge/commit/9fe8cdfcb85cbac9b506896e5f5c2854758a46c3) | main | Introduce adapter | `README.md` | 3 / 1 |
| [c4668615](https://github.com/Anemll/anemll-forge/commit/c46686158278c87805012073ac3585a0ea0493c2) | main | Publish variant notes | `RELEASE_NOTES_v0.3.md` | 112 / 3 |
| [12363588](https://github.com/Anemll/anemll-forge/commit/12363588c9c8d4192c526a545c784409126b8d83) | main | Reorder onboarding | `README.md` | 29 / 23 |
| [38930672](https://github.com/Anemll/anemll-forge/commit/3893067294489d88a9694e3f9f2d709c205aea76) | main | Restrict advertised compatibility | `README.md` | 5 / 4 |
| [c24864da](https://github.com/Anemll/anemll-forge/commit/c24864da4c1c9f9764c13997a9b36072bf8bed27) | main | Reject incompatible artifacts | `hf_release.py` | 104 / 17 |
| [20818aec](https://github.com/Anemll/anemll-forge/commit/20818aec4525df2ff803094de6e9f18d383ba815) | side | Bound shared context | `test_shared_packages.py` | 22 / 4 |
| [d2eb0cd0](https://github.com/Anemll/anemll-forge/commit/d2eb0cd02c5c510f446db78eb3d97474b907eca1) | side | Measure projection partition candidates | `t2_gpu_ane_bench.m` | 1323 / 0 |
| [3d522bc0](https://github.com/Anemll/anemll-forge/commit/3d522bc0e85d3c125d96ef28ca78b917f9ff0b5c) | side | Probe pinned memory | `t1b_mem_plist.m` | 414 / 0 |
| [eefaa912](https://github.com/Anemll/anemll-forge/commit/eefaa91265e7c49ba8033ee375cd55f0aec63a48) | side | Prototype four layers | `tp2_arch3a_4l.m` | 2125 / 0 |
| [b966b939](https://github.com/Anemll/anemll-forge/commit/b966b9393ab45fda996c79b2c9149484a03dce87) | side | Test second rank | `tp2_arch3a_opt.m` | 1793 / 0 |
| [a2b24a5b](https://github.com/Anemll/anemll-forge/commit/a2b24a5babd8e895d5aab6eb9bd87c1b940ad713) | side | Verify nonempty state | `tp2_arch3a_v2.m` | 4410 / 0 |
| [583bb9cf](https://github.com/Anemll/anemll-forge/commit/583bb9cf04d7900ce1cc70e38efdc57a50cc035b) | side | Separate communication helper | `tp2_arch3a_v2.m` | 917 / 46 |
| [2a1df77b](https://github.com/Anemll/anemll-forge/commit/2a1df77bce56e3f215a55c2d0eb6a9c13fec52a1) | side | Report live transfer timings | `README.md` | 102 / 0 |
| [db5229d3](https://github.com/Anemll/anemll-forge/commit/db5229d3e088116131dba9d238e5e98369cd4957) | side | Sweep feed-forward balance | `tp2_head_bench.m` | 1145 / 32 |
| [aad24809](https://github.com/Anemll/anemll-forge/commit/aad248094ec2bdcae006d642c9267d9c25c726de) | side | Shard full network | `tp2_engine_64l.m` | 3137 / 0 |
| [3328ab11](https://github.com/Anemll/anemll-forge/commit/3328ab11bb47f1303ea8b835028d2b599d035c00) | side | Connect server workers | `tp2_worker.m` | 3879 / 103 |
| [c8b5e94a](https://github.com/Anemll/anemll-forge/commit/c8b5e94ada1caeade4deca4fdf5b89bb4d5886a3) | side | Repair short reduction exchange | `tp2_rdma_helper.c` | 10 / 7 |
| [4d907403](https://github.com/Anemll/anemll-forge/commit/4d907403708c55bf026378eaddb7069bc7754a7d) | side | Map weights from files | `tp2_verify.py` | 149 / 19 |
| [ac183d54](https://github.com/Anemll/anemll-forge/commit/ac183d54a0eefd9c5e452498bd0385de08cb20d7) | side | Share worker across phases | `tp2_worker.m` | 1723 / 202 |
| [3bef7971](https://github.com/Anemll/anemll-forge/commit/3bef79717386183631232d69fca94d41708144a9) | side | Reduce dispatch overhead | `tp2_fast_dispatch.c` | 1026 / 28 |
| [6b987090](https://github.com/Anemll/anemll-forge/commit/6b9870903dfb1bb83c7b1cc70142dc8a42f84767) | side | Pipeline two prompt streams | `tp2_worker.m` | 832 / 63 |
| [43019834](https://github.com/Anemll/anemll-forge/commit/430198347ad0945787ccd956955e7b0beca92244) | side | Widen prompt pipeline | `tp2_worker.m` | 473 / 62 |
| [79678d3f](https://github.com/Anemll/anemll-forge/commit/79678d3fc8883b44ca563f3eed6eb9cf6399c3b0) | side | Move feed-forward to accelerator | `tp2_worker.m` | 675 / 70 |
| [c4511de0](https://github.com/Anemll/anemll-forge/commit/c4511de0770d0173bfa04b66879363b279185426) | side | Rotate prompt buffers | `tp2_worker.m` | 612 / 922 |
| [876aa9e0](https://github.com/Anemll/anemll-forge/commit/876aa9e05134b7a1c168181197cffe8cd01becf4) | side | Tune softmax and prune output | `export_tp2_64l.py` | 157 / 57 |
| [d82dee03](https://github.com/Anemll/anemll-forge/commit/d82dee03d8b9073d8fbd6a96ed7b71c32d1bb9eb) | side | Pack two input blocks | `tp2_worker.m` | 517 / 63 |
| [e558d901](https://github.com/Anemll/anemll-forge/commit/e558d90169b68dbf28564d71ebdbe1cd0b4bcbe4) | side | Integrate distributed execution | `tp2_worker.m` | 3989 / 822 |
| [c61daa42](https://github.com/Anemll/anemll-forge/commit/c61daa426b21669c8cedb788916c9a3ef36764fe) | side | Document conversion | `CONVERT_C1_TP2.md` | 291 / 0 |
| [9cff28ff](https://github.com/Anemll/anemll-forge/commit/9cff28ff604392e6a305392f9009d31c70e8c7b9) | side | Correct build sequence | `CONVERT_C1_TP2.md` | 156 / 61 |
| [e7abfe35](https://github.com/Anemll/anemll-forge/commit/e7abfe35195e09afc3faeb9c771b198ae0d3a04d) | side | Repair artifact locations | `CONVERT_C1_TP2.md` | 5 / 5 |
| [0dcae93e](https://github.com/Anemll/anemll-forge/commit/0dcae93e0df4c75e81a777dcd7394e5872268fe6) | side | Expose launcher controls | `start_tp2_c1.sh` | 26 / 0 |
| [4dafac8f](https://github.com/Anemll/anemll-forge/commit/4dafac8fc80d7540378dee392f4b8cdff0f683cf) | side | Overlap draft and decode | `tp2_worker.m` | 6286 / 391 |
| [f89439b6](https://github.com/Anemll/anemll-forge/commit/f89439b6c9b12e2b09c27020824a615c52370505) | side | Vectorize draft projection | `01_tp2_ane_5l_bench.log` | 3478 / 2 |
| [f8866738](https://github.com/Anemll/anemll-forge/commit/f88667389d0e30a03194d14d36965ce3cf819595) | side | Archive bandwidth methodology | `05_hot_footprint_m6_m6b.log` | 1082 / 0 |
| [ba2cc7e9](https://github.com/Anemll/anemll-forge/commit/ba2cc7e95e1cbf21e03a853c00bd36284e912e24) | side | Document benchmark controls | `TP2_BENCHMARK_PLAYBOOK.md` | 212 / 0 |
| [59cf5c6d](https://github.com/Anemll/anemll-forge/commit/59cf5c6d43946bfb97928eb23e744305795721e3) | side | Publish distributed workflow | `target_rank0_hf.sha256` | 7204 / 0 |
| [d60048a6](https://github.com/Anemll/anemll-forge/commit/d60048a64fe49976b31285baa64235c6266da2eb) | side | Port article revisions | `one_mac_v8_dec8ts_c1.sha256` | 57 / 12 |
| [1f600566](https://github.com/Anemll/anemll-forge/commit/1f6005666a5e2a7b0e147d9613431319aa2edb08) | side | Attach measurement tables | `decode_per_task_27nov.csv` | 77 / 0 |
| [b5c36b0c](https://github.com/Anemll/anemll-forge/commit/b5c36b0cdd726c9f66490aaa1032f70113dac91a) | side | Prepare ternary hybrid runtime | `bonsai_coreai_prep.py` | 928 / 28 |
| [f22150fa](https://github.com/Anemll/anemll-forge/commit/f22150faccc37980bd97839ca1fdb8f4f449a649) | side | Select fused draft projection | `bonsai25_v8_serve.sh` | 8 / 2 |
| [07ad5848](https://github.com/Anemll/anemll-forge/commit/07ad5848a7d5a62573f5138188a6f7ed8e4ae2db) | side | Override normalization weights | `bonsai25_v8_build.sh` | 23 / 15 |
| [30e4042a](https://github.com/Anemll/anemll-forge/commit/30e4042a82d0e79ad08c45b70cd6f6902ba8bae6) | side | Pad adapter rank | `prep_engine.py` | 69 / 15 |
| [b27b3407](https://github.com/Anemll/anemll-forge/commit/b27b340726b57fd29ce586298ddcc62fada8334c) | side | Handle segmented kernels | `prep_engine.py` | 7 / 1 |
| [a2290ca2](https://github.com/Anemll/anemll-forge/commit/a2290ca2903b00fc9030cf4b2b92d416393e5747) | side | Switch serving artifact | `bonsai25_v8_serve.sh` | 7 / 7 |
| [d8dc6ce4](https://github.com/Anemll/anemll-forge/commit/d8dc6ce4bf66df0e85b9a4ab23ad334eed10fcd6) | side | Expose accelerator-only launcher | `bonsai25_ane_serve.sh` | 58 / 2 |
| [4ac638b1](https://github.com/Anemll/anemll-forge/commit/4ac638b12c37691de8b86bac2986b353c359d54a) | side | Make journaling optional | `v8_server.py` | 20 / 13 |
| [942fe5fd](https://github.com/Anemll/anemll-forge/commit/942fe5fd63079613e5badb82d831376ae74b6efb) | side | Advance default variant | `bonsai25_v8_serve.sh` | 10 / 10 |
| [e4a05fdb](https://github.com/Anemll/anemll-forge/commit/e4a05fdb1dc7a468348685c93811fde6cf0074c4) | side | Test shared chunk aliases | `test_bonsai_release.py` | 297 / 28 |
| [011b7e86](https://github.com/Anemll/anemll-forge/commit/011b7e86bf9486c3908a5ba4c5cece58392d4409) | side | Stage two capacities | `stage_bonsai25_release.py` | 368 / 0 |
| [9a4439b3](https://github.com/Anemll/anemll-forge/commit/9a4439b3b8516a3522966f94538e3544af645331) | side | Add reasoning levels | `stage_bonsai25_release.py` | 4 / 1 |
| [2bf82326](https://github.com/Anemll/anemll-forge/commit/2bf82326fabf7924ee1454315ceba9c01af87a19) | side | Revise validated draft variant | `stage_bonsai25_release.py` | 13 / 16 |
| [81159a64](https://github.com/Anemll/anemll-forge/commit/81159a64d228c97bfcd44f5636f12d19d2991bfa) | side | Support explicit rotations | `export_tp2_64l.py` | 103 / 42 |
| [9aa4efcd](https://github.com/Anemll/anemll-forge/commit/9aa4efcd57995235aadd8bc0fd7d8fe4bbbc31e8) | side | Pack vector codes for drafting | `export_tp2_drafter.py` | 318 / 24 |
| [94db179a](https://github.com/Anemll/anemll-forge/commit/94db179a8d960bc3451e9c72dbe7c6a4ada146f3) | side | Document divergence by length | `stage_bonsai25_release.py` | 63 / 23 |
| [edfef9ec](https://github.com/Anemll/anemll-forge/commit/edfef9ecc1a4da84aabbf48676a5a979fea1a553) | side | Connect artifact and source | `stage_bonsai25_release.py` | 8 / 3 |
| [025d00a8](https://github.com/Anemll/anemll-forge/commit/025d00a81b112a012f741aad4c63cf4c7c730709) | side | Correct storage accounting | `stage_bonsai25_release.py` | 30 / 26 |
| [0b6963e4](https://github.com/Anemll/anemll-forge/commit/0b6963e4ca9a78c38e6ce2131c8ee3606d0b2e3b) | side | Probe intermediate capacity | `bonsai25_build_48k.sh` | 97 / 6 |
| [9f50483a](https://github.com/Anemll/anemll-forge/commit/9f50483ae885a77c3e5673c32314d17c1ae4ad7f) | side | Include attribution | `stage_bonsai25_release.py` | 16 / 13 |
| [d0b467a9](https://github.com/Anemll/anemll-forge/commit/d0b467a9eb54fe1949e4023b3d5ff6643d958b96) | side | Compare conversion costs | `AGENTS.md` | 215 / 20 |
| [200f753a](https://github.com/Anemll/anemll-forge/commit/200f753a42380f35c69a9554ace3816187b6a0b8) | side | Expose context options | `stage_bonsai25_release.py` | 10 / 4 |
| [1c775709](https://github.com/Anemll/anemll-forge/commit/1c7757096d0aaa568ec29f7eab15835413824f4e) | side | Repair Markdown | `QUANTIZATION.md` | 2 / 2 |
| [03d234ad](https://github.com/Anemll/anemll-forge/commit/03d234adaa30f23fde1986ac94dd6585711bc96c) | side | Filter inactive widths | `rung_slice.py` | 26 / 7 |
| [486a6bf0](https://github.com/Anemll/anemll-forge/commit/486a6bf0dfe8b3989584047239ca7745040f767c) | side | Withdraw unverified capacity | `stage_bonsai25_release.py` | 19 / 27 |
| [a5fb36b0](https://github.com/Anemll/anemll-forge/commit/a5fb36b0053856f7644541ace7fe699f6990d114) | side | Refresh generated deployment notes | `stage_bonsai25_release.py` | 23 / 10 |
| [904be70f](https://github.com/Anemll/anemll-forge/commit/904be70f16fdb1df2060c5d6aacff066cdd38250) | side | Reintroduce validated capacity | `stage_bonsai25_release.py` | 38 / 29 |
| [ceab43a2](https://github.com/Anemll/anemll-forge/commit/ceab43a2cbf9f4505344910102d17809a92ddac0) | side | Publish deployment case study | `Bonsai_on_a_Mac_mini_dark.html` | 92 / 0 |
| [990f8dc0](https://github.com/Anemll/anemll-forge/commit/990f8dc01f3a07747c0fbe37e81994551224834e) | side | Revise article measurements | `Bonsai_on_a_Mac_mini_dark.html` | 24 / 14 |
| [79f507cb](https://github.com/Anemll/anemll-forge/commit/79f507cbe45184d208d54c1efca70441632671e7) | main | Link ternary branch | `README.md` | 2 / 0 |
| [d801f527](https://github.com/Anemll/anemll-forge/commit/d801f527bd6884eabc8a452da981480c8030ee97) | main | Link article | `README.md` | 1 / 1 |
| [271d7435](https://github.com/Anemll/anemll-forge/commit/271d74358a936c9bbe73b565beeaa928abc08304) | main | Correct title | `README.md` | 1 / 1 |
| [d0e87b4c](https://github.com/Anemll/anemll-forge/commit/d0e87b4c82d0681766ae85949cb265faea9b3b60) | side | Unify deployment bundle | `README_c1.md` | 351 / 7 |
| [f2d9d7c7](https://github.com/Anemll/anemll-forge/commit/f2d9d7c7f6e6b971dea7a4eee447b4405640e8c2) | side | Add checksum and hybrid results | `README_c1.md` | 23 / 7 |
| [a3d283e5](https://github.com/Anemll/anemll-forge/commit/a3d283e596fb63e1e5a56c2c29d6ee375880c6e8) | side | Guard accelerator initialization | `test_ane_guard.py` | 257 / 3 |
| [73fcad35](https://github.com/Anemll/anemll-forge/commit/73fcad35dcc711d0ed0405fe563a9cf881481212) | side | Integrate hybrid branch | `README_c1.md` | 624 / 10 |
| [1f6838c9](https://github.com/Anemll/anemll-forge/commit/1f6838c91c93ad293086cb1327e30187ba8f6a69) | side | Schedule slots across engines | `batch_scheduler.py` | 4114 / 2 |
| [6ec57204](https://github.com/Anemll/anemll-forge/commit/6ec5720491230c6c37b2ca9503f6ebee0cce7131) | side | Batch verifier and recurrence | `gpu_v8_batch.swift` | 1154 / 243 |
| [c8896ff3](https://github.com/Anemll/anemll-forge/commit/c8896ff3c3d5853343f783163804c52e3bea4020) | side | Batch GPU drafting | `drafter_batch.metal` | 1611 / 28 |
| [3e63dc7d](https://github.com/Anemll/anemll-forge/commit/3e63dc7d0f1b73734700d426c5d74104fe7d69bb) | side | Fuse batched verification | `v8_dec_batch.py` | 2104 / 20 |
| [f93ee6ee](https://github.com/Anemll/anemll-forge/commit/f93ee6ee3c00dcda898f06d3733818e285c217a5) | side | Track aggregate rate | `batch_scheduler.py` | 19 / 2 |
| [82229032](https://github.com/Anemll/anemll-forge/commit/82229032fcefd78e5e8afe62121c21874f8d20af) | side | Share system snapshots | `test_continuous_batching.py` | 321 / 29 |
| [8bd079a3](https://github.com/Anemll/anemll-forge/commit/8bd079a3c0761d21e09a3efa168cd5955294398e) | side | Pace by elapsed time | `batch_scheduler.py` | 26 / 9 |
| [ee150784](https://github.com/Anemll/anemll-forge/commit/ee15078492e2d8dfba93fb9debae063c50e61922) | side | Report slot progress | `batch_state.py` | 5 / 0 |
| [70bf8e0a](https://github.com/Anemll/anemll-forge/commit/70bf8e0a0f78b38dba54fb40d4e66c0bef19fb1e) | side | Extend slotting across hosts | `tp2_worker.m` | 2399 / 61 |
| [df84c460](https://github.com/Anemll/anemll-forge/commit/df84c460449908fb7ee25e740e9c4c7648685ff7) | side | Prevent unsigned pacing wrap | `tp2_rdma_helper.c` | 2 / 2 |
| [68899469](https://github.com/Anemll/anemll-forge/commit/68899469688f26a325a1f104772815e3aa10b1ec) | side | Measure aggregate power | `power_monitor.py` | 438 / 1 |
| [861495f3](https://github.com/Anemll/anemll-forge/commit/861495f358520312e4f049d453c450c83ff4fe53) | side | Consolidate multi-slot verification | `tp2_worker.m` | 2560 / 189 |
| [10133693](https://github.com/Anemll/anemll-forge/commit/101336939587cb122309633fb145f9ea2be00da7) | side | Compress transport and fuse commit | `tp2_worker.m` | 1026 / 99 |
| [d34320cc](https://github.com/Anemll/anemll-forge/commit/d34320ccda0c945d7ffad3c6cfb22ca67f731c9b) | side | Lower exchange precision | `tp2_worker.m` | 378 / 44 |
| [a9344bdf](https://github.com/Anemll/anemll-forge/commit/a9344bdf22348fb8820bc1de99e2d157303e96c7) | side | Prevent long-request starvation | `batch_scheduler.py` | 69 / 29 |
| [33a8509f](https://github.com/Anemll/anemll-forge/commit/33a8509fd040fade1b737b554660968fdedccfdf) | side | Bound cancellation delay | `batch_scheduler.py` | 11 / 5 |
| [d26a1434](https://github.com/Anemll/anemll-forge/commit/d26a143441529ce3cab495ed9997962d283c8dd6) | side | Drain before reset and growth | `tp2_worker.m` | 7 / 8 |
| [2a47cd75](https://github.com/Anemll/anemll-forge/commit/2a47cd754fba8f46e9fbce7fecdeb979694004e3) | side | Release compacted cache | `tp2_worker.m` | 597 / 129 |
| [9498b8cc](https://github.com/Anemll/anemll-forge/commit/9498b8cc49c74072a6f1bf92abfdf495f6d20eda) | side | Let short prompts join early | `batch_scheduler.py` | 23 / 3 |
| [b0c7798d](https://github.com/Anemll/anemll-forge/commit/b0c7798dc9b933729aa1a646485fda24379eac06) | side | Keep monitoring read-only | `batch_state.py` | 44 / 20 |
| [fcd9d6a5](https://github.com/Anemll/anemll-forge/commit/fcd9d6a502e0b5c341162c1ca47a3d0d6d671fbf) | side | Drain before changing state stride | `test_continuous_batching.py` | 108 / 2 |
| [f2ce6a0b](https://github.com/Anemll/anemll-forge/commit/f2ce6a0bcb08ad87720ad56b5d0afb1b9a1123cc) | side | Shrink idle slots before eviction | `test_continuous_batching.py` | 246 / 19 |
| [3268f98a](https://github.com/Anemll/anemll-forge/commit/3268f98ae076676b7e27d1e4948ef1177d30422c) | side | Preempt at layer boundaries | `batch_scheduler.py` | 366 / 84 |
| [08d23a43](https://github.com/Anemll/anemll-forge/commit/08d23a43734c2abad5b79db0e9bebf9aaff142bb) | side | Change network binding | `start_tp2_batch.sh` | 2 / 1 |
| [f6feb95e](https://github.com/Anemll/anemll-forge/commit/f6feb95ec144011d121603b4a159bfc09144188a) | side | Show distributed status | `index.ts` | 2637 / 16 |
| [d159ba74](https://github.com/Anemll/anemll-forge/commit/d159ba74da5de2f00cc63a6ebac4c6a235cc9120) | side | Publish batching results | `README.md` | 47 / 0 |
| [75bfb52e](https://github.com/Anemll/anemll-forge/commit/75bfb52e72c18c4f7068f331bc8d81fa5dc3acb6) | side | Correct steady power | `README.md` | 2 / 2 |
| [7b630d52](https://github.com/Anemll/anemll-forge/commit/7b630d523eb65981b5b6a37f2ffcdef70d496924) | side | Separate settled and peak power | `README.md` | 7 / 6 |
| [37abd563](https://github.com/Anemll/anemll-forge/commit/37abd5638a9ca75ee97c60841736c28ee55eb677) | side | Explain artifact reuse | `README.md` | 1 / 1 |
| [fd41272e](https://github.com/Anemll/anemll-forge/commit/fd41272ec5b9c5059ada1cf6c3efc143092211a3) | side | Handle nullable tool arguments | `qwen38_server.py` | 77 / 5 |
| [170e666a](https://github.com/Anemll/anemll-forge/commit/170e666a7b0fb50dac1303a5b34cd0b615efdc29) | side | Add client configuration | `README.md` | 65 / 0 |
| [7d29d936](https://github.com/Anemll/anemll-forge/commit/7d29d93668564c6a685168c5255294c33295db9f) | side | Change client launch policy | `grok-tp2` | 22 / 2 |
| [51587738](https://github.com/Anemll/anemll-forge/commit/5158773820743a72ecf7252a99e54f93ab8b151d) | side | Build standalone expert cache | `qwen4_m6_hybrid_engine.mm` | 27654 / 0 |
| [23cd09d1](https://github.com/Anemll/anemll-forge/commit/23cd09d1801fdd1c179913721c5bffac8cd45c42) | side | Vectorize expert arithmetic | `q4_moe_kernels.metal` | 886 / 534 |
| [2230840b](https://github.com/Anemll/anemll-forge/commit/2230840b2bdbb4c6166004283a1bb77da0da6f39) | side | Tile projections and map embeddings | `q4_dense_kernels_src.h` | 6843 / 807 |
| [52719c76](https://github.com/Anemll/anemll-forge/commit/52719c76ff987ddb631280a3953fa1de0e5171b7) | side | Prefetch heavy layers first | `q4_dense_kernels_src.h` | 5023 / 202 |
| [a33ca154](https://github.com/Anemll/anemll-forge/commit/a33ca1549aadedb568b500cd58b521d4b9e3a022) | side | Extend single-pass prompt size | `HybridEngine.swift` | 45 / 8 |
| [3fac5a1b](https://github.com/Anemll/anemll-forge/commit/3fac5a1bfa9afca175ddcd4f7c45510811c17779) | side | Release temporary Metal resources | `q4_metal4_full.inc.mm` | 95 / 48 |
| [646c4b25](https://github.com/Anemll/anemll-forge/commit/646c4b257802d1a0185cd45fc7b23c502e3c53b6) | side | Borrow idle cache capacity | `q4_metal4_full.inc.mm` | 143 / 42 |
| [3711178d](https://github.com/Anemll/anemll-forge/commit/3711178d485be51e2dec3d43aeef8a7fd49017e0) | side | Partition prompt computation | `qwen4_m6_hybrid_engine.mm` | 6173 / 505 |
| [950f5891](https://github.com/Anemll/anemll-forge/commit/950f5891568eb1ce71acab5ef2e3237f3440722d) | side | Quantize accelerator stages | `HybridEngine.swift` | 6401 / 1417 |
| [2bd6f8ef](https://github.com/Anemll/anemll-forge/commit/2bd6f8ef1b6f4af9f7e8614dcf92a93f3d9737bc) | side | Revise mapping and attention tiling | `q4_dense_kernels_src.h` | 277 / 137 |
| [37c5925d](https://github.com/Anemll/anemll-forge/commit/37c5925d4f0bac6d38695b8699e51516ae02270e) | side | Port hybrid split to desktop | `qwen4_m6_ane_engine.py` | 1215 / 195 |
| [5c5c7942](https://github.com/Anemll/anemll-forge/commit/5c5c79429a0448d1cc12d402c6703eb49e5116f0) | side | Repair external storage writes | `q4_metal4_full.inc.mm` | 85 / 64 |
| [1196c5cf](https://github.com/Anemll/anemll-forge/commit/1196c5cfade15f855ac368cfbc10390b964f13bc) | side | Pipeline adjacent layer tiles | `q4_metal4_full.inc.mm` | 2168 / 140 |
| [30b74708](https://github.com/Anemll/anemll-forge/commit/30b74708dc9af28e6ae7bde9dcaf21a354484834) | side | Transfer recurrence state to decode | `HybridEngine.swift` | 417 / 53 |
| [c7b0b3f3](https://github.com/Anemll/anemll-forge/commit/c7b0b3f34267021400ed0b7fb1dc633b3aa008ad) | side | Compact hot slots before prefill | `q4_metal4_full.inc.mm` | 134 / 0 |
| [f2d71d7f](https://github.com/Anemll/anemll-forge/commit/f2d71d7fe8ab87f6e5308ca43c447c7d3d75e7fd) | side | Sweep mixed-layer split | `HybridEngine.swift` | 164 / 43 |
| [0bf412fc](https://github.com/Anemll/anemll-forge/commit/0bf412fc813a37ca514c1d1c1fc47948e677174d) | side | Fix warm preload | `HybridEngine.swift` | 27 / 32 |
| [93ebd7cb](https://github.com/Anemll/anemll-forge/commit/93ebd7cb18ba8f536cca5cca3fd0a3f92193b1f5) | side | Select bundle by width | `HybridEngine.swift` | 196 / 101 |
| [06b5e641](https://github.com/Anemll/anemll-forge/commit/06b5e64161687ad187107d1b244494dfcf9fc13d) | side | Detect expanded bundle set | `ModelDownloader.swift` | 19 / 8 |
| [7529bab0](https://github.com/Anemll/anemll-forge/commit/7529bab09fa6879a5804085f1fff6eb87d9173a3) | side | Extend verifier offload | `HybridEngine.swift` | 518 / 102 |
| [5496eb31](https://github.com/Anemll/anemll-forge/commit/5496eb31dff550c459b4e04b1e4f67c9237e4ee9) | side | Correct active-engine reporting | `HybridChatView.swift` | 14 / 9 |
| [80232c86](https://github.com/Anemll/anemll-forge/commit/80232c86a15bef23de6eeca0e27396f02c60d9ab) | side | Overlap routed and shared experts | `q4_metal4_full.inc.mm` | 72 / 11 |
| [c949490b](https://github.com/Anemll/anemll-forge/commit/c949490bd6e21b5485d1f6b8f5298a788698b61f) | side | Gate downloader by device | `ModelDownloader.swift` | 254 / 54 |
| [651118bd](https://github.com/Anemll/anemll-forge/commit/651118bdceb97b2518601fec7f41703bcf246e6c) | side | Rename application | `project.pbxproj` | 98 / 30 |
| [797ee562](https://github.com/Anemll/anemll-forge/commit/797ee562d7de383a75edcc04140eb3b8a19bc5de) | side | Repair concurrency warnings | `HybridChatView.swift` | 144 / 108 |
| [4677b561](https://github.com/Anemll/anemll-forge/commit/4677b56184646c16a31b226709a56b76a53773e0) | side | Require draft artifact | `ModelDownloader.swift` | 4 / 4 |
| [653984d1](https://github.com/Anemll/anemll-forge/commit/653984d157cbc97043d7de451e064bc515499f39) | side | Resume parallel range transfers | `ModelDownloader.swift` | 526 / 30 |
| [78b7f04c](https://github.com/Anemll/anemll-forge/commit/78b7f04c53e73e03b26dba2b37c144f56ba3044b) | side | Publish preview terms | `README_QWEN4_35B_ALPHA.md` | 71 / 3 |
| [3c808851](https://github.com/Anemll/anemll-forge/commit/3c808851144ccdaa14898c4fa85136535e668427) | side | Correct source credits | `README.md` | 6 / 4 |
| [5d31ee38](https://github.com/Anemll/anemll-forge/commit/5d31ee388123fed78a204f291f82c352facc0426) | side | Document three-resource schedule | `README_QWEN4_35B_ALPHA.md` | 44 / 0 |
| [4cc3dc76](https://github.com/Anemll/anemll-forge/commit/4cc3dc7627c95e937f60a7f7391fb9b930791700) | side | Recover from stale specialization | `HybridEngine.swift` | 142 / 9 |
| [0d7dee5b](https://github.com/Anemll/anemll-forge/commit/0d7dee5b59a9c59cbade586d628c70539299f583) | side | Prepare QA matrix | `TESTFLIGHT_PREP_V01_ALPHA.md` | 133 / 0 |
| [24efe49a](https://github.com/Anemll/anemll-forge/commit/24efe49a404e9dafbbcb4afbb942d5ab32620b55) | side | Align release settings | `Info.plist` | 3 / 5 |
| [e82f02f2](https://github.com/Anemll/anemll-forge/commit/e82f02f29864bce4b3eb6cbd8eb203eb0fe8bab5) | side | Exclude local identifiers | `.gitignore` | 4 / 0 |
| [36cab039](https://github.com/Anemll/anemll-forge/commit/36cab0394297af36d4ee25624ba3b8a7f865c976) | side | Focus branch onboarding | `README.md` | 162 / 472 |
| [720a75fb](https://github.com/Anemll/anemll-forge/commit/720a75fb3a11c3847e0196e8c70389c5f5b4968f) | side | Simplify build guide | `README.md` | 57 / 51 |
| [2e3c126e](https://github.com/Anemll/anemll-forge/commit/2e3c126e5453ef6a3e27c9ab652fce0bc35f946a) | side | Embed architecture overview | `README.md` | 6 / 30 |
| [ae869f82](https://github.com/Anemll/anemll-forge/commit/ae869f8212825b3aa41796f65d0368a0a0756e1e) | side | Illustrate two phases | `README.md` | 22 / 0 |
| [78caf3c5](https://github.com/Anemll/anemll-forge/commit/78caf3c5a312977861625ffa120a3e0375c886ca) | side | Reorder figures | `README.md` | 8 / 10 |
| [8b57eaa1](https://github.com/Anemll/anemll-forge/commit/8b57eaa16dea8b2a45d29e982f390b38dc181d77) | side | Publish preview link | `README.md` | 5 / 2 |
| [d711cd31](https://github.com/Anemll/anemll-forge/commit/d711cd314285bc446b219cf5408d12d4eef8c06b) | side | Qualify independence claim | `README_QWEN4_35B_ALPHA.md` | 11 / 11 |
| [c3002a72](https://github.com/Anemll/anemll-forge/commit/c3002a72f94a23b2725a6bf1717431c91ae505dd) | side | Explain expert deduplication | `README.md` | 24 / 0 |
| [e7cb7ea7](https://github.com/Anemll/anemll-forge/commit/e7cb7ea707744ab7be1274f83f6a4ceec714a139) | side | Document cache cleanup | `README.md` | 5 / 1 |
| [a11eb56b](https://github.com/Anemll/anemll-forge/commit/a11eb56bf142ff0e9077b3700ef2863e16ffbc3a) | side | Trace weight provenance | `README.md` | 6 / 2 |
| [ea1347b4](https://github.com/Anemll/anemll-forge/commit/ea1347b4bbf33882a2a66129223f20833cd84212) | side | Reorder credits | `README.md` | 2 / 2 |
| [1744e84b](https://github.com/Anemll/anemll-forge/commit/1744e84b086e6f085a5d4d5e8e87560939cb3d47) | side | Illustrate storage path | `README.md` | 12 / 0 |
| [fc1719c4](https://github.com/Anemll/anemll-forge/commit/fc1719c401ddd868963d1f988354015b00878939) | side | Credit kernel lineage | `README.md` | 6 / 6 |
| [48353722](https://github.com/Anemll/anemll-forge/commit/48353722956dfe909635849ec935d421f08c3f29) | side | Correct double-buffer budget | `README.md` | 2 / 2 |
| [ab882ee2](https://github.com/Anemll/anemll-forge/commit/ab882ee25be693fe555f5d6f30cdb644297958a3) | side | Trade expert capacity for context | `HybridChatView.swift` | 688 / 68 |
| [263484f7](https://github.com/Anemll/anemll-forge/commit/263484f70a4cd5b3f5a90552773f8e1adb3b9a8a) | side | Delay final statistics | `HybridChatView.swift` | 9 / 9 |
| [86349322](https://github.com/Anemll/anemll-forge/commit/8634932206ee344abc934c328299174deb7598f5) | side | Repair settings interaction | `HybridChatView.swift` | 45 / 22 |
| [7504a11c](https://github.com/Anemll/anemll-forge/commit/7504a11c5a91f3a848abe42484efc40edb0116ec) | side | Add project links | `HybridChatView.swift` | 215 / 4 |
| [471155e4](https://github.com/Anemll/anemll-forge/commit/471155e4e743243540f1f8e8d5f6dfd7fd7cb13c) | side | Bump release marker | `project.pbxproj` | 1 / 1 |
| [c9c43123](https://github.com/Anemll/anemll-forge/commit/c9c431236d3b50a3cd968191898548c841697921) | side | Record initial changes | `HISTORY.md` | 58 / 0 |
| [5290a0bb](https://github.com/Anemll/anemll-forge/commit/5290a0bbacf1a6efeca0a896e4823f552f2b4735) | side | Persist agent prefix state | `Qwen4AgentKernel.swift` | 1425 / 65 |
| [12b38f8a](https://github.com/Anemll/anemll-forge/commit/12b38f8a8585af58ba9efcc2638657a813a8b543) | side | Render streamed text | `HybridChatView.swift` | 277 / 5 |
| [63bc4600](https://github.com/Anemll/anemll-forge/commit/63bc46003522b6c2b0645c3318c9e3eed2f6dbfa) | side | Handle split Unicode sequences | `HybridEngine.swift` | 105 / 19 |
| [7a1e13ff](https://github.com/Anemll/anemll-forge/commit/7a1e13ff576bb3467454e9e4b399c45ef110badd) | side | Expand retrieval results | `Qwen4AgentKernel.swift` | 4 / 4 |
| [207f555d](https://github.com/Anemll/anemll-forge/commit/207f555d6fbe2ce098c2eff9f9884d0869d8cb44) | side | Add feed ingestion | `Qwen4AgentKernel.swift` | 459 / 104 |
| [4eae2ef8](https://github.com/Anemll/anemll-forge/commit/4eae2ef864443cf76da7af6df427e11f9fcc4589) | side | Compact near context limit | `HybridChatView.swift` | 151 / 1 |
| [e73ebe7c](https://github.com/Anemll/anemll-forge/commit/e73ebe7c7a0169804b5f02730238e103851ccf0f) | side | Reserve final response pass | `Qwen4AgentKernel.swift` | 243 / 18 |
| [26faa452](https://github.com/Anemll/anemll-forge/commit/26faa4523b6457ea7dfc3ced7091f5baaa7ac511) | side | Move decode off UI path | `HybridChatView.swift` | 209 / 83 |
| [c22a6c1d](https://github.com/Anemll/anemll-forge/commit/c22a6c1dd5e75df9c95dcd6558847b761ce6e2cc) | side | Integrate coalesced rendering | `q4_metal4_full.inc.mm` | 5708 / 1501 |
| [f09b4cff](https://github.com/Anemll/anemll-forge/commit/f09b4cff98bf85abd4c94191ec1e83f399331109) | side | Predict upcoming experts | `q4_metal4_full.inc.mm` | 417 / 49 |
| [14549b87](https://github.com/Anemll/anemll-forge/commit/14549b87c16c1710cf9e1fdab748d8e33efdf3ea) | side | Stop background audio | `HybridChatView.swift` | 27 / 16 |
| [33f34c5f](https://github.com/Anemll/anemll-forge/commit/33f34c5fc4d031908fbcabd5da399f4be3f7cae4) | side | Version state after verifier split | `q4_metal4_full.inc.mm` | 1407 / 152 |
| [6751c9bd](https://github.com/Anemll/anemll-forge/commit/6751c9bdb4bb25cd70fd174baf345761af7b4b47) | side | Trim cold slots under pressure | `HybridEngine.swift` | 167 / 13 |
| [7385b2c4](https://github.com/Anemll/anemll-forge/commit/7385b2c4627f76635f81c84908ae102b0b36690f) | side | Add repository tools | `Qwen4AgentKernel.swift` | 208 / 10 |
| [3d14c645](https://github.com/Anemll/anemll-forge/commit/3d14c645f21b6636be9403e76b7574c314db601a) | side | Check optional compiler tools | `build.sh` | 7 / 3 |
| [b9e2e699](https://github.com/Anemll/anemll-forge/commit/b9e2e699c461474c63d9a0a41ada772194cfa72d) | side | Align history tokenization | `qwen4_m6_ane_server.py` | 2 / 0 |
| [a8de88ab](https://github.com/Anemll/anemll-forge/commit/a8de88ab7d56b8dcd2b6918b6f287bbe60be4d84) | side | Serialize bundle loading | `HybridEngine.swift` | 65 / 33 |
| [a8a81843](https://github.com/Anemll/anemll-forge/commit/a8a81843b06bc9157790126dd608be9700193820) | side | Integrate engine tests | `DUO_BENCHMARK.md` | 22684 / 140 |
| [5f71654c](https://github.com/Anemll/anemll-forge/commit/5f71654cdf53ce5c3f24d47c5787beb6a295bdf2) | side | Expand news sources | `Qwen4AgentKernel.swift` | 221 / 3 |
| [c81846eb](https://github.com/Anemll/anemll-forge/commit/c81846eb80eeeb31fdc9e48b35ec55b0cfade490) | side | Document heterogeneous path | `README.md` | 84 / 35 |
| [b41e7848](https://github.com/Anemll/anemll-forge/commit/b41e784835da6414eca615be0a23134c961ad732) | side | Update release availability | `README.md` | 11 / 5 |
| [c4f63e39](https://github.com/Anemll/anemll-forge/commit/c4f63e392ebd212c4281e84f53c12ea0d367d21b) | side | Illustrate agent workflow | `README.md` | 3 / 1 |
| [123019ce](https://github.com/Anemll/anemll-forge/commit/123019ce1fe11c12ddd71312cae8af15591d0cd4) | side | Scope CPU rate measurements | `README.md` | 2 / 2 |
| [cbfae83d](https://github.com/Anemll/anemll-forge/commit/cbfae83d5be4e89777a8a93390c9962c7a8545ed) | side | Protect pinned experts and block waits | `q4_metal4_full.inc.mm` | 741 / 116 |
| [cc790810](https://github.com/Anemll/anemll-forge/commit/cc790810dd9341a343ed2b577c3f2a10fd9c44c9) | side | Show preparation progress | `HybridChatView.swift` | 89 / 12 |
| [4271bb97](https://github.com/Anemll/anemll-forge/commit/4271bb973ef3d80ce54b740f0b1b44959a572cb2) | side | Preview generated content | `HybridChatView.swift` | 200 / 5 |
| [3d76663e](https://github.com/Anemll/anemll-forge/commit/3d76663e0186c66fd9ffc0caa3aca1f252a13045) | side | Bound runaway tool generation | `HybridChatView.swift` | 41 / 8 |
| [0a14afda](https://github.com/Anemll/anemll-forge/commit/0a14afda81ada4533c684506a47909b52e4c20eb) | side | Adjust demo controls | `HybridChatView.swift` | 42 / 1 |
| [7c57a984](https://github.com/Anemll/anemll-forge/commit/7c57a984bf56bca7f3106935f47d7d0f9d6b3d49) | side | Stream code and capture errors | `HybridChatView.swift` | 345 / 27 |
| [99cec3fb](https://github.com/Anemll/anemll-forge/commit/99cec3fbf2fcc20b65dde134ed878d59b90cb0f7) | side | Reduce tool arguments | `HybridChatView.swift` | 91 / 27 |
| [c0d014da](https://github.com/Anemll/anemll-forge/commit/c0d014da7c08ec622feaf2743db6532217f2964b) | side | Support local edits | `HybridChatView.swift` | 414 / 62 |
| [569181e6](https://github.com/Anemll/anemll-forge/commit/569181e62e5660e3313f3c4d259bf2c7d7274672) | side | Batch nonoverlapping edits | `Qwen4AgentKernel.swift` | 69 / 23 |
| [f31c074a](https://github.com/Anemll/anemll-forge/commit/f31c074a8db3699b1105a090dfa1215ecb6fc992) | side | Guard missing wide function | `HybridEngine.swift` | 13 / 6 |
| [3589e829](https://github.com/Anemll/anemll-forge/commit/3589e82983b1048d734f127eb0de627ea15c63a0) | side | Isolate session storage | `Qwen4AgentKernel.swift` | 250 / 35 |
| [26ed6430](https://github.com/Anemll/anemll-forge/commit/26ed6430382eae486639f9235d615c5d3531e38a) | side | Expose file visibility preference | `Qwen4AgentKernel.swift` | 38 / 3 |
| [a9c632ab](https://github.com/Anemll/anemll-forge/commit/a9c632abafb13f483179318912544ffc40618263) | side | Reduce tool prompt size | `Qwen4AgentKernel.swift` | 327 / 103 |
| [94ff2646](https://github.com/Anemll/anemll-forge/commit/94ff2646325eecf6827114b9165580006025bebf) | side | Show live context position | `HybridChatView.swift` | 16 / 3 |
| [957ceade](https://github.com/Anemll/anemll-forge/commit/957ceadef2b60ba1c46ddc4e5c2dbec72971d432) | side | Resume truncated output | `HybridChatView.swift` | 148 / 18 |
| [d1b2f897](https://github.com/Anemll/anemll-forge/commit/d1b2f897b7eb4d1b897d88a74ede433dab6a52b6) | side | Adapt rendering and hardware profiles | `HybridChatView.swift` | 1644 / 505 |
| [2faffb91](https://github.com/Anemll/anemll-forge/commit/2faffb913322bfdcf63db9931a3e712c2af86ad7) | side | Require only active bundles | `ModelDownloader.swift` | 9 / 7 |
| [af066023](https://github.com/Anemll/anemll-forge/commit/af06602375f19c7d97953efa390ae23146516fc6) | side | Chain GPU work and prefetch | `q4_metal4_full.inc.mm` | 1066 / 122 |
| [21a4ab4a](https://github.com/Anemll/anemll-forge/commit/21a4ab4a5c3ca25a1875656f3e455d0df783d102) | side | Map desktop expert weights | `HybridChatView.swift` | 2495 / 339 |
| [4b25e284](https://github.com/Anemll/anemll-forge/commit/4b25e284d72f374c5fa6a79761af72c38d0f359f) | side | Introduce resident mode and cache formats | `OpenAIServer.swift` | 10675 / 850 |
| [e174d0b1](https://github.com/Anemll/anemll-forge/commit/e174d0b1cb2aa140f9a6f2cb867b90783b826408) | side | Tune resident defaults | `q4_metal4_full.inc.mm` | 13 / 11 |
| [2f2fe34e](https://github.com/Anemll/anemll-forge/commit/2f2fe34e8ba9b619b6eb9485d55e12fca1936b07) | side | Enable GPU-only wide profile | `HardwareProfile.swift` | 11 / 4 |
| [8bb6e3a7](https://github.com/Anemll/anemll-forge/commit/8bb6e3a7eb73da8a5935cc501b848a4bd7b2b504) | side | Retile resident verification | `q4_dense_kernels.metal` | 1076 / 396 |
| [3d7f5335](https://github.com/Anemll/anemll-forge/commit/3d7f5335760d67d485169b2364a97d38dee8b8b5) | side | Preserve thinking history | `OpenAIServer.swift` | 111 / 11 |
| [8d19913f](https://github.com/Anemll/anemll-forge/commit/8d19913f1f49599ad81e55b7c6c54720e9cadc24) | side | Reserve summary budget | `OpenAIServer.swift` | 15 / 4 |
| [821d74d4](https://github.com/Anemll/anemll-forge/commit/821d74d4a8803d3b86111670bc39a50dc2489f01) | side | Update application version | `project.pbxproj` | 3 / 3 |
| [57f338c0](https://github.com/Anemll/anemll-forge/commit/57f338c0ac8372ff266b05c42477deb1ab994110) | side | Repair long-session cache behavior | `OpenAIServer.swift` | 82 / 22 |
| [158a4164](https://github.com/Anemll/anemll-forge/commit/158a4164536ca69871d69d0c2f4b067be111c333) | side | Document desktop serving | `README.md` | 32 / 16 |
| [01eb6cfe](https://github.com/Anemll/anemll-forge/commit/01eb6cfe9b777bd00b3b09bedd8401553be38153) | side | Refresh patch version | `README.md` | 8 / 8 |
| [dddd7c4b](https://github.com/Anemll/anemll-forge/commit/dddd7c4b6fc0ef1f1a278cafee302b073f1eca77) | side | Bound oversized tool output | `OpenAIServer.swift` | 121 / 9 |
| [2f0b9377](https://github.com/Anemll/anemll-forge/commit/2f0b9377ebaec0b6b5f1b182afe908804a78e176) | side | Expose cycle components | `HybridEngine.swift` | 135 / 9 |
| [a35b2b46](https://github.com/Anemll/anemll-forge/commit/a35b2b465db0f0c084e36dfaf8fc4247f54dac39) | side | Offload shared work for sustained load | `OpenAIServer.swift` | 30 / 6 |
| [d90000dd](https://github.com/Anemll/anemll-forge/commit/d90000dd471eb5813382fadee6d90f08ef9eb6a7) | side | Switch engines proactively | `HybridEngine.swift` | 95 / 2 |
| [2ab67db4](https://github.com/Anemll/anemll-forge/commit/2ab67db42a00d46bb1db983991a7657c7fac79f4) | side | Compare fixed and adaptive modes | `shexp_3min_sustained_tps_and_head.svg` | 492 / 1 |
| [c3372f07](https://github.com/Anemll/anemll-forge/commit/c3372f07a496f932bfcfb4260698815a3024ca95) | side | Budget GPU bursts | `HybridEngine.swift` | 168 / 61 |
| [80ebd9e0](https://github.com/Anemll/anemll-forge/commit/80ebd9e09441c1b60ffbae36dc3ec9497c9fbee4) | side | Remove warm GPU fallback | `HybridEngine.swift` | 6 / 24 |
| [aca5393f](https://github.com/Anemll/anemll-forge/commit/aca5393fbd9bbcfcb6570aeeeeebd24bd1cf2702) | side | Expose placement policy | `HybridChatView.swift` | 90 / 36 |
| [8de6ad2e](https://github.com/Anemll/anemll-forge/commit/8de6ad2e6ce4636b17d7b90500c5697ceab07a69) | side | Report live engine changes | `HybridEngine.swift` | 50 / 16 |
| [b5d0778a](https://github.com/Anemll/anemll-forge/commit/b5d0778affb453fe0c955516af06f4cbe0059320) | side | Color placement indicator | `HybridChatView.swift` | 5 / 3 |
| [bb6e372f](https://github.com/Anemll/anemll-forge/commit/bb6e372f18e464a7d53ca9f21de5ea1d2f53a6a8) | side | Raise worker priority | `HybridEngine.swift` | 6 / 6 |
| [68fa4dab](https://github.com/Anemll/anemll-forge/commit/68fa4dab8ea1a20c8874d86a16ce41ea713757e0) | side | Record sustained scheduling effects | `SHARED_EXPERTS_ANE_VS_GPU_STUDY.md` | 62 / 15 |
| [00392bd0](https://github.com/Anemll/anemll-forge/commit/00392bd0fdd4d47a0f7ce8d8466a8baad059f15a) | side | Disable game-specific scheduling | `Info.plist` | 1 / 1 |
| [efefd1c7](https://github.com/Anemll/anemll-forge/commit/efefd1c74c9fa369c50da6e2fe78c02a355d6ec6) | side | Snapshot before assistant marker | `HybridEngine.swift` | 21 / 15 |
| [2d833f46](https://github.com/Anemll/anemll-forge/commit/2d833f46dbe0624dea525f85b5f971b0a4c543f7) | side | Report sustained priority test | `SHARED_EXPERTS_ANE_VS_GPU_STUDY.md` | 16 / 1 |
| [a4b47e12](https://github.com/Anemll/anemll-forge/commit/a4b47e12255a6411bc2bab23e09e6d93829d3cd4) | side | Chart scheduling comparison | `shexp_gamemode_on_vs_off_pcore.svg` | 219 / 0 |
| [71ccd546](https://github.com/Anemll/anemll-forge/commit/71ccd5464d2250497cdd2edae96afe6aba8d03e2) | side | Bound reasoning budget | `OpenAIServer.swift` | 7 / 5 |
| [74e4154e](https://github.com/Anemll/anemll-forge/commit/74e4154e03d03827b2e0480d9cc4d861503aa569) | side | Separate projection groups | `test_moe_m3u.mm` | 700 / 0 |
| [5ec12817](https://github.com/Anemll/anemll-forge/commit/5ec128175d8724689277a8c0a747be3257048d56) | side | Read queries directly | `q4_dense_kernels.metal` | 507 / 3 |
| [cc0a1e66](https://github.com/Anemll/anemll-forge/commit/cc0a1e66a73e04842bd3d4e107f3c986b0321079) | side | Expand weights once for dense prefill | `q4_metal4_full.inc.mm` | 280 / 29 |
| [45e58139](https://github.com/Anemll/anemll-forge/commit/45e58139dc8dc8df65a845b5343388f6d1600d23) | side | Keep recurrent tiles in registers | `q4_dense_kernels.metal` | 576 / 77 |
| [5ee9155f](https://github.com/Anemll/anemll-forge/commit/5ee9155faa9af766e25aa4717c081b914f163ac7) | side | Reduce attention spills | `q4_dense_kernels.metal` | 729 / 49 |
| [76cb6cdf](https://github.com/Anemll/anemll-forge/commit/76cb6cdfe19de5ddd77e93bc0343434b63adb12f) | side | Narrow expert intermediates | `q4_moe_kernels.metal` | 655 / 77 |
| [3fc27274](https://github.com/Anemll/anemll-forge/commit/3fc27274b58a966f188c8cfbc8b9bd36157608bf) | side | Group routes on GPU | `q4_metal4_full.inc.mm` | 308 / 8 |
| [e169659f](https://github.com/Anemll/anemll-forge/commit/e169659fe5916c0ead8ccae2cd138ad50bfc4b85) | side | Select sparse attention blocks | `q4_dense_kernels.metal` | 1095 / 3 |
| [356ac8c7](https://github.com/Anemll/anemll-forge/commit/356ac8c7a557635d888c3b6f094d3d0dc55cd8cd) | side | Pipeline full-precision state | `q4_dense_kernels.metal` | 622 / 59 |
| [a25e1c0a](https://github.com/Anemll/anemll-forge/commit/a25e1c0a272f3462596405c7901d59ae19296c03) | side | Reuse scratch and fuse shared work | `q4_moe_kernels_src.h` | 883 / 45 |
| [a508e59b](https://github.com/Anemll/anemll-forge/commit/a508e59b8d38cefb2699f67850b7d8e5702c1a3a) | side | Persist residency and reduce scorer reads | `q4_dense_kernels.metal` | 648 / 131 |
| [7cd29bef](https://github.com/Anemll/anemll-forge/commit/7cd29bef21bf3d7ea3115f04d57328a00605098b) | side | Combine concurrent work in one submission | `q4_metal4_full.inc.mm` | 387 / 108 |
| [e5f16737](https://github.com/Anemll/anemll-forge/commit/e5f167374a88b942e00580aefd2641ab05c3ea4a) | side | Tune low-memory streaming | `q4_metal4_full.inc.mm` | 636 / 60 |
| [f4dcdaa7](https://github.com/Anemll/anemll-forge/commit/f4dcdaa71595d45acc8d2800d923e6df735bca36) | side | Align model and UI budgets | `HardwareProfile.swift` | 9 / 7 |
| [5a67e06f](https://github.com/Anemll/anemll-forge/commit/5a67e06fcb0c1670a0684bdeb5badf8bd63f3219) | side | Report constrained-memory results | `README.md` | 17 / 3 |
| [4e390dde](https://github.com/Anemll/anemll-forge/commit/4e390dde51bca3e051bcc000b21b0c7cecc57b2c) | side | Retile sparse queries and fuse activation | `q4_dense_kernels.metal` | 640 / 218 |
| [7419a934](https://github.com/Anemll/anemll-forge/commit/7419a93430c4cea6ba208d9639bed89346a30877) | side | Publish resident performance table | `README.md` | 22 / 3 |
| [1f4bfa05](https://github.com/Anemll/anemll-forge/commit/1f4bfa0549cfe5eb6c258a2f3cbe3589e8c622f0) | side | Verify bundles and react to throttling | `HybridEngine.swift` | 431 / 127 |
| [1cb79f3e](https://github.com/Anemll/anemll-forge/commit/1cb79f3ea78b2ee8c1ddc90eb219335424814cf1) | side | Escalate pressure response | `HybridEngine.swift` | 132 / 69 |
| [3f181d9f](https://github.com/Anemll/anemll-forge/commit/3f181d9f57f8a074e7fd5832e00ef69d45a9c4f2) | side | Release Metal views before reclaim | `q4_metal4_full.inc.mm` | 87 / 15 |
| [16ffb108](https://github.com/Anemll/anemll-forge/commit/16ffb108eafe3154cdd5660ab119681c2c945708) | side | Coalesce pressure bursts | `q4_metal4_full.inc.mm` | 37 / 22 |
| [b80873b7](https://github.com/Anemll/anemll-forge/commit/b80873b7f33d31aa7f14a57478dc1a3fdc8cbd27) | side | Retain more hot slots | `HybridEngine.swift` | 6 / 6 |
| [f4cfce13](https://github.com/Anemll/anemll-forge/commit/f4cfce13040d645b0d0790e58fe09a5d0880e5e6) | side | Integrate vision encoding | `HybridChatView.swift` | 5658 / 172 |
| [2fed77d9](https://github.com/Anemll/anemll-forge/commit/2fed77d954e334bbbb0b0e172c53abf348c66b26) | side | Pipeline visual inputs | `Qwen4VisionEncoder.swift` | 495 / 164 |
