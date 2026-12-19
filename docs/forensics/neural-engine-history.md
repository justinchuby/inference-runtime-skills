# Neural Engine placement history

Snapshot [beef000](https://github.com/hollance/neural-engine/commit/beef0000ab38df4807acef6dc331ddc97525b897) covers all 86 commits reachable from the sole published branch `master` in this checkout. There were no tags. The review covered 57 ordinary patches including the root and 29 merges using parent history and combined diffs. Merge entries track integration and carry no separate experimental weight.

This repository documents experiments and a changing hardware catalogue. It supplies no executable inference runtime or reproducible speedup benchmark. The device specifications below describe upstream edits and were not independently verified.

## What to test

1. **Separate policy from execution.** Compare the same artifact and inputs under Core ML `.all`, `.cpuAndGPU` and `.cpuOnly` ([eae6d12](https://github.com/hollance/neural-engine/commit/eae6d12285804ddd81ef589100c6a0339d6a00e3)). Warm each configuration separately. Record chip, OS, deployment target, converter and concurrent load ([a33f2a0](https://github.com/hollance/neural-engine/commit/a33f2a06361fca93b6aaeb289b9cb28e8babdb13)). A timing difference alone cannot identify the executing processor.
2. **Triangulate placement.** Scope repeated predictions in Time Profiler ([bb1fd30](https://github.com/hollance/neural-engine/commit/bb1fd305b85b0b881a6cbb7348bdb51e5c843f3b)), collect plan warnings ([5330827](https://github.com/hollance/neural-engine/commit/533082724b05c90adc04b495e31362f882965965)) and compare sustained power against an idle interval ([784ef30](https://github.com/hollance/neural-engine/commit/784ef3037789badc0ab87e3d78e91b446b2c27e7)). A host stack sample can include waits. System power includes unrelated workloads and can miss short bursts. Keep placement unverified where evidence is ambiguous.
3. **Bisect a graph boundary.** Compare a failing graph and several prefixes ([acaa1eb](https://github.com/hollance/neural-engine/commit/acaa1eb54ff8487c5790790a7457dcbd9e2f6e69)). Recheck the first suspected operator in context, since changing the output changes optimization opportunities. Include layout conversions, synchronization and output copies when retiming the full graph. The upsampling and deconvolution corrections ([1f428e6](https://github.com/hollance/neural-engine/commit/1f428e6a437e489887b49ce3cc5e4ee06b17eb9c), [111047a](https://github.com/hollance/neural-engine/commit/111047a4ceb8b28924457a5744a4cc9e76c276ac)) show why an old operator list cannot decide eligibility.
4. **Prove rewrite semantics.** The legacy `neuralNetwork` example ([06a7632](https://github.com/hollance/neural-engine/commit/06a7632ebb14a0e4d62ac0f63c054d80577817bf)) substitutes `add` for `addBroadcastable`. Check rank and axis mapping for every allowed shape before trying this. Compare outputs on asymmetric dimensions with distinct channel values and a rejected incompatible case. Keep the original graph if equivalence is uncertain. Reinspect the final compiled partition after conversion.

## Commit ledger

| Commit | Observation |
|---|---|
| [ffe63a0](https://github.com/hollance/neural-engine/commit/ffe63a0923e739b25fd5050fb95a080feb2995e3) | MIT license only. |
| [e8529c9](https://github.com/hollance/neural-engine/commit/e8529c93b2cd282a3ed63e1f8189f0682b1e6536) | Introduces Core ML partitioning, precision caveats and exclusion controls. The reported FP16 storage slowdown is anecdotal. |
| [fd7df9e](https://github.com/hollance/neural-engine/commit/fd7df9e7d948dba40550dc8a9ce04bd492da1b9b) | Changes arrow typography in the speculative partition diagram. |
| [a33f2a0](https://github.com/hollance/neural-engine/commit/a33f2a06361fca93b6aaeb289b9cb28e8babdb13) | Reports possible placement changes under concurrent GPU load. Record load as a confounder. |
| [1f428e6](https://github.com/hollance/neural-engine/commit/1f428e6a437e489887b49ce3cc5e4ee06b17eb9c) | Removes upsampling from the suspected failure list and adds gather with a caveat. Notes possible repeated CPU transitions. |
| [111047a](https://github.com/hollance/neural-engine/commit/111047a4ceb8b28924457a5744a4cc9e76c276ac) | Groups upsampling and deconvolution as observed successes without a shape matrix. |
| [bb1fd30](https://github.com/hollance/neural-engine/commit/bb1fd305b85b0b881a6cbb7348bdb51e5c843f3b) | Isolates repeated predictions in a profiler subtree to find host calls and relative costs. |
| [acaa1eb](https://github.com/hollance/neural-engine/commit/acaa1eb54ff8487c5790790a7457dcbd9e2f6e69) | Suggests truncating a large model to detect graph-dependent placement. |
| [d55671a](https://github.com/hollance/neural-engine/commit/d55671a73d15067a8d9f8b55e46c7d42e76b8fd3) | Links Tensor Core background as an analogy. |
| [06a7632](https://github.com/hollance/neural-engine/commit/06a7632ebb14a0e4d62ac0f63c054d80577817bf) | Demonstrates changing a legacy Core ML layer type without a broadcast compatibility check. |
| [79ae3fa](https://github.com/hollance/neural-engine/commit/79ae3fad53f24765f4839bfae3d589be2e5f40f4) | Retires the blanket claim about Macs lacking ANE and lists M1 systems. |
| [267a8be](https://github.com/hollance/neural-engine/commit/267a8be59cafee328e164fe52214441671808d12) | Narrows the M1 laptop entry to a specific port and screen configuration. |
| [bb2dcc8](https://github.com/hollance/neural-engine/commit/bb2dcc8cafea5c6517183a63fc5f538c01e22eb8) | Extends shared-memory discussion to Apple silicon Macs. |
| [3afed84](https://github.com/hollance/neural-engine/commit/3afed84f91e34c31cdef56ec42721286b029372e) | Integrates M1 coverage and shared-memory wording. |
| [437a098](https://github.com/hollance/neural-engine/commit/437a09863f6917ec37981ab97185680b1f1ce689) | Distinguishes CPU matrix units from ANE and restores the Intel memory caveat alongside A14. |
| [eae6d12](https://github.com/hollance/neural-engine/commit/eae6d12285804ddd81ef589100c6a0339d6a00e3) | Adds three compute-unit controls, limits historical INT8 claims and highlights constant-rank restrictions. |
| [5330827](https://github.com/hollance/neural-engine/commit/533082724b05c90adc04b495e31362f882965965) | Expands plan diagnostics with Core ML and Espresso log filters and notes redacted names. |
| [9c237cb](https://github.com/hollance/neural-engine/commit/9c237cb8da025eb8762dcdf5c6c1140b0994270d) | Points to external tinygrad experiments. No local implementation. |
| [1e400c4](https://github.com/hollance/neural-engine/commit/1e400c49c127224e954f9cb5c1951551335a13da) | Adds recorded investigation sessions as secondary sources. |
| [26498f3](https://github.com/hollance/neural-engine/commit/26498f306208d3c3253da2ea99aaa038b9375df7) | Tracks the move of the tinygrad accelerator directory. |
| [7ab130c](https://github.com/hollance/neural-engine/commit/7ab130cbfd73283c37ae34b9df6a3a52119f9f7f) | Integrates the external path fix. |
| [18725fe](https://github.com/hollance/neural-engine/commit/18725fed0e06dfb358ce086bb7d039d141cca823) | Revises the introduction and removes commercial links. |
| [fee4b24](https://github.com/hollance/neural-engine/commit/fee4b246394e697cdda540317d992daccf13204e) | Catalogues A15 phones and tablet with peak specifications. |
| [27a554f](https://github.com/hollance/neural-engine/commit/27a554fecdb789caa5efd520881c4ddace951333) | Integrates A15 inventory. |
| [94f4dbe](https://github.com/hollance/neural-engine/commit/94f4dbe7a55d95ada6019222d5cd8fbeaa013214) | Lists two iPad Pro sizes under M1. |
| [97fac5e](https://github.com/hollance/neural-engine/commit/97fac5e348de1e6db43d5239e7005f0732cf9235) | Integrates M1 tablet coverage. |
| [c927507](https://github.com/hollance/neural-engine/commit/c927507720bbc6bf3dff385dc95f6ef6484f9f69) | Fills in two base iPad generations and standardizes model names. |
| [b92b3d6](https://github.com/hollance/neural-engine/commit/b92b3d69fb098531a40fd1933a7ae57f6a69817a) | Integrates base iPad coverage. |
| [7221e51](https://github.com/hollance/neural-engine/commit/7221e51967940457848d1b3e90d76f7fa618c558) | Adds iPad Air and iPhone SE variants from 2022. |
| [b78d7e4](https://github.com/hollance/neural-engine/commit/b78d7e496cc8f11b9abf98adb999035b8f2bde28) | Integrates the Air and SE entries. |
| [a1f6869](https://github.com/hollance/neural-engine/commit/a1f686911274946a3ba9c66a7f86dd14c453163f) | Adds M2 laptops and conjectures reuse of an earlier design. |
| [49f3cac](https://github.com/hollance/neural-engine/commit/49f3cac5833bad65cf55f04b3c5d3761d2ece70c) | Adds M2 tablets and revises Apple TV numbering, corrected later. |
| [539a71d](https://github.com/hollance/neural-engine/commit/539a71dfa1ae5129780793dca7c1b1f2063d2e3e) | Integrates M2 and TV inventory. |
| [c77c64d](https://github.com/hollance/neural-engine/commit/c77c64d18e2e626b910ce61a3b7eddb1b16d033f) | Corrects the Apple TV 4K generation for 2022. |
| [7daecbb](https://github.com/hollance/neural-engine/commit/7daecbb5fcc5e0169cd17ab833593c9aa2cd4e47) | Separates standard and Pro iPhone 14 chip families. |
| [a9abcbb](https://github.com/hollance/neural-engine/commit/a9abcbbf470460677071289a495825b4df3ddba5) | Integrates A16 coverage and the TV numbering fix. |
| [2ab5c53](https://github.com/hollance/neural-engine/commit/2ab5c53340b0981d2d4cfd61f2ef20d30a6af865) | Adds the 2023 Mac mini under M2. |
| [4d98669](https://github.com/hollance/neural-engine/commit/4d98669ed7879e50760e2f4193f40da94e3e9705) | Resolves the catalogue overlap by retaining Mac mini and importing A16 and TV edits. |
| [8ec83f4](https://github.com/hollance/neural-engine/commit/8ec83f4c736d32b46d365aadc6f1cf3468da6260) | Adds the 2020 transition kit to the device list. |
| [a132cb8](https://github.com/hollance/neural-engine/commit/a132cb8177ca9c886db486c8b9f1c384fdc08e7a) | Integrates the Mac mini and transition kit. |
| [d1bda91](https://github.com/hollance/neural-engine/commit/d1bda912d5ba2bd48fdc9a8990889573aa8268c1) | Adds the 2021 iMac under M1. |
| [fe70825](https://github.com/hollance/neural-engine/commit/fe70825a3f1a899238626201772562b99508054e) | Separates M1 Ultra from Pro and Max by reported core count. |
| [2398310](https://github.com/hollance/neural-engine/commit/2398310fb71a6da364b3ff2a5fe0b873bf3131d5) | Splits M1 variants and adds M2 Pro and Max. The Pro paragraph inherits a naming error. |
| [1f03731](https://github.com/hollance/neural-engine/commit/1f037315e68253476a0b0ccbef0015efbd0bdb03) | Deletes a blank line between device entries. |
| [723043d](https://github.com/hollance/neural-engine/commit/723043dd3e727e7c7f1667ec5ff4dd8a69e3cbd0) | Integrates the expanded M-series breakdown. |
| [735bc24](https://github.com/hollance/neural-engine/commit/735bc249432252b0c1e79f5dc2af7bc6fbcbdb86) | Synchronizes the contributor branch with the M-series catalogue. |
| [0a73c7f](https://github.com/hollance/neural-engine/commit/0a73c7f3d136af468be8ba6f3ac7dd33b0a7fd8f) | Adds Pro notebooks and standardizes display sizes. A chip label remains inconsistent. |
| [2ee9fda](https://github.com/hollance/neural-engine/commit/2ee9fda095178965fa4e3ab9c1940c80a87c7200) | Adds Studio Display, iPad and notebook entries and refines CPU acceleration wording. |
| [aee51c4](https://github.com/hollance/neural-engine/commit/aee51c4b1889cff75cc376806a4205f68a3d50fd) | Integrates the display and device additions. |
| [3a70f18](https://github.com/hollance/neural-engine/commit/3a70f188d0d2a7a4ff986567002b9a511eb76549) | Clarifies the historical cutoff for pre-ANE chipsets. |
| [5c2627e](https://github.com/hollance/neural-engine/commit/5c2627e0add12bada03ddd58dc04424ddd6db522) | Integrates cutoff wording. |
| [ab4afe4](https://github.com/hollance/neural-engine/commit/ab4afe429226efcfa339a69236d107bf33411e7b) | Separates iPhone 15 and Pro entries by chip. |
| [b1af0f2](https://github.com/hollance/neural-engine/commit/b1af0f20a3c180a813776ab1db3f3a6f3de0d394) | Introduces S9 and revises the blanket Watch exclusion. |
| [7167223](https://github.com/hollance/neural-engine/commit/716722312e3f0f2fc5b9e2e7dbdf11f36213cbba) | Extends the proposed exclusion to Watch SE, later revised. |
| [dd08419](https://github.com/hollance/neural-engine/commit/dd084196953434e700dd6c94123ad93f6e69f0bc) | Integrates the S9 and A17 Pro catalogue. |
| [cebb2f8](https://github.com/hollance/neural-engine/commit/cebb2f8c303340d9385b3eae5e571ca57fcb24ef) | Pins tinygrad source to a fixed revision after earlier path churn. |
| [aed2e07](https://github.com/hollance/neural-engine/commit/aed2e075607b69402014adb551a44df03e8f7f66) | Integrates the immutable external reference. |
| [58b28a0](https://github.com/hollance/neural-engine/commit/58b28a0209e6bb452bb236df1707256a2f82036d) | Backfills S4 through S8 and retracts the earlier S9-first claim. |
| [297024b](https://github.com/hollance/neural-engine/commit/297024bb02ebd96d0b341770fa14d253ce6a6b39) | Integrates the revised Watch chronology. |
| [cef6fae](https://github.com/hollance/neural-engine/commit/cef6fae660d3c6453bad4d7cc348e069cb5e3aa5) | Pulls catalogue corrections and the pinned tinygrad reference into the contributor branch. |
| [f77fa2d](https://github.com/hollance/neural-engine/commit/f77fa2df1d9e7c7fbd82c24f3c135123ee65ea85) | Adds Vision Pro, M2 Ultra and M3 variants and distinguishes release windows. |
| [565eac6](https://github.com/hollance/neural-engine/commit/565eac6090a8a6757506fbb9fb88258ddbe23f49) | Integrates the expanded device list and notebook edits. |
| [af624ab](https://github.com/hollance/neural-engine/commit/af624ab648564e2419bf4624445d4be32a4844eb) | Adds the larger M2 MacBook Air. |
| [b660b1f](https://github.com/hollance/neural-engine/commit/b660b1fc521feef8ac119711709270205a1e31ff) | Integrates the M2 Air entry. |
| [4c1e283](https://github.com/hollance/neural-engine/commit/4c1e283f0f6088c5c7acf305d1aff5217b186ffa) | Fixes a Max label inside the M1 Pro section. |
| [918737a](https://github.com/hollance/neural-engine/commit/918737a3f8ac5932b66d7114ad644ddb34fb00ba) | Integrates the M1 naming correction. |
| [1242817](https://github.com/hollance/neural-engine/commit/1242817f7b4239877925645774da6fe13b0858dc) | Distinguishes Air sizes and adds 2024 laptops. |
| [9cf68eb](https://github.com/hollance/neural-engine/commit/9cf68eb0436fbbc7bba71e8d8c026ca40bed463e) | Adds iPad Air with M2 and iPad Pro with M4 with a peak estimate. |
| [4b7d9a5](https://github.com/hollance/neural-engine/commit/4b7d9a52917ad0bb0d3b7e1a6412646ca71dae6c) | Integrates 2024 laptop and tablet entries. |
| [784ef30](https://github.com/hollance/neural-engine/commit/784ef3037789badc0ab87e3d78e91b446b2c27e7) | Adds macOS power sampling with an example showing zero ANE power. No per-op attribution. |
| [b25362c](https://github.com/hollance/neural-engine/commit/b25362cfb33474d4da92448150bfbcbab9506542) | Integrates the power diagnostic. |
| [48ca514](https://github.com/hollance/neural-engine/commit/48ca5141a2a9e3a21969f0d42a1e48325ea9e918) | Adds placeholder A18, A18 Pro and S10 sections. |
| [a39f92d](https://github.com/hollance/neural-engine/commit/a39f92dd7d8649ff4ab4c487663a14a308845e02) | Supplies an S10 reference link. |
| [ab998f0](https://github.com/hollance/neural-engine/commit/ab998f05f9d67f6ed5f4171864da5df0e24b60c2) | Replaces the S10 stub with a tentative S9 comparison. |
| [0aaf7df](https://github.com/hollance/neural-engine/commit/0aaf7dfacea2a402fb1d017e5015695bd68c73ac) | Replaces A18 placeholders with reported core and throughput figures. |
| [b9acd60](https://github.com/hollance/neural-engine/commit/b9acd606101e85ef4803802ee879711c0a2157ba) | Pulls the power diagnostic into the A18 branch. |
| [09ba3d1](https://github.com/hollance/neural-engine/commit/09ba3d1790cb5c744d2ff6c59c062cd41822459b) | Integrates A18 and S10 entries. |
| [52bee12](https://github.com/hollance/neural-engine/commit/52bee1272cc9fc7b0dbba098ecf3b36192ffb457) | Adds tablets, M3 Ultra and M4 Pro and Max systems. |
| [10d3048](https://github.com/hollance/neural-engine/commit/10d30481b21ef12e88ca5cea2c886bb72b297de4) | Integrates this device expansion. |
| [61e6b82](https://github.com/hollance/neural-engine/commit/61e6b821b3745a98640935a5ce9966748ad1ba59) | Lists M5, A19 and Watches. Distinguishes GPU neural accelerators from ANE. |
| [31c3a12](https://github.com/hollance/neural-engine/commit/31c3a124fee2f413248a5a08c5ae660373a55c0e) | Integrates the M5 and A19 update. |
| [2b37b0e](https://github.com/hollance/neural-engine/commit/2b37b0eddcbe4508bdf225ba1e864bc3db25ea62) | Adds M5 Pro and Max plus tablet, laptop and phone entries. |
| [b6d90ef](https://github.com/hollance/neural-engine/commit/b6d90ef472b3af5adc2a34e905a8bc4d9f3e216c) | Backfills the iPhone 16e. |
| [d0bb530](https://github.com/hollance/neural-engine/commit/d0bb5305a595a59142df47a4581e8b0b765a7385) | Integrates the March inventory and phone correction. |
| [36c1d55](https://github.com/hollance/neural-engine/commit/36c1d55cebe916cb46f111748c97ebe7afc40737) | Adds reported A20 Pro and S11 specifications without workload tests. |
| [beef000](https://github.com/hollance/neural-engine/commit/beef0000ab38df4807acef6dc331ddc97525b897) | Integrates the latest device tables. The diagnostic guidance is unchanged. |
