# MTPLX optimization history

Snapshot [3657ab9c106bcea5ec00a9b6b76f9f363c34407b](https://github.com/youssofal/MTPLX/commit/3657ab9c106bcea5ec00a9b6b76f9f363c34407b)
is the MTPLX 3.0.1 release commit. The README's headline Qwen4
measurements label the test version 3.0.0. Read the
[tip-of-tree audit](mtplx.md) for the current source behavior.

## Coverage

[Commit ledger](mtplx-history.tsv) includes all 3,808 commits reachable
from the snapshot, including 483 merges. Each row includes the subject
with whitespace normalized for TSV display. The first-parent chain has
1,691 commits. The earliest reachable root is `de6937ef`, dated
2026-05-02. This scope is the published history leading to the pinned
release. It excludes unmerged remote work and other unreachable refs.

The ledger classifies changed paths from the tree diff against the first
parent, and uses the empty tree for the root. Merge rows describe the
integrated delta. Files can be counted again in the individual side-branch
commits, so sums across rows are not code-size totals. Author dates can
precede integration dates. Scope tags are inferred from paths, never
treated as performance or correctness evidence.

| Disposition | Commits | Inspection |
|---|---:|---|
| Selected diff reviewed | 37 | Read the changed hunks in the mechanism, test, or measurement fixture under discussion and checked surrounding code or commit rationale where necessary. Broad commits received a scoped review. |
| Focus path metadata only | 9 | Touched one of the six focused files, including integrations. |
| Related path metadata only | 1,055 | Touched native code or related runtime files. |
| Other path metadata only | 2,707 | Classified by changed paths and ancestry. |

The six focus files are `round_program.py`, `adaptive_ev_depth.py`,
`row_stable_verify.py`, `verify_crossrow.py`, `engine/commit_qwen4.py`,
and `engine/contracts.py`. The selected sequence also includes related binary ABI,
platform, prefill, and rollback corrections. No hardware benchmarks were reproduced.

## Selected commit dispositions

| Commit | Disposition from the relevant diff |
|---|---|
| [`8a70487a`](https://github.com/youssofal/MTPLX/commit/8a70487a) | Adds opt-in affine-4 cross-row QMV and an activation-sum table. Keeps inline sums as an internal comparison and tests against a perturbed table. Source-reported kernel-level gains do not establish a whole-round improvement. |
| [`a603adaa`](https://github.com/youssofal/MTPLX/commit/a603adaa) | Adds a native replay site for recurrent commit on rejected Flash-Next rounds. The site records and proves the model’s own arithmetic before use. |
| [`9a40d11c`](https://github.com/youssofal/MTPLX/commit/9a40d11c) | Supersedes full-layer n-gram replay with captured recurrent rows. Turns the preceding native commit site off by default after an 859-round upstream experiment found the round 0.3–0.6 ms slower despite native replay coverage. |
| [`f5dfc78a`](https://github.com/youssofal/MTPLX/commit/f5dfc78a) | Moves model-path admission toward config/geometry and reported fences. Unread or unsupported config is surfaced instead of silently claiming the compiled path. |
| [`9ab2bcb8`](https://github.com/youssofal/MTPLX/commit/9ab2bcb8) | Records an opt-in fixed-depth greedy slot as one round program with draft, verify, device kept-count and commit. Tests stock behavior when rounds are undone. |
| [`32627a0d`](https://github.com/youssofal/MTPLX/commit/32627a0d) | Adds native coverage and timing to request receipts. Use this as observability evidence, not evidence of higher coverage. |
| [`6c8fb86d`](https://github.com/youssofal/MTPLX/commit/6c8fb86d) | Extends replay to sampled decisions. Device FP32 predicts the verdict; host FP64 confirms, and disagreement triggers restore and reference replay with the same draws. |
| [`273568f8`](https://github.com/youssofal/MTPLX/commit/273568f8) | Classifies inability to run the host law as disagreement, exercising the same undo/reference path rather than allowing speculative publication. |
| [`896c98b6`](https://github.com/youssofal/MTPLX/commit/896c98b6) | Supersedes source-text editing of recurrent kernels with one shared builder, proving every keep count and preserving rollback windows despite integrated tree changes. |
| [`d3095cd8`](https://github.com/youssofal/MTPLX/commit/d3095cd8) | Charges private first-use parity copies against a shed threshold. A request can proceed on reference execution while an optional proof waits for memory headroom. |
| [`dae3231d`](https://github.com/youssofal/MTPLX/commit/dae3231d) | Adds strict greedy row-stable affine QMV, precise gating, and compile-key separation. Keeps exact serial-row fallback for uncertified shapes. |
| [`36dd87c3`](https://github.com/youssofal/MTPLX/commit/36dd87c3) | Changes the Inkling short-convolution fusion default to off after a reported T=2048 interleaved A/B. Nearby convolution/norm changes improved prefill, while this isolated switch cost 1.2–2.7 ms per chunk. |
| [`c9cee4ea`](https://github.com/youssofal/MTPLX/commit/c9cee4ea) | Integrates the V3 branch. Read the merge delta as compatibility and integration evidence, not another independent feature or measurement. |
| [`1fc429b2`](https://github.com/youssofal/MTPLX/commit/1fc429b2) | Defines typed profile, flight, decision, publication and receipt fields in C++ and Python; adds layout parity checks and execution-profile-keyed cache isolation. |
| [`66c62473`](https://github.com/youssofal/MTPLX/commit/66c62473) | Integrates the contract and admission series into its parent lineage; count the ABI evidence once with the introducing commit. |
| [`dc17c0c8`](https://github.com/youssofal/MTPLX/commit/dc17c0c8) | Adds explicit tree path decisions, counter-based sampling, and exact residual correction. Relaxed acceptance is opt-in with separate accounting. Reported tests cover finite fixtures and selected distributions. |
| [`49611f6f`](https://github.com/youssofal/MTPLX/commit/49611f6f) | Replaces global completed-serial tracking with per-queue in-flight identity and ordered same-device handoff. Retains referenced owners to the last consumer and adds native pipeline lifecycle. |
| [`b0f0e347`](https://github.com/youssofal/MTPLX/commit/b0f0e347) | Wires the round coordinator and runtime feature switches into V3. Distinguishes admitted native, declined and alternate compute-mode paths. |
| [`010160cd`](https://github.com/youssofal/MTPLX/commit/010160cd) | Tightens hot-loop routing and decline reporting. Coverage receipts become material evidence for comparing runs. |
| [`caa4862b`](https://github.com/youssofal/MTPLX/commit/caa4862b) | Fixes a row-stable evaluation failure inside compiled Qwen4 decode. Eager verification is insufficient qualification for a compiled route. |
| [`67284c12`](https://github.com/youssofal/MTPLX/commit/67284c12) | Wires deferred recurrent commit into fixed-width Qwen4 verification behind an opt-in path with validated state specs. |
| [`dc85c655`](https://github.com/youssofal/MTPLX/commit/dc85c655) | Adds the Qwen4 single-command-buffer route that combines draft and verify. Its advertised hypothesis is superseded by the measured routing decision below. |
| [`339ae61b`](https://github.com/youssofal/MTPLX/commit/339ae61baed5168780cc88672c5559459be56e7e) | Removes persistent LUT4 MoE dispatch, its kernel, and its dedicated tests after author-reported regressions on both 40- and 80-core GPUs. Use whole-round A/B across GPU tiers before enabling persistent MoE. The revert provides no isolated throughput figure. |
| [`a553d532`](https://github.com/youssofal/MTPLX/commit/a553d532) | Turns Qwen4 one-CB fusion off by default and fixes compact draft-head output width. Upstream M5 Max interleaving reports 185.6 vs 185.7 tok/s steady, plus ~430 ms extra recording/sealing per capacity bucket on short prompts. |
| [`88265020`](https://github.com/youssofal/MTPLX/commit/88265020) | Adds opt-in depth scoring using conditional acceptance and observed context-bucket cost, cross-request priors, and measured lookup backoff. Synthetic tests are not hardware speed measurements. |
| [`1220572d`](https://github.com/youssofal/MTPLX/commit/1220572d) | Adds width calibration for routed models and increases Q8 hyper-connection verify tile grouping to four for short widths. |
| [`b5df9de2`](https://github.com/youssofal/MTPLX/commit/b5df9de2) | Returns short-width Q8 grouping to two after a reported M5 Max loss, while detecting Qwen4 MoE for the cost model. |
| [`2329e9d3`](https://github.com/youssofal/MTPLX/commit/2329e9d3) | Adds FP16 boundaries, fixed-width PLE checks and batched compile cases. Fixes QSA capacity truncation on demotion. The commit reports long-turn and SSD-prefetch gains, with multiple changes bundled. |
| [`f19c2107`](https://github.com/youssofal/MTPLX/commit/f19c2107) | Expands capacity, dtype and architecture guards and separates prefill/draft/verify coverage. Treats persistent MoE and several alternate modes as gated experiments. |
| [`409dc98d`](https://github.com/youssofal/MTPLX/commit/409dc98d) | Tightens request-start offset and replay RNG restoration, and fingerprints the effective attention precision in cache identity. Adds accounting for requested versus executed routes. |
| [`7765c9b7`](https://github.com/youssofal/MTPLX/commit/7765c9b7) | Fixes hybrid restore at the committed boundary, propagates stop to the round path, and retains an explicit unsupported-processor fallback. |
| [`dd945f11`](https://github.com/youssofal/MTPLX/commit/dd945f11) | Corrects replay guards and native coverage calculation. A missing draft denominator must not be interpreted as full native coverage. |
| [`f5799c92`](https://github.com/youssofal/MTPLX/commit/f5799c92) | Further tightens native accounting and replay bounds in review. Distinguishes evidence of a native stage from evidence of a fully native round. |
| [`f81c2b20`](https://github.com/youssofal/MTPLX/commit/f81c2b20) | Adds a guard around optional n-gram memory pinning; related round-source edits are hygiene. Pin availability needs its own memory admission. |
| [`3c584a1a`](https://github.com/youssofal/MTPLX/commit/3c584a1a) | Changes compute-mode parsing and CLI/profile reporting. Compare recorded effective modes when interpreting cross-version results. |
| [`48841767`](https://github.com/youssofal/MTPLX/commit/48841767) | Reduces recording churn by making QSA/dense buckets and width transitions more stable. Adds FP16 drafting for older GPUs with a wider residual stream to avoid overflow. |
| [`99138cb4`](https://github.com/youssofal/MTPLX/commit/99138cb4) | Fixes B≥2 tree verification and commit by carrying per-slot accepted rows and masks. Fixes cohort lockstep and dense cut handling; singleton parity could not detect the issue. |

## Decisions to carry forward

1. **Benchmark the entire round before changing replay granularity.**
   An individual recurrent replay and one-CB fusion both had plausible
   GPU-level savings. The former slowed the round when commit became
   an immediate wait, and the latter tied in steady state while adding
   short-turn recording cost. Retain host seam and recording counters,
   and compare short-turn and long-turn results separately.
2. **A proof is an optional resource consumer.** The first-use test should
   reserve private memory below the same headroom target used by serving.
   Defer the proof and keep the reference route available when room is tight.
3. **A benchmark must distinguish stage coverage from committed rounds.**
   Report phase denominators and decline reasons; a zero denominator is
   inapplicable. Include partial fallback, cancellation, and multi-row
   commit in correctness gates.
4. **Validate completion by writer identity.** A completed command
   on queue B cannot establish that preceding work on queue A finished.
   Use per-queue flight tracking and an explicit ordering handoff.
   Retain resources through the last actual reader or writer.
5. **Unify performance evidence by mechanism, not commit volume.** Keep
   upstream negative findings beside promising kernel experiments and
   qualify every portable rule against the receiving runtime and shape.
