# Speculative decoding: drafter, verifier, and controller playbook

This playbook assumes a tokenized target, a one-token decode kernel, and a place to stage provisional state.
The **drafter** proposes cheap future tokens; the **verifier** runs the target on candidate prefixes; the **commit kernel** publishes only the chosen continuation.
Bring up a scalar oracle first. An algebraic guarantee is marked as such; numbers from engines and startup cutoffs are measurements or heuristics, not portable defaults.

### Bring-up order

1. Make a deterministic one-row target baseline with recorded model weights, context policy, precision, and hardware.
2. Connect a zero-weight deterministic copy proposer and verify a single token in greedy mode. Expect a miss to cost a round, not corrupt state.
3. Add a two-token sampled chain with a tiny vocabulary and verify emitted frequencies before using fused normalization.
4. Add provisional KV slots and assert the committed prefix stays readable when a branch is rejected or a round is cancelled.
5. Add a fixed-capacity tree with two siblings, then variable verified counts, then device graph stitching.
6. Add adaptive width and compressed drafters last; tune only after the same target path passes the preceding checks.

## 1. Install the probability and state interfaces

- Give each request a committed prefix, absolute next position, random seed, sampler/filter state, attention key/value (KV) table, and any recurrent checkpoint.
- A lane can have one emitted token pending as model input; record its identity and position separately from the rows incorporated into its caches.
- A probability row has one value per target vocabulary token ID. Logits are unnormalized scores; log-softmax rows are already normalized log probabilities before any subsequent filtering.
- Tag proposal rows with source type, exact conditioning prefix, token-ID map generation, mask and filter policy. Store or deterministically reconstruct the **actual** proposal law used for the draw.
- Build target rows with the same model, precision and policy as plain decoding: history penalties, grammar, temperature scaling, top-k (score rank), top-p (mass cutoff), minimum-probability filter and a deterministic tie policy where applicable.
- Denote the normalized conditional target law by `p` and proposal law by `q` (unitless probabilities). Both are vectors over the full target vocabulary, even if proposal storage is sparse.
- Fully supported `p` and `q` can be scored directly; filtering or draft truncation can legitimately give `q` zeros. Do not divide by zero: a sample from `q` has positive `q[x]`.
- Never trim target support to match the draft. Zero-extend draft IDs after remapping; after filtering normalize on each law's actual support. A deterministic proposal is a point mass, not its raw score row.

### Sampled chain verifier

```python
def verify_chain(proposals, p_rows, q_rows, uniform, draw_weights, is_stop):
    # p_rows contains conditional targets for every candidate prefix plus the bonus row.
    accepted = []
    for j, x in enumerate(proposals):
        p, q = p_rows[j], q_rows[j]
        assert q[x] > 0
        if uniform() < min(1.0, p[x] / q[x]):
            accepted.append(x)
            if is_stop(x):
                return accepted, None
        else:
            residual = [max(a - b, 0.0) for a, b in zip(p, q)]
            assert sum(residual) > 0
            return accepted, draw_weights(residual)
    return accepted, draw_weights(p_rows[len(proposals)])
```

- `uniform()` is an independent uniform probability draw in `[0,1)`; `draw_weights` samples proportionally to nonnegative weights. Treat end-of-sequence and length limits as committed stopping rules, including a stop after a correction/bonus.
- **Guarantee:** accepted output mass at ID `i` is `min(p[i],q[i])`; rejection probability is `sum(max(p−q,0))`, exactly the normalizer of the correction. Their sum recovers `p[i]` at every visited prefix.
- Worked example: `p=[.50,.30,.20]`, `q=[.25,.75,0]`. Accepted mass is `[.25,.30,0]`; the `.45` rejection mass distributed with weights `[.25,0,.20]` restores the full target.
- Use stable log-normalization and sufficient accumulator precision; for a near-zero residual, recompute in higher precision rather than substituting a plain draw *after* observing a rejection. A true zero residual cannot be reached on reject.
- For greedy, use target argmax and stable tie-breaking, not the sampled acceptance formula. Score each candidate from its **parent's** target output; a row's output predicts after that row.
- A pruned lattice, best-of-many selector, or reused draft score may change `q` after selection. Do not insert independent block marginals into the chain proof or accept any sibling passing independent ratios.
- Safe arbitrary-tree verifier: draw from the target at the current prefix, use the matching edge if present, otherwise emit the draw and stop using the tree. One target draw per visited position; accepted paths never borrow a sibling's state.
- `CoupledDraft` (Strata): select both draft and target using `argmax(log(probability) + noise)` with common Gumbel noise keyed by `(seed,pos,token_id)`, where `pos` is absolute token position. Equivalently maximize `probability / exponential_noise` with a shared unit-rate exponential draw per ID.
- Use a separate random-purpose domain from acceptance/residual RNG (random number generator). Reuse target noise across siblings at the same position; never advance it by amount pruned or compiled batch lane. Mirror committed penalties/history and commit the actual target draw, not a second independent rejection step.
- Shared-noise matches can improve acceptance; there is no universal advantage over exact rejection sampling. Exactness comes from the target marginal at each prefix, not merely sharing seeds.

## 2. Choose a drafter and price the weight reads

RAM is random-access memory; VRAM is video RAM. FP16 and BF16 are 16-bit binary and brain floating-point formats; INT8 stores signed eight-bit integers.
`AL` means mean **emitted** tokens per round in the comparison below; log accepted proposals separately, and check a receipt's definition before comparing.

| Family | What to implement | Starting regime and precision guard |
|---|---|---|
| Plain (`width=0`) | Target emits one token; keep warm as oracle and controller baseline | High batch, cold MoE experts, low confidence, unsupported model |
| N-gram/suffix copy | Hash recent token tuples to candidate continuations; check equality before taking a hit | Zero draft-weight VRAM; not zero temporary scratch. Copy, editing, retrieval-augmented generation |
| Separate draft model | Run a smaller compatible model sequentially; maintain its own KV and vocab bridge | Few steps as a baseline for models without native heads |
| EAGLE-3/4 | Fuse target hidden-layer features, embed previous proposed token, run sequential draft steps | Predictable code and structured data; FP16/BF16 feature fusion (`fc`); Edge kept candidate/head FP16 as well |
| DFlash / DFlash2 | One bidirectional masked block (often 8–16 positions); concatenate target taps; DFlash2 adds grouped dynamic depthwise convolution and low-rank transition selector | Moderate-entropy chat and reasoning; preserve last decoder layer and validate selector precision independently |
| Domino | Block-16 parallel logits plus a small sequential gated recurrent unit (GRU) correction | Decouples heavy weight pass from cheap coherent rollout; combine with tree verification |
| DSpark / LiLiCorr / JetSpec | DSpark conditions on target taps with confidence/Markov correction; LiLiCorr walks a top-8 correlated lattice (7 proposals on Edge); JetSpec branches from a block-16/top-7 shortlist | Strata DSpark tap layers `[3,12,21,30,39]` are fixture-specific. A rank-16 LiLiCorr projector can be under 1 MB; not weight-free |
| DFly2 | Basalt uses target sparse latent KV/indexer taps; Strata records a 0.8-billion-parameter self-recurrent anchor-conditioned head | Profile actual serial dependencies; do not infer weight-pass count from the family name |
| Native MTP / CodePredictor | Multi-Token Prediction head chains or branches from pre-trained target features; per-codebook head variants for audio | Often 1–3 heads/passes; dynamic INT8 trunk or microscaled FP8 (MXFP8) linears; split `head_<i>` signatures on static devices |
| DMTP | Place anchor `A`, first MTP proposal `T1`, and six mask rows in `[A,T1,MASK*6]`; consume `T1` and device position in one graph | Basalt `12932954`/`#1700` uses a five-layer DFlash2 block, 7 proposals, 6.5→5.0 ms median; budget its draft weights and 1.3 MiB/session |

- In DFlash2, let `h` be the latent feature vector, `a_prev` and `b_child` learned vectors of equal rank, and `u_child` a unitless position score. Rank an edge by `dot(a_prev * project(h), b_child) + u_child`, where `*` is elementwise. Walk small candidate lists in registers; do not mistake ranking scores for exact proposal probabilities.
- EAGLE-3 Edge preset: 3 feature layers, 6 serial steps, top 10, 60 tree nodes. EAGLE-4: 12 steps, top 4, 16 nodes. These are fixture shapes, not required architecture constants.
- uzu: project accepted target taps and all draft layers' KV in one matrix product. A chunk outside the draft's sliding window can omit draft projection; still produce target state. Weaver expands top candidates (up to 256 per depth) with ancestor attention; a confidence head scores survival (35→6 dispatches, −73% GPU time in `#1267`); GPU `LinearizeTree` builds Euler ranges.
- uzu Weaver can pre-rotate the readout projection into the tied head's Hadamard basis and skip final-layer *prefix* computations that are not read, keeping prefix KV. Do not bypass unproven state writes.
- A lightweight native-MTP parallel experiment quoted `AL=2.87`, 1.92× in the upstream synthesis. Do not transfer a zero-*extra*-weight configuration or that number to Basalt's five-layer DMTP model.
- Magnitude supports suffix leaf-grafting beside the neural proposal and watches drift in draft gain/cost with a clamped Page–Hinkley detector; cold front rows that skipped experts cannot commit as exact target results.
- TensorFold `a13efbe9`: at boot compare all `1+…+48 = 1176` rows from widths 1–48 against one-token steps on the current GPU and driver. Promote solo copy width 32→48 only on byte equality; keep the narrow fallback. Scratch rises `.03 GiB` per stream; measured 256.1→296.0 and 248.0→287.9 tokens/s (+15.6% / +16.1%).
- llama.cpp combines N-gram variants with neural drafters (`ngram-mod`, fused target KV projections `#27310`) and can periodically retune depth (`#30213`).

### Fixture crossover on Jetson AGX Thor

| Model / workload | Path | Emitted `AL` | Draft + verify (ms) | Target throughput (tokens/s) |
|---|---|---:|---:|---:|
| Qwen3.8-27B, HumanEval | Plain NVFP4 weights / FP8 KV | 1 | 0 + 61.01 | 16.39 |
| Qwen3.8-27B, HumanEval | Serial EAGLE-4 | 9.13 | 23.81 + 68.36 | 99.05 (6.04×) |
| Qwen3.8-27B, MT-Bench | Serial EAGLE-4 | 4.37 | 23.9 + 68.3 | 47.41 |
| Qwen3.8-27B, MT-Bench | One-pass DFlash2 + DDTree | 5.01 | 9.75 + 69.92 | 62.95 (3.86× plain, +33% vs serial) |
| Qwen3-8B, HumanEval | Domino + DDTree | 8.19 | 6.40 + 20.27 | 307.21 (5.55× NVFP4; 18.97× FP16) |

These are TensorRT-Edge `471d34d6`/`23aa9e4d` figures; FP8/NVFP4 are eight-bit floating point and NVIDIA four-bit floating point formats. A large accept length can amortize repeated weight reads; it never replaces measuring milliseconds per committed token.

## 3. Compress proposals and allocate a joint budget

### Readout bytes and precision

- TensorFold's 79,591-row × 2,560-column MTP head read ~407.5 MB in BF16. Group-32 `affine4` stores four-bit codes with a scale and bias per group (~0.625 bytes/weight with 16-bit coefficients before padding). Receipt: approx. 140 MB stored, 267 MiB reported saved under its accounting, +16.4% solo code, +9–9.5% chat/sampled, +4.4–9.3% at 4–8 streams.
- TensorFold `b43b10f46d`: recode 135 MiB of BF16 MTP attention/feed-forward linears to MXFP8 **at load**, not per step. Keep 34 MiB of fusion projections and the shared expert as stored. Reported ~70 MiB less residency; 22/32 concurrent cells faster and 10 level.
- TensorRT-Edge `f98267ff`: 151,936→64K draft IDs gave 1.04× end to end, `AL=1.44` vs `1.45`. At 32K `AL=1.35`, 0.97× throughput. Treat 64K (or a cautious 48K floor when sweeping) as a starting point, not a law.
- Precompute frequency IDs; deduplicate and fill reserved rows with a least-recently-used (LRU) map from prompt/context IDs and committed anchors (Basalt `dflash2_vocab_map.hpp`). Stage aligned scores asynchronously; freeze the ID map until verify, including residual calculation, completes.
- For large heads, coarse scan → exact re-score can reduce bytes. Magnitude `q2g64` shortlists 64; Basalt `q80_screen` uses a two-bit proxy and exact Q8 re-score. A reported 256-candidate fixture ran 0.51→0.08 ms with no observed argmax misses; shortlist size and recall do not transfer across implementations.
- A greedy readout is provably exact only if every omitted score has a safe upper bound below the incumbent (consider ties), or all unproved rows fall back to full scoring. Strata `vhead_bitplane` uses a high-bit-plane bound and 1.5 μs seed; ~0.6% surviving rows is a measurement. Re-scoring a fixed shortlist alone is neither a guarantee nor a sampled target law.
- Basalt `c6fb553e` reverted a two-stage Q6 proxy head that was 3× slower on a small secondary drafter GPU and cost 6–8% end to end. Measure actual memory traffic, launches, and device topology.

### What to profile and optimize

- `B` active lanes, `m_b` proposed rows for lane `b`, and `M=B+sum(m_b)` total verify rows including one target anchor per lane. Add execution padding for actual kernel cost. `L_kv` is live KV tokens per lane, not the allocation limit.
- `c_j` is the conditional chance of accepting draft proposal `j` given survival to it. For a chain with `m` proposals, predict `E_emit = 1 + sum_{i=1..m} product_{j=1..i}(c_j)` tokens before clipping stop conditions. Three chances of `.7` give `2.533`; for a tree measure survival by depth without double-counting siblings.
- Divide total expected emitted tokens by measured batch round ms; choose lane widths jointly. Price the *incremental* rows around matrix tile/graph bucket boundaries. Include draft, verify-linear, verify-attention, dequantization, recurrent-stage/commit, and any uncovered transfer or sync costs. Do not double-count overlap.
- Example: `B=8`, `m_b=3` gives `M=32`; `8×2.533=20.264` expected emissions. At 10 ms it beats plain 8 tokens at 6 ms; at 18 ms (long KV or misses) it loses. Test width zero in the same workload.
- `vLLM #47808/#52228`: startup-profile graph buckets; rank depths by survival-to-cost. A double-buffered EMA (exponential moving average, example weight `.8`) lets the host pick a bucket without waiting on the current step. Fixed seven proposals lost 33% at 256 concurrent lanes on B300; the adaptive path stayed near fixed at ≤64.
- TensorFold Xe2 fixed width 15 vs width 3: short context 127 vs 85 tokens/s; at 121K tokens, 13.12 vs 26.89 (−51%). Price the increasing KV read slope; adaptive kept short throughput and beat fixed 3 by 6.17% at 121K. Width-3 around 64K is a sweep point, not a cutoff.

### Out-of-core MoE guard

- Mixture of experts (MoE) routes each row to `k` of `E` experts per layer (counts). For `m` independently and uniformly routed rows, `U(m)=E(1-(1-k/E)^m)` expected distinct experts. Include anchor rows, candidate siblings, and live lanes as applicable to the measured union.
- For `E=512`, `k=10`, `m=1` gives `10`; `m=16` gives about `139`. One layer missing 15% at 0.08 ms exposed time/miss would cost ~1.67 ms for 16 rows, versus 0.12 ms for one row under a serial uncovered-cost approximation.
- For `N_layers` MoE layers, an additive approximation is `T_miss=N_layers × U(m) × μ_m × τ`, where `μ_m` is miss fraction of distinct experts and `τ` uncovered ms per miss. Prefer measured route unions, resident/hot vs cold bytes, and observed exposed latency under overlap.
- RAM-spilled GLM-5.3-Flash receipt (Basalt): 26 of 288 experts in VRAM, ~84–87% draft acceptance yet two-row verify streamed ~2× cold expert bytes, 40.7→35.6 tokens/s (−11–13% across runs), with two-row arithmetic also losing token parity. Treat correctness and cost as separate gates.
- Try one candidate or plain first when misses rise; `m≤2–4` and `μ_m≈.05` are starting sweep points, not switches guaranteed by the union model. Hold weights/pages until all graph consumers are done.

### Reference allocator for a small joint batch

Use this exhaustive CPU oracle on small profiles; production can search local width edits, a bounded candidate grid, or a batch-budget dynamic program.
`options` contains legal tuples of lane widths under the fixed scratch/page budget. `estimate_ms` looks up measured or modeled batch wall time for the whole tuple, including the plain case. `confidences[b]` supplies conditional acceptance per depth for chain lane `b`.

```python
def choose_widths(options, confidences, estimate_ms):
    def emissions(width, conditional_accept):
        survived, expected = 1.0, 1.0
        assert width <= len(conditional_accept)
        for chance in conditional_accept[:width]:
            assert 0.0 <= chance <= 1.0
            survived *= chance
            expected += survived
        return expected

    plain = (0,) * len(confidences)
    def score(widths):
        assert len(widths) == len(confidences)
        expected = sum(emissions(w, c) for w, c in zip(widths, confidences))
        ms = estimate_ms(widths)
        assert ms > 0
        return expected / ms, -sum(widths)  # On a tie prefer fewer speculative rows.

    return max([plain, *options], key=score)
```

- In production, don't estimate a planned width with a profile from another model, quantization format, or hardware residency regime. Partition costs by device/driver, mesh, format, graph bucket, and live KV class.
- Use hysteresis when two width tuples score similarly; avoid bouncing between graph buckets. Include both short solo and large mixed rounds in the profile.
- Cache the old profile by version. A rollout that changes the verifier invalidates old timings and triggers a new budget sweep, even if numerical parity holds.
- If per-row confidence is unavailable, use held-out acceptance measured by depth and domain. Log gaps between predicted and observed emissions separately from cost errors.

## 4. Build and commit a fixed-capacity tree

1. **DDTree stage 1:** one GPU cooperative thread block per lane/proposal row; use online log-sum-exp and merge guarded top candidates. Tag scores as raw vs log-softmax to avoid duplicate normalization or comparing unnormalized rows when constants matter.
2. **Stage 2:** add a candidate's unitless log-probability to its parent's prefix score; select a parent-closed budget with stable ties. Emit flat arrays of token ID, depth, parent index, position, valid bit, and `uint32` ancestor mask `[T_exec,ceil(S/32)]`.
3. `T_exec` is padded verify rows and `S` is the kernel's addressable key positions (context plus staged suffix, or suffix only if the prefix is implicit). For `T_exec=64,S=96` this is `64×3×4=768 B`. Agree on bit order, root indexing, self bit, and prefix coverage with `fmha_decode_ctm` (fused multi-head decode kernel).
4. Give each padded row an in-range token and position plus finite self-attending dummy storage. It must not be visible to a valid row or write a real KV/recurrent slot. `S=0`, partial words, and no-child cases need guarded softmax.
5. On Edge at batch size one, DDTree yielded +11–42% accept length; +3.5–36.8% end to end for +4–9% verify time. That regime was weight-bound, not a license to widen at long context, high batch, or cold experts.
6. Preallocate graph buffers keyed by execution profile, shape and stable binding identity; verify the binding snapshot before replay. Stitch draft → verify → extend with device length, page tables and recurrent indices. Update a future-slot/token relay before host consumption (`FutureMap`, `HandlesInput()`). Keep only intended tiny results on the host.
7. TensorFold shares MTP matrix multiplies between greedy and sampled lanes. The measured implementation read back the needed sampled score rows, then used per-lane `(seed,pos)` RNG; avoid full readback when device sampling is available. Four–five stream fixture gained +15–24%, including 107.4→132.8 tokens/s, with solo/batch outputs matching.
8. For non-final prefill, remove outputs downstream of the last real consumer only. The final layer's state writes can be needed even if its output projection, feed-forward, final normalization or readout are dead. TensorFold `#2941`: −9.2–11.7% time to first token on relevant short drafted fixtures; native final-layer MTP blocked that pruning. uzu can bypass whole trailing layers only when they own no state and no tap reads their output.

### Cache positions and parser transaction

- Let `D` be proposals actually verified and `A≤D` accepted draft tokens (not correction, bonus or anchor). Start with `L` committed rows cached, one emitted anchor pending. Target `L+D+1` includes all proposals; serial draft `L+D` includes the anchor and all but its last proposal.
- Logical target trim is `D-A`; serial draft trim is `max(D-A-1,0)`. With `L=100, D=4, A=1`, target `105→102`, draft `104→102`. At `A=0` both end at 101. At `A=D`, target is 105, draft 104; feed the missing accepted token then the pending bonus if generation continues (`mlx-lm dfd2d3e`).
- For a tree, gather/compact by accepted node indices, not just row count. Never overwrite still-needed ring slots; if wrap aliases staged copies, drop a copy whose destination is overwritten by a later committed row before parallel scatter. Stateful recurrence needs a winning-path commit, not pointer subtraction.
- XGrammar can skip the drafter for a forced token chain and advance target state in one verifier pass; prove token-level uniqueness (including terminal state and segmentation), not just byte-prefix uniqueness.
- For `llguidance`/uzu, store inclusive DFS (depth-first search) subtree ends. On reject set `dead_until=node.trie_end+1`; jumping is constant time, though any bulk mask fill isn't. Roll back parser depth on ascent and restore the original stack before committing; stage masks behind the target forward when dependencies allow. Never consume a rejected proposal into the authoritative parser.
- `UnifiedSampling` (uzu) can reuse counter-keyed Gumbels when streaming a fixed filtered support; reports ~1.0–1.2 reads, no global scratch. Preserve deterministic tie intervals, finite endpoint guards, and an exact fallback if an iteration cap is reached.

### Queue and cache handoff checks

| State edge | Data dependency to assert before next use |
|---|---|
| Verify → commit | Positions, parent pointers, sampler outcomes and proposal map belong to the same generation. |
| Commit → future draft | The actual accepted path and pending target token are visible; retained target feature views still have a live owner. |
| Commit → cache publication | Target and draft lengths refer to the same logical prefix, accounting for the deliberately omitted serial draft write. |
| Parser → target sample | The grammar mask matches the prefix at this row, including a forced-token graft and terminal branch. |
| Cancel → allocator reuse | Old in-flight readers and writes complete before slots, maps or counters are reassigned. |

## 5. Calibrate platform paths and run the circuit breaker

| Platform | Verify and synchronization pairing to test |
|---|---|
| NVIDIA CUDA | Packed tree masks; capacity-padded cuDNN scaled dot-product attention graph reuse (MLX `#5061`: 106× graph-replay fixture). SGLang device fixups `#32219/#56601` removed ~0.5 ms/round; vLLM `#71717` uses unified virtual addressing for host-pinned grammar masks (80–300 μs saved). |
| Apple Metal | `sdpa_split` for query rows × grouped-query factor 33–128 on M5 Max (2.20× `#4723`); M1/M2 tested >8 (up to 6.5× `#4973`). Small row matrix kernels `qmv_mma`/`qmv_nax`; use device offsets and schedule next work before host token read. ARM64 event waits `LDAXR`/`WFE` avoid expensive completion polls. |
| AMD ROCm/HIP | TensorFold `#4673` shares 2 query rows per key load and 4 per value at ≥16K, +4–10%; bypass plain one-row. SGLang `#27967` fences forward completion before metadata overwrite; compare matrix-vs-dot accumulation for greedy parity. |
| Vulkan / Intel Xe2 / WebGPU | Xe2 L2-cache-warm row/head/slice order +33% at 131K; Vulkan grouped-query cooperative matrix folding 3.68× (`#33267`) and batching up to 128 dispatches per open command buffer (`f176c9f52`). WebGPU `mapAsync` instead of timer-based waits saved ~4 ms/step; avoid pre-encoding across interleaved main/draft work on one device. |
| Mobile neural processing unit (NPU) / CPU | Static `verify_K` signatures for 4 or 8 rows; warm smallest context bucket first. LiteRT-LM staged inputs on device and split INT8 `head_<i>` per step, 2.7–3× MTP speed and −415 MB resident memory; mask or tiny scalar readback only as backend permits. |

- Maintain separate warm buckets for speculative and plain paths. Measure wall-clock `round_ms` and actual emitted `round_tokens`; use `EMA(round_ms)/EMA(round_tokens)`, never the unweighted mean of per-round ratios. Skip cold step 0 on both paths; collect at least 16 warm samples and bootstrap missing plain cost.
- `MtpGatingPolicy` (`952bf286`,`e9b9db2a`): half-life 32 steps; EMA update weight `max(1−2^(−1/32),1/n)` at sample count `n`. Disable above `1.05×` plain. Probe for four warmed steps, re-enable below `.95×` plain. For plain 5 ms/token, disable above 5.25 and require probe below 4.75.
- Simplified backoff: wait `min(512,64×2^f)` plain steps, with failure/flap exponent `f≥0` (cap `f` at 3 before shifting). Keep probation after a successful probe; near-boundary repeats should not continually reset backoff. LiteRT-LM distinguishes ordinary failed probes (cap 128) from repeated flaps (cap 512).
- Keep counters for plain steps, warmed spec rounds, probe samples, and accepted/committed counts. Only probe when both graph and memory budgets fit. High variance, workload drift or idle gaps can change the optimal regime; zero negative turns is a fixture observation, not guaranteed by a reactive policy.
- TensorFold `#3305`: verify kernel +5.9% made a time-driven depth heuristic emit 2.98 rather than 3.08 tokens/round; two-stream throughput −3.2%. Retest the complete closed loop after every verification-kernel change.

## 6. Acceptance checklist and stop conditions

1. Enumerate small discrete laws (including zero-support proposal IDs, grammar masks, and near ties); validate empirical conditional frequencies and Kullback–Leibler divergence with uncertainty. Exactness claims assume exact scoring, normalization, selection and commit; roundoff and approximation need independent gates.
2. Compare token hashes with plain at temperature zero. At positive temperature compare distribution first, then test seeded identity for the same sampler across solo, batched, graph buckets, and matching counter streams.
3. Poison padding with non-finite sentinels. Check all-accept, first reject, stop mid-block, ring wrap, tree siblings, cancellation, and cache/grammar restore. Validate no padding or discarded branch can write visible state.
4. Probe deterministic mixture-of-experts reduction: FP16 atomic scatter-add flipped near ties (`23aa9e4d`); keep per-route partials, accumulate in fixed top-k order in FP32, and cast once. Confirm sorted reduction covers ragged lanes, not just batch size one.
5. Compare short code, copy, chat, long context, high concurrency, and hot/cold expert residency with interleaved warmed baselines. Collect median and tail latency, memory high-water mark, per-stage trace, and draft/target bytes. Reject any fast path that fails state, distribution, or latency gates.
