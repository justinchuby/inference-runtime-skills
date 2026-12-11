# Async Overlap, Readout & Sampling Engineering Playbook

Start with a trace and label the bottleneck: (1) output readback before the next submission, (2) next-step metadata updated from device results on the host, or (3) vocabulary projection/logit/sampler traffic. Fix each separately, then test their composition against serial execution.
Numbers below are reported fixtures or starting heuristics, not promised throughput. A device transfer can be asynchronous and still be on the critical path.

## 1. Baseline, ownership, and readiness

- Prefill consumes input tokens in chunks; decode produces new ones. Speculative verification scores draft candidates with the target, then commits only the chosen prefix and any legal target bonus token.
- Record host preparation, graph submit, device start/end, sampling, metadata fixup, copy completion and host result consumption separately. Use the **union** of busy device intervals, not a sum over concurrent streams.
- Let $t$ be a step index; $T_d$ its device work duration, $T_s$ the next submission-ready time and $T_m$ the next prerequisite-ready time (all in µs relative to step $t$ start). Exposed starvation is $\max(0,\max(T_s,T_m)-T_d)$ before launch overhead. For $T_d=800$, $T_s=350$, $T_m=800$, gap is zero; a metadata fixup only ready at 1,000 imposes at least 200 µs.
- Measure cold capture separately. On hot runs hold model, workload, batch mix, max context, committed output count and sampler semantics fixed; pair alternating baseline/candidate runs across representative sizes.
- A `StepTicket` needs `{slot, epoch, device_ids, accepted_count, device_commit_event, copy_done_event, requested_logprob_outputs, leases}`. Release a slot only when all downstream readers (including host) drain or release it.
- Put scalar positions/lengths and accepted counts in stable device `int32` tensors (or wider if the declared context needs it); carry per-request random state separately. Keep capacities, addresses and strides stable across captured replays.
- Double buffering assumes at most one lookahead step plus a consumer that respects fences. Apply backpressure or expand the pool if an output handler outlives its lease.
- Define cancellation/stop semantics up front: speculative queued work after a terminal token must not publish cache, grammar state, random state or user-visible output. Let safe in-flight kernels drain; discard their epoch.
- For a 32-step trace aim to remove unexplained inter-step holes (15 µs was a tuning target), not to assert literal zero gaps on every platform. Busy kernels with shallow occupancy or tail waves are a separate problem.

## 2. Relay a device result without waiting for the host

| Runtime architecture | Device step handoff | How the host finishes |
|---|---|---|
| MLX lazy graph (`mlx-lm b43194c`) | Build `next = step(current_tensor_handle)`, `mx.async_eval(next, next_requested_outputs)`; two banks plus capacity-padded KV (key/value memory) | Read current `int32` ID only after submit; release unneeded graph nodes; bounded Metal tasks |
| Eager SGLang (`#11210`) | Negative placeholder in `input_ids`; device `FutureMap` gather after producer completion event | Schedule/H2D (host-to-device) stream and forward stream; asynchronous D2H (device-to-host) copy on copy event |
| Eager vLLM Model Runner V2 (`#25266`) | Persistent device block tables; only flat NumPy diffs travel from host | Update persistent and produce contiguous forward tables with Triton; sample and track random seeds on device |
| Native LiteRT-LM (`faba3507`, `76feb808`) | `Sampler::HandlesInput()` chains `(id, pos+1, mask)` into next device inputs | Copy 4-byte ID async and wait after next forward is queued |
| Static native graphs and command buffers | Captured `ggml` graph, CUDA graph, Metal encoder, Vulkan command buffer | Host reads only leased staging buffers and honors completion/dependency barriers |

1. In `FutureMap`, encode `-(slot+1)` if slots start at zero (upstream labels placeholders `-slot_idx` with positive IDs). Use signed placeholders and never send a negative token to an embedding gather.
2. The forward stream records an event after writing real `int32` IDs and device sequence metadata to reserved slots. Next schedule stream waits before resolving placeholders; it records its own metadata-ready event for the next forward.
3. Use a generation per slot: producer and consumer agree on the epoch; reject stale epochs and do not recycle a slot until both dependency and ownership fences resolve. Event waits are device-ordered, not CPU synchronization calls.
4. Flatten block edits such as `(request_row, logical_block, physical_id, generation)` for new pages, remaps or retirements. Bound counts, coalesce duplicates or specify ordering, and update device persistent `[batch_capacity, blocks_per_request]` tables in place.
5. Gather the active rows to contiguous per-forward descriptors on-device, with real lengths and masked capacities. Keep row mapping stable across the outstanding tickets; delayed host edits must not clobber just-committed device lengths.
6. Native chaining is unsafe if the sampled token is needed on the host for per-layer embeddings (PLE) or the same key/value bank is still read. Bypass or move lookup to a device-resident cache with address and lease guarantees (`LiteRT-LM a24de838`).
7. With two compute-saturated `EXTEND` (prefill) batches, drain the previous result before queueing the next if necessary (`SGLang #11856`). Do not inflate time to first token (TTFT) to claim overlapping submissions.
8. Use a pinned output ring and copy only committed IDs and requested score/index fields. Formatting log probabilities inside forward or checking token singleton values with `.item()`/`.tolist()` synchronizes; `SGLang #14096` recovered about 30% on its fixture by deferring logprob work.

## 3. Three-graph speculative fixup and cross-stream safety

1. Capture bounded shapes for Draft → Target Verify → Draft Extend. Draft writes proposals/tokens and branch metadata, and the target verifies the declared rows with masks; inactive/dummy rows must be safe and never commit.
2. Verify computes accepted path/length and optional bonus with the reference accept/reject policy. Store IDs, commit count and the committed random-counter delta as device outputs; scheduling never calls `.item()` on these.
3. Keep the fixup captured in Extend's prelude or the relevant graph boundary. A Triton hook increments sequence lengths, compacts accepted KV slots and masks, updates FlashMLA (fast multi-head latent attention) block tables, and fixes Mamba/Gated DeltaNet recurrent state indices.
4. Accepted-only slots, position edits and draft state all share a commit epoch. Reserve enough page and branch capacity ahead of time; on overflow use an explicit slow path rather than unbounded dynamic graph shapes.
5. Chain a device event from Verify to Extend, then queue further work against the device handle. SGLang `#32219`/`#56601` removed a roughly 0.5 ms seam that formerly synchronized a dedicated D2H stream for CPU lengths.
6. Retire D2H buffers when the asynchronous result copy completes and host readers finish. Preserve exact accepted counts across zero/partial/full acceptance and report only committed rows after EOS (end of sequence).
7. Fix the two different hazards independently: `tensor.record_stream(forward_stream)` or an equivalent lease prevents caching-allocator reuse (`#34076`); schedule must also wait for `last_forward_done` before overwriting shared `req_to_token_pool` mappings (`#27967`, write-after-read).
8. Treat read-after-write and write-after-write similarly: consumer waits for metadata producer; concurrent writers need ordered generation updates or disjoint storage. Preserve events and buffers across error/cancel cleanup.
9. Avoid CPU metadata rebuild implicitly triggered by changing view shapes. Use fixed capacity plus device cursor/attention mask. `mlx-core #5061` capacity-keying removed a recompilation failure mode (39.4→0.37 ms in a fixture). In MLX variable acceptance needs a device-managed cursor, not a Python integer rewind.
10. Use TVM foreign function interface (TVM-FFI, FlashInfer `#1641`) to dispatch C++ kernels through a stable C application binary interface, retaining input buffers across async returns; measured ~1–2 µs versus ~15 µs bindings on relevant paths. This is separate from kernel time.
11. Measure Python cyclic garbage collection (GC) jitter before changing policy; use `gc.freeze()` on long-lived objects and `gc.disable()` only over measured hot windows or with scheduled safe collection. Break runner↔attention-backend cycles before recapture/reload; frozen graph refs can leak gigabytes (`#49263`, `#50982`).

## 4. Native completion and backend-specific guardrails

- **Metal ARM64:** Register `addCompletedHandler` before submit; write completion with release semantics then `SEV` (signal event). Wait using `LDAXR` (load-acquire exclusive), test predicate, `WFE` (wait for event) and retry; `CLREX` clears the exclusive monitor on exit.
- **Metal correctness:** A wakeup is a hint, not proof; handle spurious events, already-complete events, faults and teardown. Keep the flag/status alive through the callback and use a blocking fallback when appropriate. iPhone 15 Pro receipt `39889f6f` reports +15–25% decode vs scheduler sleep.
- **WebGPU:** Await native `GPUBuffer.mapAsync()` from Wasm via `EM_ASYNC_JS`; no `emscripten_sleep(1)` loop. Browser nested timers can impose ~4 ms/token (`fd03d1c3`). Unmap before reusing a staging buffer; separate mapped readback from GPU-written storage.
- **OpenCL:** Queue async ID read and `clFlush` the producing queue before waiting for its event; submit the next chain first (`20ca83b3`). Bound flush size on shared devices.
- **Vulkan:** Measure bounded 50–200 µs user-space polling before OS sync-fence sleep; flush/close any open compute batch and insert visibility barriers before an explicit out-of-band copy. Dual RTX 4090 `#34027` receipt reports +54% tensor-parallel throughput; not portable to every scheduler.
- **Lookahead gains plateau:** Browser fixtures prepare up to two command buffers for one model but reduce to zero under interleaved model contention. For Metal use a bounded in-flight queue (MLX fixture cap `MAX_ACTIVE_TASKS=10`, not minimum lookahead).
- **Don't mistake inter-kernel gaps for readback:** Persistent encoders or command-buffer batching can help subsequent device launch overhead. Track read/write sets, flush before external operations and do not elide barriers on actual hazards.

## 5. Prompt liveness and distributed readout

- **Lowest-risk token peel (`mlx-lm 24fefe3`).** Process `prompt[:-1]` in chunks to update state, then run `prompt[-1:]` exactly once for first-token readout. A one-token prompt has no prefix work; empty input follows the model's beginning-token policy.
- **Prove last layer output is unused.** For a non-final input chunk, finish all required last-layer key/value, recurrence, convolution and related side writes, then skip the remaining attention output projection (`o_proj`), multilayer perceptron (MLP), final normalization and language-model head (`lm_head`) if no reader remains.
- **Final chunk cropping.** Keep full causal attention state for all tokens. Gather output-bearing rows of both weighted values and residuals after attention, before `o_proj`/MLP (llama.cpp `#33734`, `#33557`). If model state requires an omitted output, use the unmodified path for that state.
- **Consumers override the rule.** Prompt log probabilities, requested hidden states, scoring/embedding paths, taps, or a pipeline stage expecting all hidden rows can force full evaluation. DFlash can tap intermediate layers (Gemma 4 case: layers `[1,12,23,35,46,57]` of 60); Nemotron Multi-Token Prediction (MTP) reads final-layer rows and blocks the elision.
- **Costs.** Let $B$ be batch sequences, $C$ tokens/chunk, $V$ vocabulary tokens and $b$ bytes/logit. Cropping from $C$ to 1 row saves $bB(C-1)V$ output bytes. At 1, 4,096, 152K and 2 bytes, that's 1.24 GB before intermediates; reported runtime peaks include additional scratch.
- **Receipts.** TensorFold `#2941` Gemma 4 31B: −3.88% cold TTFT at 32K and −9.2% to −11.7% in 2K drafted cases; Nemotron without drafting −2.31% at 32K; Qwen3.6 −28.4 ms at 32K with matching `.st` and `.blk` digests.
- **Tensor-parallel greedy (`b00f466b1`).** If each rank owns disjoint vocabulary rows and gets the necessary hidden input, locally reduce `(max_val:float32, global_id:int32)` per output row and reduce across ranks using identical ties (e.g. lowest global ID).
- **Wire example.** Five verify rows on each rank, 8 bytes/pair, gives 40 bytes per rank of candidates vs 2.5 MiB full logits at 131,072 tokens and FP32 (32-bit floating-point). Top-k can merge local top-k lists under the same total order; general probability normalization/top-p requires more reductions and is not solved by a max pair.
- **Evidence.** TensorFold ERNIE 5.5 on two GB10 devices: 14.13→14.87 tokens/s (+5.22% end-to-end) with matching token SHA-256 digest. If sharding contraction dimensions rather than vocabulary rows, sum partial logits before local argmax or use a proven alternative.

## 6. Exact bitplane head vs approximate proposal shortlist

| Method | Data path | Correctness boundary |
|---|---|---|
| Strata `vhead_bitplane.cu` | Lossless split, 4-bit tiled `hi_tiled` high plane + residual representation and upward-rounded norms; 8-bit integer (INT8) tensor-core upper bounds, then exact rows | Exact greedy only if the upper bound covers all reference arithmetic/tie cases |
| Magnitude `q2g64` | 2.25-bit per weight coarse vocab scan, `SHORTLIST_K=64`, then gather/rescore exact rows | Individual rescores are exact; shortlist membership is approximate; exact target verification can still preserve target semantics |
| Basalt `q80_screen` | Plane-aware 2-bit shortlist then fixed `RescoreRow` accumulation | Candidate screening and exact rescore are distinct; benchmark by GPU placement |

1. In an exact bound, let $x$ be the hidden activation row, $w_j=h_j+r_j$ vocabulary row $j$ split into high part and residual (vectors with unitless coordinates). A conservative score bound is $x\cdot h_j+\lVert x\rVert_2\lVert r_j\rVert_2+\epsilon_j$, with nonnegative $\epsilon_j$ in score units covering rounding, activation quantization and reduction error; use upward rounding and blockwise residual bounds as needed.
2. Example: high dot 10.1, activation norm 2, residual norm 0.3, guard 0.01 → upper bound 10.71; an exact incumbent of 10.8 rules it out. A bound equal to 10.8 stays unless the tie rule proves it cannot win. Missing/non-finite bounds require exact fallback, not pruning.
3. Use packed high plane and upward-rounded FP16 (16-bit floating-point) residual norms such as `rho_sb[n_out][8]`; Strata used `m16n8k32` INT8 tensor-core scoring. The 248K×2,048 fixture reported 254 MiB high plane and 3.8 MiB norms.
4. Pick `seed_best` from screening, then run ~1.5 µs one-warp exact seed scoring for the pruning threshold. Scan surviving tiles (~3 µs lookup in the fixture), rescore with the exact reference accumulation, and reduce over `(score, global_id)` with its tie rule.
5. Do not equate exactness with a fixed survivor count: close logits or weak bounds can force far more rows and favor the unscreened reference. Strata measured 100.000% argmax agreement at ~50% vocabulary head bandwidth, not a worst-case bound.
6. Approximate path: consider `q2g64` for vocab ≥4,096, hidden width divisible by 64 and original head ≥1.5× wider (Magnitude import policy). Scan coarse codes; gather 64 rows from the exact head; score only those rows. This measured 3–7× lower **draft** head traffic.
7. Measure recall of true top candidates, committed tokens/time and exact target distribution under correct verification. For stochastic speculation expose the actual proposal probabilities/support to acceptance logic; replacing the target head itself by a shortlist is not exact.
8. Negative result: Basalt `c6fb553e` reverted a distinct two-stage `Q6_K` proxy replacing an exact `Q8_0` head on DeepSeek-V4.1. On small secondary drafter GPUs it was 3× slower, costing 6–8% decode end-to-end. Include gather overhead, launch count, cache residency and that device's effective bandwidth before admitting a shortlist.

## 7. Sampling without unnecessary normalization and sorts

1. Write down the reference order and tie policy: grammar, penalties/biases, temperature, top-k (retain a count), top-p (retain a cumulative mass), `min_p` (relative probability to maximum), and final draw. Engine ordering can differ. Algebraic substitutions must preserve that order, including “minimum kept” rules.
2. GPU static multi-output (`llama.cpp #25532`, `#30223`): represent verify logits `[draft_rows+1, vocab]` locally, with valid-row masks; write `int32 ids[draft_rows+1]` plus requested fields. At four drafts and 131,072 tokens, 2.5 MiB FP32 D2H becomes 20 bytes of IDs. A device-side verifier still needs whatever probability inputs its exact acceptance rule demands.
3. `min_p` log threshold: for dimensionless processed logits $\ell_i$, row max $\ell_\mathrm{max}$, and ratio $p_\mathrm{min}$ in $(0,1]$, keep $\ell_i\ge\ell_\mathrm{max}+\ln p_\mathrm{min}$ (natural log). With max 6 and ratio 0.1, threshold 3.6974. Zero disables the filter; one keeps maxima under the declared ties.
4. Widen max/threshold comparisons or use a near-equality reference fallback if low-precision rounding changes eligibility. Keep logit storage native where safe; full-vocab FP32 upcast on unified memory regressed up to 35× in a cited case.
5. GPU `top_k_first` (`FlashInfer #3461`, `#4442`): radix-select the cutoff from order-preserving keys, take strictly greater scores plus exact number of cutoff ties by deterministic order, then normalize survivors. Device per-row `k` works in captured graphs. Fixture speedup 2–4× for large vocabularies, not for every $k$ or batch.
6. CPU Highway single-instruction multiple-data (SIMD) heap: for `1<k<=1024`, initialize size-$k$ min-heap under reference `(score,tie_key)` ordering; root is the weakest retained candidate. Test four SIMD vectors at once against the current root; if none can beat it, skip the block.
7. If equal scores could replace the heap root, check tie eligibility in the vector predicate or scalar fallback. Only strict `Gt` is sufficient iff equal later candidates never replace (e.g. increasing ID scan, lower ID wins). Mask inactive lanes in ragged tails; match reference NaN and signed-negative-zero policies (including returned score bits where required).
8. Special-case $k=1$ with a direct argmax; handle all-masked rows and infinities without `exp(-inf-(-inf))`. Reuse buffers. LiteRT-LM `4dcc05f8`: top-40 at 256K vocab 0.177→0.037 ms (4.8×), top-256 0.252→0.119 ms (2.1×); over 99.9% of values pruned on favorable rows, not a worst-case guarantee.
9. MLX `f79dba7`: linear `min_p`; use partial selection (`argpartition`) where exact ties can be resolved. If sorting is required for top-p, scatter the reordered mask back in linear time rather than sorting the inverse permutation (`71e8e57`).
10. uzu `RadixTopKSmall`: order-preserving 16-bit keys, two 8-bit radix passes, 8 bank replicas for skewed histogram writes, explicit exact cutoff tie counts. For output needing sorted order, sort only the small winners, not all vocabulary rows.

## 8. Sorting-free Gumbel rejection (uzu `UnifiedSampling`)

- Let $U_i$ be a dimensionless uniform random value strictly in $(0,1)$ for token $i$. Use counter-based Philox keyed by request seed, committed position counter, and token ID, then noise $G_i=-\ln(-\ln U_i)$ (unitless). Never reuse the same counter for different independent draws.
- **First streaming pass:** apply grammar and temperature/penalties in declared order; reduce maximum plus stable normalization statistics and the argmax of processed logit + $G_i$. If no truncation is active, emit that candidate right away (greedy bypasses noise).
- **Test and narrow:** over **the same** processed logits and Philox values, accumulate count and mass ahead of the candidate in the reference order; also reduce the best noisy candidate among rows ranked ahead. Check top-k rank, top-p mass ahead (use the declared denominator), and `min_p` cutoff together when their support is a common score prefix.
- **Why rejection works:** If the candidate is excluded, the eligible set stays within the higher-ranked subset. Keeping the same random field means the argmax over that eligible set is unchanged by pruning other rejected candidates. This samples the truncated categorical law; it does not promise the same seeded ID as inverse cumulative sampling.
- **Top-p denominator example:** sorted probabilities `[0.50,0.25,0.20,0.05]`, top-k=2, top-p=0.6. A top-p rule applied after normalizing top-k uses leading mass `0.50/0.75≈0.667`, retaining one token; applying top-p on full mass would retain two. Compute the required prefix statistics or fall back.
- **Ties and cap:** Strict `logit > candidate` alone excludes ties; use a total order or implement the reference's shared cutoff rule. If constraints don't make a monotone prefix, use exact support selection instead. After a bounded iteration count (uzu receipt cap 64), fall back exactly using the same noise/support; do not silently emit the last rejected candidate.
- **Fixture:** `unified_sampling.metal` uses one threadgroup (up to 1,024 threads in the described path), zero sort and 0 bytes of **global scratch**; measured ~1–1.2 streaming passes in favorable distributions. Tight masks/flat logits can cost more; count the fallback, not only the best case.
- For speculative coupling, using token-keyed Philox noise can preserve draft/target agreement across candidate rearrangements (Strata `CoupledDraft`) if the verifier implements the proper marginal target law. Candidate-position RNG and acceptance math are different issues.

## 9. Pinned grammar masks: shape, leases, and boundaries

1. Allocate aligned `uint32 mask[R][ceil(V/32)]`, with $R$ active/speculative rows and $V$ vocab tokens, in pinned Unified Virtual Addressing (UVA) mapped (`cudaHostAllocMapped`) or shared Metal (`MTLStorageModeShared`) storage. Choose `1 = allowed` and zero all padding bits above vocab.
2. One row for a 131,072-token vocab is 4,096 words or 16 KiB, not 512 KiB of FP32 mask values. Build per-request rows in a CPU thread pool where appropriate, reuse preallocated bitsets, and tag with request/round generation.
3. Host owns a write lease until fill completes and memory is visible under backend coherency rules. Kernel owns a read lease from publish through completion; no CPU rewrite until all sampling/verification reads and any graph replay leases drain.
4. In the sampler, read each mapped word once and test bits for its tokens. Count trailing zeros (`ctz` / `__ctz`) to iterate set bits where sparse; do not repeatedly stream host words over the link. vLLM `#71717` saved 80–300 µs/step in the cited fixture; measure mapped reads vs staged upload on the real fabric.
5. Queue model forward while the grammar worker fills rows if dependencies permit; run the late sampler only after grammar publication (uzu). Unavailable next-token-dependent grammar may block *sampling*, not the whole next forward; do not consume a previous row accidentally.
6. Euler-tour/depth-first grammar pruning: on rejected speculative node, skip the contiguous subtree via `dead_until = node.trie_end + 1`; rollback the parser when climbing. Mark dead rows inactive in the sampler and don't confuse dead-row placeholder bits with valid vocabulary.
7. Deterministic grammar jump-forward can graft known token sequences into the verify batch (`TRT-Edge 471d34d6`). Verify tokenizer boundaries, parser transitions and stop rules; forced rows still need correct KV updates.
8. `OverlayTokenLogitMask` can save one allowed marker logit, apply the base in-place mask and restore that scalar. Extra work and storage are constant, not the cost of the base mask. A forced marker still needs an explicit single-token policy.

## 10. Install gates and negative controls

- Gate numerical classes (NaN, infinities, signed zero, subnormal), tail shapes and deterministic total order; compare byte-for-byte to a predecessor when the port claims equivalent arithmetic and schedules.
- Test equal cutoff scores split across tensor-parallel ranks, exact bitplane bounds equal to the incumbent, and a deliberately omitted true winner in the approximate shortlist. Include logits close enough to expose rounding hazards.
- Exercise no allowed grammar tokens, sparse/dense grammar, malformed row IDs, concurrent host writes, parser rollback and EOS. Test `top_p` denominator variants, `min_p` at zero/one, zero/large temperature, repeated seed and batch reordering.
- Compare masks, log probabilities and categorical distribution with a 64-bit floating-point reference; use prespecified statistical confidence and enough draws, especially for rare support. A divergence threshold such as Kullback–Leibler below 0.001 is only meaningful with stated bins, sample size and support treatment.
- Force zero/partial/full accepts, branch and reuse slots; compare committed token digest, position, page/sidecar state and random counters to serial execution. Add a negative control removing the write-after-read fence; race tests should catch it.
- Flip each readout consumer on and off: prompt log probabilities, final-layer draft taps, intermediate taps, final one-token prefill, mixed-length batching. Reject a speedup that changes required outputs, state snapshots, or terminal draw.
- Record traces of no lookahead, correct lookahead, deliberately injected host scalar sync and captured-device metadata. Check transfer bytes, pointer lifetimes, graph break count, p50/p95 TTFT/inter-token latency, and committed tokens/s.
- Track platform, driver, dtype, context, batch, seed, mask density, accepted tokens, fallback rate and peak memory in the benchmark receipt. Don't hide low-acceptance, fat-verify-tree or small-secondary-GPU regressions in a mean.

## 11. Wiring sketch: event graph, speculative commit and cancellation

This is pseudocode for eager execution with one lookahead. Native and lazy paths can keep the same event/lease contract without a placeholder gather.

```text
reserve(ticket):
    own := output_pool.acquire_free_slot()
    ticket.scope := (own.index, own.generation, request_epoch)
    ticket.fixed_buffers := graph_layout.bind(own)
schedule(next, prior):
    reserve(next)
    stage_request_edits(next.h2d_buffer)           # old CPU-known edits only
    schedule_stream.wait(prior.device_commit_event)
    mutate_shared_tables_only_after_last_reader()
    resolve_future_ids_into_valid_inputs(next, prior)
    next.inputs_ready := schedule_stream.record_event()
    forward_stream.wait(next.inputs_ready)
    next.device_commit_event := replay_and_commit_on_gpu(next)
    lease(next.inputs, until=next.device_commit_event)
replay_and_commit_on_gpu(ticket):
    candidate := draft_graph(ticket.fixed_buffers)
    accepted := verify_graph(candidate, ticket.fixed_buffers)
    fixup_in_extend_graph(accepted, ticket.scope)
    store_futuremap(accepted.final_input_id, accepted.sequence_len, ticket.scope)
    return record_device_event()                  # no CPU collection here
consume(prior, next):
    copy_stream.wait(prior.device_commit_event)
    copy_ready := copy_stream.copy_small(prior.ids, prior.requested_scores)
    schedule(next, prior) if lookahead_allowed else mark_no_lookahead()
    outputs := wait_and_read(copy_ready)           # host-only island begins here
    if outputs.epoch == request_epoch: emit_committed(outputs)
    if outputs.eos: invalidate_future_publication(next)
    finish_host_reads_and_release(prior)
```

- In production, any lookahead capable of running beyond a device-detectable EOS should predicate off invalid work; otherwise keep state provisional through host-only stop semantics. Do not modify the terminal snapshot.
- Example: if four draft rows verify, exactly two match, and the verifier commits a third corrective token, the commit ledger adds **three** tokens, not four or two. The next input ID is the verifier's last committed result and cursor movement must match which rows were actually written; never tag a pending input as materialized KV.
- Separate the counters for generated proposals, target verified rows, committed tokens, cache materialized length and emitted output. They differ especially after rejection, EOS and cancellation.
- Explicitly force `recapture(plan)` mid-stress while slots are busy; the old graph's lifetimes survive until its last event even if the new epoch is already visible to the scheduler.

## 12. Reference policies and useful fault injections

| Input class | Compare with serial/reference | Fault to plant |
|---|---|---|
| Zero accepted drafts, or all accepted with bonus | KV cursor vs emitted length; recurrence and random counters | Incorrectly use requested window width as commit length |
| Scores `[-0.0,+0.0,NaN]` across ranks | Canonical NaN handling, chosen token ID, returned score bits | Radix key orders signed zeros differently from scalar comparator |
| k-th score tied across three vector lanes | Retain identifiers in the reference total order | Skip equal threshold block despite a preferred tie ID |
| Grammar allows only final tail bit | Exact token and completion event after mask publication | Set a padding bit or accidentally reuse previous row index |
| All candidates invalid by grammar | Explicit typed error or documented backoff | Softmax empty row and select the first NaN |
| Upper bound equals exact seed score | Verify tie winner remains or pruning is proven safe | Compare `upper <= best` unconditionally |
| Flat logits with very small nucleus | Real support mass and fallback rate | Accept a rejected candidate at iteration cap |
| Two simultaneous top-k workers | Deterministic output under reordered batch composition | Seed by batch row instead of request |
| Unread final-layer path after turning MTP on | Last-layer features needed by draft in every consumed row | Reuse an outdated graph without that tap |
| Two dense prefill batches | First result emission before second heavy launch if no benefit | Always look ahead, including `EXTEND` |

- For reproducibility with a seeded reference, use a per-request transactional random generator. Commit only draws defined by accepted positions; repeat identical requests at different batch placements and compare token IDs when the algorithm promises that identity.
- For distribution-only compatibility, compare support first, then categorical frequencies with sufficient counts and confidence intervals. Check rare grammar/nucleus tokens separately; combined statistics can hide a missing tail.
- Sweep hot head bandwidth while varying hidden width and vocabulary size, mask density, and score ties. A fast approximate draft can be worse end-to-end if commitment rate falls or each shortlisted row costs a remote gather.
- Compare sampled IDs/states as well as dispatch timing with host run-ahead disabled. Bugs that disappear under forced synchronization point first to lifetimes or missing events, not floating-point tolerances.
- Keep independent fallbacks for dynamic host dependencies, invalid bounds, mask failure, and slow speculate lanes. Tune on p95 (95th percentile) latency and committed tokens/s, not only mean kernel time.
