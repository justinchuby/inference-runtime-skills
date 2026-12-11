# Vision, audio, text-to-speech and PLE engine playbook

This playbook assumes the engine owns its media buffers, attention positions, cache identity, and execution queues.
The portable unit of optimization is a stage contract with a tensor layout, readiness event, consumer ownership and measurable cost.
Compare media-encoder latency, language prefill, per-layer embedding lookups, and first audio separately.
Numbers are local to the cited workloads unless explicitly labeled an estimate or starting point.

## 1. Anatomy and roofline of media stages

Text goes through tokenizer, embeddings, language model, then optional codebook talker and vocoder.
An image is decoded, resized and normalized, patchified, encoded by a vision transformer (ViT), and projected to language hidden width.
Video adds a temporal patch lane. Audio is framed, transformed, mapped to mel bins, encoded and projected on its own shape.
Even batch size one (`BS=1`) can contain 729–5,184 patch rows. Weight reuse differs from a one-row language decode.
Per-layer embeddings (PLE) and Engram-style tables are large row stores addressed by token or n-gram identity, not dense encoder work.

Compute intensity `I=F/B` counts operations `F` per byte moved `B`. Estimate weights, activations and actual memory traffic separately.
The 729–5,184 FLOP/B envelope is an illustrative **weight-only** reuse bound for a dense FP16/BF16 projection at those row counts, not measured system-wide intensity.
Example: `M=729, K=N=1024` costs `2*M*K*N` operations (~1.53 GFLOP); weight bytes are ~2.10 MB, so `I=729`. Activation bytes or intermediate writes lower the real intensity.
For an encoder block, compare `2*Npatch^2*d`-scale attention work with dense projection costs; window sizes shrink the actual attention domain.
The useful stage estimate is `startup + max(F/P, B/W) + transfer + fence`, with sustainable compute `P` and bandwidth `W`.
Separate resident model load, initial program compilation, hot execution and cold cache/routing in timings.

| Placement | Use when | Gate |
|---|---|---|
| CPU AMX-BF16 | Equivalent bfloat16 tiles are available and host workers are not stealing accelerator submission | OS tile permission, release, NUMA residency and actual codec coverage |
| GPU / Metal NAX | Dense execution fits and features are consumed without an expensive intermediate copy | Matrix eligibility incl. odd heads, retained shapes and concurrent pressure |
| Apple Neural Engine (ANE) / other neural accelerator | Whole static encoder/delegate accepted; conversion, fencing and memory fit | End-to-end timing and output error through the projector |

The x86 study modeled 15x AMX-BF16 versus AVX2 FP32, 3.75x versus AVX512-BF16 at assumed rates; it is not a general measured application win.
An engine may have AMX support in a decoder quantization path but not for BF16/F16 vision projector weights.
One iPhone A-series ANE ViT result reported ~8x. A measured Mac window `[75,1205)` patches or useful turn-over-turn overlap can justify ANE; otherwise one Metal device is often faster.
For overlap, ensure simultaneous ANE weights and Metal working set fit measured memory; 70% of shared RAM is a starting risk bound, not a guarantee.
Do not split one narrow decode matrix across ANE and GPU: host surface synchronization and BF16/FP16 (brain/IEEE half float) drift can overwhelm any compute gain.

## 2. Patchify, attention and projector shapes

Pack temporal patch `[t, patch_h, patch_w, channels]` into the matrix panel while normalizing/casting pixels.
With non-overlapping patches, image-to-column (`im2col`) lowering is a permutation; it's not inherently quadratic or a large throughput loss.
Use direct `conv3d` packing when it removes a staging tensor; measure and retain FP32 `im2col` for audited OCR (optical character recognition) paths such as llama.cpp #26727.
For a temporal patch with 1,176 BF16 inputs, zero pad to 1,184 for a 32-element kernel step; for 64-element INT8 tiles use 1,216 when that kernel owns the panel.
Padding changes the physical leading dimension, not the mathematical channel count. Zero padded weights and activations.
Allow the vector/matrix backend to handle an explicit legal K-tail without dispatching the entire layer to a slow scalar fallback.
llama.cpp #29806 measured 2.18–2.42x BF16 GEMM and 1.14–1.29x CPU projector on formerly rejected K lengths 4303/4304/4305.

For irregular head dimensions such as 40 and 72, tile query and key rows independently of whether channel width divides a vector.
Use 64x64 online-softmax tiles with a verified partial leading dimension and a vectorized `simd_gemm` K-tail.
llama.cpp #29423 Ryzen 9950X, 16 threads, reported 12.4–27.9x attention operator and 2.86–8.28x projector over a row-kernel fallback.
Not a gain claim for aligned head shapes already eligible for tiled attention.
Qwen-class temporal encoders often mix full attention and windows; size the tile on actual mask regions rather than maximum image dimensions.

## 3. DART pruning outside a static engine

DART selects diverse visual tokens based on feature similarity before language prefill, leaving the monolithic text engine unaware of selection mechanics.
In the Edge-LLM variant, rank pivot rows by the sum of absolute feature values (L1 norm), then greedily retain dissimilar rows by lowest cosine to existing pivots. Use deterministic ties and preserve required anchor/structural tokens.
Keep original token order after selection. Gather hidden vectors, coordinate triples and splice metadata through the same retained-index list.
Three-dimensional multimodal rotary position embedding (3D-mRoPE) encodes temporal (`t`), height (`h`) and width (`w`) position sections.
For row-major patches, original coordinate can be recovered as `(time, row, col)` before pruning; index from the source grid, not the new dense sequence index.
For original grid `[(0,0,0),(0,0,1),(0,1,0),(0,1,1)]`, retaining positions 0 and 3 must give `[(0,0,0),(0,1,1)]`, not dense positions 0 and 1.
Hoist sin/cos tables per original grid, rotary segments, model scaling and dtype. Align gather with the model's rotate-half or interleaved conventions.
Adjust subsequent text offsets as the model defines them; do not extend generic text positions through video coordinates by guesswork.

```text
full_features, original_grid = encode_and_assign_positions(media)
retained = sorted(select_pivots_and_diverse_rows(full_features, policy))
assert all(required_anchor in retained for required_anchor in anchors)
payload = gather(full_features, retained)
positions = gather(original_grid, retained)
publish(payload, positions, retained, layout_version, policy_version)
```

TensorRT-Edge-LLM `2add2e29`/`e649dadc` reports 1.32x prefill at 25% pruning and 1.95x at 50% on Thor.
Estimates for a changed mix should use `T_prune + T_nonvisual + (1-r)*T_linear_visual + (1-r)^2*T_visual_attention` as a model only, with removed fraction `r`.
Attention interacting with retained text has cross-terms; a window/mixed architecture changes scaling. Validate actual model quality and timeline.
Adversarial fixtures: dense text in images, long video gaps, repeated frames, multilingual OCR and multiple images with identical patch counts.

## 4. Media caches with chain isolation

Prefix block key inputs are `(parent_hash, tokens, media_sha256, mrope_grid, lora_uid, tenant_salt)` plus model/version, preprocessing, format and pruning semantics where relevant.
Use a typed, length-framed encoding with a purpose/version tag; concatenating fields without framing is ambiguous.
`media_sha256` names the SHA-256 digest of the bytes or canonical representation the corresponding encoder version actually consumes.
`mrope_grid` identifies positional-grid layout and selection mask if pruning is enabled.
`lora_uid` is immutable low-rank adapter identity and activation version, not a reusable integer slot.
`tenant_salt` is security-domain-specific; epoch the namespace on weight reload or incompatible quantization changes.

```text
prefix_block = hash(frame("mm-prefix-v1", parent_hash, token_ids,
                          media_sha256, original_grid, selection_id,
                          lora_uid, tenant_salt, model_epoch))
feature = hash(frame("vision-feature-v1", media_sha256, frame_sampling,
                     preprocessing_version, encoder_weights, format, tenant_salt))
```

An immutable feature can be reused independently of current text when its semantics and sharing policy match; a language prefix cannot ignore position or adapter.
Never use image placeholders, patch counts or embeddings' addresses as identity. Keep both lookup and insertion/coalescing in the same scope.
If an implementation uses synthetic negative media token IDs from a truncated digest, retain the full digest namespace or validate full identity before reuse.
Feature availability requires both its content identity and a ready fence. Sharing a partially written cached buffer is invalid even with a correct hash.
In measured media reuse, vision feature cache hit throughput rose roughly 48 to 825 tokens/s in one receipt and audio TTFA improved 10.4x in another; validate metric definitions rather than treating receipts as interchangeable.
TensorRT-Edge-LLM `mediaArtifactCache` stores media artifacts separately from mutable text state; retain validated ownership and dispatch metadata.

## 5. Lease and queue placement

Use an explicit `(buffer, owner, shape_class, generation, pinned_count, last_use_fence)` record for accelerator memory.
Load lazily on the first media request; share the executor across all images of its shape. Post-encode reclaim is legal only when all outstanding accelerator readers have completed.
An idle threshold of 120 s can free about 1.3 GB of resident ViT state in the studied case; use a byte/idle policy with bounded reload delay.
Allow low-value expert tail pages to borrow idle capacity, then reclaim only unpinned expert leases, even across a different encoder shape class (`c9ff5eb` provenance).
Require the new binding to increment generation and publish ready state after refill. Never mutate the memory before all older events retire.

```text
on_encode_request(shape, deadline):
    select_or_acquire_lease(shape)
    if insufficient_ready_capacity:
        reclaim_unpinned_lru_only_after_last_use()
    if still_insufficient:
        queue_with_deadline_or_use_qualified_fallback()
    stage_inputs_and_publish_ready_event()
    transfer_lease_to_consumers_until_final_fence()
```

Place image/audio host preprocessing on a bounded, disjoint, passive-wait pool (`poll=0` behavior), avoiding work stealing from driver submit threads or expert barrier teams.
Strata measured a threading/pinning collision from 10.1 s to as much as 193 s; the problem was scheduling, not slower pixels.
CUDA stream priority shapes pending work selection; it does not instantly preempt an already running block. Bound individual media launch windows when decode tails matter.
Use persistent buffers by encoder signature and explicit importer-compatible handles; check memory type, strides, visibility and events before calling a handoff zero-copy.
LiteRT-LM `d2dfe3aafd` loads encoders lazily and can release before language prefill; `d78488c4f2` reuses I/O buffers.
For conversation channel cleanup, release visible completion on time but chain the next request behind exact KV rewind/replay; never publish stale state to the next turn.

## 6. Audio frontend, chunked attention and multi-codebook TTS

Window samples with the prescribed overlap, compute fast Fourier transform (FFT) bins, project to mel bands, normalize and emit frames.
PFFFT is a SIMD (single instruction, multiple data) transform; cache plan/twiddle tables across streaming calls rather than initializing for every chunk.
For FFT length `N = odd_base * 2^k`, run a batched small base transform on strided sequences, store in bit-reversed block order, then double contiguous radix-2 stages.
Example: `N=400` uses 25-point base and four doubling stages. Preserve sample boundaries, twiddle arithmetic and inverse scaling.
llama.cpp #32815 reports 2.23–4.52x FFT stage, including 400 real FFT 20.15 to 5.27 us and 2,208 inverse FFT 322.21 to 71.30 us.
LiteRT-LM Highway vector normalization measured around 3.0–3.7x on its pixel path; treat mel SIMD separately if no isolated mel result is available.
Batch audio channels/frames across vector lanes, retain padded tails and silence behavior, and use reusable high-water buffers (e.g. two windows) guarded by actual length.
Gemma 4 single cooperative thread array (CTA, a GPU thread block) audio FlashAttention fuses query/key scores, Transformer-XL relative-position scores, capped logits, local causal mask, FP32 softmax and value products, one `(batch,head,chunk)` group.
The audited shape uses 12 query frames, 12 left-lookback frames, 24 key positions, 13 relative-position entries, and head width 128; validate the actual model mask before reuse.
Test chunk boundaries with one frame, `chunk-1`, `chunk`, `chunk+1`, silence, high-amplitude and masked prefixes. More parallel chunks can change the causal lookback mask.

A TTS (text-to-speech) `CodePredictor` predicts multiple acoustic codebook IDs per frame from text decoder hidden states.
Run a draft of several codebook positions and verify dependency order; don't turn codes from a rejected frame into audio.
Export small per-head `head_<i>` INT8 signatures where the model supports a split; share weights or hidden states only with a documented ABI.
LiteRT-LM `c31744fe85` splits 15 conditional codebook heads (29% of draft weights), avoiding execution of the other 14 at each step: 190 to 71 ms/frame, 415 MB less peak resident memory, with 2.7–3x reported for that implementation.
Treat 4x as a separate target for configured code predictor paths, not a verified end-to-end result for that receipt.
Use an event after accepted codes to release talker/vocoder work, not an unconditional host round trip.
Measure time to first audio (TTFA), real-time factor (compute seconds / output audio seconds), and gaps between playable frames. Tails matter more than average peaks.

## 7. PLE and Engram: bounded random gather pipeline

PLE looks up a row for each token at one or more layers; an Engram-style table can use a stable n-gram key.
For 35 layers x 256 channels x two bytes, one logical token row is 17,920 B. In a 4 KiB aligned layout it spans about five pages, more when unaligned.
Read demand is driven by unique `(table, version, row_id)` rather than requests. Build a reverse index before coalescing storage so duplicates are scattered to their original outputs.
If 64 requested IDs have 16 unique identities and 17,920 B rows, logical traffic falls from 1.09 MiB to 0.273 MiB before alignment or cache hits.
Prefer resident host RAM when the table fits the safe budget and transfer pressure allows it; otherwise use aligned asynchronous direct reads.
Darwin `F_NOCACHE` and Linux `O_DIRECT` have different alignment and page-cache semantics. Use bounded `pread` workers or `io_uring` respectively; probe actual device/filesystem support.
Avoid serialized cold file mapping faults. A 4 KiB 80-us read at queue depth one is near 51 MB/s even if the drive can do gigabytes/s in parallel.
Bound live host staging, e.g. 64 MiB shared across active requests, including alignment and buffers waiting for DMA (direct memory access) fences.
When using a 2 MiB staging span, at most 32 spans fit 64 MiB before allocator overhead. Coalesce only spans whose extra bytes beat additional I/O.

```text
ranked = dedupe_rows(request_rows_with_generation)
misses = []
for id in ranked:
    if resident_slot(id):
        pin_and_mark_recent(id)
    else:
        misses.append(id)
for span in bounded_aligned_spans(misses):
    stage_async_read(span)
    check_short_reads_and_copy_to_free_or_clock_slot()
publish_slots_after_device_fence()
scatter_rows_using_reverse_map()
```

CLOCK uses a circular cursor, recent-use bit and pin count. Scan over unpinned slots, clear recent bits on first pass, choose the next cold one, bump generation and publish only after ready.
All slots pinned is backpressure, not authorization to overwrite. Handle cancellation by retiring leases once all readers and transfers have completed.
TensorFold #1462 reports +38.7% decode and 3.2x cold TTFT for batched SSD PLE in its configuration.
Read next-layer or next-step rows at sampling time if token/order makes them known; speculative prefetch can issue bounded candidates and cancel unneeded work without evicting current demand.
Where a CPU lookup permits, use NEON (Arm fixed-width SIMD) windows `[max(0,t-W+1)..t]`; no need to process dormant positions outside the model window `W`.
For direct depthwise PLE Conv2D (llama.cpp #34164), each channel touches only its own sliding spatial footprint. Use width-first coalesced loads and explicit boundary padding, avoiding full lowered matrices.
#34164 reported CUDA/Vulkan timings, not an isolated x86 speedup.

### Geo-ramp for prompt lookup overlap

Start with 256 prompt tokens. If next-chunk I/O cost per token is `t_io` and current GPU work is `t_gpu`, grow by at most `min(11/5, t_gpu/t_io)`.
Use integer truncation after each step: at the full factor the sizes are 256, 563, 1,238, 2,723; some source listings show the closed-form rounded ~1,239, ~2,725 sequence.
These are **tokens**, not disk bytes. Cap by batch shape, available remaining tokens and staging memory.
At 125 us compute and 55 us I/O, step one hides up to 581 next rows; 563 is conservative before startup overhead.
When disk loses overlap, reduce/tune chunk size and measure the stage drain rather than blindly growing a backlog.

## 8. Qualification checklist

### Plan an overlapped dispatch

| Stage | Inputs that must be ready | Outputs and ownership |
|---|---|---|
| Host preprocess | Immutable media plus versioned policy | Packed tensor lease; source until import completes |
| ViT/audio | Packed tensor + encoder generation | Feature tensor + original position grid + readiness fence |
| Language prefill | Feature and PLE events, model/prefix epochs | Decoder state and token-position map; retains imported feature lease only while used |
| Decoder | Active KV, committed state and next PLE rows | Accepted text and talker conditioning state |
| Talker/vocoder | Conditioning tensor and accepted frame codes | Audio frame with playback timestamp |

Priority order should come from deadlines, not a global fixed stage ranking. For low-latency audio, an expiring talker frame can outrank background ViT.
If CUDA exposes only two distinct priorities, share a high-priority decoder/talker stream class and schedule admissions on the host by deadlines.
Record `ready_time`, `submit_time`, `device_begin` and `device_end` per stage to separate CPU contention, stream wait and math.
Use legal ownership handoffs rather than holding a process mutex across device waits; do not unlock an untracked raw pointer into the next stage.
When visual pruning changes batch materialization, cancel speculative lookups for pruned tokens only if their dependencies cannot be used by other requests.

### Experiments for deciding residency

1. Measure encoder cache hits for genuine repeated media and misses for identical placeholder text with different bytes.
2. Sweep idle expiry below and above 120 s against model-specific interarrival distributions; record reclaimed bytes and reload TTFT.
3. Try no borrowing, bounded expert borrowing and load-disabled borrowing; stress a high-shape encoder after many smaller ones.
4. Compare RAM order, sorted batched SSD misses and CLOCK hit ratios with fixed tables and request trace.
5. Vary simultaneous audio deadlines and PLE staging queue depth, keeping host threads off GPU-submit CPUs.

Capture head dimension, patch rows, stream priority range, `F_NOCACHE`/`O_DIRECT` alignment, bytes per window, and cap enforcement by phase.
Re-run under replayed stalls: if device or disk copy fails, free or quarantine the lease and surface the error rather than emitting zeros.

### Final go/no-go

Treat zero-copy as a placement property verified by a trace or allocator hook, not inferred from a shared pointer.
Fail correctness on stale generation, mismatched media or reordered codebooks regardless of throughput.
Fail performance if moving the encoder saves vision time but makes combined prefill or downstream audio late under the required load.

- G14 hash isolation across media, prune policy, positional grid, immutable adapter/version and tenant; establish planted same-placeholder collision failure.
- Verify canonical retained-coordinate tensors through prompt splice, video time indexing and later text offsets. Compare task fidelity under 0%, 25% and 50% pruning separately.
- Verify lease generation, last-use ordering, shape-class churn, idle expiry, borrowed expert fill and direct I/O error handling under combined stalls.
- Record logical vs resident bytes, peak host I/O, hit rates, allocations, reload cost, cold/warm TTFT/TTFA and concurrent TPOT.
- Freeze clocks or record thermal drift and use interleaved baseline/candidate measurements. Report media frontends, encoder, language and talker deltas separately.
- Use the bundled advisor to check assumptions numerically, not to assume all specified placements are supported.

### Advisor examples (from the skill directory)

```powershell
python .\scripts\multimodal_and_ple_advisor.py encoder-place --kind vision --rows 1024 --gflop 120 --traffic-gb 0.12 --device gpu,30,800,0.2 --device ane,40,400,2 --device amx,20,100,0 --prune-percent 25 --fixed-ms 4 --visual-linear-ms 4 --visual-attention-ms 8 --prune-cost-ms 0.3
python .\scripts\multimodal_and_ple_advisor.py ple-tier --os linux --table-mib 8192 --ram-budget-mib 2048 --slot-mib 32 --row-bytes 17920 --requested-rows 64 --unique-rows 24 --hits 8 --tokens 4096 --max-chunk 2048 --gpu-us 125 --io-us 55
python .\scripts\multimodal_and_ple_advisor.py omni-stream --vram-mib 8192 --base-mib 5000 --reserve-mib 500 --ple-slots-mib 192 --encoder-mib 1300 --expert-mib 1800 --pinned-expert-mib 1000 --encoder-budget-ms 50 --decode-budget-ms 14 --talker-budget-ms 8
```

Replace these illustrative inputs with measurements for the same shapes and concurrency. The plan does not open files, reserve memory or submit device work.
