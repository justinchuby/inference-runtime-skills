---
name: multimodal-vision-audio-and-ple-disaggregation
description: Place dense media encoders, preserve multimodal positions and cache identity, and stream cold embedding rows with fence-safe leases.
surprise_score: 7.9
surprise_tier: 3
effectiveness_score: 8.2
effectiveness_tier: 3
---

# Vision, audio and per-layer embedding disaggregation

## When to Use
### Mental Model (First Principles)

A vision transformer (ViT) turns image patches into model input vectors, and an audio encoder does a similar job for frames of sound. Even at batch size one, hundreds of patches or frames can reuse the same weights, so prefill (processing the prompt) can be limited by math throughput. Per-layer embeddings (PLE) instead look up scattered rows in large tables; a 5 GB table with 1 KiB rows might need only a few kilobytes for one decode step, which produces the next token. Holding a 1.3 GB idle encoder in device memory can displace the very rows or attention cache that decoding needs. Look for busy matrix units during encode, storage queue waits during lookups, or long host-submission gaps when media threads compete with decode.

Read the [media and PLE engineering playbook](references/vision-audio-tts-and-ple-playbook.md).
For [generated audio and images](references/generative-output-heads.md), keep ODE steps in FP32, measure guidance batching, and preserve vocoder state across output chunks.
Use the bundled `scripts/multimodal_and_ple_advisor.py` with measured device and workload inputs to estimate candidates, not to choose untested defaults.
Start with one cold media request and one exact repeat: the first exposes placement and the second exposes avoidable re-encoding.
Then run both alongside text-only decode to check whether the media path steals capacity or delays submissions.

## Quantitative Crossovers & Equations

Arithmetic intensity `I=F/B` counts floating-point operations `F` per byte `B` transferred at the limiting memory level.
Example: 729 billion operations over 1 GB yields 729 operations/byte. On a device whose compute-to-bandwidth ratio is 100 operations/byte, the roofline predicts math is limiting if the tilt holds in measurement.
For placement compare `T_start + max(F/P,B/W) + T_copy + T_sync` in seconds, where `P` is sustained operations/s and `W` is sustained bytes/s.
Example: compute estimates 8 ms versus 5 ms, but the second path pays 4 ms of copies and fences; take the 8 ms path unless measured overlap changes the critical path.

For repeated token-ID lookups, read only `U*row_bytes` before storage alignment, where `U` is the number of unique requested row identities.
Example: 64 requested rows with 16 unique identities and 1 KiB rows need 16 KiB logical bytes instead of 64 KiB.
For overlapped prompt reads, next chunk size `N_next <= floor(g*t_gpu/t_io)`, where `g` is the current chunk token count and each `t` is seconds/token.
Example: 256 tokens at 125 microseconds GPU work each can hide about 581 tokens at 55 microseconds input/output (I/O) each; the tested `11/5` ramp chooses 563.

## Step-by-Step Optimization Recipe

### Naive (Slow/Broken) vs. Optimized (Fast/Exact)

```text
# Naive: share one worker pool, hash only placeholder IDs, wire all tables.
features = cache[text_placeholder] or blocking_encode(media)
tokens = decode_with_full_resident_tables(features)

# Optimized: isolate work, retain positions, transfer ownership with fences.
key = framed_hash(parent_hash, tokens, media_sha256, mrope_grid, lora_uid, tenant_salt)
with lease_encoder_until_last_fence(key) as encoder:
    features = feature_cache.lookup_or_encode(key, encoder, media_pool)
positions = original_3d_positions(features)
retained = choose_diverse_tokens_before_engine(features, positions)
submit_decoder_after_feature_fence(retained, unique_ple_rows_ready)
submit_talker_after_decoder_event_on_deadline_stream()
```

Use three-dimensional multimodal rotary position embeddings (3D-mRoPE) with original time, row and column coordinates after external DART visual pruning; do not renumber the kept patches.
Scope feature and prefix caches to tenant, media identity, preprocessing and position policy. Low-rank adaptation (LoRA) identity is immutable, not a recycled adapter slot index.
Keep a disjoint, sleeping host media pool off accelerator-submit cores. Queue downstream CUDA work with deadline-appropriate priority; priority alone does not preempt a long running block.
Lease ViT memory only during active jobs; lend idle capacity to low-priority expert pages and reclaim only after last-use fences, including across shape classes.
Stream large PLE/Engram tables through a pinned, bounded staging ring and second-chance CLOCK cache; preserve duplicates in original request order.
Run text-to-speech (TTS) multi-codebook prediction as a staged consumer of decoder state; codebooks are discrete sound symbol sets.

## Cross-Engine Evidence

- llama.cpp #29423 made irregular head dimensions eligible for 64-by-64 tiled attention: 12.4–27.9x operator, 2.86–8.28x projector on the tested CPU.
- NVIDIA TensorRT-Edge-LLM `2add2e29` reported DART prefill 1.32x at 25% pruning and 1.95x at 50%; neither is evidence of quality parity without the task gate.
- Apple Neural Engine (ANE) placement differs by device: about 8x on an iPhone receipt; on tested Mac workloads matrix acceleration in Metal wins except particular intervals such as `[75,1205)` patches or useful overlap.
- TensorFold #1462 measured +38.7% decode and 3.2x cold time-to-first-token for its batched PLE read path.
- llama.cpp #32815 measured 2.23–4.52x for the fast Fourier transform (FFT) stage, not for the end-to-end audio model.

## Anti-Patterns & Reverted Traps

- Do not replace exact media identity with the token count or a raw placeholder.
- Do not delete position gaps after pruning or reuse a cache across differing pruning policies.
- Do not force a zero-copy claim if the devices require different layouts or a conversion.
- Do not keep whole idle tables resident or evict an in-flight buffer to satisfy a timeout.
- Do not use reduced-precision image-to-column convolution lowering where optical character recognition (OCR) regresses.

## Verification Contract

Apply G14 in the [five-gate skill](../../../skills/common/five-gate-verification-and-negative-results/SKILL.md): isolate media, adapters and tenants; compare position tensors and task quality; stress leases under churn.
Measure cold and reused time to first token (TTFT), time to first audio (TTFA), decode latency and cache hit rates separately.
Test mixed image sizes, video timestamps, audio frame tails, duplicate/out-of-range row IDs, short reads and in-flight eviction.
Run the advisor's `--help` and `--self-test` before using its planning outputs.
