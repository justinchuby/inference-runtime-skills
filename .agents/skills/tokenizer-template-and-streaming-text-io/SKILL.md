---
name: tokenizer-template-and-streaming-text-io
description: Match model-specific pre-tokenizer fingerprints, Python-exact Jinja templates, incomplete UTF-8 byte hold-back, and O(1) frontier stop/think/tool streaming parsers.
surprise_score: 8.6
surprise_tier: 4
effectiveness_score: 8.1
effectiveness_tier: 3
---

# Tokenizer, template and streaming text I/O

## When to Use
### Mental Model (First Principles)

A model sees integer token IDs, not text. Its tokenizer can split the same word differently depending on a leading space or a combining accent. A chat template converts messages and role boundaries to the prompt that the model was trained to see. Then the detokenizer assembles generated IDs into bytes: the three bytes `E2 82 AC` for a euro sign can arrive as three separate tokens. Printing after the first byte leaks a replacement character; printing part of a potential stop string leaks text that cannot be taken back.

Use this guide when token IDs diverge from a reference, multi-turn cache hits disappear, streamed and non-streamed output differ, or request-thread CPU time rises with reply length. Separate encode and template time from model prefill, and mark detokenize, stop detection and channel parsing separately on the output trace.

Read [tokenizer fingerprints and prompt boundaries](references/pretokenizer-fingerprints-and-special-tokens.md), [streaming detokenization, stops and tool syntax](references/frontier-streaming-detok-stop-and-tool-parsers.md), and [Jinja parity and prefix stability](references/jinja-template-parity-and-prefix-stability.md). The [text I/O probe](scripts/stream_text_io_selftest.py) exercises independent batch and incremental paths for a small fixture grammar.

## Quantitative Crossovers & Equations

For `N` one-byte deliveries, rescanning the entire reply visits `N(N+1)/2` bytes: 8,390,656 at `N=4096`, even when no stop matches. A fixed Aho-Corasick machine (trie with fallback links) visits each input byte once with a dense transition table, or amortized constant work per byte with sparse failure traversal. For sparse traversal, count input steps, failure steps and exported matches separately. A chunk of `b` bytes takes `O(b)`, not constant total time. Bound pattern count and total size; do not enumerate matches when only one stop winner is needed.

Hold back the longest unresolved delimiter prefix, at most `L-1` bytes after scanning when the longest delimiter has `L` bytes. UTF-8 separately holds at most three bytes of an unfinished four-byte scalar. SentencePiece context can require additional token lookback; bound it by the decoder contract, not the UTF-8 width. Template prefix reuse is limited by the longest common prefix of *encoded* inputs with equal positions and model inputs, even when rendered bytes have a prefix relationship.

## Step-by-Step Optimization Recipe

### Naive (Slow/Broken) vs. Optimized (Fast/Exact)

```text
# Naive: generic tokenizer; repeatedly decode and reparse mutable history.
ids = encode_with_llama3(flatten(messages))
send(parse(decode(all_ids))[already_sent:])

# Optimized: preserve token provenance and advance only new output.
ids = encode_typed_segments(render_exact(template, messages), model_tokenizer)
for verified_block in target_commits:
    proposal = scan_stop_boundary(verified_block, committed_text_state)
    commit_through_cut(proposal.token_boundary, proposal.state)
    publish_stable_channels(proposal.visible_bytes)
```

1. **Bind the five encode stages.** Pin the normalizer, pre-tokenizer regex, token model (byte-pair encoding, Unigram or WordPiece), post-processor (e.g. beginning-of-sequence token, BOS), and added/special-token policy. These are five contracts, not always literal execution order: added-piece splitting can precede normalization or operate over normalized spans. Bind fingerprints to the checkpoint; compare token IDs and piece boundaries, not decoded text alone.
2. **Preserve provenance and termination.** Only trusted template/control events may insert control IDs; literal user text may still use ordinary content added tokens. Assign BOS insertion to exactly one path, including raw prompts. Merge configured and tokenizer end IDs into the model's end-of-generation (`EOG`) set with explicit family exclusions; keep EOS (end of sequence), EOT (end of turn) and tool/role delimiters distinct.
3. **Render Python-compatible Jinja.** Pin serialization, whitespace and comparison behavior. If a family strips completed `<think>` history, render canonical history consistently, check byte prefixes on eligible turn pairs, then compare actual IDs and positions before reusing key/value (KV) attention cache. Treat Qwen3-Omni text and Talker slices as one offset contract.
4. **Hold back unresolved output.** Detokenize with per-sequence byte and SentencePiece state. Advance `scan_cursor` over new bytes, retain the unresolved suffix at `holdback_start`, and release only the stable span ending at `emit_upto`. Treat malformed terminal bytes separately from an ordinary split character. Parse reasoning and tool channels with the family lexer, retaining quote, escape and delimiter state.
5. **Cut accepted drafts before publication.** On target-verified paths, discover the first stop inside the block; fence or discard KV, recurrent, drafter and parser work past the accepted cut. A string stop can hide bytes inside its last token, so visible-byte count and committed-token count need distinct representation. Do not move stop detection onto the submission path unnecessarily; see [async pipeline and sampling](../../../skills/common/zero-bubble-async-pipeline-and-sampling/SKILL.md).
6. **Treat completion seams as tokenization.** For token healing, back up to a bounded vocabulary-trie seam and constrain replacement bytes to reconstruct the backed-up prefix exactly. For fill-in-the-middle (`FIM`), select trained prefix-suffix-middle (`PSM`) or suffix-prefix-middle (`SPM`) sentinel layout from the model contract, not from cache convenience.

## Cross-Engine Evidence

| Runtime | Evidence and scope |
|---|---|
| llama.cpp | Snapshot of `convert_hf_to_gguf_update.py`: 108 `chkhsh` fingerprints map to 69 `LLAMA_VOCAB_PRE_TYPE_*` variants. `e197cef45` fixes Pixtral's Tekken route; `d8d92973c` restores `\p{M}` combining-mark handling; `1be97831e` addresses a `std::regex` backtracking crash. Optimizing that regex is not a general linear-time guarantee. |
| llama.cpp and mlx-lm | `5e6229a84` fixes double BOS, `400ac8e19` corrects Gemma 4 BOS metadata, `d9a12c82f` removes a wrongly designated Gemma 4 EOG, and mlx-lm `0f93686` merges configured and tokenizer EOS IDs. |
| TensorFold | `0bfae768a` masks control, not content, added tokens; `d5cca5aa0` replaces whole-reply rescans with frontiers; `682169e24` checks stream vs. batch on 40 seeded DSML cases plus adversarial cases. |
| LiteRT-LM and mlx-lm | `buffered_streaming_detokenizer` retains `lookback_tokens` per lane; mlx-lm `tokenizer_utils.py` holds trailing `\ufffd` in relevant paths. An actual literal replacement character needs a distinct valid-byte case. |
| llama.cpp and TensorFold | `d280808f5` stops draft acceptance at EOG; `stop_boundary_gate.zig` plants off-by-one KV, stale recurrent state and drafter rollback failures. |
| llama.cpp, LiteRT-LM and TensorRT-Edge-LLM | `ad10e73c0`, `6a7b0a01d`, `b9073e548` and `243532e55` cover float formatting, `int`, Unicode `strip` and `ensure_ascii`; `8ccdff3d` and `b5391c5c` cover `is none` and prefix stability. `chatTemplate.cpp` changes Talker slicing with Qwen3-Omni `enable_thinking`. |

## Anti-Patterns & Reverted Traps

- Never accept a guessed pre-tokenizer because round-trip text matches. Different ID sequences can decode to the same bytes.
- Do not use a raw-text replacement of role marker spellings; it changes legitimate content and misses IDs materialized by a later encode stage. Audit final IDs against segment provenance.
- Do not strip every visible `U+FFFD` or release pending prefixes on a confirmed stop. Distinguish invalid bytes, valid `EF BF BD`, and recoverable partial bytes.
- Never infer stable template prefixes by deleting history with a regular expression or by reusing prefill keys across different tokenizer, template, adapter or media revisions.
- Do not force SPM on a PSM-only checkpoint or allow healing to cross a control token, media insertion, or protected role boundary.

## Verification Contract

Apply **G15 (Text I/O exactness)** with the [five-gate verification framework](../../../skills/common/five-gate-verification-and-negative-results/SKILL.md). Compare exact token IDs on pinned multilingual, emoji, whitespace and code fixtures; compare the canonical batch output with one-byte, one-token and randomized streaming partitions. Record visible bytes, ordered channel/tool events, stop cause and committed token boundary separately.

Render exact Python-reference bytes for system and multi-turn messages, parallel tools, thinking on/off and history rewrite; measure applicable prefix matches and the actual KV reuse boundary. Test fake control spellings, empty final chunks, genuine replacement characters, partial BPE stops and a stop inside each verified draft position, including step zero. Plant stale recurrent state and a deliberate BOS duplication; reject both. Benchmark growing no-match inputs and mixed UTF-8 tool streams, recording bytes visited as well as request-thread time.
