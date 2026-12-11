# Jinja compatibility, history rewrites and multimodal offsets

A chat template is executable formatting logic written for a particular model.
Its exact UTF-8 bytes and explicit token emissions affect model behavior and cache identity.
Treat the renderer, loader options, message schema, tokenizer and model as one versioned interface.
Do not compare just a rendered screenshot or trim text before comparing fixtures.

## Freeze the reference environment

Record the reference model revision, template digest, Jinja version and tokenizer digest.
Pin whitespace controls (`trim_blocks`, `lstrip_blocks`, trailing-newline behavior) and filter/test overrides.
Serialize messages and tool schemas with insertion order when the reference observes it.
Distinguish no variable binding, a binding to null, and an empty collection.
Keep `add_generation_prompt`, continuation mode and thinking options in the fixture.
Pin roles, content types, message attributes, macros and the exact unsupported-input policy.

Start with one system message, a paired user/assistant turn, and an assistant-generation suffix.
Add templates with structured content arrays, multiple tool calls and arguments containing escaped strings.
Dump exact bytes and mark whitespace-visible diffs at the first differing offset.
Then run the reference and candidate tokenizers over the same rendered input.
An equal token sequence does not excuse a byte mismatch in an API promising render parity.

## Python/Jinja compatibility ledger

These are behaviors to confirm against the pinned environment, not a substitute for running it.
Many Jinja runtimes override filters and serializer defaults.
Keep one golden per effect and a composed case that uses multiple effects.

| Surface | Examples and checks |
|---|---|
| Python float strings | `1.0`, `-0.0`, very small exponents, shortest round-tripping decimal representation; do not strip `.0` blindly |
| `int` filter | Decimal and base-aware strings, fallback/default, truncation toward zero for finite floats; distinguish Python `int` from Jinja fallback behavior |
| Unicode `strip` | Leading and trailing `U+00A0` and `U+2003`, interior spaces unchanged; pin classification for each supported Python version |
| `tojson(ensure_ascii=...)` | Non-ASCII BMP and non-BMP scalars, quotes, backslashes, separators and key ordering; compare installed override vs default |
| `is none` | JSON null maps to the `none` test; undefined, empty string, zero and `false` do not |
| Dictionary iteration | Preserve Python insertion order for `items()`/iteration; independently pin any sorting in `tojson` or `dictsort` |
| Truth/comparison | Empty list/map/string, number types, chained comparisons and unsupported cross-type ordering |
| Strings and slicing | Iterate Unicode code points, not UTF-8 bytes or UTF-16 code units; test negative indices and omitted bounds |
| `map.get` and lookups | Missing keys and explicit null are distinct; attribute vs subscript lookup can select different objects |
| Whitespace controls | Compare `-`/`+` trim markers, block endings, CRLF handling and terminal newline retention |

Use `str(float)` semantics where the stock Python path stringifies a float.
Do not replace it with a fixed precision decimal format.
Do not stringify numeric arguments before `tojson` unless the reference does.
If the Jinja `int` filter has a fallback, match when it triggers and what default it returns.
Test invalid input under the same template environment as valid input rather than relying on Python exceptions alone.

For JSON, compare escaping of literal non-ASCII and of non-BMP surrogate-pair escapes.
Confirm whether an override accepts and honors the `ensure_ascii` keyword.
Pin separators, indentation, key sorting and HTML-sensitive escaping if enabled by that environment.
Insertion order can affect a template loop even if a subsequent serializer sorts keys.
Never use an unordered map for observable iteration.
Keep the loader's distinction between the undefined sentinel and JSON `null`.

Treat `.strip()` and a Jinja trim modifier as different operations.
The former uses the Python string behavior or explicit character set; the latter affects source-template whitespace.
Do not normalize all line endings after rendering to hide drift.
For unknown tests/filters or unsupported value types, fail with the template and expression context.

### Provenance examples

- llama.cpp `common/jinja/`: `ad10e73c0` for Python float strings and `6a7b0a01d` for `int`.
- llama.cpp `b3dceabe7` covers comparisons, `b9073e548` Unicode strip, and `c9dbfa577` string iteration.
- llama.cpp `243532e55` covers `ensure_ascii`.
- LiteRT-LM `8ccdff3d` covers `is none` against JSON null; `c517655f` covers `map.get`.
- LiteRT-LM `efdf08dd` validates template inputs; `b5391c5c` tests prefix stability.
- TensorFold `b29df861e` covers templates that remove `<think>` history.

## Prefix stability is opt-in and measurable

Let `R_k = render(msgs[:k], kwargs_k)` denote canonical rendered UTF-8.
For eligible append-only checkpoints under pinned equivalent suffix settings, require `R_{k+1}.startswith(R_k)`.
Define which boundaries qualify: for example, closed history without a generation trailer may be prefix-stable while the same input with a generation trailer is not.
Test three or more turns so conditions on prior assistant replies are exercised.
Pin whether the template strips only closed reasoning, all assistant reasoning, or none.
Re-render with the same model-specific reasoning canonicalization used to create the cached prompt.

```text
for compatible_boundary in dialogue_boundaries:
    old = render(canonical_history(messages[:k]), cache_kwargs)
    new = render(canonical_history(messages[:k+1]), cache_kwargs)
    verify_expected_byte_prefix(old, new)
    a = tokenize_with_control_provenance(old)
    b = tokenize_with_control_provenance(new)
    reuse = common_model_input_prefix(a, b, positions, features)
```

Do not assert byte prefix for an arbitrary `k` where half a tool exchange, a required role alternation, or a generation suffix makes rendering non-prefixable.
Some templates keep the latest `<think>` trace until a new message changes the earlier rendering.
If `R_k` contains text that disappears in `R_{k+1}`, the asserted invariant does not hold for that fixture.
Canonicalize according to the template where permitted, or truncate reuse at the identical input boundary.
Do not change reference prompt bytes just to obtain a longer cache hit.
Never treat raw visible assistant text as the canonical history when the template rewrites it.

Even byte prefixes are insufficient: `ab` followed by `c` may re-tokenize the last piece to `abc`.
Compare encoded IDs and all position or media side inputs needed by the model.
Require same model, adapter, tokenizer, template and preprocessing identity.
For shared caches also preserve tenant and authorization scoping.
Hash the typed components with a framed encoding rather than concatenation.
Record both byte and ID common prefix lengths to diagnose misses.

### Turn-pair failure triage

| First mismatch | Likely contract to inspect |
|---|---|
| Start of raw/chat render | BOS ownership, default system prompt or block whitespace |
| First tool schema property | Serializer order, separators, escaping or null handling |
| Prior assistant body | Thinking policy or template-specific tool/history rewrite |
| End of otherwise equal history | Generation trailer, continue-final-message or trailing whitespace |
| Equal bytes until token seam | Merge boundary, post-processor or explicit control segment |
| Equal text IDs but divergent positions | Media hashing, placeholder expansion, time/row/column positions |

### Minimal cache fixtures

Store baseline and appended renders as byte arrays, rather than expecting the candidate to regenerate both sides of the comparison correctly.
For a cacheable pair, record the exact token prefix length, not only a Boolean byte-prefix result.
For a generation-trailer pair, record the last common token before the trailer rather than asserting full reuse.
For a rewritten reasoning pair, keep the same visible assistant answer but change the history treatment of its two `<think>` markers.
Require the implementation to report the miss at the first changed model input, not at the current user turn by default.
Also record whether a short prefix spans complete KV pages; page-granular allocators can need a copy even if the logical token prefix is identical.

If a template comes with no prefix stability guarantee, keep byte-exact rendering and use longest common model input prefix as the cache bound.
Never use a prefix match from one version as a guarantee for future template revisions.
Log case IDs and mismatch offsets without logging private prompt text in production.
Report a parity failure separately from the cache reuse ratio.

## Media placeholders and Qwen3-Omni Talker slices

Media placeholders encode ordered references to images, audio or video.
The underlying encoder may replace one placeholder with many feature positions.
Byte offsets, token offsets and expanded sequence rows are distinct coordinate systems.
Keep a map from rendered span to input IDs, expanded rows and per-stream position tuples.
Carry clip lengths, feature layout and preprocessing identity with that map.
Compute positions from tagged placeholders and model rules rather than from counts of literal placeholder spellings.

TensorRT-Edge-LLM `cpp/chatTemplate/chatTemplate.cpp:93-97` binds `enable_thinking` for Qwen3-Omni.
Changing it changes the text prompt layout and can shift the Talker's prefill slice.
Derive Talker offsets after final template rendering and media expansion.
If the Talker consumes hidden states, use slices in the coordinate system of those states, not string offsets.
Check explicit bounds and expected marker/role positions before submitting the slice.
Fence the producing decoder state before the Talker uses it.

| Fixture | Required comparisons |
|---|---|
| Text-only, thinking off/on | Render bytes, exact IDs, expanded row counts and Talker start/end |
| One image insertion | Typed placeholder, feature interval, and retained position coordinates |
| Mixed image/audio | Placeholder order, stream identity, offsets and lengths for each media item |
| Variable audio duration | Expanded length and shifted subsequent role/Talker offsets |
| Literal placeholder text | No inferred media feature record or privileged token |
| Assistant history rewrite | Correct longest cacheable input prefix for both modes |

Measure lost reuse only after these invariants pass.
A warm cache hit is not a valid test if it returns stale media, position data or Talker states.
Compare cold and warm runs with identical input metadata, then change one field at a time.

## G15 template receipt

Capture environment and model revisions, exact byte/token digests and expected unsupported cases.
Use tool arguments with combining marks, emoji, apostrophes, numbers, nulls and reordered maps.
Compare generation trailers for raw, chat and continuation modes.
Plant a double BOS or changed whitespace flag and require a first-offset differential.
Plant a stale Talker start offset and require an explicit bounds or golden mismatch.
Use the [streaming reference](frontier-streaming-detok-stop-and-tool-parsers.md) to verify output-side parity independently.
