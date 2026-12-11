# Frontier streaming detokenization, stop strings and tool channels

Implement one incremental contract per sequence, even when output heads share a device launch.
The target model proposes bytes only for committed IDs.
The parser owns which of those bytes becomes visible and which channel receives it.
Transport framing can coalesce stable outputs without changing this contract.

## Token bytes, UTF-8 and SentencePiece

Preserve byte-fallback pieces such as `<0xE2>` as their original byte values.
Do not decode each token as a standalone Unicode string.
The three-token sequence `E2`, `82`, `AC` becomes one `U+20AC` scalar.
A Unicode scalar is a code point excluding the surrogate range.
Incremental decoding buffers an unfinished scalar until it can classify it.

| Initial byte | Continuations | Restriction on first continuation |
|---|---:|---|
| `00..7F` | 0 | None |
| `C2..DF` | 1 | `80..BF` |
| `E0` | 2 | `A0..BF` (no overlong sequence) |
| `ED` | 2 | `80..9F` (no surrogate) |
| Other `E1..EF` | 2 | `80..BF` |
| `F0` | 3 | `90..BF` (no overlong sequence) |
| `F4` | 3 | `80..8F` (at most `U+10FFFF`) |
| `F1..F3` | 3 | `80..BF` |

All later continuation bytes must be `80..BF`; other initial bytes are invalid.
Keep at most three pending bytes for a scalar.
At end of generation choose the documented error or replacement behavior.
Never interpret a valid `EF BF BD` encoding as a pending byte sequence.
When using an existing tokenizer that signals pending bytes via trailing `\ufffd`, compare raw piece state to distinguish a literal replacement character.
mlx-lm separates Naive, SentencePiece and BPE streaming paths in `mlx_lm/tokenizer_utils.py`.
`dcbcf78`, `402820a` and `691a1b1` are reference points for refactoring, naive streaming and BPE without added space.

SentencePiece `U+2581` (metaspace) can stand for a space or an initial dummy prefix, depending on context.
Applying isolated decoding to each token can strip a real later space.
Retain the configured `lookback_tokens` for decoder-specific context;
LiteRT-LM `buffered_streaming_detokenizer` keeps that history per output sequence.
Prefer explicit decoder state where possible; otherwise re-decode only a proven mutable window.
Assert that an overlap re-decode does not revise any byte already released.
A model needing unbounded lookback must not claim constant restart cost per token.

## Stop matching and publication

Match stop strings over canonical decoded bytes, before releasing the corresponding bytes.
If the API defines stops over visible answer only, match after channel parsing and keep a separate mapping to token positions.
Do not switch between these two contracts when batching.
Token-ID stops (EOG) are checked in token order, independently of whether that token has visible bytes.
Document precedence for stops at the same endpoint, stop stripping and incomplete terminal prefixes.

KMP (Knuth-Morris-Pratt) is a prefix machine for one delimiter.
For a dictionary of delimiters use Aho-Corasick: a trie with failure edges to the longest valid suffix prefix.
With a dense lookup, one byte makes one transition; sparse failure links give amortized constant steps per byte.
Store the best stop output for each state at compile time when only one winner is needed.
Bound total pattern bytes, pattern count and transition storage.
Reject empty delimiters for APIs where an empty stop must not terminate generation immediately.

```text
for byte in new_stable_detok_bytes:
    q = transition(q, byte)
    scan_cursor += 1
    if stop_winner(q):
        stop_at = scan_cursor - stop_length(q)
        emit_through(stop_at)
        discard_from(stop_at)
        terminate()
    else:
        holdback_start = scan_cursor - depth(q)
        emit_through(holdback_start)
```

Use exclusive end offsets: `emit_upto <= holdback_start <= scan_cursor`.
`depth(q)` is the number of bytes of the unresolved suffix on a nonterminal step.
At normal EOF, flush a nonmatching pending prefix before finalizing UTF-8.
At a stop, never flush the matched bytes.
Forward complete scalars from stop-safe bytes; output may be held by the UTF-8 decoder even when no stop prefix remains.
Do not scan a Unicode skeleton or normalized approximation unless that is the declared stop contract.

The probe uses first completed stop, then longest match at that end.
For example with `abcde` and `bc`, after `abc` the second delimiter has completed first.
An API requiring earliest *start*, then longest match, must defer that decision while an earlier contender remains viable.
Choose this policy before publishing any output.
For a single stop `\n\nUser:`, chunks `\n`, `\nUs`, `er:` must expose neither the partial prefix nor the match.
If the next byte disproves a prefix, the disqualified bytes can be released without rescanning the reply.

TensorFold `d5cca5aa0` replaces full stop, call-block and reasoning-close scans with separate frontiers.
At 4096 one-byte chunks the naive no-match reference visits 8,390,656 bytes; the frontier visits 4096 input bytes plus failure steps.
If a client needs the full text, append to segmented storage and join once.
A linear matcher followed by per-step full-string concatenation can still incur quadratic copy traffic.
Time parsing separately from serialization and network coalescing.

### Worked trace: a stop starts in the previous token

Take the delimiter `END` and feed tokens whose byte payloads are `aE`, `N`, and `D!`.
After token one, `scan_cursor=2`, `holdback_start=1`, and the only published byte is `a`.
After token two, `scan_cursor=3` and the holdback still starts at byte 1.
After reading `D` from token three, the match ends at offset 4 and starts at offset 1.
The machine discards the held `END` and never visits `!`.
The trigger is the third token; the visible byte count is one even though the stop consumed three decoded bytes.
An output head returning those tokens in one block must produce the same result as three individual deliveries.

Now replace token three with `x`.
The candidate prefix is invalidated and the bytes `ENx` become stable.
If input instead ends after `N`, ordinary EOF releases `EN`; it does not fabricate a stop.
If an EOG follows `N`, publish `EN` under an API that treats EOG as normal EOF for unmatched prefixes.
These fixtures distinguish a correct holdback frontier from a buffer that merely hides the last fixed number of bytes.
With multiple patterns, include a longer match that shares the same end to verify the tie rule.
Assert that UTF-8 finalization sees the stable prefix only, never bytes hidden by a confirmed string stop.

## Speculative blocks: stop is a committed boundary

A draft block is a list of candidate tokens checked by the target.
First identify target-accepted ancestry, then walk it in generation order against a snapshot or a journal of text state.
Stop tokens are not detokenized as ordinary content.
A string spanning tokens can end inside the final token's byte payload.
Keep its triggering token in the logical accepted cut under an include-trigger contract, while cropping visible bytes exactly at the start of the stop.
An engine that excludes the triggering EOG from persistent state must represent that separately from the acceptance limit.

| Resource | At the first confirmed stop |
|---|---|
| Token IDs and accounting | Record the accepted boundary, trigger identity and visibility cut separately |
| KV and recurrent state | Publish only state through the agreed token boundary; trim KV and restore or replay recurrent state |
| Drafter state and RNG | Reconcile only the accepted path; drain work that is still in flight before reuse |
| Stop, UTF-8 and channel states | Commit canonical terminal state once; discard speculative suffix and unselected branch state |
| Transport | Publish only stable data; signal terminal state once |

If a suffix matches across a prior chunk, the previous unresolved bytes are still held and cannot have escaped.
Do not reconstruct state from visible text: the string stop can remove bytes inside already accepted token spans.
Take the step-zero stop path even when no sampler output or byte payload is allocated.
llama.cpp `d280808f5` fixes acceptance past EOG; LiteRT-LM `503cc0ef` guards a step-zero ASR stop.
LiteRT-LM `runtime/core/tasks_test.cc:2018-2047` covers a partial-BPE stop yielding no garbage.
TensorFold `stop_boundary_gate.zig` plants off-by-one KV, stale recurrent state and drafter failures.

## Reasoning and tool-call syntax

Select one parser family from the template/checkpoint contract, not from a guessed substrings heuristic.
A close tag is meaningful only in its declared state.
Tool arguments may contain escaped quotes, Unicode escapes and text that resembles delimiters.
Recognize tool endings only where the family lexer (or trusted control token) says they can occur.
Use a bounded tool payload buffer, depth cap and incremental argument decoder.

| Family | Wire shape to recognize | Parser obligation |
|---|---|---|
| Think-delimited reasoning | `<think>...</think>` or template-preopened reasoning | Do not leak reasoning to answer; handle close without visible opener only for the preopened mode |
| Hermes-style | `<tool_call>{...}</tool_call>` | Preserve JSON string escape state, argument types and parallel call order |
| Mistral-style | `[TOOL_CALLS]` followed by family JSON | Validate object/list form and preserve every call, not just the first |
| GLM variants | Tool name and JSON arguments in the model's role/call format | Stream argument deltas without re-escaping or losing the name boundary |
| Qwen Coder variants | XML-like function and parameter records | Match tags only outside values per variant and preserve typed argument conversion |
| DeepSeek DSML | Family-specific DSML invoke and parameter delimiters | Bind exact spellings to the checkpoint; compare nested records and multi-call ordering |
| Harmony-style | Explicit channels, recipients and end/return markers | Route analysis, commentary and final output by grammar state |

The probe models only flat `<think>` and `<tool_call>` sentinels whose matching closer is reserved in the body.
It preserves tool payload as text and does not implement any family JSON or XML lexer.
Production parsers must define what to do with malformed or unfinished frames and duplicate IDs.
Treat parsed tool payload as data; policy, validation and execution live downstream.
mlx-lm `2184db2` and `5681834` cover parallel Mistral and JSON-list calls.
TensorFold `fb59d131e`, `a15b6f2de` and `682169e24` cover GLM arguments, frontier rewriting and stream-vs-batch DSML fuzzing.

## Differential gate

1. Freeze canonical batch events, including end causes, channel names and full tool object boundaries.
2. Feed every token singly, then bytes singly, then fixed-seed random partitions and empty chunks.
3. Normalize only the partition of adjacent chunks from the same channel; preserve order and semantic boundaries.
4. Compare explicit failures as well as successful Unicode and JSON data.
5. Repeat with no-match text, overlapping delimiters, and a stop at each position in an accepted draft block.

Seed tests with literal replacement characters, decomposed accents, and split four-byte emoji.
Add parallel calls, escape boundaries and ordinary text that shares a prefix with an opener.
After termination, confirm later accepted or scheduler-ready results cannot produce events.
Record causal counts: accepted IDs, bytes fed, transition steps, held bytes and published bytes.
Measure p50/p99 CPU time on increasing reply lengths, not just aggregate output throughput.
Keep G15 stop parity distinct from serving API usage accounting and tool execution behavior.
