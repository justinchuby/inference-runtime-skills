# Serving API semantics: exact wire checklist

This checklist is for an OpenAI-style chat completion endpoint.
Endpoint variants can choose other field names or omit capabilities, but must document and test their own contract.
Do not silently treat an incompatible field as supported.
For budgets and physical cancellation, use the [serving loop skill](../../skills/common/serving-loop-admission-and-request-lifetimes/SKILL.md).

## Freeze what the endpoint promises

- [ ] Pin tokenizer, rendered template bytes, model revision, adapter epoch and output parser versions.
- [ ] State supported endpoint versions, fields, defaults, feature conflicts and error schema.
- [ ] Resolve model defaults then explicit request overrides; document `null` separately from omission.
- [ ] Represent streaming and nonstreaming replies as projections of the same committed generation events.
- [ ] Separate control events, content, reasoning and tool deltas where the schema says they are distinct.
- [ ] Define whether multi-choice `n` and server-side `best_of` are supported, including metering and streaming constraints.
- [ ] Reject invalid or unsupported combinations before work and before stream headers.
- [ ] Capture serialized results from actual clients rather than asserting against internal objects alone.

Keep stop markers, tool grammar symbols and invalid/incomplete UTF-8 bytes out of the wrong channels.
Raw sampled token IDs and rendered text are related but not interchangeable.
No token from a rejected speculative path is committed output.
The response parser should run on the committed path, not on all target steps.

## `finish_reason`: one choice, one terminal cause

| Committed result in the current choice | Contract |
|---|---|
| At least one callable tool action and parser finished the tool choice | `tool_calls` |
| End-of-generation token or fully matched stop boundary, without completed tool choice | `stop` |
| Generation budget exhausted without a completed tool call or stop | `length` |
| Nonterminal delta | `finish_reason: null` if required by the endpoint |
| Explicit runtime or transport fault | A documented error or truncation, not one of the successful reasons |

Use the first terminal boundary in the committed sequence; never inspect tokens after it to change the result.
For signals at the same committed boundary, use completed tool-call termination before stop, then length.
Thus reaching the budget on the same step as a valid stop returns `stop`, not `length`.
A partial tool structure at budget exhaustion is not a callable tool; return `length` with the documented partial-stream semantics.
A stop string ignored inside tool arguments under the model's parser rules is not a terminal boundary.
If the endpoint supports extra reasons (for example policy termination), specify their precedence and event shape explicitly.

```text
for event in committed_generation_order:
    stop_here = parser.committed_stop(event)
    if parser.choice_ended_with_complete_calls(event): return tool_calls
    if stop_here or event.is_eog: return stop
    if output_budget_exhausted: return length
```

Decide whether user stop strings are excluded from visible output; this endpoint's default is to exclude them.
Stream bytes only after boundary checks, even when a stop spans multiple tokens.
Keep token accounting independent of stop-marker rendering.
Ensure that a stop halfway inside a speculative block excludes later candidates from both stream and usage.
When choices finish at different times, terminal notification is per choice; the stream ends only after all choices and any usage trailer.

### Terminal fixtures

| Case | Expected reason | Why |
|---|---|---|
| Plain EOS before budget | `stop` | Model boundary |
| Split stop completes on last permitted token | `stop` | Stop beats limit at the same boundary |
| Final tool call completes at budget | `tool_calls` | Complete valid action at the same boundary |
| Tool JSON is incomplete at limit | `length` | Do not instruct the caller to execute a fragment |
| Earlier stop followed by a draft-only call | `stop` | Uncommitted suffix is irrelevant |
| Cancellation before terminal selection | No synthetic success | User stopped receiving, not model completion |

## `usage`: count model work and subsets consistently

- [ ] `prompt_tokens` counts actual model input after template expansion and media accounting, not HTTP strings or unique prefix pages.
- [ ] `cached_tokens` is a subset of `prompt_tokens`; cache hits do not subtract from prompt length.
- [ ] `completion_tokens` counts committed generated tokens according to one documented convention for hidden/control/EOG tokens.
- [ ] `reasoning_tokens` is a subset of completion tokens; omitting visible reasoning must not make its model accounting disappear.
- [ ] `total_tokens = prompt_tokens + completion_tokens`, with no re-addition of cached or reasoning subsets.
- [ ] Each counter is integral, nonnegative and emitted under its documented field or nested details object.

Example: 1,000 prompt tokens with 800 cached and 160 generated with 120 reasoning gives `total_tokens = 1,160`.
Do not report 200 prompt tokens, 40 completion tokens or a total of 2,080.
Visible content token attribution may be ambiguous when a token straddles a parser boundary.
Commit any attribution rule in a token ledger and compare it with nonstreaming counts.
Pin how media-expanded input and repeated choices contribute, and expose separate billing metrics if they differ.
With `n > 1`, state whether prompt work is counted once and sum generated work over the metered choices.
If hidden `best_of` work is metered, disclose how it contributes rather than guessing from selected text.

Where supported, an `include_usage` stream emits a final aggregate record after the per-choice terminal chunks and before the stream-end sentinel.
For an OpenAI-style usage trailer, assert `choices: []` there; preceding chunks use `usage: null` if required by the endpoint.
Broken transports may not deliver a trailer; keep internal billing idempotent and do not invent client-visible usage.
A parser or tool error after a partially committed stream is not a normal successful completion.

## `logprobs`: which distribution did the client get?

| Contract | Meaning | Required label and invariant |
|---|---|---|
| Model distribution | Log-softmax of the model's logits at a defined precision | Can give mass to grammar-forbidden tokens |
| Processor distribution | After named penalties/transforms, before some sampler stages | List stage order precisely; do not call it actual sampling probability |
| Sampling distribution | After grammar mask and sampler filters, normalized over allowed candidates | Forbidden candidates have no selectable mass; rows match the actual accepted step |

Choose and disclose one default for each endpoint.
Apply grammar masking and sampling in documented order before computing a post-sampler distribution.
A hard mask changes normalization; model and sampled logprobs are not generally interchangeable.
If a greedy API reports scores, state whether they describe the model or the degenerate greedy selection.
Avoid serializing non-finite numerics as bare JSON; define omitted/null/sentinel handling and distinguish it from a real score.
`top_logprobs` is a slice of the advertised distribution, not renormalized over the returned list.
`logprobs` attach to token records and byte representations, not to Unicode character counts.
If one SSE event contains multiple tokens, preserve the per-token order of score and byte records.
Support reasoning logprobs only on the documented channel; never relabel them as content scores.
TensorFold `c26ad7eea` added streamed reasoning logprobs; it does not prescribe a distribution contract for other engines.

Test a permitted token with different mass before/after a grammar mask and request both contract variants where supported.
Verify zero selectable probability for masked tokens on the post-mask path.
Compare coalesced versus one-delta streams at equal token IDs.
Do not attach a rejected speculation row to its accepted replacement.

## Tool calls, streaming and stable IDs

- [ ] Assign each logical call a stable ID on first publication, scoped to response and choice.
- [ ] Preserve `index` for parallel calls; interleaving A/B deltas must not merge their arguments.
- [ ] On first delta include the documented call ID, type and function name fields.
- [ ] Subsequent deltas concatenate raw argument-string fragments in order for that call.
- [ ] Serialize each fragment as a JSON string inside the wire event; do not double-escape the reconstructed arguments.
- [ ] Preserve Unicode correctness without requiring every fragment to be a complete JSON document.
- [ ] Select `tool_calls` only after a complete callable action is committed under the endpoint policy.

For example a call may receive decoded fragments `{"city":` and `"Paris"}`.
The client parses `{"city":"Paris"}` only after concatenation and a terminal tool outcome.
If the client loses the final frame, treat the partially assembled call as incomplete and do not execute it.
Wire IDs do not authorize actions; tool execution and authorization happen in the caller's separate policy.
Keep `tool_choice`, parallel behavior and allowed schemas explicit; refuse combinations the runtime does not implement.

## Reproducibility and request parameters

- [ ] Record explicit seed, random generator/version, sampling configuration and an immutable model/adapter fingerprint.
- [ ] Document whether the guarantee is best effort, same build/hardware, or batch-invariant.
- [ ] Give each choice independent deterministic generator state as specified; avoid one mutable global generator.
- [ ] For guaranteed deterministic paths, compare solo/concurrent, stream/nonstream, and cached/uncached runs.
- [ ] Distinguish reproducible token IDs from byte-identical JSON envelopes with timestamps and generated IDs.
- [ ] Feature-gate responses whose determinism depends on shard layout, hardware, kernels or rolling deployment state.

Do not promise that `seed` is portable across device, sampling strategy or numerically different parallelism.
If identical streams share a seed, they do not have to share a public call ID.
If `max_tokens` and `max_completion_tokens` both appear, choose a documented precedence or reject the combination.
Snapshot validated parameters once on admission; do not let an in-flight model swap alter the response contract.

## Disconnects, status and backpressure

| Observation | Wire behavior | Internal behavior |
|---|---|---|
| Invalid input or static too-large request | `400` or `413` before headers | No scheduler lease |
| Temporary healthy admission pressure | `429` and retry guidance | Reject atomically and retain no partial credits |
| Unready service | `503` before headers | Do not queue on a dead worker |
| In-band error after headers | Documented error event if writeable; otherwise close | Cancel and drain once |
| Client stops reading | Eventually error or truncation per bounded policy | Isolate slow reader, stop new work, retire by fence |
| TCP reset or explicit cancellation | Do not synthesize normal finish or `[DONE]` | Record cancellation; relinquish storage only after proof |

Prefer reporting explicit cancel through its own idempotent cancellation interface if offered.
On disconnect, mark a stream as partial even if device generation happened to finish.
Only send `[DONE]` for the successful sequence of expected terminal events on endpoints that use that sentinel.
Emit errors and diagnostic IDs without echoing private prompts or identifying other tenants.
Separate request terminal status from physical reclaim status in telemetry.

## Release receipt

1. Replay fixed wire goldens for every finish-reason tie, tool type, and usage option.
2. Compare streamed and batch projections after stripping timing-only envelopes.
3. Vary chunk boundaries across multibyte content, stop suffixes and tool argument escapes.
4. Verify independent choices and parallel tool IDs with both fast and slow readers.
5. Test seeded equivalence only up to the published guarantee and record unsupported cells.
6. Inject close before headers, during a delta and before terminal/usage; require no false success.
7. Exercise G19 with a healthy peer during overload; check that aborts do not miscount completed requests or leak physical leases.

mlx-lm `6fe0ce4` is Server V2 provenance; TensorFold `23e3ee58b` supports early rejection.
Neither establishes compatibility for an untested endpoint or client library.
Keep versioned HTTP transcripts with secrets and personally identifying content removed.

Run the transcript tests through the deployed proxy and HTTP version, not just against an in-process handler.
Record which fields are absent versus `null`; SDKs that accept both do not prove all consumers do.
Pin the fixtures to the advertised endpoint version so an intentional future schema change can ship beside the old contract.
Keep an application-level terminal-event timeout in the test client to catch streams that merely stop producing content.
