# Fan-Out, Cascade Attention, and Tenant Isolation Playbook

Use this playbook for law 5: coalesce cold prompts, fork immutable attention pages, avoid repeated memory reads, and keep tenant/version identity intact across all caches.
The [scheduler playbook](tool-wait-and-program-scheduling-matrix.md) prices tool-wait retention and sets the decode chunk budget.
An "exact" branch here must represent the same history and numerical contract as independent execution; selective mid-prompt recompute is explicitly approximate.

## 1. Fork, don't duplicate an immutable prefix

Key/value (KV) pages save history for attention, but matching token text is insufficient when media, positional coordinates or the model differ.
Three opportunities are distinct: share an in-flight prefill, share retained physical pages, and share memory *reads* during decode.
Copy-on-write (CoW) solves the middle problem only: a branch copies only a partially filled page it will actually mutate.

```text
Prefix = {scope_key, endpoint_token, format, positions, state_kind, generation}
InFlight = {leader_id, prefix, waiters[], publish_fence, terminal_status}
Retained = {page_generations[], positions, endpoint_token, recurrent_id, lease}
Branch = {immutable_prefix_lease, private_tail[], committed_end}
```

1. Compute the canonical identity and compatible endpoint before finding or electing a leader.
2. With no valid retained prefix, insert a leader in the in-flight table before starting prefill. Park each identical follower with **zero KV slabs**.
3. Before publishing, complete all writes; if a speculative call produced the prefix, persist only its committed ancestor path, not unaccepted tokens.
4. Transfer a shared prefix lease to each still-waiting branch. New divergent tokens write private leaves; alias only the full, immutable pages when a boundary cuts into a page.
5. On leader cancellation, elect one remaining live follower if it can prove identical identity and endpoint, or wake followers to normal admission. Do not let them spin on an orphan fence.
6. On follower cancellation, unlink exactly its waiter or release its lease, with a generation check to handle a concurrent publish.
7. Release/recycle only when reader fences and owner counts permit reuse. Apply identical handling on cache promotion from host or disk.

Magnitude `#309` (`5360997a`) parks followers with `shared_with_prompt_of`, then attaches slab references; the coalescer key includes cache salt, exact tokens, three-dimensional rotary position coordinates and positioned media spans.
Its `PrefixThresholds` starts at 64 matched tokens and 128 saved branch tokens, then estimates minimum worthwhile hits as `ceil(overhead_s * prefill_tok_s)`.
For 12 ms of fork/restore work and 8,000 tok/s, a 96-token saving just breaks even. Measure extra join wait rather than coalescing any overlap.
Use `forkable_at` for hybrid or draft-coupled state: a checkpoint is valid only at its recorded endpoint. Pure causal attention may expose a compatible interior prefix.
ExecuTorch `CellCache::seq_clone` marks physical cells with a 64-bit owner bitmask and `Session::clone_async(upto)` clones committed history. Handle bit exhaustion with admission or a different owner structure, never mask wrap.
LiteRT-LM `ProcessedContext` guards CoW resource mutation; its neural processing unit (NPU) `CloneContext` path that copies KV plus convolution history costs linear in context length and is not the same zero-copy mechanism.
vLLM expands parallel completions into separate request objects with shared prefix refcounts; decode may still issue separate paged attention reads.

## 2. Deduplicate attention reads with Cascade Attention

With $K$ branches, prefix length $P$ tokens, per-layer bytes/token $b_{\rm layer}$, and $n_{\rm layers}$ attention layers, single-copy storage is not single-read execution.
Instead pack query heads from multiple branches and tile the shared prefix once across their queries, then process each branch's private suffix independently.

```text
query_group      [K * Hq, D]
shared_keys      [P, Hkv, D]
shared_values    [P, Hkv, Dv]
suffix_kv[k]     paged [Sk, Hkv, D or Dv] with branch-specific masks
stage_partials   output [K, Hq, Dv], log_normalizer [K, Hq]
```

`Hq` is query head count, `Hkv` cached head count, `D` query/key feature width, `Dv` value width, and `Sk` the length in tokens of branch `k`'s unique suffix.
Grouped-query attention maps multiple query heads to one key/value head; multi-query attention is the one-KV-head case. The merge must keep independent query rows and masks.
Each stage returns output normalized over its own keys and log-sum-exp normalizer on the same log base. Use base 2 for FlashInfer `merge_states` with logits scaled consistently.

```text
m = max(lp, ls)
if both masks empty: return chosen empty-row contract
wp, ws = exp2(lp - m), exp2(ls - m)
y = (wp * op + ws * os) / (wp + ws)
l = m + log2(wp + ws)
```

`lp`/`ls` are base-2 normalizers, `op`/`os` normalized vectors, `wp`/`ws` nonnegative weights. Empty segment gets `-inf` and zero weight; don't subtract `-inf` from itself.
For prefix normalizer 3 and suffix 1, mass weights are 8 and 2, so scalar partials 0.25 and 0.75 produce `(8*0.25 + 2*0.75)/10 = 0.35`, not 0.50.
Use matching scale, position, causal/sliding masks and soft-cap transformation in both stages. Test different query lengths and nonuniform suffix page tails.
FlashInfer `MultiLevelCascadeAttentionWrapper` (`cascade.py:303`) plans multi-level page groups and merges states. The audited vLLM V1 path (`db95b5286215`) does not establish that all fan-out cases use it.

### Measure the launch crossover

Use saved bytes $(K-1)P b_{\rm all}$, with $b_{\rm all}=n_{\rm layers}b_{\rm layer}$ for homogeneous layers or a sum over the actual shared layers.
Let $t_{\rm ovh}$ be measured *incremental* merge/workspace overhead per layer (seconds), and $\mathrm{BW}_{\rm mem}$ measured memory bytes/s.
Then $P^*=n_{\rm layers}t_{\rm ovh}\mathrm{BW}_{\rm mem}/((K-1)b_{\rm all})$. Equivalently compare per layer and put $b_{\rm layer}$ in the denominator **without** the layer multiplier in the numerator.
For 40 layers, 2 microseconds/layer, 1 TB/s, 4 branches and 100,000 all-layer bytes/token, the crossover is 266.67 tokens. At 1,024 tokens, saved idealized I/O time is ~307 microseconds, enough to pay ~80 microseconds overhead.
If a shared last-level cache already serves the repeated reads, substitute measured bytes saved; the model can otherwise overpredict.
Only dispatch when $K\ge2$ and $P>P^*$, with a common layout, sufficient workspace, and branch-specific masks that the kernel supports.

## 3. Mid-prompt tool edits, CacheBlend, and key re-RoPE

Reordering retrieved documents or tool payloads breaks exact prefix hashing at the first changed token. Retain the unchanged prefix exactly; approximate reuse of isolated chunks is a different cache species.
RoPE is rotary position embedding. Rotate key pairs in the rotary dimensions; do not rotate values or non-rotary key dimensions.
Store raw keys or original positions, rotary layout, scaling, and angle domain. Compute `R_target(p_dst) R_source(-p_src)` in 32- or 64-bit floating point; only use a simple delta rotation for a common fixed angle law.
Multimodal rotary layouts may have time, height and width coordinates; use axis-specific deltas and matching layout. Chunk offset alone is unsafe.
Cached keys after relocation still do not encode cross-chunk attention. This is the reason for selective recompute.

```text
layout = assemble(chunks, final_positions, exact_identity)
relocate_cached_keys(layout)
fresh = run_exact_early_layers(layout, layers=first_two)
deviation[t] = l2(fresh.K[t] - cached.K[t]) + l2(fresh.V[t] - cached.V[t])
refresh = stable_top_fraction(deviation, fraction=0.15)
for layer in remaining_layers:
    refresh_selected_rows_against_full_causal_history(layer, refresh)
return approximate_state_with_provenance()
```

`l2` is Euclidean distance across feature dimensions; choose high-deviation rows from key and value changes and preserve deterministic tie order.
The 15% setting is a calibration seed, not a universal optimum. A 2,048-token chunk selects 308 rows after rounding up; it avoids updating ~85% of rows in later layers, not necessarily 85% of wall time.
Reports cite 2.2–3.5× time-to-first-token (TTFT) on specific cases with tail Kullback–Leibler distribution divergence (KL) at most `5e-3`; do not assume any reordered prompt satisfies that.
On exact-only requests, incompatible rotary/position formats, unknown provenance, short unfavorably shaped chunks, or unacceptable fidelity, run exact prefill.
Never "correct" a recurrent summary by rotating keys. Exact recurrent endpoints or replay remain required.

## 4. Scope all cache identities (Gate G9)

Use typed length-prefixed fields or canonical binary encoding (e.g. Canonical CBOR, Concise Binary Object Representation). Concatenating variable-length raw strings is ambiguous.
SHA-256 is a cryptographic digest with 256-bit output. Include domain versions and define integer widths, endianness and coordinate packing.

```text
root = SHA256(encode("runtime-kv-v2", tenant_salt,
                     model_id, weight_digest, weight_reload_epoch,
                     adapter_uid, adapter_version, numerics_id))
block[i] = SHA256(encode("block-v2", root if i == 0 else block[i-1],
                         token_ids[i], positioned_media_spans[i], pos_3d[i]))
side(kind, components) = SHA256(encode(kind, root, components))
```

- `tenant_salt`: broker-issued namespace, empty only in explicit single-tenant mode. Disk readers verify it too; a filename hash alone is insufficient.
- `model_id`, digest, epoch: architecture and immutable content plus generation. A load or derived numerical-layout change cannot reuse stale state.
- `adapter_uid` and version: immutable canonical identifier or `(lora_name, lora_path)` when immutable, plus content version. Never use reusable integer `lora_id` as identity (`vLLM #59335`, `b67dfdd2`).
- `numerics_id`: cache codec/dtype, rotary/layout version, tensor-parallel world size, and deterministic/numerical contract when it affects state.
- `positioned_media_spans`: encoded content hash plus offset/span, processing identity, and 3D coordinates. Identical placeholder token IDs do not identify images or audio.
- `EncoderCache`: derive `side("encoder-v2", [mm_hash, processor_version, ...])`, not `mm_hash` alone. Multimodal encoders can leak presence by earlier completion even when attention hashes are protected.
- `InFlight`: key full chain digest and endpoint kind, not only raw token arrays. Match both tenant and layout even if follower pages are not yet allocated.
- `Drafter`: namespace n-gram or suffix-tree corpora, proposer statistics, and cached hidden states; isolate request seeds, positions and reusable staging buffers. Zero recycled state explicitly.
- `Router`: cache-aware routing, advertised residency and shadow-prefill lookup must be scoped or they can recreate a hit/miss timing difference.
- `Disk`: `.stratapc`, `.bcs` or other prefix stores verify declared geometry, version, position, checksum, expiration and scope before restoring. Honor no-store policy across side paths.

Timing padding can reduce distinguishability of warm versus cold runs **within an authorized namespace** or when policy requires similar latency across classes. It is not a substitute for scope.
Separate work conserving response scheduling from security policy: draw from a calibrated latency envelope and avoid adding unbounded padding behind a congested queue.
Under `G9`, compare padded hit and miss TTFT distributions with Welch's unequal-variance t test for means and a Kolmogorov–Smirnov test for distribution differences; report power and residual distinguishability, not "proved private."
Use independent tenants, model epochs, adapter generations, and media contents with the same placeholder IDs. Require zero unauthorized hits across all named caches and repeated tests after eviction/reload.

## 5. Bounded grammar compilation (B24)

An output grammar may encode a JSON (JavaScript Object Notation) schema. Separate compiled grammar tables from each request's finite-state machine (FSM) matcher cursor.
Cache identity includes tokenizer vocabulary digest, canonical grammar/schema and whitespace/policy options, compiler version, and tenant scope when required.
Account retained bytes, live external references and pending compilation allocations separately. The `vLLM #45087` correction bounded compiled grammar caching to ~1 GiB after 250–380 MB resident growth per distinct schema.
Run compilation off the serving critical path with a bounded worker pool and single-flight dedup by the scoped key. Reject unsupported schemas explicitly; don't replace them with unconstrained decoding.
Reserve/evict before inserting large artifacts, count pinned in-use entries, and age cold entries by byte-capped least-recently-used (LRU) eviction. Compile cursors are not shared mutable state.
Keep a per-row snapshot of grammar cursor and accepted token position. Cancelled or rejected spec tokens roll it back with the token commit.
Prepare masks `[R, ceil(V/32)]` in pinned memory using unified virtual addressing (UVA), where $R$ is rows and $V$ vocabulary, with one bit per token and 32 bits per integer word.
For 32 rows and 131,072 tokens the mask is 512 KiB, not 4 MiB of byte-per-token flags. Do not overwrite that buffer until the consumer fence; mask unused high bits in the last word.
On a speculative trie traversal label each node with an Euler-tour interval (preorder subtree range). An invalid token sets `dead_until = node.trie_end + 1`; skip the subtree in constant time without touching sibling cursor state.
Apply grammar constraints before sampling and log probability computation when that is the declared numerical contract. An empty legal set is an explicit sampler error or a model-specific terminal transition, never silently unmasked.

### Cache identity and branch ownership test vectors

| Setup | Required lookup or ownership result |
|---|---|
| Same tokens and model, different tenant salt | No KV, grammar if tenant-scoped, or in-flight hit |
| Same tenant and placeholder IDs, different image bytes | No encoder or prefix hit at/after the changed media span |
| Same media bytes, moved rotary positions | Encoder may hit when position-independent; attention block key changes |
| Same rank and slot, different adapter digest | Old prefix/drafter state inaccessible |
| One leader plus three opted-in matching followers | One prefill, no follower slabs before commit, four valid leases after attach |
| Prefix ends halfway through a shared page | A branch append copies that page; sibling prefix bytes remain unchanged |
| One follower has no-store policy | Apply the stricter policy; never keep an unauthorized persisted record |

Pause both threads at the publication race in a small test; a late completion must compare its generation before changing the lookup map.
For timing tests equalize request length and media geometry in randomized warm/cold order so queueing noise is not mistaken for cache isolation.

## 6. Measure and keep the negative results

- `G9`: two salts, adapter swap in the same integer slot, pre/post weight reload, same text with different image contents, coalescer and drafter hits, and optional timing pad. Compare against isolated cold outputs.
- `G10`: replay 64 workflows and 32 varied grammars under memory pressure. Check grammar resident-set size plateau within 1.1× cap and cold tail latency as well as mean throughput.
- Cascade: compare outputs and log normalizers to flat attention over varied branch masks, empty sides and nonaligned page ends. Use p99 KL at most `1e-4` for the established lossless tier.
- Selective reuse: compare exact full prefill to relocated keys alone and then to 5%, 15%, and 30% refresh. Gate p99 KL at `5e-3` and task-specific long-context accuracy before enabling.
- Race fixtures: cancel leader/follower during copy, reuse the same slot number with a new generation, close the last owner on a half-written page, and test incompatible hybrid endpoints.
- Cohort fixtures: hold storage constant while varying the number of branch reads to show the difference between CoW storage savings and cascade bandwidth savings.
- Provenance: Magnitude `prefix_cache.rs` for `shared_with_prompt_of` and `forkable_at`; FlashInfer `cascade.py` for state merging; ExecuTorch `cell_cache.cpp` for owner bitsets; SGLang `#49210` and TensorRT-Edge `blockHash.cpp` for positioned media identity.
- Applying a cached chunk to a new position is never evidence that its hidden state was produced by the new preceding context. Mark approximate state so it cannot enter the exact prefix tier.
