# Untrusted model and loader hardening

A tensor-only file is data, but interpreting that data is still privileged work.
The loader must establish file geometry, schema, resource bounds and backend compatibility before allocating tensor storage or making device calls.
Metadata parsing itself needs a smaller independent budget.
Pair this checklist with [serving admission](../../skills/common/serving-loop-admission-and-request-lifetimes/SKILL.md) and [alignment laws L6/L7](hardware-caching-and-alignment.md).

## Trust boundaries and ownership

| Input | Reader and failure domain | Boundary before publication |
|---|---|---|
| Manifest and model shards | Low-privilege model loader | Authenticate provenance, validate digest, format, exact size and geometry |
| Legacy executable serialization | Offline conversion on trusted inputs only | Never evaluate in serving workers; publish only validated non-executable output |
| Template, regex and grammar | Bounded, restricted per-request compiler | Validate input and compilation/runtime complexity |
| Compressed image/audio/archive | Separate bounded decoder | Check compressed and decoded budgets, actual geometry and expansion |
| Parsed plan | Device worker | Validate model and backend shape/stride capabilities before upload |

- [ ] Use a private, immutable staging location or an equivalent immutable object lease.
- [ ] Open from an authorized root without following unexpected aliases; reject source types your loader cannot keep stable.
- [ ] Validate an already-open descriptor and use that descriptor when reading or mapping.
- [ ] Bind manifest digest, filesystem/blob identity, model revision and shard list to one plan.
- [ ] Do not confuse a matching checksum with a trusted publisher; authenticate the manifest where trust is required.
- [ ] Keep serving credentials, network permissions and unrelated tenant data out of the loader worker.
- [ ] Limit CPU, wall time, resident memory, open descriptors and concurrent loads independently.

An immutable file handle is a requirement on the backing bytes, not just a promise not to change a pathname.
If another writer can truncate or rewrite an open file, stage or snapshot it safely before mapping.
Stat checks alone do not eliminate time-of-check/time-of-use races.
Reject external references that escape the approved shard set, including ambiguous or aliased names.
Keep validation errors structured, scoped to a model upload and free of private file contents.

## Container design and format-specific readers

| Format | Envelope and checks | Do not assume |
|---|---|---|
| `safetensors` | Little-endian `u64` JSON header length, bounded UTF-8 header, data-relative tensor spans with complete coverage | JSON success means extents are valid |
| `GGUF` | Versioned header/types, counts, metadata and tensor descriptors, checked section alignment and block sizing | Metadata is aligned for typed CPU loads or every dtype is scalar |
| `.litertlm` | Versioned section table, aligned FlatBuffer view for verification, bounded header and section spans | A schema verifier checks all semantic or cross-section invariants |

For a new container, make little-endian widths, base-relative offsets, version gates and alignment explicit.
Give every section a declared type, length, alignment and integrity coverage.
Plan forward compatibility: unknown optional metadata may be skipped only with a validated bounded range.
Refuse unknown required features before preparing any GPU resources.
Arrange tensor payloads in consumption order where possible, independently of metadata sort order.
Keep sections digestable without decompressing unrelated model parts.
Use streaming I/O guidance from the [OS/storage skill](../../skills/platforms/host-os-storage-io/tiered-nvme-uma-and-os-vm-streaming/SKILL.md).

### Read and verify before interpreting

1. Read the fixed-size envelope from the same authorized descriptor used for later payload access.
2. Obtain file length and confirm that the envelope fits before decoding any offset.
3. Check header length against `file_size - envelope_size` and the configured header cap, **before** computing an end address.
4. Read only the bounded header. Verify UTF-8, strict JSON schema or the aligned FlatBuffer structure.
5. Before accessing data fields, validate every typed field, descriptor count and per-section range.
6. Plan tensor extents, spans and physical layouts using checked arithmetic; validate all shards as one set.
7. Acquire mapping, staging and device credits only for the validated plan.

For `safetensors`, don't evaluate `8 + header_len` until you know it fits.
`TensorFold 2838386f5` motivates the subtraction-first check and validation of descriptor fields.
Use saturating checks only as reject logic, never to reinterpret overflowing metadata as a small allocation.
Use exact integers; reject booleans, floats or coerced strings where the schema requires integer sizes.
Before narrowing to `size_t`, driver index types or signed API sizes, check the destination limit.
Counts, endianness and file size are independent; don't infer host order from a successful little test.

## Bound work during parsing

| Limit | Enforce when | Typical receipt |
|---|---|---|
| Header and file bytes | Before allocating read buffer | Configured cap, actual byte count, cap-hit count |
| Nesting depth and count | During scan or in a bounded parser | Peak depth, object/array count, CPU time |
| Strings and keys | During read/decode and schema validation | Key and string limits; duplicate/NUL/control policy |
| Tensor count, rank and dimension | Before shape math or map construction | Geometric limits, fixture error code |
| Parser memory and wall time | Per worker and summed across workers | High-water memory and timeout fraction |

Require strict UTF-8; JSON must reject duplicate members rather than keeping the first or last silently.
Bound token/scalar sizes and parser recursion without increasing the process stack limit.
Do not treat nonfinite JSON constants as standard JSON.
Permit strings in `__metadata__` only where the format permits; do not treat it as tensor schema.
Validate decoded key policy, not only raw escape sequences.
Reject converted names that collide in a backend's case-folded or normalized namespace.
Pre-budget peak metadata memory including decoded strings and duplicate-key bookkeeping.
Do not use a post-parse count as the only limit for hostile input when the parser could already exhaust memory.

LiteRT-LM `228c536` uses a **64 MiB ceiling** for its FlatBuffer header and bounded reads.
It decodes little-endian scalar fields from bytes and copies an unaligned header into aligned storage **before** the FlatBuffer `Verifier`.
The verifier's relative field alignment does not repair a misaligned base.
After verification, still check counts, enums, content ranges, section alignment and cross-references.
MLX `54742adaa` fixed unaligned GGUF metadata reads; use byte-wise loads or aligned copies.
The specific cap and alignment policy are format and support choices, not universal constants.

## Element counts and payload coverage

```text
validate(rank, each_dimension, dtype, descriptor_schema)
elements = checked_product(dimensions)
bytes = checked_layout_size(elements, dimensions, dtype, block_size)
require(start <= end <= payload_length)
require(end - start == bytes)
absolute = checked_add(payload_base, start)
```

For a scalar, an empty shape has element product one.
A zero dimension means an empty tensor only when all dimensions are valid and the dtype/layout permits it.
An empty tensor owns no bytes; it must not conceal a hole, move the cursor or bypass metadata validation.
For packed dtypes use the format's block geometry with safe ceil-division and row constraints.
Don't round an invalid packed row to a supported one without a separately validated conversion.
Check both arithmetic range and application/device limits.
MLX `93007e9a8` and `678233247` cover byte-size and dimension checks; llama.cpp `b069e52` fixes offset arithmetic in its Python GGUF reader.

Sort nonempty intervals by data-relative start.
Reject out-of-order overlaps after sorting and reject holes or trailing bytes for exact-coverage formats such as `safetensors`.
For formats with explicit legal padding, validate padding by the versioned format rule instead of borrowing the `safetensors` rule.
Span-relative byte alignment and actual mapping/device pointer alignment are separate checks.
Do not impose a target backend's SIMD alignment as a universal `safetensors` requirement; copy or route incompatible tensors explicitly.
After sorting, verify that empty spans are at valid boundaries under your profile.
Validate each shard and then the namespace as a whole: duplicate tensors across shards, missing required weights and incompatible leftovers are errors.

## Lazy access, mapped sources and atomic saves

- [ ] Validate the layout before touching tensor pages or allocating buffers based on data extents.
- [ ] For lazy per-tensor `mmap`, round only the validated mapping base; check page delta, mapping length and backing length separately.
- [ ] Retain the immutable descriptor and mapping lease through every consumer, including GPU import.
- [ ] Bound open mappings and account for pinned backing separately from virtual address reservation.
- [ ] For save, write to a new temporary file on the same filesystem and validate output before publishing.
- [ ] Flush the new file and, where needed and supported, synchronize the containing directory after atomic replacement.
- [ ] Publish with atomic `rename`/replace semantics; if the platform refuses replacement of an open mapped file, keep the old generation intact.
- [ ] Clean up the temporary file on failure; never truncate the destination as a fallback.

TensorFold `34fbc5045` maps tensors lazily instead of eagerly retaining every shard.
MLX `3316cbec7` and `1c141875c` preserve lazy mapped sources and the original output on failed save.
Hold old generations through their last references even after the name switches on platforms that support it.
Compare cold/warm I/O, RSS, staging and device high water; logical mapped-byte size is not resident memory.
Use the [alignment checklist](hardware-caching-and-alignment.md) rather than conflating page, logical format, hardware and disk constraints.

## Bound request expansion and isolate the device

- [ ] No general pickle, model-supplied code, arbitrary plugins or imports in the serving process.
- [ ] Trusted legacy-only converters run offline with no serving credentials and restricted filesystem/network access.
- [ ] Bound body bytes, decompressed bytes, expansion ratio, entry count and nesting; enforce budgets incrementally.
- [ ] Limit image pixels, frames, channels, audio samples/duration and resulting tensor size **before** device work.
- [ ] Limit template recursion, loops and output; bind allowed functions and bound regex/grammar compilation as well as per-step work.
- [ ] Do not let fragments in separate archive members evade an aggregate limit.
- [ ] Test malformed requests with fake device calls to prove rejected paths never enqueue work.

TensorFold `9c70caf` and `e80f939` support bounded request/container budgets and aggregate accounting.
A restricted legacy reader is not a sandbox and is not the public ingestion path.
Apply backpressure before decoded media enters large pinned buffers or device memory.

On a fault threatening the worker's context, remove it from admission, stop submissions and mark its context-local KV and maps invalid.
Keep leases quarantined until backend quiescence or teardown proves no remaining access.
Restart/rebuild on a healthy worker from the validated immutable artifact, not partially committed state.
Retry requests only if their client semantics allow it; never masquerade a restarted stream as the previous one.
CPU process isolation does not guarantee that a GPU or driver reset is tenant-local.
Test the scope you actually deploy, including healthy-peer SLO and telemetry.

## Gate G20: defensive rejection and containment

The [reference validator](../../scripts/safetensors_header_fuzz.py) implements a bounded `safetensors` profile.
It validates existing files and tests defensive predicates; it does not generate malformed checkpoint files.
The `--emit-dir` receipt lists the rule cases without binary payloads.
The named cases are regression categories, not a byte-for-byte upstream corpus or a claim that the validator covers GGUF/FlatBuffers.
Use format-native validators for those formats and a separate hardened backend layout gate.

1. Require each negative rule to report its expected rejection; separately accept scalar, empty, sorted and unsorted valid descriptors.
2. Check that rejects occur before tensor allocation, payload mapping, upload or executable model code.
3. Benchmark parsing valid sharded weights and verify metadata CPU/RSS caps under bad input; set a baseline, not a throughput claim.
4. Add negative controls for mixed valid/invalid shards, no-pickle policy and expansion accounting.
5. Test worker loss, safe lease quarantine, healthy-peer continuity and model reload.
6. Record the profile, limits, valid matrix, rejected categories, runtime version and remediation for each failure.

TensorFold `a884af2fc` is upstream evidence for a 40-file corpus; these 40 rule checks are a defensive reference, not a replacement for production loader assurance.
Ship only with bounded parsing, zero untrusted executable loading and no device access on invalid plans.

### Start with a rollout checklist

- [ ] Compare the loader's accepted dtype and alignment profile with the artifact producer's supported matrix.
- [ ] Validate an accepted manifest before upgrading the serving pool; do not make serving requests trigger compilation.
- [ ] Log configuration, model revision and a non-sensitive reason code for every rejection.
- [ ] Rate-limit error metrics and detailed logging separately so rejected inputs cannot overload telemetry.
- [ ] Distinguish invalid artifacts from an unavailable loader worker in readiness and client diagnostics.
- [ ] Keep the previously validated generation if the replacement fails preflight.
- [ ] Exercise cache invalidation when the parser profile, device target or immutable artifact identity changes.
- [ ] Verify aggregate modeled and measured load concurrency under simultaneous uploads and healthy serving traffic.

Keep the accepted plan immutable after publication; changes start a new validated generation.
A successful preflight is not a permission grant for another tenant or an artifact at a different digest.
Repeat the G20 receipt when a new packed dtype, container version or device import path expands the trust boundary.
