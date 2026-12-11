# Fusion compiler, three arenas and unified memory playbook

This playbook assumes a static operator topology and dynamic logical token counts. A view is an alias, not a new backing allocation.
An arena is a large allocation suballocated by offsets. Liveness is the time range during which any user can access those bytes.
An address can be stable even when physical pages and logical lengths change.

## What goes wrong in a diamond

```text
a = producer()
b = slice(a, offset=0, len=32)
c = normalize(b)
d = late_reader(a)
y = combine(c, d)
```

An optimizer replacing `slice -> normalize -> combine` cannot overwrite `a` just because the `slice` operator itself has one consumer.
The source `a` is still read by `late_reader`; its last use under the rewritten schedule may be after the original last use.
Represent aliases as `(root_id, byte_offset, strides, extent, access)`, with explicit access modes.
For `[0,64)` and `[32,96)` on different views of the same root, intersection `[32,64)` means they cannot overlap temporally if either writes.
Pending DMA or accelerator queue work extends effective lifetime to its completion event, not host submission time.

## Two-phase graph pass pipeline

1. Strip provably identity reshape or permutation chains after verifying strides and storage order (ExecuTorch #25695).
2. Select structurally eligible fusions from topology, types, alignments, stride legality, effects and single-consumer intermediate outputs.
3. Keep all intermediate outputs with another consumer; otherwise decline fusion or choose an explicitly multi-output implementation.
4. Compute byte-offset constraints for cheap slices, split/concat and views. `_cat_nop` and planned slice views (ExecuTorch #22651/#25695) disappear only when destination slices are contiguous and compatible.
5. Add lifetime-only `alloc_dep(source, fused_sink)` edges for aliases and reads remaining live after fusion (llama.cpp #27301).
6. Pack intervals per memory tier and validate resulting overlap against rooted aliases.
7. Preserve original operation order as the logical compute order. Interleave independent fork/join reservations within a proven schedule to improve peak memory, then restore original order for kernel matching.
8. Select the actual `try_fuse` kernel by runtime token rows, supported format and shape restrictions; never mutate capture topology or reservation geometry to decide profitability.

llama.cpp #29986 made structural fusion independent of runtime batch/ubatch; tiny runtime variations should not trigger reserved buffer moves.
llama.cpp #34163 guards every elided intermediate `use_count == 1`, including checks after view normalization.
MLX #4953 uses byte-scored horizontal fusion and cycle checks. Shared input alone is not proof two siblings may exchange producer/reader ordering.
For horizontal fusion, include WAR (write-after-read), RAW (read-after-write) and WAW (write-after-write) access conflicts, plus independent side effects.
For vertical fusion, capture all producer outputs that still escape; do not make a branch disappear by counting only visible consumers of a view.
Use compile-time element-to-location mapping for strided subexpressions, not raw offset subtraction for transpose.

```text
for node in original_schedule:
    for read in node.reads:
        lifetimes[read.root].extend_to(node.completion)
    if node.is_fused:
        for root, until in node.explicit_alloc_deps:
            lifetimes[root].extend_to(until)
pack_by_size_and_alignment(lifetimes, memory_tier)
assert_no_live_range_overlap_except_authorized_aliases()
```

The planner should handle zero-size views and sub-byte formats without inventing alignments; coalesce only contiguous byte ranges.
uzu's Metal hazard tracker demonstrates dispatch-level byte range validation across one encoder; use explicit metadata, not guessing from argument position.

## Four-level normalization ladder

RMSNorm divides each element by the root mean square of its row plus a numerical stabilizer.
For width `H`, residual `r`, learned scale `w` and stabilizer `eps`, emit `z_i = r_i*w_i*rsqrt(sum(r_j*r_j)/H + eps)`.
Use an accumulation precision that can hold `r*r` without overflow and preserve the selected eps placement.
`M` rows, `H` columns and `s` bytes per activation yield `M*H*s` B per full external tensor pass.
Example: 64 rows x 4,096 channels x 2 bytes is 512 KiB; five avoided trips save 2.5 MiB of traffic before cache effects.

### Level 1: residual add + RMSNorm + scale

- Read `x` and residual once, form `r=x+res`, emit the live residual if downstream nodes need it, and normalize+scale from registers or shared static RAM (SRAM).
- Preserve both former externally visible outputs when replacing an unfused graph. Do not equate fewer writes with permission to omit `r`.
- llama.cpp #28024/#29393 reports +4.2–4.8% end-to-end.
- `ggml-cpu` audited fusion covered F32 RMSNorm+multiply, not residual add or BF16; compare an explicit SIMD (single instruction, multiple data) path like SGLang/vLLM `add_rmsnorm`.

### Level 2: norm + companion quantization + optional FWHT

- Prepare low-bit activations and scales while `z` is resident in registers. Use fused fast Walsh–Hadamard transform (FWHT) only where the consuming projection expects the rotated basis.
- Q8_K companion encoding can cache `bsums` per group; FP4 uses block scaling; keep separate physical layouts for each consumer contract.
- Share the resulting `Q/K/V` or `gate/up` input preparation when all consumers agree on layout.
- FlashInfer #2233 reported a 1.74x fused route (~4.4 us vs ~7.6 us), reducing the conversion crossover `M_act*` from 4–6 to roughly one row in the study.
- TensorFold `8eb95ea2` fuses an eight-warp transform and shared gate/up input.

### Level 3: query/key normalize, scale, RoPE and cache scatter

- Normalize individual heads, apply rotary position embedding (RoPE), resolve the view offsets and scatter into cache pages.
- Encode FP8 (eight-bit floating point) only after position transformation on the declared tensor. Some kernels also encode query tiles.
- Validate page generation, logical position, ragged extent and use counts of **all** elided intermediates.
- FlashInfer #1924 reported 0.178 to 0.031 ms (~5.7x) for its fused path; do not apply that result model-wide.
- llama.cpp #26767/#34163 and TensorRT-Edge-LLM `e649dadc` use related fusions.

### Level 4: Sinkhorn `mHC` vs. 4-stream Gated Residual (`GR`) mixing

- Distinguish **Sinkhorn `mHC`** (`DeepSeek-V4` Single-Pass `mHC`, `GLM-5.3-Flash` & `ERNIE-5.5` 20-step `[4,4]` alternating row/column Sinkhorn normalization) from **Gated Residual (`GR`)** (`Qwen4-35B-A3B` and `Qwen3.8-Flash-Next` 4-stream gated mean read + gated per-stream injection, with no Sinkhorn matrix despite `hc_count=4` config or `hc` kernel filenames).
- Keep repeated tiny Sinkhorn `mHC` mixing operations in registers and declare which normalizations may be algebraically reordered (`llama.cpp #26578` addressed ~32% of profiled decode operation time on Strix Halo by collapsing the small Sinkhorn chain).
- TensorFold `ee13555c` wide shared-memory 4-stream `GR` readout on `FlashNext` is a different regime: gate at `M>=768` as a starting point, with −40% at 3,072 rows and +12.5% time at 256 in the measured case.
- Measure occupancy and shared-memory pressure; more shared reuse is not always faster for narrow decode.

## Three arenas, no hot-loop malloc

| Arena | Contents | Owner |
|---|---|---|
| Metadata | Instruction tape, headers, indexing arrays, dependency info | Loaded or compiled model |
| Planned | Long-lived states and disjoint activation intervals | Runtime session or shape-capacity bucket |
| Temporary | Operator scratch and delegate workspace | Reset per op/stream only after completion |

Use memory IDs to identify levels: e.g. accelerator SRAM vs external DRAM, isolated CPU scratch vs pinned upload.
Compile by decreasing allocation size or aligned intervals as appropriate; measure fragmentation and allocate hot/cold regions independently.
Probe no-allocation worst-case graph shapes, then reserve once per supportable capacity. For dynamic growth, define a bounded operational fallback.
Use a capped set of prefill shapes, e.g. 128/256/512/1024, plus dedicated one-row and verify variants sharing one weight blob.
Page snap can reduce pad waste; measure real request histograms. LiteRT-LM reports under 8% in a cautious bucket configuration.
Track per-stream arenas separately if downloads overlap encoders. Interleave reservation so the first stream cannot exhaust the shared planned pool.
After setup, allocation counters around `execute` should remain zero over changing logical row counts.

## Streaming load, dedup and COW safety

Resident high water should be approximately final weights plus bounded windows plus allocator overhead, not final copy plus file cache plus intermediate repack.
Map/read 4–16 MiB immutable source windows, repack directly into final device layout, fence transfers, and drop only source pages no longer used.
`MADV_DONTNEED` can discard copy-on-write (COW) private dirty pages. Keep modified metadata in a distinct mapping and never advise it as immutable.
LiteRT-LM `df33afed`: private patched tensor dimensions silently re-faulted as 4099/1031 placeholders after page eviction.
Compute metadata `(byte_len,sha256)` dedup across vision, audio, text and draft submodels, then check data equality or use a trusted content-addressed store.
Make refcounts, ownership and deallocation intentional; don't release an aliased source early. Discard CPU fallback copies only when all subgraphs truly delegate.
LiteRT-LM `2326a617` saved 3.0 GB; TensorRT-Edge-LLM `cc7118bd` active-span registration and repack avoided multiple weights copies.
The 1.02x RSS target is plausible only when the extra window and transient allocations fit 2% of weights; e.g. 8 MiB over 4 GiB fits, over 128 MiB does not.

## Four UMA quadrants

Unified memory architecture (UMA) can share physical DRAM while allocation, caching and synchronization still differ.

| Quadrant | Preferred path | Trap |
|---|---|---|
| Q1: coherent Apple | 16 KiB-aligned immutable file-backed memory where viable; `bytesNoCopy`; capped first-fit dynamic `MTLResidencySet` (<=32); measured idle renewal ~100 ms | Monolithic wired set; adding file-backed `mmap` buffers to dynamic residency sets |
| Q2: non-Metal integrated desktop/server | File stream to device heap, platform residency budgeting, explicit virtual allocation as available | Duplicate page-cache and GPU aperture backing; snooped pinned host weights; unbounded OS graphics budgets |
| Q3: embedded noncoherent Tegra | `cudaMalloc` plus chunked reads/active-span `cudaHostRegister`, cached device memory, explicit virtual KV mapping | Fault-driven `cudaMallocManaged` migration and coherence stalls |
| Q4: mobile accelerator | Greedy three arenas, handle import via `AHardwareBuffer` / DMA-BUF, completion fences | Unverified shared format, duplicate fallback weights, COW metadata eviction |

MLX #4211 reported 56.3x recovery from a pathological monolithic set; #4883 excludes certain mapped buffers from residency tracking.
Desktop integrated examples include Strix Halo, Intel integrated and GB10; probe before applying a fixed mapping policy.
On the Tegra path, separate small pinned metadata from bulk traffic and measure both active registration latency and host high water.
For mobile, role-keyed compiled binary caches are separate from physical resident memory. LiteRT-LM reports about 30x cold start on one cached run, not 30x decode.

## Lazy graph and qualification

### Prove planner constraints before benchmarking

Represent every range as half-open and each completion as a topological live end after its final reader.
Sort by buffer root to detect conflicting relative extents before absolute packing, then by arena address to check newly introduced overlap.
Use a topological test fixture where an elided output has two consumers but one is a metadata-only identity view.
The planner should check the ultimate reader, not misclassify removal as safe by counting only the identity node.
Create a second fixture where two branch blocks run concurrently and one kernel publishes a result early through a captured graph.
An early address reuse that writes zeros can pass single-stream correctness; use a delayed reader and poisoned storage to make it fail.

| Check | Evidence |
|---|---|
| Alias preservation | Validate root, aliased extents, offsets and fallback for nonconstant strides |
| Allocator liveness | No illegal overlap under legal execution orders; no async reuse before fence |
| Residency | Separate file-backed, wired, pinned and device-private accounting |
| Weight lifecycle | Same content hash and correct ownership after dedup, repack and eviction |
| Graph cache | Hit/miss and compilation time at stable capacity, rebuild only at genuine capacity change |

Treat initialization and execute as distinct measurement phases; cold-load improvements should not hide dynamic allocations during decode.
When no counters exist for a device, report memory uncertainty and bound with controlled allocation traces rather than claiming exact absence of leaks.

Evaluate and `detach()` reusable key/value or recurrent state arrays so retaining state does not retain previous operation tapes.
Bound live dependency traversal and key compiled plans by backing capacity/stride/dtype and semantic flags, not each token slice length.
Pass runtime actual extent into the plan and test masked padding at the capacity limit. MLX #5061 reports ~106x for the measured replay/plan path.
Trace interval-union time, per-phase RSS/working set, page faults and actual scratch allocations.
Check arena interval overlap and numerical parity on random diamond graphs, multiple consumers, aliased branches, offset views and async completion reorder.
Require a `test-fusion.cpp`-style fused inventory, the alternative fallback path, and correctness when each adjacent guard is toggled independently.
Compare cold staged load and post-idle re-entry against the target memory budget, then qualify end-to-end phase latency.
