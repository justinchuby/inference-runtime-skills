# Beyond-SOTA composite architectures

These are co-design hypotheses distilled from multiple engines, not implementations or measured aggregate speedups.
SOTA means state of the art; combine individual techniques only when their arithmetic and resource contracts are compatible.
The [novice primer](genai-perf-primer-for-novices.md) defines the base workloads and profiling metrics.

## Foundational composites

### CAPE-Spec: adaptive speculation

- Track acceptance with an exponentially weighted moving average (EMA) and measure accepted tokens per second.
- Above acceptance ~0.72, trial sequential EAGLE-3/4 with DDTree pruning; below, trial one-pass DFlash2.
- Use a draft-only vocabulary large enough to avoid out-of-vocabulary losses; 32K was too small in one edge model.
- Bypass rather than overconsume the target when concurrency reaches roughly 32 or modeled speedup falls below 1.35.
- Queue the next graph before reading the current token where dependency and cancellation semantics permit.
- Compare controllers active and frozen, because faster verification can shift the optimum.

### ZeroClone-HybridRadix: read-only verify

- Store paged global key/value (KV), bounded sliding-window (SWA) rings and recurrent checkpoints separately.
- For trees up to 64 nodes, stage one 64-bit ancestor mask per row; reject out-of-range shift counts.
- Read committed recurrent state without mutation; replay only accepted tokens after a branch is chosen.
- Maintain periodic checkpoint offsets, including semantic boundaries around removable reasoning spans.
- Verify skip/rollback parity through ring wrap and at prefix reuse.

### MassGuarded-Cascade-DSA: shared prefix, sparse tail

- Batch shared system/tool prefixes as one KV scan when positional and cache identity match.
- Keep independent normalized-attention partials as sum, maximum and weighted numerator for a common-frame merge.
- Use the absorbed latent multi-head attention (MLA) form on suitable single-query decode.
- Gate DeepSeek sparse attention (DSA) and skip-softmax by measured bytes and calibrated softmax mass.
- On hybrid models, a few global layers can carry disproportionate retrieval information; don't prune them based on overall average.

### PC-PMML: mixed mantissa matrix ladder

- Keep one weight buffer driving vector, narrow matrix, medium reduction-split, and dense tiled paths.
- Use `bsums` to hoist affine offsets, and palette-index repeated scale/bias pairs.
- Where calibrated, fuse an integer Hadamard butterfly with companion activation preparation once per row.
- Multiply independently scaled dot groups in 32-bit floating point after the matrix operation.
- Cold-sweep all row regimes. Avoid four-bit activations during decode.

### SVH-VCA: stable graph and address plan

- Convert reshapes and views into byte ranges and strides, preserving ownership and alias constraints.
- Insert lifetime-only `alloc_dep` edges before packing into planned arenas.
- Separate structural eligibility from row-count-specific kernel profitability.
- Chunk graph capture to avoid update or submission overhead (examples: at most 512 CUDA graph nodes or 128 Vulkan dispatches per chunk; calibrate).
- Audit programmatic dependent launch (PDL) waits in final assembly; no launch overlap may depend on stale reads.

### TS-SWC: symmetric transport

- Pre-round each rank's partial to the agreed wire type before collective accumulation; compare the single-rank reference with the same contract.
- Threshold small payloads by measured startup overhead, e.g. up to 256 KiB for a suitable low-latency path.
- Trial 64-byte cache-line flags, switch multicast reduction, or Thunderbolt remote direct memory access (RDMA) where supported.
- Overlap a true shared expert with network work; preserve causal order for consumers.
- Compare transfer latency, effective overlap and token parity separately.

### Elastic-Quadrant-VMM: memory placement first

- Coherent Apple: aligned file-backed read-only weights, bounded dynamic residency sets.
- Desktop integrated GPUs: verify page-cache duplication and stream to a device heap where needed.
- Noncoherent Tegra: explicit spans and cached device allocations, not fault-driven migration.
- Mobile neural accelerator: planned arenas and producer/importer-shared hardware buffers.
- Virtual memory management (VMM) reserves stable addresses and maps physical pages on demand, respecting outstanding readers.

### Fused-TQ4-DP4A: packed cache arithmetic

- Use the TurboQuant-style rotated 4-bit codec only where its quality and throughput envelopes fit.
- Decode selected tiles directly into registers; packed integer dot instructions such as DP4A sum four byte products.
- Fold grouped-query heads across row tiles and split the key range as needed.
- Invert the transform only after merging the value numerator.
- Report memory reduction independently of decoding speed; 4-bit can win capacity and lose latency.

## Chimera designs D1–D10

### D1 — ShadowHeap-MoE-Spec

Combine Magnitude's marginal saved seconds per byte with Strata's physical page donation and Basalt's residency tiers.
Mixture of experts (MoE) candidate tree width changes the number of cold experts.
If each of `m` independent rows selects `k` of `E` equally likely experts, expected union size is `E*(1-(1-k/E)^m)`.
Example: 8 rows, 2 of 16 experts each, expect about 10.5 distinct experts, not 2 nor necessarily 16.
Use measured correlated routes if the independence assumption is wrong; shrink verify trees before paging destroys throughput.

### D2 — RotAbsorb-LazyFA4

Keep the recent FP16 ring immutable to sealing until speculative acceptance settles.
Use uzu randomized Hadamard `INT8` and base-two value-scale folding for unsigned byte probability/value products.
Maintain the denominator and unsigned-value bias separately; apply one inverse transform.
Magnitude affine pre-folding may substitute for part of the arithmetic when per-head scale and bias are static.
Gate long-document quality, deterministic tie-breaking, software unpack cost and lazy scale thresholds independently.

### D3 — SubtreeWY-SemanticRadix

Use uzu subtree-masked block recurrence; never carry updates from siblings into a winning candidate.
Combine semantic boundaries from Basalt with SGLang cost-aware cache eviction.
For Strata-style model-state bridging, map compatible recurrent states via a calibrated two-sided linear map and replay a short tail.
Keep reconstructed states tagged as bridged until healed by exact recomputation.
Permit no bridge-to-bridge chain; test tool arguments and long-document KL as well as fast time to first token (TTFT).

### D4 — AssociativeSplitK-Trellis

Keep integer dot partials within overflow bounds or aggregate floats in fixed rank order with explicit rounding.
Use reversed-register trellis and bitwise low-bit unpacking to avoid table traffic on the hot path.
Persist calibration by capability/driver/row class, rotate at least four weights and twice last-level cache.
Validate under different batch peers and resident expert assignments.
Reject candidates exceeding eight times measured output perturbation caused by storage-resolution noise.

### D5 — ZeroROCm-CoopMat-UMA

On validated Vulkan targets, request the actual cooperative-matrix and subgroup features and use a single zero-accumulator helper where a driver requires it.
Use native fused operations with tested rounding when compiler lowering would otherwise rewrite a fused multiply-add.
Bound GPU waits so the operating system watchdog can recover; use cached mailboxes with appropriate acquire semantics.
Sequence non-temporal host access and fences for write-combining mappings only under the mapping's documented contract.
Combine direct storage and unified allocation policies; don't assume all AMD or Vulkan devices match a tested receipt.

### D6 — ShadowPriced-Residency-Ladder

Price live KV, tool-wait KV, experts, prefixes, model wake and adapter slots under one memory budget.
Quiesce tensor-parallel (TP) users before unmapping physical pages; preserve valid virtual addresses for captured graphs.
Bucket low-rank adapters by rank and immutable version, and bin expert work by adapter/expert when profitable.
Reclaim graph scratch and use guarded sleep/wake capacity. Select spatial coexistence only when the measured throughput gain exceeds administrative cost.
Compare against static partitioning and test reload epochs.

### D7 — CriticalPath-Agent-Fabric

Prioritize workflow dependencies and combine bounded longest-prefix matching with arrival fairness.
Hold waiting KV briefly, then offload asynchronously when the tool wait justifies it.
Resume oldest swapped work first where eviction chooses newest, preventing starvation.
Refcount copy-on-write branch cache and share prefix attention rather than cloning it. Recompute the appropriate non-prefix segments.
Keep decay or bridge heuristics subordinate to the per-token latency budget and no-cross-tenant guarantees.

### D8 — CCD-Tiled-Hybrid-Expert-Fabric

Place sparse host expert work on performance-core pools separated from the accelerator submit thread.
Span enough chiplet dies (CCDs) and memory domains to use memory bandwidth; measure barrier tail rather than counting logical cores.
Compare `host_time(rows)` and `transfer_time + accelerator_time(rows)` using observed throughput, overlaps and row padding.
Use advanced matrix extensions (AMX) for sufficiently dense work, with process feature permission and tile release.
Place compute-heavy vision on a separate capable accelerator/CPU and gather PLE rows near their owning memory.
Gate both signed byte saturation and latency under skewed expert traffic.

### D9 — ZeroCopy-UMA-NAX-Engine

Run Apple vector, narrow-matrix, split-reduction and dense kernels according to measured chip/format row crossovers.
In MoE, enable sorting if and only if grouped matrix dispatch will consume the sorted tokens; avoid the measured `[64,4E)` gap.
For quantized KV, prefer a fused tile path and measure precision truncation in matrix units, not only instruction throughput.
Shard Apple residency, renew idle dynamic allocations when warranted, and keep file-backed weights out of the wrong residency set.
Use direct reads, bounded staging and CLOCK for cold tables; CPU execution on the same UMA bus is not an independent bandwidth source.
Compose media and distributed transfers only with measured fence and coherence costs.

### D10 — Disaggregated Zero-Copy Omni & PLE Pipeline

**Intent:** keep dense image/audio compute off the decode critical path without wiring large random-gather tables or confusing cache identity.

```text
media_worker -> layout-qualified encoder -> fenced feature handoff
           -> original-position DART compaction -> language model
           -> deadline-ranked codebook predictor -> audio output
PLE IDs -> dedupe -> RAM / batched direct SSD -> CLOCK slot -> language model
```

- Treat image patches and audio frames as matrix rows even for batch size one; compare CPU AMX, GPU and neural accelerator using the full transfer and synchronization cost.
- Run DART outside the monolithic model engine. Carry the original three-axis positions, selected indices and pruning policy through the splice.
- Chain prefix hash over parent, IDs, canonical media digest, position grid, immutable adapter/model epochs and tenant salt. Separately version feature cache semantics.
- Keep media input conversion on disjoint host workers. Import shared buffers only with compatible dtype, alignment, shape, addresses and fences.
- Track owner, lease generation and last-use completion for the encoder arena. On idle expiry, reclaim only unpinned capacity; lend to expert tails and refill under contention across shape classes.
- Deduplicate PLE rows by table epoch and row, then coalesce aligned SSD spans into at most the host staging cap. Preserve duplicate output order using a reverse map.
- Grow prompt chunks from 256 tokens by at most `11/5` when previous GPU work can hide the next read. Never use this as a byte-span formula.
- Admit talker compute based on audio deadline and budget; stream priority does not preempt a running thread block.
- Validate G14: hash isolation, original three-axis positions and task fidelity, bounded memory, generation fences and time-to-first-audio tails.
- Measure cold and feature-hit turns separately; don't multiply literature speedups or credit avoided work to a faster kernel.

**Provenance:** TensorRT-Edge-LLM `2add2e29`/`e649dadc`, TensorFold #1462, uzu geometric prefill, LiteRT-LM staged leases, llama.cpp independent media worker pool, and MLX/Metal encoder traces. These components are measured independently.
