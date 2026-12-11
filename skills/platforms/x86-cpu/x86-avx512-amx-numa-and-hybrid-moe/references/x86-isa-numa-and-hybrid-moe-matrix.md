# x86-64 CPU inference: engineering reference and cookbook

Companion to [the skill](../SKILL.md). This guide distinguishes shipped mechanisms, measured receipts, estimates, and proposed combinations.
Units: B is bytes, KiB/MiB/GiB are binary units, and GB/s denotes decimal gigabytes per second. Rates and ratios below are specific to the stated regime.

## 1. Make a roofline and choose an instruction set

Matrix multiply uses `X[M,K] * W[N,K]^T -> Y[M,N]`; `M` is rows sharing weights, not automatically total tokens in a request.
A general matrix-vector multiply (GEMV) has one input row; a general matrix-matrix multiply (GEMM) has multiple. Count two operations per multiply-accumulate (MAC).
At `M=1`, a cold weight sweep of `7168*2048*0.5625 = 8,257,536 B` costs `35.9 us` at `230 GB/s`; adding lanes or tiles only helps if useful compute or cache bandwidth is the bottleneck.
The source model estimates `~35.8 us` for all x86 tiers on this Sapphire Rapids panel, against at most `6.1 us` of compute. It is an analytical roofline, not a new measurement.
At `M=32` the ideal Q4_K weight-only arithmetic intensity rises from `3.56` to `113.78` operations/B. Include scales, scratch, output and key/value (KV) traffic for real intensities.
For one cold streamed weight sweep, `t >= max(bytes/achieved_BW, operations/sustained_rate)`. Profile measured bytes and time rather than assigning prefill's rate to decode.

### ISA matrix

`ISA` means instruction set architecture; `AVX` is Advanced Vector Extensions; `VNNI` is vector neural-network instructions; `VBMI` is vector byte manipulation instructions.
`VEX` is the encoding used by 256-bit AVX-VNNI; `EVEX` adds mask registers and extended register numbers. AVX-512 vector length (VL) permits its instructions at 128/256 bits.
`YMM` and `ZMM` are 256/512-bit vector registers. `BF16` is bfloat16; `FP32` is 32-bit float; `FMA` is fused multiply-add.

| Target | Integer math | Float/table math and practical gate |
| --- | --- | --- |
| Skylake-X / Skylake-SP | AVX2 or AVX-512 byte/word (`BW`) pairwise byte dot; no VNNI | FP32 FMA, 16-entry lane-local table; heavy 512-bit license can drop frequency to about `0.8x`. Favor narrower short calls. |
| Cascade Lake | Adds AVX-512 `VPDPBUSD` | A nominal `2x` lane increase at `0.8x` clock is at most about `1.6x` compute, not `1.6x` decode. |
| Ice Lake server | AVX-512 VNNI, VBMI and VBMI2 (second VBMI extension) | Cross-lane tables and bit-field extracts; measure its smaller frequency penalty. |
| Sapphire/Emerald Rapids | AVX-512 VNNI, AMX-INT8 | AVX-512 BF16 and AMX-BF16; on-chip tiles with their own state. Verify exact CPU features and OS permission. |
| Granite Rapids (Xeon 6 P-core) | AVX-512 VNNI, AMX-INT8 | AMX-BF16 and AMX-FP16 on supported SKUs; no native AMX-FP8 on standard Granite Rapids. |
| Alder/Raptor Lake | VEX 256-bit AVX-VNNI `VPDPBUSD` on eligible hybrid clients | No AVX-512 requirement. Performance (P) and efficiency (E) cores need different work placement. |
| Arrow/Lunar Lake | Optional AVX-VNNI-INT8 `VPDPBSSD` computes signed-by-signed directly | Still select by CPU flags and enabled state; no generic desktop AMX fallback. |
| Zen 4 / Genoa | AVX-512 VNNI; 512-bit instructions execute in two 256-bit halves | EVEX-256 already has 32 vector registers/masks. `ZMM/YMM` MAC rate `~1.0x`; choose ZMM for wider byte tables when useful. |
| Zen 5 / Turin, Granite Ridge | Full-width dual 512-bit datapaths on those parts; `~2.0x` width-only rate | AVX-512 BF16/VBMI, no AMX; mobile/dense variants are not assumed to have those same pipes. |

Illustrative budget in MAC/core cycle: AVX2 pairwise `32`, AVX-VNNI YMM `64`, full-width AVX-512 byte dot `128` (`64` on Zen 4 in the advisor), AMX INT8 `1024`, AMX BF16 `512`.
These are lane/port estimates; measure dependent and independent dot loops, vector clock, staging bytes, and memory roof separately.
On Zen 4 RustingStrata's Q2_K switch to a 256-bit VL variant moved `27.7 -> 21.6 ms`; a native compiler build improved further. That is not a pure width experiment.

### D1a: Granite Rapids MRDIMM and AMX-FP16

[Intel Xeon 6 platform data](https://cdrdv2-public.intel.com/859022/intel-infographic-xeon-6-amd-comp-architecture.pdf) gives up to 8,800 MT/s with supported multiplexed-rank DIMMs (MRDIMMs).
Twelve populated 64-bit channels imply `8,800e6 * 8 * 12 = 844.8 GB/s` raw per socket; this is neither sustained traffic nor available per NUMA node.
Record exact SKU, DIMM population/speed, SNC mode and page placement; measure each node and the aggregate with the same worker layout as the engine.

| Numeric contract | Probe and inspect |
| --- | --- |
| AMX-INT8 | Require `AMX_TILE`, `AMX_INT8` and OS tile permission; inspect `TDPBSSD` or the correctly signed variant, with INT32 accumulation. |
| AMX-BF16 | Require its feature bit and tile state; inspect `TDPBF16PS` with FP32 accumulation. |
| AMX-FP16 | Require `AMX_FP16`, compiler support and tile state; inspect `TDPFP16PS` (FP16 inputs, FP32 accumulation). |
| FP8 weights on GNR | Decode the specific FP8 format and scales in software to BF16/FP16 (arithmetic or LUT unpack), then use the corresponding AMX instruction. Include conversion, expansion and warm/cold pack costs. |

With SNC-3 enabled on an eligible socket, confirm three NUMA domains per socket in the OS topology, not a presumed node-number ordering.
Compare page interleave across those nodes for dense, balanced multi-node readers against node-local expert shards populated by their own pinned workers.
Interleave distributes channel demand but can make a single shard read remotely; local placement can also lose if routing skew saturates one node.
Include replicated hot experts as a separately costed option, and check pages after first touch and under load.

Let `L` and `R` be concurrently measured GPU+link and CPU cold-miss rates in experts/s.
If the CPU is DRAM-limited, increasing `R` with MRDIMM lowers the GPU fraction `L/(L+k*R)` at fixed positive `L,k`.
Illustration: `L=40`, `R=20 -> 30`, `k=1.2` changes the fraction from 62.5% to 52.6%; refit `k` and check step p99 before moving experts.
The DRAM/AMX ridge for a weight-only cold scan is `M_roof = b*F_amx/(2*BW_sustained)` (`b` bytes/weight, `F_amx` ops/s); more bandwidth lowers it at fixed compute.
The actual vector-to-AMX dispatch knee `M*_AMX` is a latency intersection including tile setup, pack/unpack, NUMA and useful row occupancy, so it need not move in the same direction.
Sweep `M=1,2,4,8,16,32,64` and routed bins with four cold rotating panels totaling at least twice LLC; measure both FP16 conversion strategies separately.
Retain the vector fallback if the apparent AMX win is warm-only, hurts p99 under GPU/link load, or fails the same-layout scalar oracle.

### Safe byte arithmetic and codebooks

`VPMADDUBSW` (`_mm256_maddubs_epi16`) multiplies `u8*s8` and adds pairs with a signed 16-bit clamp at `[-32768,32767]`; `VPMADDWD` widens the next pairwise sum.
Use `2*127*127=32258` as the admissible same-sign pair bound for the sign-transfer path; `2*255*127=64770` for a full biased activation is unsafe with that instruction.
`VPSIGNB` (`_mm256_sign_epi8`) can transfer activation signs to weight bytes and turn activations into unsigned magnitudes. Negating weight `-128` wraps; do not silently clamp an already calibrated model to fix it.
`VPDPBUSD` (e.g. `_mm256_dpbusd_avx_epi32` for VEX, `_mm256_dpbusd_epi32` for EVEX) does four byte products into signed 32-bit lanes with no narrow saturating intermediate.
Hoist `128*sum(w)` on packed columns/groups; `xor 0x80` on the activation byte is the bitwise `+128` encoding. Subtract compensation before scale and prove accumulators and compensation fit.
`VPDPBSSD` removes this bias for supported signed-byte-dot targets. Alternatives for legacy ISA include proven narrow ranges or widening; a biased `u8` dot is not safe on every `maddubs` leaf.

| Encoded weights | Unpack/layout | Why |
| --- | --- | --- |
| Q4_0 / Q4_K, linear four-bit codes | Low nibble mask `&15`; shift then mask for high nibble | No lookup or expanded tensor. Q4_0 and Q4_K have different metadata. |
| IQ4_NL / IQ4_XS / MXFP4, nonlinear/microscaled codes | `VPSHUFB` (`_mm256_shuffle_epi8`), replicate 16 entries in each 128-bit lane | Tiny byte tables already fit AVX2. For BF16 results SGLang uses `VPERMW` word permute with preconverted values. |
| HY4 and larger tables, 17–64 entries | Full ZMM `VPERMB` (`_mm512_permutexvar_epi8`); AVX2 splits tables then blends | One cross-lane lookup; EVEX-256 only reaches 32 entries. |
| Selected FP8-to-BF16 codecs | Two-table `VPERMI2B` (`_mm512_permutex2var_epi8`) for up to 128 byte entries, or exponent/denormal bit arithmetic | KTransformers and SGLang use different conversions; preserve the source format's semantics. |
| Q2_0 and uneven fields | `VPMULTISHIFTQB` (`_mm256_multishift_epi64_epi8` with VBMI+VL) extracts bytes at indexed bit offsets within each 64-bit word | Q2_0 uses four 2-bit fields per byte; shift/mask fallback. [#26348](https://github.com/ggml-org/llama.cpp/pull/26348) gained `3.00–3.64x` with both unpack and dot. |
| TQ1_0 / TQ2_0, ternary | Five trits per byte for TQ1_0 (`3^5=243`); fixed-point `(3*b)>>8` digits. TQ2_0 uses two stored bits and masks. | [#8151](https://github.com/ggml-org/llama.cpp/pull/8151): AVX2 `70.31 / 141.83` FP32-equivalent GB/s, Q4_K `64.17`; bandwidth unit here is not physical bytes. |

### Activation companion layout

| Weight trait | Activation block | How to consume it |
| --- | --- | --- |
| Q4_0, IQ4_NL, MXFP4 | `Q8_0 = {fp16 d; s8 qs[32]}`: 34 B | Scale the integer dot. |
| Q4_1, Q5_1 | `Q8_1 = {fp16 d, d*sum(qs); s8 qs[32]}`: 36 B | Reuse stored scaled activation sum for a weight offset. |
| K-quants | `Q8_K = {f32 d; s8 qs[256]; s16 bsums[16]}`: 292 B | One stored signed sum per 16 codes; reuse across output weight rows. |

For asymmetric weight `w = dw*s*q - dm*m` and activation `a = da*u`, compute `dw*da*s*sum(q*u) - dm*da*m*sum(u)` per group.
The activation sum is shared, not the row-specific minimum `m`. Forming all 16 sums from scratch costs `16*(16-1)=240` scalar adds.
Q4_K needs eight 32-code sums: combine stored adjacent pairs with one vector horizontal add (`VPHADDW`), then use `VPMADDWD` on minima/sums; `248-8=240` scalar-equivalent additions avoided per output row.
Q2_K uses the 16 sums directly; accumulate minimum corrections outside the nibble inner loop. [#1684](https://github.com/ggml-org/llama.cpp/pull/1684) is not an isolated `bsums` speed ablation.
The audited stock Q8_K converter uses a signed maximum-magnitude scale (`-127/max`), with sums computed after rounding; don't swap quantizers across traits without checking signs and tails.

## 2. Pick a weight layout and matrix microkernel

Stock, persistent `CPU_REPACK`, and AMX are distinct buffer traits, not unconditional steps of one dispatcher. A persistent trait can take ownership before generic dispatch.
Default ordinary CPU forward tests transient tiling and eligible tinyBLAS/stock leaves; shape compatibility, stride and scratch allocation are part of acceptance.

### Eight-row resident packing and transient level-2 (L2) panels

- `CPU_REPACK` stores `[N/8][K_blocks][packed_block]`: eight bytes from each of eight output rows form one contiguous 64-byte payload stripe for the relevant x86 trait.
- Q4_0 may flip the stored nibble sign bit at pack time; Q4_K rearranges scales and minima too; IQ4_NL retains byte lookup indices. Do not assume a generic x86 resident Q8_0 trait here (the AMX weight buffer has one).
- Bounds: retain compact originals only if needed, stream the pack, publish after each completed panel, and route nonaligned output widths to a correct tail/fallback.
- Repack Q4_K examples: `1.54–1.66x` prompt throughput but `0.98x` decode; MXFP4 `1.20–1.23x` prompt and `1.14x` decode. Repack launch cost and bandwidth ceilings differ.
- Transient tiled path: two `256x256` byte panels = `128 KiB`; `256x256` FP32 accumulators = `256 KiB`; put panels, scales, minima and sums in a `512 KiB` aligned worker slot.
- AVX-512 byte kernel uses logical `16x16` microtiles; physical activation order `[k/4][row][4]` lets a ZMM load feed 16 rows against each broadcast 4-byte weight quartet.
- Narrow `M=8..16` path can use `K_extent=768`: take a compatible multiple of 256 below `31 KiB/(16+max(16,M))` and scratch limits; shrink until compatible with full `K`.
- Transpose output in `16x8` store blocks or scatter through per-route row pointers. Split routed work by expert and at most 64 output rows per work item in the audited path.
- [#27851](https://github.com/ggml-org/llama.cpp/pull/27851): `3.55–7.04x` stock at large square shapes; some `M=64` cases barely improve, and `M=1` forced is about `0.8x`. Eligibility starts at `M>=8`; measure the usual `32..64` profitability region.
- Historical [#27402](https://github.com/ggml-org/llama.cpp/pull/27402) unpacked `8x256` IQ codebook weights, integer subblock scales and `128*sum(w)` correction; its `3.39–8.42x` dense and `1.90–3.54x` routed prompt examples at microbatch 512 are not the current path's benchmark.

### AMX tiles and BF16 vector fallback

AMX is Advanced Matrix Extensions: eight `TMM` matrix registers, each up to 16 rows of 64 B; `LDTILECFG` loads a 64-byte palette for this thread.
`TDPBSSD` handles signed byte tiles, `TDPBUSD` unsigned-by-signed byte tiles; both accumulate signed 32-bit integers. `TDPBF16PS` multiplies bfloat16 pairs into FP32, `TDPFP16PS` the analogous FP16 tile on supported CPUs.
For a logical `16N x 64K` INT8 panel, store `[K/4][N][4]` (`16*64=1024 B`), each physical tile row 16 adjacent output quartets; BF16 uses `[K/2][N][2]` at 32 reduction values.
The audited llama.cpp leaf uses a type-specific dense `32x32` output panel (two A tiles, two B tiles, four C accumulators), `K=32` bytes at the ordinary 16-by-16 microtile level, and local expansion of low-bit formats.
Packed scales and offset corrections are applied per quant group. Never run across a group boundary with a single untagged accumulator; a K=64 W4A8 design uses whole 64-value groups.
Eligibility in llama.cpp: dense `MUL_MAT` only, compatible host float activation and stride/alignment, Q4_0/Q4_1/Q8_0/Q4_K/Q5_K/Q6_K/IQ4_XS. BF16/IQ4_NL are not AMX-buffer formats in that audit.
KTransformers and SGLang pack expert groups with AMX or batch-reduce GEMM (BRGEMM); the latter's audited build requires AVX-512F (foundation), not a generic AVX2 binary.
The prepacked modeled tie is `M*=2`; a staged leaf may reach `M*=3` and first win at `4`. vLLM INT8 uses `M>3` in the cited leaf, SGLang BRGEMM `M>4`; calibrate per workload.

```text
cpu = discover_cpuid_and_xstate()           # independent feature predicates
if compiled_tile_leaf && cpu.tile && accepts_weight_layout &&
   fitted_tile_gate(actual_rows) && linux_request_arch_prctl(0x1023, 18):
    enter_per_worker_palette(palette)       # program only if different or not valid
    try: run_pack_tile_and_scale()
    finally: tilerelease_and_invalidate_palette()
else:
    run_compatible_vector_or_wide_scalar_leaf()
```

Check `CPUID` (CPU identification), `XGETBV` (read extended control register `XCR0` when supported), and OS permission. AVX needs `XCR0&0x6 == 0x6`; AVX-512 needs `0xe6`; tile config/data use bits 17/18 and platform-specific enablement.
Linux `ARCH_REQ_XCOMP_PERM` (`0x1023`) requests extended tile-data feature 18 (request once per process, validate worker use); don't issue a tile instruction merely because CPUID advertises it.
`XSAVE` saves extended CPU state. Dirty tile data can add `8 KiB` (`~10 KiB` total save area); release at the end of the tile phase, before waiting, and invalidate the thread-local configuration.
llama.cpp's audited implementation caches `LDTILECFG` but doesn't release; KTransformers and vLLM attention provide examples of release. vLLM's micro-GEMM reload overhead is not a measured universal cycle count.
vLLM's `amx_fp8` selector checks `CPUID.(EAX=0x1e,ECX=1):EAX[4]` (extended AMX FP8 enumeration) separately; recognition is not proof a given dtype/op selects an FP8 tile. Keep generic AMX permission and dispatch constraints separate.
[vLLM #49640](https://github.com/vllm-project/vllm/issues/49640): Gated DeltaNet (GDN) causal convolution was gated on AMX but used `_mm512_dpbf16_ps` (`VDPBF16PS` BF16 vector dot), needlessly excluding Zen 5 Turin; its reporter found roughly `9–10%` throughput difference on that fixture.

### Float tinyBLAS and attention epilogues

- tinyBLAS uses a `4x6` vector-register block with 32 registers (24 accumulators), `4x3` with 16. Native `VDPBF16PS` handles 32 BF16 values per ZMM strip; other leaves widen and use FMA.
- [#10714](https://github.com/ggml-org/llama.cpp/pull/10714): Zen 4 BF16 prefill `0.95x` at 2 rows, `1.50x` at 16, `2.64x` at 512; decode `2.52 -> 2.52 tokens/s`. Not an isolated AVX-512 or AMX result.
- [#29806](https://github.com/ggml-org/llama.cpp/pull/29806) masks or zero-pads the last K strip: `2.18–2.42x` odd-K GEMM, `1.14–1.29x` tested CPU projector; do not read past allocation with an unmasked vector load.
- `VCVTPH2PS` converts packed FP16 to FP32 through F16C (half-precision conversion extension), avoiding the 256 KiB table fallback. `VSCALEFPS` applies a power-of-two factor to an exponential polynomial after range reduction; preserve scalar and non-finite tails.
- Stock CPU FlashAttention computes stable softmax and values without a full score matrix. Two `simd_gemm` calls per tile score `Q*K^T` and then `P*V`; update row maxima, sums and FP32 output, not rounded partial softmaxes.
- Tile `64 Q x 64 KV` means only 16 KiB FP32 scores per tile; microkernels `4x4` vector accumulators (AVX-512) or `6x2` (AVX2), with masked output tail. Audited path needs float queries, compatible F16/F32 K and V, and `Q>=64`.
- Decode splits long KV ranges when fewer heads than workers: `partials[head][worker]={max,sum,value}`; merge by rescaling each partial using `exp(partial.max-global_max)`. Audited guard includes single query/batch, at least 512 entries, contiguous ranges, nonquantized K/V.
- [#19209](https://github.com/ggml-org/llama.cpp/pull/19209) chart shows about `1.5–3x` at 32K and 64 threads; short contexts can lose. Low-bit companion-query attention is a different vector leaf.
- [#19012](https://github.com/ggml-org/llama.cpp/pull/19012) tiled attention prefill example `3.87–4.39x` at depth 16K versus about flat at depth zero; FP32 V accumulation [#29810](https://github.com/ggml-org/llama.cpp/pull/29810) is an accuracy change.

## 3. Pure CPU routed experts and graph fusion

MoE means mixture of experts: each token chooses `k` small networks from `E`. Balanced mean rows is `M*k/E`; actual bins are skewed; use actual counts.
`MUL_MAT_ID` counts/routes into expert-local lists, quantizes each distinct source row once for the current companion type, skips empty experts, and scatters by `(token,route_slot)`.
It directly addresses `weight_base + expert_id*stride` without copying whole experts; repack/tiled activation gathers are not necessarily zero-copy. Clear invalid routes and test identical logits/ties.
The ordinary llama.cpp scheduler uses the full thread team on each expert in turn; dynamic chunks use separate cache-line counters. Avoid calling that design concurrent CCD-local expert scheduling.

| Naive intermediate | Better ownership | Worked size |
| --- | --- | --- |
| `ic1[M*k,2I]` gate/up; `ic2[M*k,I]` activation | One expert owner loops tiles and consumes activation immediately | `4096*8*2048*2*3 = 384 MiB` buffers, up to `768 MiB` round trip (`~805 MB`) |
| Per-thread product `[BLOCK_M,I_tile]` | `16..32` rows and `I_tile=256` values; fuse SiLU (`x/(1+exp(-x))`) and product by vector strip | At 32 rows, BF16 product is `16 KiB`; simultaneous gate/up and packed scratch are extra and must fit |
| Accumulator `[BLOCK_M,H]` | Own FP32 hidden-output slice and apply the down weight for each `I_tile` before reuse | At `32x4096` it is `512 KiB`; at `32x7168`, `896 KiB`; use row/column tiling when L2 is smaller |

The `+90%` DDR5 double-data-rate memory overhead is the report's Qwen3-30B-A3B modeled ratio (`I=768`, about `0.30 GB` extra versus `0.34 GB` weights), not the ratio for every example.
Fuse gate/up, in-register SiLU multiply, then down without globally materializing `ic1`/`ic2`; preserve the group's quantization scale and round point when requantizing for a byte dot.
Reduce `I` slices in a fixed order if split across owners, or avoid cross-owner partials in the first place. Final route-weight combine is fixed top-k order, FP32 unless the model contract differs.
Output-slice tiling can require repeated gate/up if implemented literally; choose tiles with shared intermediate ownership or price that work. L2 residency is a working-set target: include weight micro-panels, scale metadata, competing threads, and hardware counters.
**Norm target:** existing ggml-cpu F32 `RMS_NORM+MUL` misses residual ADD, BF16 and companion quant. Keep residual in a row-local buffer or registers, reduce squares first, normalize/scale second, emit codes/sums directly; do not imply two reductions can happen before their inputs exist.
**Router target:** existing GPU-oriented `TOPK_MOE` [#25267](https://github.com/ggml-org/llama.cpp/pull/25267) is not CPU fusion. Combine router GEMV, stable softmax or sigmoid group top-k, masks/bias, deterministic tie handling and counting-sort histogram.
Save separate full-team wakes and tensor passes instead of skipping model math; validate top-k order, renormalized weights and exact route histogram versus baseline.

## 4. Place memory and threads before changing arithmetic

A Core Complex Die (CCD) has its own shared last-level cache; AMD's Global Memory Interconnect (GMI) joins it to the input/output die and memory controllers.
With `345.6 GB/s` measured-effective or assumed socket read bandwidth and `60 GB/s` per link, span `ceil(345.6/60)=6` of 12 Genoa CCDs. At the raw 460.8 GB/s spec the calculation is eight; measure, don't mix numerator regimes.
Two such CCDs cap near `120 GB/s`; a larger local L3 cache helps hot experts/KV fitting there, not a cold streaming sweep.
On Intel, Sub-NUMA Clustering (SNC) partitions mesh/cache/memory; AMD NUMA Per Socket (NPS) partitions the socket. At four nodes, random pages give about 75% remote reads.
Use `mbind(MPOL_BIND)` (Linux memory placement policy), first touch by owners, node-sharded weights and per-node teams; avoid assuming mapping-file residency follows affinity.
Benchmark disabling kernel NUMA balancing (`numa_balancing=0`) only on a host whose locality is explicitly managed. Confirm actual pages and read bandwidth, not just configured masks.
Count physical cores, shared L3 sets, node distance and hybrid performance classes, intersected with the allowed CPU set; `CPUID 0x1a` core-type counting does not pin threads.
One worker per physical performance core in latency-critical barriers: exclude simultaneous multithreading (SMT), E-cores and slower Zen-c cores; isolated slower cores can handle dynamically chunked prefill or background media when measured.
Strata measured `67 GB/s` for spread across eight logical slots on four physical cores versus `146 GB/s` for fifteen distinct cores. Compare equal physical masks when isolating SMT effects.
Reserve a host/driver core and a disjoint submit core per active GPU as a starting layout. Strata's colliding CPU vision/MoE pin went from `10.1 s` to `74–193 s`; leaving cores idle on one pool can improve total service.
Tuning on one audited host, I/O memory management unit (IOMMU) pass-through (`iommu=pt`) increased transfer bandwidth from `7.7–9.2` to `12.3 GB/s`; never trade device isolation away silently or infer that it repairs poor memory placement.

```text
publish_thread_partials()
if local_barrier.arrive_and_elect_leader():       # one cache line per CCD
    global_leader_barrier.arrive_and_wait()
    local_release.store(generation, release)
else:
    wait_for_generation(local_release, acquire)
```

A flat sequentially consistent arrival counter moved one line across 94 workers at `~80 ns` each (`7.5 us` modeled); hierarchical local groups plus 12 leaders model `~1.1–1.5 us`.
Use `PAUSE` (`_mm_pause`, a spin hint), deadline-based `UMWAIT`/`TPAUSE` on supported Intel WAITPKG, `MONITORX`/`MWAITX` on supporting AMD, or a futex (kernel-assisted wait). Never rely on the same iteration count as a time budget on different CPUs.
llama.cpp [#32378](https://github.com/ggml-org/llama.cpp/pull/32378) parks the idle pool after split-backend compute; `46–91%` process CPU time reduction there is not a per-barrier speedup. Keep generation counters and unrelated work counters on separate lines.
Socket tensor parallelism (TP) shards each expert's intermediate width; expert parallelism (EP) assigns whole experts to sockets; data parallelism (DP) replicates weights.
Two-socket top-8 EP load imbalance is about `1.27x` at one row in the model. Genoa DeepSeek example: TP `30.8 ms`, EP `42.3 ms` (`1.38x`), one socket `60.2 ms`, all modeled.
SGLang `shm.cpp` uses direct shared FP32 all-reduce below `1 MiB`, slice-owner reduce then gather at/above it, 32 MiB buffer cap in the audit. vLLM's separate implementation uses double-buffered 4 MiB per thread, up to eight ranks in the audited path.
For `H=7168`, an FP32 hidden vector is `28 KiB`; a model with `5 us` setup and `60 GB/s` link predicts about `5.5 us` per collective. Fixed reduction order or equal wire rounding prevents rank divergence.

## 5. Hybrid CPU/GPU experts, byte ownership and storage

Estimated single miss: `gpu = bytes/BW_pcie + ops/F_gpu`, `cpu = setup + max(bytes/BW_ddr, ops/F_cpu) + activation_transport`.
`bytes=3*H*I*b`, `ops=6*M_e*H*I`. When CPU floor is lower and setup is sunk, `H` and `I` cancel; CPU ridge is `b*F_cpu/(2*BW_ddr)`, below the example's marginal crossover.
Q4_K on modeled Sapphire Rapids (`20 TOP/s`, GPU `400 TOP/s`, PCIe `25.2 GB/s`) gives `M_e*~235`; link `50.4 GB/s` gives `~117`; `1.5 TOP/s` host gives `~17`. Standalone first-CPU-expert setup lowers the crossover.
Use measured concurrent rates. Equal misses ideally split `L/(L+R)` to GPU; Strata uses a fitted `L/(L+kR)` with `k` modeling setup/contended work.
Magnitude's `expert_lines.rs:741–814` prices CPU, contended/uncontended in-place PCIe GPU reads and staged GPU work; `prices.rs:77–155` prunes sites that can't cover submit cuts.
Keep a winner only when `max(T_gpu_hot + unhidden_upload + gpu_miss_compute, T_cpu_cold + activation) + join < unsplit_gpu` after pricing future lost promotions. Refit under new cache pressure, not just a new batch.
[llama.cpp #30966](https://github.com/ggml-org/llama.cpp/pull/30966) uses recency/frequency classes, a `1/65536` carried miss fraction and reserved zero GPU slots to mask CPU routes. At `6464 MiB`, `24.2 -> 47.6 tokens/s`; at `19392 MiB`, `65.5 -> 54.1`, and hits fell `93.5% -> 71.6%`.
Strata's fixed 16-miss cap and hybrid gains are from a particular system; RustingStrata's fitted overlap and prompt-isolated long-term expert profile are more useful than hardcoding that cap.
Basalt's older single-card upload experiment (`6137925`) reverted because CPU-to-GPU staging serialized. Newer [`00bbcac4` CPU trellis code](https://github.com/aesoteric-labs/basalt/tree/00bbcac4/src/kernels/cpu) proves a separate host arithmetic path: pinned RAM experts of up to 8 rows on suitable short prompt chunks.
EXL3 (ExLlamaV3 trellis) stores output-major 16-by-16 tiles and six FP16 diagonal scales around gate/up/down. Apply normalized Hadamard-128 to input after scaling; decode tail-biting `mul1` codewords and integer centered sums, then finish in matching transform order.
For EXL3 use `d=amax/32767`, signed 16-bit round-to-nearest-even activations, and `sum((S-510)*q)` in 32-bit integers per 128 values, where `S` is the procedural byte sum. Apply the affine offset once using the shared `sum(q)` and accumulate groups in canonical order.
The source uses exact zero for groups below `2^-100`, then applies Hadamard and each output scale `svh`. CPU leaves share their arithmetic and parity expectations; the affine interpretation before FP16 rounding is not the same as bitwise GPU parity.
STQ `PAIR1` (variable-rate trellis quantization with two weights per codeword) supports 21 rates (`n=24..64` even halfwords per 256 weights, `1.5..4` bits/weight), pair-major `[OT/2][IT][2][n]` tile storage.
`stq_prep` uses `H(suh*x)` (`suh` is a stored input scale vector), signed fixed-point activation codes bounded by `16384` and one `amax/16384` scale per 128 values; no full FP16 weight expansion.
PAIR1 scalar/AVX2/AVX-VNNI/AVX-512 use four signed 32-bit quarter sums and identical reductions: `8*15464*16384=2,026,897,408 < 2^31-1` per lane. `VPDPWSSD` fuses signed word products with accumulator add when available.
The separate Basalt GPU 24-row fused and 2048-row chunked staging thresholds and FP16 `4096` subnormal-avoidance trick are not CPU gates. CPU/GPU placement can change rounding; keep parity fixtures for both.

### Mailboxes and direct I/O

Use posted GPU writes to cached pinned host RAM when available. A write-combining (WC) Base Address Register (BAR) exposes GPU memory over PCIe; scalar reads are non-posted transactions and can cost `~130 us` for one activation fixture.
SSE4.1 streaming load `_mm_stream_load_si128` (`MOVNTDQA`) reads 16 aligned bytes, four loads per 64-byte source line. Use only a mapping with the required attributes and alignment; route tails to a safe bounded path.
Publish payload before the monotonic signal with proper CPU/GPU mapped-memory ordering; give request and response flags distinct 64-byte lines. On WC x86 use the required host fence (e.g. `MFENCE`, full memory fence, not a plain acquire load) before payload consumption.
For noncoherent Vulkan memory also observe mapped-memory flush/invalidate and synchronization requirements. `e61d71b`: each consuming GPU lane performs device-scope acquire after matching generation; lane zero alone can see new data while others read old lines.
RustingStrata's mailbox path reported `117 -> 70 us/token` post-forward; the separate `7.8x` WC readback receipt is transfer-only, not a token throughput claim.
For cold solid-state drive experts, [#33490](https://github.com/ggml-org/llama.cpp/pull/33490) and [#33698](https://github.com/ggml-org/llama.cpp/pull/33698) use eight readers, `32x2 MiB` pinned staging/device and device-event slot reuse.
Use Linux `O_DIRECT`, Windows unbuffered overlapped reads, macOS `F_NOCACHE` where supported; align file range and carry leading skew, upload only useful bytes, fall back on error. Pinned staging fell from `512` to `64 MiB/device`.
The `1.2x` available RAM trigger is a heuristic, not a law; the x86 shortage fixture won `1.67–2.69x` decode and `2.45–3.15x` prefill latency, whereas warm storage could lose (`0.52x` in one desktop case). GB10 Arm timings are not x86 evidence.

## 6. Multimodal, corpus attribution, and production gates

- Vision transformer (ViT) `P` patches give BF16 weight intensity near `P` operations/B; `729–5184` patches exceed a `130` operations/B example compute ridge even at batch one.
- Model example: SigLIP 896 squared image, `5.36 TFLOP`, projects `179 ms` AMX-BF16, `671 ms` AVX-512 BF16, `2.7 s` AVX2 FP32 (`15x`), not a measured llama.cpp AMX projector.
- [#29423](https://github.com/ggml-org/llama.cpp/pull/29423) measures `12.4–27.9x` for 40/72 head-width tiled attention and `2.86–8.28x` projector on Ryzen 9950X; it removed a shape fallback. Keep model-specific masks, including noncausal vision.
- Patch projection pad `K=588 -> 608` or `1176 -> 1184` for 32 BF16 values; pack normalize/convert, optionally zero-copy direct temporal pack. Preserve FP32 image-to-column (`im2col`) where model-sensitive ([#26727](https://github.com/ggml-org/llama.cpp/pull/26727) is an OCR accuracy result, measured on GPU).
- Multimodal rotary position embedding (M-RoPE) uses time/height/width sections in the correct rotate-half order; cache sin/cos only for identical positions. Put a media-content digest in overlapping KV prefix keys and use it for encoder-result cache identity.
- Audio fast Fourier transform (FFT) [#32815](https://github.com/ggml-org/llama.cpp/pull/32815): factor odd base times power of two, batch odd discrete Fourier transforms, bit-reverse blocks then reuse twiddles in radix-2 butterflies. `2.23–4.52x` measured FFT stage, bit parity across 960 cases; reuse LiteRT-LM's PFFFT plan across chunks where safe.
- Per-layer embeddings (PLE) are sparse row lookups. At 256 entries x 35 layers x 2 B the row is `17,920 B`. Pack codes and scales together (`lalamo fe80411`), deduplicate prompt IDs and prefetch the sampled next token. Use asynchronous storage depth `ceil(latency*bandwidth/row_bytes)` only for cold random pages.
- Gemma 4 lazily gathers flattened layer/width rows from text token IDs or a media sentinel; Qwen4Exp's width-first direct CPU depthwise convolution avoids materializing `4*taps*tokens*channels*sequences` B of FP32 patch scratch. The latter has GPU measurements, no isolated CPU win.

| Audit coverage | Reusable boundary |
| --- | --- |
| llama.cpp, SGLang/kt-kernel, vLLM | Native x86 matmul, routed CPU leaves where supported, socket-local scheduling; vLLM's native MXFP4 MoE is AMX-gated in the audited version. |
| Strata, RustingStrata, Magnitude/Seismic, Basalt | Handwritten byte dots, direct/mapped transport, counterfactual pricing and staged trellis CPU work are different mechanisms; don't combine their gains into one product number. |
| TensorFold, LiteRT-LM, ExecuTorch | Portable Zig SIMD, XNNPACK/YNNPACK generated CPU kernels, OpenVINO/oneDNN library paths, host PLE/media. TensorFold is not a handwritten x86 AMX expert engine. |
| MLX, MLX-LM, uzu/lalamo, TensorRT-Edge-LLM, FlashInfer | Reference CPU math/portable host preprocessing or metadata only; device kernel and dedicated host throughput are not x86 expert coverage. |

Gate exact signed endpoints, all quant zero points and ragged dimensions; inspect disassembly for selected instructions and permission fallback.
Gate `M` and route-skew sweeps, cache-line/footprint counters, L2 tile residency versus baseline, effective memory bandwidth, socket placement and barrier p99 (99th percentile).
Target p99 barrier near `2 us` on a validated large team, and GPU submission gaps within a small fraction of the idle baseline; verify worker/driver/media masks before attributing gains.
Gate cold/warm memory, stable cache identities, no negative hybrid split at ample residency, CPU/GPU mailbox replay correctness, and parity against deterministic routed/attention references.
Source corpus: [x86 across 14 runtimes](../../../../../docs/forensics/x86-cpu-across-14-runtimes.md), [llama.cpp fast paths](../../../../../docs/forensics/llamacpp-x86-cpu-fastpath-and-effectiveness.md), [topology and crossover synthesis](../../../../../docs/cross-pollination/x86-cpu-moe-and-multimodal-synthesis.md), [tip-of-main corrections](../../../../../docs/forensics/tip-of-main-silent-baselines.md).
