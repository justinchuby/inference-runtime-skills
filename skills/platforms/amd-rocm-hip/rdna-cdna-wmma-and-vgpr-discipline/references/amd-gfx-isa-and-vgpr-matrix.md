# AMD GPU target matrix and ROCm/HIP engineering cookbook

Companion to [the skill](../SKILL.md). Reported results below are historical receipts, not new measurements or guaranteed crossovers.
`M` is activation rows sharing weights, `N` output columns, `K` the reduction length. One KiB is 1024 bytes; one MiB is 1024 KiB.

## 1. Select the wave, matrix instruction and memory domain

ROCm is AMD's GPU software stack; HIP is its portable kernel and runtime interface. Radeon DNA (RDNA) targets graphics/client chips; Compute DNA (CDNA) targets Instinct accelerators.
A wave is an instruction group of hardware lanes executed together. The workgroup groups waves for synchronization and shared local data share (LDS), which is on-chip static memory.
Vector general-purpose registers (VGPRs) hold lane-private data; scalar general-purpose registers (SGPRs) hold wave-uniform data. AMD matrix accumulator registers can have their own architecture-specific budgeting.
Compute units (CUs) host execution and register storage. Workgroup processors (WGPs) group CUs on RDNA, so check whether allocation and occupancy are reported per SIMD execution block, CU or WGP.
Occupancy is the number of resident waves that can cover each other's wait time, not percentage of math peak or number of launch grid tiles.

| Target | Wave used here | Integer matrix or baseline path | Implementation caution |
| --- | --- | --- | --- |
| `gfx906` Vega20 Instinct MI50 | 64 | Vector byte dot or narrow-batch quantized matrix path; no RDNA WMMA/CDNA MFMA assumption | [#33448](https://github.com/ggml-org/llama.cpp/pull/33448) tuned the two paths separately by weight format. |
| `gfx1030` RDNA2 | 32 for the cited vector family | Signed byte dot where supported, vector fallback | Do not dispatch RDNA3 matrix intrinsics just because wave width is 32. |
| `gfx1100` RDNA3 Radeon | 32 | `v_wmma_i32_16x16x16_iu8`, `gfx11` operand fragments; `v_dot4_i32_i8` at low rows | Copy/compute contention made aggressive expert-cache swapping slower. |
| `gfx1151` RDNA3.5 Strix Halo accelerated processing unit (APU) | 32 | `gfx11` IU8 wave matrix multiply-accumulate (WMMA) for reused rows | CPU/GPU share physical memory; host registration and duplicate page-cache copies can still make the memory path worse. |
| `gfx1201` RDNA4 Radeon RX 9070 class / Radeon AI PRO R9700 | 32 | `gfx12` IU8 fragments; BF16 WMMA only for qualified prompt shapes | Native low-precision arithmetic does not make a software FP8 key/value decode free. |
| `gfx90a` CDNA2 Instinct MI200 family | 64 | MFMA (matrix fused multiply-add), e.g. `16x16x16i8` | Separate lane layout and wider masks; test direct-to-LDS staging where supported by the target and lowering. |
| `gfx942` CDNA3 MI300X/MI325X | 64 | MFMA, e.g. `16x16x32_i8`; FP8 MFMA on eligible types | Co-design LDS banks, register pressure and Infinity Fabric transport. |
| `gfx950` CDNA4 MI355X | 64 | MFMA, including scaled low-bit float forms for eligible layouts | Separate ISA, dtype and fabric qualification; do not inherit Radeon thresholds. |

On CDNA2/3, budget the commonly exposed `64 KiB` LDS per CU. `lds_direct` in the audit is the direct-to-LDS load strategy: lower supported buffer loads straight into LDS, avoiding an intermediate VGPR staging copy.
Check the emitted load instructions and the required wait/barrier sequence before cross-wave consumers; direct loads do not imply completed or synchronized writes.
With `64 KiB / 8 KiB = 8` groups theoretically allowed by LDS, register allocation, issue slots and workgroup limits can still allow fewer. `8 KiB` is a useful critical-small-kernel target, not a cap on every matrix kernel.
Assume neither Wave32 masks on CDNA nor Wave64 on the Radeon leaf. HIP `__ballot(predicate)` returns lane bits; mask explicitly to the width and use wave-width shuffles/reductions.
CDNA's tuned `aiter` assembly paths (used by vLLM/SGLang) combine FP8/microscaled FP4 MFMA with custom peer-to-peer XGMI (AMD GPU interconnect) collectives; published `1.4–2.1x` ranges are workload-specific, not portable ROCm uplift.

## 2. Build a row-regime ladder instead of one large tile

- One row: use a vector multiply (`MMVQ`, quantized matrix-vector multiply), e.g. four signed byte products into one signed 32-bit lane (`v_dot4_i32_i8`). Tails and each scale boundary still matter.
- Few rows: use an `MMQ-few`-style narrow matrix-matrix quantized multiply or fold independent rows into matrix lanes. Start measuring at `ne11 >= 4` (`ne11` is activation-row dimension); gate by `(arch, quant, shape)`.
- [llama.cpp #33448](https://github.com/ggml-org/llama.cpp/pull/33448) moved Vega20 `Q4_0/Q4_1` from vector to MMQ at `ne11 >= 5`, other listed K-quants, `IQ4_XS` and `Q8_0` at `>=6`, not `>=4` universally. At eight rows: `80.99 -> 112.23 tokens/s` and `66.75 -> 89.41 tokens/s` on the two fixtures (`+38.6%`, `+33.9%`).
- The Vega20 vector path dropped to a single wave at `M=5..8` and redecoded weights per column; a reusable narrow panel fixed more than simply enabling matrix hardware.
- At `M=8..32`, compare direct narrow tiles and Stream-K (split reduction blocks across the grid). A 100-group device with 120 equal tiles leaves only 20 groups in the tail; splitting may fill it but adds merges/counters/traffic.
- Large prefill: use native WMMA/MFMA and explicitly choose tile/grid size, pipeline stages and scale boundaries. Group by actual expert occupancy for mixture of experts (MoE), not by total batch.
- Keep vendor library leaves for eligible dense large work and measure them against quantized leaves rather than making a library call inevitable.

For repeatable measurement, fix clocks, model, quant, compiler, cache state, recurrence and concurrent streams. Sweep `M={1,2,4,5,6,8,16,24,32,128,512}` and odd K.
Record percent useful lanes, output tiles/device wave, global bytes, LDS bank traffic, scratch bytes and latency; only then attribute a win to reuse, parallelism, bandwidth or reduced launch count.

### A8 and IU8 fragment cookbook

Dynamic eight-bit activations (A8) can be produced once per activation row or routed slot and scale group. Signed codes `[-127,127]` give `16*127^2=258064` worst-case tile dot and `128*127^2=2064512` for a 128-value group.
Integer byte (`IU8`) WMMA permits signed/unsigned source interpretation; choose the intrinsic's input flags and code range explicitly. A four-bit unsigned group with zero point `z` needs `sum(a*q_w) - z*sum(a)` before the scale.
Compute offset sums once; if one integer dot spans multiple distinct scales, restart its accumulator or keep separate groups. Do not assume that moving an FP32 (32-bit float) multiply/add across scale groups preserves bits.
TensorFold's TFQ6 is its low-bit weight codec; the cited path optionally folds input scales and applies a 128-point fast Walsh-Hadamard transform (FWHT) before dynamic INT8 conversion, followed by the same per-group floats/order as the scalar path.
The source stages 128 activation values as 32 packed 32-bit words (four bytes per word), in a row stride of 36 words, with one FP32 scale per staged row.

| `16x16x16` Wave32 fragment in TensorFold | `gfx11` | `gfx12` |
| --- | --- | --- |
| Lane definition | `lane=thread&31`, `lane_low=lane&15`, `half=lane>>4` | Same |
| Packed source span per lane | Four `i32` words, replicated across lane halves | Two `i32` words at `word + 2*half`; halves hold disjoint K=8 spans |
| Accumulator entries | Eight `i32` per lane | Eight `i32` per lane |
| Column and logical row for result entry `i` | `column=lane_low`, `row=2*i+half` | `column=lane_low`, `row=8*half+i` |
| LLVM/Clang builtin (compiler-provided function) | `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32` | Same name with `_gfx12` suffix |

`K={0..15}` is covered once logically even though the physical RDNA3 fragment replicates data. Do not store replicated partials twice.
TensorFold v1 shuffles packed B fragments within 32 lanes. v2 `731c6c1f` decodes directly into `b_sm[8][8][16][4]` packed words, uses `2x8` waves (`512` threads) over 64 rows, and amortizes distinct gate/up activation prep across intermediate tiles.
The example stages `a8[64][36]` (9 KiB), `b_sm` (16 KiB), and 64 float scales (256 B): at least `25.25 KiB` before alignment/other declarations. Scratch arrays may alias only across synchronized lifetimes.
Fuse down activation conversion into the gate/up epilogue only if its scale radius, rounding and order match. Monotonic scratch allocation (`3e498ea15`) prevents stale slot overlap.

```text
for each scale-boundary group of the original dot:
    aq, a_scale, a_sum = quantize_and_sum_once(activation_group)
    for each output tile:
        i32_acc = zero_fragment()
        for k in full_and_zero_padded_steps(group, step=16):
            A, B = read_target_lane_fragments(aq, weights, k)
            i32_acc = isa_integer_wmma(A, B, i32_acc)
        exact_dot = apply_integer_offset_if_needed(i32_acc, a_sum)
        out = reference_round_and_accumulate(out, exact_dot, a_scale, w_scale)
```

`17324e0d` and `9857d7b2d` cover dynamic A8 IU8 prefill. TFQ6 receipts `b6baaf7145`, `731c6c1f`, `3e498ea15` report `+38.2–44.8%` prompt throughput, `-27.6–30.9%` time to first token (TTFT), identical greedy token hashes, zero scratch/spills, `185` gate/up and `143` down VGPRs on `gfx1151`.
The dense and other quant-receipt path `40328547` reports distinct `+40.3–54.9%` results: name the variant and workload instead of combining the percentages.

### BF16 is not bitwise-equivalent merely because output is FP32

BF16 is bfloat16. `v_dot2_f32_bf16` combines two BF16 products into FP32; Wave32 BF16 WMMA uses a different hardware reduction/rounding tree.
TensorFold `57805d5f2` on four `gfx1201` R9700s: at 512 tokens `1214 -> 2038 tokens/s` (`+67.9%`); 2K `+44.3%`, 8K `+40.9%`, 32K `+38.7%`.
One-stream code decode lost `6.2%` and changed greedy tokens with a one-unit-in-the-last-place (ULP) FP32 difference. Four-stream chat gained `10.7%`; not evidence that the one-row or exact verify path is safe.
Keep a one-row dot and a bit-matched verify/recurrence leaf. Only enable non-equivalent BF16 WMMA for deliberately qualified large prompt work, checking the persisted recurrent state at the boundary.
Gated DeltaNet (GDN) and state-space recurrent mixers feed projections such as `in_proj_qkvz` back into later tokens. Test complete generated sequences with both long and short prompts in addition to local error.
TensorFold `wmma12_gemm.hpp` stages BF16 A/B in double-buffered LDS, lane half selects K offset `8*(lane>>4)`, and the K-loop barrier orders LDS, not global producer/consumer data.
Some `gfx12` tiles swizzle LDS rows to avoid bank fights; rerun compiler output, resource and bank/latency checks rather than assuming the `gfx11` vector layout carries over.

## 3. Read history once, and model the unpack

Key/value (KV) cache stores prior attention vectors. Historical keys/values can be shared across verification rows, while masks, recent draft tails and softmax states are row-specific.
TensorFold `#4673`, `#3811`, `4699c1e7d`: at `>=16384` keys and head width `256` on `gfx1151`, share the key read across **two** queries and value read across **four**.
Keep the score/value accumulation order bitwise equal; only use the fused walk when queries share the same history and preserve their distinct causal masks. One-row non-drafted work uses the higher-occupancy one-row leaf.
Qwen3.5-35B-A3B at 131K–258K measured `+0.96..+3.27%` for scoring and `+3.86..+6.94%` for value; Qwen3.5-27B `+2.59..+5.11%` and `+0.43..+4.91%`, respectively.
Grouped-query attention (GQA) means multiple query heads share one key/value head. llama.cpp HIP [`#32930`](https://github.com/ggml-org/llama.cpp/pull/32930) folds those heads into matrix rows; keep verification-row folding distinct when costing accumulator pressure.
If GQA and row folding both enlarge the number of live softmax/output vectors, split heads/query groups before adding unrolling. Check head width 256/576, register cliffs, and shared state.

| KV choice | AMD decision and evidence |
| --- | --- |
| FP16 (16-bit floating point) | Default in Strata `INKLING_KV.md` at low slot count on HIP; simplest numeric and dequantization baseline. |
| FP8 (8-bit floating point, E4M3: four exponent and three mantissa bits) | Software unpack cost outweighed saved bytes on R9700: `-7%` decode at 4K, `-17%` at 32K, `-8%` prefill at 32K. Strata still uses it for selected capacity-bound configurations from 16 slots on cards of at most 36 GiB. |
| K8V4 (8-bit keys, 4-bit values) | Candidate only with a validated integer kernel and accuracy budget; audited Strata supported it on CUDA/CPU, not HIP. Do not imply its HIP router selected it. |

For an affine K8 model, use `dot(q,K) = scale*dot(q,k_codes) + offset*sum(q)` with query sum computed once.
With affine V4, the same per-head offset can be carried outside the value vector product as a scalar weighted bias, provided the group layout and scale satisfy the contract.
Magnitude's `absorb_affine` keeps zero expanded FP16 elements in its cited path; that is a design transfer for an AMD implementation, not an AMD speed receipt.
Test FP16 vs low-bit variants by context, model and slots: bytes/token, dequant cycles, decode tail, saturation and token/long-context accuracy. Capacity relief and arithmetic gains are separate.

## 4. Keep memory allocation, ownership and cancellation explicit

### Weight slab and Strix Halo policy

VRAM is video memory; unified memory architecture (UMA) uses shared system DRAM, but independent mappings and cache policies still matter. An APU combines CPU and GPU.
`WeightArena` (`arena.rs`): use `64 MiB` chunks with `256 B` aligned suballocations rather than thousands of separately rounded `hipMalloc` GPU allocations.
In Strata's RX 9070 XT fixture, `487` small tensors encountered `2 MiB` rounding, reclaimed `507 MB`, held `251` more GPU experts, and reached `76.2 -> 91.8 tokens/s` (`+20.5%`). Attribute the gain to residency, not a measured faster translation lookup.
On Strix Halo, file-backed `mmap` plus copying into a separate GPU buffer can retain both file-cache and device heap pages; [#26081](https://github.com/ggml-org/llama.cpp/pull/26081) avoids that mapping policy on affected integrated GPUs.
Detect integration using device properties; do not translate `prop.integrated` automatically into `hipHostMalloc`. [#28604](https://github.com/ggml-org/llama.cpp/pull/28604) reverted the restored property behavior in the audited ggml HIP path; CPU coherency snoops on pinned host weights can defeat GPU bandwidth.
Prefer streamed device-local allocations for hot weights; bounded aligned direct reads where supported avoid extra cache pages. Pinned DMA staging is a separate short-lived transport decision, not a hot-weight placement rule.
Strata's unpinned `userptr` (driver import of user-address memory) with `VmPin=0` used Linux heterogeneous memory management (HMM) to avoid a translation-table-manager (TTM) pin limit on Halo; test the exact kernel/device before choosing this over device slabs.

### Transactional HIP virtual memory management (VMM)

Reserve a virtual address (VA) range independent of physical handles. Use API-reported granularity for sizes/addresses, not a hardcoded page assumption.
Strata `5173db096` (`gfx1201`, R9700, ROCm 7.10): interleaving `hipMemMap`, `hipMemSetAccess` and `hipMemsetAsync` per array caused write faults near `pool+2 MiB` in about half the runs.
Map and set device access on **all arrays** of the same growth transaction; issue **no async memset** until all mappings/access grants succeed. Then record a ready event and make every reader await it.
Stop on failure and report the array, device, offset and range; unwind unpublished maps after queued work finishes. On shrink, retire leases before unmap and physical pool donation.
Reserve a tail guard when sleeping: a `hipHostRegister` neighbor exactly at the range end can make HIP reject `hipMemUnmap`/`hipMemSetAccess` with `hipErrorInvalidValue`; the guard consumes VA, not VRAM.
[vLLM #68090](https://github.com/vllm-project/vllm/pull/68090) adds one unmapped minimum granule (4 KiB on the tested MI300X) and preserves it when reserving the sleep placeholder. Related cause: ROCm range validation walked the adjacent registered allocation.
Re-reserving addresses on sleep also has a lifetime hazard: another allocator can take a freed hole. Do not publish pointers until the required placeholder and mapping are valid; preserve the whole reserved extent and do not claim unmanaged ranges.

```text
begin growth:
    reserve_pool_ranges_with_required_guards()
    for a in arrays: verify(map_physical(a), grant_access(a, device))
    for a in arrays: verify(queue_zero(a, init_stream))
    record(init_stream, pool_ready)
lease_for_consumer(stream): wait(stream, pool_ready)
retire(all_streams): drain_leases_before_unmap_or_recycle()
```

TensorFold `76aafcf2 -> 5429554e`: on `gfx1151`, stop submitting cancelled prefill chunks *before* draining already-started work. Cancel-to-idle fell `4.720–4.744 s -> 0.032–0.042 s`; no arena reuse before drain.

### Swap policy and transfer overlap

A system direct memory access (SDMA) copy engine can overlap arithmetic, but SDMA and compute compete for device/link bandwidth and cache. Measure shared steady-state cost, not isolated transfer peak.
Strata `adapt_coverage_rules.hpp` / [#6791](https://github.com/Niko1221/Strata/issues/6791): aggressive short-cadence swaps at `15–65%` cache coverage won `+5.7–9.0%` on CUDA in its audit, but cost `7.8%` on HIP `gfx1100`.
Begin with low or zero concurrent swapping during decode on that ROCm target; add admission only where measured avoided expert reads beat transfer and synchronization cost.
Keep decode residency's long-running popularity separate from short-burst recency and prompt traffic. Use bounded copy budgets and completion timing to avoid replacing the same small working set repeatedly.

## 5. Connect ranks without making one stream own everything

Tensor parallelism (TP) divides matrix work across device ranks. An all-reduce returns the full sum to every rank; reduce-scatter sends only each rank's final sum shard.
TensorFold `#2977` prompt MoE uses row reduce-scatter when downstream remains row-sharded: `5.81 -> 3.43 MiB/token` fabric traffic (`-41%`), `+26.5–33.9%` two-rank prefill in its fixture.
Keep a full reduction when the next operation needs every row. Validate row boundaries and ranks and make deterministic rounding identical between local and remote contributions when they cross a wire-format conversion.
TensorFold HIP `e0378087`, `954e82dfa`: host staging buffers of `>=16 KiB` on caller streams could race/hang; a dedicated device-to-host proxy stream and explicit ordering fixed the issue.
Produce on the caller, signal input-ready, wait on the proxy before device-to-host copy, keep the staging slot until send/receive completion, then signal output-ready to the consumer stream.
Do not reuse peer buffers on error until safe to reclaim; a failing peer must wake waiters instead of leaving spins unbounded. The cited `PeerFailed` test detected a terminated peer in about `0.124 s`.
Use a bounded wait with fallback for short bursts; TensorFold `#2971` measured `+3.7–4.7%` four-stream decode on its control-socket experiment, not a universal HIP spin timing target.

## 6. Build and inspect the binary, then test the served workload

HIP shared-object code (`.hsaco`) is an ELF (Executable and Linkable Format) code object. Parse its AMDGPU `.note` MessagePack (compact keyed binary data), selecting the matching architecture and kernel symbol.
`amdhsa.kernels` has `.vgpr_count`, `.sgpr_count`, `.group_segment_fixed_size` (static LDS bytes), `.private_segment_fixed_size` (private bytes/thread, includes spill backing), `.wavefront_size`, and `.max_flat_workgroup_size`.
TensorFold `hsaco.zig` reads these actual field names; normalize private/scratch reporting to `scratch_memory_size` where required. Missing or malformed metadata must not be accepted as a measured zero.
Use `hipcc` (HIP compiler driver) resource-pass diagnostics with compiler option `-Rpass-analysis=kernel-resource-usage` and object dumps to separate explicit private arrays, stack, and real register spills. Fail zero-scratch critical leaves if either relevant gate fails.
[llama.cpp #32365](https://github.com/ggml-org/llama.cpp/pull/32365) archives a `gcn-cdna-occupancy-check.py` comparison against the baseline build, per target/kernel. Occupancy must account for register rounding, workgroup width and LDS reservation, not only `num_regs`.
A launch-bounds annotation (`__launch_bounds__`) conveys a compiler target, not an occupancy claim. Chasing it can create spills or increase scalar instructions. Compare compiled metadata, actual waves and cycle time.

```text
for target in supported_gfx_targets:
    object = compile_release_variant(target, pinned_compiler)
    for kernel in required_kernels(target):
        r = read_note_and_require_fields(object, kernel)
        assert r.wavefront_size == expected_wave(target, kernel)
        assert not critical(kernel) or r.private_segment_fixed_size == 0
        compare_vgpr_sgpr_lds_and_cu_occupancy(r, baseline[target][kernel])
```

Run planted bad controls: out-of-bound write guard corruption, uninitialized LDS, deliberate wrong lane map, accidental half accumulator, known scratch spill, missing cross-stream wait, and illegal VMM map/zero interleaving in an isolated test with a safe failure path.
Use five correctness classes: element-wise nonfinite classification, repeated-run determinism/aliasing, served/ragged shapes, catastrophic cancellation, and static resource constraints.
Then measure end-to-end before shipping. TensorFold `#3305` saw `+3.4–5.9%` in 3–4-row kernels but `-2.3–3.2%` two-stream because draft depth/acceptance changed. Record prompt time and verification acceptance, not only kernel cycles.
Strix Halo and RDNA3 may benefit from a supported Vulkan 1.4 path when HIP availability or performance is unsuitable; see the [Vulkan platform skill](../../../vulkan-intel-xpu-webgpu/vulkan-coopmat-command-batching-and-tp/SKILL.md) rather than applying Vulkan compiler fixes to HIP.
Source corpus: [TensorFold forensics](../../../../../docs/forensics/tensorfold.md), [llama.cpp forensics](../../../../../docs/forensics/llama-cpp.md), [Strata and RustingStrata forensics](../../../../../docs/forensics/strata-and-rustingstrata.md), [kernel and verification synthesis](../../../../../docs/cross-pollination/tensorfold-verification-pdl-and-fsr.md), [Wave 3 synthesis](../../../../../docs/cross-pollination/wave3-14-runtime-synthesis.md).

## 7. Select an inference experiment by deployment

Log the GPU target, driver, ROCm or graphics stack, kernel provider, weight packing, context distribution and concurrency.
Use matched prompts, forced tokens and identical expert routing for timing.
Keep tuning and profiler instrumentation out of the final timed runs.

### Instinct servers

**First identify the executed implementation.** The [ROCm vLLM V1 guide](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/optimization/vllm-v1-optimization.html) distinguishes attention implementations by architecture, attention type and head size.
Record the observed prefill and decode kernel names independently.
Sweep a supported head size and a fallback case, keeping each case paired with its own reference.
A global AITER switch can change several operations together.
Isolate attention, normalization and MoE choices where the runtime permits and record the remaining coupled changes.

**Tune actual library calls.** Use the [hipBLASLt offline tuning workflow](https://rocm.docs.amd.com/projects/hipBLASLt/en/latest/how-to/how-to-use-hipblaslt-offline-tuning.html) only after confirming the hot operation calls hipBLASLt.
Packed custom kernels need their own timing path.

1. Collect a representative trace with `HIPBLASLT_LOG_MASK=32` on a compatible build. Rank problems by cumulative time. Include single-row decode, verifier widths, prefill tails and routed expert row counts.
2. Replay emitted `hipblaslt-bench` problems with original transpose, strides, workspace budget, dtypes and epilogue. Rotate buffers to avoid measuring only cache-resident inputs.
3. Isolate results by GPU and library build. The documented bench-generated rows can match problems with differing strides, epilogues or devices. Keep a richer external manifest and test for collisions.
4. Replay the candidate with `HIPBLASLT_TUNING_OVERRIDE_FILE` on compatible versions. Confirm the selected solution. Test two equal-MNK problems with different leading dimensions and compare numerical outputs and latency to the heuristic.
5. If the lookup cannot distinguish conflicting winners, omit the override for that family. Retest unseen shapes and the served mix before shipping.

**Price collectives by message size.** For tensor parallel inference, histogram actual bytes and exposed wait per collective and rank.
At fixed rank count, compare the existing RCCL or custom path against supported Quick Reduce modes on applicable MI300-class systems.
Start with floating point. Check for BF16 to FP16 conversion even in a floating-point run.
Evaluate quantized reductions separately with outlier inputs, long forced continuations and task quality gates.
Include reserved scratch in the KV budget and remeasure maximum concurrency.
A larger message win can disappear if fewer requests fit in memory.
Report the slowest rank and end-to-end latency at both interactive and saturated load.

### Radeon discrete GPUs

Use the [GPUOpen occupancy guide](https://gpuopen.com/learn/occupancy-explained/) to distinguish resource limits from lack of runnable work.
On a supported Vulkan or DirectX capture, inspect the dominant compute dispatch in Radeon GPU Profiler.
For HIP, use a profiler supporting the exact architecture and inspect the compiled kernel resources.
Record workgroups, wave size, VGPR allocation, LDS, scratch traffic, achieved occupancy and elapsed time.

- Too few workgroups at one row? Try splitting the reduction and include the final merge in the measurement.
- Register limited? Shorten the live range of unpacked weights or reduce unroll. Verify that the resource change admits another wave and check for spills.
- More resident waves but slower execution? Compare cache misses and memory traffic. Keep the faster full dispatch including reductions.
- Near the local memory budget? Hold kernel choices fixed and sweep offloaded layers and KV capacity. Track migrations and host transfers alongside p95 token latency.

Compare HIP and Vulkan only where both support the same model semantics.
Report different quantization layouts, fused attention coverage and actual offload counts.
Attribute differences to the complete tested paths until a matched kernel experiment isolates the cause.

### Ryzen integrated GPUs

The [Linux RDNA 3.5 system guide](https://rocm.docs.amd.com/en/docs-10.1.0/reference/system-optimization/rdna3-5.html) describes reserved VRAM and flexible GTT mappings on shared-memory APUs.
Record the kernel, firmware reservation, GTT limit and available system RAM.
Treat mapping limits and physical memory as separate constraints.
Avoid summing overlapping CPU and GPU views as independent capacity.

1. At fixed weights and context, compare GPU execution alone with simultaneous CPU tokenization or expert work.
2. Track shared memory bandwidth, page faults, resident bytes and clocks across sustained runs. Repeat with the CPU work serialized.
3. Increase context at fixed batch, then batch at fixed context. Identify the first allocation failure or tail-latency jump and record free system memory at that point.
4. Test an explicit copy against a compatible shared mapping. Verify the writer fence and the next consumer's values on every reuse.
5. Keep firmware and OS configuration fixed during kernel comparisons. Treat any system configuration experiment separately and scope it to the tested OS and driver.

## 8. Transfer the dispatch rules, then recalibrate

### Route attention in two decisions

1. Count query blocks × KV heads for the unsplit grid. Sweep active sequences and maximum visible keys independently. For ragged batches include a single long outlier. Record maximum lengths and useful lengths.
2. Compare unsplit time with the split producer **plus** workspace writes, reduction and result conversion. A small grid may benefit from KV splitting. Added heads or requests can remove that benefit at the same context length.
3. Profile the merge itself. For an underfilled merge compare partitioning the value dimension against a full-width reduction. Check empty partitions and unequal softmax maxima. Combine partial outputs using the corresponding log-sum-exp weights.
4. For paged attention, validate the reader and the merge independently. Use shuffled physical pages at lengths 15/16/17 and 31/32/33 with 16-row pages. Check speculative table reads before masking. Reject invalid geometry before issuing a load.
5. For grouped queries, count distinct KV heads when estimating reuse. Index each group by the full number of query heads per KV head even if the inner loop handles only a subset.

The [AITER investigation](../../../../../docs/forensics/amd-aiter-hipblaslt.md) has separate Radeon and Instinct fixtures. One threshold counts keys and another counts sequence-head pairs.
The [CK and rocWMMA investigation](../../../../../docs/forensics/amd-ck-rocwmma.md) covers tile eligibility, reduction constraints, overflow semantics and test exclusions.

### Check routing skew and two-stage MoE

Use the [tile fill estimator](../scripts/expert_tile_fill.py) from this skill directory.
Supply a JSON array containing the post-routing row count for every local expert in a single dispatch, including zeros.

```sh
printf '%s\n' '[29,1,1,1]' > counts.json
python3 scripts/expert_tile_fill.py counts.json --tiles 4 8 16
```

With eight-row tiles this trace wastes 24 slots. A balanced [8,8,8,8] trace with the same mean wastes none.
The estimator assumes independent padding, skips empty experts and estimates row slots only.
If a kernel mixes experts within tiles or always schedules empty slots, measure its actual work distribution instead.
Compare against the [HIP and Vulkan cases](../../../../../docs/forensics/amd-client-dispatch.md) with fixed routing and unchanged result reduction.

Check both stages of each tuned pair. Poison unused intermediate columns and run widths immediately below, at and above the physical tile size.
Prove that every stage-two read sees an initialized value under all eligible layout and fallback combinations.
A zero weight multiplied by a NaN still produces a NaN.

### Expire tuning data safely

Include ISA, wave size, driver, library build, problem layout, epilogue and workspace limit in the replay manifest.
Check the kernel name and support predicates when replaying a numeric solution index.
Separate incomplete searches from completed runs and report the number of valid timed probes.
Graph capture may skip exploration. Validate capture and replay separately.
Revisit partial searches only when reuse can recover the extra cost.
