# Vulkan inference engineering: matrix instructions, memory, and queue order

**Reading key:** **Code** is an observed implementation, **Measurement** is workload-specific, and **Start here** is a proposed starting point to validate on the local driver. This is a Vulkan 1.3/1.4 engine guide, not a requirement that every implementation expose every extension.

## 1. Select a legal shader before looking for the fastest shader

SPIR-V is the shader binary intermediate format; GLSL and Slang are source languages. A workgroup is a unit of scheduling and workgroup-memory sharing. A subgroup is the set of GPU lanes that execute an instruction together and can shuffle register values. A cooperative matrix (`coopmat`) distributes each operand fragment across those lanes; the fragment's lane layout is implementation-defined unless an extension explicitly describes the conversion.

| Shader tier | Instruction contract | Where to try it | Fallback |
| --- | --- | --- | --- |
| `VK_KHR_cooperative_matrix` (`coopmat1`) | Query `vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR`; match `MSize/NSize/KSize`, scope and A/B/C/result types | Cross-vendor subgroup matrix multiply-accumulate, e.g. a supported 16×16×16 half-precision tile | Packed integer dot or vector |
| `VK_NV_cooperative_matrix2` (`coopmat2`) | Query additional NVIDIA features/properties explicitly; do not infer support from `coopmat1` | Flexible tiling and Stream-K work distribution (`llama.cpp #28528`) | `coopmat1`, then vector |
| `VK_KHR_shader_integer_dot_product` / Vulkan 1.3 feature | `dp4a`: four packed 8-bit products summed into a 32-bit accumulator; match signedness and check acceleration properties | Byte dot products where a matrix tile would be underfilled, or integer matrix support is absent | Unpack, multiply, and reduce with vector code |
| General scalar/vector | `uvec4` loads four 32-bit unsigned words (16 bytes); operation and subgroup width need not involve matrix hardware | Tiny row counts, tail handling, portability, and reference path | Scalar if vector access is unaligned |
| `VK_QCOM_cooperative_matrix_conversion` | Converts register fragments to/from cooperative matrices using Qualcomm SPIR-V operations | Adreno tiled quantized matmul, for supported lane count and tile | Explicit tile staging or vector |

For matrix multiply, `M` is output rows, `N` output columns, and `K` the contracted dimension. Query subgroup-size control (a Vulkan 1.3 feature also exposed by `VK_EXT_subgroup_size_control`), then choose stage size and full-subgroup requirements only if supported. Query workgroup memory and invocation limits independently. ExecuTorch `6840285327` (`#24000`) gates 4-bit weight (`4w`) and dynamically quantized 8-bit activation / 4-bit weight (`8da4w`) tiles by vendor, driver, matrix shape and subgroup size; its selected shaders require full subgroups and the Vulkan memory model.

| Device/driver | Initial policy; validate by compiled variant |
| --- | --- |
| AMD RDNA on Linux RADV (Mesa's AMD Vulkan driver) or Windows LLVM-based Pipeline Compiler (LLPC) | Use a supported Wave32 variant for compatible 32-lane algorithms; Wave64 requires a separately valid shader. Do not assume the driver defaults to 32. |
| Intel ANV (Mesa's Intel Vulkan driver) and Windows Xe | Query 8/16/32 rather than hard-coding them; Arc A770 attention starts at one row/thread. `#32706` used SIMD8 (eight lanes per instruction) with 16×16 matrices for K-quant formats, 1.72× geometric mean; this was a Vulkan result, not generic SYCL speed. |
| NVIDIA | Usually 32 lanes; test `coopmat2` versus `coopmat1`, and keep `precise`/specialization variants separate. `llama.cpp` falls back to scalar attention on Turing for a `coopmat1` driver bug. |
| Qualcomm Adreno | Where `D>128` elements per head, start at ≤8 block rows. The 16-row variant suffered a 40× spill cliff and risked Windows Timeout Detection and Recovery (TDR). |
| Arm Mali Valhall | Test the 16-lane vector path; `f948e04ac` (`#33704`) moved scales and shifts to per-row setup on Mali-G720 for +17–22% token generation. Treat texture-cache reads as a separate experiment. |

**Start here:** Key the cache by shader hash and device/driver identifiers, memory topology, specialization values, memory layout and subgroup size. Keep a scalar fallback for feature, alignment or driver-gate failures. No vendor ID is a capability test.

## 2. Repack four-bit weights and keep working sets in registers

For inference, prefill processes the prompt in parallel; decode advances one token at a time. `Q4` stores four-bit weight codes with shared per-block scaling/offset metadata. `qmm` is a quantized matrix multiply. A register spill stores temporary per-lane values in slower private scratch memory, often backed by device memory.

```text
Original: column0{codes, scale, bias} ... column31{codes, scale, bias}
Repack:   tile32 -> vector-aligned code bands | matching scale bands | bias bands
Lane i=0..15 consumes columns i and i+16; column = 32*tile_id + i [+16].
Prompt kernel: for each lane maintain [4 prompt rows][2 columns] of accumulators.
```

1. On load, transpose the code and metadata access pattern so adjacent lanes read adjacent aligned vector spans. Preserve the format's exact nibble order and affine dequantization, `real = scale*code + bias`. For code `6`, scale `0.25`, bias `−0.5`, the real weight is `1.0`.
2. For 37 logical columns allocate two contiguous 32-column tiles, construct neutral padding for the last 27, and mask output stores to the five active columns in tile 1. A load must be in bounds before masking; guard metadata and K tails too.
3. Pick vector for single-row decode unless grouped work fills the matrix. For prompt chunks of at least four rows, benchmark `qmm_q4_tile_rows=4` first; 8 doubles the live accumulator footprint from 8 to 16 values per lane before intermediates.
4. Keep the original tiled/vector path for small shapes and account for the repack's storage. TensorFold's untied/repacked language-model head added ~320 MB in the cited setup; check cold load and steady resident memory, not just peak arithmetic.

**Measurement:** TensorFold `6080bbef5`/`1672502d4` (Mesa Honeykrisp on Apple Silicon Linux) reported Qwen3.5-2B `11.8→8.4`, `26.9→12.2`, `76.9→25.8 s`, with matching logit digests. Separate four-row work (`7ef716e5c`/`8f0e497b`) reported +10.9% for 32×32 in one receipt, and `9.9→8.7 s` in another; 64×32 at 8 rows/thread fell 4.8–7.6% with compiler spills. These are portable experiments, not universal tile sizes.

## 3. Fold attention, then make occupancy a measured choice

FlashAttention (FA) tiles attention and maintains a running softmax instead of writing a full score matrix. In grouped-query attention (GQA), `g=H_Q/H_KV` query heads share one key/value (KV) head. Multi-head latent attention (MLA) uses compressed/latent KV representations and can have different key/value widths.

```text
for each kv_head and query-row block:
    matrix_row = query_row_in_block*g + query_head_within_group
    pack Q rows; load shared K/V tile once
    update (running_max, normalizer, weighted_values) for each logical row
    normalize and scatter to the original query rows and head IDs
```

- Preserve per-head scales, position and causal masks (which hide future tokens), and bias. Never substitute the folded matrix-row index for the absolute token position.
- `llama.cpp b11253a1d` (`#33267`): RTX 5090, MLA 128 heads and `D_K/D_V=576/512`, `125.1→34.0 µs` (3.68×), plus +15.0% in the cited GLM-4.7-Flash decode case. A `split_k=1` specialization for value width `D_V>=512` eliminates inter-split workspace/reduction; the cited 16K KV case gained +13.8%. Splitting here means partitioning the KV-reduction work, not TP.
- `llama.cpp` source at `ggml-vulkan.cpp:1446–1530,1764–1810`: one effective attention row can route to scalar. Retry `allow_flip=false` if the first `coopmat1` layout exceeds shared memory, then use scalar. Separate small-M matmul switch points are `M=5..32` for `coopmat2` and `M=9..32` for `coopmat1`; they are not GQA laws.
- Linux/Windows unified memory architecture (UMA) devices share physical memory between CPU and GPU. Keep `coopmat1` doubled rows UMA-only where the selected shader actually benefits; start with one row/thread on discrete GPUs. On A770, the cited 128×32-byte register regime motivates the one-row clamp, not a universal hardware limit for every pipeline.
- RDNA `gfx11`/`gfx12`: `ggml-vulkan.cpp:1510,1580` uses a dummy local data share (LDS) reservation of about 26/30 KiB in FA to cap occupancy (resident groups) at roughly 2–3 per workgroup processor on the targeted variants. Fewer concurrent groups can keep hot data in the first-level (L1) cache and reduce vector general-purpose register (VGPR) pressure. Check that the allocation survives compilation and does not make occupancy zero.
- For a Gated Delta Net (GDN) recurrent update, `gmem_mirror` keeps the 128×128 state out of workgroup scratch when `!coopmat2 && v==128`; it keeps `qk`, `p_inv`, `delta_solved` on-chip. The `coopmat2` variant can pack the strict lower triangle (`C*(C−1)/2`; 120 vs 256 floats at `C=16`) plus conflict-avoidance padding. This is explicit memory placement, not an accidental register spill.

**Adreno source pattern (`uzu qcom.slang`, `#1377/#1378/#1397/#1423`):**

```text
// Subgroup width 64 and Tiled64 are this shader's contract.
safe = min(requested_index, logical_end - 1)          // only for nonempty range
words = load_eight_u32_from_tiled_register_source(safe)
words = select(requested_index < logical_end, words, neutral_words)
packed = OpBitCastArrayQCOM(convert_bf16_words_to_f16(words))
A = OpCompositeConstructCoopMatQCOM(packed)           // half, 64×16, MatrixA
C = coopmat_mul_add(A, B, C)
out = OpCompositeExtractCoopMatQCOM(C)
```

BF16 is bfloat16; FP16 is IEEE half float. If the logical range is empty, use allocated neutral storage or skip uniformly before loads. Select zero *decoded* contribution, not a hard-coded zero code for all affine formats. Branch-free tail handling prevents private scratch from dynamically indexed register fragments; it is separate from the FA block-row clamp in `277fc1220`.

## 4. Audit SPIR-V and catch the three AMD compiler failures

| Trigger | Code that works around it | Source / measurement |
| --- | --- | --- |
| Specialization-dependent index into a shader-private accumulator array | Keep ordinary specialization constants for dispatch dimensions; use literals, unrolled indices, or precompiled variants for register arrays. Check private `OpAccessChain` (element addressing) and scalarization, which places array elements in individual registers. | `d94d786ad`/`#31022`: −21% RTX 3090; `#20521`/`1f8498070` spill checks. |
| Non-power-of-two 2D `shared` indexing (`A` rows, `B` columns) | `shared T s[A*B]; base=row*B; s[base+col]`; hoist the base and inspect the generated address arithmetic. | `841f72169`/`#33937`: 2–3× faster address path on Mesa RADV. |
| Fused multiply-add near `precise` split by RADV's ACO shader compiler | Emit and validate fused scalar `OpFmaKHR` (not the distinct cooperative matrix multiply-add). Keep a compatible fallback if the instruction is not exposed. | Magnitude `rdna3-vulkan.md`: GLSL extended `Fma` became separate multiply and add, changing rounding. |
| NIR (Mesa shader intermediate representation) copies dead weight branches before folding | Emit separate sources or `#if`-strip unused weight kinds before compilation, rather than `if(false)`/a 17-case switch. | Magnitude: `nir_opt_copy_prop_vars` 9.8 s / 1.96 GB → 0.5 s / 213 MB per pipeline; ~100 s/16 GB with eight concurrent compiles before the fix. |
| Windows AMD LLPC crashes on duplicate `coopmat(0.0)` constructors | Route all zero accumulators through one helper (`lib/core/matrix.glsl`); test actual pipeline creation. | Magnitude: `vkCreateComputePipelines` access violation in `amdvlk64.dll`. |
| Driver defaults to Wave64 for a 32-lane algorithm | `uzu physical_device.rs:172–183` requests Wave32 for eligible RDNA kernels. Check the workgroup shape and subgroup support; compile an alternative for unmatched devices. | Code, not a blanket throughput guarantee. |

With `VK_KHR_pipeline_executable_properties` and its feature enabled, create an audit pipeline with `VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR`, enumerate `vkGetPipelineExecutablePropertiesKHR`, and call `vkGetPipelineExecutableStatisticsKHR` per executable (`ggml-vulkan.cpp:817–870`). Save all statistics, including vendor-specific `ScratchSize`, `scratch_memory_size` or spill counters where available, and register/shared-memory counts. Normalize units; a missing key is **unknown**, not zero. Compare with a matched non-audit pipeline and vendor disassembly/profiling if needed. Gate regressions by shader shape and driver.

**Measurement, not a driver promise:** Magnitude `#387` used shared-KV four-head decode with 16 parts and XOR subgroup shuffles, shared-KV 32-pair verify (7.8–8.2×), and 32×32 Vulkan 1.4 cooperative-matrix prefill. It reused the 26 KiB KV scratch slab for a 16×64 relative-position-bias product after its former contents died. Strix Halo Radeon 8060S prefill was 632 vs llama.cpp Vulkan's 500 tokens/s; the relative-bias kernel fell `1299.7→44.25 ms` (29.4×). The implementation needs no AMD ROCm stack; the cited 500 baseline was **not** a ROCm run.

## 5. Keep the command buffer open without losing ordering

`VkCommandBuffer` is a recording; `vkQueueSubmit` hands it to a queue. A pipeline barrier supplies execution and optionally memory dependencies. A completion wait tells the host when previously submitted work completed. Host-visible noncoherent memory needs an explicit invalidate for device-to-host reads after completion.

| Hazard on overlapping backing-buffer byte ranges | Sync2 stage / access dependency |
| --- | --- |
| Compute write → compute read or write | `COMPUTE_SHADER / SHADER_WRITE` → `COMPUTE_SHADER / SHADER_READ` or `SHADER_WRITE` |
| Compute read → compute overwrite | Execution order at `COMPUTE_SHADER` (no visibility dependency needed if it is only write-after-read) |
| Compute write → transfer copy | `COMPUTE_SHADER / SHADER_WRITE` → `COPY / TRANSFER_READ` |
| Producer → mapped host read | `COMPUTE_SHADER / SHADER_WRITE` or `COPY / TRANSFER_WRITE` → `HOST / HOST_READ`; submit, wait, then invalidate noncoherent memory |
| Compute writes a conditional-rendering predicate | `COMPUTE_SHADER / SHADER_WRITE` → `CONDITIONAL_RENDERING_EXT / CONDITIONAL_RENDERING_READ_EXT` |
| Producer crosses queues | Signal/wait a semaphore with stages covering producer and consumer; handle queue-family release/acquire for exclusive resources if ownership changes |

```text
record_compute(op): barrier_overlapping_ranges(op); vkCmdDispatch(op)
                    if pending_dispatches == 128 or GPU_budget_near: submit()
readback(src):
    sync_open_compute_batch_or_record_readback_in_same_batch()
    if device_only(src): compute_to_transfer(); copy_to_staging()
    producer_to_host(); submit_and_wait_for_correct_serial()
    invalidate_if_noncoherent(atom_aligned_range); read_staging_or_src()
```

In the pseudocode, barriers can be in the same batch or in a subsequent correctly ordered submission on the same queue; use the explicit cross-queue dependency if not on that queue. The original compute-only barrier used `VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT` and `SHADER_WRITE → SHADER_READ|WRITE`; it cannot substitute for transfer or host synchronization. `greedy.zig` directly called `Pipeline.record` and bypassed `Commands.sync`, causing greedy corruption (`5525f787b`). Put the guard in the copy/readback/fill entrypoints, not at optional callers. Recycle command buffers/descriptors only after completion.

**Measurement:** TensorFold `f176c9f52`/`5ae670ddf` recorded 31,104 dispatches over 64 decode steps. Cap-only accounting would give `ceil(31104/128)=243` submissions versus 31,104; actual transfers increase this count. The measured best `8.0→3.4 s` (2.35×) was batching, not barrier narrowing. After the correctness fix, narrowing barriers gave a separate 2.3–5.9%.

**Tensor parallelism:** Layer shards exchange partial results, typically many small exchanges per token. Submit producer work before polling its monotonically increasing Vulkan timeline semaphore; spin with a CPU pause instruction for at most 200 µs, then block with `vkWaitSemaphores` if the peer hasn't completed. Do not hold a lock needed for peer progress. `llama.cpp 43a775a69` (`#34027`) replaced ~35 µs operating-system wakeups and measured `32.2→49.7 tokens/s` (+54%) on dual RTX 4090; measure CPU cost and fall back to blocking when cores/UI are contended.

## 6. Handle out-of-core experts without resetting the GPU

### Boundary placement and memory pressure

- In Magnitude `prices.rs`, the Vulkan backend parks at command boundaries rather than in a shader. Use CPU expert execution only if `M*L²/(L+P) > 2*t_rt`, where `M` is expected misses, `L` link time, `P` CPU expert time, and `t_rt` Vulkan host round-trip time (all times in the same units). Otherwise combine the submits and use side-queue direct memory access (DMA) with an explicit dependency. At `M=2`, `L=P=100 µs`, gain is 100 µs; at `t_rt=70 µs`, discard the CPU site.
- For RADV, use live VRAM budgets and add `min(2560 MiB, max(0, 2*(used−0.75*cap)))` reserve. For example, at 14/16 GiB used the ramp says 4 GiB, capped to 2560 MiB. Release cold expert/cache residency before TTM moves active storage into the graphics translation table (GTT), which maps system RAM for GPU access. Treat repeated GTT growth as a capacity failure even if allocation succeeds.
- Windows Display Driver Model (WDDM) budgets can lag; on APUs (CPU/GPU on one package), exclude the secondary 256 MiB base-address-register (BAR) aperture from usable main-heap capacity (`Magnitude #458`, `7b13ce3d`). Use device/heap properties and actual budgets, not capacity totals summed across aliases.
- Linux/Windows iGPU (`llama.cpp #26081`) can duplicate memory-mapped (`mmap`) source weights in the page cache and driver destinations. Bound reads into staging and release each source span; use an explicitly verified imported alias only if the driver and allocation satisfy it. `VK_EXT_external_memory_host` is a capability, not proof of zero-copy for arbitrary file pages.

### RustingStrata bounded GPU mailbox variant

| Responsibility | Code-level rule |
| --- | --- |
| Publish request | Use a monotonic sequence on an isolated 64-byte cache line; write expert IDs, weights, slots, and activations before publishing. Run GPU-resident experts while the CPU computes misses. Distinguish no-miss from a pending request. |
| Read GPU-written payload on x86 | A host-visible, host-coherent BAR mapping can be write-combining (WC), not normal cached memory. `cpu_worker.rs` uses `_mm_stream_load_si128` (`MOVNTDQA`, aligned non-temporal 128-bit load suitable for WC) and a sequentially consistent fence (`mfence` in the cited protocol). Do not replace with ordinary scalar loads or assume a plain acquire load orders WC accesses. |
| Wait without TDR | `mb_wait.glsl` budgets `2^19` (`1<<19`, 524,288) total polls across the command window and checks host deadline `err[2]`; ~0.1 s was measured, not guaranteed in seconds. Tune the time budget against TDR and queue fairness. |
| Consume safely | Host publication follows the payload/fence; every lane that reads the payload must perform the matching device-scope acquire in `moe_combine.comp` (`e61d71b`, `#346`). One lane acquiring then broadcasting an ID does not refresh other lanes' payload views. |
| Recover | On timeout set an error/predicate, barrier to conditional reads, suppress dependent dispatches with `VK_EXT_conditional_rendering`, then let the CPU/storage complete outside the GPU queue. Replay from the failed combine using the same request generation and commit state only once. Without the extension use a submit boundary, not indefinite polling. |

```text
record(route_and_publish(sequence), resident_experts(), bounded_mailbox_wait())
barrier(COMPUTE_SHADER / SHADER_WRITE -> CONDITIONAL_RENDERING_EXT / PREDICATE_READ)
when predicate_is_success:
    record(combine_after_all_lane_acquire(sequence), dependent_layers())
submit_and_check_status()
if timed_out: wait_for_cpu(sequence); submit_resume_at_combine(sequence)
commit_only_after_success(sequence)
```

`PREDICATE_READ` above stands for `CONDITIONAL_RENDERING_READ_EXT`. Keep the predicate, payload and temporary GPU output live until success/replay completes. A late CPU completion belongs to its old sequence, not to a reused mailbox slot.

**Measurement:** RustingStrata reported `117.3/118.2 tokens/s` (99.2% Vulkan/CUDA) for Qwen3.6-35B-A3B UD-Q2_K_XL on RTX 3060 12 GB without multi-token drafting. WC reads and acquire fixes had separate receipts (`e61d71b`/`069dec6`, `117→70 µs/token` post-forward); neither implies all workloads reach CUDA parity. Cold Non-Volatile Memory Express (NVMe) storage can outrun a bounded wait, so recovery is part of the normal design.

## 7. Qualification checklist and primary source map

1. Unit-check repack and unaligned/ragged shapes (`tile−1`, `tile`, `tile+1`); compare FP32/FP64 reference or predecessor digests as appropriate. Run five repetitions with byte equality on a fixed selected path; test non-finites, cancellation and out-of-bounds canaries.
2. Inspect SPIR-V and executable scratch data on each intended vendor; compare compiled tile counts, resident groups and actual cache traffic. Gate both shader compile time/peak memory and served-time throughput, with explicit fallback on unsupported shapes.
3. Run synchronization validation with host-visible and staging buffers, aliased views, copy/fill interleaving, and direct greedy readback. Test at 127/128/129 dispatches and cross-queue ownership transfers; make a missing sync guard a test that demonstrably fails.
4. Induce CPU worker stalls, invalid sequences, storage delay, and out-of-budget allocation. Measure p50/p99 (50th/99th-percentile) idle and timeout paths. Verify no cache visibility bug, reset, deadlock, or double publication. Compare 0 and 200 µs TP spin at equal model settings and CPU load.
5. Alternate cold matched baseline/modified runs (`A,B,B,A`), separate prompt/decode and kernel/end-to-end times, and report the driver, model, active rows, context, tokens/s, correctness and memory. Mark the proposed capability/crossover tables as local starting points unless measured.

- [TensorFold forensics](../../../../../docs/forensics/tensorfold.md): `qmm_q4_vec4.comp`, `qmm_q4_tile_rows.comp`, `commands.zig`, `greedy.zig`.
- [llama.cpp](../../../../../docs/forensics/llama-cpp.md), [baseline source audit](../../../../../docs/forensics/tip-of-main-silent-baselines.md) and [attention/register analysis](../../../../../docs/cross-pollination/attention-uma-and-register-diet.md): `ggml-vulkan.cpp`, shader tiers, subgroup clamps, TP.
- [uzu](../../../../../docs/forensics/uzu.md) and [ExecuTorch](../../../../../docs/forensics/sota-ecosystem.md): Adreno register construction, Wave32, and capability-gated portable quantized matmul.
- [Magnitude](../../../../../docs/forensics/magnitude.md) and [RustingStrata](../../../../../docs/forensics/strata-and-rustingstrata.md): compiler workarounds, residency, expert pricing, watchdog/replay.
- [Verification and batching synthesis](../../../../../docs/cross-pollination/tensorfold-verification-pdl-and-fsr.md) and [cross-runtime synthesis](../../../../../docs/cross-pollination/wave3-14-runtime-synthesis.md): portability proposals; distinguish them from measured receipts.
