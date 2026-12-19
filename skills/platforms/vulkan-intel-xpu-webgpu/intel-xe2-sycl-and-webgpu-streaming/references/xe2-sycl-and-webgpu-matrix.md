# Intel Xe2 kernels, OpenVINO partition memory, and WebGPU streaming

**Reading key:** **Code** denotes observed mechanisms, **Measurement** denotes a specific receipt, and **Start here** denotes a proposed default to remeasure. Native Intel compute and WebGPU solve different problems; the browser does not expose Intel-specific matrix instructions even on the same GPU.

## 1. Select the execution path by device and kernel

SYCL is the portable C++ device programming model; ESIMD (Explicit Single Instruction, Multiple Data) exposes explicit vector operations. Level Zero is Intel's low-level queue, allocation, and device API. XMX (Xe Matrix Extensions) are Intel matrix execution units; `dpas` is Dot Product Accumulate Systolic. A subgroup is a group of lanes that can exchange register values, and SIMD16 means one instruction operates on 16 lanes. Dawn implements WebGPU in browsers and natively; Wasm32 is the 32-bit-addressed WebAssembly engine.

| Backend / device family | Candidate instruction or layout | Selection constraint |
| --- | --- | --- |
| Xe-HPG Arc A770 | Subgroup vector kernels; XMX or Vulkan matrix tile if supported | Qualify separately from Xe2. Do not assume the Battlemage DPAS numerical contract. |
| Xe2 Battlemage (`BMG-G31`, Arc Pro B70; smaller BMG variants on Arc) | `[[sycl::reqd_sub_group_size(16)]]` for compatible attention work; ESIMD `lsc_load_2d` for 2D block loads into XMX operands | Query subgroup and workgroup limits and profile device-specific L2 (second-level cache) capacity. |
| Lunar Lake / Arrow Lake Core Ultra | Select by actual Xe GPU device/architecture and XMX capability; CPU/iGPU/NPU graph partition options | Integrated GPU (iGPU) memory is shared physically, but not all pointers are shareable; some Arrow Lake variants are not Xe2. |
| Intel Vulkan K-quant | 16×16 cooperative-matrix tile at SIMD8 (`51f49dbdf`, `#32706`) | 1.72× geometric mean across measured quantized matmuls; not a prescription for SYCL attention. |
| OpenVINO | Compiled CPU/iGPU/neural processing unit (NPU) partitions with device-specific tensor views | Import contracts and event ordering must match; fall back to copies if required. |
| WebGPU / Dawn | Portable browser compute, `GPUBuffer`, feature-gated shader half precision | Query adapter and device features/limits. Use the native or JavaScript completion API as appropriate; no vendor subgroup assumption. |

**Shape rule:** Prefer a matrix-vector kernel for a single token when the tile would be empty. llama.cpp `196144830`/`#29864` uses multi-column ESIMD DPAS for small/medium batches (`B=2..80`) between matrix-vector and reorder-plus-oneDNN (Intel's neural-network kernel library) matrix-matrix paths. Benchmark the crossover after including repack. `#29171` routed strided-V multi-head latent attention (MLA) to oneMKL scaled dot-product attention, `432.8→1292.3 tokens/s` (2.99×) at 8192-token prompt prefill.

## 2. Keep one KV slice hot across verify rows

The key/value (KV) cache holds past-token features. Split-KV divides the history into slices, computes partial softmax statistics, then merges them. Draft verification can score multiple query rows in one round. If every row walks every slice before the next row starts, a context larger than L2 can evict each slice before it is reused.

```text
Bad order:  q0 h0 s0, q0 h0 s1, ..., q1 h0 s0, q1 h0 s1, ...
L2-hot:     q0 h0 s0, q1 h0 s0, ..., q0 h1 s0, q1 h1 s0, ...
flat_id = ((slice * num_kv_heads) + kv_head) * num_rows + query_row
query_row = flat_id % num_rows
kv_head   = (flat_id / num_rows) % num_kv_heads
slice     = flat_id / (num_rows * num_kv_heads)
```

Use a single NDRange (multidimensional work grid) with this fastest-varying *logical* row axis. If using multiple dimensions, confirm device linearization with a trace or map from a flat ID. Hardware can reorder groups, so L2 reuse is a probability, not a dispatch guarantee. For eight rows and a 512 KiB slice, ideal read reuse saves 3.5 MiB of device-memory traffic per shared slice; metadata, other kernels and capacity reduce actual savings.

**Measurement (`9952ca533`/`#2595`):** BMG-G31 drafted decode `85.1→90.1 tokens/s` at 8K (+6%), `37.3→45.9` at 32K (+23%), `11.4→15.1` at 131K (+33%). INT8 KV already fit cache better below 12K and the new grid lost 2–4% there; switch by current shape and format, not model name.

### Merge 16 subgroups in a fixed reduction order

Each slice provides `(m,z,p)`: maximum score, sum of exponentials relative to `m`, and unnormalized weighted value vector. To merge two nonempty slices, `m'=max(ma,mb)`, `wa=exp(ma−m')`, `wb=exp(mb−m')`, `z'=wa*za+wb*zb`, `p'=wa*pa+wb*pb`. Return `p'/z'` after all slices. Example: `ma=5, mb=4, za=2, zb=3` gives `z'=2+3/e≈3.104`. Skip empty/masked slices explicitly to avoid `exp(−∞−(−∞))`.

```text
for (query_row, head) in merge_grid:            // one workgroup per result
    worker_count = 16 subgroups * 16 lanes     // 256 work-items
    cooperatively load per-slice maxima, sums and value tiles
    for slice in ascending_index_order:
        update each assigned output component using that slice's statistics
    normalize using the same ordered aggregate z; store active components
```

**Code/measurement (`8a1302e10`, `e8acff2b1`):** 16 cooperating subgroups replaced one; keep the per-output reduction order independent of subgroup arrival. At 121K plain decode, bfloat16 (BF16) KV yielded `13.81→19.31 tokens/s` (+39.8%); 8-bit integer (INT8) KV `14.61→20.77` (+42.2%). The observed merge gain is distinct from the drafted-grid measurement.

### Pack exponentials and price the tree by live context

Grouped-query attention (GQA) shares one KV head across several query heads. For six heads, pack the two exponential arguments per head into a single subgroup. `m` is the old maximum, `sc` is the current score, and `mn` is the new maximum.

| SIMD16 lane range | Input to one vector `exp` | Consumer |
| --- | --- | --- |
| `0..5` | `m[h]−mn[h]` | Old sum/value rescaling for head `h` |
| `8..13` | `sc[h]−mn[h]` | New score weight for head `h` |
| `6..7`, `14..15` | Defined neutral inputs | Unused; still participate uniformly |

Use `sub_group_broadcast` to read each factor from its source lane; do not diverge around subgroup operations. `38a69cd74`/`2aa76b383` compared scalar vs packed `exp` for **all 2^32 IEEE-754 float32 bit patterns**, zero mismatches on Intel Graphics Compiler (IGC) 2.41.5. SFU (special-function unit) issues fell 12×; drafted decode gains were +1.3%, +3.0%, +4.9% at 8K, 29K, 121K. The proof applies to that build/math mode, not arbitrary exponent approximations.

**Code/measurement:** The `xpu-qwen27-lone-tree-width` receipt prices verification by live KV length. Fixed width 15 was 127 vs width-3's 85 tokens/s at short context but `13.12 vs 26.89 tokens/s` at 121K (−51%). Adaptive width retained the short-context rate, then outperformed fixed 3 by 6.17% at 121K. Start with a small ladder, score `expected accepted tokens/(draft_ms + verify_ms + commit_ms)`, and reprice if KV format/layout, merge cost, or acceptance changes. Never benchmark only attempted draft tokens.

## 3. Treat DPAS as a hardware arithmetic contract

FP16 is IEEE half float, BF16 is bfloat16, and TF32 is a 32-bit float representation with reduced fraction precision in the matrix operand path. A sequential float32 reference does not reproduce Xe2's grouped product alignment. The `xe2_dpas` simulator (`9f5de6f20`, `zig/src/core/contract/xe2_dpas.zig:1–75,224–290`) models Battlemage observations, not a generic SYCL rounding guarantee.

| Input/behavior | Xe2 contract to simulate and test |
| --- | --- |
| FP16/BF16 | Products are grouped by four before the matrix accumulation step. |
| TF32 | Groups of two products; model the operand's 10 fraction bits. |
| Alignment | Use a floored 27-bit mantissa window anchored to the larger exponent of the product group and nonzero running sum (if running sum is zero, use the group). |
| Accumulator writeback | Add the prior accumulator last with round-to-nearest, ties-to-even (RNE). Preserve the exact observed operation order. |
| Exceptional inputs | Check zeros, subnormals, infinities and canonical NaNs (`0xffc00000`) through the observed precision path, not host compiler fast math. |

```text
for group in hardware_product_groups(operands):
    e = group_exponent_or_max_with_nonzero_running_sum(group, running)
    running = model_floored_27bit_group_accumulate(group, running, exponent=e)
return model_add_accumulator_last_rne(running, prior_acc)
```

Pseudocode names reference procedures; use the bit model for exact shifts, signs and special cases. Cancellation and exponent spread expose rounding faults. The simulator was checked against 17 deliberately wrong hardware models. Do not introduce arbitrary flush-to-float32 intervals as an arithmetic fix; a new reduction order needs a new correctness and speed receipt.

Inspect `.ze_info` (Level Zero compiled-kernel metadata): record GRF (general register file) count and require `spill_mem_size == 0` for selected hot variants. In llama.cpp `esimd.hpp:1035–1037`, `fattn-common.hpp:858`, start at 128 GRFs unless fused or `NC >= T::nc_wide` (`NC` is column count), then try 256. A larger register allocation can halve resident threads; check occupancy and throughput rather than just spill counters. If a device/compiler lacks the metadata, profile scratch rather than marking it zero.

## 4. Repack quantized weights for contiguous matrix loads

An array of structures (AoS) interleaves each block's codes and scales. A structure of arrays (SOA) places each data plane contiguously across the tensor. Remove metadata-stride skips inside `lsc_load_2d`; metadata stays indexed by the same block number `nb`. Preserve tail padding and the file's exact nibble order.

| GGUF weight type (model tensor container) | SOA bytes for `nb` blocks, except where noted |
| --- | --- |
| `Q6_K` | `[low:128*nb][high:64*nb][scale:16*nb][d:2*nb]` |
| `Q4_K` | `[codes:128*nb][scales:12*nb][d/min:4*nb]` |
| `Q5_K` | `[codes:128*nb][high:32*nb][scales:12*nb][d/min:4*nb]` |
| `Q8_0` | `[signed byte codes:nrows*K][half scales]`; `K` is reduction width |

**Code:** llama.cpp `esimd.hpp:706–985`, `dequantize.hpp`, and `dmmv.hpp` use disjoint planes for 2D loads and a fused dequantize/matrix-vector/activation pair. RustingStrata `f16_expert_pair.hpp` pairs two experts with `load_2d` plus hardware VNNI (Vector Neural Network Instructions) packing, `xmx::dpas<8, NT, float>`, clamped IEEE division in SwiGLU (gated activation), and a ternary two-bit pair-down layout (`RowBytes=180`). Measure memory, tails and end-to-end behavior before adopting the expert-specific layout.

### Keep affine Q2_K on the integer engine

For each weight, `w = d*scl*q − dmin*mc`, where `d,dmin` are real block scales, `q` is 2-bit, and `scl,mc` are 4-bit sub-block codes. `scl*q <= 15*3 = 45` fits a signed byte exactly. Form `Bs = scl*q`, `Bm = mc` as signed-byte matrices and let `A` be the signed-byte activations for the K-group.

```text
scale_dot = DPAS_s8s8_to_s32(Bs, A)      // int32 dot product
min_dot   = DPAS_s8s8_to_s32(Bm, A)
output   += activation_scale * (d*scale_dot - dmin*min_dot)
```

`esimd.hpp:1076–1122` uses a packed four-byte multiply with replicated scale and no carry into the next byte (`45<256`), and builds the minimum operand by `mc*0x01010101u`. An all-ones tile is valid for *uniform*-minimum types (pull the min outside the dot), not a replacement for sub-block minima that differ. If one term has `q=3`, `scl=15`, `mc=4`, `A=-2`, the integer products are `−90` and `−8`; with `d=0.1`, `dmin=0.25`, `activation_scale=0.5`, the result is `−3.5`. Keep accumulation and scaling groups aligned and prove int32 cannot overflow for the chosen reduction width.

## 5. Eliminate host metadata round trips

- **Top-k (`2a00e2ced`, `3c29352e8`):** `topk_part` selects candidates from independent vocabulary spans per verify row; `topk_merge` merges the survivors into the global `k<=64`, ORs explicit non-finite status, and preserves the reference tie-break key (e.g. score then token ID). Copy only the required IDs/scores/status. A 248,320-element FP32 row is 993,280 bytes vs 512 bytes for 64 score/ID pairs, plus status. Do not use a finite sentinel that could outrank valid logits.
- **Device MoE (`40e90d3f7`, `#30156`):** Mixture-of-experts routing uses expert IDs on-device. Count assignments per expert, prefix-sum counts to yield disjoint bins, scatter token/route indices, execute populated expert work, then scatter/reduce into original token order. Preserve top-k route weights and handle empty bins. The measured `gpt-oss-20b` run went from 116 to 67 s (1.73×).
- **Tensor parallelism (`bd561784e`, `#24152`):** TP shards the math within each layer rather than assigning whole layers to devices. SYCL TP gained +78.6% over layer splitting in the cited 128-token generation test. Keep peer buffer ownership and dependencies explicit; measure communication time and handle peer failure.
- **Reverted path (`48db640eb`):** Strata's CUDA-style layer-ahead asynchronous KV prefetch on Arc Pro B70 SYCL/Level Zero command lists corrupted token 1 and lost 15%. Keep it off unless event/ownership correctness and throughput are independently requalified.

## 6. OpenVINO: distinguish aliasing, weight ownership, and page reclamation

1. Share one `NPUW_WEIGHTS_BANK` (OpenVINO NPU wrapper weight storage) across fixed-size prefill chunks and stateful decode. `4577932fa`/`#32172` folds the prefill graph (`NPUW_FOLD=YES`) but leaves decode folding off so weights are not also duplicated in folded form.
2. At a graph partition boundary (`invocation_context.cc`), construct CPU/iGPU/NPU views of the backing USM (unified shared memory) allocation with byte offsets, shape, strides, data type and alignment. Confirm each consumer can import the exact allocation/handle in its context; sharing physical DRAM does not give automatic pointer compatibility.
3. Publish producer completion (queue event or external fence as supported) before consumers read; retain the backing allocation through the last consumer. If an import or layout is incompatible, do an explicit copy/convert with its own dependency. Treat a converter as a copy in telemetry.
4. Once compilation/import owns the constants independently, reclaim immutable source-file pages with Linux `madvise(MADV_DONTNEED)` (or release the corresponding Windows locked pages, `VirtualUnlock`, where applicable). Do not discard live aliased pages or private copy-on-write graph/shape metadata: LiteRT-LM `df33afedd2` documents silent loss of patched shapes.
5. On Linux/Windows iGPU loaders with no actual imported alias, avoid mapping the entire file and uploading it into a second allocation; use staged reads and release spans (`llama.cpp #26081`). Keep peak compiler storage, host resident set size (RSS) and GPU residency separate.

**Measurements:** llama.cpp's OpenVINO import/reclamation path reduced host RSS from 5,765 to 3,314 MiB (−43%). ExecuTorch `69e414e5` separately reduced peak OpenVINO partition-compilation RSS from 6.02 to 4.27 GiB. Neither measurement proves that all CPU/iGPU/NPU boundaries alias on a new driver.

### OpenVINO GPU and NPU placement experiments

Start with the runtime version, plugin and driver versions, device IDs, artifact digest, input shapes and a forced token trace.
Keep prompt ingestion, generation and concurrent requests separate in every comparison.
The [OpenVINO 2026 NPU device guide](https://docs.openvino.ai/2026/openvino-workflow/running-inference/inference-devices-and-modes/npu-device.html) limits HETERO support to some models.
Treat compilation and execution of the exact graph as admission tests.
A GenAI pipeline accepting an NPU target does not establish that its state can cross plugins.

| Symptom | Experiment | Evidence to retain |
| --- | --- | --- |
| GPU latency spikes on new shapes | Replay small → large → small → large, then reverse the order in a fresh process. Repeat fixed shapes until dispatch stabilizes. | Allocation high-water mark, kernel names, compilation events and per-shape latency |
| Prompt time barely changes with length | Sweep actual prompt length around the configured chunk boundary with fixed context capacity. | Valid and padded rows, chunk count, time to first token and peak memory |
| Adding a device slows a graph | Compare the best single device with automatic and explicitly coalesced partitions. | Actual subgraphs, boundary tensors, waits, conversions and end-to-end time |
| More requests improve throughput only | Separate single-request latency from steady throughput and queue time. | In-flight request count, stage overlap and p95 latency |

**GPU specialization.** The [GPU plugin guide](https://docs.openvino.ai/2026/openvino-workflow/running-inference/inference-devices-and-modes/gpu-device.html) describes generic kernels that can run while specialized kernels compile asynchronously.
A larger shape can also force reallocation.
To separate the two, replay a previously unseen shape below the existing high-water mark, then introduce a new maximum.
Compare static and bounded dynamic builds at the same useful row count.
Warm recurring production shapes under a realistic memory budget and retest after a long tail of rare shapes.
Report first process load, first occurrence per shape and steady execution separately.

**NPU phase selection.** For the [2026 GenAI LLM pipeline](https://docs.openvino.ai/2026/openvino-workflow-generative/inference-with-genai/inference-with-genai-on-npu.html), budget context as `MAX_PROMPT_LEN + MIN_RESPONSE_LEN`.
Count template tokens and retained turns against the prompt allowance.
For example, a 4096 + 512 configuration with 3584 prompt tokens leaves at most 1024 context positions for output.
An earlier stop remains possible.
Hold that budget fixed and compare `PREFILL_HINT` values `STATIC` and `DYNAMIC` at short, common and tail lengths.
Test `GENERATE_HINT` values `FAST_COMPILE` and `BEST_PERF` independently.
For an extra cold cost C and positive savings S per generated token, require more than C/S generated tokens over the executable lifetime to recover compilation.
Repeat on a cache hit and include any prefill difference in the request cost.

**HETERO partition audit.** Follow the [heterogeneous execution guide](https://docs.openvino.ai/2026/openvino-workflow/running-inference/inference-devices-and-modes/hetero-execution.html).

1. On a fresh graph, inspect `query_model` and compile the requested priority order. Log unsupported operations and rejected shapes.
2. Enable `OPENVINO_HETERO_VISUALIZE` for a diagnostic run. Compare `hetero_affinity_*.dot` and `hetero_subgraphs_*.dot` with execution profiling. Count every transition on the critical path.
3. For a small unsupported island, try moving adjacent operations onto the same device to cross at a smaller tensor. Initialize a complete affinity map before overriding selected nodes. Recompile from a clean graph for the automatic control.
4. Estimate each materialized edge as elements × storage bytes × traversals. A single FP16 [1,512,4096] activation is 4 MiB. A return edge of equal size doubles the logical traffic. Measure physical copies separately.
5. Compare saved compute against exposed synchronization, packing and transfer time. Use interval unions for overlaps. Recheck logits and cache state with visualization disabled.

Pipeline distribution partitions a graph into stages. A prefill/decode handoff instead needs compatible state across two executions.
Before trying a handoff, enumerate KV and recurrent owners, dtypes, strides, positions, visibility fences and rollback behavior.
Compare the first continuation after migration against a single-device replay, including a partial final chunk.
If the runtime cannot export the required state, keep that request on one device and test independent request routing.

### OpenVINO regression fixtures

- **Partition contraction.** Give A → B → C affinities X → Y → X. Merging both X nodes into one execution unit would create X → Y → X at the partition level. Verify topological order after grouping, including shared constants and fan-out. Count distinct producer ports, consumer edges and measured transfers separately.
- **Concurrent specialization.** Send two first requests for the same new shape. If the generic kernel cannot serve the actual layout and fused epilogue, keep a single synchronous build for the key. Otherwise test background compilation under load. Check duplicate compilation, output parity and scratch ownership.
- **Quantized projections.** The [pinned GPU selector](https://github.com/openvinotoolkit/openvino/blob/cff7a63ade9298e22945708cc400a7f461a64570/src/plugins/intel_gpu/src/graph/primitive_inst.cpp#L1857-L1877) disables the fully connected async candidate for compressed i4/u4 weights when the product of input extents before the final axis differs from one. Check one and multiple effective rows separately before assuming a warmup miss.
- **Prefix reuse.** Treat the local common prefix as a proposal. Continue only from the length accepted by the compiled backend for this turn. Test a shorter grant, zero grant, failure and retry against full replay.
- **Padded recurrence.** For a matched update S′ = exp(g) S + b U with finite U, a padded step needs g=0 and b=0. Preserve convolution history immediately before the first valid input for left padding. Compare a partial second chunk against an unpadded continuation with nonzero history. Include an unmasked negative control.

See the [OpenVINO and GenAI source history](../../../../../docs/forensics/openvino-gpu-npu-hetero.md) for the individual fixes and the limits of the state rewrites.

## 7. WebGPU: stream by byte offset, not by whole file

Wasm32 can address at most 4 GiB; usable linear memory is often smaller. Loading a 3 GB file into Wasm and uploading another 3 GB to the GPU looks like one model but temporarily owns two copies. A bounded loader splits the source span, not the model graph's tensor semantics.

```text
parse_header_and_validate_spans(); use wide source byte offsets
planned = stable_sort(requested_external_weights, by=file_offset)
for tensor in planned:
    for part in aligned_gpu_shard_spans(tensor, device_limits):
        while part.bytes_left > 0:
            n = min(part.bytes_left, 4 MiB)
            live_view = ReadAndDiscard(part.file_offset, n)
            queue.writeBuffer(part.dst, part.dst_offset, align4_zero_pad(live_view))
            release_staging_after_writeBuffer_consumes_source()
```

**Code (`35b09b18`, `8b4824d9e1`):** `streamed_weights_uploader.cc:35–83` reads metadata first and transfers sorted external weights in 4 MiB chunks. Validate file ranges and integer overflow up front; a forward-only stream must coalesce aliases/overlaps or keep a bounded cache for reuse. Check `maxBufferSize` and `maxStorageBufferBindingSize` separately; honor storage-offset alignment. Pad only where destination padding was allocated (the final partial write needs a multiple of four bytes). Keep the per-model uploader alive across compile/delegate reapplication.

**Code (`1f8e234e`, `tee_stream.ts:20–145`):** Feed the model compiler and persistent cache (Origin Private File System, OPFS, or IndexedDB) from one network fetch using a preallocated 20 MB JavaScript `Uint8Array` ring. Firefox can deliver chunks larger than 2 MB. On wrap, emit two spans or copy only the wrapped fragment into bounded scratch; apply backpressure and handle oversize chunks without unbounded buffering.

```text
ring slots: [free][in-flight borrowed view][queued bytes] ... (circular)
yield subarray(...); release its interval only on next pull/consumer completion
never let writer overtake the oldest interval still owned by either consumer
on cancel/error: release both consumers, close the source and fail the load
```

**Budget:** The staging chunk is 4 MiB; the cited operational Wasm heap stays below 64 MB. Neither includes the 20 MB JavaScript ring, browser network queues, or GPU allocations. Measure all independently, including model compile peaks. LiteRT-LM excludes PowerVR from weight rearrangement (`6b1eb35a23`); profile and gate reordering separately from bounded streaming.

## 8. WebGPU: order token feedback, readback, and encoder preparation

**Code (`fd03d1c3`, `top_k_webgpu_sampler.cc:65–110,580–628`):** Emscripten's `EM_ASYNC_JS` suspends the Wasm caller while the JavaScript Promise settles, via the asynchronous Wasm bridge (Asyncify or JavaScript Promise Integration, JSPI). The Promise continuation runs as a microtask; nested HTML timers such as `setTimeout(...,0)` can be clamped to ≥4 ms after five nesting levels. Awaiting the Promise removes the polling gap, not the device wait.

```javascript
// Body of the asynchronous JS bridge; return a status separately on rejection.
await staging.mapAsync(GPUMapMode.READ, 0, 4);
try {
  const id = new Int32Array(staging.getMappedRange(0, 4))[0];
  return id;                            // copy the value, not a mapped view
} finally {
  staging.unmap();
}
```

- Allocate a 4-byte `COPY_DST | MAP_READ` staging slot for a single sampled token, and use a ring of slots only if each remains unavailable until device completion and host `unmap()`. Copy to the staging slot, submit producer work, then map it. Handle rejected maps and device loss across the bridge. Native Dawn uses its completion/event mechanism rather than browser timers.
- LiteRT-LM `faba3507`/`76feb808` `HandlesInput()` wires GPU sampler outputs (`token_id`, next position, mask) to step `t+1` before host text readback. Enqueue that step before awaiting token `t` only when dependencies allow; with CPU per-layer embedding lookup or a single-bank KV hazard, take the synchronous-safe route (`a24de838`).
- Prebuild bind groups for stable shape buckets. `b3c1a85366` prepares two command buffers ahead for a single model; interleaved main/drafter or multiple models on one `GPUDevice` invalidate speculation, so set `prep_depth=0` (`f8c643809a`). **Start here:** use the same zero-ahead policy when the GPU is shared with a user interface; cap actual queued work and verify frame latency. Preparing a buffer is not submitting it.

## 9. Verification matrix and source anchors

| Gate | Required comparison |
| --- | --- |
| Cache and geometry | Compare old/new axes at 8K, ~12K, 32K, 121–131K tokens with one and multiple verify rows, both KV formats. Record L2 misses/device bytes, partial merge time, and accepted tokens/s. |
| Numerical contract | Check served/ragged shapes, non-finites and adversarial cancellation; repeat five times for deterministic paths. Revalidate packed `exp` on compiler changes and require planted DPAS and tail faults to fail. |
| Binary and transfers | Save `.ze_info`, require zero spills for the selected kernels, and check top-k tie/non-finite behavior and exact bytes transferred. Fault-inject stale events and peer failure. |
| OpenVINO startup | Trace allocation handles/copies per partition, event lifetimes, post-import RSS and peak compile RSS separately. Exercise incompatible imports and page reclamation with live aliases. |
| Browser/native correctness | Stress multi-GB files, out-of-order metadata, 4-byte write tails, Firefox large chunks, cancellation, device loss, and mapping rejection. Test solo and shared-model/UI pacing; record first-token and frame-time tail latency and confirm no timer polling. |

- [TensorFold forensics](../../../../../docs/forensics/tensorfold.md) and [verification synthesis](../../../../../docs/cross-pollination/tensorfold-verification-pdl-and-fsr.md): Xe2 grid/merge, math contracts, width and top-k receipts.
- [llama.cpp](../../../../../docs/forensics/llama-cpp.md), [baseline source audit](../../../../../docs/forensics/tip-of-main-silent-baselines.md), [Strata/RustingStrata](../../../../../docs/forensics/strata-and-rustingstrata.md): SYCL, SOA/DPAS, MoE, TP, Level Zero prefetch and OpenVINO.
- [LiteRT-LM](../../../../../docs/forensics/litert-lm.md), [cold-start and sampling synthesis](../../../../../docs/cross-pollination/cold-start-npu-disaggregation-and-sampling.md), [async pipeline synthesis](../../../../../docs/cross-pollination/async-pipeline-kv-lifecycle-and-moe.md): bounded upload, JS/Wasm lifetimes and model/UI pacing.
