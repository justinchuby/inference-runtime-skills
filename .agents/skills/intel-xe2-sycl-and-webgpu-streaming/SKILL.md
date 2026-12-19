---
name: intel-xe2-sycl-and-webgpu-streaming
description: Optimize Intel Arc/Lunar Lake Xe2 SYCL/ESIMD kernels via (rows, heads, slices) L2-hot KV grids, 27-bit DPAS precision contracts, and 16-lane subgroup split-KV, plus browser/native WebGPU via 4 MiB offset-sorted weight streaming and direct EM_ASYNC_JS mapAsync.
surprise_score: 7.8
surprise_tier: 3
effectiveness_score: 7.1
effectiveness_tier: 3
---

# Intel Xe2 Long-Context Compute & WebGPU Streaming

## When to Use

### Mental Model (First Principles)

Every new token needs information from earlier tokens, stored as keys and values. When several candidates share that history, nearby work can fetch each chunk once and reuse it from cache. On Xe2, groups of 16 lanes can feed a dedicated matrix unit, but each lane still needs fast registers for its part of the answer. In a browser, loading the entire model into program memory before uploading it wastes a second copy and can exceed the browser's address space. Feed the GPU small pieces and let the browser tell you when a result is ready instead of repeatedly asking a timer.

- Profile Xe/Xe2 compute on Intel Arc (notably Battlemage BMG-G31/Arc Pro B70) and Core Ultra Lunar/Arrow Lake using SYCL (portable C++ device programming), ESIMD (Explicit Single Instruction, Multiple Data), Level Zero (low-level device API), or OpenVINO (Intel inference and device-partitioning runtime). Check the actual architecture and device ID; not every Arrow Lake GPU is Xe2.
- Use the browser path if startup memory or readback latency dominates on WebGPU (browser GPU API, also exposed natively by Dawn), especially in Wasm32 (32-bit-addressed WebAssembly).
- Start by isolating cache/bandwidth, register spills, host boundaries, and loading peak memory; use the [Xe2 and WebGPU reference](references/xe2-sycl-and-webgpu-matrix.md) for kernel and lifetime details.

For OpenVINO GPU and NPU, [audit HETERO partitions](references/xe2-sycl-and-webgpu-matrix.md#openvino-gpu-and-npu-placement-experiments) and separate shape compilation from prompt and generation costs.

## Quantitative Crossovers & Equations

| Decision | Measurement or cost model |
| --- | --- |
| Put rows on the fast axis of Split-KV | Split-KV divides the key/value history into slices and merges partial attention results. With a 512 KiB slice, 8 verify rows can request 4 MiB from device memory without reuse, or ideally 512 KiB if the slice stays in L2 (second-level cache). `(rows, heads, slices)` gives +23% at 32K and +33% at 131K tokens on BMG-G31 (`9952ca533`/`#2595`); below 12K, INT8 (8-bit integer) KV was 2–4% slower in this layout. |
| Parallelize deterministic attention merge | Use 16 subgroups × 16 lanes = 256 work-items per `(head,row)` on the measured Xe2 path, with fixed slice order. At 121K plain decode, +39.8% with BF16 (bfloat16) KV and +42.2% with INT8 KV (`8a1302e10`). |
| Pack exponentials across heads | With 6 query heads per KV head, two exponentials/head means 12 scalar issues. One SIMD16 (16-lane vector) issue replaces them; special-function unit (SFU) issues drop 12×, not whole-kernel time. Drafted throughput rose 4.9% at 121K (`38a69cd74`). |
| Price speculative width by accepted tokens | Maximize `expected accepted tokens / step_ms`, pricing KV scan time at the live context. At 121K, a fixed 15-wide tree fell to 13.12 tokens/s vs 26.89 at width 3 (−51%); adaptive width recovered +6.17% over fixed 3 there while retaining 127 tokens/s at short context. |
| Bound browser memory and timers | Wasm32 has at most 4 GiB address space (4,294,967,296 bytes; usable heap may be smaller). Offset-sorted 4 MiB reads keep the cited Wasm heap under 64 MB, separate from the 20 MB JavaScript ring and GPU allocation. A nested timer's ∼4 ms penalty changes a 6 ms step from ∼167 to 100 tokens/s; await the mapping Promise to remove the timer, not the GPU work. |

## Step-by-Step Optimization Recipe

1. **Schedule attention around KV reuse.** Map the NDRange (multidimensional work grid) so adjacent linear workgroup IDs vary `row`, then `kv_head`, then `slice` (do not assume SYCL dimension 0 is fastest). For each row/head, emit per-slice `(max_score, normalizer, weighted_values)`; merge with a fixed ascending slice order and 16 SIMD16 subgroups. Keep tiny-context and INT8 alternatives and verify masks, tails, and empty ranges.
2. **Pack the expensive math.** In grouped-query attention (GQA), several query heads share one KV head; for six heads, place old-max and new-score deltas in lanes `0..5` and `8..13`, issue one `exp`, and use `sub_group_broadcast` (read another lane) to return factors. Check vector math against the exact scalar implementation. Use the `xe2_dpas` model (`9f5de6f20`) for DPAS (Dot Product Accumulate Systolic) on Intel XMX (Xe Matrix Extensions): grouped products align to a floored 27-bit mantissa window before the prior accumulator is added with round-to-nearest, ties-to-even. Inspect the compiled `.ze_info` (Level Zero metadata) for GRF (general register file) count and zero spill bytes.
3. **Repack quantized weights for actual loads.** Use plane-disjoint SOA (structure of arrays) rather than interleaved records, so 2D block loads can fetch only codes. Test 128 GRFs for narrow kernels and 256 when fused or wide. SIMD8 16×16 K-quant (block-quantized weight) tiles gave 1.72× on Intel Vulkan (`#32706`); this is independent of SIMD16 attention. For affine `Q2_K` two-bit codes, `scale_code*q <= 15*3 = 45` fits signed INT8. Run two integer DPAS operations for the scale and minimum terms, then apply real scales and subtract in float32; do not expand weights to half floats.
4. **Keep routing and readback compact.** Use `topk_part` then `topk_merge` (`2a00e2ced`) for the highest `k` scores (`k<=64`), preserving tie order and non-finite status. For mixture-of-experts (MoE), bin tokens on-device by count → scan → scatter (`#30156`, 116→67 s). Tensor parallelism (TP) shards the math within each layer across devices and orders peer exchanges explicitly (`#24152`, +78.6% over assigning whole layers to devices on its decode fixture).
5. **Make cross-device aliases explicit.** Use one OpenVINO `NPUW_WEIGHTS_BANK` for static prompt processing (prefill) and generation (decode). Keep CPU, integrated GPU (iGPU) and neural processing unit (NPU) partition views of USM (unified shared memory) in `invocation_context.cc`, with import/access/lifetime checks and explicit ready events. Reclaim immutable source-file pages only after independent import via `MADV_DONTNEED` (OS advice to discard pages); never discard live aliased pages or mutable private metadata.
6. **Stream WebGPU weights, then await only what is needed.** Sort tensor byte offsets, `ReadAndDiscard` in 4 MiB chunks, and `queue.writeBuffer` into aligned GPU shards within device buffer/binding limits. On network loads, tee into cache and compilation through a 20 MB JavaScript ring; don't reclaim a borrowed slice until the consumer advances. Copy a 4-byte token ID to a staging buffer, enqueue the next GPU-only step before host wait when valid, and await `GPUBuffer.mapAsync` in `EM_ASYNC_JS` (Emscripten asynchronous JavaScript bridge). Reuse bind groups for stable shapes.
7. **Pace encoder preparation.** Start `prep_depth=2` (two steps prepared, not submitted) for exclusive solo decode. Set it to `0` for interleaved models or when the GPU is shared with the user interface (UI); bound submissions and measure frame time. If CPU-side inputs or a single-bank KV hazard require the current token, disable lookahead.

### Naive (Slow/Broken)

```text
for row, kv_head, slice: launch(split_kv(row, kv_head, slice))
host_logits = copy_all_rows_and_vocab_from_gpu()
upload(read_entire_file_into_wasm())
while not mapped: emscripten_sleep(1)
```

### Optimized (Fast/Safe)

```text
for linear_workgroup_id in grid:
    row   = id % rows
    head  = (id / rows) % kv_heads            // integer division
    slice = id / (rows * kv_heads)
    split_kv(row, head, slice)                // logical map, one grid launch
merge_fixed_order(16_subgroups_per_row_head)
readback = submit_topk_then_copy_compact_candidates_or_sampled_id()
for span in file_offset_order: read_and_discard_upload(span, chunk=4_MiB)
submit_next_if_dependencies_and_buffer_banks_allow()
token = await_native_map_promise(readback)     // copy ID, then unmap
```

The attention and browser snippets are independent patterns. For 248,320 float32 scores, copying a full row costs 993,280 bytes; 64 `(score, id)` pairs are 512 bytes plus the status word. Make selection and transfer bytes visible in the profiler.

## Cross-Engine Evidence

| Engine and anchor | Evidence and scope |
| --- | --- |
| TensorFold `9952ca533`, `8a1302e10`/`e8acff2b1`, `38a69cd74` | BMG-G31 L2 layout, 256-work-item merge, and packed exponentials; all `2^32` float32 bit patterns matched scalar `exp` on Intel Graphics Compiler (IGC) 2.41.5. Requalify on compiler changes. |
| TensorFold `9f5de6f20`, `2a00e2ced` | Bit-accurate DPAS reference with planted model faults; device top-k returns compact candidates and explicit non-finite status. |
| llama.cpp `#29864`, `#30156`, `#24152` | Small/medium multi-column XMX, device MoE 1.73×, SYCL TP +78.6%. Reorder and dual-DPAS are source mechanisms, not those measurements. |
| llama.cpp `4577932fa`/`#32172`; ExecuTorch `69e414e5` | OpenVINO sharing and source-page reclaim cut host RSS (resident set size) by 43% (5,765→3,314 MiB); separate partition-compile peak fell 6.02→4.27 GiB. |
| LiteRT-LM `35b09b18`, `1f8e234e`, `fd03d1c3`, `b3c1a85366` | Offset streaming, JavaScript network tee, direct mapping (~4 ms/token timer removed), and conditional prep depth; heap, GPU memory and JS memory are separate budgets. |

## Anti-Patterns & Reverted Traps

- **Treating Xe2 DPAS as a scalar float32 dot or SIMD16 as universal.** Hardware groups terms and floors alignment; qualify exact output and verify GRFs/spills for each device and kernel.
- **Keeping the wide draft tree at 121K or forcing the cache-hot grid at every length.** Charge verify attention and merge as context grows; test dense/INT8 around 12K. Do not assume launch order guarantees exact traffic.
- **Prefetching later KV on Intel Arc SYCL.** Strata `48db640eb` on B70 corrupted token 1 and lost 15%; disable that asynchronous path unless requalified.
- **Calling all shared pointers zero-copy.** Linux/Windows iGPU file mapping plus upload can double memory; detect actual imports. Discard only independent immutable source pages after import, not copy-on-write graph patches.
- **Using a browser timer to poll completion or ringing the staging buffer too early.** Nested `setTimeout(...,0)` can cost at least 4 ms; await the Promise, copy the value before unmap, and reuse the buffer only after both device work and host read complete.

## Verification Contract

1. Record Intel device/driver/compiler and dispatch path. Compare L2 hit rate and device-memory bytes for old/new grids at 8K, around 12K, 32K and 121–131K context, one and many verify rows, both KV formats. Gate on accepted tokens/s, not raw verify rows/s.
2. Use `xe2_dpas` differential tests for half/BF16 and special values, verify zero compiled spills (`spill_mem_size == 0`) and fixed merge results; test five repeat runs, ragged tiles and cancellation. Planted accumulator/tail faults must fail.
3. Compare device top-k and MoE against host references including equal scores, non-finites and uneven bins; verify the returned bytes and replay fixed-seed sampled streams. Monitor TP peer failures without hanging.
4. Track OpenVINO host resident memory, per-partition alias/copy counts and ready-event order; measure peak compile separately from post-import RSS. Exercise an incompatible importer and a delayed consumer.
5. Load a multi-GB fixture on a browser and native Dawn. Track Wasm heap, JS ring occupancy, GPU allocations, cold first-token latency and stalls; inject network cancellation and mapping failure. Compare solo vs shared pacing, assert no timer polling, and check frame-time tail latency.
