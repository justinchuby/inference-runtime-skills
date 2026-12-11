---
name: intel-xe2-sycl-and-webgpu-streaming
description: Optimize Intel Arc/Lunar Lake Xe2 SYCL/ESIMD kernels via (rows, heads, slices) L2-hot KV grids, 27-bit DPAS precision contracts, and 16-lane subgroup split-KV, plus browser/native WebGPU via 4 MiB offset-sorted weight streaming and direct EM_ASYNC_JS mapAsync.
surprise_score: 7.8
surprise_tier: 3
effectiveness_score: 7.1
effectiveness_tier: 3
---

# Intel Xe2 (`SYCL`/`ESIMD`) Long-Context Kernels & WebGPU Streaming

## When to Use

Load this skill whenever optimizing **Intel Arc / Battlemage / Lunar Lake (`Xe` / `Xe2`)** `SYCL` / `ESIMD` / `oneAPI` kernels (`TensorFold`, `llama.cpp`, `vLLM`) or **WebGPU / Wasm (`Dawn` / `wgpu` / Browser)** inference runtimes (`LiteRT-LM`, `WebLLM`), paired with [zero-bubble-async-pipeline-and-sampling](../../../skills/common/zero-bubble-async-pipeline-and-sampling/SKILL.md) and [liveness-safe-graph-fusion-and-arenas](../../../skills/common/liveness-safe-graph-fusion-and-arenas/SKILL.md):

- **Long-context (`64K–1M`) speculative verification on Intel `Xe2` (`Arc B580` / `Pro B60`) thrashes L2 cache** because standard `(slices, rows, heads)` grid order evicts KV pages between query rows.
- **Intel `XMX` `DPAS` FP16/BF16 matmul subtly diverges from FP32 reference** due to `27-bit` internal accumulator precision.
- **Browser WebGPU crashes with `Out of Memory` loading `2–8 GB` models** (`wasm32` `2–4 GB` heap limit) or wastes `>= 4 ms/token` inside `emscripten_sleep(1)`.

Deep-dive reference: [references/xe2-sycl-and-webgpu-matrix.md](references/xe2-sycl-and-webgpu-matrix.md), [docs/forensics/tensorfold.md](../../../docs/forensics/tensorfold.md), and [docs/forensics/litert-lm.md](../../../docs/forensics/litert-lm.md).

## Quantitative Crossovers & Equations

1. **The L2-Cache-First `(rows, heads, slices)` Grid-Ordering & 16-Subgroup Split-KV Merge Law (`TensorFold 9952ca533 / #2595`, `8a1302e10 / e8acff2b1`)**:
   On GPUs with `8–32 MB` L2 (`Arc B580`: `18 MB`, `Arc Pro B70`), multi-row speculative verify (`M_verify = 4..16`) reading `128K` KV (`> L2`) obeys:
   - **Standard `(slices, heads, rows)`**: Dispatches all KV slices of row `0` first $\implies$ evicts 100% of L2 before row `1` runs (`M_verify ×` DRAM reads!).
   - **Optimal `(rows, heads, slices)` (`blockIdx.x = row`, `blockIdx.y = kv_head`, `blockIdx.z = kv_slice`, `9952ca533` / `#2595`)**: Co-schedules all `M_verify` rows for **one KV slice consecutively across Xe-cores**, reading DRAM **once** and hitting L2 (`+23%` at `32K` and `+33%` at `131K` ctx on `Xe2`). Pair with **16 cooperating subgroups per head** in deterministic slice-order `attn_merge` (`8a1302e10` / `e8acff2b1`, `+39.8% BF16 KV` and `+42.2% INT8 KV` at `121K` plain decode).

2. **Intel `Xe2` `DPAS` `27-Bit` Internal Accumulator Contract (`TensorFold`)**:
   `Xe2` Systolic `DPAS` (`8×16`) accumulates `FP16`/`BF16` products with **27-bit mantissa internal precision** (between FP32 `24-bit` and exact wide accumulators, with flushed subnormals). Periodically re-accumulate long-$K$ (`K >= 4096`) or high-outlier chunks into explicit architectural `float` GRF registers every `256–512` $K$-elements to prevent scale drift.

3. **WebGPU `4 MiB` Monotonic Streaming + Direct `mapAsync()` Law (`LiteRT-LM 60bcb0a9, fd03d1c3`)**:
   - Sorting tensor offsets monotonically and streaming **`4 MiB` slices** (`Blob.slice` / `pread` $\to$ `queue.writeBuffer`) loads multi-GB models inside a `< 64 MiB` Wasm32 heap.
   - Replacing `emscripten_sleep(1)` (clamped by browsers to `>= 4 ms` after 5 nested ticks!) with a direct `EM_ASYNC_JS` microtask `await buffer.mapAsync(GPUMapMode.READ)` saves **`>= 4.0 ms` per decode token**!

## Step-by-Step Optimization Recipe

1. **Intel `Xe2` (`SYCL` / `ESIMD`): Reorder Split-KV Grids, 16-Subgroup Merge, Plane-Disjoint SOA Weights & Dual-`dpas` `Q2_K` (`TensorFold 9952ca533 / #2595`, `8a1302e10 / e8acff2b1`, `38a69cd74`, `llama.cpp ggml-sycl`)**:
   - Launch split-KV FlashDecode with `nd_range` ordered `(rows_in_verify_batch, kv_heads, kv_slices)` so consecutive workgroups hit the same L2 KV slice (`#2595`), and widen `attn_merge` from `1` to `16` cooperating subgroups per `(head, row)` merging slices in ascending index order (`8a1302e10` / `e8acff2b1`)!
   - Repack AoS `GGUF` super-blocks at load time into **3 plane-disjoint SOA arrays** (`[qs | scales | d_dm]`, `ggml-sycl/reorder.hpp`) so `SIMD16` subgroup loads fetch pure quantized payloads with zero header strides, and select `128` vs `256` large-GRF mode (`-ze-opt-large-register-file`) per kernel occupancy!
   - Keep `Q2_K` 100% inside integer XMX `dpas` (never FP16-unpack!) using **dual `int8` `dpas`**: `scl(4b) * q(2b) <= 15 * 3 = 45 < 127` fits lossless signed `int8` (`dpas #1`), paired with `-min(4b) * 1` against pre-ones-filled `int8` (`dpas #2`), applying `d * d8` once in FP32 epilogue (`ggml-sycl/dpas.hpp`).
   - Annotate kernels with `[[sycl::reqd_sub_group_size(16)]]` on `Xe2`, pack GQA `exp` across `SIMD16` subgroup lanes (`38a69cd74`), and disable `mmap` on integrated Intel `Lunar Lake` / `Arrow Lake` GPUs (`Quadrant 2 UMA`).
2. **WebGPU / Wasm: Implement `4 MiB` Offset-Sorted Streaming Loader (`LiteRT-LM 60bcb0a9, 35b09b18`)**:
   - Parse model header metadata only (`< 2 MiB`), sort all tensor descriptors by `file_offset` ascending, and stream sequential `4 MiB` chunks directly into target `GPUBuffer`s (dropping temporary staging slices immediately so Wasm linear memory never holds full weights).
   - Respect `device.limits.maxStorageBufferBindingSize` (often `128 MiB – 1 GiB` in browsers): shard giant weight arenas or KV caches across multiple `GPUBuffer` bindings at layer-group boundaries.
3. **WebGPU Decode Loop: Eliminate Browser Timer Throttling & Redundant Binds (`LiteRT-LM fd03d1c3, faba3507`)**:
   - Keep sampled token transfer to a **single `4-byte` `MAP_READ` staging buffer** double-buffered across steps (`submit(t+1)` before awaiting `mapAsync(t)`).
   - Await `GPUBuffer.mapAsync()` directly inside `EM_ASYNC_JS` (`Asyncify`) — **never poll with `setTimeout(..., 0)` or `emscripten_sleep(1)`**!
   - Pre-build `GPUBindGroup`s per static bucket during warmup; never allocate bind groups inside the per-token JS/Wasm loop.

### Reference `Xe2` L2-Hot Grid Indexer & Browser `EM_ASYNC_JS` Zero-Clamp Wait

```cpp
// 1. Intel Xe2 L2-cache-friendly Split-KV FlashDecode launch indexing
// Co-schedules all M_verify query rows on the SAME kv_slice before advancing slices!
struct Xe2SplitKvCoord { int q_row; int kv_head; int kv_slice; };
inline Xe2SplitKvCoord decode_l2_hot_grid(int group_x, int group_y, int group_z) {
  return {/*q_row=*/group_x, /*kv_head=*/group_y, /*kv_slice=*/group_z}; // NOT (slice, row, head)!
}

// 2. WebGPU/Emscripten direct microtask await (bypasses >=4ms browser timer clamping!)
#ifdef __EMSCRIPTEN__
EM_ASYNC_JS(int32_t, webgpu_await_sampled_token_i32, (int buf_handle), {
  const gpuBuf = Module.webgpuReadbackBuffers[buf_handle];
  await gpuBuf.mapAsync(GPUMapMode.READ, 0, 4); // Resolves on microtask queue (<0.1ms), NOT setTimeout!
  const tok = new Int32Array(gpuBuf.getMappedRange(0, 4))[0];
  gpuBuf.unmap();
  return tok;
});
#endif
```

## Cross-Engine Evidence

| Runtime | Commit / PR | Mechanism | Measured Result |
| :--- | :--- | :--- | :--- |
| `TensorFold` | `9952ca533` (`#2595`), `8a1302e10` / `e8acff2b1`, `38a69cd74` | `(rows, heads, slices)` L2 grid + 16-subgroup Split-KV merge + SIMD16 `exp` + 27b DPAS | **`+23% @ 32K, +33% @ 131K`** verify (`#2595`) & **`+39.8%–42.2% @ 121K`** Split-KV merge on Intel `Xe2` (`Arc Pro B70`) |
| `LiteRT-LM` | `60bcb0a9`, `35b09b18`, `fd03d1c3` | `4 MiB` offset-sorted stream + direct `EM_ASYNC_JS` `mapAsync` | Loads `4B–9B` models in `<64 MB` Wasm heap; **-4.0 ms/tok** decode |
| `llama.cpp` | `ggml-sycl`, `ggml-webgpu` | `SIMD16` `oneDNN`/SYCL reorder + batched WebGPU command encoders | **1.8–2.5×** Intel Arc SYCL decode |

## Anti-Patterns & Reverted Traps

- **Launching Split-KV as `(slices, heads, rows)` on `16–24 MB` L2 GPUs (`TensorFold 9952ca533 / #2595`)**: Turns L2 into a FIFO thrash buffer whenever `KV_bytes > L2_bytes` and `M_verify > 1`.
- **Polling WebGPU fences/callbacks with `emscripten_sleep(1)` or `setTimeout(0)` (`LiteRT-LM fd03d1c3`)**: HTML5 spec clamps nested timers (`depth >= 5`) to **`>= 4 ms`**, capping `100 tok/s`-capable GPUs below `140–200 tok/s`!
- **Reading Entire `.litertlm` / `.gguf` into `Uint8Array` / Wasm Heap before WebGPU Upload (`LiteRT-LM 60bcb0a9`)**: Instantly crashes Chrome/Safari above `2 GB` (`ArrayBuffer` / `wasm32` ceiling).

## Verification Contract

1. Profile `128K` speculative verify (`M=8`) on `Xe2` (or L2-constrained GPU) and verify DRAM read bytes equal **`1.0×` KV size** (not `8.0×`):
   ```bash
   # Compile SYCL/ESIMD for Intel Xe2 (BMG-G21 / LNL) with explicit SIMD16 subgroup check
   icpx -fsycl -fsycl-targets=intel_gpu_bmg_g21 -O3 xe2_flash_decode.cpp -o bench_xe2
   ze_tracer -h ./bench_xe2 --ctx 131072 --verify-rows 8
   ```
2. Verify `Xe2` `27-bit` `DPAS` matmuls pass Gate 3 (`dual_accuracy_gate.py --tier quantized`) at `K = 8192` ([five-gate-verification-and-negative-results](../../../skills/common/five-gate-verification-and-negative-results/SKILL.md)).
3. In Chrome/Edge DevTools Performance trace over 64 WebGPU decode tokens, verify **zero `Timer Fired (>= 4 ms)` gaps** between `GPUQueue.submit` calls and Wasm heap delta `< 64 MiB` during model load.
