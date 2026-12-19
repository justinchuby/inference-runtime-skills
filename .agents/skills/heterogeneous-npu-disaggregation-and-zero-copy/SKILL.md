---
name: heterogeneous-npu-disaggregation-and-zero-copy
description: Disaggregate mobile/PC NPU prefill + GPU/CPU decode + Vision/Audio encoders with 30x role-keyed NPU binary caches, prime magic-number static shape patching, AHardwareBuffer/DMA-BUF zero-copy KV/embeddings, -3 GB single-delegate CPU fallback drops, and COW page protection.
surprise_score: 8.8
surprise_tier: 4
effectiveness_score: 8.0
effectiveness_tier: 3
---

# Mobile NPU disaggregation, zero-copy state, and cold start

## When to Use

### Mental Model (First Principles)

A neural processing unit (NPU) is good at repeating the same large calculation but often needs the input sizes fixed in advance.
Prefill processes many prompt tokens together, while decode usually processes one token at a time.
Let the NPU run the big, predictable transformer blocks and put irregular work, like looking up a word or choosing the next token, on a general-purpose processor.
Two processors can use the same physical buffer without copying it, but one must finish writing before the other reads.
Loading a previously compiled graph saves startup work; it does not make an individual graph invocation faster.

Use this when compilation dominates time to first token (TTFT), a delegate (backend executing part of a graph) retains gigabytes of fallback weights, or prompt padding, buffer copies, and dispatch gaps erase accelerator gains.
Targets include MediaTek NeuroPilot, Google Tensor EdgeTPU and Core ML on Apple Neural Engine (ANE). On Snapdragon, compare [QNN HTP for static graphs, Adreno for GPU-resident work, and direct Hexagon CDSP](references/hexagon-cdsp-hmx-and-vtcm.md) only where batched FastRPC and VTCM-tiled math beat boundary costs.
The key/value (KV) cache stores prior attention keys and values. Per-layer embeddings (PLE) are token-indexed lookups; rotary position embeddings (RoPE) rotate queries and keys by token position. Both may be better outside the static trunk.

Use the [backend and buffer cookbook](references/npu-backends-and-zero-copy-matrix.md) for layout, fences and vendor details. Pair with [liveness and arenas](../../../skills/common/liveness-safe-graph-fusion-and-arenas/SKILL.md) and [KV caching](../../../skills/common/radix-kv-prefix-and-swa-caching/SKILL.md).

For Apple Neural Engine, [verify placement and price each shape](references/ane-placement-and-state.md) with batched controls, output consumption and retained KV buffers across context changes.

## Quantitative Crossovers & Equations

| Decision | Calculate and measure |
| --- | --- |
| Route a phase | `T_path = T_compute + N_calls × T_submit + T_nonoverlapped_boundary` in milliseconds (ms). Include conversion, visibility waits, and staging; use the timeline rather than counting overlapped time twice. If NPU decode is `1.1 + 0.3 + 0.8 = 2.2 ms`, a CPU path at `1.9 ms` wins on that workload. |
| Schedule fixed shapes | Count `pad_frac = (sum(bucket_rows) - real_rows) / sum(bucket_rows)`. For 700 rows, `512+128+128` executes 768 rows, wasting `68/768 = 8.85%`; use a supported exact/short tail or different route if needed. For 720 rows the same buckets waste `48/768 = 6.25%`. **Below 8% is a workload target**, not a guarantee for short prompts. |
| Size KV | For equal K/V shapes, `bytes = 2 × layers × kv_heads × stored_tokens × head_width × bytes/element`. One 128-token page at 24 layers, 4 KV heads, head width 128 and 1 byte/element is 3 MiB (`MiB = 2^20 bytes`) before scales and alignment. Local windows and global layers need different `stored_tokens`. |
| Size context loads | `peak ≈ live weights + live state + graph scratch + source/staging + retained fallbacks`, counting shared allocations once. A 16 MB QNN file-read budget caps that loader's temporary reads, not the total resident footprint. |
| Check quantized zero | For additive offsets, `x = s × (q + zero_point)` gives `q = round(-zero_point)`. For subtractive zero points, `x = s × (q - zp)` gives `q = zp`. Example: additive `zero_point = -128`, `s = 0.02`, unsigned 8-bit storage → fill `128`, not `0` (`-2.56` real). LiteRT-LM `FillKVCacheBuffer` consumes `kv_cache_init_value` as an already-computed storage-domain integer; **it does not negate it**. |

## Step-by-Step Optimization Recipe

1. **Partition before tuning a kernel.** Run fixed dense prompt chunks on the NPU; retain `decode_1` there only if end-to-end latency wins. Put sparse/dynamic embedding and PLE gathers, RoPE, masks, ring KV writes, and sampling on CPU/GPU or auxiliary compiled graphs. Attest layout, stride, masks and quantization in model metadata before enabling handwritten kernels (`fd79fb15`); ring KV requires a compatible host updater, otherwise reject that route. Keep quantized PLE tables in host-mapped pages and gather only `[t-W+1..t]` for sliding window `W` (`647215ff`). Reuse vision/audio buffers across frames; evict reloadable encoder state after its last input and before language-model prefill (`d2dfe3aa`).
2. **Schedule prefill without duplicating weights.** Export `{128,256,512,1024}` with one weight bank. For already aligned positions, peel the largest bucket no bigger than the remainder, then the smallest bucket covering a partial tail. Pair this with **128-token KV pages** (a synthesis, not the same LiteRT-LM commit): fill a pre-existing partial page first when the backend supports it, and keep intermediate commits page-aligned. Advance positions only by valid rows, mask padding, and use an exact closing handoff where supported (`496725ce`). Measure short/partial/long prompts instead of assuming one bucket policy wins.
3. **Specialize and cache separately.** For ahead-of-time (AOT) static shapes, patch only tagged dimensions or verified dependent expressions carrying the prime markers `4099/1031/257` before compilation (`c3af8f01`). Validate strides, context and signature bounds; do not globally replace bytes. Cache context binaries, ML Drift GPU program/repacked-weight artifacts, and XNNPACK CPU packed weights separately. Preserve `<stem>_<role>_<mtime>_<size>_<prec>` (modification time, file size, precision); additionally namespace incompatible graph/bucket/device/driver/compiler versions. Accept pre-opened Android `ScopedFile` file descriptors (FDs), and warm only the smallest context group (e.g. 1K before 4K tokens), including the drafter (`501c31f5`, `474a7e0c`).
4. **Share storage, not unsynchronized access.** Try Android `AHardwareBuffer`, Linux DMA-BUF (direct memory access shared buffer), legacy ION allocator or Qualcomm FastRPC buffer, using `TensorBuffer::Duplicate()` to alias the backing allocation. Require matching shape, strides, format, offset, permissions and driver imports. Signal producer completion, transfer visibility/fence, then consume; wait for last consumer before reuse. CPU uncached/write-combined mappings favor sequential destination stores. For incompatible layouts use an explicit device copy/conversion, not a hidden CPU `Lock()` of an opaque texture. Use ping-pong banks for functional state; ring writes must clamp to accepted tokens and snapshot any live overwritten slots if verification writes ahead.
5. **Bound peak memory.** Map `.litertlm` sections lazily at 16 KiB offsets (16,384 bytes; Android 15 16 KiB pages); externalize only supported weight inputs. Deduplicate bytes across submodels by `(length, SHA-256 digest)`, keep per-view layout checks, and cap QNN context reads at 16 MB (`60bcb0a9`). Drop CPU fallback references only once one delegate covers 100% of the applicable signature and no outstanding users remain (`2326a617`). Never send `MADV_DONTNEED` (discard pages) to dirty `MAP_PRIVATE` mappings holding copy-on-write (COW) metadata; reclaim only separately proven immutable source pages after upload.
6. **Tune the physical backend.** For direct Hexagon kernels, batch a full sublayer's FastRPC (host-to-digital-signal-processor calls); ping-pong asynchronous `dma_queue` tiles in VTCM (vector tightly coupled memory), with HVX (Hexagon Vector eXtensions) preparing data for HMX (Hexagon Matrix eXtensions). Check `#33347` for online FWHT-32 (32-element fast Walsh–Hadamard transform); QNN LPBQ (low-precision blockwise quantization) is a distinct compiled path with its own format and capability checks. For Adreno/Mali try OpenCL Texture2D weights and `fp16_fp32_accum` (16-bit floating storage, 32-bit accumulation). Request `CL_QUEUE_PRIORITY_LOW_KHR` where supported and bound kernel and flush batches to protect user-interface rendering. A priority hint does not preempt a long running kernel.

### Naive (Slow/Broken) vs. Optimized (Fast/Safe)

```text
# Naive: each role overwrites the same cache; every operator copies or waits.
graph = compile(model_path, all_context_groups)
zero_bytes(kv)
for op in transformer: fastrpc(op, copy_to_dsp(op.input)); wait()
decode(copy_through_cpu(graph.output))
```

```text
# Optimized: bind compatible views once; batch and fence the actual dependency.
graph = load_or_build(key(stem, role, mtime, size, prec), compatible_namespace)
warm(smallest_group(graph))
fill_typed(kv_unwritten, metadata.kv_cache_init_value)
for chunk in choose_chunks(real_prompt_rows, buckets, page_rows=128):
    ready = submit_trunk(chunk.signature, chunk.valid_rows, shared_views)
    wait_visibility(ready, kv_writer)
    publish_only_valid_slots(kv_writer, chunk)
decoder.bind(kv.Duplicate())
decode_after(kv_writer_completion)
```

## Cross-Engine Evidence

| Evidence | Mechanism | Result and scope |
| --- | --- | --- |
| LiteRT-LM `258f40e6`, `4aa96a01`, `501c31f5`, `474a7e0c` | Role/precision-keyed compiled contexts, FD transport, lazy warmup | **69 s → 2.3 s (30×)** cached executor initialization on Galaxy S26, Qwen3-0.6B; not end-to-end TTFT or a GPU result. |
| LiteRT-LM `2326a617`, `c30ab949`, `df33afed` | One-delegate fallback release, weight-byte dedup, COW preservation | **−3.0 GB peak RAM** on Windows Gemma 3n 4B for fallback release; profile separately on phones. |
| ExecuTorch `#19220`, `#20587`, `#26400`, `#21587` | QNN low-bit HTP, hybrid KV; three-allocator runtime | Reported 70 tokens/s on Qwen3-0.6B HTP (Snapdragon 8 Elite); bare-metal `nano.specs` link check verifies zero-heap execution of the tested core, not arbitrary vendor delegates. |
| TensorFold Hexagon harness; llama.cpp `#24954`, `#33581`, `#33831`, `#33347` | Byte-parity FastRPC batches; DMA/VTCM ping-pong and online FWHT-32 | Code/configuration evidence; no general tokens/s or speedup implied. |
| TensorFold ANE `4fef6fb89` / `bf1a2eb22`; uzu `qcom.slang`; llama.cpp `#33704` | ANE column split vs whole stages; Adreno cooperative-matrix tail; Mali scale hoist | ANE split made **TTFT 75% longer** at 5,632 columns and changed greedy tokens; Mali-G720 increased generation throughput **17–22%** in its tested Vulkan path. |

## Anti-Patterns & Reverted Traps

- **Treating an alias as a fence or shared virtual address as proof of zero-copy.** Instrument driver imports, cache flushes and bytes staged. `TensorBuffer::Duplicate()` duplicates a handle, not a data snapshot.
- **Discarding patched map pages or reusing stale binary caches.** `df33afed` fixes prime dimensions reappearing after reclaim. Cache by submodel role and precision; compare concrete graph identity before import, not just a filename.
- **Unconditional byte clearing or cursor-only ring rewind.** Nonzero quantized zero codes need element-width fill. Rejected writes can erase still-live history; commit only the accepted prefix or restore overwritten slots (`920b8452`, `ff537252`).
- **Copying logits to the CPU and blocking before launching next decode.** A 256K-element FP32 vector is about 1 MiB versus a 4-byte token ID. Chain GPU sampling and next inputs where safe (`20ca83b3`); bypass when host PLE needs the ID or a single-bank hazard exists (`a24de838`).
- **Counting only process heap or scanning `smaps` per token.** On Android collect `/proc/<pid>/fdinfo` by inode and Qualcomm KGSL (Kernel Graphics Support Layer) mappings; for Mali estimate physical-frame-number mappings (PFNMAP) with `VmRSS - smaps_rollup.Rss`, off-path and rate-limited.

## Verification Contract

1. **Dispatch:** At 127/128/129 and 1023/1024/1025 tokens plus real distributions, log scheduled versus executed valid/padded rows, terminal token, and intermediate page boundaries. Compare CPU-only, accelerator-only and mixed modes on the same state. Report p50/p99 (median/99th percentile) TTFT and inter-token latency in ms, tokens/s, and joules/token at matched temperature.
2. **Startup:** Run with empty and populated artifact caches; verify zero recompiles on the compatible hit path, FD-only sandbox support, no cross-role writes, misses for incompatible precision/shapes, and lazy 1K then 4K group activation. Measure init and first token separately. Use a controlled reclaim test and reread patched metadata; inject a stale key and a dirty-page discard in a fixture and require the checks to fail.
3. **State and transfers:** Compare reference and delegate K/V and logits on forced tokens, wraparound, rejected drafts, odd tails, and nonzero unsigned/signed 8/16-bit storage zero. Use guard bytes and poisoned inactive regions, check cosine **and** output norm, and require byte parity for scheduling-only changes. Trace producer/consumer fences, staging and GPU queue gaps; inject import failure and verify the explicit fallback.
4. **Memory and coexistence:** Record loader, prefill and decode high-water marks for process resident set size (RSS) plus deduplicated accelerator allocations. Validate single-delegate coverage and planned arena non-overlap; make a non-delegated op retain its fallback in a red-control test. Link the tested bare-metal path with `nano.specs` and instrument no heap allocations during steady execution. Measure missed display frames, using 8.33 ms/frame at 120 Hz as a budget, with telemetry off the decode thread.
