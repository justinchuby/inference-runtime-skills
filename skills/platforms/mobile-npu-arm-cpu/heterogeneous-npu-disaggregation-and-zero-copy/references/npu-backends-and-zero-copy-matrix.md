# Mobile NPU, GPU, and CPU integration cookbook

Companion to [the disaggregation skill](../SKILL.md). **Code** means an implemented mechanism, **Measured** means a result on the named setup, and **Proposal** means an experiment to validate. A neural processing unit (NPU) and a graphics processing unit (GPU) sharing system memory are not necessarily able to consume the same tensor layout.

## 1. Select a backend by graph coverage and buffer contract

The central processing unit (CPU) handles irregular work well. An accelerator delegate compiles a supported subgraph, not necessarily the entire model. Start with a short transformer and measure transfer, conversion and synchronization before scaling to a full model.

| Hardware / interface | Compute or storage path | Ownership and decision rule |
| --- | --- | --- |
| Qualcomm AI Engine Direct (QNN), Hexagon Tensor Processor (HTP) | Multi-graph contexts may share weights; `8a8w`, `16a8w`, LPBQ (low-precision blockwise quantization) or other supported formats | Verify graph partition and accepted quantized tensor signature. Share via importable Android hardware buffers or registered `rpcmem`/DMA-BUF when supported. `rpcmem` is Qualcomm shared remote-procedure-call memory. |
| Direct Hexagon compute digital signal processor (CDSP) | HVX vector lanes unpack, scale or rotate; HMX matrix units multiply tiles; VTCM is local vector tightly coupled memory | Batch through FastRPC, not one host call per operator. Check HMX generation and buffer permissions before using a matrix path. Distinct from a QNN-compiled graph. |
| MediaTek Dimensity APU (AI processing unit), NeuroPilot/Neuron | Compile dense trunk; test vendor-supported W4A8 or W4A16 (4-bit weights, 8- or 16-bit activations) | Check per-device/driver weight sharing and Android buffer import through the delegate; if incompatible, stage explicitly. Do not assume QNN context settings apply. |
| Google Tensor EdgeTPU (Tensor Processing Unit) | LiteRT Tensor dispatch; static graph and dynamic-artifact paths differ | **Code:** enable burst performance mode only for static graphs. Dynamic bytecode embeds power-state directives; the same host override is rejected. Resize and requery concrete allocated layouts before rebinding. |
| Apple Core ML / Apple Neural Engine (ANE) | Test fixed vision/audio and prompt graphs; model functions may share weights. Test supported integer/4-bit palettized (codebook-indexed) formats. | Core ML chooses placement. `IOSurface` can back shared image/storage resources where APIs permit, not arbitrary ANE tensors. Measure internal converts and keep a Metal/CPU path. BNNS is Apple's CPU neural-network library, not the ANE. |
| Qualcomm Adreno / Arm Mali OpenCL | Try Texture2D packed weights; compare 16-bit floating-point (FP16) storage with 32-bit floating-point (FP32) accumulation (`fp16_fp32_accum`) | On a supported driver, import Android hardware or DMA-BUF memory explicitly and bound queue/flush sizes. An opaque texture lock may read back through staging. |
| Adreno / Mali Vulkan compute | Integer dot or cooperative matrix tiles where supported; scalar/vector fallback | Query extensions, supported tile layouts/subgroup sizes (threads executing together), external memory type, and synchronization compatibility. `CL_QUEUE_PRIORITY_LOW_KHR` is an OpenCL constant, not a Vulkan setting. |
| Apple Metal GPU (comparison) | Buffer weights were preferred to texture weights in LiteRT-LM; emitted logits can still be textures | Use device blit for real copies, and shared resources only with a verified lifetime/visibility contract. |
| Intel OpenVINO NPU (comparison, not a mobile default) | `NPUW_WEIGHTS_BANK` shares weights; llama.cpp static prefill and decode share a stateful model | `#32172` reclaims consumed source pages after import, and avoids a duplicated folded decode variant; measured resident set size (RSS) `5,765 → 3,314 MiB`. Do not assume a mobile handle/API is portable here. |

Separate quantization math from buffer representation. For example, a signed code `q=-5` and scale `0.125` represent `-0.625`; importing its storage as unsigned code `251` is not identity even if the bytes are unchanged. Record layout, element type, tensor strides, scale and zero point along every edge.

## 2. Partition, bucket, and specialize static graphs

```text
IDs ──> CPU/GPU embedder + PLE ─┐
positions ──> RoPE / mask ──────┼──> NPU trunk ──> logits ──> sampler
optional media ─> encoder ─────┤       |                         |
old attention K/V ────────────┘       └─> write new K/V          └─> next ID
```

* PLE = per-layer embedding lookup; RoPE = rotary position embedding. They depend on real token IDs/positions. Keep sparse PLE tables memory-mapped (`mmap`) on the host and share just the active token window; left-pad the window with sentinel `-1` IDs, checking them before indexing (`647215ff`).
* For image/audio inputs, reuse encoder and adapter input/output buffers per signature (`d78488c4`); keep the encoder warm for a group of frames/images then release reloadable memory after its last consumer (`d2dfe3aa`). `72695230` combines resize, normalization and vector conversion (reported `3.0–3.7×` image preprocessing); that is not an NPU trunk speedup.
* For streaming audio, shorter initial vocoder signatures trade steady-state efficiency for a faster first chunk: the LiteRT-LM `decode_16/32/64` example uses `decode_16` first (reported 4× lower time to first audio, +2.2 MB signature overhead), then larger steady-state chunks. Do not conflate this with the NPU model cache.
* Compiled signatures are graph entrypoints with fixed tensor shapes. Export `prefill_128`, `256`, `512`, `1024`, plus decode and any bounded verifier; point them at one physical weight bank when the backend actually supports that. Keep context *tiers* (e.g. 1K/4K tokens) distinct from prefill *chunk widths*.
* Use 128-token key/value (KV) pages to hold attention history. Keep intermediate committed boundaries aligned when supported; for a cached prefix already partway through a page, fill to the next boundary with a masked/exact prologue or take a backend that supports it. Graph pad rows do not become real positions, cache tokens, or sampled rows.

```text
pos = start_pos
prefill_end = start_pos + prompt_len - (decode_consumes_final_prompt_id ? 1 : 0)
if pos < prefill_end and pos % 128 != 0: pos = run_valid_prologue_to_boundary_or_end(pos)
while pos < prefill_end:
    remaining = prefill_end - pos
    width = largest(bucket <= remaining) or smallest(bucket >= remaining)
    valid = min(width, remaining)
    invoke(width, valid_positions=pos..pos+valid-1, padding_mask=width-valid)
    commit_only(valid)
    pos += valid
if decode_consumes_final_prompt_id: decode_once(final_prompt_id, pos)
else: sample_from_final_prefill_row_then_decode_next_id()
```

**Code:** LiteRT-LM cautious-greedy packing and no-pad final handoff (`496725ce`). **Proposal:** join that scheduler to page snapping as in the cross-runtime analysis; the page rule comes from TensorRT-Edge-LLM `471d34d6`, not `496725ce`. At 640 rows use `512+128` (0 waste); at 720 use `512+128+128` (`48/768=6.25%` padded executed rows); one 27-row prompt padded to 128 wastes `101/128=78.9%`. Set `<8%` on the weighted workload, test short tails separately, and use a shorter signature or permitted dynamic/CPU path if padding or submit costs dominate.

**Code (`c3af8f01`):** export replaceable dimensions/dependent constants with distinct prime markers such as `4099`, `1031`, `257`. Resolve role by signature and axis; the helper recognizes expected dimensions/prime factors in known expressions, not arbitrary byte patterns. Example: `4099 × 4 = 16396` on a validated context-derived axis becomes `1024 × 4 = 4096`; leave an unrelated axis or constant alone. Recompute bounds and dependent shapes, prune unusable signatures, and stamp the concrete compilation identity.

```text
descriptor = parse_and_check_header(model_map)
patch_plan = match_tagged_axes_and_known_formulas(descriptor)
patch_into_private_metadata(patch_plan, selected_context, selected_bucket)
assert all_shapes_masks_strides_agree_and_fit(patch_plan)
compile_or_load(concrete_graph_fingerprint(patch_plan))
```

**Reverted trap (`df33afed`):** a `MAP_PRIVATE` mapping uses copy-on-write (COW) memory: a patched page differs from disk until discarded. Linux/Android `MADV_DONTNEED` on such a page discards the edit, so the next lookup sees `4099` again. Prefer a separate owned metadata allocation or record patched page ranges and exclude them. Round reclaim spans inward to whole pages, not out into a neighbor's metadata; a page with *any* live mutation stays. Reclaim original immutable weight pages only after consumers release them. An unaligned tail can report `EINVAL` (invalid argument; `9a20d8ae`).

## 3. Cold starts, loading, and zero-heap execution

| Artifact | Store / validate |
| --- | --- |
| Compiled NPU context binary (AOT, ahead of time, or on-device compile) | On a compatible hit, deserialize instead of invoking the compiler. Use role-keyed names plus device, compiler/delegate version and graph compatibility namespace. |
| ML Drift GPU program and packed weight caches | `_mldrift_program_cache.bin` and `_mldrift_weight_cache.bin` represent different objects. Invalidate independently if shaders or packed contents change. |
| XNNPACK CPU packed-weight cache | `.xnnpack_cache`; match CPU microkernel/layout, precision and weights. Do not reuse a GPU blob. |

`<stem>_<role>_<mtime>_<size>_<prec>` is the naming baseline: basename, submodel role, modification time, byte size, precision. Distinguish `vision`, `audio`, `embedder`, `main`, and `drafter`; bucket/specialization is part of compatibility, not necessarily another file per signature. If a sandbox passes only a file descriptor (FD), accept Android's pre-opened `ScopedFile` rather than reopening a path (`501c31f5`). Publish validated artifacts atomically and reject truncated, stale or incompatible hits. Role omission clobbered main/drafter caches; precision omission risked incompatible 16-/32-bit artifacts (`4aa96a01`).

**Measured (`258f40e6`):** Galaxy S26 Qwen3-0.6B executor initialization `69 s → 2.3 s` (30×) for the cached path. Report cache-miss compile, populated-cache initialization and time to first token (TTFT) independently. **Code (`474a7e0c`):** warm only the smallest context group at load for both decoder and drafter, then warm the 4K-tier lazily when a session grows beyond the smaller tier. Exercise the transition with real state.

**Code (`60bcb0a9`):** use QNN's 16 MB HTP context file-read budget; it bounds deserialization scratch, not compiled weights or DSP allocations. Map only the `.litertlm` header initially (`e00152a0`), then lazy-map each section at a 16 KiB boundary (`16 × 1024` bytes, including Android 15 devices with 16 KiB pages). This is independent of 128-token logical KV pages. Verify offset/length overflow and per-platform alignment.

```text
file: [16 KiB-aligned header] [metadata/graph] [weight section] [other sections]
weight section: [64 B-aligned tensor A] [tensor B] [more tensors]
external buffers: embedder -> slice A, main -> slice A, drafter -> slice B
dedup key = (len_bytes, SHA-256 content digest)
```

**Code (`c30ab949`, `df8bb66c`):** externalize only delegate-supported heavy constant inputs (dense, convolution, depthwise with multiplier one, embedding, selected mixture-of-experts weights). Leave small axes, shape, quantization and rotation constants inline if the planner inspects them. Share identical spans, not per-role metadata; validate interpretation, alignment and lifetime per view. Repack bounded slices directly into final storage where possible.

**Measured (`2326a617`):** one delegate executing 100% of the applicable prefill/decode subgraphs allowed releasing fallback weight/arena references, saving 3.0 GB peak RAM (Windows, Gemma 3n 4B). Confirm each relevant signature and owner first. If a delegate covers 99% or runtime re-delegation requires original bytes, hold or arrange controlled reload, not unsafe release.

**Code (ExecuTorch):** separate load-time allocator (bind operator pointers), planned activation arena (fixed offsets) and per-operator temporary scratch (reset after instruction). Extend each storage owner's lifetime through every alias; erase view/concat placement ops only after proving offsets and non-overlap (`#21840`, `#22651`). Separate `.pte` executable / `.ptd` weights (`#24563`, `#23351`, `#25413`) and keep KV ownership in session state (`#21383`). Test no heap calls in `Method::execute()` using the bare-metal C library `nano.specs` link configuration (`#21587`) and an allocation counter; separately audit any vendor delegate.

## 4. Zero-copy interop and the KV contract

| Buffer kind | What is actually shared | Do not assume |
| --- | --- | --- |
| Android `AHardwareBuffer` | Reference-counted system allocation; validate format, usage, planes and strides before import | Any image format can be consumed as a linear tensor or by any QNN/NPU backend |
| Linux DMA-BUF FD | Shared allocation exposed through a file descriptor; retain allocation, offsets/sizes, lifetime and fences | A raw FD synchronizes reads or names the same byte range in every consumer |
| Legacy Android ION / FastRPC | ION allocator or Qualcomm DSP-registered memory; validate memory domains and registration | CPU caching is enabled, or host virtual pointers are DSP addresses |
| `TensorBuffer::Duplicate()` | Another handle to the **same** physical backing and lifetime | Independent snapshot, format conversion, or release/acquire ordering |
| OpenCL texture/buffer, Metal, Vulkan opaque resources | Driver-native buffers; probe direct compatible import or explicit device copy | CPU `Lock()` is free; implementations may allocate a staging buffer and stall |

In Vulkan, check Android external-format/usage requirements and the matching external-memory and semaphore import features; on Linux DMA-BUF check handle support and modifiers. For CPU locks use the allocator's required fence/cache maintenance and pair CPU begin/end access; for device-only transitions propagate native fences or API barriers. Wait only on dependencies. Holding a handle after closing an unrelated duplicate FD is not a substitute for honoring the importer's ownership convention.

```text
allocate one importable region -> register views in A and B once
producer writes range -> producer fence -> visibility/ownership to consumer
consumer reads range -> release fence -> permit producer reuse
incompatible? device CopyFrom/blit when implemented, explicit conversion otherwise
```

**Code:** LiteRT-LM aliases RoPE, PLE and state with `Duplicate()`; prefers same-type device `CopyFrom` for state forks (`f7d39501`, `9c190e5d`, `0c528d52`). Declare state/vision/adapter buffers external to ML Drift where compatible to avoid per-boundary linear↔tile shaders (`fad4bbac`, `3b3ffdff`). On write-combined or uncached mappings, reorder transpose loops to read strided from cached source and write contiguous destinations, not the reverse.

```text
functional state: graph0(in=A, out=B) ; graph1(in=B, out=A)
successful submission/commit -> active_bank ^= 1
sequence-major [B,H,S,D]: length=min(count,R-slot), copy tail then wrap at 0
hidden-major   [B,H,D,S]: slot-run per hidden row; vector stores for contiguous spans
slot=absolute_pos % R    # R is ring capacity in tokens, S is allocated sequence axis
```

Two banks, not four, for functional state; checkpoint parity as well as position (`42f97b90`). One bank is safe only for a proved in-place kernel without overlapping readers; bind local (sliding-window) KV inputs even on multi-chunk prefill (`0a7de4d7`, `615d193f`). For real checkpoints restore local overwritten slots and recurrent state (state carried across tokens). Linear masked global KV can often rewind by cursor; circular local KV cannot. Clamp verification writes (`920b8452`, `ff537252` and `HWKVCacheUpdate`):

```text
real_len = clamp(num_valid_tokens - slice_pos_offset, 0, slice_seq)
if trial_updates_are_visible: snapshot_live_slots_that_will_be_overwritten()
for i in 0..real_len-1:
    if i + R < real_len: continue  # older write in this span is dead
    write_slot((start + i) % R, slice[i])
on_reject: restore_speculatively_overwritten_live_slots_if_any()
```

uzu `state.rs` applies the dead-copy filter to prevent duplicate modulo destinations in a parallel compaction. For dynamic EdgeTPU/Fabric layouts, resize K axis 2 and transposed V axis 3, fetch newly resolved allocated layouts and update local/global mask spans before rebinding.

**Storage-domain zero (verified against [`FillKVCacheBuffer`](https://github.com/google-ai-edge/LiteRT-LM/blob/71edb0efa27e4b372647ee3b8c7f31263dbfc9d7/runtime/executor/npu/llm_litert_npu_kv_cache.cc)):**

| Export convention | Empty real-zero code | Example at `s=0.02` |
| --- | --- | --- |
| `x = s*(q + additive_offset)` | `q0 = round(-additive_offset)` (often called `round(-zero_point)` in exporter notation) | offset `-128` → unsigned code `128`; raw code `0` represents `-2.56` |
| `x = s*(q - zp)` | `q0 = zp` | `zp=128` → unsigned code `128`, **not** `-128` |
| LiteRT-LM metadata/runtime | `kv_cache_init_value` is already `q0`, default `0` when absent | Check exporter metadata against quantization; fill typed `int8/uint8/int16/uint16`; use hardware `Clear()` only if zero bytes are correct. |

Do not eagerly clear both large banks at session reset if the mask proves stale KV is never read (`987620d4`, `8cd9c91e`). Do clear unmasked recurrent state in the active bank, and initialize quantized NPU slots whenever the graph/hardware contract requires the exact neutral code. Filling a 16-bit code `0x0123` with repeated byte `0x23` produces the wrong value.

## 5. Hexagon and mobile GPU kernel playbook

| Stage | Direct Hexagon mechanism | Test or trap |
| --- | --- | --- |
| Host submission | Batch descriptors for a full dependency-ordered sublayer into one FastRPC call | Compare byte parity with single calls (TensorFold CDSP harness). Batch size must fit scratch; stop downstream work on first error. |
| DMA to VTCM | Ping-pong two aligned 32×32 weight tile buffers via hardware `dma_queue` (`#24954`, `#33581`, `#33831`) | Wait for DMA before HVX reads and HMX consumption before overwriting the tile. Budget packed, dequantized and accumulator storage. |
| HVX prep | Vector-unpack `IQ4_NL` codebook values, `MXFP4` microscaled four-bit floats, or `Q4_K` blocks into matrix-friendly tiles | Preserve strides, affine correction and scale sidecars; TensorFold's exact kernels retain ascending FP32 accumulation and finite block-scale checks. |
| HMX math | Supported low-precision paths include W8A8 (8-bit weights/activations) GEMM (matrix-matrix multiply) | `#33347` adds optional online FWHT-32 for HMX W8A8 regular/routed matmul and folded-quant-scale support. Rotate both operands consistently before dot; not an attention-KV transform. |
| QNN delegate | LPBQ models use vendor-specific blockwise weights/scales and calibrated activations with supported data types | ExecuTorch `#19220`, `#20587`, `#26400`: calibrate observers with prefill chunks where parity holds (reported `4.1–7.8×` calibration), select hybrid local/global KV for sliding-window layers. Do not reuse raw HMX packed tiles as LPBQ inputs. |

```text
enqueue_dma(tile[0], bank[0])
for i in tiles:
    bank = i % 2
    wait_dma(bank)
    if next_tile_exists:
        wait_last_use(1-bank)
        enqueue_dma(tile[i+1], bank[1-bank])
    hvx_unpack_and_pack_hmx(bank)
    hmx_multiply_then_record_last_use(bank)
```

Two packed 32×32 byte tiles alone are 2 KiB, not the full VTCM budget. Time submission, DMA, unpack/rotate and multiply separately, then measure overlap. **Measured (`#33347`):** on v81 HTP at context 2,048, block-32 rotation reduced divergence (Kullback–Leibler divergence, KLD) versus unrotated W8A8 by `3.2–3.9×` across five models against the FP16 HMX reference; not a throughput claim. The rotation uses five butterfly stages across 32 elements; verify scales, routed experts, and tails.

**Code (OpenCL/Metal):** Adreno/Mali OpenCL Texture2D weights can exploit texture caching (`4e4d717b`); Apple Metal buffer weights and PowerVR's disabled weight rearrangement show why this is not universal (`08ec69e6`, `6b1eb35a`). For `fp16_fp32_accum` (`97bbb0a0`), check mask sentinel range and FP32 accumulation, including all-masked rows. Android display composition competes for the GPU; use `CL_QUEUE_PRIORITY_LOW_KHR` where supported (`34429212`) plus bounded kernels and flush batches (`2e544f46`). At 120 Hz the frame budget is `1000/120=8.33 ms`; count missed deadlines, not just GPU utilization.

**Code (Vulkan):** uzu's Adreno `qcom.slang` builds a `64×16` half-precision matrix from register words (`Tiled64`, `OpBitCastArrayQCOM`, `OpCompositeConstructCoopMatQCOM`, `SPV_QCOM_cooperative_matrix_conversion`). Clamp reads then select zeros for ragged elements to avoid indexed-array scratch spills; do not read past an empty input. Validate subgroup size, extension and device/driver tuple. llama.cpp `#33704` hoists scale decoding and shifts per row on Mali-G720 Valhall; measured `+17–22%` token generation there, not every Mali device.

**Code (readout):** quantized greedy argmax (`989e841e`, `6c12a286`) can scan native logits if they share a positive scale and offset. For GPU sampling (`faba3507`, `20ca83b3`), enqueue asynchronous 4-byte ID readback behind step `t` sampling, flush OpenCL, enqueue step `t+1` input wiring and forward, then await only the ID event. Disable chaining when host PLE needs the ID or single-bank writes would race (`a24de838`). For multiple codebook heads, invoke only the selected `head_<i>` on shared drafter state (`c31744fe`); route speculation by measured ms per emitted token, not acceptance alone (`952bf286`, `e9b9db2a`).

## 6. Measure what the memory system and model actually did

| Probe | Interpretation and cadence |
| --- | --- |
| `/proc/<pid>/fdinfo` | Deduplicate DMA-BUF allocations by inode, not FD count; 50 ms sampling in LiteRT-LM. A lower bound: driver-private GPU buffers often absent. |
| `/proc/<pid>/maps` for Qualcomm KGSL (Kernel Graphics Support Layer) | Sum relevant GPU device-node mappings; LiteRT-LM `e5fb573d` reports ~1 ms scan and aggregate within 2% of `memtrack` in its validation. Identify overlaps with DMA-BUF rather than summing blindly. |
| Mali PFNMAP (physical-frame-number mapping) | Estimate driver bytes as `/proc/<pid>/status` `VmRSS` minus `/proc/<pid>/smaps_rollup` `Rss` in the observed driver accounting regime; corroborate instead of treating it as exact. |
| `smaps_rollup` / address-space walks | 10–30 ms on tested mobile kernels; use ~500 ms refresh or phase boundaries on a separate worker, not once per token. |
| Phase high-water counters | Record process RSS and separately attributed accelerator memory during init, prefill, decode and post-encoder eviction (`7da475c4`). Report sharing/dedup rules and permissions-limited blind spots. |

1. Separate empty-cache and populated-cache runs from single-token decode. Record actual executed rows, graph count, compiler calls, queue waits, copy bytes, import failures, peak bytes, energy/token, first-token and per-token latency. Match workloads, thermal state and thread/device placement; alternate A/B/B/A on cold-served runs. Verify display deadlines under the same load.
2. Compare exporter/CPU golden on forced tokens: 127/128/129 and 1023/1024/1025 rows; nonzero zero point, typed fill, max-to-min wrap, parallel duplicate slots, rejected drafts, precision changes and delayed fences. Require byte equality for pure batching and both cosine and output norm for quantization changes. Poison inactive inputs; plant bad scale/tail, stale cache, unsupported import and fence failures.
3. Check dead references and zero heap execution, and force page reclaim in a fixture containing both patched metadata and immutable mapped weights. For asynchronous errors prove no later submit consumes incomplete output. Record actual delegate placements; reject universal claims from one vendor result.

**Measured negative:** TensorFold ANE projection column split (`4fef6fb89`, `bf1a2eb22`) on M1 Ultra was slower at 2,571 prompt tokens, marginal at 9,013, and up to +75% TTFT at 5,632 offloaded columns with token drift on 2/4 prompts. A separate ANE attention series reports 3.59 ms ANE vs 3.89 ms GPU at 8K and 71.26 ms vs 18.81 ms at 32K. Prefer whole stages and calibrate by context length and dtype, not blanket ANE decode.

**Proposals, not measured integrations:** expose unread nonfinal last-layer elision after the KV/state write (TensorFold `#2941`, llama.cpp `#33734`), only when no logits, hidden outputs or later drafter taps need the removed rows. Magnitude's 16,384-row `StreamedTable` PLE cache or Strata's bit-plane readout could cut bandwidth when paired with an NPU trunk; validate independently, including token identity on unchanged arithmetic and eviction races. Strata's sorted file-page warmup helped its Linux startup; do not issue readahead across a lazily mapped mobile model's metadata.

Evidence: [LiteRT-LM forensics](../../../../../docs/forensics/litert-lm.md), [TensorFold forensics](../../../../../docs/forensics/tensorfold.md), [llama.cpp forensics](../../../../../docs/forensics/llama-cpp.md), [uzu forensics](../../../../../docs/forensics/uzu.md), [ExecuTorch synthesis](../../../../../docs/forensics/sota-ecosystem.md), [cold-start synthesis](../../../../../docs/cross-pollination/cold-start-npu-disaggregation-and-sampling.md), and [verification synthesis](../../../../../docs/cross-pollination/tensorfold-verification-pdl-and-fsr.md).
