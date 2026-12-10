# Forensic Commit & Runtime Analysis: `google-ai-edge/LiteRT-LM`

**Repository Analyzed**: `google-ai-edge/LiteRT-LM` (`origin/main` @ `71edb0efa27e4b372647ee3b8c7f31263dbfc9d7`, 3,425 commits, 2,167 source files across C++, Objective-C++, Kotlin/JNI, Swift, Python, and TypeScript/WebAssembly/WebGPU)  
**Phase**: Phase 1 — Independent Deep-Dive Research for `inference-runtime-skills`  
**Target Domain**: Edge, Mobile, Browser, and Desktop Heterogeneous LLM / VLM / ASR / TTS Inference (Android, iOS/macOS, Windows, Linux, WebGPU)

---

## Executive Summary

`LiteRT-LM` is Google AI Edge's production cross-platform inference runtime powering on-device generative AI (Gemma 3/3n/4, Qwen 2.5/3/3.5/4, Qwen3-TTS, Parakeet ASR, Kokoro TTS) across **Mobile NPUs** (Qualcomm QNN HTP, MediaTek NeuroPilot, Google Tensor EdgeTPU, Apple CoreAI, Intel OpenVINO), **GPUs** (OpenCL, Vulkan, Metal, WebGPU, NVIDIA TensorRT-RTX, ML Drift & Artisan GPU), and **CPUs** (XNNPACK, YNNPACK, ARM NEON, Google Highway SIMD).

Unlike server or desktop-first runtimes that assume uniform addressable VRAM and dynamic kernel launch flexibility, `LiteRT-LM`'s commit history reveals how to survive and achieve state-of-the-art speed under **brutal edge constraints**:
1. **Static-graph NPU compilers** that reject dynamic shapes, blow up cold-start latency (~69s if uncached) or OOM during context binary loading unless file-read arenas are capped (16 MB QNN HTP budget) and boundary ops (PLE, RoPE, mask, ring-buffer KV updates, greedy argmax) are selectively disaggregated.
2. **4 GB – 12 GB unified-memory devices & 4 GB Wasm heaps**, where holding a serialized model buffer alongside accelerator weights causes immediate OOM/LMKd kills unless sections are 16 KB page-aligned, lazily mapped, externalized with SHA-256 cross-submodel deduplication, streamed in 4–16 MiB chunks, and evicted post-upload (`MADV_DONTNEED` / `ReleaseWeights()`).
3. **Interactive mobile UI & browser main-thread coexistence**, where high-priority GPU command queues starve the OS compositor, `waitUntilCompleted` mutex sleeps cost 15–25% decode throughput on iOS ARM64, and browser `setTimeout` polling adds ~4 ms per token on WebGPU.

### Quantitative Optimization Wins Extracted from Commit History

| Commit SHA | Area | Optimization Mechanism | Measured Impact |
| :--- | :--- | :--- | :--- |
| `258f40e636` | NPU Cold Start | Persist on-device NPU compiled artifacts in `cache_dir` across `Engine` loads | **69 s → 2.3 s (30× faster)** `Init Executor` on Galaxy S26 (Qwen3-0.6B NPU) |
| `2326a6175c` | GPU / Host RAM | Single-delegate full-delegation hint on prefill + decode subgraphs (eliminates TFLite CPU fallback weight/arena retention) | **-3.0 GB Peak RAM** on Windows (Gemma 3n 4B) |
| `c31744fe85` | MTP / Audio | Dynamic INT8 MTP drafter weights (avoiding CPU FP16→FP32 440 MB/step upcast) + split 15 codebook LM heads into `head_<i>` signatures | **2.7×–3× faster MTP** (190 → 71 ms/frame, 4.5 ms/step); E2E RTF **2.83 → 1.32**; **-415 MB Peak RSS** (2,376 → 1,961 MB) |
| `4dcc05f8a3` | CPU Sampling | 4-vector Google Highway SIMD min-heap root threshold pruning (`1 < k <= 1024`) + skip `Softmax` fast-path on `k == 1` | **4.8× faster** `TopK=40` (0.177 → 0.037 ms) and **2.1× faster** `TopK=256` (0.252 → 0.119 ms) on 256k vocab |
| `fd03d1c326` | WebGPU Decode | Replace `emscripten_sleep(1)` polling loop (clamped to ≥4 ms by browser nested `setTimeout` rules) with `EM_ASYNC_JS` direct `buffer.mapAsync()` await | **Eliminates ~4 ms stall per decode token** on WebGPU |
| `39889f6f68` | Metal Decode | Replace `MTLCommandBuffer waitUntilCompleted` thread sleep on ARM64 with non-blocking callback + `LDAXR`/`WFE`/`CLREX` hardware event wait | Eliminates **15–25% decode slowdown** observed from OS thread sleep/wake jitter on iPhone 15 Pro |
| `726952306c` | VLM Vision | Replace Skia resize + scalar conversion with `stb_image_resize2`, fused normalization, and portable Highway SIMD kernel | **3.0×–3.7× faster** VLM image preprocessing |
| `0405a616` / `PATCH.llguidance_perf` | Constrained Decoding | Pre-allocate `tok_bitmask` once across tokens + word-level `u32` trailing-zero loop skipping zero words | Eliminates per-token `128k–256k` bitmask heap allocation and **32× sparse scan reduction** on constrained vocab |
| `60bcb0a9f3` | QNN NPU RAM | Set **16 MB** Qualcomm QNN HTP file-read memory budget during context binary deserialization | Caps transient multi-hundred-MB host RAM spike during NPU model load |

---

## 1. Heterogeneous Execution (NPU + Mobile/Desktop/Web GPU + CPU) & Zero-Copy Buffers

### 1.1 Disaggregated NPU Hybrid Execution Architecture
Mobile NPUs excel at static INT4/INT8/INT16 matrix multiplications inside transformer blocks, but struggle with dynamic vocabulary gathers, rotary position embeddings, dynamic attention masks, in-place ring-buffer KV updates, and Top-K/Top-P logit reductions. `LiteRT-LM` solves this via **explicit subgraph disaggregation** in `LlmLiteRtNpuCompiledModelExecutor` (`runtime/executor/llm_litert_npu_compiled_model_executor.cc:3880-3900`, `runtime/executor/npu/*`):

```mermaid
flowchart LR
    Tok["Token IDs + PLE Window"] --> Emb["Embedder + HW/Subgraph PLE<br/>(NEON int4/wi8/int16 or Aux TFLite)"]
    Pos["input_pos"] --> RoPE["RoPE Aux Subgraph / Host<br/>Duplicate() -> Decoder Input"]
    Pos --> Mask["Mask Builder<br/>(Aux Subgraph or HW Mask)"]
    Emb --> MainNPU["Main Transformer Block<br/>(QNN HTP / NeuroPilot / Tensor / CoreAI / OpenVINO)"]
    RoPE --> MainNPU
    Mask --> MainNPU
    KVCache[("Ping-Pong or Ring KV<br/>AHWB / ION / DMA-BUF / FastRPC")] <--> MainNPU
    MainNPU --> KVUpd["KV Update<br/>(Graph slice or NEON HWKVCacheUpdate)"]
    KVUpd --> KVCache
    MainNPU --> Logits["Dequant / NEON Greedy ArgMax<br/>or CPU TopK/TopP"]
```

Key mechanisms and invariants discovered in commit history:
* **Metadata-Gated Handwritten ("HW") NPU Components (`ce30e7465a`, `fd79fb1592`, `e66856d8aa`)**:
  - `LiteRT-LM` implements handwritten ARM NEON C++ replacements for auxiliary TFLite subgraphs:
    - **HW PLE Lookup (`runtime/executor/npu/llm_litert_npu_embedder.cc:85-138, 572-700`, `cc1d024b`, `94239b94`, `133d2ae0`, `645fcac1`)**: Unpacks INT4 nibbles on AArch64 NEON (32 elements/iter, sign-extending nibbles and scaling by `scale / 16.0f`), supports `wi8` (`int8`) and `int16` output quantization (`round(val * mul_scale / output_scale) + zero_point`), and binds directly into decoder PLE input tensors via `TensorBuffer::Duplicate()`.
    - **HW KV Cache Update (`runtime/executor/npu/llm_litert_npu_kv_cache.cc:179-229, 299-529, 600-627`)**: Computes ring-buffer slot `start_pos % cache_seq`. For sequence-major layouts (`[1, H, S, D]`), splits wrapped writes into at most two `memcpy` chunks (tail + wrapped head). For hidden-major layouts (`[1, H, D, S]`), uses AArch64 NEON 16-byte / 8-lane 16-bit stores (`vst1q`) per hidden row, with optional `int16 -> float32` `(val - zp) * scale` conversion.
    - **NEON Greedy Sampling (`989e841e`, `6c12a286`)**: Directly scans quantized/float NPU output logits with NEON intrinsics without materializing full FP32 vocabulary vectors.
  - **Crucial Lesson from `fd79fb1592` ("Resolve NPU executor settings from metadata and disable HW components by default")**: Handwritten CPU/NEON ops implicitly assume fixed tensor layouts, quantization affine formulas, and RoPE/mask conventions. When model export recipes evolve, unconditional HW replacements silently corrupt accuracy. `LiteRT-LM` therefore added `LlmNpuExecutorMetadata` (`runtime/proto/executor_metadata.proto:128-145`) and **disabled HW mask/KV/PLE/NEON-sampling by default** unless explicitly attested by the model's `ExecutorMetadata`—**with one structural exception**: models using **ring-buffer KV caches** *must* keep `HWKVCacheUpdate` enabled because NPU compilers cannot express alias-free in-place ring overwrites without copying the entire KV tensor.
* **Vendor-Specific NPU Knobs (`runtime/executor/npu/llm_litert_npu_compiled_model_executor_utils.cc:433-460`)**:
  - **Qualcomm QNN HTP**: Sets `HtpPerformanceMode::kBurst`, log-off, and a **16 MB HTP file-read memory budget** (`60bcb0a9f3`, `b91a4d7b`) so QNN streams serialized context binaries through a bounded 16 MB buffer rather than allocating a transient buffer equal to the multi-GB context binary size.
  - **Google Tensor EdgeTPU**: Sets `PerformanceMode::kBurst` *only* for static graphs; dynamic-shape bytecode embeds power-state directives inside the compiled artifact, and setting host `PerformanceMode` alongside them causes driver rejection (`llm_litert_npu_compiled_model_executor_utils.cc:444-455`).
  - **Dynamic NPU KV Resizing (`runtime/executor/npu/llm_litert_npu_dynamism.cc:37-180`)**: When Fabric dynamic NPU shapes are available (`dim == -1`), resizes K axis 2 and V axis 3 plus local/global mask context dimensions dynamically, refreshing output tensor layouts post-resize.
  - **Lazy First-Context-Group Warmup (`474a7e0caa`)**: Multi-context NPU bundles (e.g., 1K / 2K / 4K static context tiers) warm up *only* the smallest context group at engine initialization (for both main decoder and MTP drafter), deferring warmup of larger context groups until session length actually crosses into them.

### 1.2 Zero-Copy Hardware Buffer Taxonomy & Device-to-Device Copy Paths
`runtime/util/tensor_buffer_util.cc:40-56` codifies a strict hardware buffer invariant:
* **Lockable Zero-Copy Shared Buffers** (`HostMemory`, `Ahwb` [Android `AHardwareBuffer`], `Ion`, `DmaBuf`, `FastRpc` [Qualcomm DSP/HTP]): Backed by shared physical pages mappable into CPU address space without hidden staging allocations (though subject to cache coherency sync on `Lock()`/`Unlock()`).
* **Opaque Accelerator Buffers** (`OpenClBuffer`, `OpenClTexture`, `WebGpuBuffer`, `WebGpuTexture`, `MetalBuffer`, `MetalTexture`, `Vulkan`, `GlBuffer`): Calling `TensorBuffer::Lock()` allocates a host staging buffer and forces a synchronous PCIe/driver readback or upload!

To eliminate hidden host-device bounce copies:
1. **`TensorBuffer::Duplicate()` Handle Aliasing**: Used everywhere subgraphs share state (`omni/base/stateful_litert_runner.cc:80-108`, `runtime/executor/litert/state.cc:535-603`, `runtime/executor/npu/llm_litert_npu_rope.cc:63-86`, `llm_litert_npu_embedder.cc:660-700`). Reference-counted handle duplication binds output of subgraph A (e.g., RoPE or Embedder or Decode step $t$ KV output) directly as input to subgraph B (Decode step $t+1$ KV input) with zero copies.
2. **Direct Device-to-Device `CopyFrom` (`f7d39501`, `9c190e5d`, `0c528d52`)**: When buffer contents must be copied (e.g., cloning a session or copying state), `f7d39501` checks matching `TensorBufferType` and dispatches `TensorBuffer::CopyFrom` (GPU blit / `copyBufferToBuffer` on WebGPU via `webgpu_tensor_buffer_copy` in `9c190e5d`; Metal blit preserving `MetalBuffer` types in `0c528d52`) rather than `Lock()` → `memcpy` → `Unlock()`.
3. **Declaring State, Vision Encoder Output & LoRA Tensors as External GPU Tensors (`fad4bbac21`, `3b3ffdff`)**: By default, ML Drift converts internal tensors into opaque GPU-specific tile/texture layouts, inserting linear↔GPU layout conversion shaders at every subgraph boundary. Declaring KV caches, recurrent states (`tdt` LSTM / linear attention), vision encoder outputs, and LoRA weights as **external tensors** (`SetExternalTensorsMode` / pattern matching) keeps them in a consistent device buffer representation across steps without boundary layout conversions.

### 1.3 GPU Backend Specialization (OpenCL, Metal, WebGPU, NVIDIA TensorRT-RTX, Artisan)
`SetCommonGpuOptions` (`runtime/executor/litert_compiled_model_executor_utils.cc:1142-1178`) and recent GPU commits encode hard-won hardware rules:
* **Buffer vs Texture Storage (`4e4d717b`, `6f50469d`, `08ec69e620`)**:
  - Non-Apple mobile GPUs (Adreno OpenCL, Mali) prefer **Texture2D** storage (`SetPreferTextureWeights(true)`) to exploit hardware texture-cache L1/L2 spatial locality and free out-of-bounds clamping during GEMV.
  - **Apple Metal (`__APPLE__`)** explicitly sets `PreferTextureWeights(false)` ("Apple devices perform better with Buffers") and disables Metal argument buffers by default (`08ec69e620`), while `TopKMetalSampler` still supports `MTLTexture`-backed logits when graphs emit textures (`6f50469d`), and exposes `MTLResidencySet` (`d3e8408c`) to keep GPU working sets resident in unified memory.
* **GPU Weight Rearrangement & PowerVR Exclusion (`6b1eb35a23`)**: Enables offline/load-time GPU weight layout rearrangement across all OpenCL and WebGPU platforms **except PowerVR** GPUs (where rearranged block layouts degrade performance or trigger driver bugs).
* **Mobile UI Compositor Coexistence (`34429212c0`, `2e544f46f9`)**:
  - `34429212c0` sets **Low Priority** (`CL_QUEUE_PRIORITY_LOW_KHR`) on OpenCL queues so heavy prefill GEMMs yield preemption boundaries to Android SurfaceFlinger / UI rendering.
  - `2e544f46f9` exposes kernel batch flush sizing so OpenCL flushes smaller groups of dispatches instead of submitting monolithic command streams that freeze touch responsiveness.
* **WebGPU Command Buffer Preparation Depth (`b3c1a85366`)**: WebGPU encodes command buffers for `num_steps_of_command_buffer_preparations = 2` upcoming decode steps ahead on a background CPU thread. However, **when multiple models/contexts interleave dispatches on a shared `GPUDevice`** (e.g., VLM + Audio or main + drafter), interleaved dispatches invalidate pre-encoded command buffers and waste CPU—so callers interleaving contexts set depth `0`.
* **FP16 Compute with FP32 Accumulator (`97bbb0a04b`)**: `GpuOptions::Precision::kFp16WithFp32Accum` (`fp16_fp32_accum`) halves weight/KV/activation memory bandwidth via FP16 storage while accumulating dot products in FP32 and scaling attention mask negative-infinity constants to FP16-safe bounds (critical for Gemma 3/4 and Qwen activations that overflow pure FP16).
* **NVIDIA TensorRT-RTX (`1c1cbd79ca`, `637f0801b7`, `671728ed`)**: Detects `libLiteRtDispatch_Nvidia.{so,dll}` (`runtime/util/nvidia_dispatch_library.h:26-45`), persists built TensorRT engines adjacent to the model file (`1c1cbd79ca`), compiles **only the single largest prefill signature** (`637f0801b7`, since TensorRT handles dynamic sequence lengths natively without static power-of-two buckets), and performs both main and MTP verifier/drafter sampling directly on the NVIDIA GPU (`671728ed`).

### 1.4 Heterogeneous CPU Scheduling (XNNPACK, YNNPACK, Highway Patches & big.LITTLE Affinity)
* **Selective YNNPACK vs XNNPACK Delegation (`5762b8d0`, `2ac0160a`, `22c01803`)**: Auto-enables `YNNPACK` when decomposed `SDPA` ops are present for faster attention, **except** when `odml.fused_sdpa_cache_update` is present (`22c01803`, where XNNPACK's fused cache-update kernel wins).
* **Custom Highway SVE Disable Patch on Broken Android Kernels (`third_party/highway/highway.patch`)**: Explicitly disables ARM SVE/SVE2 (`HWY_DISABLED_TARGETS=(HWY_SVE|HWY_SVE2|HWY_SVE_256|HWY_SVE2_128)`) on Android builds because several production Android kernels/devices advertise SVE capabilities inconsistently across heterogeneous cores or corrupt SVE vector length state across context switches, whereas 128-bit NEON (`HWY_NEON`) is rock-solid.
* **SoC-Aware CPU Core Affinity & QoS (`runtime/engine/cpu_affinity_utils.cc:29-76`, `62f7a8ec35`, `5e7b1b39f0`, `32bd49242d`, `e3faa91f28`)**:
  - **Why**: Including Cortex-A510/A520 little cores in XNNPACK/YNNPACK barrier-synchronized threadpools causes **straggler stalls** where 4–6 fast cores spin-wait at every layer norm / matmul barrier for 2 slow in-order little cores!
  - **Pixel Tensor Pinning (`62f7a8ec35`)**: Tensor G3 → `{4,5,6,7,8}`; Tensor G4 → `{4,5,6,7}`; Tensor G5/G6 → `{2,3,4,5,6,7}` (mid + prime cores only, excluding little cores `0..3` / `0..1`).
  - **Snapdragon 8 Elite (`5e7b1b39f0`)**: Pins SM8750/SM8850 threads to Oryon prime + performance cores.
  - **OS Scheduler QoS**: Promotes Android worker threads into `/dev/cpuset/top-app` (`32bd49242d`), and on Windows 11 calls `SetThreadInformation` to disable **EcoQoS / Power Throttling** (`e3faa91f28`) so background/console worker threads aren't silently parked onto E-cores at low clocks.

---

## 2. Prefill / Decode Multi-Signature Architecture, Shape Specialization & Caching

### 2.1 Multi-Signature Chunked Prefill & "Cautious Greedy" Work-Group Packing
Static-shape accelerators (NPUs, mobile OpenCL/Metal/WebGPU kernels) compile distinct entrypoints (`prefill_128`, `prefill_256`, `prefill_512`, `prefill_1024`, ..., and `decode`) inside a **single multi-signature TFLite FlatBuffer** so all signatures share one set of weight buffers in memory.

* **Work-Group Packing (`runtime/executor/litert_compiled_model_executor_utils.cc:518-699`)**:
  - Signatures are indexed into a sorted map keyed by `input_pos` length.
  - Given $N$ prompt tokens, `GetOptimizedPrefillWorkGroups` runs a **"cautious greedy" packer**: it greedily peels off the largest compiled signature $\le$ remaining tokens, then selects the smallest compiled signature $\ge$ the tail remainder (e.g., for `{128, 256, 512, 1024}` and $N = 640$, it schedules `512 + 128` with **0 wasted pad tokens** instead of a single `1024` chunk with 384 wasted tokens; for $N = 768$, `512 + 256`).
  - **No-Pad Closing Turn (`496725ce`)**: Avoids unnecessary padding on the final token handoff from prefill into decode, preserving exact KV step alignment.
* **Multimodal Vision-Split Prefill Signatures (`a2a993a25e`)**: On Artisan GPU, prefill signatures are additionally bucketed by `max_num_images` when vision is active so text-only turns don't pay vision-token attention/adapter overhead.
* **Per-Head & Multi-Window Signatures for Audio/MTP (`c31744fe85`)**:
  - When a model has $H$ conditional output heads (e.g., Qwen3-TTS's 15 codebook LM heads = 29% of drafter weights) where step $i$ only consumes head $i$, exporting `MtpStep` (backbone returning hidden state) + 15 separate `head_<i>` signatures in the same `.tflite` (sharing backbone weights) avoids computing 14 unused LM heads per step!
  - Similarly, exporting `decode_64`, `decode_32`, and `decode_16` signatures sharing weights (+2.2 MB metadata overhead) lets streaming vocoders emit the **first audio chunk with 4× lower TTFA** (`decode_16`) before switching to `decode_64` steady-state chunks.

### 2.2 Prime "Magic Number" Load-Time Shape Specialization
How do you ship **one** portable `.litertlm` model file while allowing different devices to compile static graphs for different context lengths (e.g., 2K on 4 GB RAM vs 32K on 12 GB RAM) or different prefill batch sizes?

* **Mechanism (`runtime/executor/magic_number_configs_helper.cc:86-475`, `c3af8f01`)**:
  - At export time, dynamic axes (KV context length, prefill chunk length, block-compressed `idx_block`, decode candidate batch) are exported not as `-1`, but as **unique prime numbers $> 10$** (e.g., `4099`, `1031`, `257`). Every dependent shape expression in the static graph (`prime * head_dim`, `prime / block_size`) carries that prime factor cleanly through constant folding!
  - At load/compile time, `MagicNumberConfigsHelper` inspects the graph's dimensions, matches prime factors against runtime target dimensions (multiples of 256 or powers of two), and rewrites tensor shapes in-place before accelerator compilation—while pruning redundant prefill signatures whose specialized sizes become larger than `max_tokens`.

### 2.3 Full-Delegation Hint (-3 GB RAM) & Multi-Tier Compilation Caching
* **Single-Delegate Full-Delegation Hint (`2326a6175c`, `903455d1`)**:
  - Standard TFLite keeps original FlatBuffer weight references and CPU arena plans alive in case any node falls back to CPU. By hinting to LiteRT that `prefill_*` and `decode` subgraphs are **100% delegated to a single backend**, LiteRT releases host-side fallback arenas and duplicate tensor metadata—**saving 3.0 GB of RAM on Gemma 3n 4B on Windows** (`2326a6175c`).
* **Precision- & FD-Aware Compilation + Weight Layout Caching (`omni/base/model_cache.h`, `runtime/executor/litert_compiled_model_executor_utils.cc:1386-1435`, `258f40e636`, `501c31f5`, `9d2d8cb8`, `4aa96a01`)**:
  - **Three distinct artifacts are cached on disk**:
    1. **NPU AOT/On-Device Context Binaries (`258f40e636`)**: Cuts Galaxy S26 Qwen3-0.6B NPU init from **69 s → 2.3 s (30×)**.
    2. **ML Drift / WebGPU / OpenCL Compiled Shaders + Rearranged Weights**: `_mldrift_program_cache.bin` + `_mldrift_weight_cache.bin`. Caching rearranged GPU weights avoids repeating host-side weight packing on warm start!
    3. **CPU XNNPACK Packed Weights**: `.xnnpack_cache`.
  - **Cache Key Invariants**: Must include `<model_stem>_<submodel_role>_<mtime>_<file_size>_<precision>` (`omni/base/model_cache.h:50-108`). Omitting `<submodel_role>` caused **base LLM and MTP drafter cache collisions** (`4aa96a01`); omitting `<precision>` caused silent FP16/FP32 cache corruption.
  - **Android Sandbox File-Descriptor Support (`501c31f5`)**: Supports passing pre-opened `ScopedFile` FDs for cache files because isolated Android app processes cannot call `open()` by path across sandbox boundaries.

---

## 3. Extreme Memory Resource Utilization (4 GB – 12 GB Devices & Browser 4 GB Wasm)

### 3.1 16 KB Page-Aligned `.litertlm` Container & Lazy Per-Section `mmap`
* **16 KB Alignment (`schema/core/litertlm_header_schema.fbs`)**: Every binary section (`TFLiteModel`, `TFLiteWeights`, `SP_Tokenizer`, `LlmMetadataProto`, `GenericBinaryData`) starts at an offset aligned to `BLOCK_SIZE = 16 * 1024` (**16 KB**). This guarantees zero-copy `mmap(offset)` compatibility across 4 KB Linux/Android kernels, **Android 15+ 16 KB page-size kernels**, and **16 KB Apple Silicon** kernels (with 64 KB alignment checks via `GetOffsetAlignment()` on Windows `dwAllocationGranularity`, `support/util/memory_mapped_file_win.cc:149-153`).
* **On-Demand Lazy Section Mapping (`e00152a0`, `693119b0`, `c0a8333d97`)**: `LitertLmLoader` maps *only* the header initially and maps individual sections on demand (`MapSection`), rather than mapping a 4–10 GB `.litertlm` file into virtual address space upfront.
* **OS-Specific Page-Fault & Readahead Control (`support/util/memory_mapped_file_posix.cc:131-141`, `df33afedd2`)**:
  - **Apple (`__APPLE__`)**: Immediately calls `madvise(data, length, MADV_DONTNEED)` right after `mmap()` to prevent macOS/iOS unified memory from speculatively paging in gigabytes of weights before accelerator upload.
  - **Linux / Android**: Skips `MADV_WILLNEED` when `access == Access::kRead` so reading metadata/headers does **not** trigger kernel readahead storms across adjacent multi-GB weight sections.
  - **Post-Upload Shared Tensor Eviction**: Sets `gpu_options.SetMadviseOriginalSharedTensors(true)` (`litert_compiled_model_executor_utils.cc:1174`) so once weights are uploaded/rearranged into GPU buffers, the original `mmap`'d host pages are `MADV_DONTNEED`-evicted from RSS!
* **Zero-Copy `mmap` String Tables for Multimodal Frontends (`449ae529a5`)**: Even non-tensor assets (multi-MB Chinese/Japanese `jieba`/`pypinyin`/`UniDic` G2P dictionaries for Kokoro TTS) are packed into 8-byte-aligned `LCJK` binary blobs inside `.litertlm` `GenericBinaryData` sections with `O(log N)` binary-searchable `SortedStringIndex` and `O(1)` `StringValueTable` `string_view` slices—zero heap allocations and zero startup parsing!

### 3.2 Operator-Aware Weight Externalization & Cross-Submodel SHA-256 Deduplication
Inspecting `python/litert_lm_builder/externalize_tflite_flatbuffer.py` (`df8bb66c15`, `90aac9c2`, `29447daa`) reveals a critical production insight: **blindly moving all TFLite tensors out of the FlatBuffer breaks accelerator delegates** (which expect small constants like shapes, axes, RoPE frequencies, and quant scales inline in the FlatBuffer).

* **Selective Op-Input Whitelist (`externalize_tflite_flatbuffer.py:51-62, 260-325, 420-560`)**:
  - Externalizes constant buffers into 64-byte-aligned (`_LITERT_HOST_MEMORY_BUFFER_ALIGNMENT = 64`) `TFLiteWeights` sections **only** for specific heavy weight inputs:
    - `FULLY_CONNECTED` (weights), `CONV_2D` (weights), `DEPTHWISE_CONV_2D` (only when `depthMultiplier == 1`), `EMBEDDING_LOOKUP` (table), and inputs `3..8` of 10-input quantized `CUSTOM "moe"` ops!
* **Cross-Model `(byte_length, sha256)` Deduplication (`externalize_tflite_flatbuffer.py:600-785`, `c30ab949d5`)**:
  - Hashes externalized weight slices by `(length, sha256)` across *all* submodels in a `.litertlm` package (`embedder`, `prefill/decode`, `mtp_drafter`, `vision_encoder`).
  - Identical weights—most notably **256k-vocab tied token embedding / LM head tables** shared between the embedder, main LLM, and MTP drafter—are stored **once** on disk and exposed via shared 64-byte-aligned memory spans (`ModelResourcesStreaming` shared external-buffer groups, `runtime/components/model_resources_streaming.cc:338-355`).

### 3.3 Bounded-Chunk Weight Streaming (`StreamedWeightsUploader` & Tee RingBuffer)
In browsers (Wasm32 4 GB address-space ceiling) and memory-tight edge devices, materializing a 3 GB `.litertlm` file in RAM before creating 3 GB of WebGPU buffers requires 6 GB peak memory and crashes immediately.
* **Offset-Sorted 4 MiB WebGPU Uploader (`runtime/util/streamed_weights_uploader.cc:35-83`, `35b09b1874`, `8b4824d9e1`)**:
  - `LitertLmStreamingLoader` parses only the container header, sorts external weight requests monotonically by file offset, and `DataStreamWebWeightUploader::Upload` streams each tensor in **4 MiB** chunks via `ReadAndDiscard` directly into `wgpu::Queue::WriteBuffer` (4-byte zero-padded per WebGPU spec), bounding transient staging heap to **4 MiB**!
  - Keeps `StreamedWeightsUploader` per-model alive across compilation because LiteRT may re-apply delegates (`runtime/util/streamed_weights_uploader.h:22-43`).
* **Zero-Allocation Circular `RingBuffer` Tee Stream (`js/packages/core/src/model_cache/tee_stream.ts:20-145`, `1f8e234ec1`)**:
  - Simultaneously streams network `fetch()` chunks into OPFS/IndexedDB cache and into C++/Wasm WebGPU compilation using a pre-allocated `Uint8Array` circular ring buffer with **deferred read-pointer advancement** (reclaiming space only on the *next* `generator.next()` pull so zero-copy `subarray` views remain valid while Wasm consumes them). Sized to **20 MB** (`1f8e234ec1`) because Firefox `ReadableStream` network chunks frequently exceed 2 MB!

### 3.4 Windowed & Quantized Per-Layer Embeddings (PLE) for Gemma 3n / Gemma 4
Models like Gemma 3n and Gemma 4 attach massive **Per-Layer Embedding (PLE)** tables ($V \times L \times d_{\text{ple}}$, often $>1\text{--}2\text{ GB}$ uncompressed) that have **tiny arithmetic intensity** ($O(1)$ row gather per token per layer) and **zero reuse** during decode. Putting PLE tables into NPU VTCM or GPU VRAM wastes gigabytes of scarce accelerator memory.
* **Host/mmap + Windowed PLE Offload (`runtime/components/embedding_lookup/embedding_lookup_text.cc:30-132`, `llm_litert_compiled_model_executor_windowed_ple_test.cc:54-132`, `cc1d024b`, `94239b94`, `647215ff`)**:
  - Keeps PLE tables quantized (`INT4` / `wi8` / `INT16`) in `mmap`-backed host pages (only the active token rows fault into OS page cache!) or dedicated quantized embedder subgraphs.
  - **Windowed PLE Lookup**: For models whose attention layers use local sliding windows of width $W$, PLE lookup only materializes embeddings for the active `[t - W + 1 .. t]` token window (left-padded with `-1` sentinel IDs) across chunked prefill, decode, and speculative MTP verification (`647215ff`)—bounding PLE activation transfer buffer size to $O(W)$ instead of $O(\text{max\_context})$.

### 3.5 Zero-Copy Ping-Pong KV Cache, In-Place Recurrent State & Head-Chunked 1M Attention
* **2× (Not 4×) Ping-Pong State Aliasing (`omni/base/stateful_litert_runner.cc:80-108`, `runtime/executor/litert/state.cc:535-603, 727-749`)**:
  - Stateful functional graphs have `state_in` and `state_out` tensors. Instead of allocating separate input and output sets and `memcpy`ing after every step, `LiteRT-LM` allocates two banks (`bank 0`, `bank 1`) and uses `TensorBuffer::Duplicate()` so `set_1.inputs == set_0.outputs` and `set_1.outputs == set_0.inputs`. Committing a step is a single integer flip: `active_set_ = 1 - active_set_` (`O(1)`, zero bytes copied), while meticulously tracking **bank parity** across multi-chunk prefills and checkpoint restores (`42f97b9058`).
* **Selective State Reset (`987620d48a`, `8cd9c91e`)**:
  - **Discovery**: Calling `memset(0)` / GPU buffer clear on *both* ping-pong banks of gigabyte KV caches during `Session::Reset()` caused massive latency spikes and **permanent GPU/COW memory growth** (touching previously untouched virtual pages!).
  - **Invariant**: Position-masked global and local ring KV caches (`TYPE_GLOBAL_KEY_CACHE`, `TYPE_LOCAL_KEY_CACHE`) never read unwritten future positions because the attention mask masks them out—so **they do NOT need to be zeroed on reset**! Only unmasked recurrent linear-attention / short-conv states (`TYPE_LINEAR_ATTENTION`) in the *currently active input bank* are zeroed on reset.
* **GPU In-Place State Mode & Hybrid Linear Attention (`state.cc:550-595`, `0a7de4d7cb`, `615d193f8e`)**:
  - Under `kGpuOptimizedInplace`, GPU kernels update KV caches, `odml.short_conv_step`, and Qwen3.5/Qwen4 `gated_delta_update` states **in-place in a single bank** (cutting KV/state VRAM in half from 2× to 1×!).
  - **Subtle SWA Exception (`state.cc:550-595`)**: Even in GPU in-place mode, **local sliding-window KV inputs must still be bound during prefill** because multi-chunk ring-buffer prefill reads prior chunks' local KV entries!
* **INT8 KV Cache & Auto Head-Chunked Attention (`95708cdb`, `45c72ca445`)**:
  - Artisan GPU supports `kv_cache_type = INT8` (`95708cdb`) and enables `head_chunked_attention_mib = 0` (auto-sized) by default (`45c72ca445`), tiling attention score materialization across query heads so long-context prefill/decode (up to **1M context** on Qwen4) never allocates $O(H \times S_{\text{chunk}} \times S_{\text{ctx}})$ scratch VRAM at once.

### 3.6 True Per-Vendor Accelerator Memory Profiling on Android
Standard Android `Debug.getNativeHeapAllocatedSize()` and even DMA-BUF `/proc/self/fdinfo` (`runtime/util/memory_profiling/accelerator_memory_monitor.cc:54-165`, which deduplicates FDs by `inode`) miss **most GPU memory**, because mobile OpenCL/Vulkan drivers allocate from private kernel driver pools!
* **Vendor `/proc` Accounting (`e5fb573d9f`, within 2% of `memtrack`)**:
  - **Qualcomm Adreno (`KGSL`), Imagination `PowerVR`, Samsung `Xclipse`**: Sums bytes mapped from the GPU device node in `/proc/self/maps` (~1 ms scan cost).
  - **ARM `Mali`**: Mali maps GPU allocations by raw physical frame number (`PFNMAP`), which inflates `VmRSS` in `/proc/self/status` *without* appearing in `/proc/self/smaps_rollup`'s `Rss`! Thus `Mali GPU RAM ≈ VmRSS - smaps_rollup.Rss`.
  - **Profiling Overhead Guard**: Because `/proc/self/smaps_rollup` takes **10–30 ms** on a mobile kernel (which would stall a 20 ms/tok decode loop!), address-space walks are rate-limited to `kAddressSpaceRefreshInterval = 500 ms` while lightweight `/proc/self/fdinfo` DMA-BUF scans run at 50 ms.

---

## 4. Async Execution Pipeline, On-Device Sampling, MTP & Multimodal Staging

### 4.1 GPU-Side Next-Step Input Staging & Pipelined Decode (`Sampler::HandlesInput()`)
In a naive LLM runtime, every decode step performs a synchronous ping-pong:
`GPU Forward -> GPU-to-CPU Readback (256k FP32 = 1 MB!) -> CPU TopK/TopP -> CPU-to-GPU Upload(next_token, pos, mask) -> GPU Forward`.

`LiteRT-LM` eliminates **both** the 1 MB logit readback and the host-blocking next-step launch roundtrip (`runtime/components/sampler.h:21-30, 60-101`, `faba3507`, `76feb808`, `3bc29519`):

```mermaid
sequenceDiagram
    participant Host as Host Decode Thread
    participant GPU as GPU Queue (OpenCL / Metal / WebGPU)
    Note over GPU: Step t Transformer Forward -> GPU Logits
    Host->>GPU: SampleToIdAndScoreBuffer()
    activate GPU
    GPU->>GPU: 1. TopK/TopP Kernel -> 4-byte int32 token_id
    GPU-->>Host: 2. Async Readback/Blit of step t token_id (4 bytes)
    GPU->>GPU: 3. Input-Handler Graph: write token_id, pos+1, mask into Step t+1 GPU inputs
    Host->>GPU: 4. Invoke inference_func() -> Enqueue Step t+1 Transformer Forward!
    deactivate GPU
    GPU-->>Host: 5. Wait ONLY on Step t readback event -> Detokenize & Stream token t while GPU runs Step t+1!
```

Three critical backend-specific synchronization fixes make this pipeline fly:
1. **OpenCL Main-Queue Ordering (`runtime/components/top_k_opencl_sampler.cc:127-148, 535-580`, `20ca83b31e`)**: Enqueues non-blocking `clEnqueueReadBuffer` for step $t$'s 4-byte token ID **immediately after** the sampling kernel on the main queue and calls `clFlush` *before* enqueuing step $t+1$'s input-handling and transformer kernels—then waits on the read event *after* step $t+1$ is already queued on the GPU!
2. **Metal ARM64 `WFE` Hardware Event Wait (`runtime/components/top_k_metal_sampler.mm:373-425, 658-730`, `39889f6f68`)**: Calling `[commandBuffer waitUntilCompleted]` puts the calling thread to sleep in the XNU kernel, incurring **15–25% slower decode on iPhone 15 Pro** due to kernel wake-up latency and core frequency ramp-down. `CompletionWaiter` instead attaches a `addCompletedHandler` block that `std::memory_order_release`-stores a flag and executes `SEV`, while the ARM64 decode thread waits in user space with `LDAXR` / `WFE` (Wait-For-Event low-power architectural pause) / `CLREX`!
3. **WebGPU `EM_ASYNC_JS` Direct `mapAsync` Await (`runtime/components/top_k_webgpu_sampler.cc:65-110, 580-628`, `fd03d1c326`)**: Previously, Wasm polled WebGPU readback completion via `while (!done) emscripten_sleep(1)`. HTML5 browsers clamp nested `setTimeout()` callbacks to **≥ 4 ms** after 5 nesting levels, silently adding **~4 ms to every single token**! Switching to `EM_ASYNC_JS` directly `await`s the native JavaScript `GPUBuffer.mapAsync()` microtask Promise with **0 ms timer clamping**.
4. **Safety Guards (`a24de838`)**: `HandlesInput()` is automatically bypassed when the model uses host-side PLE lookup (e.g., Gemma 3n CPU PLE needs the sampled token ID on CPU before step $t+1$ can start) or when single-bank KV buffers would race between steps.

### 4.2 Vectorized CPU Sampling & Zero-Allocation Constrained Decoding
When sampling runs on CPU (CPU backend, NPU non-greedy, or host-PLE models):
* **Highway 4-Vector SIMD Threshold-Pruned Top-K (`runtime/components/sampling_cpu_util.cc:131-253`, `4dcc05f8a3`)**:
  - Maintains a size-$k$ min-heap (`1 < k <= 1024`) whose root is the current $k$-th best threshold $\tau$.
  - Scans 256k logits in unrolled blocks of `4 × Lanes(d)` using `hn::Gt(vec, threshold_vec)` and `hn::AllFalse`: **entire 16–64 float blocks are skipped in ~2 cycles** without scalar branching whenever no logit beats $\tau$ (which is true for $>99.9\%$ of a 256k vocabulary after the first few hundred tokens!).
  - Fast-paths `k == 1` directly to `MaxElement()` without computing `Softmax` (**4.8× speedup at `TopK=40`, 2.1× at `TopK=256`**).
* **Explicit SIMD 8-Accumulator ArgMax (`sampling_cpu_util.cc:50-129`, `a669e5e6`)**: Clang on Android `arm64` failed to autovectorize index-tracking `argmax` loops; explicit 128-element tiled Highway `FixedTag<float, 4>` × 2 vector accumulators search within a tile for the winning index *only* when that tile's max beats the running global max.
* **Buffer Reuse & Direct FP16 Read (`2ebb9b56`, `e727695a`)**: Hoists `logits_data_` / `min_heap` / `index_of_topk` vectors across steps (avoiding 1 MB per-token `std::vector` zero-init) and converts FP16 `TensorBuffer` logits directly.
* **Grammar/Regex Masking (`PATCH.llguidance_perf`, `0405a616`)**: Hoists `llguidance` `tok_bitmask` allocation to `ComputeLogitsMask` initialization (`memset` reuse per step) and scans allowed tokens 32 bits at a time via `uint32_t` trailing-zero bit-scans, skipping `0x00000000` words entirely.

### 4.3 Multi-Token Prediction (MTP) Speculative Decoding & Cost-Based Adaptive Gating
Speculative decoding (`LlmLiteRtMtpDrafter` + `LlmLiteRtVerifier`) is **not** universally faster on edge hardware: when acceptance rate drops (high-entropy creative/code generation, domain mismatch, or tight grammar constraints) or drafter bandwidth overhead is high, speculation *regresses* tok/s and wastes battery.

* **Closed-Loop `MtpGatingPolicy` (`runtime/executor/mtp_gating_policy.h:21-67`, `mtp_gating_policy.cc:23-348`, `952bf286`, `e9b9db2a`)**:
  - Measures actual wall-clock **cost per emitted token** (`ms / token`):
    - Speculative cost = ratio of EMAs: $\hat{C}_{\text{spec}} = \frac{\text{EMA}(\text{round\_ms})}{\text{EMA}(\text{round\_tokens})}$ with $\alpha = \max(1 - 2^{-1/32}, 1/n)$ (`ema_half_life_steps = 32`, `min_samples = 16`, skipping the 1st sample of each turn to exclude cold dispatch jitter).
    - Plain decode cost = $\hat{C}_{\text{plain}} = \text{EMA}(\text{step\_ms})$.
  - **Hysteresis & Geometric Probe Backoff**:
    - Disables speculation when $\hat{C}_{\text{spec}} > \hat{C}_{\text{plain}} \times (1 + 0.05)$ (`deadband = 0.05`). If speculation warms before plain cost is known, forces a one-time plain bootstrap (`up to 4 × 16 steps`).
    - While disabled, runs a **4-step speculative probe** every **64 plain steps** (`probe_interval = 64`, `probe_length = 4`), re-enabling *only* if probe cost $< \hat{C}_{\text{plain}} \times (1 - 0.05)$ (`profit_margin = 0.05`).
    - Failed probes back off geometrically up to `max_probe_interval = 128`, and rapid disable-after-reenable ("flapping") doubles backoff up to `max_flap_probe_interval = 512`!

### 4.4 Multimodal Staging, Encoder Eviction, Prefix Caching & Channel Refill
* **Vision/Audio Buffer Reuse & Lazy/Evictable Lifecycle (`d78488c4f2`, `d2dfe3aafd`, `efcd5baf`)**:
  - **Persistent Signature I/O Buffers (`d78488c4f2`)**: Vision encoder and adapter allocate input/intermediate `TensorBuffer`s once per signature rather than per `Encode()` call, avoiding repeated accelerator DMA/buffer registration overhead on every frame/image (except WebGPU/Metal caller-owned output buffers).
  - **Deferred Load + Post-Encode Eviction Pattern (`d2dfe3aafd`)**: For CPU XNNPACK weight-cached encoders, commit `d2dfe3aafd` introduced deferring vision/audio compilation until media arrives, keeping the vision executor warm across all images in a multi-image prefill batch, and evicting reloadable encoder memory before LLM prefill so vision weights and LLM KV scratch never peak simultaneously (note: `ResourceManager` in `HEAD` was subsequently refactored around mutex-guarded `Acquire*Executor` handles in `resource_manager.cc:931-1001`, while `omni/leased_session.h` enforces single-active-session RAII `LeasedSession` ownership across multi-stage `AsyncStageScheduler` pipelines).
  - **Parallel Tokenizer + Executor Init (`efcd5baf`, `283ebcfa`)**: Loads SentencePiece/HuggingFace tokenizers concurrently on a background thread while compiling accelerator models.
* **Radix/Longest-Prefix Session Caching (`runtime/core/prefix_cache.cc`, `cached_session.cc`)**: `PrefixCache` hashes token prefixes and stores `ExecutionContext` snapshots (`KV` + step + decode start token) so repeated system prompts or multi-turn branches resume from the longest cached token prefix without re-prefilling.
* **Non-Blocking Post-Decode Reasoning-Channel KV Refill (`c3724b0d9e`, `ff537252f4`)**:
  - Models like Gemma 4 / Qwen3 emit `<thought>...</thought>` reasoning channels that should be stripped from multi-turn history so they don't bloat future context.
  - After emitting the final response token, `Conversation::SendMessageAsync` **immediately fires the user completion callback** (zero perceived tail latency!) while scheduling an asynchronous background task to rewind/restore to the pre-turn checkpoint and re-prefill *only* the stripped visible response tokens (`c3724b0d9e`), chaining any next user turn behind that background future.

---

## 5. Edge-Specific Pitfalls & Forensic Postmortems from Commit History

Every inference optimization team building for mobile, desktop, and web will hit these exact traps unless explicitly guarded:

### Pitfall 1: In-Place `mmap` Shape Patching (`MagicNumbers`) + `madvise(MADV_DONTNEED)` = Silent Graph Corruption (`df33afedd2`)
* **Mechanism**: To save RAM after uploading shared weights to GPU, `gpu_madvise_original_shared_tensors = true` calls `madvise(..., MADV_DONTNEED)` on the `MAP_PRIVATE` memory-mapped model pages. However, when `MagicNumberConfigsHelper` rewrites prime placeholder dimensions in-memory on those `MAP_PRIVATE` copy-on-write pages, `MADV_DONTNEED` on Linux/Android **discards dirty private COW pages and reverts them back to the original unmodified on-disk file contents**! If any subsequent signature or delegate inspects the FlatBuffer again, all specialized shapes silently revert to prime numbers.
* **Rule**: Never call destructive page-discard (`MADV_DONTNEED` on Linux `MAP_PRIVATE` or `DiscardVirtualMemory`) on copy-on-write mapped regions containing live in-place metadata/shape patches; separate immutable weight sections from mutable FlatBuffer metadata, or disable `madvise` discard when in-place patching is active. Also tolerate `EINVAL` on unaligned sub-page tails (`9a20d8ae`).

### Pitfall 2: Sliding-Window Ring-Buffer KV & Recurrent State Corruption on Step Rewind / MTP Rejection (`920b8452`, `ff537252f4`)
* **Mechanism**: With standard position-indexed global KV caches (`[B, H, max_seq, D]`), rewinding from step $t + k$ back to $t$ (after rejecting $k$ speculative MTP draft tokens or stripping `<thought>` tokens) is free: just set `step = t`, because slots $[t..t+k)$ are masked out and overwritten later. **With a ring-buffer local SWA cache of size $R$ or recurrent linear attention (`odml.short_conv_step`, `gated_delta_update`)**, writing draft/reasoning position $p$ overwrites ring slot $p \bmod R$—which **destroys valid historical KV state from position $p - R$**!
* **Fixes**:
  - `920b8452`: NPU MTP ring-buffer speculation must save/restore overwritten ring slots (or snapshot `llm_litert_npu_ring_buffer_state.cc:49-85` to cheaper host RAM) before speculative verify steps.
  - `ff537252f4`: Disabled naive step-counter `enable_rewinding` by default on CPU/GPU/Artisan-ringbuffer backends, routing checkpoints through `SaveContext`/`RestoreContext` which snapshot *only* non-rewindable local SWA ring buffers and linear-attention recurrent states while leaving large global KV caches uncopied!

### Pitfall 3: CPU Delegate Silent FP16 → FP32 Weight Upcast Destroying Bandwidth & RSS (`c31744fe85`)
* **Mechanism**: Exporting a "small" 110M-parameter MTP drafter in **FP16** (~220 MB) caused XNNPACK/CPU delegates on machines without native FP16 weight-residence paths to **upcast all weights to 440 MB FP32 at load time**, streaming 440 MB from DRAM on *every single 5-layer draft step* (190 ms/frame, 7× slower than the 28-layer INT4 main model!).
* **Rule**: On CPU delegates, FP16 weights can be *slower and 2× larger* than expected due to silent FP32 upcasting; always verify packed weight residency and prefer **dynamic INT8 / blockwise INT4** weights on CPU (111 MB, **3× speedup, -415 MB RSS**).

### Pitfall 4: Apple Secondary Thread 512 KiB Stack Overflow (`SIGBUS`) During SIMD Prefill (`84a5c530f5`)
* **Mechanism**: Linux `glibc` defaults `std::thread` / `pthread` stacks to **8 MiB**, masking deep stack frames or aligned stack tile buffers inside XNNPACK/YNNPACK kernels. macOS and iOS default secondary pthreads to **512 KiB** (while main thread gets 8 MiB), causing `YNNPACK` 128-token prefill on Qwen3-0.6B to crash with **`SIGBUS` on iPhone 18 Pro and macOS**!
* **Rule**: Explicitly configure worker/execution pthreads to **1 MiB stack size** (`pthread_attr_setstacksize`): prevents `SIGBUS` stack overflows on Apple Silicon while *shrinking* virtual stack reservation by 7 MiB/thread on Linux!

### Pitfall 5: Windows Named `CreateFileMappingA("whole")` Snapshot Bug on Lazy Multi-GB Containers (`13d4cd992f`)
* **Mechanism**: Passing a constant name `"whole"` to `OpenFileMappingA` / `CreateFileMappingA` (`support/util/memory_mapped_file_win.cc:125-128`) creates a **process-global kernel section object** pinned to the very first file handle and extent mapped in the process! Lazy `MapViewOfFile` calls for late `.litertlm` sections (like `TF_LITE_MTP_DRAFTER` several GB into the file, or a second model loaded in the same process) silently reused the wrong kernel section object and mapped garbage/empty bytes!
* **Rule**: Always pass `nullptr` (unnamed/anonymous mapping) to `CreateFileMappingA` unless intentional IPC shared memory with a unique per-file GUID is required.

### Pitfall 6: Callback Lock-Order Inversion & Self-Deadlock in Async Streaming Engines (`5995c80e10`, `c3724b0d9e`)
* **Mechanism**: Invoking user streaming token callbacks while holding `ResourceManager::executor_mutex_` allowed client callbacks to call `CancelAllTasksInSession()` or `GetBenchmarkInfo()`, acquiring `session_and_task_lookup_mutex_` (`executor_mutex_ -> lookup_mutex_`), while `ReleaseSession()` acquired `lookup_mutex_ -> executor_mutex_`—triggering `SIGABRT` deadlocks!
* **Rule**: Enforce a strict DAG lock hierarchy; never hold inner executor/hardware locks across user streaming callbacks, and keep telemetry/token-count getters lock-free or non-blocking (`c3724b0d9e`).

### Pitfall 7: Clang `[[clang::trivial_abi]]` Calling Convention `SIGBUS` Across Prebuilt Shared Libraries (`6c5d62b82b`)
* **Mechanism**: `absl::Status` wraps a single pointer-sized `uintptr_t rep_`, but has a non-trivial destructor. With `ABSL_ATTRIBUTE_TRIVIAL_ABI`, ARM64 AAPCS passes/returns `absl::Status` in register `x0`; without it, C++ passes a hidden indirect pointer in `x8`! Mixing a prebuilt plugin (`libGemmaModelConstraintProvider.so`) and host runtime with mismatched `trivial_abi` flags caused immediate `SIGBUS` on first constrained decode call on Android/Apple ARM64.
* **Rule**: C API boundaries (`c/engine.h`) or identical ABI attributes (`-fclang-abi-compat` / patched `abseil`) are mandatory for plugin/dispatch boundaries.

### Pitfall 8: Uninitialized Zero-Rank Optional Adapter Tensors & Double Buffer Locks (`4d4fd6e5`, `b72317b8`)
* **Rank-0 LoRA (`4d4fd6e5`)**: Leaving `lora_param_tensor` uninitialized when `lora_rank == 0` fed NaN/garbage GPU memory into fused matmul-LoRA shaders (`out = Wx + 0 * garbage = NaN` under fast-math!). Always zero-fill disabled optional GPU adapter buffers once at init.
* **Double Attention-Mask Lock (`b72317b8`)**: Calling `InitializeAttentionMask` (Lock → memset → Unlock/Flush) followed by `FillAttentionMask` (Lock → write causal window → Unlock/Flush) doubled PCIe/driver map-unmap synchronization every step; fusing into a single `InitializeAndFillAttentionMask` lock scope eliminated half the buffer mapping overhead.

---

## 6. Candidate Actionable Skills for `inference-runtime-skills`

Below are **12 concrete, runtime-agnostic optimization skills** distilled from `LiteRT-LM` for Phase 2 synthesis alongside `TensorRT-Edge-LLM`, `Tensor Fold`, `llama.cpp`, and `mlx-lm`:

### Skill 1: `npu-subgraph-disaggregation-and-metadata-gating`
* **When to apply**: Deploying LLMs/VLMs on static-graph NPUs (Qualcomm QNN HTP, MediaTek NeuroPilot, Google Tensor, Apple ANE/CoreAI, Intel OpenVINO).
* **Core pattern**: Keep compute-dense transformer blocks on NPU (`INT4`/`INT8` weights, `INT16`/`FP16` activations), but disaggregate dynamic/memory-sparse boundary ops (Embedding + PLE gather, RoPE slice, causal/bidirectional mask construction, ring-buffer KV scatter, and 256k-vocab sampling) into zero-copy `Duplicate()`-wired auxiliary subgraphs or NEON kernels. Gate handwritten CPU/SIMD replacements behind explicit model-metadata capability flags—except in-place ring-buffer KV updates where static NPU graphs cannot avoid full-tensor copies. Cap NPU context-binary loader arenas (e.g., 16 MB QNN HTP file-read budget) and warm up only the smallest context tier at init.

### Skill 2: `multi-signature-chunked-prefill-and-prime-shape-specialization`
* **When to apply**: Accelerators requiring AOT/static shapes or suffering recompile stalls on dynamic prompt lengths.
* **Core pattern**: Export a single weight-sharing model with logarithmic static prefill buckets (`prefill_128`, `256`, `512`, `1024`) + `decode` (and `decode_16/32/64` for low-TTFA streaming audio, or `head_<i>` for multi-codebook MTP). Schedule prompts via cautious-greedy bucket packing (`640 -> 512 + 128`) to minimize both dispatch count and tail padding. Export configurable static axes (context length, batch, block count) as unique primes $>10$ so load-time shape specialization can rewrite graph dimensions cleanly before compilation. On natively dynamic backends (e.g., TensorRT), compile only the max prefill signature.

### Skill 3: `zero-copy-ping-pong-state-and-selective-reset`
* **When to apply**: Stateful KV-cache and hybrid recurrent/linear-attention models (`Mamba`, `GatedDeltaNet`, `short_conv`, SWA + global KV).
* **Core pattern**: Wire `bank_1` inputs to `bank_0` outputs via reference-counted handle duplication (`O(1)` index flip per step, 2× buffers instead of 4×), or 1× buffer with in-place GPU kernels (`kGpuOptimizedInplace`, retaining local SWA KV inputs during multi-chunk prefill). **Never zero-fill position-masked KV caches on session reset** (prevents COW page allocation and GPU bandwidth spikes); zero *only* unmasked recurrent linear-attention/conv states in the active input bank. For checkpoints/rewinds/speculative rejection, snapshot *only* non-rewindable SWA ring buffers and recurrent states while rewinding global KV step counters in `O(1)`.

### Skill 4: `gpu-chained-sampling-and-nonblocking-token-readback`
* **When to apply**: Mobile/Desktop/Web GPU decode (OpenCL, Metal, WebGPU, Vulkan, CUDA/TensorRT).
* **Core pattern**: Never read 128k–256k logits back to CPU. Run Top-K/Top-P sampling on GPU, enqueue an async 4-byte `int32` readback of step $t$'s token ID immediately behind sampling, run a tiny GPU input-staging kernel that writes `(token_id, input_pos + 1, mask_update)` directly into step $t+1$'s GPU input buffers, and **submit step $t+1$'s transformer forward before waiting on step $t$'s readback**. Avoid OS kernel sleeps (`waitUntilCompleted` on Metal ARM64 → use callback + `LDAXR`/`WFE`; `emscripten_sleep` on WebGPU → use direct `mapAsync` microtask Promise).

### Skill 5: `page-aligned-lazy-container-and-op-aware-weight-dedup`
* **When to apply**: Designing model containers and loaders for 4 GB–12 GB mobile/edge/browser targets.
* **Core pattern**: Align all container sections to **16 KB** (Android 15+ & Apple Silicon page size; 64-byte internal tensor alignment) and `mmap` sections lazily on demand using unnamed OS mappings. Externalize large constant tensors out of graph metadata *only* for delegate-supported heavy ops (`MatMul`/`FC`, `Conv2D`, `Embedding`, `MoE` expert weights), and deduplicate external blobs by `(byte_len, sha256)` across embedder, main decoder, and MTP drafter. On Apple, issue `madvise(MADV_DONTNEED)` immediately on `mmap`; on Linux/Android, skip `MADV_WILLNEED` for read-only metadata views, and `MADV_DONTNEED` original shared weight pages post-GPU upload (*only* when no in-place `MAP_PRIVATE` patches exist!).

### Skill 6: `bounded-chunk-weight-streaming-for-constrained-heaps`
* **When to apply**: WebGPU/Wasm (4 GB address limit) and low-RAM mobile devices loading multi-GB models over network or disk.
* **Core pattern**: Parse container headers first, sort all external weight upload requests monotonically by byte offset, and stream through a bounded **4 MiB** staging buffer (`ReadAndDiscard` → `queue.WriteBuffer`) while teeing network downloads to persistent cache via a pre-allocated **20 MB** zero-allocation ring buffer with deferred read-pointer reclamation.

### Skill 7: `windowed-mmap-per-layer-embedding-offload`
* **When to apply**: Architectures with Per-Layer Embeddings or massive sparse lookup tables (Gemma 3n, Gemma 4).
* **Core pattern**: Keep gigabyte low-arithmetic-intensity PLE tables off GPU/NPU SRAM/VRAM in quantized (`INT4`/`INT8`/`INT16`) `mmap`-backed host pages or dedicated embedder subgraphs. During chunked prefill, decode, and MTP verification, gather PLE rows *only* for the active `[t - W + 1 .. t]` local sliding-window token span rather than full context length.

### Skill 8: `cost-per-token-adaptive-speculative-decoding-gate`
* **When to apply**: MTP, Eagle, Medusa, or draft-model speculative decoding in variable-acceptance interactive workloads.
* **Core pattern**: Track EMA wall-time per emitted token $\hat{C}_{\text{spec}} = \text{EMA}(\text{ms})/\text{EMA}(\text{tokens})$ vs $\hat{C}_{\text{plain}}$ (`half_life = 32`, `min_samples = 16`, skipping turn-start cold sample). Disable speculation when $\hat{C}_{\text{spec}} > 1.05 \times \hat{C}_{\text{plain}}$; probe for 4 steps every 64 plain steps with geometric backoff (`64 -> 128`) and anti-flap doubling (`up to 512`) so low-acceptance regimes (coding/creative/constrained grammar) automatically fall back to zero-overhead plain decode.

### Skill 9: `simd-threshold-pruned-cpu-sampling-and-bitmask-reuse`
* **When to apply**: Large-vocabulary (128k–256k+) CPU Top-K/Top-P sampling and grammar-constrained decoding.
* **Core pattern**: Short-circuit `k == 1` before `Softmax`. For `1 < k <= 1024`, maintain a min-heap of size $k$ and scan logits in 4-vector SIMD blocks (`Highway` / NEON / AVX2) comparing against the heap-root scalar threshold (`AllFalse(Gt(v, root))`), skipping $>99.9\%$ of elements without scalar branching. Pre-allocate logit/heap scratch buffers and grammar `uint32_t[]` token bitmasks once per session, scanning allowed bits with `ctz` word loops.

### Skill 10: `heterogeneous-soc-core-affinity-and-ui-friendly-gpu-queues`
* **When to apply**: Mobile phones, ARM laptops, and hybrid x86 (P+E core) desktops running interactive apps.
* **Core pattern**: Exclude in-order little/efficiency cores from barrier-synchronized CPU threadpools (pinning to prime + mid performance cores per SoC topology, promoting to Android `/dev/cpuset/top-app`, and disabling Windows 11 EcoQoS thread throttling), set explicit **1 MiB** worker thread stacks (preventing Apple 512 KiB `SIGBUS` while saving 7 MiB/thread on Linux), and configure mobile GPU queues to **Low Priority** (`CL_QUEUE_PRIORITY_LOW_KHR`) with bounded kernel flush batch sizes so LLM prefill never drops 120 Hz UI frames.

### Skill 11: `lazy-evictable-multimodal-encoders-and-async-channel-refill`
* **When to apply**: Multimodal VLMs/ASR/TTS and reasoning (`<thought>`) models on memory-limited edge devices.
* **Core pattern**: Parallelize tokenizer init with model compilation; pre-allocate and reuse encoder signature I/O `TensorBuffer`s across `Encode()` calls; keep weight-cached CPU vision/audio encoders unloaded until media arrives, batch all images in a turn through the warm encoder, then evict encoder memory before LLM prefill. When stripping `<thought>` channels post-decode, fire the user completion callback immediately and schedule checkpoint-restore + visible-token KV refill asynchronously in the background.

### Skill 12: `vendor-accurate-edge-accelerator-memory-telemetry`
* **When to apply**: Benchmarking and preventing OOM kills on Android/Linux/Apple/Windows accelerators.
* **Core pattern**: Combine inode-deduplicated DMA-BUF `/proc/self/fdinfo` scans (50 ms cadence, lower bound covering NPU buffers) with rate-limited (500 ms cadence, avoiding 10–30 ms `smaps_rollup` stalls) per-vendor GPU driver pool readers: `/proc/self/maps` GPU device mappings on Adreno KGSL / PowerVR / Xclipse, and `VmRSS - smaps_rollup.Rss` for `PFNMAP` driver pages on ARM Mali.
