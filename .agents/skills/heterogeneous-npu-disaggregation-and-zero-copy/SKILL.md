---
name: heterogeneous-npu-disaggregation-and-zero-copy
description: Disaggregate mobile/PC NPU prefill + GPU/CPU decode + Vision/Audio encoders with 30x role-keyed NPU binary caches, prime magic-number static shape patching, AHardwareBuffer/DMA-BUF zero-copy KV/embeddings, -3 GB single-delegate CPU fallback drops, and COW page protection.
---

# Heterogeneous NPU Disaggregation, Zero-Copy Buffers & Cold-Start Caches

## When to Use

Load this skill whenever deploying LLMs / VLMs / audio models across **Qualcomm Hexagon QNN HTP**, **MediaTek NeuroPilot**, **Google Tensor EdgeTPU**, **Intel Lunar Lake/Core Ultra OpenVINO NPU**, or **Apple CoreML/BNNS** (`LiteRT-LM`, `ExecuTorch`), paired with [liveness-safe-graph-fusion-and-arenas](../../../skills/common/liveness-safe-graph-fusion-and-arenas/SKILL.md) and [radix-kv-prefix-and-swa-caching](../../../skills/common/radix-kv-prefix-and-swa-caching/SKILL.md):

- **First-launch / cold-start NPU compilation takes `30–70 seconds`** or invalidates whenever vision/audio subgraphs load.
- **Peak RAM spikes by `2–4 GB` on Android/Windows** holding duplicate CPU fallback weights or copying KV/embeddings between NPU and GPU.
- **Static-shape NPUs fail on variable prompt lengths** or mysteriously revert to strange prime dimensions (`4099`, `1031`) mid-session!
- **Base + LoRA / speculative MTP models double NPU weight memory** on Intel OpenVINO NPU or Qualcomm QNN.

Deep-dive reference: [references/npu-backends-and-zero-copy-matrix.md](references/npu-backends-and-zero-copy-matrix.md), [docs/forensics/litert-lm.md](../../../docs/forensics/litert-lm.md), and [docs/cross-pollination/cold-start-npu-disaggregation-and-sampling.md](../../../docs/cross-pollination/cold-start-npu-disaggregation-and-sampling.md).

## Quantitative Crossovers & Equations

1. **Asymmetric Modality & Phase Disaggregation Law (`LiteRT-LM`, `ExecuTorch`)**:
   - **Vision / Audio Encoders (`ViT` / `Conformer`)**: Fixed dense tiles $\implies$ run on **NPU** (`QNN HTP` / `NeuroPilot` / `CoreML`), then **immediately evict encoder arenas before LLM prefill scratch activates** (`LiteRT-LM d2dfe3aa`).
   - **Chunked Prompt Prefill (`M = 128..1024`)**: Compute-bound `8da4w` / `INT4` GEMMs $\implies$ run on **NPU** (`3×–6×` better tok/J than mobile GPU/CPU).
   - **Autoregressive Decode (`M = 1`) + Dynamic Speculative Verify**: Memory-bandwidth & dynamic-control bound $\implies$ keep on **NPU** when static `decode_1`/`verify_4` multi-signature weight sharing works, OR hand off zero-copy `AHardwareBuffer` / `DMA-BUF` KV to **Mobile GPU (`OpenCL`/`Vulkan`/`Metal`) or ARM `KleidiAI`/`SME2` CPU** without copying a single byte!

2. **Role-Keyed On-Device NPU Compile Cache (`LiteRT-LM 258f40e6`)**:
   Keying serialized NPU binaries on `(model_uuid, submodel_role, soc_driver_build, shape_bucket)` cuts cold-start initialization from **`69.0 s -> 2.3 s` (`30×` speedup!)** without cross-clobbering `[vision, audio, embedder, llm_prefill_128, llm_decode_1]`.

3. **Single-Delegate CPU Fallback Drop (`LiteRT-LM 2326a617`)**:
   Once `100%` of subgraph nodes partition onto the NPU/GPU delegate, immediately release the runtime's `mmap` / CPU fallback FlatBuffer weight handle $\implies$ **`-3.0 GB` steady-state RAM** on `7B–9B` models!

## Step-by-Step Optimization Recipe

1. **Specialize Static NPU Signatures via Prime Magic-Number Patching — and Guard COW Pages! (`LiteRT-LM 789428b7, df33afed`)**:
   - Export AOT NPU graphs with distinct **prime sentinel dimensions** (e.g., `seq_len = 4099`, `kv_cache_max = 1031` — primes never collide with real hidden dims like `128`, `256`, `4096`!) and patch the `MAP_PRIVATE` FlatBuffer metadata in-memory at init to the device's target `{128, 512}` prefill and `KV_MAX` buckets.
   - **CRITICAL INVARIANT (`df33afed`)**: **NEVER call `madvise(..., MADV_DONTNEED)` on `MAP_PRIVATE` pages touched by prime-number patching!** On Linux/Android, `MADV_DONTNEED` on `MAP_PRIVATE` discards dirty Copy-on-Write pages and **silently reloads the unpatched on-disk `4099` prime sentinel on the next page fault**! Restrict `MADV_DONTNEED` strictly to unmodified, page-aligned read-only weight regions.
2. **Share One Physical Weight Bank Across Multi-Signature Buckets & LoRA (`LiteRT-LM 496725ce`, `ExecuTorch`)**:
   - Bind `{prefill_128, prefill_512, verify_4, decode_1}` signatures to **one physical weight allocation**:
     - Qualcomm QNN HTP: QNN multi-graph shared weight context (`ExecuTorch QNN`, `LiteRT-LM`).
     - Intel OpenVINO NPU: set `ov::intel_npu::NPUW_WEIGHTS_BANK` (`LiteRT-LM`) so base LLM + LoRA / MTP heads share weights (`-45%` RAM).
   - Deduplicate identical tensors across submodels by `(byte_length, sha256_digest)` (`LiteRT-LM c30ab949`).
3. **Wire Zero-Copy `AHardwareBuffer` / `DMA-BUF` + Storage-Domain NPU KV Init (`LiteRT-LM`)**:
   - Allocate shared KV cache, token embeddings, and ViT output tensors in hardware-backed `AHardwareBuffer` (`QNN` RPCMEM `dmabuf_fd` + `OpenCL`/`Vulkan`) or `IOSurface` (`iOS`). When CPU-transposing into uncached DMA-BUF (`WC` memory), **read strided from cached source and write sequentially (`64B`-coalesced) to the DMA buffer** — strided writes to uncached DMA memory suffer a `10×` bus penalty!
   - **Initialize Unused NPU KV Slots to `kv_cache_init_value = round(-zero_point)` (`LiteRT-LM`)**: Asymmetric `uint8`/`int8` NPU KV caches represent `0.0f` as non-zero `zero_point` (e.g. `128`), **NOT `memset(0)`**! `memset(0)` injects giant fake keys `-scale * zp` into padded slots; also clamp SWA mask indexing by `min(ring_size, step + num_valid_tokens)` during multi-token MTP verify.
4. **Enforce Background GPU Priority (`CL_QUEUE_PRIORITY_LOW_KHR`) & Gate 3 Tier Check**:
   - Create mobile UI-coexisting OpenCL/Vulkan prefill queues with `CL_QUEUE_PRIORITY_LOW_KHR` (`<= 128`-token slices) and verify accuracy with `dual_accuracy_gate.py --tier quantized`.

### Reference Safe COW Metadata vs Read-Only Weight `MADV_DONTNEED` Split

```cpp
// Page-align boundary between mutable COW-patched FlatBuffer metadata and read-only weights!
void release_repacked_weight_pages_safely(uint8_t* map_base, size_t metadata_end, size_t file_len) {
  const size_t page_sz = static_cast<size_t>(sysconf(_SC_PAGESIZE));
  // Round UP past every dirty MAP_PRIVATE COW page touched by prime-shape patching (4099 -> 128)!
  const size_t safe_ro_start = ((metadata_end + page_sz - 1) / page_sz) * page_sz;
  if (safe_ro_start < file_len) {
    madvise(map_base + safe_ro_start, file_len - safe_ro_start, MADV_DONTNEED);
  }
}
```

## Cross-Engine Evidence

| Runtime | Commit / PR | Mechanism | Measured Result |
| :--- | :--- | :--- | :--- |
| `LiteRT-LM` | `258f40e6`, `2326a617`, `496725ce`, `df33afed` | Role-keyed NPU cache, single-delegate drop, cautious-greedy buckets, COW fix | **30× cold-start (`69s -> 2.3s`)**, **-3.0 GB RAM**, **4× cold TTFA** |
| `LiteRT-LM` | `c30ab949`, `d2dfe3aa`, OpenVINO `NPUW` | `(len,sha256)` dedup + post-encode ViT evict + shared `NPUW_WEIGHTS_BANK` | Fits VLM+Audio+LLM in `8–12 GB` phone/laptop RAM |
| `ExecuTorch` | `#19866`, QNN HTP Lookahead | QNN `8da4w` SpinQuant + multi-graph shared weights + Lookahead | **50+ tok/s** Llama-3-8B prefill/decode on Snapdragon 8 Elite |

## Anti-Patterns & Reverted Traps

- **Calling `MADV_DONTNEED` across an entire `MAP_PRIVATE` model file after in-memory shape patching (`LiteRT-LM df33afed`)**: Silently reverts patched shapes back to on-disk prime numbers (`4099`), crashing NPU execution randomly under memory pressure!
- **Keying NPU compile cache only on `model_path` (`LiteRT-LM 258f40e6`)**: Multimodal models overwrite the LLM's cached NPU binary with the Vision or Audio encoder binary on every boot!
- **Retaining CPU TFLite/ExecuTorch fallback arenas on `100%`-delegated NPU subgraphs (`LiteRT-LM 2326a617`)**: Wastes `2–3.5 GB` of pinned/mapped RAM and triggers Android `LMKd` kills.

## Verification Contract

1. Cold-boot twice in a row: verify Run 1 populates all role-keyed NPU cache entries (`vision`, `audio`, `prefill`, `decode`) and Run 2 reaches first token in **`< 3.0 s`** with `0` NPU recompilations:
   ```bash
   # Android QNN / NeuroPilot cold-vs-warm cache & RSS verification
   adb shell "rm -rf /data/local/tmp/npu_cache/* && /data/local/tmp/litert_lm_bench --cache_dir=/data/local/tmp/npu_cache"
   adb shell "/data/local/tmp/litert_lm_bench --cache_dir=/data/local/tmp/npu_cache" # Assert init_ms < 3000
   adb shell "cat /proc/\$(pidof litert_lm_bench)/status | grep -E 'VmHWM|VmRSS'"
   ```
2. Force Linux/Android memory reclaim (`echo 3 > /proc/sys/vm/drop_caches` or `process_madvise`) after prime-shape specialization and assert patched tensor shapes remain intact (zero `4099`/`1031` prime-sentinel reversions).
3. Inspect `dmabuf` / `RSS` counters during NPU prefill $\to$ GPU decode handoff to confirm **zero host-staging copies** and `PeakRSS <= 1.05 * delegated_weights`:
   ```cpp
   // OpenVINO Intel Core Ultra NPU: share weights across Prefill & KV-Entry graphs
   ov::AnyMap npu_config = {
       {"NPU_USE_NPUW", "YES"},
       {"NPUW_WEIGHTS_BANK", "shared_llm_bank"},
       {"CACHE_DIR", cache_dir_path}
   };
   ```
4. Pass Gate 3 (`dual_accuracy_gate.py --tier quantized`) in [five-gate-verification-and-negative-results](../../../skills/common/five-gate-verification-and-negative-results/SKILL.md).
