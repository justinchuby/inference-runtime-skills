---
name: liveness-safe-graph-fusion-and-arenas
description: Prevent 2-3x cold-start RSS spikes and silent view-aliasing corruption via 1.02x-RSS stream-repack-evict loading, compile-time view erasure, alloc_dep liveness edges, 4-quadrant UMA rules, and two-phase structural/runtime graph fusion.
surprise_score: 8.5
surprise_tier: 4
effectiveness_score: 8.4
effectiveness_tier: 4
---

# Liveness-Safe Graph Fusion, Zero-Malloc Arenas & 4-Quadrant UMA

## When to Use

Load this skill whenever designing or debugging graph compilers, memory planners, model loaders, view/slice/concat fusion, or unified-memory allocators:

- **Cold-start loading spikes Peak RSS to `2.1×–3.0×` model weight size**, triggering Linux OOM / Android LMKd / macOS Jetsam kills.
- **Silent numerical corruption after fusing elementwise/norm/concat chains (`A -> view -> B -> C`)** because an in-place/reused arena buffer overwrites an earlier live input or ignores intermediate `use_count > 1`.
- **Sublayer boundary HBM round-trips (`Residual Add -> RMSNorm -> Scale -> Quant/FWHT` or `QK-Norm -> RoPE -> SetRows`)** or tiny multi-op Hyper-Connection (`HC`) / Sinkhorn chains (`32%` decode op time) starve math units.
- **Unbounded host RAM growth or reference-cycle leaks** in lazy DAG / cached KV graphs, or `ubatch`-dependent graph fusion invalidates CUDA Graphs and memory reservations.
- **Linux/Windows iGPU (`Strix Halo`, `Arc`, `Spark`) allocates `2×` model RAM** when `mmap` is enabled, or Jetson Orin/Thor suffers 10× page-fault stalls under `cudaMallocManaged`.

Deep-dive reference: [`references/fusion-liveness-and-uma-quadrants.md`](references/fusion-liveness-and-uma-quadrants.md), [`docs/cross-pollination/quantization-graph-fusion-and-collectives.md`](../../../docs/cross-pollination/quantization-graph-fusion-and-collectives.md), and [`docs/cross-pollination/attention-uma-and-register-diet.md`](../../../docs/cross-pollination/attention-uma-and-register-diet.md).

## Quantitative Crossovers & Equations

1. **Startup Peak-RSS Bound (`1.02×` Stream-Repack-Evict Law)**:
   $$\text{PeakRSS}_{\text{load}} \le M_{\text{weights}} + W_{\text{stream}} \quad (W_{\text{stream}} \in [4\text{ MiB}, 16\text{ MiB}] \implies \le 1.02 \cdot M_{\text{weights}})$$
   Achieved by streaming/repacking bounded windows directly into the final target arena while immediately evicting read-only source pages (`MADV_DONTNEED` / `VirtualUnlock` / `munmap`) and dropping CPU fallback weight refs on 100%-delegated graphs (**-3.0 GB RAM** in `LiteRT-LM 2326a617`, **-43% RSS** in `llama.cpp 5d883f22b`, **1.0× RSS** in `TRT-Edge cc7118bd`).

2. **The 4-Quadrant Unified Memory Architecture (UMA) Allocation Law**:
   Unified physical DRAM does **not** imply a single allocation strategy — hardware cache coherency and driver GTT mapping split UMA into 4 strict quadrants:
   - **Q1 — Coherent Apple Silicon (`Metal`)**: 16 KB-aligned `mmap` + `bytesNoCopy` for read-only weights; shard dynamic arenas/KV across **`<= 32` `MTLResidencySet`s** (`56.3×` `#4211`; **exclude `mmap` buffers** `#4883`) + **100 ms background renewal thread** (`Magnitude`, preventing macOS idle unwiring); pair with [tiered-nvme-uma-and-os-vm-streaming](../../../skills/platforms/host-os-storage-io/tiered-nvme-uma-and-os-vm-streaming/SKILL.md).
   - **Q2 — Non-Metal Linux/Windows iGPU & C2C (`AMD Strix Halo gfx1151`, `Intel Xe iGPU`, `DGX Spark GB10`)**: **Disable `mmap` for weights** (`llama.cpp #26081` — prevents `2×` OS page-cache + GTT duplication) and avoid snooped `hipHostMalloc` on weights (`#28604`); stream into device/async pools (`cudaMallocAsync` **7.9×** `#2725`).
   - **Q3 — Non-Coherent Embedded Tegra (`Jetson Orin SM87`, `Thor SM110`)**: **Never use `cudaMallocManaged`**; use L2-cached `cudaMalloc` + active-span `cudaHostRegister` repack (`TRT-Edge cc7118bd`) + `cuMemMap` elastic virtual KV.
   - **Q4 — Mobile NPU + CPU/GPU (`Android/iOS SoCs`)**: Zero-malloc 3-arena planner + `AHardwareBuffer`/`DMA-BUF` zero-copy sharing; **never call `MADV_DONTNEED` on `MAP_PRIVATE` COW-patched metadata pages** (`LiteRT-LM df33afed`).

3. **Cautious-Greedy Static Bucket Waste Bound (`LiteRT-LM 496725ce` × `TRT-Edge 471d34d6`)**:
   Sharing **1 weight table** across `{128, 256, 512, 1024}` KV-page-snapped prefill signatures + `decode_1` / `verify_K` keeps padding waste `< 8%` with **zero runtime `malloc`** and **4× faster cold TTFA**.

4. **4-Level `RMSNorm` & Sublayer Epilogue/Prologue Fusion Crossover**:
   Unfused `Residual Add -> RMSNorm -> Scale -> Companion Quant` moves `[M, H]` across HBM/LLC `6–8` times (`4.4–12 µs`/sublayer) and pushes dynamic activation-quant crossover to $M_{\text{act}}^* \approx 4\text{--}6$. Single-pass SRAM/register fusion writes residual `r = x + res` once and emits quantized/rotated activations directly:
   $$\Delta\text{Bytes}_{\text{norm+quant}} = (5\text{ to }7) M H \cdot \text{sizeof}(T_{\text{act}}) \implies M_{\text{act}}^* : 4\text{--}6 \longrightarrow \mathbf{1}.$$
   For SMEM multi-stream Hyper-Connection (`HC`) readout fusion (`TensorFold ee13555c`), CTA occupancy crossover occurs at **$M \ge 768$** (**-40%** kernel time at `M=3072`, whereas `M=256` regresses `+12.5%`).

## Step-by-Step Optimization Recipe

1. **Separate Graph Fusion into Two Phases + Inject `alloc_dep` Liveness Edges (`llama.cpp #27301, #29986, #34163` × `ExecuTorch #22651,#25695` × `mlx-core #4953`)**:
   - **Phase 1 (100% Batch-Size-Independent Structural Pass)**: Inspect *only* op topology, stride contiguity, dtypes, and `use_count == 1` — **never branch Phase-1 graph topology on runtime batch size `M`/`ubatch`** (`llama.cpp #29986`) so variable `ubatch` steps never re-reserve arenas or break CUDA Graphs! Strip identity reshape/permute chains (`ExecuTorch #25695`) and lower zero-copy `cat`/`slice`/`view` into **compile-time byte-offset constraints** (`-0.19 ms/tok`).
   - **Phase 2 (Compute-Time $M$-Gated Dispatch + `alloc_dep` Guard)**: Defer $M$-dependent kernel profitability (`try_fuse`, e.g., `M >= 768` SMEM HC readout `ee13555c` or `>= 90%` MMQ tile efficiency `#26972`) to runtime kernel selection. Require `use_count == 1` on every elided intermediate (`#34163`) and **explicitly insert `alloc_dep(early_input, fused_sink)`** (`#27301`) before `SharedObject` interval packing so live view/branch inputs never alias!
2. **Apply the 4-Level `RMSNorm` & Sublayer Epilogue/Prologue Fusion Ladder**:
   - **Level 1 (`Residual Add + RMSNorm + Scale`)**: Compute `r = x + res` once, write `r` for the residual stream, and normalize + scale in registers/SRAM (`llama.cpp #28024, #29393` **+4.2–4.8% E2E**; beware the CPU gap where `ggml-cpu` only fuses `F32` `RMS_NORM + MUL`, missing `ADD` and `BF16`, unlike `SGLang`/`vLLM` AVX-512 `add_rmsnorm`).
   - **Level 2 (`Add + RMSNorm + Companion Quant + FWHT-128`)**: Emit block-scaled `NVFP4`/`MXFP4`/`Q8_K+bsums` (and optional `FWHT-128` input rotation) in the same pass (`FlashInfer #2233` `add_rmsnorm_fp4quant` **1.74×** / `4.4 µs`, `TRT-Edge rmsnorm_quant`, `TensorFold 8eb95ea2` 8-warp FWHT+norm), dropping $M_{\text{act}}^*$ to **`1`**.
   - **Level 3 (`Per-Head QK-RMSNorm + MUL + RoPE + VIEW + SET_ROWS [+ FP8 KV Quant]`)**: Fuse head-wise Q/K normalization, rotary embedding, and paged KV-cache scatter/FP8 quant in 1 kernel (`llama.cpp #26767, #34163`; `FlashInfer #1924` **5.7×** / `0.031 ms`).
   - **Level 4 (`Sinkhorn / Hyper-Connection Norm-Mix Chains`)**: Collapse `24×` tiny `[4,4]` Sinkhorn/HC norm-mix ops per layer into 1 decode kernel (`llama.cpp #26578`, eliminating **`32%` of total decode op time** on Strix Halo) and gate wide SMEM HC readout fusion at **`M >= 768`** (`TensorFold ee13555c`, **-40%**).
3. **Partition Runtime Memory into Three Zero-Malloc Arenas (`ExecuTorch method.cpp`)**:
   - `arena_metadata` (static instruction tape & tensor headers), `arena_planned` (compile-time greedy-by-size activation intervals across SRAM/DRAM `mem_id` tiers), and `arena_temp` (per-op-reset scratch) $\implies$ **0 heap allocations during `execute()`**.
   - On multi-stream servers, interleave per-stream compute-buffer reservations rather than letting stream 0 claim the entire free pool (`llama.cpp`).
4. **Implement `1.02×`-Peak-RSS Windowed Weight Repacking & Submodel Dedup**:
   - Deduplicate identical tensors across ViT, Audio, Base LLM, and MTP/DFlash submodels via `(byte_len, sha256)` (`LiteRT-LM c30ab949`).
   - Stream checkpoints monotonically in `4–16 MiB` spans (`60bcb0a9`, `35b09b18`), repack on-the-fly into target-interleaved panels (`64-row` UMMA, `32-col` Vulkan `uvec4`, `KleidiAI RHS`), and immediately release source pages (`MADV_DONTNEED` on read-only weight regions only!).
5. **Prevent Lazy-DAG Cache Reference Cycles & Compilation Storms (`mlx-core #1869, #5061`)**:
   - Immediately `detach()` evaluated KV/recurrent state arrays from parent graph tapes (`MLX_BFS_MAX_WIDTH = 20`) so long multi-turn sessions never retain history graphs.
   - Key compiled graphs/plans on **buffer capacity (`next_power_of_2`)**, never per-token slice length (`106×` speedup `#5061`).

### Reference `alloc_dep` Fusion Guard & `1.02×`-RSS Repack Loop

```cpp
// Inject explicit liveness dependency when fusing B -> C while A remains live across another branch
void fuse_vertical_with_liveness_guard(Graph& g, Op* producer_b, Op* consumer_c) {
  Op* fused = g.replace_with_fused_kernel(producer_b, consumer_c);
  for (Tensor* live_in : fused->inputs()) {
    for (Op* other_reader : live_in->consumers()) {
      if (other_reader != fused && g.is_view_or_alias(other_reader)) {
        g.add_alloc_dep(/*must_stay_alive=*/live_in, /*until_after=*/fused); // Prevents aliasing!
      }
    }
  }
}

// 1.02x-Peak-RSS windowed weight repack (ONLY MADV_DONTNEED read-only weight regions, NEVER COW pages!)
void stream_repack_weights(const uint8_t* mmap_ro_weights, size_t total_bytes, DeviceArena& dst) {
  constexpr size_t kSpan = 8ULL << 20; // 8 MiB window
  for (size_t off = 0; off < total_bytes; off += kSpan) {
    const size_t n = std::min(kSpan, total_bytes - off);
    dst.repack_and_upload_span(mmap_ro_weights + off, n, off);
    madvise(const_cast<uint8_t*>(mmap_ro_weights + off), n, MADV_DONTNEED);
  }
}
```

## Cross-Engine Evidence

| Runtime | Commit / PR | Mechanism | Measured Result |
| :--- | :--- | :--- | :--- |
| `ExecuTorch` | `#21840`, `#22651`, `#25695` | Greedy-by-size 3-arena planner + post-planning `_cat_nop`/view erasure | **-50% Peak RSS**, **0 runtime mallocs**, **-0.19 ms/tok** |
| `llama.cpp` | `#27301`, `#28024`, `#29393`, `#26767`, `#34163`, `#26578` | `STRUCTURAL` + `alloc_dep`; fused `Add+RMSNorm+Scale`; `QK-Norm+RoPE+SetRows`; Sinkhorn `HC` | **+4.2–4.8% E2E** norm; **-32% decode op time** (`HC`); **-43% to -50% Peak RAM** |
| `FlashInfer` / `TensorFold` | `#2233`, `#1924`, `8eb95ea2`, `ee13555c` | `add_rmsnorm_fp4quant`, `RoPE+FP8`, 8-warp `FWHT+norm`, `M>=768` SMEM `HC` readout | **1.74×** (`4.4 µs` B200); **5.7×** (`0.031 ms` GB300); $M_{\text{act}}^* \to 1$; **-40%** `HC` |
| `TensorRT-Edge-LLM` | `cc7118bd`, `0ce6ce25`, `rmsnorm_quant` | Active-span `cudaHostRegister` repack + C++ safetensors builder + fused norm-quant | **1.0× weight RSS** (eliminates 2–3× spike & 2 GB ONNX limit) |
| `LiteRT-LM` | `258f40e6`, `2326a617`, `df33afed` | Role-keyed NPU binary cache + single-delegate drop + COW page guard | **30× cold-start (`69s -> 2.3s`)**; **-3.0 GB RAM** |
| `mlx-core` | `#4211`, `#4883`, `#5061` | `<=32`-shard `MTLResidencySet` + capacity-keyed compiled plans | **56.3×** at 300+ GB (`0.39 -> 21.96 tok/s`); **106×** SDPA replay |

## Anti-Patterns & Reverted Traps

- **Calling `madvise(MADV_DONTNEED)` on `MAP_PRIVATE` COW-patched FlatBuffers (`LiteRT-LM df33afed`)**: Linux/Android discards dirty private pages and **silently reverts patched tensor dimensions back to on-disk prime magic numbers (`4099/1031`)** on next fault! Isolate mutable metadata from read-only `MADV_DONTNEED` weight spans.
- **Enabling `mmap` blindly on Linux/Windows unified iGPUs (`llama.cpp #26081`)**: Duplicates weights in OS page cache + GPU GTT simultaneously, causing instant OOM on 32–128 GB APUs.
- **Adding `mmap` `bytesNoCopy` buffers to macOS `MTLResidencySet` (`mlx-core #4883`)**: Triggers kernel residency wiring contention and severe paging stalls.
- **Fusing intermediate ops with `use_count > 1` or branching Phase-1 topology on `ubatch` (`llama.cpp #34163, #29986`)**: Eliding an intermediate read by an external residual/skip consumer silently drops writes, while branching structural fusion on batch size triggers runtime arena re-reservations and breaks CUDA Graph replay.
- **Fusing sibling ops without cycle checking or `alloc_dep` (`llama.cpp #27301`, `mlx-core #4953`)**: Creates topological deadlocks or overwrites view-aliased inputs mid-kernel.

## Verification Contract

1. Measure Peak RSS (`getrusage` / `/proc/self/status VmHWM` / `PeakWorkingSetSize`) across cold `Load()` and assert `PeakRSS <= 1.05 * (weight_bytes + initial_arena_bytes)`.
2. Hook `malloc`/`free` (or allocator counters) around `100` steady-state decode/prefill steps across varying `ubatch` sizes (`1, 8, 64, 512`) and assert **zero heap allocations** and **zero structural arena re-reservations**.
3. Fuzz random diamond/view DAG topologies (`x -> slice_0, slice_1 -> norm -> add`, plus fan-out `use_count == 2` on `QK-Norm+RoPE+SetRows`) with memory-poisoning (`0xDEADBEEF`) and assert fused-op inventory parity (`test-fusion.cpp`).
