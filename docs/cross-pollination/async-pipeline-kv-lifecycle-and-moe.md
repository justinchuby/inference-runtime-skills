# Cross-Runtime Synthesis & Beyond-SOTA Blueprints: Zero-Bubble Generation Loops, Prefix/KV/Hybrid Caching & MoE Routing/Batching

> **Live Suite Update (14 Engines · 26 Skills · 6 Platform Tracks)**: Wave 3 and Wave 4 expand the 10-engine Phase 2 baseline below to **14 production engines** (`+ uzu, Basalt, Strata/RustingStrata, Magnitude`) and **26 canonical skills** (`1` Router + `14` Common + `11` Platform across `6` hardware tracks, adding `host-os-storage-io`, [`multi-agent-program-scheduling-and-tool-wait-kv`](../../skills/common/multi-agent-program-scheduling-and-tool-wait-kv/SKILL.md), and [`multi-model-residency-lora-and-sleep-wake`](../../skills/common/multi-model-residency-lora-and-sleep-wake/SKILL.md)). See [`wave3-14-runtime-synthesis.md`](wave3-14-runtime-synthesis.md), [`multi-agent-and-multi-model-serving.md`](multi-agent-and-multi-model-serving.md), and Section 5 below for the live implemented `skills/` paths.

**Focus Domain**: Host-Device Execution Pipelining, Pure/MLA/SWA/Recurrent KV & Prefix Caching, MoE Token-Sort/Tile/Overlap Physics, and Beyond-SOTA Cross-Pollination  
**Primary Lens**: `ml-explore/mlx-lm` + `ml-explore/mlx` cross-pollinated against `TensorRT-Edge-LLM`, `TensorFold`, `llama.cpp`, `LiteRT-LM`, `SGLang`, `vLLM`, `FlashInfer`, and `ExecuTorch`  
**Platform Categorization Taxonomy**:
- `[common]`: Hardware-agnostic / cross-platform runtime algorithms, scheduling contracts, state machines, mathematical identities, and memory lifecycle invariants.
- `[cuda-nvidia]`: NVIDIA Ampere/Ada/Hopper/Blackwell (`SM80`–`SM121`, `wgmma`/`tcgen05`, TMA, PDL, CUDA Graphs, `cuMemMap`, UVA, NVLS/GIN).
- `[apple-silicon-metal]`: Apple Silicon unified memory (`M1`–`M5`, Metal 3/4 NAX, lazy graph encoders, `MTLResidencySet`, ARM64 `WFE`, Thunderbolt 5 `jaccl` RDMA, ANE).
- `[amd-rocm-hip]`: AMD CDNA/RDNA/APU (`gfx906`, `gfx942` MI300, `gfx1100`–`gfx1201` RDNA3/4, `gfx1151` Strix Halo, Wave64/WMMA/MFMA, HIP streams/collectives, GTT unified memory).
- `[vulkan-intel-xpu-webgpu]`: Cross-vendor Vulkan `coopmat1`/`coopmat2`, Intel Arc/Xe2 SYCL/Level Zero/OpenVINO, and Browser WebGPU/Wasm32.
- `[mobile-npu-arm-cpu]`: Static-graph Mobile NPUs (Qualcomm QNN HTP/Hexagon, MediaTek NeuroPilot, Google EdgeTPU) and ARMv8/v9 CPUs (NEON, SVE, SME/SME2, KleidiAI).
- `[host-os-storage-io]`: 4-Quadrant OS UMA paging, geometric `O_DIRECT`/`io_uring`/`IOCP` NVMe streaming, macOS `100 ms` residency renewal, WDDM/RADV/WSL2 budget clamps, and APST keepalive.

---

## 0. Executive Cross-Runtime Summary Matrix

| Pillar | Runtime Champions | Core Mechanism | Verified Quantitative Impact | Scope Split |
| :--- | :--- | :--- | :--- | :--- |
| **1. Zero-Bubble Host-Device Overlap** | `mlx-lm` + `mlx-core`, `SGLang`, `vLLM MRV2`, `LiteRT-LM`, `TensorFold`, `llama.cpp` | Symbolic lazy 1-step-ahead `mx.async_eval` (`mlx-lm`); dual-stream GPU `FutureMap` + in-graph speculative metadata fixups (`SGLang`); diff-only persistent GPU block tables + zero-copy UVA bitmasks (`vLLM`); GPU-chained `Sampler::HandlesInput()` before 4B readback + ARM64 `WFE` / WebGPU `mapAsync` (`LiteRT-LM`); PDL + 128-dispatch Vulkan batching + 512-node chunked CUDA Graphs (`TensorFold`, `llama.cpp`) | **+10–30%** `SGLang` overlap; **+15–25%** iOS `WFE` (`LiteRT-LM`); **-4 ms/tok** WebGPU (`LiteRT-LM`); **+45–51%** GB10 CUDA Graph (`mlx-core`); **2.35x** Vulkan batch (`TensorFold`); **+6.8%** PDL (`TensorFold`); **56.3x** macOS 27 residency recovery (`mlx-core`) | `[common]` 1-step-ahead overlap & zero-sync invariants + `[cuda-nvidia]` / `[apple-silicon-metal]` / `[amd-rocm-hip]` / `[vulkan-intel-xpu-webgpu]` / `[mobile-npu-arm-cpu]` |
| **2. KV, MLA, SWA & Hybrid Prefix Reuse** | `mlx-lm`, `SGLang`, `vLLM`, `LiteRT-LM`, `llama.cpp`, `TensorRT-Edge-LLM`, `TensorFold`, `ExecuTorch` | Bidirectional `PromptTrie` superset trimming + MLA weight absorption (`mlx-lm`); 3-tier `HiRadixCache` + decode-side delta NIXL RDMA + speculative sidecar + `[N,HV,V,K]` GDN transpose (`SGLang`); `cuMemMap` virtual KV + `<think>` offload skip (`vLLM`); zero-latency async post-turn `<thought>` KV refill (`LiteRT-LM`); Walsh-Hadamard KV rotation + shared-SWA reclamation + `rs_replay` (`llama.cpp`); read-only GDN tree verify + 4x KV lease (`Edge-LLM`); dead-half recurrent elision + shared DSA indexer (`TensorFold`); 4-bit codebook `TQ4` KV (`ExecuTorch`) | **2.57x** MLA decode & **-71.3 GB** KV (`mlx-lm`); **6.4x** agentic tput (`Edge-LLM`); **-50%** TTFT (`SGLang`); **-50–80%** PCIe offload writes (`vLLM`); **-22%** recurrent cache (`TensorFold`); **-22.7%** 1M shared DSA (`TensorFold`); **64K ctx w/ <3% loss** (`ExecuTorch TQ4`) | `[common]` trimmability/checkpoint/reasoning laws + platform virtual memory, RDMA, and quantized FA kernels |
| **3. MoE Sort, Tile & Overlap Crossovers** | `mlx-lm` + `mlx-core`, `TensorRT-Edge-LLM`, `FlashInfer`/`vLLM`, `SGLang`, `TensorFold`, `llama.cpp` | Unsorted `gather_qmv` (`N < 64`) vs sorted adaptive `16/32`-row & `64`-col `gather_qmm` (`mlx`); `M <= 8/16` unpermuted vs `tn8..tn128` grouped TMA + SM120/121 `640`-row barrier/queue fused MoE + deterministic FP32 top-k sum (`Edge-LLM`); non-PoT `N72/N80` 1-wave tiles + persistent GIN/NVLS MegaMoE (`FlashInfer`/`vLLM`); per-`block_m` atomic Single-Batch Overlap (`SGLang #9660`); parallel Metal router/dedup + prompt reduce-scatter + CLOCK/forecast FSR (`TensorFold`); `MMQ-few` + quant-once broadcast + in-graph `ClassLRU` (`llama.cpp`) | **8.25–11.09x** NVFP4 MoE prefill (`mlx-core`); **2.3–3.8x** narrow `64`-col MoE (`mlx-core`); **-48%** 8xH200 MoE latency (`vLLM`); **+26.5–33.9%** TP prefill (`TensorFold`); **+84.8%** SSD MoE decode (`TensorFold`); **+8.0%** Metal spec MoE (`TensorFold`); **-61%** MoE input quant (`llama.cpp`) | `[common]` Zipfian regime switching & deterministic reduction + platform MMA tiles, RDMA/NVLS/TB5 fabrics, and SSD/CPU offload |

---

## 1. Zero-Bubble Host-Device Overlap Across Languages (Python, C++, Zig)

### 1.1 Anatomy of the Three Host-Device Seams (`[common]`)

Every autoregressive runtime—regardless of whether its control plane is written in Python, C++, or Zig—faces **three distinct host-device seams** per decode step:

```mermaid
flowchart LR
    subgraph StepT["Device Execution: Step t"]
        F0["Transformer Forward t"] --> S0["Device Sampler t<br/>(Argmax / TopK / Gumbel)"]
        S0 --> M0["In-Device State Mutator<br/>(token_t, pos+1, KV slots, spec fixup)"]
    end
    subgraph Host["Host Control Plane (Python / C++ / Zig)"]
        H1["Prepare Step t+1 Dispatch<br/>(Symbolic Array / FutureMap / Command Buffer)"]
        H0["Async Readback of Step t-1 / t<br/>(4-byte int32 token + top-k logprobs)"]
    end
    subgraph StepT1["Device Execution: Step t+1"]
        F1["Transformer Forward t+1"]
    end
    H1 -->|Enqueued BEFORE step t finishes| F1
    M0 -->|Device-to-Device Buffer / Event| F1
    S0 -.->|4B DMA + WFE / mapAsync / Event| H0
```

1. **Seam A — Output Readback Synchronization**: Blocking the host on step `t`'s full vocabulary logits (`[B, V]` = `0.5–1.0 MB` per sequence for `128K–256K` vocab) or even waiting synchronously on step `t`'s `4-byte` sampled token ID *before* enqueueing step `t+1`.
2. **Seam B — Data-Dependent Metadata & KV State Mutation**: Step `t+1` depends on outputs produced by step `t`: the sampled `token_id`, incremented `seq_lens` / RoPE `offset`, newly allocated KV block/slot mappings, recurrent state bank pointers, grammar bitmasks, and—most difficult of all—**variable accepted token counts (`1..K+1`) in speculative decoding**.
3. **Seam C — Per-Op Dispatch Overhead, Graph Invalidation & OS Wakeup Jitter**: Launching `500–3,000` tiny kernels individually, recompiling static graphs when KV slice lengths change, stalling in Python GC/GIL, or losing `0.3–4.0 ms` inside OS kernel thread sleep (`[MTLCommandBuffer waitUntilCompleted]`, browser `setTimeout`, Linux `SYNC_FD` futexes).

---

### 1.2 Head-to-Head Comparison Across Runtimes

| Dimension | `mlx-lm` (Python) + `mlx-core` (C++) | `SGLang` (Python + PyTorch/Triton) | `vLLM` GPU Model Runner V2 (Python/C++/Rust/Triton) | `LiteRT-LM` (C++ Mobile/Web/Desktop) | `llama.cpp` (C++) & `TensorFold` (Zig) & `Edge-LLM` (C++) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Step `t -> t+1` Token Relay** | **Symbolic Lazy `mx.array`**: Python passes unevaluated `y` (`shape=[1]` or `[B]`) directly into `_step(y)` for step `t+1`; `mx.async_eval(next_y)` queues GPU work before `y.item()` (`generate.py:471-489`, `b43194c`, `55bb947`) | **GPU `FutureMap` Negative Slots**: CPU schedules batch `N+1` with `-slot_idx` placeholders; `forward_stream` writes real `token_id`, `seq_lens`, RNG seeds; `schedule_stream` waits on CUDA event & gathers (`#1677`, `#11210`, `#54508`) | **GPU-Persistent Input/Output State**: Device-side Triton Gumbel/top-k/top-p sampler keeps token IDs & per-request seeds on GPU across overlapped batches (`#25266`, `#53183`) | **`Sampler::HandlesInput()` Subgraph**: GPU TopK/TopP writes 4B async readback *and* runs GPU input-handler writing `(token, pos+1, mask)` into step `t+1` buffers; host calls `inference_func()` *before* waiting (`faba3507`, `76feb808`) | **Device-Resident Multi-Token Buffers + PDL**: GPU argmax/top-k writes device buffers; native host builds command buffers in `5–30 us`; `PDL` overlaps kernel `i` epilogue with kernel `i+1` weight prologue (`TensorFold #3652`, `Edge-LLM e649dadc`, `llama.cpp #33682`) |
| **KV / Metadata Mutation Across Steps** | Eager Python `int` `cache.offset += 1` (or `mx.array` vector `offset` in `BatchKVCache`) + capacity-keyed `unslice_kv` SDPA (`mlx-core #5061`). **Seam remains** on variable-accept speculative rewind (`dfd2d3e`) | **In-Graph Triton Metadata Fixup Hooks**: Updates `seq_lens`, KV slot maps, FlashMLA block tables (`init_forward_metadata_in_graph`), and Mamba state indices *inside* CUDA Graphs (`#32219`, `#56601`, saves `~0.5 ms` sync!) | **Diff-Only Block Tables**: Flat CPU NumPy arrays emit *incremental diffs*; Triton mutates persistent GPU block tables & builds contiguous forward tables on device (`#25266`). Zero-copy UVA host bitmasks (`#71717`) | **Zero-Copy `Duplicate()` Ping-Pong / In-Place KV**: `O(1)` bank handle flip (`kPingPong`) or 1x buffer (`kGpuOptimizedInplace`) + GPU step/mask increment inside `HandlesInput()` (`3bc29519`, `ef5899d6`) | **Transposed `kv_rows` Bitmaps & `rs_replay`**: Static-shape KV index indirection (`llama.cpp #29510`), in-kernel recurrent step replay (`#31669`), fixed-grid MoE/tree kernels (`Edge-LLM e649dadc`) |
| **Submission & Graph Capture Engine** | Persistent Metal compute encoder (`20/40/50 ops` untracked hazard sets, `mlx-core #1509`) + width-20 BFS immediate `detach()` (`#1869`) + topology-keyed `100-op` `cudaGraphExecUpdate` (`#4745`, `#5027`) + `MAX_ACTIVE_TASKS=10` | Piecewise / full CUDA Graphs (`[Draft]->[Verify]->[Extend]`) + Apache TVM-FFI (`1–2 us` C ABI, `flashinfer #1641`) + `gc.disable()`/`gc.freeze()` (`#49263`, `#50982`) | Full + piecewise CUDA Graphs over `cuMemMap` virtual KV base addresses (`#56492`) + Rust `vllm-frontend-rs` HTTP/tokenizer (`#40848`) + C++ threadpool `fill_bitmask` (`#21862`) | 2-step ahead WebGPU command buffer prep (`b3c1a85366`), OpenCL `clFlush` ordering (`20ca83b31e`), cached static NPU binaries (`258f40e636`, `69 s -> 2.3 s`) | **512-node chunked CUDA Graphs** (`llama.cpp #30804`) + 2-call stability gate (`#19754`); **128-dispatch open Vulkan command buffers** (`TensorFold f176c9f52`, **2.35x**); zero-malloc `Method::execute()` (`ExecuTorch`) |
| **Completion Wait Mechanism** | C++ `StreamThread` condition variable + Metal `addCompletedHandler` decrementing `active_tasks_` | `cudaEventSynchronize` on previous batch's D2H copy stream while current batch runs on `forward_stream` | Overlapped D2H stream event for batch `N-1` while batch `N` executes | **ARM64 `LDAXR`/`WFE`/`CLREX`** (`39889f6f68`, **+15–25%**) on iOS Metal; **JS `GPUBuffer.mapAsync()`** microtask (`fd03d1c326`, **-4 ms/tok**) on WebGPU | **`50–200 us` userspace spin-poll** before OS `SYNC_FD`/socket sleep (`TensorFold #2971`, `llama.cpp #34027` **+54% tok/s**); pinned host `release`/`acquire` cachelines (`llama.cpp #22299`) |

---

### 1.3 What Eliminates the Final Host-Device Seam in Python vs Native Runtimes?

Comparing all seven ecosystems reveals a fundamental architectural asymmetry between **Python-hosted runtimes** (`mlx-lm`, `SGLang`, `vLLM`) and **native C++/Zig runtimes** (`LiteRT-LM`, `TensorFold`, `llama.cpp`, `TensorRT-Edge-LLM`, `ExecuTorch`):

1. **Why Python Runtimes Must Run Exactly One Full Step Ahead (`launches_before_result`)**:
   - Even with compiled kernels, a Python step incurs `150–600 us` of Python object dispatch, scheduler bookkeeping, tokenizer/detokenizer logic, and occasional GC/GIL jitter—comparable to an entire small-model decode forward pass (`0.8–2.5 ms`).
   - **Two distinct ways Python achieves zero-bubble 1-step-ahead execution**:
     - **Path 1 — Lazy Symbolic Graph Relay (`mlx-lm` + `mlx-core`)**: Because `mx.array` is a lazy DAG node backed by a C++ `ArrayDesc`, Python never needs a token's integer value to trace step `t+1`. `_step(y)` builds step `t+1`'s embedding gather, RoPE, KV slice update, and sampler symbolically against step `t`'s unevaluated output handle `y`. Calling `mx.async_eval(next_y, next_logprobs)` hands the entire step `t+1` subgraph to `mlx-core`'s C++ `Scheduler` *before* Python calls `y.item()` on step `t`. Thus `mlx-lm` gets `FutureMap` behavior "for free" on standard 1-token continuous batching without dual-stream negative index indirection.
     - **Path 2 — Eager Dual-Stream Placeholder Relay + Diff-Only GPU State (`SGLang` + `vLLM MRV2`)**: In eager PyTorch, kernels launch immediately upon Python call; Python cannot dereference a tensor value that hasn't been computed yet if scheduling tables live on CPU. `SGLang` bridges this with pre-allocated GPU `FutureMap` slots (`-slot_idx` resolved by a tiny gather kernel on `schedule_stream` after `forward_stream` signals a CUDA event), while `vLLM MRV2` eliminates `O(B * max_blocks)` H2D table rebuilds by keeping block tables persistent on GPU and uploading *only* flat NumPy diffs.
   - **Where the Final Python Seam Still Hides—and How SGLang Closed It**:
     - Both lazy (`mlx-lm`) and eager (`SGLang`/`vLLM`) Python loops hit a wall on **data-dependent control flow**—specifically **speculative decoding** (`1..K+1` variable accepted tokens) and **accidental host scalar reads** (`logprobs.item()`, `mlx-lm #1950` `3c5fda5`; `sglang #14096` `45cf575852`, `-30%` throughput).
     - In `mlx-lm`, `speculative_generate_step` (`dfd2d3e`) still synchronizes the GPU after target verification because `KVCache.offset` is a Python `int` that must be rewound by `num_draft - num_accepted` on the host.
     - `SGLang` (`#32219` `d9cf7b0a8b`, `#56601` `886c17fe24`) proved how to erase even *that* `~0.5 ms` Python/D2H seam: move `seq_lens += accept_len`, KV slot remapping, FlashMLA block-table updates, and Mamba/GDN state-index fixups into **in-graph GPU kernels** chained `[Draft Graph] -> [Verify Graph] -> [Fixup Kernel] -> [Next Draft/Extend Graph]`, reading back accepted token IDs asynchronously a step later!
     - Above `~2,000 tok/s` server rates, Python also hits non-GPU ceilings that must be excised from the interpreter: `gc.disable()` + `gc.freeze()` + breaking reference cycles (`sglang #49263, #50982`), C ABI `1–2 us` kernel bindings via `TVM-FFI` (`flashinfer #1641`, `5–10x` lower launch overhead than `pybind11`/`torch.ops`), GIL-free C++ threadpools (`vllm #21862` `fill_bitmask`), and Rust HTTP/tokenizer frontends (`vllm #40848`).

2. **Why Native C++/Zig Runtimes Face a Completely Different "Final Seam"**:
   - Native runtimes (`TensorFold` Zig arenas, `ExecuTorch` zero-malloc `Method::execute()`, `llama.cpp` static `ggml_cgraph`, `LiteRT-LM` C++ executors) prepare a step on the CPU in `5–30 us` with zero GC pauses.
   - Yet `LiteRT-LM` proved that even in pure C++, **synchronous 4-byte token readback before launching step `t+1` still creates a massive bubble**:
     1. **Command-Queue Empty Bubble**: Waiting for step `t` to finish before submitting step `t+1` leaves the mobile/desktop/browser GPU idle during driver validation and command-buffer submission (`LiteRT-LM` closed this with `Sampler::HandlesInput()`, `faba3507`).
     2. **OS Scheduler / Browser Timer Jitter**: Blocking on `[MTLCommandBuffer waitUntilCompleted]` puts the thread into XNU kernel sleep (`150–400 us` wakeup penalty on iPhone 15 Pro, costing **15–25% decode speed**, fixed by ARM64 userspace `LDAXR`/`WFE` in `39889f6f68`); polling via `emscripten_sleep(1)` triggers HTML5 nested `setTimeout` clamping (**>=4 ms/token**, fixed by `EM_ASYNC_JS` `GPUBuffer.mapAsync()` in `fd03d1c326`); sleeping immediately on Linux `SYNC_FD` / TCP control sockets loses `200–500 us` (`llama.cpp #34027` recovered **+54% Vulkan TP tok/s** and `TensorFold #2971` gained **+4.7%** via `50–200 us` spin-before-sleep).
     3. **Inter-Kernel Tail-Wave Seam Inside Step `t`**: Once host bubbles hit `0 us`, the remaining idle silicon is the **tail-wave drain between back-to-back GPU kernels** inside a single token step—eliminated by **CUDA Programmatic Dependent Launch (PDL)** (`TensorFold #3652` **+6.8%**, `FlashInfer #1086`, `Edge-LLM e649dadc`, `llama.cpp #33682`), **persistent Metal compute encoders** (`mlx-core #1509`), **128-dispatch open Vulkan command buffers** (`TensorFold f176c9f52` **2.35x**), and **resident-grid megakernels** (`Edge-LLM 5136119f`, `FlashInfer #6346`).

---

### 1.4 Common Laws vs Platform-Specific Execution Paths & Traps

#### `[common]` Hardware-Agnostic Laws & Traps
- **Law 1.1 — Enqueue Step `t+1` Before Reading Step `t`**: Whether via lazy symbolic handles (`mlx`), `FutureMap` negative slots (`SGLang`), or `Sampler::HandlesInput()` (`LiteRT-LM`), step `t+1`'s compute submission must precede host synchronization on step `t`.
- **Law 1.2 — Never Materialize Full-Vocab Logits on Host or Across Steps**: Sample on device (`@mx.compile` categorical/top-k/top-p `mlx-lm 143e389`, Triton Gumbel `vLLM #25266`, Metal/OpenCL/WebGPU TopK `LiteRT-LM`), transfer only `4-byte` `int32` token IDs + requested `top_k` logprobs, and immediately detach/release intermediate graph nodes (`MLX_BFS_MAX_WIDTH = 20`, `mlx-core #1869`).
- **Trap 1.1 — Hidden Scalar Readbacks Inside Streaming/Server Formatters**: A single `.item()`, `.tolist()`, or `.cpu()` on unrequested logprobs or stop-token checks collapses overlap (`mlx-lm #1950` `3c5fda5`; `sglang #14096` `45cf575852`, `-30%` throughput).
- **Trap 1.2 — Overlapping Two Prefill (`EXTEND`) Batches**: Prefill is already compute-saturated; pipelining step `N+1` prefill ahead of step `N` prefill delays batch `N` output emission without adding GPU utilization, inflating TTFT (`sglang #11856` `8f01a12d43` — drain `last_batch` when back-to-back batches are both prefill).
- **Trap 1.3 — Static Graph / `@mx.compile` Shape & Scalar Recompilation Storms**: Passing Python `bool`/`int` flags that toggle per step, growing KV slice shapes instead of capacity-padded buffers + mask/offset, or recompiling inside per-request closures (`mlx-lm 143e389`) triggers multi-millisecond compilation storms (`mlx-core #5061`: `unslice_kv` capacity keying sped up cuDNN SDPA **106x, `39.4 -> 0.37 ms`**).

#### Platform-Specific Paths & Traps
- **`[cuda-nvidia]`**:
  - *Chunked & Piecewise CUDA Graphs*: Capture decode/speculative steps into CUDA Graphs (`vLLM #56492`, `SGLang #32219`), use a single dummy root node for wide parallel forks on Blackwell `SM121` (`mlx-core #4745`, **+45–51% prompt TPS** on GB10, `100 ops/graph` `#5027` **+27% decode TPS**), chunk giant `3,000+`-node MoE graphs into **512-node sub-graphs** so host graph launch overlaps GPU chunk 0 (`llama.cpp #30804`), and require **2 consecutive identical-topology steps** before capture (`llama.cpp #19754`).
  - *Programmatic Dependent Launch (PDL) + Two Mandatory Safety Gates*: Overlap producer epilogue with consumer weight loads (`TensorFold #3652`, `FlashInfer #1086`). **Trap A**: Marking PDL-synchronized activation pointers `const __restrict__` lets `ptxas` emit `ld.global.nc`, which hardware hoists *above* `griddepcontrol.wait` and silently reads stale activations (`TensorFold` enforces an offline SASS `check-pdl-loads` CI check!). **Trap B**: On `SM100` Blackwell, omitting `-DCUTLASS_ENABLE_GDC_FOR_SM100=1` compiles `cutlass::arch::wait_on_dependent_grids()` to a silent no-op (`FlashInfer #2716, #2780`).
  - *Zero-Copy UVA Host Bitmasks*: Allocate structured-output bitmasks in pinned UVA memory (`cudaHostAllocMapped`) and read each `int32` word once inside the GPU logit-mask kernel (`vLLM #71717`, saves `80–300 us/step` + 100% bitmask VRAM).
  - *Cross-Stream UAF*: Any tensor read on `forward_stream` and freed on `schedule_stream` *must* call `tensor.record_stream(forward_stream)` (`sglang #34076`).
- **`[apple-silicon-metal]`**:
  - *Persistent Untracked `MTLComputeCommandEncoder`*: Keep a single compute encoder open across `20–50` kernels (`40–50 MB` working set), disable driver hazard tracking (`MTLResourceHazardTrackingModeUntracked`), track read/write buffer sets in C++, and emit lightweight `memoryBarrierWithScope:MTLBarrierScopeBuffers` only on true hazards (`mlx-core #1509`), capping in-flight command buffers at `MAX_ACTIVE_TASKS = 10`.
  - *Sharded `MTLResidencySet`s on macOS 27 / Tahoe*: Putting all buffers into one monolithic `MTLResidencySet` triggers all-or-nothing kernel eviction under memory pressure (**56.3x collapse `21.96 -> 0.39 tok/s`**, `mlx-core #4211` `09ebe730b`). Partition allocations across **`<= 32` residency sets (`<= 5%` working set each)** and call `mx.synchronize(stream)` before lowering `mx.set_wired_limit` (`mlx-lm #1815` `c316a43`).
  - *ARM64 Userspace `LDAXR`/`WFE`/`CLREX` Completion Wait*: Replace `[MTLCommandBuffer waitUntilCompleted]` with `addCompletedHandler` atomic release-store + `SEV` paired with ARM64 exclusive load + `WFE` (`LiteRT-LM 39889f6f68`, **+15–25% decode tok/s**).
- **`[amd-rocm-hip]`**:
  - *Bidirectional Stream Fence on Shared Pool Tables*: ROCm's aggressive async queue scheduling exposed a classic WAR hazard (`sglang #27967` `949326d922`) where `schedule_stream` overwrote `req_to_token_pool` entries still read by `forward_stream` attention—enforce `schedule_stream.wait_event(last_forward_done_event)` before mutating shared slot tables.
  - *HIP Stream Cancellation & Host-Staged Collective Isolation*: Drain in-flight HIP streams cleanly before cancellation (`TensorFold 76aafcf2 -> 5429554e` on `gfx1151` Strix Halo) and isolate host-staged collectives onto a dedicated proxy HIP stream so staging waits never serialize compute.
  - *Skip Sub-4% Glue Fusions Behind Deep Async Queues*: Unlike synchronous mobile queues, HIP's hardware queue hides tiny norm/RoPE kernel launch latency; fusing `<4%` glue ops yielded `<2%` server gain (`TensorFold #1603` `450d5d818`).
- **`[vulkan-intel-xpu-webgpu]`**:
  - *Vulkan Open Command-Buffer Batching*: Record `N = 128` compute dispatches + explicit `VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT` barriers per `vkQueueSubmit`, with a mandatory `sync()` flush before any host read/write (`TensorFold f176c9f52`, **2.35x speedup `8.0 -> 3.4 s`**).
  - *Vulkan `SYNC_FD` Spin-Before-Sleep*: Spin-poll `200 us` in userspace before falling back to OS `SYNC_FD` sleep across multi-GPU Vulkan queues (`llama.cpp #34027`, **+54% TP tok/s**).
  - *WebGPU Direct `GPUBuffer.mapAsync()` + Conditional Command Pre-Submission*: Never use `emscripten_sleep(1)` in Wasm (`>=4 ms` browser clamp); await `mapAsync()` directly via `EM_ASYNC_JS` (`LiteRT-LM fd03d1c326`) and prepare `2` command buffers ahead for single-model decode (`b3c1a85366`), dropping to `0` when interleaving multiple GPU models (`f8c643809a`).
- **`[mobile-npu-arm-cpu]`**:
  - *Static-Graph NPU Subgraph Disaggregation + Zero-Copy `Duplicate()` Wiring*: Keep static INT4/INT8 GEMM blocks on NPU (Qualcomm QNN HTP, MediaTek NeuroPilot, EdgeTPU, Apple ANE `CoreML`), disaggregate dynamic PLE gather, RoPE slice, causal mask, ring-buffer KV scatter, and TopK/TopP into zero-copy `Duplicate()` DMA-BUF/AHardwareBuffer subgraphs (`LiteRT-LM`), persist compiled NPU context binaries on disk (`258f40e636`, **`69 s -> 2.3 s`, 30x faster**), and cap QNN HTP deserialization file-read arenas to `16 MB` (`60bcb0a9f3`).

---

## 2. KV Cache & Prefix Reuse Across Pure Attention, MLA, SWA & Hybrid Models

### 2.1 Structural Taxonomy of State Reusability & Trimmability (`[common]`)

The central lesson across all 7 runtimes is that **"KV cache" is no longer a homogeneous tensor**. Modern frontier models (`Qwen3.5/4`, `DeepSeek-V3/R2`, `Gemma-3/4`, `Nemotron-3`, `GLM-5`, `LFM2`) interleave up to **five distinct state classes** inside a single model, each obeying fundamentally different algebraic laws under prefix reuse, eviction, and speculative rollback:

| State Class | Representative Layers | Memory Scaling | Backward Trimmable `O(1)`? | Prefix Branching / Rollback Rule (`[common]`) |
| :--- | :--- | :--- | :--- | :--- |
| **1. Full Global Attention KV** | Standard GQA / MHA | `O(T * H_kv * D)` | **Yes** (`offset -= delta`) | Position-additive; longer cached supersets can be sliced backward in `O(1)` (`mlx-lm #625`); position-masked unused slots never need zeroing on reset (`LiteRT-LM 987620d48a`) *unless* recycled from non-attention FP32 bit patterns (`vLLM #35219` NaN trap!). |
| **2. Compressed Latent KV (MLA)** | `DeepSeek-V2/V3/R1`, `GLM-5` | `O(T * (512 + 64))` (**28.4x smaller**) | **Yes** (`offset -= delta`) | Cache compressed `c_KV` (`512`) + shared `k_pe` (`64`) (`mlx-lm #839`, `FlashInfer #551`); absorb `W_UK` into `Q` and `W_UV` into `O` for decode/short-query (`L=1`), uncompress only for dense prefill (`L > 1`). |
| **3. Sliding-Window Attention (SWA)** | `Gemma-3/4`, `Mistral`, `GPT-OSS` | `O(W * H_kv * D)` bounded ring | **No** once `T > W` (overwrites `t - W`) | Allocate `W + slack` physical slots, never `max_seq_len` (`mlx-lm RotatingKVCache`, `Edge-LLM boundedSwaKVPageManager` **>70% KV saved**, `llama.cpp kv_swa`). Snapshot active `W` ring slots before speculative trees (`LiteRT-LM 920b8452`). Reclaim shared-prefix SWA cells once *all* sharing sequences pass `n_swa` (`llama.cpp #32309`). |
| **4. Recurrent / Linear / Conv State** | `GatedDeltaNet` (`Qwen3.5`), `Mamba2`, `KDA`, `ShortConv` | `O(1)` fixed state (`d_conv` + `[H, V, K]`) | **Never** (in-place destructive update) | Cannot slice backward! Must either (a) clone immutable turn/prefix checkpoints (`mlx-lm #900`, `SGLang ChainAllocator #14792` + CoW `#24954`, `llama.cpp #26004`), or (b) keep 1 base state + replay accepted/tree steps read-only (`llama.cpp rs_replay #31669`, `Edge-LLM gdnTreeChunkKernels.cu bb8a1d18`). |
| **5. Ephemeral Reasoning Spans** | `<think>...</think>`, `<thought>...</thought>` | `O(T_think)` during turn `T`, **0** on turn `T+1` | **Stripped on Turn `T+1`!** | Chat templates delete `<think>...</think>` from turn `T+1` history, shifting RoPE positions of the visible assistant reply! Naive prefix caches suffer 0% hit rate after `<think>` (`mlx-lm #911`, `vLLM #43797`, `LiteRT-LM c3724b0d9e`). |

---

### 2.2 Cross-Runtime Mechanism Matrix

#### A. Prefix Trees, Disaggregated Delta RDMA & Reasoning `<think>` Lifecycle
1. **Bidirectional `PromptTrie` + Role-Tiered Hybrid Checkpointing (`mlx-lm` `cache.py:1625-1745`, `34cbb8b` #625, `52cb386` #900)**:
   - Unlike forward-only radix caches, `mlx-lm`'s `LRUPromptCache` searches both **shorter prefixes** (`find_nearest_cache`) and **longer supersets** (`extract_shorter_cache`). If a cached `4,000`-token conversation starts with a new `2,500`-token branched request and `model_cache.is_trimmable()` is true, `mlx-lm` deep-copies references and slices backward to `2,500` in `O(1)`.
   - On insert, `pop_prefixes` evicts dominated shorter prefixes *only* when trimmable; for non-trimmable hybrid `CacheList(ArraysCache, KVCache)` models (`Qwen3.5`, `Nemotron-H`, `Jamba`), it retains intermediate checkpoints at priority-tiered boundaries (`system > user > assistant`).
2. **Three Complementary Solutions to the `<think>` / `<thought>` Prefix-Invalidation Problem**:
   - **Level 1 — Pre-`<think>` Boundary Snapshot (`mlx-lm` `2105aaf` #911)**: Snapshots the cache immediately before `think_start_id`. On turn `T+1`, the user prompt up to `<think>` hits 100%, and only the stripped visible assistant response (`~200–800` tokens) + new user turn must be prefilled.
   - **Level 2 — Decode-Block Offload Suppression (`vLLM` `#43797` `d63108fb18`)**: Recognizes that offloading decode KV blocks generated *during/after* `<think>` to L2 host DRAM / L3 storage has a **0% future hit rate** (because `<think>` removal shifts all subsequent RoPE positions) while wasting **50–80% of PCIe write bandwidth** and evicting reusable system/user prefixes! `SingleTurnOffloadingHandler` suppresses decode KV offload for reasoning models (`DeepSeek-R1`, `Qwen3`, `GPT-OSS`).
   - **Level 3 — Zero-Perceived-Latency Async Post-Turn KV Compaction (`LiteRT-LM` `c3724b0d9e`, `ff537252f4`)**: The true SOTA synthesis! At end of decode:
     1. Immediately fire the user/UI `OnComplete` callback (**`0 ms` user-facing latency**).
     2. On a background executor task, restore the pre-`<thought>` checkpoint (`ff537252f4`: `O(1)` global KV rewind + lightweight snapshot of only SWA ring + recurrent states) and **re-prefill the stripped visible assistant reply with exact post-strip RoPE positions**.
     3. When the user finishes typing turn `T+1`, **both the prior user prompt AND the assistant's visible reply are already 100% warm in the KV cache!**
3. **3-Tier `HiRadixCache` + Decode-Side Delta NIXL RDMA + Speculative Sidecars (`SGLang`)**:
   - `HiRadixCache` (`#2693`, `#7211`, `#10127`, `#13453`, `#18113`) spans L1 GPU VRAM -> L2 NUMA-pinned host RAM -> L3 distributed storage (`Mooncake`, `HF3FS`, `NIXL`, NVMe) via a zero-thread `cudaEvent` + TVM-FFI direct-pointer DMA controller (**~50% 4K-prefix TTFT reduction**), with `SessionAwareCache` (`#19171`) fast-pathing append-only multi-turn chats.
   - **Decode-Side RadixCache + Delta RDMA (`#19746` `5b7ce417d0`)**: In disaggregated Prefill/Decode clusters, decode nodes maintain their own local `RadixCache`, report already-resident prefix hashes in the bootstrap handshake, and receive **only the uncached delta KV suffix** layer-by-layer over NIXL RDMA!
   - **Speculative Sidecar Co-Restore (`#30393`)**: Host-evicted target KV caches co-offload and co-restore draft-model KV / EAGLE hidden states / DSA indexer caches (`HiSparse` `#20343` also offloads cold non-selected DSA pages to DRAM) so L2 cache hits never suffer speculative acceptance collapse.
   - **Multimodal & LoRA Hash Hygiene (`TensorRT-Edge-LLM` `blockHash.cpp`)**: Prefix block hashes *must* chain `(parent_hash, token_ids, media_content_hashes, mRoPE_positions, lora_weights_name)` so identical `<image>` placeholder token IDs from distinct images never collide!

#### B. Hybrid Arena Allocation, Recurrent Speculation & Layout Coalescing
1. **Virtual-Memory & Unified Byte Arenas vs Fragmentation**:
   - `vLLM` `#56492` (`860da3dafd`) reserves virtual address space via **`cuMemAddressReserve`** *before* CUDA Graph capture (giving static graph kernels immutable base pointers), measures exact post-capture workspace free memory, and maps physical pages on demand via **`cuMemMap`**.
   - `vLLM` `#37853` (`CanonicalKVCaches`) and `SGLang` `#14792` (`ChainAllocator`) unify Full Attention, SWA, MLA, and Mamba/GDN states inside a **single byte-addressed / LCM-paged arena**. Crucially, `SGLang` `#14792` bans `cudaEventQuery` inside the allocator—using purely logical refcounts so all Tensor-Parallel ranks make bit-identical allocation choices without AllReduce coordination!
   - **Lethal Cross-Pool Bug (`vLLM` `#35219` `4ff8c3c8f9`)**: Recycling an `FP32` Mamba state block into an `FP8`/`FP16` Attention KV block leaves bit patterns (`0x7F800001..`, subnormals/high exponents) that decode as `NaN` in `FP8`/`FP16`. Standard attention masking computes `0.0 * V_pad = NaN`, poisoning the entire sequence! **Rule**: Position-masked attention KV resets need zeroing *only* when pages cross dtype/state-class boundaries (`_zero_kv_blocks_kernel`), whereas pure single-dtype attention resets must *skip* zeroing to avoid COW page faults (`LiteRT-LM 987620d48a`).
2. **Zero-Clone Recurrent Speculative Verification & Dead-Half Snapshot Elision**:
   - Naive speculative tree verification on `Qwen3.5` (`GatedDeltaNet`) or `Nemotron-3` (`Mamba2`) clones a `100–300 MB` recurrent state per candidate branch.
   - **`TensorRT-Edge-LLM` Read-Only Chunk-Tree Verify (`bb8a1d18`, `gdnTreeChunkKernels.cu`)**: Reformulates GDN recurrence over a 64-node speculative tree in **masked chunk-attention form** reading committed state `h0` strictly *read-only*, then replays only the `<= 8` winning tokens along the accepted path to advance `h0` in place! Combined with **`4x` KV lease headroom** (`32768` vs `8192`) + a `160 MB` turn-prefix recurrent snapshot, this delivered **6.4x higher MLPerf Thor agentic throughput**.
   - **`llama.cpp` Pending-Input Ring Replay (`rs_replay`, `#31669` `d35dc4d9e`)**: Stores 1 committed recurrent state + a tiny `n_pend`-step ring of `(k, v, gate, beta)` vectors, replaying accepted steps inside the static verify kernel before evaluating draft tokens ephemerally (**`0` clone buffers, static CUDA graph topology**).
   - **`TensorFold` Ping-Pong Dead-Half Snapshot Elision (`d3e06e76`)**: Double-buffered recurrent states allocate `[2, state_dim]`, where only bank `cur` is live at turn end and bank `1 - cur` is overwritten next step. Snapshotting only the live half saved **`68 MiB/rank/turn` (`-22%` recurrent prefix cache footprint)** with 0-bit output identity.
   - **`SGLang` GDN State `[N, HV, V, K]` Inner-`K` Transpose (`#20283` `649d6f2bc8`)**: Storing GDN state as `[N, HV, K=256, V=8]` limited inner-contiguous loads to `8` BF16 elements (`16 bytes`); transposing to `[N, HV, V, K=256]` yielded **`512-byte` coalesced cache-line transactions (`16–32x` wider loads)**.

#### C. Extreme KV Compression Without Perplexity Collapse
1. **Online Walsh-Hadamard KV Rotation + Scratch-Aliased Integer Dot FA (`llama.cpp` `#21038` `744c0c731`, `#22631`, `#31073`)**:
   - Post-RoPE `K` channels suffer extreme kurtosis outliers that wreck `INT4`/`FP4`/`FP8` KV quantization. Because the normalized Walsh-Hadamard transform `H` is orthogonal (`H = H^T`, `H * H^T = I`), applying a fast butterfly `O(D log D)` FWHT to both `Q` and `K` after RoPE preserves exact inner products: `(Q * H) * (K * H)^T = Q * K^T`! Applying `64x64` block-diagonal `H` to `V` and inverse `H` after softmax aggregation similarly crushes `V` outliers (`Q4_0` KV goes from broken to near-lossless). On CUDA (`fattn-vec.cuh`), `Q` is quantized on the fly to `q8_1` in shared memory aliased with output scratch (`0` extra occupancy loss) to run integer `dp4a` directly against `Q4_0`/`Q8_0` K-cache without FP16 dequantization!
2. **TurboQuant `TQ4` 4-Bit Vector Codebook + L2-Norm KV (`ExecuTorch` `#19866` `5395f2084e`)**:
   - Compresses global full-attention KV layers (keeping small bounded SWA layers in `BF16`) into **4-bit vector codebook indices + per-vector `FP16`/`BF16` L2 norm** via 3 lightweight kernels (`tq4_compress`, `tq_norm`, `tq_dequant`). Enabled **Gemma-4 31B at 64K context on a 64 GB MacBook Pro** (`30.5 GB` weights + compressed KV) at **`16.9 vs 17.4 tok/s` (`<2.9%` overhead)**!
3. **Deferred Quantization Window & RoPE-Fused FP8 KV (`mlx-lm 60358be`, `Edge-LLM e649dadc`)**:
   - `mlx-lm`'s `QuantizedKVCache` keeps short contexts (`< quantized_kv_start`, e.g., `5,000` tokens) in native `BF16`/`FP16` so short chats pay zero quant/dequant overhead, converting on the fly once context crosses the threshold (`mlx-core` head-dim quantized SDPA `#1564, #4673`). `TensorRT-Edge-LLM` fuses `Q/K -> FP8` scaling directly into the RoPE kernel (`e649dadc`, **+9–17% prefill, -50% KV**).
4. **Cross-Stream Shared Sparse/DSA Index Scoring (`TensorFold` `1ed0204b8a`)**:
   - On `GLM-5` / DeepSeek Sparse Attention (`DSA`) with 8 concurrent decode streams sharing a `1M`-token cached prefix, each stream was redundantly running `glm_index_scores` over the shared prefix. Executing prefix index scoring **once per round** and broadcasting across streams cut **8-stream step latency at 1M context by `-22.7%` (`799 -> 618 ms`)**!

---

### 2.3 Common Laws vs Platform-Specific Memory & Caching Paths

- **`[common]`**:
  - Separate cache management by algebraic class (`trimmable global/MLA` vs `bounded SWA ring` vs `non-trimmable recurrent/conv`).
  - Never offload post-`<think>` decode KV blocks (`vLLM #43797`), and asynchronously compact stripped visible responses onto pre-`<think>` checkpoints after turn completion (`LiteRT-LM c3724b0d9e` + `mlx-lm #911`).
  - Co-evict and co-restore speculative sidecar state (draft KV, EAGLE hidden state, DSA indexers) alongside target KV (`SGLang #30393`).
  - Include multimodal content hashes, mRoPE coordinates, and LoRA adapter IDs in prefix block hashes (`Edge-LLM blockHash.cpp`).
  - Transpose recurrent GDN states so the contraction dimension `K` (`128/256`) is inner-contiguous (`[N, HV, V, K]`, `SGLang #20283`), elide dead ping-pong banks in checkpoints (`TensorFold d3e06e76`), and verify speculative trees via read-only chunk/ring replay (`Edge-LLM bb8a1d18`, `llama.cpp #31669`).
  - Apply online Walsh-Hadamard rotation (`Q*H`, `K*H`, block `V*H`) before sub-8-bit KV quantization (`llama.cpp #21038`) and accumulate unnormalized online-softmax `V` in `FP32` even when inputs are `FP16`, clamping all-`-inf` masked blocks to `-FLT_MAX` so `(-inf) - (-inf)` never produces `NaN` (`llama.cpp #29810, #32172`).
- **`[cuda-nvidia]`**:
  - Bind virtual KV base addresses via `cuMemAddressReserve` before CUDA Graph capture and grow/shrink physical backing via `cuMemMap` (`vLLM #56492`).
  - Zero recycled pages when crossing `FP32` recurrent -> `FP8/FP16` attention pools (`vLLM #35219`).
  - Use SM90 2-CTA DSMEM cluster ping-pong warpgroups for MLA decode (`FlashInfer #804, #952`, **2,821 GB/s = 84% H100 peak**) and decode-side RadixCache delta NIXL RDMA (`SGLang #19746`).
- **`[apple-silicon-metal]`**:
  - Combine `mlx-lm` MLA weight absorption (`#839`, **2.57x decode**) + `ExecuTorch` Metal `TQ4` 4-bit codebook KV (`#19866`) + Metal 4 NAX FlashAttention (`mlx-core #3254`, `llama.cpp #16634`) + `bytesNoCopy` zero-copy `mmap`.
- **`[amd-rocm-hip]`**:
  - Fuse 2–4 speculative verify query rows into a **single shared KV walk** (`TensorFold #4673` on `gfx1151`/`gfx1201`) while preserving a separate high-occupancy 1-row kernel for non-drafted decode.
  - **Disable `mmap` by default on Linux/Windows unified-memory AMD APUs (`IGPU`)** (`llama.cpp #26081` `78d8bf686`): unlike Apple Metal, Linux/Windows iGPU GTT/USM drivers allocate a duplicate pinned copy alongside the OS page cache, causing **2x RAM blowup**!
- **`[vulkan-intel-xpu-webgpu]`**:
  - Order long-context attention grids as **`(rows, heads, kv_slices)`** rather than `(kv_slices, heads, rows)` so all verify rows hit the same L2-hot KV slice (`TensorFold 9952ca533` on Intel Xe2, **+23% at 32K, +33% at 131K**).
  - Pack both online-softmax rescale `exp(m_old - m_new)` and score `exp(s - m_new)` across GQA heads into a **single Xe2 SIMD16 transcendental instruction** via subgroup shuffle (`TensorFold` **12x SFU reduction**).
  - Fold GQA heads into `M = q_per_kv * n_rows` so `B = 1` decode activates Vulkan `coopmat1`/`coopmat2` (`llama.cpp #33267`, **3.68x DeepSeek-R2 MLA**), and call `madvise(MADV_DONTNEED)` / `VirtualUnlock` after OpenVINO blob import (`llama.cpp #32172`, **-43% RSS**).
- **`[mobile-npu-arm-cpu]`**:
  - Snapshot NPU SWA ring-buffer slots to cheap host DRAM before MTP speculative steps (`LiteRT-LM 920b8452`), never zero-fill position-masked NPU KV banks on session reset (`987620d48a`), and stream Per-Layer Embedding (`PLE`) rows only for the active `[t - W + 1 .. t]` sliding window (`LiteRT-LM` + `Edge-LLM`, capping PLE I/O to `64 MiB`).

---

## 3. MoE Token-Sort, Tile-Sizing & Overlap Crossovers

### 3.1 Multi-Regime MoE Physics (`[common]`)

Mixture-of-Experts execution is governed by the ratio of **total routed token-expert assignments** `N_routed = B * L * k_top` to **total experts** `E` (typically `64` to `512`) under **Zipfian routing skew** (where a few hot experts receive `5–12x` the mean load `N_routed / E` while dozens of active experts receive `1–3` tokens):

```mermaid
flowchart LR
    R1["Regime 1: Ultra-Sparse Decode<br/>N_routed = 2..16 (<< E)<br/>~1 tok / active expert"] --> R2["Regime 2: Skewed Micro-Batch / Spec / EP<br/>N_routed = 16..640<br/>Cold experts: 1..15, Hot experts: 65..80"]
    R2 --> R3["Regime 3: Dense Prefill & Multi-Node EP/TP<br/>N_routed > 640<br/>Compute + Fabric + SSD Bandwidth Bound"]
    R1 --- S1["SKIP token sort & activation FP4 quant!<br/>Direct gather_qmv / MMVQ / tn8 W4A16<br/>+ Parallel router/dedup"]
    R2 --- S2["Sort by expert + Dynamic / Non-PoT Tiles!<br/>16/32-row, 64-col narrow, N72/N80 1-wave<br/>+ Resident-grid barrier (<=640 rows)"]
    R3 --- S3["Grouped TMA tn64/tn128 / Task Queue (>640)<br/>+ Single-Batch Overlap (per-block_m atomic)<br/>+ Persistent GIN/NVLS + Prompt Reduce-Scatter"]
```

---

### 3.2 Cross-Runtime Crossover Thresholds & Kernel Mechanisms

| Runtime | Unsorted -> Sorted / Grouped Crossover | Tile-Sizing & Skew Adaptation | Intra-Layer Compute/Comm & Out-of-Core Overlap |
| :--- | :--- | :--- | :--- |
| **`mlx-lm` + `mlx-core`** | **`N_routed >= 64`** (`mlx_lm/models/switch_layers.py:16-30`, `d506005` #793). For `< 64` (e.g., `B=1`, `k=8`), skips `argsort`/gather/unsort and calls unsorted `gather_qmv` / `fp_gather_qmv` (`#4508`, `#4620`) | Sorted `gather_qmm_rhs_sm80` adaptive **16/32-row small-group M-tiles** (`#4554` `5c89fa11e`, **8.25–11.09x** NVFP4 prefill on RTX 5090/6000 Ada) + **64-col narrow-expert N-tile** (`N % 128 == 64`, `#4853` `6a4891e5b`, **2.3–3.8x** Gemma-4-26B-A4B) + aligned `grouped_mm` (`#4954`, **3.44–3.63x** H100) | `ShardedSwitchGLU` shards experts inner-dim (TP) or expert-range + `jaccl` userspace TB5 `ibverbs` UC RDMA `all_sum` (`8.9–19.0 us`, `mlx-core #2808`) |
| **`TensorRT-Edge-LLM`** | **`M <= 8`** (`w2a16_moe_cutedsl` `471d34d6`) / **`M <= 16`** (`e649dadc`): unpermuted direct gather + W4A16 (skips dynamic FP4 activation quant!) + fused FC1/FC2 + **deterministic top-k-ordered FP32 reduction** (`23aa9e4d`) | Dynamic CUDA-graph-stable (`<= 1024` tiles) grouped TMA buckets (`e649dadc`): **`tn8` (`M<=16`), `tn16` (`<=32`), `tn32` (`<=256`), `tn64` (`<=2048`), `tn128` (`>2048`)**. Consumer SM120/121 fused resident-grid (`5136119f`): **phase barrier (`routed_rows <= 640`) vs global task queue (`> 640`)** | PDL between router, permute, FC1, SwiGLU+FP4quant, FC2 (`enable_pdl`) + INT4 AWQ / NVFP4 / INT2 (`W2A16` group=16) fitting 122B Qwen3.5 on edge Blackwell |
| **`FlashInfer` + `vLLM` + `SGLang`** | Decode micro-batch vs dense prefill; `DeepEP` low-latency RDMA mode for decode vs high-throughput intranode/internode mode for prefill (`sglang #4068`, `vllm #23693`) | **Non-Power-of-Two `N=72` & `N=80` MMA token tiles** (`flashinfer #7961` `74c8d6bd09`): when Zipf-hot experts receive `65–80` tokens in EP decode, `N=64` streams multi-MB weights **2x**; `N72/N80` finishes in **1 single weight-streaming wave**! | **Single-Batch Overlap (`sglang #9660` `20aad5b5ab`)**: keeps full batch intact (`wgmma` `block_m=64` saturated!), overlaps Shared Expert with `Dispatch Recv`, and streams `Down GEMM -> Combine Send` **per `block_m` tile via GPU atomic flags**! Plus **Persistent GIN/NVLS MegaMoE** (`flashinfer #6346, #9389, #10075`; `vllm #62603` **-48% MoE latency** on 8xH200) |
| **`TensorFold` (Zig)** | 1-row vs 2–4 row drafted verify vs chunked prefill; **parallel multi-row speculative router + 1-thread-per-slot expert dedup** (`fn_pw_dedup_par`, `#5471` **-6.8% round latency, +8.0% tok/s** on M3 Ultra) | Shared-input `gate+up` 8-warp CTA fusion (`tf_exl3_experts_gate_up`, zero token drift vs reverted `uint2` `rot_in` `19f06dc5a`) + 0-bit-exact INT8 WMMA TFQ6 MoE on HIP (`b6baaf7145`) | **TP Prompt Row Reduce-Scatter** (`#2977`, **-41% fabric bytes, +26.5–33.9% TP=2 prefill**); macOS `USER_INTERACTIVE` QoS fabric threads (**+61.5% tok/s**); **Out-of-Core FSR**: CLOCK multi-row union leases + **next-layer router forecasting** from current hidden state (`e396771fb4`, **+84.8% SSD decode tok/s** on 32 GiB Mac!) |
| **`llama.cpp` (C++)** | 4-tier dispatch: **`MMVQ` (`B=1..8`) -> `MMQ-few` (`16`-row MMA, `B=2..24`, `#32610`) -> `MMQ` -> FP4/FP8 MMA**; forces `MMQ` over per-expert cuBLAS whenever `n_experts >= 64` (`#18202`); **quantize input once + scatter `k` copies** (`#25441`, **-61% quant time**) | **Hard Revert Lesson (`#28551` `e71b80510`)**: Statically capping `MMQ` tile width by *average* expert load `B * k / E` regressed prefill because Zipf-hot experts get `10x` average load! Must select tiles dynamically or per expert. | **Shared-Expert Delayed AllReduce** (`#26490`, sums shared + routed locally before 1 AllReduce) + **symmetric `T_wire` local pre-rounding** (`#22299` prevents TP routing divergence!) + **In-Graph GPU `ClassLRU` (`B<=8`) + calibrated `--moe-cache-cpu-share`** (`#31233, #33963, #30966`) |

---

### 3.3 Deep Dive Into Four High-Leverage MoE Insights

1. **Why Sorting Hurts Below `16–64` Assignments—and Why `mlx-lm`'s `64` Can Be Sharpened**:
   - In `mlx-lm` (`d506005`), sorting `N_routed < 64` assignments launches `argsort`, `//`, gather, and unsort kernels just to produce groups of size `1` (or `2`), preventing `mlx-core` from taking its ultra-fast unsorted `gather_qmv` vector-matrix path.
   - `TensorRT-Edge-LLM` (`471d34d6`, `e649dadc`) adds a second crucial insight: at `M <= 8..16`, **dynamic FP4/INT8 activation quantization overhead also exceeds the bandwidth/compute gain** because MoE decode is pure weight-load HBM bound! Staying in `W4A16` / `W2A16` unpermuted below `M = 16` and switching to `W4A4` (`NVFP4`) / `W4A8` grouped GEMM only above `M = 16` wins on both latency and accuracy.
   - Conversely, once `N_routed >= 16..64` (batch decode, speculative tree verify, or prefill), **quantize the shared token hidden state `x` ONCE before routing** (`llama.cpp #25441`, `-61%` quant latency) rather than `k_top` times after gather!

2. **The Zipfian Wave-Quantization Cliff (`FlashInfer N72/N80` + `llama.cpp #28551` + `mlx-core 64-col`)**:
   - Power-of-two tile dogmatism (`M/N in {64, 128}`) wastes massive memory bandwidth in two orthogonal places:
     - **Token dimension (`M` / routed tokens per expert)**: Under EP decode or speculative verification, hot experts frequently land at `65–80` tokens (`1.02x–1.25x` of `64`). A PoT `64`-token tile executes **two sequential weight-streaming passes** over a multi-MB expert matrix (`50%` wasted HBM reads on pass 2), whereas jumping to `128` wastes `38–49%` of Tensor Core cycles! `FlashInfer #7961`'s **non-PoT `72`- and `80`-token tiles** absorb the Zipf tail in **one weight pass**. Meanwhile, `llama.cpp #28551` proved you must *never* choose that tile globally from the mean `N_routed / E`—you must inspect actual max/per-expert bin counts on device!
     - **Expert intermediate dimension (`N` / columns)**: Models like `Gemma-4-26B-A4B` use narrow experts (`intermediate_size = 704 = 5 * 128 + 64`). Adding a dedicated **`64`-column tile** (`mlx-core #4853`) eliminated half-empty tail CTAs for a **2.3–3.8x** prefill speedup.

3. **Why Single-Batch Overlap (`SGLang #9660`) Beats Two-Batch Overlap (`TBO`)**:
   - Classic DeepEP Two-Batch Overlap splits a micro-batch into `A` and `B` so `A`'s All-to-All overlaps `B`'s MLP. At interactive decode batch sizes (`B = 16..64`), halving the batch starves Tensor Cores (`wgmma` needs `64` rows per expert!).
   - `SGLang #9660` keeps the **entire batch intact**: (1) overlaps the dense **Shared Expert MLP** (which needs zero routing!) with `Dispatch Recv`, and (2) modifies the `Down` grouped GEMM epilogue to increment a per-`block_m` (`64`-row) GPU atomic flag as each tile finishes so `Combine Send` RDMA streams completed tiles immediately while remaining expert tiles are still computing!

4. **Deterministic Routing & Reduction Across Speculative Verify and Tensor Parallelism**:
   - Non-deterministic `atomicAdd` in FP16/BF16 MoE scatter-reduce (`Edge-LLM 23aa9e4d`) or asymmetric wire rounding between TP rank 0 and remote ranks (`llama.cpp #22299`) injects `1-ULP` hidden-state drift. In MoE models, **a `1-ULP` hidden-state perturbation flips top-k expert selection in layer `l+1`**, causing catastrophic greedy speculative rejection or TP rank hang/corruption!
   - **Universal Cure (`[common]`)**: Accumulate expert `k_top` outputs in **fixed top-k slot order in FP32** (never unordered `atomicAdd`), and on TP Rank 0 apply the **exact same `T_wire` round-trip (`F32 -> BF16 -> F32`)** to local partial sums before accumulation that remote ranks suffer on the wire.

---

### 3.4 Common Laws vs Platform-Specific MoE Paths & Traps

- **`[common]`**:
  - Dispatch multi-regime MoE by actual `N_routed` and per-expert bin counts (`unsorted direct gather` -> `small-tile / non-PoT sorted grouped GEMM` -> `large-tile grouped GEMM + tile-atomic overlap`).
  - Quantize token activations **once before top-k broadcast** (`llama.cpp #25441`), fuse shared-input `gate+up` loads (`TensorFold`), delay TP AllReduce past the Shared Expert (`llama.cpp #26490`), use **row-sharded reduce-scatter** on MoE prefill (`TensorFold #2977`, **-41% fabric bytes**), and enforce deterministic FP32 top-k reduction + symmetric wire rounding (`Edge-LLM 23aa9e4d`, `llama.cpp #22299`).
  - For out-of-core MoE, combine frequency-decaying `ClassLRU` / CLOCK window union leases with **hidden-state next-layer router forecasting** (`llama.cpp #31233`, `TensorFold e396771fb4`).
- **`[cuda-nvidia]`**:
  - Use dynamic `tn8..tn128` grouped TMA buckets + non-PoT `N72/N80` tiles (`Edge-LLM e649dadc`, `FlashInfer #7961`).
  - On consumer/edge Blackwell (`SM120`/`SM121` RTX 5090 / DGX Spark), fuse route+pack+FC1+SwiGLU+FP4quant+FC2+scatter into a **single resident-grid kernel** switching from grid phase barrier (`routed_rows <= 640`) to global task queue (`> 640`) (`Edge-LLM 5136119f`), and gate FP32-accum MMA against consumer GeForce Tensor Core halving via `NVML` (`llama.cpp`).
  - On NVLink/InfiniBand clusters, use **persistent cooperative GIN RDMA + NVLS `multimem.red` barrier MegaMoE** (`FlashInfer #6346, #9389, #10075`; `vLLM #62603` **-48% MoE latency**) + Single-Batch Overlap (`SGLang #9660`).
- **`[apple-silicon-metal]`**:
  - Piggyback parallel multi-row speculative router GEMVs onto spare threadgroups of the preceding rotation/norm dispatch and deduplicate active experts in parallel (`1` thread/slot, `TensorFold #5471` **+8.0% tok/s**).
  - Pair `mlx-core` Metal 4 NAX quantized `gather_qmm` (`64-col` narrow-expert fast path `#4853`) with Thunderbolt 5 `jaccl` RDMA (`#2808`), pinning fabric polling threads to `QOS_CLASS_USER_INTERACTIVE` (`TensorFold`, **+61.5% tok/s**) and disabling BSD `F_NOCACHE` page cache during 8 MiB coalesced SSD MoE reads (`TensorFold 408e537ad`).
- **`[amd-rocm-hip]`**:
  - Lower `MMVQ -> MMQ` batch crossover on Vega/CDNA/RDNA (`ne11 >= 4`, `llama.cpp #33448` **+33.9–38.6% `pp8`**).
  - Use 0-bit-exact `INT8` WMMA (`gfx1151`/`gfx1201`) for TFQ6 MoE prefill (`TensorFold b6baaf7145`); for `BF16` WMMA on RDNA4 `gfx1201`, enable on prefill (`+38–83%`) while keeping decode on 0-bit path if 1-ULP router drift matters (`TensorFold 57805d5f2`).
  - Beware coupling kernel micro-optimizations to time-based speculative draft-depth controllers (`TensorFold #3305`: a `+5.9%` 3–4 row HIP kernel win regressed 2-stream serving `-3.2%` by shifting adaptive draft depth!). Gate all HIP shader changes with `-Rpass-analysis=kernel-resource-usage` VGPR spill checks (`llama.cpp #32365`).
- **`[vulkan-intel-xpu-webgpu]`**:
  - Dispatch SPIR-V `KHR_cooperative_matrix` (`coopmat1`/`coopmat2`) `q4gsw` / `dq8ca_q4gsw` MoE tiles by `(vendor_id, driver_id, coopmat_shapes, subgroup_size)` (`ExecuTorch #24000`), cap register pressure at `4` rows/thread (`8` rows spills on M1/Mesa, `TensorFold 7ef716e5c`), and run MoE gather/routing entirely on Intel XPU device (`llama.cpp #30156`, **1.73x**).
- **`[mobile-npu-arm-cpu]`**:
  - When hybrid CPU+GPU MoE caching is active (`--moe-cache-cpu-share F`, `llama.cpp #30966`), run cache-miss experts on ARM KleidiAI `dotprod`/`i8mm`/`SME2` (`llama.cpp #25478`, `ExecuTorch #22996`) with **active SME threads strictly capped to physical SMCUs** (`smidr_el1` on Linux, `hw.perflevel0.cpusperl2` on macOS M4/M5, `llama.cpp #30808`) so CPU cores never thrash shared matrix pipes!

---

## 4. Beyond-SOTA Synthesis: Five Cross-Pollinated Breakthrough Architectures

None of the seven runtimes currently implements all pieces of the puzzle. Combining server SOTA (`SGLang`, `vLLM`, `FlashInfer`) with unified-memory/edge SOTA (`mlx-lm`, `mlx-core`, `TensorRT-Edge-LLM`, `TensorFold`, `llama.cpp`, `LiteRT-LM`, `ExecuTorch`) unlocks **five concrete Beyond-SOTA designs**:

---

### Breakthrough 1: Zero-Seam Device-Resident Speculative Loop (`FutureState + Read-Only Hybrid Tree Verify + Context-Priced DFlash2 + Userspace WFE`)

- **Gap Today**:
  - `mlx-lm` has zero-bubble `mx.async_eval` for `1`-token decode, *but* falls back to synchronous host `mx.eval` + Python cache rewind on speculative decoding (`dfd2d3e`) and uses sequential draft steps that re-read draft weights `K` times.
  - `SGLang` (`#32219, #56601`) has in-graph speculative metadata fixups, *but* lacks edge userspace `WFE` waits and unified-memory zero-copy lazy tracing.
  - `TensorRT-Edge-LLM` (`bb8a1d18`) and `vLLM` (`#52816, #47808`) have 1-pass `DFlash2` parallel block drafting + `DDTree` pruning + read-only GDN chunk tree verification, *but* `TensorFold` (`xpu-qwen27-lone-tree-width`) discovered fixed `15`-node trees collapse throughput by **-51% at 121K context** unless tree width is dynamically context-priced!
- **Unified `[common]` Architecture**:
  1. **Promote `KVCache.offset` and SWA/Recurrent indices from host `int`s to device-resident `int32[B]` state scalars** (`FutureState`), backed by capacity-padded KV allocations (`unslice_kv` pattern).
  2. **1-Pass Parallel `DFlash2` Block Drafter + Context- & Confidence-Priced `DDTree`**: Generate `K = 8..16` candidate tokens in a **single forward pass** of a lightweight cross-attention block drafter conditioned on target hidden states, then dynamically truncate tree width `W_tree(T, prod_p)` on device as KV context length `T` grows or cumulative confidence drops.
  3. **Read-Only Hybrid Tree Verification + In-Graph Fixup**: Verify the pruned tree in one target forward pass—using causal tree masks on Attention/MLA layers and **read-only chunk-tree verification (`gdnTreeChunkKernels`) / `rs_replay` pending rings** on GDN/Mamba layers. An in-graph epilogue kernel runs rejection sampling, replays *only* the accepted path (`1..d`) into GDN/Mamba state, increments device `offset += accept_len`, stages the next step's bonus token + positions (`HandlesInput` pattern), and writes `(accept_len, accepted_tokens[0..d])` into a `64-byte` ring slot—**launching speculative round `r+1` with zero host sync!**
- **Platform-Specific Execution Paths**:
  - `[apple-silicon-metal]`: Implement `KVCache.offset` as a `1`-element `mx.array` in `mlx-lm` (already compatible with `mx.fast.rope` array offsets and `mlx-core` `sdpa_vector`!), compile `[DFlash2 -> DDTree -> Target Verify -> Epilogue Fixup]` inside persistent Metal encoders, and wait on ring slot `r - 1` via ARM64 `LDAXR`/`WFE` (`LiteRT-LM 39889f6f68`).
  - `[cuda-nvidia]`: Capture the entire `[DFlash2 -> DDTree -> Target Verify -> Fixup]` chain as a single CUDA Graph with PDL across sub-kernels (`SGLang #56601` + `Edge-LLM e649dadc`).
  - `[amd-rocm-hip]` / `[vulkan-intel-xpu-webgpu]`: Pair `(rows, heads, kv_slices)` L2-hot verify grid ordering + shared GQA KV walks (`TensorFold #4673, 9952ca533`) with `128`-dispatch batched command buffers / WebGPU `mapAsync`.
  - `[mobile-npu-arm-cpu]`: Snapshot active SWA ring slots to host RAM (`LiteRT-LM 920b8452`) and align dynamic `DFlash2` widths strictly to static NPU compiled bucket sizes (`W in {1, 4, 8}`).
- **Projected Gain**: **2.2x–3.4x end-to-end decode tok/s** on hybrid models (`Qwen3.5`, `Gemma-4`, `Nemotron-3`) with **0 us inter-round GPU idle bubble** and zero long-context tree collapse.

---

### Breakthrough 2: Zero-Latency Reasoning-Aware Hierarchical Hybrid Cache (`Async Post-Turn <think> Compaction + Walsh-Hadamard TQ4 Codebook KV + Dead-Half Recurrent Snapshots`)

- **Gap Today**:
  - `mlx-lm` (`#911`) checkpoints pre-`<think>`, `vLLM` (`#43797`) skips post-`<think>` offload, and `LiteRT-LM` (`c3724b0d9e`) asynchronously refills stripped responses—each runtime only has *one third* of the optimal reasoning cache lifecycle!
  - Meanwhile, sub-8-bit KV quantization in `mlx-lm` (`QuantizedKVCache`) and `vLLM`/`SGLang` (`FP8`/`FP4`) lacks `llama.cpp`'s online Walsh-Hadamard outlier rotation (`#21038`) and `ExecuTorch`'s `TQ4` 4-bit vector codebook (`#19866`), while hybrid recurrent checkpoints still copy dead ping-pong banks (`TensorFold d3e06e76`).
- **Unified `[common]` Architecture**:
  1. **Unified Three-Phase Reasoning Turn Lifecycle**:
     - *Pre-`<think>`*: Snapshot lightweight checkpoint `C_pre` (for global/MLA: `O(1)` offset bookmark; for SWA: active `W` ring slice; for GDN/Mamba: **live ping-pong half only** in `[N, HV, V, K]` layout, `-50%` bank RAM).
     - *During `<think>` Decode*: Mark pages `ephemeral_reasoning = true`—suppress L2/L3 PCIe/SSD offload (`-50–80%` write traffic) while keeping them hot in L1 for intra-turn generation.
     - *At Turn End (`</s>`)*: Immediately emit final response to user (**`0 ms` perceived latency**), release `ephemeral_reasoning` pages, and schedule a **low-priority background compaction micro-prefill** of the stripped visible assistant tokens starting from `C_pre` (co-updating EAGLE/MTP/DSA sidecars!). Turn `T+1` achieves a **100% prefix hit on prompt + full assistant history**.
  2. **Walsh-Hadamard-Rotated `TQ4` 4-Bit Codebook KV for Global/MLA Layers**:
     - Fuse butterfly FWHT rotation `H` into post-RoPE `Q` and `K` (and `64x64` block `H` into `V`) before compressing global KV beyond a hot `BF16` window (`W_hot = 1024`) into **4-bit `TQ4` vector codebooks + FP16 L2 norms**, leaving bounded SWA rings in `BF16`.
- **Platform-Specific Execution Paths**:
  - `[cuda-nvidia]`: Back the unified byte arena with `cuMemAddressReserve`/`cuMemMap` (`vLLM #56492`), mandatory cross-pool NaN block zeroing (`#35219`), decode-side delta NIXL RDMA (`SGLang #19746`), and shared-memory-aliased `q8_1` integer dot / Tensor Core codebook FA.
  - `[apple-silicon-metal]`: Use `mach_vm_remap` / `MTLHeap` sub-allocated across `<= 32` sharded `MTLResidencySet`s (`mlx-core #4211`) + Metal 4 NAX fused `FWHT + TQ4` FlashAttention.
  - `[amd-rocm-hip]`: Disable `mmap` on unified Linux/Windows APUs (`llama.cpp #26081`), run background `<think>` compaction on a low-priority HIP compute queue, and store `TQ4` codebooks in LDS for Wave64 lookup.
  - `[vulkan-intel-xpu-webgpu]` / `[mobile-npu-arm-cpu]`: Pair `Duplicate()` zero-copy KV handles + no-zero position-masked resets (`LiteRT-LM 987620d48a`) with host-DRAM L2 prefix caching.
- **Projected Gain**: **7.2x–8.0x effective KV memory reduction** at `<0.02` perplexity delta (enabling `128K–256K` multi-agent reasoning on 64 GB unified laptops and `4x` batch concurrency on H100/B200) + **100% multi-turn reasoning prefix hit at `0 ms` user latency**.

---

### Breakthrough 3: Zipf-Adaptive Single-Wave MoE + Tile-Atomic Distributed Overlap (`Non-PoT N24/48/72/80 Tiles + Per-Tile JACCL TB5 / GIN RDMA Overlap`)

- **Gap Today**:
  - Apple Silicon distributed `mlx` has ultra-low-latency `8.9–19 us` Thunderbolt 5 `jaccl` RDMA (`mlx-core #2808`), *but* runs `all_sum` sequentially after the entire `ShardedSwitchGLU` finishes and uses power-of-two `M` tiles without `SGLang #9660`'s tile-atomic Single-Batch Overlap or `TensorFold #2977`'s prompt row reduce-scatter.
  - Conversely, `SGLang`/`vLLM` have `N72/N80` Hopper/Blackwell tiles and GIN MegaMoE, *but* lack narrow-column `64-col` fast paths (`mlx-core #4853`) and `Edge-LLM`'s resident-grid `640`-row barrier-to-task-queue switch (`5136119f`).
- **Unified `[common]` Architecture**:
  1. **Three-Regime Zipf-Aware Dispatcher**:
     - `N_routed <= 16`: Skip token sort *and* skip activation quantization (`W4A16`/`W2A16` direct gather + parallel router/dedup piggybacked on prior norm/rotation kernel).
     - `16 < N_routed <= 640`: Quantize input `x` once -> broadcast/sort -> **Resident-Grid Fused MoE** with grid phase barrier and **per-expert dynamic non-PoT token tiles (`N in {8, 16, 24, 32, 48, 64, 72, 80}`)** + `64-col` narrow-expert support so Zipf-hot experts never spill into a 2nd weight-streaming wave!
     - `N_routed > 640`: Switch intra-kernel synchronization to a global atomic tile queue (`tn64`/`tn128`).
  2. **Tile-Atomic Single-Batch Overlap + Symmetric Wire Determinism**:
     - Overlap Shared Expert MLP with router/dispatch. In `Down` GEMM, each completed `block_m` tile atomically marks a completion counter so fabric send (`Combine` / `AllReduce` on decode, **Row Reduce-Scatter** on prefill for `-41%` bytes!) streams tile-by-tile *during* GEMM execution. Enforce top-k-ordered FP32 local reduction + Rank-0 `T_wire` round-trip pre-rounding.
- **Platform-Specific Execution Paths**:
  - `[apple-silicon-metal]`: Extend `mlx-core` Metal 4 `16x16` NAX `gather_qmm` with `N24/N48/N72/N80` tile specializations (`3, 6, 9, 10` half-waves of `8`), write tile-done flags to unified memory (`device atomic_uint`), and have a `QOS_CLASS_USER_INTERACTIVE` `jaccl` thread push completed tiles immediately over dual-cable TB5 `ibverbs` UC RDMA!
  - `[cuda-nvidia]`: Combine `FlashInfer` `N72/N80` `tcgen05`/`wgmma` tiles + `Edge-LLM` `SM120/121` `640`-row resident-grid switch + `NCCL GIN` / `NVLS multimem.red` tile-atomic SBO.
  - `[amd-rocm-hip]`: Pair 0-bit INT8/FP8 WMMA tiles with proxy-stream async collective pipelining and VGPR-capped tile widths.
  - `[vulkan-intel-xpu-webgpu]` / `[mobile-npu-arm-cpu]`: `4`-row `coopmat` tiles + `200 us` spin-polled Vulkan TP synchronization (`llama.cpp #34027`) / SMCU-capped SME2 (`#30808`).
- **Projected Gain**: **+25–42% distributed MoE decode & prefill throughput** across both Mac Studio TB5 clusters / DGX Spark RoCE pairs and 8xH200/B200 NVLink nodes, with **bit-exact speculative acceptance**.

---

### Breakthrough 4: Predictive Out-of-Core Heterogeneous MoE & PLE Engine (`In-Graph ClassLRU + Hidden-State Next-Layer Forecast + Calibrated CPU/GPU Split`)

- **Gap Today**:
  - Running `235B–1T` MoE models (`DeepSeek-V3.2 671B`, `Kimi-K2 1T`, `Qwen3-235B`) or PLE-heavy `Gemma-4` models on `32–128 GB` consumer desktops/laptops hits PCIe/NVMe walls. `llama.cpp` has in-graph `ClassLRU` (`#31233, #33963`) + calibrated `--moe-cache-cpu-share` (`#30966`), while `TensorFold` (`e396771fb4`) has next-layer hidden-state router forecasting + CLOCK window union leases (**+84.8% SSD tok/s**), and `mlx-core` (`#4211`) solved macOS residency thrashing—yet these have never been combined!
- **Unified `[common]` Architecture**:
  1. **Lookahead Router Forecasting (`l -> l+1`)**: Immediately after layer `l`'s post-attention residual, run a tiny approximate projection against layer `l+1`'s `(64–512) x D` router gate matrix to predict layer `l+1`'s top-k experts *while layer `l`'s MoE MLP is still executing*, issuing async NVMe/host prefetch DMAs one full layer early!
  2. **In-Graph `ClassLRU` + Multi-Row Window Leases + Calibrated Heterogeneous Miss Execution**:
     - Track resident experts on GPU using `llama.cpp`'s 8-bucket LRFU `ClassLRU` pinned across speculative draft/verify windows (`TensorFold` union leases).
     - Instead of stalling the GPU on every cache miss, route up to a load-time-calibrated fraction `F*` of cold/tail experts concurrently onto CPU matrix engines while the GPU computes resident hot experts + attention!
  3. **Windowed Quantized PLE Slot Cache**: Keep multi-GB Per-Layer Embeddings out of VRAM/SRAM in `INT4`/`INT8` pages, gathering only the active `[t - W + 1 .. t]` window (`<= 64 MiB` I/O cap, `LiteRT-LM` + `Edge-LLM`).
- **Platform-Specific Execution Paths**:
  - `[apple-silicon-metal]`: Coalesce NVMe reads into `8 MiB` `F_NOCACHE` transfers (`TensorFold 408e537ad`), bind expert pages into **`<= 32` sharded `MTLResidencySet`s** (`mlx-core #4211`), and execute `F*` miss experts concurrently on Apple M4/M5 **ARM SME2 (`cpusperl2`-capped)** (`ExecuTorch #22996` + `llama.cpp #30808`).
  - `[cuda-nvidia]`: Run `ClassLRU` lookup + async Copy-Engine H2D DMA inside the CUDA Graph (`llama.cpp #33963`) over `O_DIRECT` + `io_uring` (`> 1.2x` host RAM), running `F*` miss experts on AVX-512/Grace SVE2.
  - `[amd-rocm-hip]` / `[vulkan-intel-xpu-webgpu]` / `[mobile-npu-arm-cpu]`: Bypass `mmap` on unified APUs (`llama.cpp #26081`), stream `64 MiB` `mmap` chunks on 32-bit Wasm/mobile (`LiteRT-LM`), and run miss experts on KleidiAI `i8mm`/SME.
- **Projected Gain**: **1.8x–2.5x out-of-core MoE decode speed** (enabling `400B–671B` 4-bit MoEs at interactive `12–25 tok/s` on single 64–128 GB Macs / RTX workstations without OS page-cache thrashing).

---

### Breakthrough 5: Cascade + POD Unified Attention & Mass-Share-Guarded Sparse Softmax

- **Gap Today**:
  - Continuous-batching servers (`mlx_lm.server`, `llama-server`, edge gateways) alternate prefill chunks and decode steps sequentially—leaving Tensor Cores/NAX underutilized during bandwidth-bound decode and inflating ITL jitter during compute-bound prefill chunks.
  - Shared-prefix multi-agent workloads still re-read shared KV in flat attention on Apple Metal / Vulkan / edge CUDA instead of `FlashInfer`'s **Multi-Level Cascade Attention** (`merge_states`) + `TensorFold`'s **cross-stream shared DSA index scoring** (`1ed0204b8a`).
  - Naive threshold-based Skip-Softmax (`max_local - max_global < delta`) hallucinates on flat-entropy heads unless protected by `TensorRT-Edge-LLM`'s **mass-share hybrid guard** (`r = m / s < 0.3`).
- **Unified `[common]` Architecture**:
  1. **Multi-Level Prefix-Tree Cascade Attention + Cross-Stream Shared Sparse Indexer**: Execute shared system/RAG/agent prefixes once as a compute-dense multi-query batched GEMM (`Q_packed` reading shared KV once into SRAM/L2), score sparse DSA indexers once per shared prefix across all active streams (`-22.7%` latency at 1M context), and combine partial `(V_prefix, LSE_prefix)` with unique per-request `(V_suffix, LSE_suffix)` via exact base-2 log-sum-exp `merge_states` (`FP32` unnormalized `V` + `-FLT_MAX` masked-block clamp).
  2. **POD-Attention Co-Scheduling**: Fuse chunked-prefill tiles (compute-bound) and decode tiles (memory-bandwidth-bound) into a single persistent SM/threadgroup scheduler that interleaves both tile types concurrently.
  3. **Mass-Share-Guarded Skip-Softmax**: Skip dequantizing/loading `V` tiles in long-context attention *only* when **both** `exp2(m_tile - m_running) < tau` **and** running block mass share `r = m_block / s_running < 0.3` (`Edge-LLM` law—prevents flat-distribution accuracy collapse!).
- **Platform-Specific Execution Paths**:
  - `[cuda-nvidia]`: SM90/SM100 persistent POD warpgroup specialization + base-2 `ex2.approx.ftz.f32` LSE cascade + RoPE-fused `FP8` Q/K (`Edge-LLM e649dadc`).
  - `[apple-silicon-metal]`: Persistent Metal 4 NAX threadgroup work-stealing queue mixing `Q`-tile prefill blocks with split-KV decode blocks + `simdgroup` `merge_states`.
  - `[amd-rocm-hip]` / `[vulkan-intel-xpu-webgpu]`: `(rows, heads, kv_slices)` L2-aware grid order (`TensorFold 9952ca533`) + GQA-packed SIMD16 `exp2` (`12x` SFU cut) + `coopmat` GQA folding (`llama.cpp #33267`).
  - `[mobile-npu-arm-cpu]`: Host/GPU suffix decode merged via `merge_states` with pre-computed NPU static-chunk prefix summaries.
- **Projected Gain**: **+25–40% mixed prefill+decode throughput** and **3x–7x shared-prefix multi-agent attention bandwidth reduction** with provable accuracy preservation on flat-entropy heads.

---

## 5. Implemented Skill Mapping (`skills/`)

Every finding from this focus domain is implemented across the live **26-skill suite** (`skills/common/*` and the **6** `skills/platforms/*` tracks):

| Implemented Common Skill (`skills/common/`) | `[common]` Core Invariants | Paired Platform Skills (`skills/platforms/*`) |
| :--- | :--- | :--- |
| [`zero-bubble-async-pipeline-and-sampling`](../../skills/common/zero-bubble-async-pipeline-and-sampling/SKILL.md) | Enqueue step `t+1` before reading step `t`; device-side pre-softmax `min_p`/`top_k` sampling (`4B` readback); peel non-output prompt rows before final `o_proj`/`lm_head`; overlap zero-copy grammar bitmasks; capacity-keyed static graph shapes | `cuda-nvidia`: [`cuda-graphs-pdl-and-virtual-kv`](../../skills/platforms/cuda-nvidia/cuda-graphs-pdl-and-virtual-kv/SKILL.md)<br>`apple-silicon-metal`: [`unified-memory-residency-and-command-encoders`](../../skills/platforms/apple-silicon-metal/unified-memory-residency-and-command-encoders/SKILL.md)<br>`vulkan-intel-xpu-webgpu`: [`vulkan-coopmat-command-batching-and-tp`](../../skills/platforms/vulkan-intel-xpu-webgpu/vulkan-coopmat-command-batching-and-tp/SKILL.md), [`intel-xe2-sycl-and-webgpu-streaming`](../../skills/platforms/vulkan-intel-xpu-webgpu/intel-xe2-sycl-and-webgpu-streaming/SKILL.md)<br>`mobile-npu-arm-cpu`: [`heterogeneous-npu-disaggregation-and-zero-copy`](../../skills/platforms/mobile-npu-arm-cpu/heterogeneous-npu-disaggregation-and-zero-copy/SKILL.md) |
| [`radix-kv-prefix-and-swa-caching`](../../skills/common/radix-kv-prefix-and-swa-caching/SKILL.md) + [`hybrid-recurrent-and-sparse-attention`](../../skills/common/hybrid-recurrent-and-sparse-attention/SKILL.md) + [`multi-agent-program-scheduling-and-tool-wait-kv`](../../skills/common/multi-agent-program-scheduling-and-tool-wait-kv/SKILL.md) | Separate algebraic cache classes (trimmable global/MLA, bounded `W+slack` SWA ring, non-trimmable recurrent); `<think>` 3-phase lifecycle; co-restore speculative sidecars; salted multimodal+mRoPE+LoRA block hashing; `[Pool,HV,V,K]` GDN layout + `fill(0)` reset; Soft-Hold + async tool-wait KV offload ($\rho_{\text{eff}} < 1$) | `cuda-nvidia`: [`cuda-graphs-pdl-and-virtual-kv`](../../skills/platforms/cuda-nvidia/cuda-graphs-pdl-and-virtual-kv/SKILL.md)<br>`apple-silicon-metal`: [`metal-simdgroup-nax-and-quant-kernels`](../../skills/platforms/apple-silicon-metal/metal-simdgroup-nax-and-quant-kernels/SKILL.md)<br>`amd-rocm-hip`: [`rdna-cdna-wmma-and-vgpr-discipline`](../../skills/platforms/amd-rocm-hip/rdna-cdna-wmma-and-vgpr-discipline/SKILL.md)<br>`host-os-storage-io`: [`tiered-nvme-uma-and-os-vm-streaming`](../../skills/platforms/host-os-storage-io/tiered-nvme-uma-and-os-vm-streaming/SKILL.md) |
| [`kv-quantization-and-tail-accuracy`](../../skills/common/kv-quantization-and-tail-accuracy/SKILL.md) | Post-RoPE orthogonal Walsh-Hadamard before 2..8-bit KV quant (`K8V4`/`K8V5`/`TQ4`); integer `PV` `log2(v_scale)` folding; vendor-gated `FP8` dispatch (wins CUDA, regresses RDNA4 `-17%` & M5 `-12%`); long-context tail-KL accuracy gates | `cuda-nvidia`: [`blackwell-sm100-vs-sm120-kernels`](../../skills/platforms/cuda-nvidia/blackwell-sm100-vs-sm120-kernels/SKILL.md)<br>`apple-silicon-metal`: [`metal-simdgroup-nax-and-quant-kernels`](../../skills/platforms/apple-silicon-metal/metal-simdgroup-nax-and-quant-kernels/SKILL.md)<br>`vulkan-intel-xpu-webgpu`: [`intel-xe2-sycl-and-webgpu-streaming`](../../skills/platforms/vulkan-intel-xpu-webgpu/intel-xe2-sycl-and-webgpu-streaming/SKILL.md) |
| [`moe-routing-and-out-of-core-streaming`](../../skills/common/moe-routing-and-out-of-core-streaming/SKILL.md) + [`memory-arbitration-elastic-kv-and-expert-tiering`](../../skills/common/memory-arbitration-elastic-kv-and-expert-tiering/SKILL.md) + [`multi-model-residency-lora-and-sleep-wake`](../../skills/common/multi-model-residency-lora-and-sleep-wake/SKILL.md) | Zipf-safe 3-regime token-sort dispatch; quantize `x` once before top-k scatter; non-PoT `N24/48/72/80` & `64-col` single-wave tiles; deterministic FP32 top-k sum + symmetric `T_wire` pre-rounding; `ClassLRU` + router forecast; Cake MoE+LoRA binning; marginal `s/B` memory arbitration | `cuda-nvidia`: [`sub-20us-pcie-roce-and-nvswitch-collectives`](../../skills/platforms/cuda-nvidia/sub-20us-pcie-roce-and-nvswitch-collectives/SKILL.md)<br>`apple-silicon-metal`: [`metal-simdgroup-nax-and-quant-kernels`](../../skills/platforms/apple-silicon-metal/metal-simdgroup-nax-and-quant-kernels/SKILL.md)<br>`amd-rocm-hip`: [`rdna-cdna-wmma-and-vgpr-discipline`](../../skills/platforms/amd-rocm-hip/rdna-cdna-wmma-and-vgpr-discipline/SKILL.md)<br>`mobile-npu-arm-cpu`: [`arm-kleidiai-sme-sve-and-big-little-scheduling`](../../skills/platforms/mobile-npu-arm-cpu/arm-kleidiai-sme-sve-and-big-little-scheduling/SKILL.md)<br>`host-os-storage-io`: [`tiered-nvme-uma-and-os-vm-streaming`](../../skills/platforms/host-os-storage-io/tiered-nvme-uma-and-os-vm-streaming/SKILL.md) |
