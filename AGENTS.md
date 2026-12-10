# AGENTS.md — Inference Runtime Optimization Decision Router

Use this file first when profiling, optimizing, or reviewing an LLM/VLM/audio inference runtime. Classify the active bottleneck **before** proposing kernel, memory, or scheduler changes, then load **one Common skill** (`skills/common/*`) paired with the matching **Platform skill** (`skills/platforms/<platform>/*`) and enforce the verification contract (`skills/common/five-gate-verification-and-negative-results/`).

---

## 1. Bottleneck Classification Protocol (Measure Before Writing Code)

Never optimize blindly or extrapolate from warm single-layer microbenchmarks. Classify every target workload into one of five regimes:

| Bottleneck Class | Diagnostic Signals | Roofline / Crossover Metric | Immediate Skill Route |
|---|---|---|---|
| **A. Memory-Bandwidth Bound**<br>*(BS=1..4 decode, long-KV GQA/MLA, active MoE weights)* | GPU/CPU/NPU utilization high, math pipe / Tensor Core `< 25%` SOL, DRAM/HBM/LPDDR read throughput `> 65%` theoretical peak | $\text{Arithmetic Intensity } I = \frac{2 M K N}{\text{Bytes}_{\text{W}} + \text{Bytes}_{\text{A}} + \text{Bytes}_{\text{Out}}} < I_{\text{ridge}}$ | `m-regime-matmul-and-quant-ladders` + `radix-kv-prefix-and-swa-caching` + `adaptive-speculative-decoding` |
| **B. Launch, Sync & Host-Overhead Bound**<br>*(Small models, MoE $\ge 64$ experts, Python/JS dispatch, TP collectives)* | Gaps (`> 5–10 µs`) between GPU kernels on timeline; `.item()` / `cudaStreamSynchronize` / `waitUntilCompleted` / `mapAsync` stalls; high driver CPU time | $T_{\text{wall}} - \left|\bigcup_i [t_{\text{start},i}, t_{\text{end},i}]\right| > 0.10 \cdot T_{\text{wall}}$ *(union of intervals, never sum across concurrent streams!)* | `zero-bubble-async-pipeline-and-sampling` + `liveness-safe-graph-fusion-and-arenas` + Platform Graph/Encoder/Collective skill |
| **C. Compute / Occupancy / Tail-Wave Bound**<br>*(Prefill, speculative tree verify `M=4..64`, vision/audio encoders)* | Math pipe saturated *or* SM/core occupancy `< 50%` because `128x128` CTA tiles launch `< 0.5 * num_SMs` blocks on medium $M$ or narrow $N$ | $\text{Grid CTAs} = \lceil M / B_M \rceil \cdot \lceil N / B_N \rceil < N_{\text{SM}}$ or attention $O(S^2)$ dominates FLOPs | `m-regime-matmul-and-quant-ladders` + `hybrid-recurrent-and-sparse-attention` + Platform Kernel skill |
| **D. Capacity & Residency Bound**<br>*(MoE > VRAM, unified-memory paging, multi-turn KV explosion, 2–3× load RSS spike)* | OS page faults, `MTLResidencySet` mass eviction (`0.4 tok/s` cliff), `mmap` thrash on unified-memory Linux/Windows iGPUs, prefill OOM on `[B, chunk, V]` logits | $\text{Working Set} > 0.90 \cdot \text{Recommended GPU Budget}$ or $\text{Weights} > 1.2 \cdot \text{Free RAM}$ | `moe-routing-and-out-of-core-streaming` + `radix-kv-prefix-and-swa-caching` + `liveness-safe-graph-fusion-and-arenas` |
| **E. Cold-Start & Compilation Bound**<br>*(60s+ NPU init, PTX driver JIT hangs, startup weight repack spikes)* | First-run latency dominated by graph compile, shader/PTX compilation, or multi-GB context binary deserialization | $T_{\text{init}} > 2 \times T_{\text{disk\_sequential\_read}}$ | `liveness-safe-graph-fusion-and-arenas` + Platform NPU / AOT / JIT skill |

---

## 2. Seven Non-Negotiable Optimization Laws

1. **Bound Before Building (Union-of-Intervals Roofline Law)**:
   - Compute hardware busy time as the **interval union** across streams, never the sum of overlapping kernel durations. If a kernel already hits `80–87%` of physical DRAM bandwidth and accounts for `15%` of step latency, even a hypothetical `100%` SOL rewrite yields `< 3%` end-to-end gain—do not build it; reduce bytes moved (lower bits, KV compression, speculative amortizing, or fusion) instead.
   - **Unified-Memory Profiler Safety**: Never attach `ncu` (Nsight Compute) with multi-pass kernel replay to a live unified-memory server (Jetson Thor, DGX Spark GB10) holding a full LLM—state backup exhausts shared DRAM and hangs the OS. Profile single-layer standalone fixtures instead.
2. **Never Use Binary GEMV-vs-BLAS Dispatch**:
   - Inference spans four distinct $M$ regimes (`M=1` streaming GEMV $\to$ `M=2..24` small-tile/streaming MMA for speculative verify & MoE $\to$ `M=17..128` occupancy-boosted / split-$K$ `16x128` or `32x32` tiles $\to$ large-$M$ `128x128` TMA/NAX/Stream-K). Vendor BLAS (`cuBLAS`, `hipBLAS`, `oneMKL`) loses severely on quantized weights, $M \le 32$, and `n_experts >= 64`.
3. **Preserve Static Execution Topology & Separate Structural vs Runtime Fusion**:
   - Perform graph rewrites in two phases: **Phase 1 (Structural)** depends *only* on static shapes/dtypes and records explicit allocator liveness edges (`alloc_dep`) so in-place view consumers never alias recycled buffers; **Phase 2 (Runtime)** gates whether fused kernels beat unfused paths for the current batch size $M$ without mutating graph topology, invalidating CUDA Graphs, or rebuilding Metal/Vulkan command buffers.
4. **Queue Step $t+1$ Before Synchronizing Step $t$**:
   - Whether via GPU-resident `FutureMap` slot relays (`sglang`), incremental block-table delta diffs (`vllm` MRV2), or lazy double-buffered `mx.async_eval` (`mlx-lm`), host token readback (`.item()`, `tolist()`, `mapAsync`) must wait on step $t$ *only after* step $t+1$ is already enqueued. Never let optional telemetry, logprobs, or grammar bitmasks inject an unconditional host-device sync into the forward pass.
5. **Respect State Trimmability & Reset Physics in Hybrid Models**:
   - Standard KV caches are **trimmable** (`offset -= n`); linear-attention / Gated DeltaNet (`GDN`) / Mamba2 SSM states are **non-trimmable** Markovian summaries requiring either read-only ancestor-masked tree verification (`gdnTreeChunkKernels`), bounded checkpoint rings, or explicit prefill-boundary snapshots.
   - Always reset recurrent/padded state buffers with explicit **`fill(0)` / `memset(0)`**—never `state *= 0.0`, because IEEE-754 `0.0 * NaN = NaN` permanently poisons recurrent state across requests.
6. **Hardware Physics Is SKU- and OS-Specific, Not Just Brand-Specific**:
   - `"Blackwell"` is two incompatible Tensor Core worlds: `SM100/103/110` (B200, Jetson Thor) has `tcgen05` UMMA + TMEM + 2 KB coalesced TMA box laws; `SM120/121` (RTX 5090, DGX Spark) has **no TMEM and no `tcgen05`**, requiring register `mma.sync` and NVML SKU gating for consumer GeForce halved FP32-accumulate throughput.
   - `"Unified Memory"` behaves oppositely across OSes: `mmap` is zero-copy on Apple Silicon (paired with sharded `MTLResidencySet`), yet causes $2\times$ RAM double-allocation on Linux/Windows iGPUs (`Strix Halo`, Intel Arc iGPU) unless disabled or evicted immediately via `MADV_DONTNEED` / `VirtualUnlock` after startup arena repacking.
   - `"ARM Multicore"` shares physical SME Streaming Mode Compute Units (`SMCU`) across CPU cores (`smidr_el1` thread cap required) and suffers barrier straggler stalls if in-order little cores (`Cortex-A510/A520`) join big/prime XNNPACK/KleidiAI threadpools.
7. **Warm Microbenchmarks Lie; Served Cold/Warm ABBA + Dual Accuracy Gates Decide**:
   - Large tiles that win `2.6×` in warm single-layer microbenchmarks (where weights sit in L2) frequently **lose** in live multi-stream serving where streaming full-model layers evicts L2 every step (`TensorFold` readout-rows paradox). Every optimization must pass the 5-Gate Verification Contract (`skills/common/five-gate-verification-and-negative-results/`), including **dual accuracy gating** (`cosine_sim >= 0.99` AND `0.95 <= norm_ratio <= 1.05` on teacher-forced hidden states/logits, or bit-exact `token_sha256` for lossless kernels).

---

## 3. Dispatch Map: [`skills/router/`](skills/router/SKILL.md) $\to$ `skills/common/*` $\to$ `skills/platforms/*`

### Hardware & Bottleneck Router (`skills/router/`)
- [`skills/router/SKILL.md`](skills/router/SKILL.md) — Hardware ISA & 4-Quadrant UMA auto-detection (`python skills/router/scripts/detect_hardware_and_runtime.py --symptom <class>`) + [Beyond-SOTA Composite Architectures](skills/router/references/beyond-sota-composites.md) + [Visual Mermaid Decision Trees](docs/diagrams/README.md).

### Common Skills (`skills/common/`)
1. [`m-regime-matmul-and-quant-ladders`](skills/common/m-regime-matmul-and-quant-ladders/SKILL.md) — Multi-tier $M$-dispatch, shared-weight W4A16 decode + W4A4 prefill, `bsums` zero-point hoisting, post-FP32-MMA `W2A16` scaling, outlier escapes (`fc`/`lm_head`/`shared_expert`), `scripts/matmul_regime_advisor.py`.
2. [`adaptive-speculative-decoding`](skills/common/adaptive-speculative-decoding/SKILL.md) — EAGLE-3/4 vs single-pass block-diffusion DFlash2 crossover, DDTree online-LSE tree budgeting, EMA/survival-product runtime gating, draft vocab truncation (`64K` vs `32K` cliff), `scripts/spec_decode_advisor.py`.
3. [`hybrid-recurrent-and-sparse-attention`](skills/common/hybrid-recurrent-and-sparse-attention/SKILL.md) — Zero-clone ancestor-masked GDN/Mamba2 speculative verify + ring replay, `fill(0)` NaN guard, non-trimmable state checkpointing, softmax-mass-share gate ($r = m/s < 0.3$), MLA `L==1` absorption, DSA Lightning Indexer top-$k$.
4. [`radix-kv-prefix-and-swa-caching`](skills/common/radix-kv-prefix-and-swa-caching/SKILL.md) — Bidirectional radix trie (superset backward trim + prefix subsumption), `<think>` reasoning trace KV eviction, page-aligned chunked mixed prefill + bounded SWA ring reclamation, deferred KV quant + Walsh-Hadamard outlier rotation, `K=V` elision.
5. [`zero-bubble-async-pipeline-and-sampling`](skills/common/zero-bubble-async-pipeline-and-sampling/SKILL.md) — Host-ahead $t+1$ async decode queuing, 1-token prefill logit peeling, $O(V)$ threshold-pruned GPU/SIMD sampling (`max + log(min_p)`), zero-copy UVA / word-skipping grammar bitmasks.
6. [`moe-routing-and-out-of-core-streaming`](skills/common/moe-routing-and-out-of-core-streaming/SKILL.md) — `B * L * top_k >= 64` expert sort crossover vs unsorted gather, broadcast activation quantize+scatter dedup, deterministic FP32 top-$k$ reduction, CLOCK/`ClassLRU` expert + PLE caches with `O_DIRECT`/`io_uring`.
7. [`liveness-safe-graph-fusion-and-arenas`](skills/common/liveness-safe-graph-fusion-and-arenas/SKILL.md) — Two-phase structural + runtime graph fusion, `alloc_dep` view-aliasing safety, lazy-DAG cache mutation cycle hazard, zero-copy startup weight arena repack + `MADV_DONTNEED`, warm-vs-cold L2 tile paradox.
8. [`five-gate-verification-and-negative-results`](skills/common/five-gate-verification-and-negative-results/SKILL.md) — 5-gate verification contract, cross-runtime negative-result & revert catalog, `scripts/dual_accuracy_gate.py`.

### Platform-Specific Skills (`skills/platforms/`)
- **NVIDIA CUDA / TensorRT / Cutlass / CuTe DSL (`skills/platforms/cuda-nvidia/`)**:
  - [`blackwell-sm100-vs-sm120-kernels`](skills/platforms/cuda-nvidia/blackwell-sm100-vs-sm120-kernels/SKILL.md) — `SM100/110` (`tcgen05`, TMEM, `>=2KB` TMA rows) vs `SM120/121` (`mma.sync`), NVML GeForce FP32-acc SKU gate, Ampere/Ada `lop3` W4A16.
  - [`cuda-graphs-pdl-and-virtual-kv`](skills/platforms/cuda-nvidia/cuda-graphs-pdl-and-virtual-kv/SKILL.md) — Eager warmup, pointer+shape graph keys, 512-node chunked `cudaGraphExec_t`, PDL `__restrict__` load-hoisting & `-DCUTLASS_ENABLE_GDC_FOR_SM100=1` traps, `scripts/audit_ptx_pdl_and_spills.py`, `cuMemMap` virtual KV, `<16KB` host-pinned metadata isolation, `LD_PRELOAD` CUDA fault interposer.
  - [`sub-20us-pcie-roce-and-nvswitch-collectives`](skills/platforms/cuda-nvidia/sub-20us-pcie-roce-and-nvswitch-collectives/SKILL.md) — NCCL-free 64B cache-line arrival tokens + symmetric `T_wire` rounding + 4-chunk DMA rings, NVSwitch `multimem.red` + Lamport clear, ConnectX-7 RoCE fused NVFP4+AllReduce.
- **Apple Silicon Metal & MLX (`skills/platforms/apple-silicon-metal/`)**:
  - [`metal-simdgroup-nax-and-quant-kernels`](skills/platforms/apple-silicon-metal/metal-simdgroup-nax-and-quant-kernels/SKILL.md) — `qmv_mma`/`qmv_nax` (`M=3..16`), `32x32` Steel GEMM, Metal 4 256-entry LUT `F8_E4M3`, native `BF16`, 2-pass FlashDecode + GQA `qmul`, masked Neumann GDN inverse, `threadgroup_barrier` & unroll spill rules.
  - [`unified-memory-residency-and-command-encoders`](skills/platforms/apple-silicon-metal/unified-memory-residency-and-command-encoders/SKILL.md) — Sharded `MTLResidencySet` ($\le 32$ sets, `56.3×` @ 512 GB), `wired_limit` + teardown `synchronize`, untracked persistent `MTLComputeCommandEncoder` + 500K descriptor cap, `LDAXR/WFE` spin-wait, TB5 `jaccl` RDMA + `USER_INTERACTIVE` QoS.
- **AMD ROCm / HIP (`skills/platforms/amd-rocm-hip/`)**:
  - [`rdna-cdna-wmma-and-vgpr-discipline`](skills/platforms/amd-rocm-hip/rdna-cdna-wmma-and-vgpr-discipline/SKILL.md) — `gfx1151`/`gfx1201`/CDNA 0-bit-exact INT8 WMMA MoE prefill, BF16 WMMA 1-ULP mantissa drift guard on recurrent state, multi-row shared KV walk, `pp8` Stream-K crossover, VGPR spill/occupancy CI gates, HIP stream cancel drain.
- **Vulkan, Intel XPU/SYCL & WebGPU (`skills/platforms/vulkan-intel-xpu-webgpu/`)**:
  - [`vulkan-coopmat-command-batching-and-tp`](skills/platforms/vulkan-intel-xpu-webgpu/vulkan-coopmat-command-batching-and-tp/SKILL.md) — Load-time 32-col Q4 repack, 128-dispatch open `VkCommandBuffer` batching, SIMD8/16x16 `KHR_cooperative_matrix`, SPIR-V spec-constant de-scalarization trap, 200 µs host spin TP, non-Metal unified-memory iGPU `mmap` disable.
  - [`intel-xe2-sycl-and-webgpu-streaming`](skills/platforms/vulkan-intel-xpu-webgpu/intel-xe2-sycl-and-webgpu-streaming/SKILL.md) — Xe2 `(rows, heads, slices)` L2-hot KV grid, 27-bit DPAS precision contract, 16-lane subgroup `exp` + 16-subgroup split-KV, WebGPU 4 MiB offset-sorted weight streaming + `EM_ASYNC_JS` `mapAsync`.
- **Mobile NPU & ARM CPU (`skills/platforms/mobile-npu-arm-cpu/`)**:
  - [`heterogeneous-npu-disaggregation-and-zero-copy`](skills/platforms/mobile-npu-arm-cpu/heterogeneous-npu-disaggregation-and-zero-copy/SKILL.md) — NPU prefill + GPU/CPU decode + Vision/Audio split, on-device NPU compile cache (`30×`), prime magic-number shape specialization, `AHardwareBuffer`/`DMA-BUF` zero-copy, single-delegate `-3 GB` arena drop, `MAP_PRIVATE` + `MADV_DONTNEED` corruption trap, OpenVINO `NPUW_WEIGHTS_BANK`.
  - [`arm-kleidiai-sme-sve-and-big-little-scheduling`](skills/platforms/mobile-npu-arm-cpu/arm-kleidiai-sme-sve-and-big-little-scheduling/SKILL.md) — `smidr_el1` physical SME SMCU thread capping, SVE bit-split `Q5_K`, L2-tiled K/IQ GEMM (`B>=32`), SpinQuant `8da4w` KleidiAI vs `4w` fallback, Highway SIMD pruned Top-K, big/prime core pinning + `CL_QUEUE_PRIORITY_LOW_KHR`.

---

## 4. Authoring & Editing Invariants for This Repository

When adding or updating skills, scripts, or forensic reports in `inference-runtime-skills`:
1. Every `SKILL.md` must start with valid YAML frontmatter (`name` matching directory slug, concise `description`) and contain all six required `##` sections: `When to Use`, `Quantitative Crossovers & Equations`, `Step-by-Step Optimization Recipe`, `Cross-Engine Evidence`, `Anti-Patterns & Reverted Traps`, and `Verification Contract`.
2. Every Python script under `scripts/` and `skills/**/scripts/` must use **only the Python 3.10+ standard library**, exit `0` on `--help` and `--self-test`, and emit **actionable error messages** (what went wrong, file/line/value context, and how to resolve it).
3. Run `python scripts/validate_repo.py` and `python -m pytest` before every commit.
