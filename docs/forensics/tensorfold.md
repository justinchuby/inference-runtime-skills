# TensorFold (`ashhart/TensorFold`) — Deep-Dive Inference Runtime Optimization Analysis

**Repository**: `ashhart/TensorFold` (`origin/main` @ `bc3a21ed7`)
**Runtime Stack**: Native Zig (`0.17.0`) + hand-written CUDA C++/PTX (`sm_80`–`sm_121` / GB10), HIP/ROCm (`gfx1030`, `gfx1100`, `gfx1151`, `gfx1201`), Metal Shading Language (`M1`–`M5` NAX) + Apple ANE, Vulkan 1.2 Compute (`GLSL`/SPIR-V on Mesa Honeykrisp), Intel XPU (`OpenCL`/Level Zero/SYCL on Arc Pro B70 `Xe2 BMG-G31`), and Qualcomm Hexagon CDSP (`FastRPC`).
**Evidence Corpus**: 116 empirical receipts in `docs/receipts/`, 43 cross-family ledger entries in `docs/optimization-ledger.md` (including explicit `failed` rows), `zig/src/core/contract/`, and native kernel/engine commit history.

---

## 1. Executive Architecture & Core Optimization Philosophy

TensorFold is a zero-Python-hot-path native inference server built around **strict determinism, roof-line bounding before implementation, static binary resource gates, and adversarial ABBA server receipts**.

```mermaid
flowchart LR
    subgraph Ingest["Storage & Memory Admission"]
        DIO["O_DIRECT + 8 MiB Span Prefetch\n+ io_uring + FADV_DONTNEED"]
        ZINFO["Unified Memory Budget\n(/proc/zoneinfo Parked Pages)"]
        FSR["Fluid Subgraph Residency (FSR)\nCLOCK Expert Cache + Next-Layer Forecast"]
    end

    subgraph Core["Shared Zig Lane & KV Core (zig/src/core/)"]
        LANES["Multi-Lane Scheduler\n(Solo vs Shared Round Batching)"]
        KVP["Paged KV + Byte-Exact Admission Ledger\n(Device <-> Pinned Host <-> Disk Dedup)"]
        MTP["Speculative Drafters\n(MTP / DFlash2 Tree / 48-Row Copy Window)"]
    end

    subgraph Backends["Multi-Backend Native Kernels (zig/kernels/)"]
        CUDA["CUDA (SM80-121 / GB10)\nQMMF, EXL3, NVFP4, PDL, Graphs"]
        HIP["HIP (gfx1151 / gfx1201)\n0-Bit INT8 WMMA, Shared GQA Walk"]
        MTL["Metal (M1-M5 NAX)\nTFQ3, Parallel Router, Safe-Sum Guard"]
        VKX["Vulkan / Intel XPU / Hexagon\n128-Dispatch Batch, Xe2 SIMD16 Exp"]
    end

    subgraph Qual["5-Gate Qualification & Receipts"]
        CONTRACT["tf-kernel-contract\nGates 1-5 + Planted Controls"]
        SASS["SASS Identity & PDL Load Verifier\n(setarch -R ASLR Guard)"]
        ABBA["Signed ABBA Perf Receipts\n(Token SHA-256 + Foreign-Traffic Check)"]
    end

    Ingest --> Core --> Backends --> Qual
```

### Three Foundational Engineering Laws (`docs/optimizing.md`, `CONTRIBUTING.md`)
1. **Bound Before Building (Roofline Ceiling Gate)**:
   - Profile the *served* binary (never isolated microbenches alone) using `nsys profile --cuda-graph-trace=node` and compute GPU-busy time as the **union of kernel intervals** (never sum kernel durations when side streams overlap).
   - **Unified-Memory Profiler Hazard**: Never attach `ncu` (Nsight Compute) to a live unified-memory server (e.g., 128 GB NVIDIA GB10) holding a large model—kernel replay backs up device memory into the shared pool and hangs the host OS. Run `ncu` only on standalone single-layer fixtures.
   - Calculate the theoretical wall-clock ceiling against physical memory bandwidth (e.g., GB10 = `273 GB/s`; decode matmuls already achieve `73–87%` of theoretical floor, leaving `<1.3×` headroom). Pre-commit to an end-to-end bar (`>= 3%` cold TTFT or decode throughput); if the Amdahl ceiling cannot clear the bar, do not write the kernel.
2. **Exactness First (Bit-Identical Default Paths)**:
   - Every optimization on the default path must preserve **exact greedy `token_sha256` and seeded sampled token IDs** across five invariants:
     1. `branch == main`
     2. `drafted == "draft": false` (speculative execution never alters output distribution)
     3. `concurrent == solo` (batching lanes never leaks cross-lane state or changes reduction order)
     4. `resumed (cached) == cold (fresh)`
     5. `TP rank 0 == rank k` (all ranks agree on control flow and sampled tokens)
   - Split-K, split-KV, and multi-row kernels **never accumulate via unordered `atomicAdd`**; partial tiles are merged in a fixed deterministic slice/chunk order. Any math-reordering or lossy optimization (e.g., FP8 KV, `gfx1201` BF16 WMMA 1-ULP difference, M5 NAX 10-bit probability truncation) must live behind an explicit opt-in (`--kv-cache fp8`, `--profile`, or `TF_*`).
3. **Served ABBA Receipts Decide, Microbenchmarks Do Not**:
   - All performance claims require mirrored `M1 -> B1 -> B2 -> M2` (or `M1 -> B0 -> B1 -> B1 -> B0 -> M2`) runs on fresh server boots with locked clocks, verified `/metrics` foreign-request counters (`0`), and strict noise rules (both branch runs must beat both `main` runs by `>1%`).
   - **Classic Proof (`docs/receipts/flashnext-readout-rows/README.md`)**: In an isolated `tf-cuda-test` microbenchmark on warm single-layer weights, `qmmf` prompt tiles beat row kernels by **2.6×** at 128 rows (`1.60 ms` vs `4.21 ms`). In live 16-stream served rounds streaming cold weights layer-by-layer, those exact tiles **lost**, and delaying the tile cut-over from `64` to `128` rows (`TF_FLASHNEXT_READOUT_ROWS=128`, baseline `94b90c9db6`) **increased 16-stream throughput by +7.1%** (`323.2 -> 346.4 tok/s`).

---

## 2. Dimension 1 — Native Zig Multi-Backend Kernel Engineering

### 2.1 CUDA (`sm_80`, `sm_86`, `sm_89`, `sm_90`, `sm_110`, `sm_120`, `sm_121` / GB10)
- **SM-Occupancy-Aware Small-M Prompt Tiles (`#4951`, `docs/optimization-ledger.md` rows 41 & 43, `zig/src/cuda/qmmf.md`)**:
  - *Problem*: Large `128×128` CTA tiles maximize operand reuse at large `M`, but for `17 <= M <= 128` (medium prompts, warm-cache suffixes, speculative verify trees) with `N=1024`, a `128×128` tile launches only **8 CTAs**, starving an 82-SM RTX 5090 Mobile (`sm_120`) or 170-SM RTX 5090 Desktop.
  - *Mechanism*: Dispatch a `16×128` FP8 prompt tile when `17 <= M <= 128`, expanding the grid from 8 CTAs to **16–64 CTAs** while preserving exact K-slice FP32 accumulation order. Also gate `128×128` BF16 `cp.async.bulk` prompt tiles (`98,432 B` dynamic shared memory for 3-stage `K64`, or `49,152 B` barrier-free `K32` when `SK=1`) to fire only when `blocks > 0.5 * num_sms` (e.g., `M >= 1025` for `N=324` HC-down on 48-SM GB10; `M >= 513` for `N=640`).
  - *Measured Delta*: **3.96×–4.11× kernel speedup** (`153–159 µs -> 38.1–38.7 µs` at `M=32,64,128`, byte-exact).
- **SM120 64×16 Prompt Tile & The IEEE Overflow FMA Trap (`docs/receipts/inkling2-sm120-prompt-64x16/README.md`)**:
  - *Mechanism*: Dedicated `64×16` prompt tile on RTX 5090 (`sm_120`) cut 128K cold TTFT from `29.993 s -> 28.438 s` (**−1.55 s**, `4,301.9 -> 4,537.1 tok/s`).
  - *Subtle Trap*: Fusing `a * b + acc` into FFMA turned two large finite BF16 operands whose standalone product overflows FP32 (`±Inf`) into a **finite** result when `acc` had opposite sign, violating Gate 1 non-finite parity against the staged reference. Fixed by rounding the product before accumulation where non-finite parity is required.
- **Blackwell PTX 9.2 Hardware FP4/FP8 Pair Instructions (`zig/kernels/cuda/common/fp_pairs.cuh`, `#1555`, `#1448`, `#2238`)**:
  - *Mechanism*: On `sm_120a`/`sm_121a`, replaces software LUT/shift unpacking with native PTX 9.2 `cvt.rn.f16x2.e2m1x2` / `fp4pair` and `fp8pair` instructions.
  - *Measured Delta*: **+4–5% kernel speedup** on 27B `prompt16` compute-bound FP4 tiles, but **0% (`failed` in ledger)** on decode FP8 block experts because decode was 100% memory-bandwidth bound.

### 2.2 HIP / ROCm (`gfx1030`, `gfx1100`, `gfx1151` Strix Halo, `gfx1201` RDNA4 R9700)
- **Zero-Bit-Exact INT8 WMMA for TFQ6 MoE Prefill (`b6baaf7145`, `731c6c1f1`, `3e498ea15`, `zig/kernels/hip/quant/tfq6_moe_wmma.hpp`, `tfq6_moe_wmma_v2.hpp`)**:
  - *Mechanism*: Quantizes activations to INT8 (`A8`) once and uses RDNA3/RDNA4 `16×16×16` INT8->INT32 WMMA instructions (`__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32`) with exact integer scale/zero-point reconstruction so the output is **0-bit exact** with scalar/dot paths. `v2` (`731c6c1f1`) adds 2×8 wave tiling with LDS staging and monotonic scratch allocation (`3e498ea15`).
  - *Resource Footprint & Delta*: **0 register spills, 0 scratch bytes**, `185 VGPRs` (gate/up) and `143 VGPRs` (down) on `gfx1151`; **+38.2% to +44.8% prefill tok/s** and **−27.6% to −30.9% TTFT** with identical `token_sha256`.
- **RDNA4 `gfx1201` BF16 WMMA Prefill Surge vs 1-ULP Decode Divergence (`57805d5f2`, `docs/receipts/gfx1201-flashnext-wmma-57805d5f2/README.md`, `zig/src/hip/tuning/gfx1201.zon`)**:
  - *Mechanism*: `zig/kernels/hip/tiles/wmma12_gemm.hpp` uses RDNA4 hardware BF16 WMMA on 4× Radeon AI PRO R9700 (`gfx1201`).
  - *Measured Delta*: Cold prefill jumped **+67.9%** at 512 tokens (`1,214 -> 2,038 tok/s`), **+44.3%** at 2K (`1,593 -> 2,299`), **+40.9%** at 8K (`1,530 -> 2,156`), and **+38.7%** at 32K (`1,428 -> 1,981`).
  - *Hardware Numerical Trap*: `gfx1201` BF16 WMMA internal accumulation differs from `v_dot2_f32_bf16` by **1 FP32 ULP**, shifting greedy token trajectories and regressing 1-stream code decode by **−6.2%** while helping 4-stream chat **+10.7%**. `gfx1201.zon` therefore keeps `dot2` for 1-row decode and gates non-exact WMMA tiles explicitly.
- **Shared KV Walk Across Drafted Verify Rows on HIP (`#4673`, `#3811`, `4699c1e7d`, ledger row 39)**:
  - *Mechanism*: During speculative tree/chain verification at long context (`>= 16,384` keys, `d=256` on `gfx1151`), multiple verify rows attend over the identical historical prefix. The kernel scores **2 query rows per key read** and weights **4 query rows per value read** while keeping per-row reduction order bit-identical. Crucially, **1-row non-drafted rounds bypass this kernel** to preserve higher single-row wave occupancy.
  - *Measured Delta*: Qwen3.5-35B-A3B at 131K–258K context gained **+0.96..+3.27%** (score half) + **+3.86..+6.94%** (value half); Qwen3.5-27B gained **+2.59..+5.11%** + **+0.43..+4.91%**.
- **HIP Stream Cancellation Drain Fix (`76aafcf2` -> `5429554e`, `docs/receipts/gfx1151-cancel-76aafcf2/README.md`)**:
  - *Mechanism*: Prevented cancelled prefill streams on `gfx1151` from enqueueing remaining unstarted chunk work before draining.
  - *Measured Delta*: Cut cancel-to-idle latency from **`4.720–4.744 s` to `0.032–0.042 s` (~130× faster)** and reduced the next short request's response time from `6.532 s` to `1.902 s`.

### 2.3 Metal (`M1`–`M5` NAX) & Apple Neural Engine (ANE)
- **Apple M5 NAX Tensor Ops & Safe-Integer Partial-Sum Guard (`zig/kernels/metal/nax.h`, `docs/receipts/dsv41-xmma-units/README.md`, `docs/recipes/m5-attention-precision.md`)**:
  - *Mechanism*: Uses Apple M5 `16×32×16` NAX matrix units instead of `8×8` `simdgroup_matrix`.
  - *Precision Traps*:
    1. For quantized integer dot products, NAX accumulators are exact **only up to a hardware partial-sum bound**—DeepSeek V4.1 bounds-checks the loop chunk size (0 mismatches across tens of millions of bounded sums; tens of thousands of mismatches once exceeded).
    2. In attention `P × V`, M5 NAX truncates softmax probabilities to **10 mantissa bits** unless routed to the opt-in FP32 FMA path.
- **Parallel MoE Router & Expert Deduplication on Metal (`#5471`, ledger row 42)**:
  - *Problem*: Flash Next TFQ3 routed 2–16 speculative decode rows serially inside a single 32-thread simdgroup and deduplicated active experts on a single lane.
  - *Mechanism*: Distributed multi-row routing across spare threadgroups of the preceding rotation kernel and parallelized expert deduplication (`fn_pw_dedup_par`) to 1 thread per expert slot.
  - *Measured Delta*: **−1.88 ms (−6.8%) round latency** and **+8.0% drafted decode tok/s** on M3 Ultra, bit-exact.
- **M1/M2 Register-Driven Threadgroup Ceiling Cliff (`docs/kernel-contract.md` Gate 5)**:
  - On Apple M1/M2 GPUs, `maxTotalThreadsPerThreadgroup` shrinks dynamically as per-thread register allocation grows (`simd_qmm_bits` 8-bit tiles cap at **224 threads**, row projections at **512 threads** instead of 1024), causing silent runtime dispatch failures on M1/M2 for kernels tested only on M3/M4 unless verified offline with `xcrun metal` target compilation.
- **Apple ANE Column-Split Offload — Negative/Marginal Crossover (`4fef6fb89` vs `bf1a2eb22`, `docs/receipts/qwen35-ane-share-m1-ultra/README.md`, `zig/src/accel/ane.zig`)**:
  - *Experiment*: Split `TF_ANE_COLUMNS=2048` of Qwen3.5 prompt `gate`/`up` projections onto the Apple Neural Engine via IOSurface while the GPU computed the remaining columns.
  - *Result*: **Slower** at 2,571 tokens (`1.506 -> 1.535 s` TTFT), barely broke even at 9,013 tokens (`6.33 -> 6.24 s`, −1.4%), **regressed TTFT by +75%** at `5,632` columns (ANE queueing + IOSurface conversion bottleneck), and **drifted greedy tokens on 2/4 prompts** because ANE computes in FP16 while Metal uses BF16/FP32. Kept strictly opt-in (`TF_ANE_COLUMNS=0` default).

### 2.4 Vulkan (`zig/kernels/vulkan/`, `zig/src/vulkan/commands.zig`, M1/M2 Linux Mesa Honeykrisp)
- **32-Column Repacked Q4 Tiles (`6080bbef5` `qmm_q4_vec4.comp`, `1672502d4` `qmm_q4_tile.comp`, `docs/receipts/vulkan-qmm-tile-m1/README.md`)**:
  - *Mechanism*: Repacks weights, scales, and biases at load into contiguous 32-column tiles so 16 threads per tile issue coalesced `vec4`/`uvec4` loads for columns `sub` and `sub + 16` (~320 MB extra RAM for untied/repacked LM head copy, padded at last partial tile to pass contract shape gates).
  - *Measured Delta*: Qwen3.5-2B wall times dropped **`11.8 -> 8.4 s` (−28.6%)**, **`26.9 -> 12.2 s` (−54.4%)**, and **`76.9 -> 25.8 s` (−66.8%, 3.0× speedup)** with identical logit digests.
- **4-Row Multi-Row Prompt Shader vs 8-Row Spill Cliff (`7ef716e5c`, `qmm_q4_tile_rows.comp`, `docs/receipts/vulkan-qmm-tile-rows-m1/README.md`)**:
  - *Mechanism*: Computing `4 rows × 2 cols` per thread for prompt chunks `>= 4` rows improved runtimes by **3.8% (`3.4 -> 3.3 s`)**, **11.9% (`9.9 -> 8.7 s`)**, and **14.8% (`32.3 -> 27.5 s`)**. Pushing to **8 rows/thread regressed performance by −4.8% to −7.6%** due to register spilling in Honeykrisp NIR->AIR compilation.
- **Open Command-Buffer Submit Batching (`f176c9f52`, `5ae670ddf`, `docs/receipts/vulkan-submit-batch-m1/README.md`)**:
  - *Problem*: 64 decode steps executed **31,104 Vulkan dispatches** (~19,000 tiny `~100 µs` kernels); per-dispatch `vkQueueSubmit` dominated wall time.
  - *Mechanism*: Keep a command buffer open across compute dispatches, inserting pipeline barriers between dependent dispatches and flushing `vkQueueSubmit` every **128 dispatches** or immediately before host transfers/fills.
  - *Measured Delta*: Cut wall times **`8.0 -> 3.4 s` (−57.8%, 2.35× faster)**, **`15.1 -> 9.9 s` (−34.1%)**, and **`38.7 -> 32.3 s` (−16.6%)**.
- **Barrier Hazard Narrowing Bug & Marginal Gain (`5525f787b`, `docs/receipts/vulkan-barrier-hazards-m1/README.md`)**:
  - Narrowing `ALL_COMMANDS` barriers to `COMPUTE_SHADER_BIT` (`SHADER_WRITE -> SHADER_READ|WRITE`) initially **corrupted greedy logits** because `greedy.zig` recorded directly via `Pipeline.record` without calling `Commands.sync` before host readback. Once fixed, net M1 gains were only `2.3–5.9%` after submit batching had already removed submission stalls.

### 2.5 Intel XPU (Arc Pro B70 / `Xe2 BMG-G31`)
- **SIMD16 Cross-Head `exp` Packing with Exhaustive $2^{32}$ Proof (`38a69cd74`, `2aa76b383`, `zig/kernels/xpu/qwen27/decode.cl:142-145`, `docs/receipts/xpu-qwen27-attn-exp/README.md`)**:
  - *Mechanism*: In GQA decode (`6` query heads per KV head), each lane previously issued 12 scalar `exp()` calls (`exp(m - mn)` and `exp(sc - mn)` per head). Packing `m - mn` into subgroup lanes `0..5` and `sc - mn` into lanes `8..13`, calling **one 16-wide vector `exp`**, and distributing results via `sub_group_broadcast` cut transcendental issue by 12×.
  - *Verification & Delta*: Verified across **all $2^{32}$ IEEE-754 float32 bit patterns** on IGC `2.41.5` (**0 mismatches** between scalar and SIMD16 `exp`). Gained **+1.3% (8K)**, **+3.0% (29K)**, and **+4.9% (121K)** drafted decode throughput.
- **L2-Hot KV Slice Grid Ordering (`9952ca533`, `#2595`, `docs/receipts/xpu-qwen27-attn-grid-order/README.md`)**:
  - *Mechanism*: Flipped `attn_decode` NDRange dispatch order from `(slices, heads, rows)` to `(rows, heads, slices)` so consecutive workgroups execute all speculative verify rows for the **same KV cache slice** while that slice resides in Xe2 L2 cache.
  - *Measured Delta*: Drafted decode rose **`85.1 -> 90.1 tok/s` (+6%)** at 8K, **`37.3 -> 45.9 tok/s` (+23%)** at 32K, and **`11.4 -> 15.1 tok/s` (+33%)** at 131K context! *(Caveat: with `XPU_KV_INT8=1`, 2–4% slower below 12K where slices already fit cache, faster above 12K.)*
- **16-Subgroup Split-KV Merge Geometry (`8a1302e10`, `e8acff2b1`, `docs/receipts/xpu-qwen27-attn-merge/README.md`)**:
  - *Mechanism*: Expanded `attn_merge` from 1 subgroup per `(head, row)` to 16 cooperating subgroups per head while merging in deterministic slice index order.
  - *Measured Delta*: 121K plain decode jumped **`13.81 -> 19.31 tok/s` (+39.8% BF16 KV)** and **`14.61 -> 20.77 tok/s` (+42.2% INT8 KV)**.
- **Device-Side Sampled Top-K (`2a00e2ced`, `3c29352e8`, `docs/receipts/xpu-qwen27-sampled-topk/README.md`)**:
  - *Mechanism*: Two-stage `topk_part` + `topk_merge` on XPU reduces `248,320` vocabulary logits per verify row on-card (`top_k <= 64` + explicit non-finite flag) instead of PCIe-copying `~0.5–1.0 MB/row` to host.

### 2.6 Qualcomm Hexagon CDSP (`zig/kernels/hexagon/`, `zig/tests/hexagon/sdk/README.md`)
- Executes HVX/scalar kernels on VENTUNO Q CDSP via FastRPC (Hexagon SDK 6.7 / Tools 21), enforcing strict ascending-index FP32 accumulation in `rms_kernel.c` and half-scale `Q4_0` dot products in `qproj_kernel.c` so batched multi-call FastRPC dispatches match single-call execution byte-for-byte.

---

## 3. Dimension 2 — Quantization, Matmul Tiles & Readout Kernels

### 3.1 Quantization Formats & Metadata Compression (`docs/quantization.md`, `docs/exlr8.md`)
| Format | Bit-Level / Algorithmic Innovation | Measured Win & Hardware Scope |
|---|---|---|
| **Affine Scale-Pair Index** (`core/scale_pairs.zig`, `#2760`, `#2805`, ledger row 28) | Group-32 affine 4-bit stores BF16 `(scale, bias)` per 32 weights (`4 B / 16 B` = **20% metadata overhead**), yet projections contain `< 65,536` unique `(scale, bias)` pairs. Deduplicates into a per-tensor 16-bit index table. | Qwen3.8-Flash-Next 4-bit resident RAM **`76.61 -> 69.42 GiB` (−7.19 GiB)**, cold load **`162.7 -> 108.7 s` (−33%)**, decode **+2.8% to +3.2%**. |
| **NVFP4 `csf0_v1` + `NVFP4_NZ5`** (`docs/quantization.md`, `fp_pairs.cuh`) | Compresses block-32 E4M3 scales into an 8-bit row base + 4-bit group offset (`base + offset <= 0x7E`), halving scale metadata. `NVFP4_NZ5` repurposes E2M1 negative zero (`0b1000 = -0.0`) to represent exact **`+5.0`**, extending dynamic range without extra bits. | Lossless scale compression + extended tail representation for `nvfp4_experts32.cu`. |
| **TFQ3 MLX-8 Group-32** (`docs/receipts/flashnext-tfq3-mlx8-g32/`) | 3-bit affine/trellis-free group-32 packing with SIMD bit-unpacking on Metal/CUDA/HIP for ultra-large MoEs fitting single-box unified RAM. | Fits 80B–400B-class MoEs in 32–192 GiB unified memory at 73–87% bandwidth efficiency. |
| **EXL3 / EXLR8 v2 & v4** (`docs/exlr8.md`, `8eb95ea22`, `19f06dc5a`, `36532eb7d`) | Supports all 8 trellis codebooks (`mcg`, `mul1`, `pmcgx`, `pmul1x` + `-f16`), widths `K0.5`–`K6`, Fast Walsh-Hadamard Transform (`fwht128`), dynamic per-unit widths, and checksum-verified `qheal` scale overlays. | On RTX 5090 (`sm_120`, 170 SMs): `FIXED_K2=8` narrow 32/64-col grouped decode (gated on **`sm_count >= 96`** so 48-SM GB10 keeps 128-col tiles!) + 8-warp fused `gate+up` Hadamard `rot_in` + 32-row 4-bit `mul1` prompt GEMM gave **+3.26% short decode** (`162.23 -> 167.51 tok/s`), **+5.36% long-context decode**, and **−10% to −17% TTFT** (`0.2219 -> 0.1840 s` at 2.4K tokens), 100% bit-exact (`cuda-exl3-mul1-prompt-k8/`). |
| **FitQ & LoRA-Fold Discipline** (`docs/quantization.md`, `fitq_golden/`) | Enforces quantizing `(W_base + B @ A)` directly from BF16 master weights rather than dequantizing 4-bit weights to fold LoRA (eliminates double-quantization floor). | Preserves perplexity and calibration golden hashes across multi-adapter builds. |

> **EXL3 Vectorized Load Drift Lesson (`19f06dc5a`)**: An attempted `uint2` (64-bit) vectorized load/store optimization in `tf_exl3_experts_rot_in` had to be reverted in `19f06dc5a` because subtle alignment/codegen changes caused token drift; meanwhile, the 8-warp fused `gate+up` Hadamard kernel (reading `x` once for both projections, 16× fewer CTAs) stayed 100% bit-exact and kept the full speedup.

### 3.2 Fused Split-K, Hyper-Connection Readout & Vocabulary Head Kernels
- **Cluster-Order Fused Split-K (`4df765a1c8`, `TF_FLASHNEXT_FUSED_SPLIT=1`, `docs/receipts/flashnext-fused-split/README.md`)**:
  - *Mechanism*: For `qmmf` split-K lane matmuls with `N >= 2048` and `M < 256`, instead of launching a cluster reduction + partial-sum buffer, one CTA per 64-column tile computes and adds its `K` slices **in the exact ascending slice order of the cluster kernel**.
  - *Measured Delta*: Eliminates partial-sum global memory traffic and buffer allocation; **14/22 concurrent decode cells faster** (up to **+1.8%** at 6–8 streams on GB10: `371.7 -> 377.8 tok/s` code, `255.7 -> 260.4 tok/s` chat), 0 slower, bit-for-byte identical to cluster split-K across all 16 contract shapes.
- **3-Launch Fused 4-Stream Gated Residual (`GR` / `HC`-named) Readout (`ee13555c8e`, `TF_FLASHNEXT_READOUT_FUSED=1`, `docs/receipts/flashnext-readout-fused/README.md`)**:
  - *Mechanism*: On `Qwen3.8-Flash-Next` (which uses 4-stream Gated Residual `GR` rather than Sinkhorn `mHC`, despite `hc` kernel naming), collapses 5-launch BF16 4-stream readout (`input_mix_weight_down [320, 10240]` + norms + `input_mix_weight_up [10240, 320]` + 4-stream mix) into **3 launches** for `M >= 768` rows by forming RMS-normed rows in shared memory inside `fn_hcn_down` and fusing norm + 4-stream mixing into `fn_hcn_up3`'s epilogue. (Gated at `M >= 768` because at `M = 256` the fused kernel is slower: `251.7 µs` vs `224.3 µs`, whereas at `M = 3072` it cuts latency **40%**: `2,196.1 µs -> 1,315.5 µs`.)
  - *Measured Delta*: Cold TTFT **−2.8% to −3.6% faster** across 2.5K–64K prompts on GB10 (`32.95 -> 31.95 s` at 64K), default ON.
- **Pooled Multi-Stream N-Gram Early Gather (`05e319fca3`, `TF_FLASHNEXT_GATHER_EARLY=1`, `docs/receipts/flashnext-gather-early/README.md`)**:
  - *Mechanism*: Replaces `S` per-stream n-gram embedding gather launches per shared decode round with **one pooled gather launch** across all active streams.
  - *Measured Delta*: Scales cleanly with concurrency on GB10: **+1.32% (4 streams)**, **+1.77% (6 streams)**, **+2.10% (8 streams)**, 528/528 greedy replies bit-identical.
- **TP=2 Sharded Vocabulary Head Greedy Argmax (`b00f466b1`, `195de0a89`, `7a3124586`, `docs/receipts/ernie55-draw-halves-d8a5120d/perf-receipt.json`)**:
  - *Mechanism*: On ERNIE 5.5 at TP=2, instead of all-gathering hidden states or full vocabulary logits across ranks, each rank projects its **half of the vocabulary head**, computes local `(max_logit, argmax_id)` per verify-window row on-device, exchanges only scalar `(val, idx)` pairs across RoCE, and reads back the entire verify window once.
  - *Measured Delta*: **+5.22% end-to-end decode throughput** (`14.13 -> 14.87 tok/s`) on 2× GB10 with identical token SHA-256.

---

## 4. Dimension 3 — Concurrent Lane Core & Speculative Drafting

### 4.1 Multi-Lane Round Sharing (`zig/src/core/lanes/`, `lane_host.zig`)
- Active requests occupy bounded lane slots (`--parallel P`). Rather than fixed continuous-batching tensor padding, TensorFold packs variable-width per-lane row windows (`1` row for plain decode, `1 + D` rows for MTP chains, or `W` tree nodes for DFlash2) into a single **shared round** through dense/MoE weights while maintaining per-lane KV arenas, RNG seeds `(seed, token_position)`, and exact solo-equivalent reduction order (`concurrent == solo` verified on every benchmark via `--alone`).

### 4.2 MTP & Tree Drafter Optimizations
- **`affine4` Quantized MTP Draft Head (`TF_FLASHNEXT_DRAFT_HEAD=affine4`, `docs/receipts/flashnext-draft-head/README.md`)**:
  - *Problem*: Even when the backbone is 4-bit, keeping the 79,591-row × 2,560-col MTP draft vocabulary head in BF16 (`407.5 MB`) bandwidth-starves every draft step.
  - *Mechanism*: Fits group-32 4-bit affine `(scale, bias)` at model load (`0.625 B/weight`, shrinking the draft head by **267 MiB**). Because speculative verification uses the unmodified target LM head (`rejection sampling` / exact greedy check), quantizing the *drafter* head **cannot corrupt target distribution**—and empirically even slightly *improved* greedy acceptance (`0.679 -> 0.697`)!
  - *Measured Delta*: **+16.4% single-stream code decode**, **+9.0%–9.5% single-stream chat/T=1**, and **+4.4% to +9.3% 4–8 stream decode** across all 40 ABBA cells on GB10 (0 slower). Promoted to default.
- **On-Load MXFP8 Recoding of BF16 MTP Linear Layers (`b43b10f46d`, `TF_FLASHNEXT_MTP_WEIGHTS=mxfp8`, `docs/receipts/flashnext-mtp-weights/README.md`)**:
  - *Mechanism*: Converts `135 MiB` of BF16 MTP attention/MLP linears to MXFP8 at load time while deliberately leaving the `34 MiB` fusion projections (`fc_embedding`, `fc_hidden`) and shared expert as stored.
  - *Measured Delta*: **22 of 32 concurrent decode cells faster, 10 level, 0 slower** on GB10 while saving ~70 MiB resident memory.
- **Including `T > 0` Sampled Streams in Batched MTP Head Passes (`TF_FLASHNEXT_SAMPLED_HEADS=1`, `docs/receipts/flashnext-cuda-sampled-heads/README.md`)**:
  - *Problem*: Previously, `cuda_lanes_draft.zig` excluded `temperature > 0` lanes from the shared batched MTP head pass, forcing `T > 0` lanes to run serial 1-row MTP forwards!
  - *Mechanism*: Admits `T > 0` lanes into the shared MTP matmul; after the shared argmax readback, sampled lanes download their draft score row and draw on the host using their deterministic `(seed, position)` PRNG state.
  - *Measured Delta*: **`+15% to +24%` aggregate sampled decode throughput at 4–5 streams** (`107.4 -> 132.8 tok/s` code `T=1`; `87.0 -> 103.4 tok/s` chat `T=1`) and **`+6% to +7%` at 2 streams**, with `0` mismatches against lone/serial runs.
- **Boot Self-Checked 48-Row N-Gram Copy Window (`a13efbe9d9`, `TF_FLASHNEXT_WINDOW_CHECK=1`, `docs/receipts/flashnext-copy-window/README.md`)**:
  - *Mechanism*: At server boot, runs a synthetic 1176-row sweep (`widths 1..48`) verifying `fn_gdn_front_log` and `fn_gdn_rows_late` against 1-token steps on the live GPU/driver; if all 1176 rows match byte-for-byte, widens solo n-gram copy speculation from `32` to **`48` rows** (`+0.03 GiB/stream` scratch, isolated via `e.alone` so multi-stream rounds are untouched).
  - *Measured Delta*: Verbatim and single-word-edit copy workloads jumped **`256.1 -> 296.0 tok/s` (+15.6%)** and **`248.0 -> 287.9 tok/s` (+16.1%)**, raising tokens/round from `23.27 -> 28.44`.
- **Context-Priced Adaptive Speculative Tree Width (`docs/receipts/xpu-qwen27-lone-tree-width/README.md`)**:
  - *Problem*: On Intel Arc Pro B70 (`Xe2`), a fixed 15-token speculative verify tree excels at short context (`127 tok/s` vs `85 tok/s` for width-3) because weight reads dominate, **but collapses by 51% at 121K context (`13.12 tok/s` vs `26.89 tok/s`)** because attention KV reads scale per verify node unless shared!
  - *Mechanism*: Dynamically prices verify tree width as a function of live KV sequence length, retaining `127 tok/s` at short context and recovering **`+6.17%` over fixed-3 at 121K context**.

---

## 5. Dimension 4 — KV Cache Architecture, Memory Tiering & Storage Streaming

### 5.1 Paged KV, Live-Half State Elision & Cross-Stream Index Sharing
- **Byte-Exact Admission Ledger (`zig/src/native/cuda_memory.zig`, `parked_pages.zig`)**:
  - Before accepting `--parallel P --context C`, TensorFold computes exact byte totals for weights, scratch (`Scratch.bytes`), per-lane KV + recurrent state, and OS reserve, refusing impossible configurations at startup with an actionable suggestion (`--parallel 8 needs 33.10 GiB ... serve --parallel 6, or lower --context`). On Linux unified-memory systems (GB10), `parked_pages.zig` parses `/proc/zoneinfo` per-CPU free page lists to reclaim **~1.0 GiB** of free RAM hidden from `/proc/meminfo`'s `MemAvailable`.
- **Double-Buffered Recurrent State Dead-Half Elision (`d3e06e76`, `TF_GLM_KV_LIVE_HALF=1`, `docs/receipts/glm-kv-live-half-d3e06e76/README.md`)**:
  - *Insight*: Hybrid linear-attention/recurrent models (e.g., GLM-5.3-Flash KDA layers, Qwen3.8 GDN) ping-pong a double-buffered FP32 state `rec[2][layers][heads][128][128]` (`cur` -> `1 - cur`). When snapshotting a prefix into the host/disk prompt cache at a window boundary, **nothing ever reads `1 - cur` (the dead half) upon restore**.
  - *Mechanism*: Splits the snapshot scatter/gather plan around the dead half using the saved parity bit, cutting **68 MiB per rank per cached turn** (`34 layers × 32 heads × 128 × 128 × 4 B = 71.3 MB`)—**−21.6% to −22.5% total prompt-cache footprint** across 9-turn sessions with 100% identical token hashes and partial-accept speculative replay.
- **Cross-Stream Shared DSA Index Scoring (`1ed0204b8a`, `a87ad93698`, `TF_GLM_INDEX_SHARE=1`, `docs/receipts/glm-index-share-1ed0204b/README.md`)**:
  - *Mechanism*: When `>= 2` concurrent decode streams share an identical cached prefix in their page tables, launches `glm_index_scores` **once** across the shared prefix pools for the entire run of streams instead of once per stream.
  - *Measured Delta*: At `1,040,384`-token (1M) prefix on 4× GB10 (TP=4), decode step time dropped **`61.17 -> 51.88 ms` (−15.3%)** at 4 streams and **`98.47 -> 76.56 ms` (−22.2% / −22.7%)** at 8 streams (`88.0 -> 79.0 ms`, **−10.2%** at TP=2, 4 streams), bit-identical.
- **Multi-Tier KV Cache Rewind Deduplication (`kv-tier-rewind-dedup`, `sessions/disk.zig`)**:
  - Content-addressed `.blk` KV blocks and `.st` recurrent state files deduplicate prefix pages across device pool, pinned host RAM (`TF_GLM_HOST_CACHE`), and NVMe disk (`--prompt-cache-disk`), avoiding redundant writebacks when conversations rewind, branch, or retry.

### 5.2 Prefill Chunking, Foreground Yield & Unread Chunk Early-Exit
- **Concurrent Prefill Chunk Doubling (`052e72a9c3`, `docs/receipts/flashnext-prompt-chunk3072/README.md`)**:
  - *Mechanism*: Raised Flash Next's concurrent prompt chunk size (used when another lane is decoding; solo already uses `8,192`) from `1,536` to **`3,072` rows** (+0.79 GiB scratch).
  - *Measured Delta*: Halving chunk passes pushed projections deeper into compute-efficient tiles, cutting cold TTFT **−6.4% to −9.8% idle** and **−12.2% to −17.2% alongside 3 active decoders (`load3`)** (`37.65 -> 32.78 s` at 64K; `1.27 -> 1.05 s` at 2K) with **0.0% impact on concurrent decode ITL/tok/s**.
- **Foreground Yield with Prefix Preservation (`93a2e93ec`, `docs/receipts/qwen35-warm-prefill-20261111/README.md`)**:
  - *Mechanism*: Between prefill chunks, `cuda_prefill.chunk` polls `stream.yields()`. If foreground interactive work arrives during background warm prefill, it immediately saves the completed chunk boundary via `keepInterruptedPrefill(f.at)` and returns `error.Yielded` without starting another chunk (`2.576 s` cold -> `0.163 s` warm continuation).
- **Unread Non-Final Prompt Chunk Early-Exit (`4a7a7f127` `#2941`, `39e33dd33` `#2432`, `docs/receipts/qwen-unread-chunks-2941/README.md`, `prompt-tail-gemma-nemo/README.md`)**:
  - *Insight*: For any non-final prompt chunk (`chunk_end < prompt_len`), if `prompt_logprobs` is off and no MTP/drafter taps the final layer, **nothing ever reads the last layer's post-attention MLP, final RMSNorm, or LM head outputs**—only its KV/rotary/recurrent state writes matter!
  - *Subtle Drafter Interaction*: Nemotron's MTP head consumes final-layer hidden states on every prompt token (`unread = false`, 0% gain), whereas **Gemma 4's DFlash drafter taps intermediate layers `[1, 12, 23, 35, 46, 57]` of 60**, leaving layer 59 unread even with drafting enabled!
  - *Measured Delta*: Cold TTFT **−3.88%** at 32K (and **−9.2% to −11.7%** at 2K drafted) on Gemma 4 31B, **−2.31%** at 32K on Nemotron (`--no-drafts`), and **−28.4 ms** at 32K on Qwen3.6-35B-A3B, with SHA-256-verified identical `.st` and `.blk` disk cache snapshots.

### 5.3 Out-of-Core SSD Streaming (FSR) & High-Throughput Storage I/O
- **Fluid Subgraph Residency (`docs/design/fluid-subgraph-residency.md`, `e396771fb4`, `docs/receipts/flashnext-ssd-3667/README.md`)**:
  - *Architecture*: Runs MoEs larger than RAM with **zero arithmetic approximation** using a persistent expert-to-slot address map (never rebuilding compact weight tables per token), **CLOCK second-chance eviction** protecting the entire multi-row window's expert union via GPU-completion leases, cache-bypassing reads, deduplicated SSD PLE row staging (`--ple-on-ssd`), and **C3 next-layer router forecasting** from current hidden state into idle evictable slots.
  - *Measured Delta*: On a 32 GiB Mac (`--ssd-experts 4 --ple-on-ssd`) running 70B+-class Qwen3.8-Flash-Next, SSD acceleration boosted **decode throughput +84.8% (`3.29 -> 6.08 tok/s`, wall `80.36 -> 44.37 s`)** and **16K prefill +9.9% (`316.2 -> 347.7 tok/s`)**, 256/256 tokens bit-identical.
- **Linux Storage I/O Rules (`direct_io.zig`, `408e537ad` `disk_uring.zig`, `#1884`, `docs/optimization-ledger.md`)**:
  1. **Coalesce NVMe Read Spans**: Strided `8 KiB` `pread`s achieve only `640 MB/s` vs `4.7 GB/s` for `8 MiB` spans (**7.4× slower per byte**).
  2. **`O_DIRECT` + 16-Thread Prefetch + `POSIX_FADV_DONTNEED`**: Bypassing OS page cache (`direct_io.zig`) cut GLM cold load `74 -> 43.5 s` (−41% to −53%) while preventing page-cache thrashing on unified-memory hosts.
  3. **Batched `io_uring` Fixed-Buffer Reads (`408e537ad`)**: Submitting 32× `1 MiB` `O_DIRECT` session-state chunk reads to a single `io_uring` with registered fixed buffers overlapped NVMe queue depth with CPU SHA-256 verification, tripling throughput from **`2,637 MB/s -> 7,808 MB/s` (3.0×)** on M1 Max Linux.

---

## 6. Dimension 5 — Host-Device Sync, Launch Overhead & Multi-Rank Fabric

### 6.1 CUDA Programmatic Dependent Launch (PDL) & The `__restrict__` Stale-Cache Trap
- **Mechanism (`60e67379`, `#3652`, `docs/receipts/glm-decode-pdl-60e67379/`, ledger row 35)**:
  - On Hopper/Blackwell (`sm_90+`, `sm_120`, `sm_121`), `cuLaunchKernelEx` with Programmatic Dependent Launch fires kernel $K_{i+1}$ while $K_i$ is still in its epilogue/tail wave. In `qmmf` decode projections, CTAs immediately begin streaming **immutable quantized weights** from DRAM *before* executing `griddepcontrol.wait` (`cudaGridDependencySynchronize()`), stalling only right before reading $K_i$'s activation buffer!
  - *Measured Delta*: **+6.8% plain decode (`24.50 -> 26.15 tok/s`)**, **−6.3% median ITL**, **+4.0% drafted decode**, and **+4.6% 4-stream throughput** on 2× GB10 TP=2.
- **CRITICAL HARDWARE/COMPILER TRAP (`check-pdl-loads`)**:
  - Marking predecessor-written activation pointers `const __restrict__` caused `ptxas` to emit non-coherent **`ld.global.nc` (read-only texture/constant cache)** loads AND **hoist them above `griddepcontrol.wait`** across 12 kernels! Pre-launched CTAs read stale L1/NC cache lines before $K_i$'s `griddepcontrol.launch_dependents` flushed writes, silently corrupting long-prompt outputs!
  - *Permanent Fix*: Strip `__restrict__` from all cross-kernel activation pointers under PDL so `ptxas` emits coherent `ld.global` ordered after `griddepcontrol.wait`, enforced in CI by a static SASS disassembler gate (`zig build check-pdl-loads`).

### 6.2 First-Token Latency Handoff Trade-Off (`fd306e82`, `docs/receipts/qwen-cuda-first-token/README.md`)
- Emitting the committed first token over SSE *before* preparing the initial DFlash2 speculative draft cut loaded short-prompt TTFT by **−0.77% to −9.77%** (`131.9 -> 119.1 ms` at 1 stream), **but** shifted speculative preparation into the decode window, slightly lengthening total completion on 1-stream chat (+2.23%). Documented transparently as a pure UX TTFT vs E2E completion trade-off rather than free compute.

### 6.3 Multi-Rank Tensor Parallelism (TP=2 / TP=4) Fabric Engineering
- **MoE Prompt Reduce-Scatter by Rows Instead of All-Reduce (`#2977`)**:
  - Splitting post-MoE prompt activations by row shard via reduce-scatter rather than full all-reduce cut inter-node fabric bytes from **`5.81 MiB/tok -> 3.43 MiB/tok` (−41%)**, accelerating TP=2 cold prefill by **+26.5% to +33.9%**.
- **Hybrid Spin-Then-Block Control Poll (`#2971`)**:
  - Spinning at `50 µs` intervals for `50 ms` on inter-rank control sockets before falling back to OS blocking syscall sleep eliminated kernel wake-up jitter during concurrent bursts, adding **+3.7% to +4.7% 4-stream decode**.
- **macOS Thunderbolt 5 RDMA Thread QoS (`MCDMA_FABRIC_QOS=1`, `docs/speed-up-mode.md`)**:
  - Elevating the TB5 MCDMA fabric polling thread to `QOS_CLASS_USER_INTERACTIVE` prevented macOS scheduler demotion under CPU load, restoring TP decode from **`65 tok/s -> 105 tok/s` (+61.5%)**.
- **HIP Staged TCP Proxy Thread (`e0378087`, `954e82dfa`, `docs/receipts/tp-hip-device-954e82df/README.md`)**:
  - Fixed a subtle multi-stream HIP bug where staging collective buffers on a caller stream `>= 16 KiB` raced or hung across streams; isolating device-to-host staging on a dedicated proxy stream + fail-fast peer-death detection (`PeerFailed` in `0.124 s` on `SIGKILL`) achieved clean bit-exact HIP TP collectives.

---

## 7. Dimension 6 — The 5-Gate Kernel Contract, Compiler Forensics & Negative Results

### 7.1 The 5-Gate Qualification Harness (`zig/src/core/contract/contract.zig`, `gates.zig`, `limits.zig`)
Every registered GPU kernel across CUDA, HIP, Metal, Vulkan, and XPU must pass 5 automated gates—**and every gate runs against planted buggy "control" kernels that MUST fail ("go red")** so a broken test harness can never silently pass:
1. **Gate 1 — Non-Finite Class Parity**: Injects `±Inf`, quiet/signaling `NaN`, `-0.0`, and subnormals; verifies output finiteness class matches the reference element-for-element (catches FMA overflow cancellation and fast-math flags).
2. **Gate 2 — 5-Run Determinism, Canary Guards & Aliasing**: Runs 5× back-to-back requiring byte-equality (catches uninitialized shared memory and atomic race conditions), checks `canary` guard bands before/after output slices for OOB writes, and tests in-place `out == in` aliasing when declared.
3. **Gate 3 — Served Shapes, `tile ± step` Ragged Edges & Byte-Exact `replaces`**: Tests real model dimensions plus `tile - 1` and `tile + 1` tails against either an **FP64 reference** bounded by Higham's $\gamma(d, u) = \frac{d \cdot u}{1 - d \cdot u}$ or **0-byte-diff equality** against the predecessor kernel (`replaces`).
4. **Gate 4 — Catastrophic Cancellation Accumulator Stress**: Feeds $2^{20}..2^{24}$ cancelling integer sequences that **mathematically require FP32 accumulation**; verifies via host simulation that an accidental FP16/BF16 accumulator fails error bounds by `>= 100×`.
5. **Gate 5 — Static Binary Compiler Resource Audit (`cubin.zig`, `hsaco.zig`, `zeinfo.zig`, Metal target compile)**: Parses compiled ELF `.nv.info` (registers, static/dynamic SMEM across `sm_80..sm_121`), AMDGPU `.note` (VGPRs, SGPRs, scratch/spill bytes), Intel `.ze_info` (GRF count, spill size), and Apple M1–M4 `maxTotalThreadsPerThreadgroup`, failing CI if compiler upgrades or header edits cause unexpected register bloat or spills.

### 7.2 Hardware Reverse-Engineering & Compiler Non-Determinism Discoveries
- **Bit-Accurate Intel Xe2 DPAS Simulator (`zig/src/core/contract/xe2_dpas.zig:1-75, 224-290`)**:
  - Reverse-engineered Battlemage `Xe2` systolic DPAS arithmetic on silicon: groups of 4 BF16/FP16 products (or 2 TF32 products with 10-bit truncated mantissa) align into a **floored 27-bit mantissa window** anchored to `max(exp_group, exp_running_sum)` (when running sum `!= 0`), accumulate, add the prior accumulator last with RNE, and canonicalize NaNs to `0xffc00000`—validated against **17 planted hardware-model faults**.
- **`nvcc` ASLR PTX/SASS Non-Determinism (`docs/receipts/lfm-cuda-sass-fad7e142/README.md`, `docs/recipes/cuda-sass-identity.md`)**:
  - On `aarch64` Linux (GB10) with OS Address Space Layout Randomization (ASLR) active, `nvcc` `13.0.88` and `13.3.73` **non-deterministically emitted different PTX and SASS** for identical source (`tf_moe_router_tiles` in `router_tiles.cuh`) in **8/100 `sm_80` compiles** (`193/199/200` regs vs normal `182`) and **9/50 `sm_86` compiles** (`238` regs)! TensorFold builds release/receipt fatbins under **`setarch -R`** (disabling ASLR for compiler pointer-hashed internal maps) and diffs SASS instructions + scheduling words across all untouched kernels.

### 7.3 Comprehensive Negative Results & Traps Catalog (`docs/optimization-ledger.md` & Receipts)
| Experiment / PR / Commit | Hypothesis | Measured Outcome | Root Cause / Transferable Lesson |
|---|---|---|---|
| **CUDA PDL + `__restrict__`** (`#3652`, `60e67379`) | Annotate activation inputs `__restrict__` under PDL | **Silent long-prompt corruption** | `ptxas` emitted `ld.global.nc` and hoisted loads *above* `griddepcontrol.wait`, reading stale cache lines before predecessor finished. |
| **L2 Side-Stream Weight Prefetch** (`#2014`) | Prefetch next-layer weights into L2 on a secondary CUDA stream | **−3.5% throughput loss** (Qwen/Nemotron) | Decode already saturates 73–87% DRAM BW; prefetch stream stole DRAM cycles & evicted live activations/KV from L2. |
| **HIP 3–4 Row Fused Kernel** (`#3305`) | Speed up 3–4 row decode matmuls on HIP (+3.4–5.9% 1-stream kernel win) | **−2.3% to −3.2% 2-stream serving regression** | Cheaper 3–4 row timing shifted the adaptive speculative draft-depth controller (`3.08 -> 2.98 tok/chunk`), hurting end-to-end acceptance! |
| **`gfx1201` BF16 WMMA on Decode** (`57805d5f2`) | Use RDNA4 BF16 WMMA everywhere (+67.9% prefill win) | **−6.2% 1-stream code decode + greedy token drift** | 1-ULP difference vs `dot2` altered greedy token path and hurt 1-row wave efficiency; restrict to prefill / opt-in. |
| **Blackwell `fp8pair` on Block Experts** (`#2238`) | Replace software FP8 unpack with PTX 9.2 `fp8pair` | **0.0% decode change (`failed`)** | Kernel was 100% DRAM bandwidth bound; saving ALU unpack instructions inside memory stalls saves zero wall time. |
| **HIP Small-Kernel Glue Fusion** (`#1603`, `450d5d818`) | Fuse small norm/rope/residual kernels on HIP | **`< 2%` server delta (`failed`)** | Total glue kernel union was `< 4%` of round time; launch overhead was already hidden behind async queue depth. |
| **MoE Empty-Block Grid Pruning** (ledger) | Skip 91% empty expert blocks in sparse MoE prompt grid | **`<= 1.2%` gain (`failed`)** | Early-exit empty CTAs retire in nanoseconds; indirect grid compaction/sync cost nearly matched the savings. |
| **Vulkan 8-Row Prompt Tile** (`vulkan-qmm-tile-rows-m1`) | Double `qmm_q4_tile_rows` from 4 to 8 rows/thread | **−4.8% to −7.6% regression** | Crossed GPU register file cliff, spilling accumulators to local scratch memory. |
| **Warm-Weight Tile Cut-Over Microbench** (`#1741`, `flashnext-readout-rows`) | Switch HC readout to prompt tiles at 64 rows (2.6× faster in warm test) | **−6.7% slower than 128-row cut in 16-stream serve** | Single-layer microbench kept weights L2-warm; real 16-stream server streams cold weights across all layers. |
| **Apple ANE Prompt Column Split** (`qwen35-ane-share-m1-ultra`) | Offload 2,048–5,632 MLP columns to Apple Neural Engine | **−1.9% slower at 2.5K; +75% TTFT regression at 5.6K cols; FP16 drift** | IOSurface layout conversion + ANE dispatch latency overwhelmed compute savings except narrow 9K window, and broke BF16 parity. |
| **Fixed-15 Speculative Tree at 121K** (`xpu-qwen27-lone-tree-width`) | Keep wide 15-node draft tree across all contexts | **−51% throughput collapse at 121K (`13.1 vs 26.9 tok/s`)** | At long context, KV attention bandwidth scales with tree width unless shared; tree width must be context-priced. |
| **CUDA Small-Margin Bundle** (`#3741`, `c37c9bce6`) | FP8 KV prefill waits (+0.24%), Qwen norm+head (−0.52%), metadata shrink (−0.04%), greedy readback (−0.68% 4-stream) | **Rejected / Reverted** | Sub-1% hypotheses fail strict ABBA noise gates and add maintenance complexity without real user-visible speedup. |
| **EXL3 `rot_in` `uint2` Vector Load** (`19f06dc5a`) | Vectorize 4-half loads in `tf_exl3_experts_rot_in` | **Reverted due to token drift** | Altered rounding/codegen path; 8-warp shared-input `gate+up` CTA fusion gave the win cleanly with zero drift. |
| **`TF_GLM_CHUNK_SOLO=4096` on NVFP4** (`#2288`) | Raise solo GLM chunk size to 4,096 on NVFP4 | **Throughput regression** | Exceeded L2/shared-memory sweet spot on NVFP4 expert tiles. |

---

## 8. Distilled Actionable Skills for `inference-runtime-skills`

Below are **14 self-contained, cross-runtime optimization skills** extracted from TensorFold for Phase 2 synthesis alongside `llama.cpp`, `mlx-lm`, `TensorRT-Edge-LLM`, and `LiteRT-LM`:

1. **`roofline-bound-and-abba-receipt`** *(Methodology / Profiling)*
   - **When to apply**: Before writing any kernel, fusion, or scheduler optimization.
   - **Core procedure**: Trace the *served* runtime (`nsys --cuda-graph-trace=node`, never `ncu` on a live unified-memory model); compute GPU-busy as the **union of overlapping stream intervals**; compare projection throughput against `bytes_moved / peak_dram_bw`. Reject work whose Amdahl ceiling is `< 3%`. Validate on fresh-boot `M1-B1-B2-M2` ABBA runs checking `token_sha256` parity and foreign-request counters, never trusting warm-cache single-layer microbenchmarks over cold-weight multi-layer served runs.
2. **`five-gate-kernel-contract`** *(Verification / Numerical & Binary Gates)*
   - **When to apply**: Adding or modifying any custom GPU/DSP/NPU kernel.
   - **Core procedure**: Gate every kernel with (1) non-finite `±Inf/NaN/-0` class parity, (2) 5-run byte determinism + OOB canary guards + aliasing, (3) served shapes + `tile±1` ragged tails against FP64 $\gamma(d,u)$ or 0-bit predecessor replacement, (4) $2^{20}$ cancelling-sum accumulator precision stress, and (5) offline ELF/binary register, spill, SMEM, and M1/M2 `maxThreadsPerThreadgroup` assertions—each paired with a planted negative-control kernel that **must fail** (`setarch -R` during `nvcc` builds to prevent ASLR SASS non-determinism).
3. **`sm-aware-small-m-tile-dispatch`** *(GEMM / Prefill & Verify Sizing)*
   - **When to apply**: Medium-row matmuls (`16 < M <= 256`) from chunk tails, cached-prefix continuations, concurrent decode batches, or speculative verify trees.
   - **Core procedure**: Never dispatch large `128×128` compute tiles when `ceil(M/128) * ceil(N/128) <= 0.5 * num_SMs` (which starves high-SM GPUs). Provide intermediate `16×128`, `32×N`, or `64×16` tiles gated on runtime `multiprocessor_count` (e.g., EXL3 `k8` narrow 32/64-col tiles only when `SMs >= 96`; `16×128` FP8 tile yielding **4.1×** speedup at `M=32..128` on 82-SM SM120).
4. **`pdl-weight-preload-without-restrict`** *(CUDA Hopper/Blackwell Launch Overlap)*
   - **When to apply**: Bandwidth-bound sequential decode kernels on `sm_90+` / `sm_120+`.
   - **Core procedure**: Launch consumer matmuls via `cuLaunchKernelEx` with Programmatic Dependent Launch (`PDL`); issue immutable weight DRAM loads *before* `griddepcontrol.wait()`, and place activation loads *after* `wait()`. **Mandatory invariant**: Never qualify cross-kernel activation pointers with `__restrict__` (or `__ldg`), and verify compiled SASS has zero `ld.global.nc` instructions scheduled above `griddepcontrol.wait` (+6.8% decode tok/s).
5. **`quant-scale-dictionary-and-drafter-head-quant`** *(Memory Footprint & Bandwidth)*
   - **When to apply**: Group-quantized (`g32`/`g64`) checkpoints and MTP/speculative draft heads.
   - **Core procedure**: (a) Deduplicate recurring `(scale, bias)` pairs per projection into a 16-bit palette index (−7.2 GiB RAM, −33% load time, +3% decode); (b) quantize the *speculative drafter's* vocabulary head (`affine4`) and linear weights (`mxfp8`) at load even if stored in BF16—target verification preserves exactness while cutting draft cost by **+8–16.5% end-to-end tok/s**.
6. **`speculative-kv-walk-and-l2-grid-order`** *(Long-Context Tree/Draft Attention)*
   - **When to apply**: Speculative decoding (`M > 1` verify rows) or shared-prefix multi-stream decode at contexts `>= 8K–1M`.
   - **Core procedure**: (a) Order attention dispatch grids as `(rows, heads, kv_slices)` rather than `(kv_slices, heads, rows)` so all verify rows hit the same L2-resident KV slice (+23% at 32K, +33% at 131K on Xe2); (b) fuse 2–4 verify query rows per KV memory read (`#4673` on HIP) while keeping a separate high-occupancy 1-row kernel for non-drafted steps; (c) share sparse/DSA index-scoring launches across concurrent streams sharing a cached prefix (**−22.7% step time at 1M context**); (d) dynamically shrink speculative tree width as context grows (`lone-tree-width` pricing) so unshared KV traffic never causes throughput collapse.
7. **`batched-sampled-mtp-and-device-topk`** *(Concurrency & Sampling)*
   - **When to apply**: Multi-stream serving with `temperature > 0` and large vocabularies (`128K–256K`) or TP>=2.
   - **Core procedure**: Never eject `T > 0` streams from shared MTP/draft matmul batches (+15–24% multi-stream sampled tok/s); run two-stage device `topk_part` + `topk_merge` (`k <= 64`) or per-rank TP vocabulary-half argmax (`+5.2%` at TP=2) so full vocabulary logits never cross PCIe or inter-node fabric.
8. **`unread-prompt-chunk-and-dead-half-elision`** *(Prefill & Prefix Cache Surgery)*
   - **When to apply**: Chunked prefill and hybrid recurrent/attention (`GDN`/`KDA`/`Mamba`) prefix caching.
   - **Core procedure**: (a) On non-final prompt chunks (`chunk_end < prompt_len`) without `prompt_logprobs` or last-layer drafter taps, terminate the final transformer layer immediately after KV/rotary/state writes—skipping final attention output proj, MoE/MLP, RMSNorm, and LM head (−2.3% to −11.7% TTFT); (b) in ping-pong double-buffered recurrent states, omit the unread `1 - cur` dead half from host/disk snapshot plans (**−22% prompt-cache RAM/IO**); (c) poll foreground arrival between prefill chunks and checkpoint partial progress (`keepInterruptedPrefill`) before yielding.
9. **`command-buffer-submit-batching`** *(Low-Overhead Dispatch for Vulkan / Metal / OpenCL)*
   - **When to apply**: Backends without CUDA Graphs executing hundreds of micro-kernels per token.
   - **Core procedure**: Record compute dispatches + explicit compute-stage memory barriers into an open command buffer and flush every `N = 128` dispatches (or immediately on host transfer/readback via a mandatory `sync()` gate so direct `record` paths cannot read stale buffers). Yields **2.35×** wall-time speedup on Vulkan.
10. **`simd-lane-transcendental-packing`** *(Attention Softmax on Wide SIMD / Subgroup Architectures)*
    - **When to apply**: GQA attention decode where `num_q_heads_per_kv < subgroup_size` (e.g., 6 heads on 16-wide Xe2 or 32-wide wave).
    - **Core procedure**: Pack both rescale `exp(m_old - m_new)` and score `exp(s - m_new)` across GQA heads into distinct lanes of a **single SIMD transcendental instruction** and redistribute via subgroup shuffle/broadcast, cutting SFU/transcendental pressure by up to `12×` (exhaustively verifiable over all $2^{32}$ `f32` inputs).
11. **`zero-bit-int8-wmma-dequant-gemm`** *(Quantized MoE Prefill on RDNA3/RDNA4 & Tensor Cores)*
    - **When to apply**: Sub-8-bit quantized MoE/dense prefill (`TFQ6`, `Q4`, `Q6`) on GPUs with fast INT8 matrix engines (`gfx11`/`gfx12` WMMA, INT8 MMA).
    - **Core procedure**: Dynamically quantize activations to INT8 once (`A8`), stage unpacked INT8 weights in LDS across `2×8` wave tiles, accumulate in exact `INT32` via `16×16×16` IU8 WMMA, and apply exact integer/FP32 group scale reconstruction in epilogue—delivering **+38–45% prefill tok/s** with **0 spills and 0-bit drift**, avoiding BF16 WMMA 1-ULP decode drift.
12. **`fluid-subgraph-residency-and-direct-io`** *(MoE > RAM SSD Streaming & Fast Cold Loads)*
    - **When to apply**: Serving MoEs larger than host/device memory or minimizing cold model/session load time.
    - **Core procedure**: Maintain a persistent `expert_id -> cache_slot` device table managed by **CLOCK** eviction with multi-row window union leases; forecast next-layer routes from current hidden state into idle slots; read storage exclusively via coalesced `>= 1–8 MiB` spans (`7.4×` faster than `8 KiB` strided reads) using `O_DIRECT` + `POSIX_FADV_DONTNEED` + `io_uring` fixed-buffer batches (**3.0×** `7.8 GB/s` read rate).
13. **`tp-row-reducescatter-and-qos-spinpoll`** *(Multi-Node / Multi-GPU Tensor Parallelism)*
    - **When to apply**: TP=2/4 inference over RoCE, Ethernet/TCP, USB4, or Thunderbolt RDMA.
    - **Core procedure**: Replace MoE prompt all-reduce with row-sharded reduce-scatter (**−41% fabric bytes, +26–34% prefill**); spin-poll control sockets (`50 µs` for `50 ms`) before kernel sleep (+4.7% concurrent decode); pin fabric polling threads to `USER_INTERACTIVE` QoS on macOS TB5 (+61.5% tok/s); isolate HIP host-staging collectives onto a dedicated proxy stream.
14. **`controller-coupled-optimization-audit`** *(Speculative & Adaptive Runtime Guardrail)*
    - **When to apply**: Optimizing any kernel whose latency or window size feeds an adaptive runtime policy (draft depth, tree width, chunk size).
    - **Core procedure**: Always verify `accepted_tokens / drafted_tokens` and `tokens_per_round` telemetry alongside raw kernel latency across concurrency levels—a local 3–4 row kernel speedup (`#3305`) can shift an adaptive draft-depth controller into a worse operating regime and cause a net multi-stream throughput loss!
