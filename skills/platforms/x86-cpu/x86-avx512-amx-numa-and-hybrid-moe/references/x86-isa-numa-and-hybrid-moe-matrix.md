# x86-64 ISA, NUMA/CCD & Hybrid GPU+CPU MoE Reference Matrix

Companion reference to [`SKILL.md`](../SKILL.md), [`scripts/x86_cpu_moe_and_numa_advisor.py`](../scripts/x86_cpu_moe_and_numa_advisor.py), [`docs/forensics/x86-cpu-across-14-runtimes.md`](../../../../../docs/forensics/x86-cpu-across-14-runtimes.md), [`docs/forensics/llamacpp-x86-cpu-fastpath-and-effectiveness.md`](../../../../../docs/forensics/llamacpp-x86-cpu-fastpath-and-effectiveness.md), and [`docs/cross-pollination/x86-cpu-moe-and-multimodal-synthesis.md`](../../../../../docs/cross-pollination/x86-cpu-moe-and-multimodal-synthesis.md).

---

## 1. x86-64 Microarchitecture & ISA Throughput Matrix

| Microarchitecture | Vector / Tile ISA | INT8 MACs / Core / Cycle | BF16 MACs / Core / Cycle | ZMM Frequency License Hazard | Mandatory Dispatch Rule |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **Intel Skylake-X / Cascade Lake** (`skx`, `clx`) | `AVX-512F/BW` (`clx`: `AVX-512 VNNI`) | `64` (`skx`) / `128` (`clx`) | `32` (FP32 FMA) | **Severe (`-15%` to `-25%` `L2` turbo drop)** | Prefer `256-bit` (`YMM`) at `M=1..4`; unlock `ZMM` only on sustained large-`M` prefill |
| **Intel Ice Lake** (`icx`) | `AVX-512 VNNI` + `VBMI/VBMI2` | `128` (`2x ZMM` or `1x` fused) | `32` (FP32 FMA) | Mild (`-3%` to `-6%`) | Use `VPDPBUSD` (`ZMM`) + `VPSHUFB`/`VPMULTISHIFTQB` sub-byte unpack |
| **Intel Sapphire / Emerald / Granite Rapids** (`spr`, `emr`, `gnr`) | `AVX-512 VNNI` + `AVX-512 BF16` + **`AMX-INT8` / `AMX-BF16`** (`gnr`: `AMX-FP16`) | `128` (`ZMM`) / **`1,024` (`AMX` `TDPBSSD`)** | `64` (`ZMM`) / **`512` (`AMX` `TDPBF16PS`)** | Minimal (`AMX` uses dedicated TMUL unit) | `M_e < M*_AMX`: `ZMM VPDPBUSD` (`M=1` GEMV); `M_e >= M*_AMX`: `AMX` + `_tile_release()` |
| **Intel Alder / Raptor Lake & Core Ultra** (`rpl`, `arl`) | **256-bit `AVX-VNNI` (`{vex} vpdpbusd`)**; **NO `AVX-512`, NO `AMX`**; Hybrid `P + E` cores | `64` (P-core) / `32` (E-core) | `16` (FP32 FMA) | N/A (`AVX-512` fused off) | Emit `{vex} vpdpbusd` on **P-cores only**; exclude E-cores from spin barriers |
| **AMD Zen 4 (`Genoa` / `Ryzen 7000`)** | `AVX-512 VNNI` + `AVX-512 BF16` + `VBMI/VBMI2` (double-pumped `256-bit` pipe); **NO `AMX`** | `64` (`ZMM` in 2 cycles) | `64` (`VDPBF16PS`) | **Zero license downclock** | Always prefer `EVEX/ZMM` (`32` architectural regs `zmm0..31` halve spills & fetch!) |
| **AMD Zen 5 (`Turin` / `Ryzen 9000`)** | Full native `512-bit` `AVX-512 VNNI` + `AVX-512 BF16` + `VBMI/VBMI2`; **NO `AMX`** | **`128`** (full `512-bit` 1-cycle) | **`128`** (`VDPBF16PS`) | **Zero license downclock** | Full `ZMM` `VPDPBUSD` / `VDPBF16PS` across `>= N_CCD,min` CCDs (`2.0x` vs `YMM`) |

---

## 2. 14-Runtime x86-64 Coverage & Cross-Pollination Matrix

| Engine | ISA Dispatch & Packing | CCD / NUMA & P-Core Topology | Hybrid GPU + x86 MoE / Offload | VLM `ViT` & `PLE` Host Path |
| :--- | :--- | :--- | :--- | :--- |
| **`llama.cpp`** | `AVX2`, `{vex} AVX-VNNI`, `AVX-512 VNNI/VBMI/BF16`, `AMX` (`ggml-cpu/amx`); `VPSHUFB` (`IQ4_NL`) + `VPMULTISHIFTQB` (`Q2_0`) | `GGML_NUMA` strategies, threadmask P-core pinning, spin/condvar barrier | Layer/expert CPU split + `#30966` cold-expert host path + Vulkan `MOVNTDQA` WC BAR readback | CPU `ViT` (`clip.cpp`) + `mmap` host token/PLE row lookup |
| **`SGLang` (`kt-kernel`)** | Runtime `CPUID` `AMX-INT8`/`AVX-512` prepacked `INT4/INT8/FP8` MoE kernels (`#11425`) | NUMA-local weight shards + **dedicated P-core reservation for CUDA stream submit** | Hot experts in GPU HBM + cold experts on host `AMX` overlapped behind GPU attention/shared experts | Host-staged multimodal preprocessing + pinned H2D |
| **`vLLM`** | `csrc/cpu`: `16N x 64K` `cpu_wna16` VNNI prepack + `BRGEMM`/`AMX` `M`-gated GEMM | Per-NUMA worker processes + sub-`1 MiB` ring/tree **`shm_allreduce`** (`TP > EP` on 2S) | CPU KV offload (`LMCache`/connector) + pinned async H2D | `AMX-BF16` ViT encoder path on Xeon CPU backend |
| **`Strata` & `RustingStrata`** | Host SIMD dequant/GEMV fallback + pinned `2 MiB` staging slabs | Dedicated host I/O & compute worker pools isolated from CUDA stream thread | `gpu_moe_cache` LRU + `KvElastic` `2 MiB` cold-expert page donor + host RAM tail | Streamed vision/embedding shards via pinned host arena |
| **`Basalt` & `Magnitude`** | Rust `std::arch` `AVX2`/`AVX-512` quant helpers + `64 MiB` `s/B` memory arbiter | Async Tokio/Rayon separation so CPU prep never blocks GPU enqueue | Universal shadow-price (`s/B`) arbitration across `ExpertBank`, `ActiveKV`, and host tiers | Host-resident `PLE` gather + async H2D overlap |
| **`LiteRT-LM` & `ExecuTorch`** | `XNNPACK` (`qc8w`/`qc4w` `AVX2`/`AVX-512 VNNI`/`AMX`) + Google Highway SIMD Top-K (`4.8x`) | `cpuinfo` P-core affinity mask (excludes low-capacity E-cores) | NPU/GPU prefill + CPU/GPU decode zero-copy buffer sharing | First-class Gemma 3n **host `PLE`** (`per_layer_embeddings`) + XNNPACK `ViT` |
| **`TensorFold`, `MLX`, `uzu`, `TRT-Edge`, `FlashInfer`** | `MLX` (`simd` + Accelerate/BLAS `64x64` CPU fallback); `FlashInfer` JIT host launchers | Minimal host-launch overhead (`< 5 us` C++/CUDA graph dispatch) | Reference `W4A16`/`FP8` GPU kernels defining the $F_{\text{GPU}}$ side of the $M_e^*$ law | Vision token pruning (`mRoPE`) before LLM prefill |

---

## 3. Measured `llama.cpp` x86-64 Fast-Path Gains (`llamacpp-x86-cpu-fastpath-and-effectiveness.md`)

| Mechanism | Representative PR / Commit | Regime (`M=1` Decode vs `M>=32` Prefill) | Measured Gain & Critical Caveat |
| :--- | :--- | :--- | :--- |
| **Zen 4 `AVX-512 BF16` (`VDPBF16PS`)** | `#24806` (`b13bc81`) | Prefill (`pp512`, Llama-2-13B BF16) | **`2.64x`** model prefill (`~1.0x` at `M=1` DDR-bound decode) |
| **Intel Xeon `AMX` (`TDPBSSD`/`TDPBF16PS`) + VNNI Repack** | `#10714` (`52bc9fb`), `#19925` | Prefill (`+45%` to `+92%`); `M=1` (`+3%` to `+25%` from layout repack) | Kernel microbenches reach `3–7x`, but E2E `M=1` is capped by STREAM bandwidth |
| **`AVX-512 VBMI` `VPMULTISHIFTQB` `Q2_0`** | `#27851` | Sub-byte unpack (`Q2_0` / bit-packed formats) | Eliminates scalar/shift masks; note `IQ4_NL`/`MXFP4` 4-bit codebooks use `VPSHUFB` |
| **Hybrid GPU+CPU Cold MoE Split** | `#30966` (`7bf5a52`) | MoE decode under constrained VRAM | **`1.97x` (`24.2 -> 47.6 tok/s`) at `6,464 MiB` cache**, **reverses to `0.83x` (`65.5 -> 54.1 tok/s`) at `19,392 MiB`**! |
| **Vulkan `MOVNTDQA` WC BAR Readback** | `ggml-vulkan` WC streaming load | Host read of `HOST_VISIBLE \| DEVICE_LOCAL` BAR | **`7.8x`** readback throughput vs uncached `memcpy` |

---

## 4. Gate `G12` & Chimera `D8` (`CCD-Tiled-Hybrid-Expert-Fabric`) Specification

### Gate `G12`: x86-64 ISA Dispatch, CCD/P-Core Barrier & Hybrid MoE Makespan Gate
1. **`G12a` (ISA, `XCOMP_PERM` & `int16` Saturation)**: Assert runtime `CPUID + XGETBV + ARCH_REQ_XCOMP_PERM` checks succeed before `AMX` dispatch, `0` dirty-tile OS `XSAVE` stalls (`_tile_release()` verified), and exact `0`-ULP agreement against `int32` reference on extremal `a in {-128, 127}, w in {-128, 127}` inputs.
2. **`G12b` (CCD Span, P-Core Mask & Submit Core Isolation)**: Assert worker affinity spans $\ge \lceil \text{BW}_{\text{DDR}} / \text{BW}_{\text{CCD}} \rceil$ L3 CCDs (`>= 75%` STREAM Triad), `0` E-cores or SMT siblings participate in spin barriers, and GPU kernel launch gaps remain `< 10 us` under full host cold-expert load.
3. **`G12c` (Dynamic `M_e*` Non-Regression)**: Across both low-VRAM and high-VRAM cache budgets, assert the `M_e*` makespan scheduler matches or beats pure-GPU PCIe DMA (`0` `#30966`-style static-split regression) while passing `dual_accuracy_gate.py --tier quantized`.

### Chimera `D8`: `CCD-Tiled-Hybrid-Expert-Fabric`
Composes **`x86-avx512-amx-numa-and-hybrid-moe`** + **`memory-arbitration-elastic-kv-and-expert-tiering`** + **`moe-routing-and-out-of-core-streaming`** + **`zero-bubble-async-pipeline-and-sampling`**:
- **Architecture**: Hot experts + shared experts + `ActiveKV` reside in GPU HBM governed by the `s/B` VMM arbiter; cold MoE experts reside in NUMA-pinned DDR5 prepacked as `16N x 64K` VNNI panels across `>= N_CCD,min` CCDs (`P-cores` only, `1–2` P-cores reserved for GPU stream submit).
- **Per-Step Dataflow**: Router emits `(expert_id, M_e)` -> experts cached in VRAM run on GPU; uncached experts with $M_e < M_e^*$ execute in place on host `AMX`/`AVX-512 VNNI` via cached pinned mailboxes while uncached experts with $M_e \ge M_e^*$ stream weights over PCIe behind GPU hot-expert execution; meanwhile idle CPU `AMX-BF16` tiles pre-encode Turn $t+1$ `ViT` patches and prefetch `PLE` rows.

---

## 5. True L2-Resident `[BLOCK_M, I_tile=256]` Fused CPU MoE & x86 CPU Fusion Gaps

### 5.1 Why Stage-1-Only `Gate+Up+SiLU` Fusion Spills `400–800 MB` to DDR5 (`B41`)
- **The `ic1`/`ic2` Invocation-Buffer Trap (`SGLang moe.cpp:875–942`)**: Fusing `SiLU(gate) * up` as a Stage-1 epilogue before launching Stage-2 `Down` GEMM still allocates `ic1[M · top_k, 2I]` and `ic2[M · top_k, I]` across the *entire invocation*. On Qwen3-30B-A3B / DeepSeek-class prefill (`M = 4096, top_k = 8, I = 2048`, `BF16`), `ic1 + ic2` spans **`402 MB` (`~800 MB` read+write round-trip, `+90%` extra DDR5 traffic per layer)** — overflowing `1–2 MB` per-core L2 by `200×`!
- **True L1/L2-Resident Inner-Dimension Tiling (`[BLOCK_M=16..32, I_tile=256]`)**:
  1. Partition each expert's routed tokens into `BLOCK_M = 16..32` row blocks and initialize a per-thread **`y_acc[BLOCK_M, H]` `FP32` accumulator** (`32 × 4096 × 4B = 512 KB`, comfortably inside `1–2 MB` L2).
  2. Loop over intermediate chunks `i0 = 0, 256, ..., I - 256` (`I_tile = 256`): compute `gate[BLOCK_M, 256]` and `up[BLOCK_M, 256]`, apply **`act = SiLU(gate) * up` in ZMM registers** (quantizing on-the-fly to `u8 + bsums` for `AMX-INT8`/`VPDPBUSD` when `Down` is quantized, occupying **`32 × 256 × 2B = 16 KB` in `48 KB` L1d**), and immediately accumulate `Down[256, H]` into `y_acc[BLOCK_M, H]` before advancing `i0`.
  3. Perform deterministic `0 .. top_k - 1` `FP32` combine after all experts complete — **zero `ic1`/`ic2` DRAM writes or reads at any batch size**.

### 5.2 Two High-Leverage x86 CPU Graph-Fusion Gaps to Close
| Unfused x86 CPU Gap | Observed Baseline Limitation | Target Single-Pass x86 Kernel | Savings |
| :--- | :--- | :--- | :--- |
| **Gap A: Sublayer Norm + Residual + Companion Quant** | `ggml-cpu` (`ops.cpp`) only fuses `F32` `RMS_NORM + MUL`, missing preceding residual `ADD`, `BF16` inputs, and downstream `Q8_K + bsums` / `Q8_0` activation quantization (unlike `SGLang`/`vLLM` AVX-512 `add_rmsnorm`) | Single-pass AVX-512 / AVX2 **`ADD + RMS_NORM + MUL + Q8_K(+bsums)`**: write `r = x + res` (`BF16`/`F32`) once while computing `sum(r^2)` in `ZMM`, then normalize, scale, and emit `Q8_K` + `int16 bsums` directly from registers | Eliminates `3–4` L1/L2/LLC passes per sublayer (`~96–160` barriers/tok on 48–80L models) and drops dynamic quant overhead to `~0` at `M=1` |
| **Gap B: MoE Router + Top-K + Histogram** | `ggml-cpu` lacks `GGML_OP_TOPK_MOE` fusion (`llama.cpp #25267` is GPU-focused), executing separate `MUL_MAT -> SOFTMAX/SIGMOID -> ADD(bias) -> GROUP_TOPK -> ARGSORT -> CLAMP/SCALE` barriers on CPU | Fuse **`Router GEMV + AVX-512 register Softmax/SigmoidGroupTopK + per-thread Counting-Sort Histogram`** in one barrier epoch (`16`-wide/`32`-wide `ZMM` bitonic/radix network in registers) | Eliminates `6–7` full-team thread-barrier wakes per MoE layer (`~300+` barrier syncs/step on 48–61L MoEs, saving `0.45–0.9 ms/tok` on multi-CCD EPYC/Xeon) |

