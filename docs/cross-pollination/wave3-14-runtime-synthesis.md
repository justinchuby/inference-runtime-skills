# Wave 3 & Tip-of-`main` Master Cross-Pollination Blueprint (14 Runtimes)

## 1. Executive Coverage: All 14 Runtimes Analyzed (Commits + Tip-of-`main` Source Trees)

1. **`NVIDIA/TensorRT-Edge-LLM`** (CUDA C++ / TensorRT / Embedded Thor `sm_110` & Desktop Blackwell `sm_120`)
2. **`ashhart/TensorFold`** (Zig + CUDA / HIP / Metal / Vulkan / Intel XPU / Hexagon NPU + 5-Gate ABBA Receipts)
3. **`ggml-org/llama.cpp`** (C/C++ `ggml` across CUDA, Metal, ROCm/HIP, Vulkan, Intel SYCL ESIMD/XMX, ARM KleidiAI/SME2, x86 AVX2/AVX-512)
4. **`ml-explore/mlx`** (`mlx-core`: C++ / Apple Metal 3 & Metal 4 NAX / CUDA / `jaccl` TB5 RDMA)
5. **`ml-explore/mlx-lm`** (Python / Apple Silicon LLM & VLM serving, `PromptTrie`, `<think>` lifecycle, hybrid MLA/GDN)
6. **`google-ai-edge/LiteRT-LM`** (C++ / Qualcomm QNN & MediaTek NeuroPilot NPU, ARM64 `WFE`/`SEV` Metal, OpenCL, WebGPU `mapAsync`)
7. **`sgl-project/sglang`** (Python + CUDA/ROCm `HiRadixCache`, `FutureMap`, 3-graph speculative stitching, `SBO`, `MambaCheckpointPool`)
8. **`vllm-project/vllm`** (Python + CUDA/ROCm `KVCacheCoordinator`, `cuMemMap`, Marlin/Machete, survival-product spec budget, Lamport MNNVL)
9. **`flashinfer-ai/flashinfer`** (CUDA/CuTe `SM90`/`SM100` FMHA, `cascade.cuh`, `permuted_smem.cuh`, `AIR Top-P`, `N72/N80` MoE tiles)
10. **`pytorch/executorch`** (C++ edge 3-arena planner, view erasure, `SpinQuant` `408/577` FHT, `TQ4` KV, 64-bit owner-bitmask `CellCache`, KleidiAI)
11. **`trymirai/uzu`** (Rust + Metal 4 NAX / `llvm.agx3.*` AIR intrinsics + Vulkan 1.3 Slang / Qualcomm Adreno `coopmat` + WebGPU + CPU)
12. **`jesdga95/basalt` & `aesoteric-labs/basalt`** (C++/CUDA Blackwell `sm_120`/`sm_121` + Hopper `sm_90a`/B200 `sm_100a`, `1M`-ctx sub-1-GiB KV, `PooledKv`, `DMTP`, STQ `PAIR1`)
13. **`Niko1221/Strata` & `RustingStudio/RustingStrata`** (C++17 & Pure-Rust cross-vendor CUDA `sm_60..120`, HIP `gfx906..1201`, SYCL `Arc B50..70`, Metal `M1..M5`, Vulkan `coopmat` + `SealKV`/`TurboQuant` + 3-tier out-of-core MoE)
14. **`magnitudedev/magnitude`** (Pure-Rust `Inference V4` + `.seismic` static-contract compiler + `magnitude-solver` + `s/B` 64 MiB granule flexing + `Mixed(1+K+F)` foresight + Vulkan 1.4 RDNA3/Strix Halo without ROCm)

---

## 2. Ten Paradigm-Shifting Cross-Pollination Breakthroughs Uncovered in Wave 3 + Tip-of-`main`

### Breakthrough 1 — Dynamic Elastic Memory Arbitration (`ExpertBank <-> KV <-> PrefixCache <-> Vision`) (`[Common]` + `[Platform-Specific]`)
- **Problem Solved**: Static `--gpu-memory-utilization` (`vLLM`/`SGLang`) or static `-ngl` (`llama.cpp`) wastes GBs of VRAM at short context while starving KV or MoE experts at long context.
- **Unified Synthesis (`Magnitude` × `Basalt` × `Strata`)**:
  1. **Side-by-Side Per-Position VMM Cell Interleaving (`Basalt PooledKv::add_cells`)**: Pack all $N_{\text{layers}}$ per-position cells at 16-byte offsets inside **one virtual VMM range per slot** (`layer_off[l] + pos * stride`) so mapping **one 2 MiB physical granule** backs `2 MiB / stride` positions across *all* layers simultaneously (**eliminates $40\text{--}64\times$ VMM granule waste**), while `add_fixed` maps recurrent/SWA/graph scratch **only when `positions >= 1` (`0 B` idle slot VRAM)**.
  2. **Universal `seconds_saved / byte` (`s/B`) Granule Ledger (`Magnitude serving_heap.rs`) + Cold-Expert VMM Donation (`Strata KvElastic`, `5.27x–6.78x` @ 128K–262K)**: Price `PrefixCache` (`saved_prefill_s / bytes`) and `ExpertBank` (`miss_penalty_s * marginal_hits * observed_turn_decode_steps / slot_bytes` — **never** `context_limit / 2`, fixing `Magnitude #389` Turn-3 40K prefix wipe -> **22.7× faster Turn-7 TTFT**!) in one `64 MiB`/`2 MiB` physical pool. Donate cold `1×`-visit experts before `3×`-looped core experts, and borrow idle prefill/ViT pages (`Prompt Loan` / `--vision dynamic`).
  3. **OS-Specific Virtual-Memory Headroom Laws (`Magnitude headroom.rs` × `Basalt` × `Strata`)**:
     - **macOS 26 Metal**: Run a **100 ms background `MTLResidencySet` renewal thread** (prevents macOS 26's ~1s idle unwiring spike of `~10 ms/GB`!), exclude APFS swap `xsu_avail` (`#383`), and cap `mlock < 60%` RAM.
     - **Windows WDDM (CUDA & Vulkan)**: Clamp DXGI `process_budget` against **live `nvml` physical `free`** (`1e5c83d5` — VidMm lazily defers lowering idle process budgets!), exclude secondary `256 MiB` APU BAR heaps (`#458`), track `VirtualLock` working sets with **512 MiB hysteresis** (`Basalt #2115`), and never combine `Below Normal` priority with `SeLockMemoryPrivilege` (`Strata`: **30× stall**!).
     - **Linux Discrete & UMA**: Compute CUDA reserve from physical `capacity` (never live `cuMemGetInfo`, `#431`); on Linux UMA (`GB10`/`Strix Halo`), substitute `/proc/meminfo MemAvailable` (minus `Shmem + Dirty + Mlocked`, plus free `MAP_HUGETLB`) and reserve `/proc/zoneinfo high + min_free_kbytes` (`min(total/64, 2 GiB)`); on Linux RADV, ramp headroom above `75%` VRAM (`2 * (used - 0.75*cap)`) to prevent silent TTM GTT `10×` bandwidth cliffs; on ROCm `gfx1201`, **map & set access on ALL VMM pool arrays before issuing ANY `hipMemsetAsync`** (`Strata 5173db096`, fixes 50% shader page-fault crash).

### Breakthrough 2 — Orthogonal In-Domain Rotated KV, `log2(v_scale)` Integer $PV$, & Vendor-Opposite KV Laws (`[Common]` + `[Platform-Specific]`)
- **Unified Synthesis (`uzu` × `Strata` × `Basalt` × `Magnitude`)**:
  1. **End-to-End Orthogonal RHT (`(QR)(KR)^T = QK^T`, `P(VR) = (PV)R`)**: Rotate `Q`, `K`, *and* `V` online via in-register butterfly FWHT (`0 B` SRAM for $D \le 512$); keep attention splits in the rotated domain and run **only 1 inverse FWHT** on final output `O`!
  2. **`uzu` `log2(v_scale)` Base-2 Logit Absorption + FA-4 Lazy Rescaling (`matrix_mxu.h`)**: Absorb per-token $\log_2(s_k^V)$ into base-2 logits *before* `exp2` (`p_code = rint(255 * exp2(logit + log2(v_scale) - block_max))`) so **`uchar P × uchar V` runs natively on integer Tensor/NAX units without dequantizing $V$**, recovering true softmax denominator via `prob * (1 / v_scale)` and deferring FP32 accumulator rescales until `step_max > running_max + 8.0` log2 units ($256\times$, **-90% vector rescales**)!
  3. **3-Zone Rollback-Safe `SealKV` (`seal4`/`seal2`) & Zero-Decode `absorb_affine` `K8V4`**:
     - `SealKV` (`Strata`): Keep `128` sink tokens + `256`-token FP16 ring lagging `end` by **`lag = 32 > W_verify (16)`** so CUDA-graphed speculative rollbacks **never touch sealed blocks**, while sealing older 16-token blocks via 4-bit channel mean + rotated Lloyd-Max (`5.00 GiB -> 1.39 GiB` w/ **100% Top-1 match**, `0.76 GiB` `seal2`).
     - `absorb_affine` `K8V4` (`Magnitude`): Score INT8 `K` + INT4 `V` with precomputed `qsum[h]` and carried scalar `bias[h]` (**0 FP16 elements decoded**).
     - Subtensor-aware heterogeneous KV (`Basalt`): Keep RoPE slices in BF16 and content latents in E4M3/E2M1 (`920 B/tok` = **0.97 GiB @ 1M** on DeepSeek-V4.1), or cache **only unrotated $V$** on `K == V` layers (`Gemma 4`, **2× lossless KV cut**).
     - **Deterministic Warp Sign Tie-Break (`Basalt`/`Strata` `kv_q4.cu:38`)**: Enforce `a > amax || (a == amax && v > mval)` so `+x` vs `-x` ties never negate scales across half a warp!
  4. **Vendor-Opposite `--kv auto` Law (`Strata INKLING_KV.md`)**:
     - `cuda-nvidia`: **FP8 (`E4M3`) wins `2.5×`** @ 32K.
     - `amd-rocm-hip` (`gfx1201` RDNA4, `<16` slots) & `apple-silicon-metal` (`M1–M5` FP16 path): **Default to FP16** (or integer NAX `RHT-INT8` on M5+) — software FP8 unpack **regresses RDNA4 `-17%` and M5 Max `-12%`**!

### Breakthrough 3 — Exact Two-Pass & Zero-Materialization Long-Context Sparse Indexers + Bounded-Horizon Prompt Skip (`[Common]`)
- **Unified Synthesis (`Basalt` × `Strata` × `uzu` × `Magnitude` × `llama.cpp`)**:
  1. **Outward-Rounded Interval-Exact `1xTF32 -> 3xTF32` Screening (`Basalt` & `Strata qsa_two_pass.hpp`)**: Screen all KV blocks in `1xTF32` (`16` MMAs) with IEEE upward-rounded (`__fadd_ru`/`__fmul_ru`) Cauchy-Schwarz residual bounds $\varepsilon_b$; re-evaluate `3xTF32` (`48` MMAs) *only* where $|S_1(b) - T_1| \le \varepsilon_b + E$ (**100% bitwise-identical top-$k$**, **+30% decode past 770K**).
  2. **Zero-Materialization 3-Pass `LSA` Scan (`Strata 916715005`)**: Sampled SMEM Floyd-Rivest threshold $\theta_i$ $\to$ tiled register compaction $\to$ 4-pass radix cutoff slashes 1M-context HBM score writes **`40 GiB -> ~250 MiB` (`160×`)**.
  3. **Unsorted Column-Order Top-K & GQA-Packed Sparse Tiles (`uzu #1102, #1390`)**: Emit selected block IDs in natural ascending column order (`RadixTopKSmall<sorted=false>`, **4.7× faster** than bitonic sort!) and pack **all GQA query heads of 1 query token** into one `16×16` MMA tile so all rows share the exact same `block_indices` (`126 -> 110` GPRs, zero spill).
  4. **Reverse-`K` MLA Shared-Memory V-Aliasing (`llama.cpp fattn-mma-f16.cuh:585`)**: Iterate `k0_start` backward (`DK -> 0`) on MLA (`V_is_K_view`) so `tile_K` at `k0_start == 0` **already holds `tile_V` in SRAM (`0` global `V` loads)**!
  5. **Causal-Horizon & KV-Shared Upper-Layer Prompt Skip (`Basalt` × `uzu`)**:
     - When layers $> L_0$ attend only to window $W$ + shared KV from $L_0$ (`horizon = (L_max - L_0)*(W - 1) + W`, e.g., `2,668` tokens on DeepSeek-V4.1), **terminate earlier prefill chunks at $L_0$ (~50% upper-stack FLOPs saved losslessly)**.
     - When trailing layers alias earlier KV and hold no state (`uzu LayerSchedule::readout_steps`), run them **only on the single final prompt token (`len = 1`) (-30% to -50% TTFT FLOPs)**.

### Breakthrough 4 — Hybrid Recurrent (`GDN`/`KDA`/`Mamba2`) Speculative Verification, Head-Pairing & Cross-Model `Cache Bridge` (`[Common]`)
- **Unified Synthesis (`uzu` × `Magnitude` × `Basalt` × `Strata` × `TensorFold`)**:
  1. **Subtree-Masked WY Single-Dispatch `TreeVerify` (`uzu tree_verify.metal`)**: Verify 8–16 node Euler-tour trees (`[trie_start, trie_end]`) **read-only (`0 B` `ssm_state` clone)** by dedicating **Warp 0 SIMD** to `16×16` $(I + A_{\text{tree}})^{-1}$ inversion (**avoiding `-41%` matrix-unit small-inverse penalty!**) while **Warps 1..16** concurrently prefetch `H_0` and contract $K^T H_0, Q^T H_0$ on Tensor/NAX units + 3-hop `simd_shuffle` causal `conv1d` ancestors! Alternatively, log compact F32 **`DeltaTape`/`SsmTape` forward innovations** (`Magnitude`) or stash `(dA/dt, u, B)` inputs (`TRT-Edge mamba2CommitPolicy`).
  2. **Deadly `GdnHeadPairing` Contract (`Strata GDN_CONTRACT.md`) & Short-Conv BF16 Tap Rounding (`TensorFold liquid_conv.cuh`)**: Explicitly distinguish GGUF **Tiled (`vh % HK`)** vs HF/`.strata` **Grouped (`vh / VPK`)** head pairing (mismatch yields zero NaNs yet decays cosine `0.41 -> 0.008` gibberish!), and round in-batch short-conv taps to `bf16` so `resumed == cold` holds bit-for-bit.
  3. **Live Cross-Model `Cache Bridge` (`Strata 3b4c803c4`, `q4_cache_bridge.hpp`)**: Un-rotate partial RoPE in **IEEE FP64**, apply position-invariant ridge projections + token-embedding residual injection, map `[128, 128]` GDN state in **$O(1)$ of sequence length** via learned two-sided linear maps $A \cdot S \cdot B$, and replay only `12` tail tokens!

### Breakthrough 5 — Out-of-Core 3-Tier MoE: `Mixed(1+K+F)` Foresight, Zero-Sync Mailboxes, `MonoMoE SwapAB` & Vulkan Parity (`[Common]` + `[Platform-Specific]`)
- **Unified Synthesis (`Magnitude` × `Strata`/`RustingStrata` × `Basalt` × `uzu`)**:
  1. **Target-Native Non-Stalling Foresight `Mixed(1 + K + F)` (`Magnitude two_row.rs`) + Shared-Residual `RouterLookahead v2` (`Strata`)**: Append $F$ non-stalling `Front` rows (from on-device `guess_chain`) that **skip cold MoE experts without stalling** while publishing exact future cold expert IDs into counterfactual `Shadows`-priced NVMe/RAM prefetch queues; for layer $L+1/L+2$, predict from $x_{\text{post\_attn}} + \alpha x_{\text{shared}}$ (`CKA = 0.91`) into `hold`/`unhold`-guarded `ForesightSwap` slots!
  2. **Zero-Sync Mapped Mailboxes + Watchdog-Safe Vulkan Spin-Wait (`RustingStrata` × `Basalt` × `Magnitude`)**:
     - Eliminate per-layer `cudaStreamSynchronize` (`48/tok` in `llama.cpp`) via GPU-written volatile doorbells + physical-core-pinned CPU workers (`MOVNTDQA` `_mm_stream_load_si128` + `SeqCst` `mfence` on Vulkan WC BAR!).
     - On Vulkan: prune CPU-siting on layers where miss savings $\le 2 \cdot t_{\text{round\_trip}}$ (`Magnitude prices.rs`), cap spin-waits at `2^19` iterations with **`VK_EXT_conditional_rendering`** cold-NVMe TDR recovery (`RustingStrata`: **99.2% of CUDA speed on pure Vulkan!**), and during GPU wait windows prefetch **56 MB next-layer weights into L2** (`Basalt`) paced by `%globaltimer` (`TensorFold l2pace.cu`).
     - Keep NVMe SSDs out of APST deep sleep (`5–30 ms` wake spikes) via periodic `O_DIRECT` keepalive reads (`Basalt PleReader::set_keepalive`), and when `Model > RAM`, drop OS page cache (`DONTNEED`) for the **hottest 2/3** of VRAM experts while retaining the **coldest 1/3** for `adapt` swaps (`RustingStrata`: **3.44× faster warm `pp512`**).
  3. **Persistent Single-Dispatch `MoeMega` (`batch <= 32`, `uzu`) & Weight-Major `MonoMoE SwapAB` (`Strata`)**:
     - Put Weight on MMA `M = 16` and Token `1..8` on `N = 8` (**0% MMA lane waste even at `T = 1`!**), and fuse router + top-$k$ + work-stealing shared & routed experts into 1 persistent kernel (`lane 0` spin + M6 `yield_simdgroup(1)` / CUDA `__nanosleep`).
     - Pack permanent HBM/RAM homes for variable-bitrate (`1.5–4.0 bpw`) STQ/`QtipGaussian` experts at **exact per-expert byte lengths** (`aesoteric-labs 134f0a33`: **saves 40–50 GiB HBM3e**!).
     - **Vendor Adaptive-Swap Divergence (`Strata adapt_coverage_rules.hpp`)**: Aggressive mid-coverage (`15–65%`) online expert swapping (`--adapt-every 2 --adapt-swaps 192`) **wins `+5.7%..+9.0%` on CUDA** (`sm_86+`) **but regresses `-7.8%` on AMD HIP (`gfx1100`, `#6791`)** due to SDMA/compute contention!

### Breakthrough 6 — Next-Gen Speculative Decoding, Exact Shortlist Readouts & Sorting-Free Gumbel Sampling (`[Common]`)
- **Unified Synthesis (`uzu` × `Basalt` × `Strata` × `Magnitude`)**:
  1. **`DMTP` (`[A, T1, MASK*6]` in 1 Fire-and-Forget Graph, `Basalt`) & `DFlash + Weaver + ConfidenceHead` (`uzu`)** with **Dynamic LRU Context-Row Draft Vocab** (`Basalt dflash2_vocab_map.hpp`).
  2. **The RAM-MoE Speculative Amplification Law (`Basalt` & `RustingStrata`)**: Even at **84–87% acceptance**, verifying $T \ge 2$ rows on RAM-spilled MoEs routes to disjoint cold CPU experts (~2× RAM bytes/round), **regressing tok/s by `-11% to -13%` (`40.7 -> 35.6 tok/s`)**! Always price speculation in expected **`committed_tokens / measured_ms`** (`DraftPolicy`) and throttle `K -> 1..0` when RAM-MoE verify cost spikes.
  3. **3 Lossless / Near-Lossless Readout Accelerators**:
     - **`Strata vhead_bitplane.cu`**: 4-bit `hi_tiled` INT8 TC upper-bound screen + `1.5 µs` 1-warp `seed_best` pass = **100.000% exact greedy argmax at ~50% LM-head bandwidth**!
     - **`Magnitude q2g64` (`SHORTLIST_K = 64`) & `Basalt 2-bit q80_screen`**: 2.25-bit coarse scan $\to$ exact target LM-head gather on top-64 (**3×–7× less readout BW**; beware `Basalt c6fb553e` trap: 2-stage `Q6_K` proxy heads run **3× slower** on tiny secondary GPUs!).
     - **`TensorFold ByteHinge` (`qwen_bytehinge.cuh`)**: Lossless BF16 exponent-hinge + exception patch list (**-27..31% embedding BW, 0-bit error**).
  4. **Sorting-Free Exact Gumbel-Rejection `UnifiedSampling` (`uzu`) + Token-Keyed `CoupledDraft` (`Strata`) + Euler-Tour `dead_until` Grammar Skip (`uzu`)**:
     - Stream `logits` with reproducible counter-PRNG `Philox` Gumbel noise in **~1.0–1.2 passes (`0` sort, `0 B` scratch)** (`uzu`), key stochastic draft-target coupling by `(seed, pos_counter, token_id)` (`Strata`), and skip rejected speculative subtrees in $O(1)$ via `dead_until = node.trie_end + 1` during forward-overlapped `llguidance` DFS (`uzu`).

### Breakthrough 7 — Register-Level Dequant, Pure-ALU Trellis & Strict `W4A4` Decode Ban (`[Common]` + `[Platform-Specific]`)
1. **Strict `W4A4` Decode Ban (`Basalt` & `Magnitude`)**: Never run `W4A4` on decode (`M <= 16`): KLD jumps **+50% (`0.0718 -> 0.1074`)**; run `W4A8` (`q8_1` exact integer `mma.s32.s8.s8`) or `W4A16` on decode, gating `W4A4` (`nvfp4g16a4` with `.input_scale`, never conflated with `nvfp4g16`!) to **prefill chunks $\ge 1,024$ tokens**.
2. **Register-Only Bit-Unpacking Cookbook**:
   - **LUT-Free E2M1 (`NVFP4`)**: `((c & 8) << 12) | ((c & 7) << 9)` $\times 16384.0\text{h}$ (`Basalt` / `TRT-Edge` `nvfp4_dequant.cuh`), plus `vLLM`'s **`4-over-6` (`vecMax/6` vs `vecMax/4`) MSE scale search**.
   - **Marlin INT4 `lop3.b32 0xEA`**: `(q & mask) | 0x64006400` - `0x64086408` = exact `nibble - 8` in `half2` (`vLLM`).
   - **STQ `PAIR1` Subnormal Elimination (`Basalt exl3_kernels.cu`)**: Multiply by `0x6c00` (`4096.0h`) in `__half2` to eliminate the **~25% FP16 subnormal penalty**!
   - **Reversed-Tape Pure-ALU Multiplicative-Hash Trellis (`uzu trellis.h`) & Procedural SHA-SWAR `TFQ6` (`TensorFold`)**: Zero shared-memory LUT bank conflicts at `2.0–4.0 bpw`!
   - **`prmt.b32` / `v_perm_b32` 4-Byte Register Crossbar (`llama.cpp`)**, **AVX2 2-op `_mm256_sign_epi8` unsigned-signed `maddubs`**, and **ARM NEON 1-reg `vqtbl1q_s8` `IQ4_NL`**.

### Breakthrough 8 — Reasoning (`<think>`) First-Class Runtime Primitives (`[Common]`)
- Combine **3-Probe `\u{E000}` Jinja Divergence Detection + Laplace/`s/B` Prefix Ledger (`Magnitude`)** + **4-Boundary Semantic Checkpoints (`Basalt`)** + **Geometry-Verified Scoped NVMe Prefix Stores (`RustingStrata` `.stratapc`, `Basalt` `conversation_store.cpp`, `SGLang` L3)** + **Dual-Phase `thinking_temperature -> temperature` Sampler Switch + `answer-room` Reserve + Live Zero-Recompute Soft-Stop `</think>` Injection (`Basalt`/`TensorFold`)** + **$O(1)$ Save/Restore `OverlayTokenLogitMask` (`LiteRT-LM`)**!

### Breakthrough 9 — Platform Compiler & ISA Breakthroughs (`Metal llvm.agx3`, `Vulkan RDNA3 Without ROCm`) (`[Platform-Specific]`)
- **`apple-silicon-metal` (`uzu` × `mlx` × `LiteRT-LM` × `llama.cpp`)**:
  - Build-time `.ll` AIR bitcode injection for undocumented **`@llvm.agx3.igemm16x16x16[.fp]`**, M6 2×-rate **`igemm8x16x16`**, **`BypassL1L2 = 3` SLC streaming** (strictly for contiguous $\ge 64\text{ B}$ LSU sectors!), and M6 **`yield_simdgroup(1)`**, plus `COMPRESSION_LZMESH` (`0xE05`), Metal 4 **`MTLHeapType::Placement` sparse KV**, single-encoder **`RangeSet<u64>`** + **64-node lookahead DAG reorder**, 4-step `mem_none` NAX barriers, and ARM64 **`LDAXR` + `WFE`/`SEV`** P-core retention (**+15–25% iOS decode**).
- **`vulkan-intel-xpu-webgpu` & `amd-rocm-hip` (`Magnitude` × `RustingStrata` × `uzu` × `llama.cpp`)**:
  - **Vulkan 1.4 (`VK_KHR_cooperative_matrix`) matches CUDA within 0.8% (`RustingStrata`) and beats `llama.cpp` on AMD Strix Halo (`632 vs 500 tok/s`, `29.4×` rel-bias kernel, `Magnitude #387`) with ZERO ROCm dependency**, once 3 RADV/LLPC compiler bombs are solved: (1) emit `OpFmaKHR` near `precise`, (2) `#if`-strip dead weight branches before `nir_opt_copy_prop_vars` (`9.8s/1.96 GB -> 0.5s/213 MB`), (3) single-helper `coopmat(0.0)` on Windows LLPC; plus auto-forcing **RDNA Wave32**, **Qualcomm Adreno `OpCompositeConstructCoopMatQCOM`** branch-free tails, and **Intel SYCL plane-disjoint SOA + dual-`dpas` pure-`int8` `Q2_K` (`scl*q <= 45`)**.

### Breakthrough 10 — Upgraded Verification & Autotuning Science (`\alpha = 8` Storage-Noise Yardstick + SASS `ACQBULK` Trace) (`[Common]`)
- Replace brittle hardcoded `atol/rtol` tables with **`Magnitude`'s $p = 1/24$ 1-storage-step perturbation yardstick ($r = \|\Delta f\|_{\text{RMS}} / b \le \alpha = 8$)** + **`ROTATION_LAYERS = 4` LLC-busting subprocess tuning**, and upgrade PDL verification from PTX text checks to **`Basalt`'s SASS `cuobjdump` constant-bank parameter taint tracer (`tools/check_pdl_order.py`)**!
