# Strata & RustingStrata: Forensic Commit-History, Kernel, Attention, KV-Management & Out-of-Core MoE Synthesis

> **Scope & Provenance**: Deep commit-history forensics + tip-of-`main` source-tree and kernel audit across:
> 1. **`Niko1221/Strata`** (`https://github.com/Niko1221/Strata`, `v0.2.29`, 11,368 commits, 59.7K stars) — Cross-vendor C++17 / CUDA (`sm_60..sm_120`) / AMD HIP (`gfx906..gfx1201`) / Intel SYCL (`Arc B50..B70` Xe2 ESIMD+XMX) / Apple Metal (`M1..M5 Max` MPP) hybrid out-of-core inference engine.
> 2. **`RustingStudio/RustingStrata`** (`https://github.com/RustingStudio/RustingStrata`, `v1.8.2`, Pure Rust 2024, zero-`ggml`) — GGUF VRAM-exceeding MoE engine over CUDA/NVRTC + Vulkan 1.3 (`ash` + `VK_KHR_cooperative_matrix` + `VK_EXT_conditional_rendering`) + AMD HIP (`hiprtc`).
>
> **Cross-Pollination Baseline**: Compared and synthesized against our existing 10-runtime synthesis (`llama.cpp`, `MLX`, `vLLM`, `SGLang`, `TensorRT-LLM`, `TensorRT-Edge-LLM`, `LiteRT-LM`, `ONNX Runtime`, `ExecuTorch`, `MNN`).
>
> **Taxonomy Tags Used Throughout**:
> - `[Common]` — Hardware- and backend-invariant algorithmic, mathematical, or systems invariant.
> - `[Platform-Specific: cuda-nvidia]` — NVIDIA CUDA / PTX / Tensor Core / Hopper-Blackwell DSMEM-PDL-VMM specific.
> - `[Platform-Specific: amd-rocm-hip]` — AMD CDNA / RDNA3 / RDNA3.5 APU (`gfx1151` Strix Halo) / RDNA4 (`gfx1201`) HIP/ROCm specific.
> - `[Platform-Specific: vulkan-intel-xpu-webgpu]` — Vulkan SPIR-V / BAR write-combining / Intel Arc Xe2 SYCL ESIMD+XMX specific.
> - `[Platform-Specific: apple-silicon-metal]` — Apple Silicon UMA / Metal 3 & Metal 4 `MPP` / macOS VM specific.
> - `[Platform-Specific: mobile-npu-arm-cpu]` — Host CPU SIMD (`AVX-512 VNNI`, `NEON`), NUMA, OS page-cache/hugepage, or edge memory-tier specific.

---

## 1. Executive Summary: Why Strata Changes the 10-Runtime Landscape

Our existing 10-runtime synthesis bifurcated inference engines into **datacenter HBM-resident engines** (`vLLM`, `SGLang`, `TRT-LLM` — assuming weights + KV fit in GPU HBM) and **edge/local single-tier engines** (`llama.cpp`, `MLX`, `LiteRT-LM`, `ExecuTorch`, `MNN`, `TRT-Edge-LLM` — relying on static `-ngl` layer splits, `mmap`, or unified memory).

**`Niko1221/Strata` and `RustingStudio/RustingStrata` occupy and dominate a third regime that none of the 10 runtimes treat as a first-class co-designed systems problem**: **3-tier (`VRAM <-> Pinned/NUMA Host RAM <-> O_DIRECT NVMe SSD`) sub-millisecond out-of-core execution of massive sparse hybrid architectures** (`24,576`-expert MoEs, `Gated DeltaNet` + `QSA` sparse attention, `Absorbed MLA`, looped `SWA+Global` cores, `28.8 GB` per-layer n-gram/PLE embeddings, and multi-token/block-diffusion speculative verification) on **12–24 GB consumer GPUs**.

### Headline Quantitative Proof Points
| Workload & Hardware | Engine & Mode | Prompt (`tok/s`) | Decode (`tok/s`) | Baseline Comparison |
|---|---|---:|---:|---|
| **`Qwen3.8-Flash-Next` (`Q2_0`, 66 GB + 28.8 GB NVMe PLE)** on **RTX 5070 12 GB** + 64 GB DDR5 | `Niko1221/Strata` (`--ple-io direct`, VMM elastic KV, MTP/DFlash2) | **2,171** (32K)<br>**2,107** (128K) | **93.0** (4K)<br>**73.7** (128K)<br>**60.3** (262K) | Runs a ~95 GB total footprint model at 60–93 tok/s up to **262K context** on a **12 GB** card |
| **`Inkling-2-Mini` (48-visit looped `8 Global + 40 SWA`)** on **RTX 5070 12 GB** / **RTX 5090 32 GB** | `Niko1221/Strata` (`TC_ATTN` + VMM `KvElastic`) | — | **42.7** (128K, 5070)<br>**27.8** (262K, 5070)<br>**238.0** (128K, 5090) | **5.27×–6.78×** faster than host-RAM KV offload (`8.1` / `4.1 tok/s`) on 5070; **2.83×** from `TC_ATTN` on 5090 |
| **`Qwen3.6-35B-A3B UD-Q5_K_M` (25.2 GiB, 1/3 experts in VRAM)** on **RTX 3060 12 GB** + Ryzen 5 7600X | `RustingStrata` (CUDA + zero-sync CPU mailbox + online `adapt`) | **1,530** (4K) | **80.5** | **+25.0% decode** (`80.5 vs 64.4`) & **+36.4% prefill** (`1,530 vs 1,122`) vs `llama.cpp` |
| **`Qwen3.6-35B-A3B UD-Q2_K_XL` (11.7 GiB)** on **RTX 3060 12 GB** | `RustingStrata` (CUDA & Vulkan, `--mtp 1`) | — | **118.2** (CUDA, `mtp 0`)<br>**117.3** (Vulkan, `mtp 0`)<br>**160.0 / 158.0** (`mtp 1`) | **+72.8% raw** (`118.2 vs 68.4`) and **2.34× with MTP** (`160 vs 68.4`) vs `llama.cpp`; Vulkan matches CUDA within **0.8%** |
| **`Qwen4-35B-A3B UD-Q5_K_M` (39.5 GB, >3× VRAM)** on **RTX 3060 12 GB** | `RustingStrata` (1-client / 4-client server) | **1,533** (8K) | **67.5** (1-cli)<br>**79.3** (4-cli) | **+53.8% 1-client** (`67.5 vs 43.9`) and **+65.2% 4-client** (`79.3 vs 48.0`) vs `llama.cpp` |
| **`DeepSeek-V4.1-Flash` (249 GB)** on **RTX 3060 12 GB** + 30 GB RAM | `RustingStrata` (NVMe + `Pages::Drop` 2/3 rule) | — | **2.0–3.6** | **2.4×–6.7×** faster than `llama.cpp` (`0.3–1.5 tok/s`) when model > **8× Host RAM** |

### Top 10 Paradigm-Shifting Discoveries Uncovered in Commit History & Tip-of-`main` Kernels
1. **Orthogonal In-Domain Rotated Block KV (`SealKV` `seal4`/`seal2` & `TurboQuant` `turbo4`/`turbo3`/`turbo2`)**: Rotating Q, K, and V via signed FWHT-128 lets attention execute **entirely in the Hadamard domain** with **zero per-token inverse FWHT** (only 1 FWHT on `Q` and 1 inverse FWHT on the final output), while `SealKV` subtracts 4-bit 16-token **per-channel block means** before 4-bit/2-bit **Lloyd-Max** residual coding and lags sealing by `32 > 16` tokens so CUDA-graphed speculative rollbacks never touch sealed blocks (`5.00 GiB -> 1.39 GiB` `seal4` w/ **100% Top-1 match**, `0.76 GiB` `seal2` @ 256K).
2. **Provably Exact 2-Pass & Zero-Materialization Sparse Indexers (`qsa_two_pass.hpp`, `STRATA_QSA_LSA_SCAN`)**: Outward-rounded Cauchy-Schwarz + `16`-ULP MMA error certificates filter `1xTF32` block scores and re-run `3xTF32` *only* on boundary-straddling blocks (**100% bit-exact top-k IDs, order, and ties**), while LSA's 3-pass Floyd-Rivest SMEM histogram + tiled compaction cuts 1M-context HBM score writes **`40 GiB -> ~250 MiB` (160×)**.
3. **VMM Physical-Chunk Donation Between Cold Experts and Elastic KV (`VRAM_ELASTIC.md`, `ink_elastic_kv_ssd.cuh`)**: Instead of spilling overflowing KV to PCIe host RAM (`5.3×–6.8×` decode collapse), unified 2 MiB VMM physical chunks (`cuMemMap` / `hipMemMap`) are dynamically reclaimed from the coldest cached MoE experts (protecting `3×`-looped core layers) and mapped into growing global KV + QSA indexer pools, backed by a 3rd-tier `O_DIRECT` 64 KiB-multiple NVMe SSD pager that runs **1M context in `<13.5 GiB` host RSS**.
4. **Cross-Model Live Hybrid `Cache Bridge` (`3b4c803c4`, `q4_cache_bridge.hpp`)**: Analytically un-rotates partial RoPE in **FP64**, injects target token embeddings, re-projects QSA K/V + raw 128-d indexer keys, maps `[128, 128]` GDN recurrent state in **$O(1)$ of sequence length** via learned two-sided linear matrix maps $A \cdot S \cdot B$ (bridging `.strata` grouped vs GGUF tiled head layouts), and replays only `12` tail tokens — migrating live long-context hybrid caches across different models with **zero re-prefill**.
5. **`MonoMoE` Weight-Major `SwapAB` + Bitwise-Identical Fused `s_gemv_pair`**: Swapping Weight to Tensor Core `M=16` and Token `1..8` to `N=8` (`mma.sync.aligned.m16n8k32`) eliminates **100% of Tensor Core lane waste** at `M=1..8` decode/verify windows, while `s_gemv_pair.cu` fuses `gate + up + SwiGLU` into 1 warp-per-pair kernel with **100% bitwise parity**.
6. **Zero-Sync CPU-GPU Mailboxes + Watchdog-Safe Vulkan Spin-Wait (`cpu_worker.rs`, `hybrid_doorbell.cu`, `mb_wait.glsl`)**: Eliminating per-MoE-layer `cudaStreamSynchronize` (`48 syncs/tok` in `llama.cpp`) via mapped-memory doorbells, self-hosted physical-core-pinned worker pools, `MOVNTDQA + mfence` BAR write-combining reads, and bounded Vulkan spin-waits with `VK_EXT_conditional_rendering` cold-drive recovery delivers **99.2% of CUDA throughput on pure Vulkan**.
7. **2-Layer Shared-Expert-Residual `RouterLookahead v2` + `ForesightSwap` + `ExchangeStorage` Slot Rotation + `STRATA_ROUTE_PRIOR`**: Adding `shared_out` to `x_post_attn` predicts `L+1/L+2` routers early enough to hide PCIe/NVMe prefetches into transient `ForesightSwap` VRAM slots (`#2134` `hold`/`unhold` race-safe), `ExchangeStorage` swaps size-classed mixed-quant experts via **zero-copy atomic slot-ID rotation**, and `route_prior.cu` nudges router *selection* by `+\lambda` toward VRAM-resident experts while keeping router *weights* unbiased.
8. **Exact 2-Stage Bit-Plane LM Head (`vhead_bitplane.cu`)**: Losslessly splits `248K × 2048` quantized LM heads into a 4-bit `hi_tiled` plane + upward-rounded FP16 residual norms `rho_sb[n_out][8]`, runs INT8 Tensor Core upper-bound screening + a **`1.5 us` 1-warp Seed Pass** (cutting pruning margin **2×**), and evaluates exact rows only on survivors (**100.000% exact greedy argmax** at ~half LM-head bandwidth).
9. **CUDA-Graph-Capturable Tree Verify (`AttnWinDev`), Zero-Rollback `DFlash2` Block-Diffusion Drafter & Token-Keyed Gumbel-Max `CoupledDraft`**: Device-resident position/ancestor tables + 3-token indexer tail save enable full speculative tree rollback inside a **single captured CUDA graph**; `DFlash2` drafts 7 tokens in 1 pass with a committed-only ring (`0` rollback cost); and `STRATA_SPEC_GUMBEL=1` couples draft and target stochastic picks via `(seed, counter, token_id)` Gumbel noise so 1-token candidate shifts never decorrelate inverse-CDF draws.
10. **Non-Obvious Hardware Counter-Laws**: FP8 KV **regresses** AMD RDNA4 (`-17%` @ 32K) and Apple M5 Max (`-12%`); Intel Arc B70 async KV prefetch **corrupts token 1** and loses `15%`; CUDA 12.8 `cudaMemcpyBatchAsync` yields **0.0% E2E gain**; Host-RAM KV (`STRATA_KV_HOST`) **speeds up sparse QSA (`+16.6%`)** by freeing VRAM for 7.4× more experts, yet **collapses dense GQA (`-55%`)**.

---

## 2. Attention, Hybrid Recurrence (GDN), Absorbed-MLA & Sparse Indexers Across 5 Backends

### 2.1 Hybrid Gated DeltaNet (`GDN`) + Sparse/Sliding Attention Architecture
Modern models targeted by Strata (`Qwen3.8-Flash-Next`, `Qwen4-35B-A3B`, `Qwen3.6-35B-A3B`, `Hy4-Flash`) interleave linear recurrent **Gated DeltaNet (`GDN`)** layers (e.g., 36 or 30 layers) with **Query-Sparse Attention (`QSA`)** layers (12 or 10 layers), often widened by `hc = 4` Gated Residual (`GR`) streams (`10,240`-dim stream; config-named `hc_count=4`, distinct from Sinkhorn `mHC`) or looped (`Inkling-2-Mini`: 16 layers × 3 core loops = `8` global full-attention visits + `40` `SWA-1024` sliding-window visits).

#### Silent Layout Bug: The GDN Head-Pairing Contract (`GDN_CONTRACT.md`, `gdn_pairing.hpp`) — `[Common]`
- **Geometry**: `S = 128` state dim, `HK = 16` Q/K heads, `HV = 48` V heads (`VPK = HV / HK = 3` value heads per Q/K head).
- **The Trap**:
  - **GGUF (`llama.cpp` convention)**: Uses **tiled (`repeat_interleave` / modulo)** pairing: `qh = vh % HK` (`vh` `0, 16, 32` share `qh = 0`).
  - **`.strata` native & HuggingFace (`repeat_kv`)**: Uses **grouped (contiguous)** pairing: `qh = vh / VPK` (`vh` `0, 1, 2` share `qh = 0`).
- **Why It Is Deadly**: Mismatching `GdnHeadPairing` produces **zero NaNs, finite norms, and plausible-looking logits** on layer 0 (`cosine ~ 0.41`, `16/48` diagonal heads accidentally match!), decaying silently to **`cosine = 0.008`** by layer 47 (pure gibberish). Strata enforces an explicit `enum class GdnHeadPairing { Grouped, Tiled }` across every CUDA, HIP, SYCL, Metal, and CPU path and translates between them in `q4_cache_bridge.hpp`.

#### 3-Tier GDN Prefill & Sublayer Megakernel Fusions
- **CUDA 3-Tier GDN Prefill (`DETAILS.md`, `#3779`)** `[Platform-Specific: cuda-nvidia]`:
  1. `gdn_rec_tc` (`T >= 128`, `S = 128`, `sm_80+`, `122 KB` dynamic SMEM): Reformulates sequential delta updates across `C = 64` tokens via strict lower-triangular $(I + L)^{-1}$ forward substitution + `mma.sync` Tensor Core state GEMMs.
  2. `gdn_rec_chunked` (`C = 32` tokens/chunk): **1.8× faster** GDN recurrence on RTX 5090 (`3.2 ms -> 1.8 ms/layer` @ 8K).
  3. `gdn_rec_kh_kernel`: Short-chunk / decode per-head scan.
- **Mirage-Style 2-Sublayer Static PDL Megakernel (`12a9fc29c`, `q4_sublayer_mega.cuh`)** `[Platform-Specific: cuda-nvidia]`:
  - Collapses `q4lite` `T=1` decode into two persistent sublayer megakernels (`k_q4_attn_or_gdn_sublayer` + `k_q4_moe_hc_sublayer`):
    - **Pre-poll state prefetch**: Loads `[128, 128]` FP32 GDN state `S_h` (4 floats/lane × 4 warps) into registers **before** polling `0xFFFFFFFF` sentinel-armed inputs.
    - **Zero-memset CUDA Graph self-rearm**: Immediately writes `0xFFFFFFFF` back to consumed input slots so captured CUDA graphs replay with **zero `cudaMemsetAsync` nodes**.
    - **Early `done_cnt` release**: Signals `done_cnt` **before** writing updated `S_h` (`48 × 64 KiB = 3 MiB`) back to HBM, overlapping state writeback with `hc_post_mix + next_hc_pre` and firing Hopper/Blackwell **`cudaTriggerProgrammaticDependentLaunch()` (`PDL`)** + L2 weight prefetch into `k_q4_moe_hc_sublayer`.
- **AMD HIP `gfx11` WMMA GDN & Strix Halo `gfx1151` Fusions (`AMD_HIP_PERFORMANCE.md`, `STRIX_HALO.md`)** `[Platform-Specific: amd-rocm-hip]`:
  - `gfx11` RDNA3 uses a 16-token chunked WMMA recurrence (`STRATA_HIP_GDN_CHUNK=0` opt-out).
  - On bandwidth-bound `gfx1151` APU, `STRATA_GDN_HEAD=1` + `STRATA_GDN_PP=2` (ping-pong register prefetch) + `STRATA_GDN_CONVL2=1` (fuses `conv1d + SiLU + per-head L2 norm`, eliminating `[T, 8192]` intermediate round-trip) + `STRATA_GDN_NOY=1` (drops dead pre-norm buffer) saves ~100 launches/token.
- **Apple Metal FP16 `inf * 0 = NaN` GDN Trap (`MAC.md`)** `[Platform-Specific: apple-silicon-metal]`:
  - In FP16 GGUF/quantized GDN projections, extreme pre-activations produce `±inf`; multiplying by a `0` gate yields IEEE `NaN` that permanently poisons the `[128, 128]` recurrent state across all future turns. Metal kernels explicitly scrub non-finite inputs before recurrence updates.

---

### 2.2 Sparse Attention (`QSA` / `LSA`) & Exact Multi-Pass Indexer Stack
In `QSA` (`Qwen3.8-Flash-Next`, `Qwen4`), a lightweight 128-dim single/multi-head **indexer** scores 4-token KV cells (`cap = 512` selected cells = `2,048` tokens attended out of `128K–1M`). At `>=128K` context, **the indexer — not attention itself — becomes the dominant memory-bandwidth and HBM-footprint bottleneck** if implemented naively. Strata solves this with five stacked breakthroughs:

1. **`QSAROWS` Multi-Query Register Reuse + 6-Shuffle Butterfly (`STRATA_QSA_ROWS=1`, `QSAROWS.md`)** `[Platform-Specific: cuda-nvidia]`:
   - During speculative verification (`T = 5..16`), instead of scanning the 131K-token indexer cache once per query row, `qsa_scores_rows_kernel<NQ>` (`NQ = 1..4`, `44..94` regs/thread -> `8–12` warps/SM) loads each `int8` key + FP16 scale **once** across all `NQ` verify queries, using a 6-step `__shfl_xor_sync` cross-head butterfly (`4` lanes × `8` heads = `32` warp lanes).
   - **Measured**: Cuts 131K indexer scan time **`101.2 us -> 54.6 us` (`1.85×`)** on RTX 2080 Ti with **bit-exact** top-k parity.

2. **Provably Exact 2-Pass `1xTF32 -> 3xTF32` Error-Bounded Filter (`STRATA_SELECT_TWO_PASS=1`, `qsa_two_pass.hpp`)** `[Common]` + `[Platform-Specific: cuda-nvidia]`:
   - `3xTF32` emulation (required for exact FP32 indexer fidelity on Ampere/Ada/Blackwell Tensor Cores) executes `48` `m16n8k8` MMAs per tile (`3×` slower than `1xTF32`'s `16` MMAs).
   - **Mathematical Guarantee**: Precomputes per-row high/low split L2 norms $\|k_h\|, \|k_l\|$ on write (`qsa_knorm_kernel`) and per-query split norms (`qsa_qbound_kernel`) using **outward IEEE rounding (`__fadd_ru`, `__fmul_ru`, `__fsqrt_ru`)** to form a strict per-block error bound:
     $$\varepsilon_b = \|k_l\|_b P + \|k_h\|_b Q + 2^{-100}$$
     Pass 1 runs fast `1xTF32` (`16` MMAs) and finds the rough $k$-th threshold $T_1$ with max window error $E$. Pass 2 runs `3xTF32` (`48` MMAs) **only on blocks whose uncertainty interval $[S_1(b) - \varepsilon_b, S_1(b) + \varepsilon_b]$ straddles $[T_1 - E, T_1 + E]$**, guaranteeing **100.000% bit-identical top-k block IDs, ordering, and tie-breaking** (`+5.2%` 256K prefill on RTX 3090).

3. **`LSA` Zero-Materialization 3-Pass QSA Indexer (`916715005`, `STRATA_QSA_LSA_SCAN`)** `[Common]` + `[Platform-Specific: cuda-nvidia]`:
   - Materializing `[T_chunk, N_blocks]` FP32 indexer scores at `N = 1M` (`262,144` 4-token blocks × `40,960` chunk rows) writes **40 GiB of transient HBM** per layer!
   - **3-Pass Zero-Materialization Pipeline**:
     - **Pass 1 (Sampled Threshold)**: Stride-24 `m16n8k16` MMA sample + 256-bin shared-memory histogram selects Floyd-Rivest conservative threshold $\theta_i$ with **zero global score writes**.
     - **Pass 2 (Tiled Filter & Compact)**: Streams 256-block K tiles across 64 queries (`16×` K L2 reuse) and compacts only `(score, block_id)` pairs with `score >= theta_i - 1e-4` (**cuts 1M-context HBM writes `40 GiB -> ~250 MiB`, a 160× reduction**; automatic exact fallback if `cand_cnt > CAND_CAP` or `< k_need`).
     - **Pass 3 (Exact Radix Cutoff)**: 4-pass 8-bit SMEM radix select on `(ordered_fp32(score) << 32) | (~uint32(block_id))`, paired with **`1.125 × 2^e` bucketed decode CUDA graphs** (`<=12.5%` padding waste across growing contexts).

4. **Semantic Mutual-NN Ward Clustering (`067400028`, `--qsa-lsa`)** `[Common]`:
   - Compresses completed 512-token windows (`128` 4-token blocks) into `64` BF16 semantic centroids (`<=8` blocks/centroid) via iterative **mutual nearest-neighbor Ward merges** ($\Delta = \frac{n_a n_b}{n_a + n_b}\|c_a - c_b\|^2$), keeping the first `4` sink blocks and last `512` local tokens (`128` blocks) unmerged. Decode scores `N/8` centroids (`8×` reduction) and expands only top-`M` centroids back to raw 4-token blocks.

5. **Strix Halo `STRATA_HALO_Q4` INT8 Indexer + 16-Block Envelopes + Single-Stream Batched Slot Decode (`q4_attn.hpp`, `halo_q4.hpp`)** `[Platform-Specific: amd-rocm-hip]`:
   - Hardware-gated specifically to `gfx1151` integrated APUs (`cu == 40` or `20` WGP mode): stores compact INT8 indexer keys `ix_i8` (`128 B/tok`) + **16-block (`64`-token) upper-bound envelopes `ix_env`** (`16 B/env`) for hierarchical screening (`STRATA_HALO_Q4_EXACT=1` restores bitwise greedy parity), backed by `StrixRadixPagedArena` (`16`-token pages) and `attn_decode_batch_slots` (executes `B <= 64` server slots in one wave on `stream` with **zero OS threads or HIP stream forks**).
   - On Hopper/Blackwell (`sm_90+`), `qsa_block_topk_cluster` uses **8-CTA Distributed Shared Memory (`DSMEM`)** cluster radix select.

---

### 2.3 Speculative Tree Rollback Inside Captured CUDA Graphs (`AttnWinDev`) & `TC_ATTN`
- **Graph-Capturable Speculative Tree Attention (`AttnWinDev`, `q4_attn.hpp`)** `[Platform-Specific: cuda-nvidia]`:
  - Standard runtimes exit CUDA Graphs on speculative tree verification because accepted/rejected branch lengths and KV write offsets are only known dynamically on device.
  - Strata places all step/position/ancestor tables (`pos_q`, `pos_k`, `pos_i`, `steps`, `posc`, `steps_kv`, `steps_win`) in device memory (`AttnWinDev`). Because QSA's 4-token block pooling mixes `0..3` prior tokens with speculative tokens at cell boundaries, `attn_window_tree_dev` saves **only the 3-token raw indexer tail (`tail_save[3][ixd]`)** before appending draft branches, and `attn_window_commit_dev` restores `tail_save` and re-appends only the winning branch tokens — **100% inside a captured CUDA graph, bitwise-identical to `T=1` greedy decode**.
- **Inkling `TC_ATTN` Verify-Group Tensor-Core Split-K (`INKLING_SM120.md`)** `[Platform-Specific: cuda-nvidia]`:
  - Looped models (`Inkling-2-Mini`) execute 48 attention visits/step; at `M = 5..16` speculative verify tokens, scalar warp-per-(token, head) decode kernels re-read the entire 128K KV cache `M` times!
  - `TC_ATTN` packs all `M <= 16` verify queries × `GQA = 2` heads into Tensor Core tiles (`m16n8k16`), reading each K/V block **once per verify group**: **7×–12× faster per attention visit** at 128K on RTX 5070, boosting RTX 5090 128K decode **`84 -> 238 tok/s` (`2.83×`)** and 262K **`47 -> 150 tok/s` (`3.19×`)**.

---

### 2.4 Clean-Room Absorbed-MLA Latent Attention (`mla_latent_attn.cu`) — `[Common]` + `[Platform-Specific: cuda-nvidia]`
For DeepSeek/Ling MLA models (`R = 512` compressed KV rank, `P = 64` RoPE key dim, `W = 576` unified row width), `mla_latent_attn.cu` implements absorbed latent attention:
$$S = \text{scale} \cdot \left(q_{\text{abs}} \cdot c + q_{\text{rope}} \cdot k_{\text{pe}}\right), \quad O = \sum_t \text{softmax}(S_t) \, c_t$$
- **Head-Grouped Shared-Memory Tile Reuse (`RM = 16`)**: One CTA processes `RM = 16` consecutive query heads (`4` warps × `16`-key stages in SMEM = `38,400 B`), loading each `576`-dim latent `(c, k_pe)` row **once** from paged/contiguous FP16/BF16/FP8 KV for all 16 query heads.
- **Warp Butterfly Reduce-Scatter (`Rs<N, MASK>`)**: Accumulates 16 dot products simultaneously across 32 warp lanes and uses a 4-stage `__shfl_xor_sync` **reduce-scatter** so lane `l & 15` ends up holding key `l & 15`'s exact scalar logit without SMEM transpose.
- **Unified Sparse + Sliding Window + Sink + 64-Slot `unit_any` Skip + Adaptive Split-K + PDL**: Supports paged `block_table`, sparse `sel`/`sel_mask`, sliding `window`, per-head `sinks` (`expf(sink - m)` denominator term), a 64-slot `__ballot_sync` `unit_any` fast skip over masked blocks, `griddepcontrol.wait` (`sm_90+` PDL), and adaptive split-K (`kDefaultSplitCap = 64` widening to `kMaxSplit = 256` at `context >= 64K`).

---

### 2.5 `KVA`: Approximate Late-Layer Prefill (`KVA.md`) — `[Common]`
- **Empirical Discovery**: On cold prompts (`T >= 4096`), running layers `0..35` (`75%` of depth) normally and then on late layers `36..47` **skipping all MoE FFN dispatches, shared experts, attention outputs, and 4-stream Gated Residual (`GR` / `hc_count=4`) updates** — computing *only* GDN state recurrence + QSA K/V + indexer keys directly from layer 36's frozen `10,240`-dim `GR` stream (`--kva-split 36 --kva-exact-tail 2048`) — yields **`+12% to +28%` prefill throughput** while keeping `585/606` exact multi-needle extractions (`96.5%`)!
- **Why Identity Beats Learned Projectors (Negative Result)**: Fitting a rank-256 ridge projector $h_L \approx h_{36} A B$ (`6,144` rows) degraded relative state error to **`> 0.80`**, whereas **zero-parameter identity reuse** of `h_36` achieved **`0.153`** relative error on QSA K/V and **`0.339`** on GDN recurrent state (because GDN compounds step errors recurrently while QSA K/V is per-position independent — explaining why `--kva-exact-tail 2048` is mandatory to flush GDN state before decode).

---

## 3. KV Cache Management: Rotated Codecs, 3-Tier VMM/RAM/NVMe Elasticity & Cross-Model `Cache Bridge`

### 3.1 Backend-Aware `--kv auto` Law: Why FP8 KV Hurts RDNA4 & Apple Metal (`INKLING_KV.md`, `ink_kv_rule.hpp`)
Unlike runtimes that treat quantized KV (`FP8` / `Q8_0`) as universally faster, Strata benchmarked per-backend instruction/unpack overhead vs bandwidth savings and codified **opposite defaults per vendor**:
- **`[Platform-Specific: cuda-nvidia]`**: **`FP8 (E4M3)` default** — `KL = 0.005` bits (`97.9%` greedy top-1 match), **2.5× faster** 32K decode on RTX A4000 (`33 -> 83 tok/s`), **+24%–27%** at 64 parallel slots on RTX 5070 / 5060 Ti.
- **`[Platform-Specific: amd-rocm-hip]`**: **`FP16` default** (switches to `FP8` *only* when `--parallel >= 16` on `<= 36 GiB` cards) — on **Radeon AI PRO R9700 (`gfx1201` RDNA4)**, software FP8 unpack inside HIP attention **regresses single-stream decode `-7%` at 4K (`88 -> 82 tok/s`) and `-17%` at 32K (`72 -> 60 tok/s`)**!
- **`[Platform-Specific: apple-silicon-metal]`**: **`FP16` default** — on **Apple M5 Max (`800 GB/s` UMA)**, Metal has no native FP8 MMA/texture path, so FP8 unpack ALU overhead **regresses decode `-10% to -12%` at 4K–16K (`145 -> 130 tok/s`)**!

---

### 3.2 Orthogonal In-Domain Hadamard KV Codecs (`--kv k8v4`, `SealKV`, `TurboQuant`) — `[Common]`
Both `Niko1221/Strata` and `RustingStudio/RustingStrata` independently prove that **naive `Q4_0` KV quantization degrades perplexity `+8% to +12%`**, whereas **orthonormal Walsh-Hadamard rotation (`D · FWHT`) executed entirely in the rotated domain** makes 4-bit, 3-bit, and even 2-bit KV near-lossless with **zero per-token dequant-rotation overhead**:

1. **`--kv k8v4` & Deterministic Warp Tie-Breaking (`kv_q4.cu`)** `[Common]` + `[Platform-Specific: cuda-nvidia]`:
   - Pairs INT8 Keys (`q8_0`) with FWHT-256 rotated 4-bit Values (`q4_0`, group 32), saving **23% KV memory over INT8** (`3.125 MiB` vs `4.125 MiB` per 2K page).
   - **Subtle Warp-Divergence Bug Fixed in `kv_q4.cu:38`**: When finding group `amax` and signed `mval` across warp lanes, opposite-sign ties (`+x` vs `-x`) in `__shfl_xor_sync` can pick `+x` in half the lanes and `-x` in the other half, producing **two different quantization scales inside the same group**! Strata enforces strict tie-breaking: `if (a > amax || (a == amax && v > mval))`.

2. **Blackwell `SealKV` (`seal4` ~4.41-bit / `seal2` ~2.41-bit, `q4_sealkv_bw.hpp`, `q4_sealkv_bw.cu`)** `[Common]` + `[Platform-Specific: cuda-nvidia]`:
   - Compresses `Qwen4-35B-A3B`'s 256K KV cache from `5.00 GiB` (FP16) / `2.58 GiB` (FP8) to **`1.39 GiB` (`seal4`, 100% Top-1 greedy match)** or **`0.76 GiB` (`seal2`, fits 256K on 16 GB RTX 5080/5070 Ti)**.
   - **3-Zone Speculative-Rollback-Safe Layout**:
     - `k_sink / v_sink` (`[0, 128)`): Unsealed exact FP16 attention sink.
     - `k_ring / v_ring` (`[sealed_until, end)`, 256-token ring `pos & 255`): Exact FP16 recent window.
     - `k_seal / v_seal` (`[128, sealed_until)`, 16-token blocks): Lags `end` by **`kSealLagToks = 32 > kAttnVerifyMax (16)`** so `<= 16`-token speculative tree rollbacks inside CUDA Graphs **never unseal or touch `k_seal / v_seal`**!
   - **Block-16 Channel-Mean + Rotated Lloyd-Max Codec**:
     - Applies golden-ratio Rademacher signs × `warp_fwht128`, computes the 16-token **per-channel mean** quantized to 4-bit (`mean_q4[64]` + `mean_scale_f16`), **reconstructs `mu_hat` from the exact stored FP16 `mean_scale`** (eliminating drift), computes per-token residual standard deviation `tok_std_f16[16]`, and quantizes normalized residuals to 4-bit (`SealBlock4 = 1136 B = 71 B/tok/half`) or 2-bit (`SealBlock2 = 624 B = 39 B/tok/half`) **Gaussian Lloyd-Max centroids** via 4-step branchless binary search.
     - Attention rotates `Q` once (`D·H·q`), computes `<q_rot, k_seal>` and weighted `v_seal` accumulation **directly in the rotated domain**, and applies `1` inverse FWHT to the final sealed value sum!

3. **`RustingStrata` `TurboQuant` (`turbo4`, `turbo3`, `turbo2`, `turbo4-3/4-2/3-2` + 1-Bit QJL, `src/kv_turbo.rs`, `arXiv:2504.19874`)** `[Common]`:
   - Applies double-signed `WHT-128` (`D(s2) · H · D(s1)` from SplitMix64 layer/K-V seed) on store and `Q` projection.
   - **`turbo3` (`50 B / 128` = 3.125 bpw)** packs 2-bit positive Gaussian Lloyd-Max magnitudes (`[0.3036, 0.9678, 1.7241, 2.7161]`) + 16 B sign bitmask + **reconstruction-corrected FP16 norm** `scale = l2 / sqrt(sum c_i^2)` so decoded vectors preserve exact L2 norm (`Q_rot · K_rot` dot-product unbiasedness), with optional **1-bit Quantized Johnson-Lindenstrauss (`QJL`)** residual sign sketches (`qjl_pack`).

---

### 3.3 VMM Physical-Chunk Donation (`KvElastic`) & 3-Tier `VRAM -> Host RAM -> O_DIRECT NVMe` 1M-Context Paging
1. **Unified Expert-to-KV VMM Donation (`VRAM_ELASTIC.md`, `INKLING_KV.md`, `STRATA_HIP_VMM`, `5173db096`)** `[Platform-Specific: cuda-nvidia]` + `[Platform-Specific: amd-rocm-hip]`:
   - **Problem**: Pre-allocating 256K KV starves the MoE expert cache at short contexts; overflowing KV to host RAM collapses 128K–262K decode by **`5.3×–6.8×`**.
   - **Mechanism**: Reserves contiguous virtual address ranges (`cuMemAddressReserve` / `hipMemAddressReserve`) for global KV + QSA `ix_pooled` (`B4` Blackwell fix) and maps **2 MiB physical chunks** on demand by **evicting the coldest cached MoE experts** (`1×`-visited layers donate before `3×`-looped core layers!) and returning chunks to the expert cache the instant a request finishes or shrinks (`shrink_to`). Includes a live WDDM/DXGI OS VRAM pressure monitor (`192 MiB` shrink / `512 MiB` grow hysteresis).
   - **Measured Speedup**: RTX 5070 12 GB (`Inkling-2-Mini`): **`8.1 -> 42.7 tok/s` (`5.27×`)** @ 128K; **`4.1 -> 27.8 tok/s` (`6.78×`)** @ 262K. RTX 4060 Ti 16 GB @ 200K: **`8.3 -> 27.0 tok/s` (`3.25×`)**.
   - **CRITICAL AMD HIP VMM Page-Fault Trap (`5173db096`)** `[Platform-Specific: amd-rocm-hip]`: On Radeon AI PRO R9700 (`gfx1201`, ROCm 7.10), calling `hipMemsetAsync` on each VMM array immediately after `hipMemMap + hipMemSetAccess` before mapping the remaining arrays of the pool triggered `amdgpu` shader write page faults at `pool + 2 MiB` on **50% of runs**. **Fix**: Map and set access on **every** array in a VMM growth step *before* issuing any zero-fill kernels.

2. **3-Tier 1M-Token Elastic Global KV (`ink_elastic_kv_ssd.cuh`, `STRATA_INK_ELASTIC_1M=1`)** `[Common]` + `[Platform-Specific: cuda-nvidia]`:
   - Extends `Inkling-2-Mini`'s 8 global KV layers (`40` SWA-1024 layers stay permanently in `<=240 MiB` VRAM rings) across three tiers:
     - **Tier 0 (VRAM)**: `[0, dev_cap)` hot prefix.
     - **Tier 1 (Mapped Host RAM)**: `[dev_cap, ssd_base)` dynamically capped by Linux **`cgroup v2` (`memory.max - memory.current`), `cgroup v1`, `/proc/meminfo MemAvailable`, and `VmRSS` (`82%` cap)** or Windows `GlobalMemoryStatusEx` / `GetProcessMemoryInfo`.
     - **Tier 2 (`O_DIRECT` NVMe SSD)**: `[ssd_base, 1,048,576)` in **2048-token pages** whose byte sizes (`FP16 = 8 MiB`, `FP8 = 4.125 MiB`, `K8V4 = 3.125 MiB`) are **exact multiples of 64 KiB**, satisfying Linux `O_DIRECT` / Windows `FILE_FLAG_NO_BUFFERING` sector alignment with zero padding! Double-buffered `66–128 MiB` `cudaHostAllocPortable` staging streams cold pages during attention split-K, with automatic fallback from `O_DIRECT` to buffered `pread/pwrite + POSIX_FADV_DONTNEED` on Docker `overlayfs`/`tmpfs` (`EINVAL`) — **running 1M tokens on a 16 GB RAM PC in `<13.5 GiB` `VmRSS`**.

3. **The Host-RAM KV Offload Crossover Law (`RustingStrata` `STRATA_KV_HOST`, `host_attn.rs` & `Strata` `48db640eb`)**:
   - **`[Common]` Sparse vs Dense Crossover (`STRATA_KV_HOST`)**: Moving KV to pinned host RAM on a 6 GB GTX 1660 Super frees VRAM for **7.4× more cached MoE experts (`333 -> 2,453`)**:
     - **Sparse Attention (`Qwen4` QSA)**: **WINS `+16.6%` (`34.3 -> 40.0 tok/s` @ 28K)** because GPU attention gathers only top-$k$ selected rows over PCIe while enjoying 7.4× higher expert hit rate!
     - **Dense GQA (`Qwen3.6`)**: **COLLAPSES `-55.0%` (`39.8 -> 17.9 tok/s` @ 28K)** because scanning all 28K KV rows per token saturates host DDR/CPU even with `host_attn.rs`'s contiguous-nibble-permuted AVX-512 VNNI `vpdpbusd` kernel (and loses another `-30%` if 2 MB huge pages are missing!).
   - **`[Platform-Specific: vulkan-intel-xpu-webgpu]` Intel Arc SYCL Async KV Prefetch Trap (`48db640eb`)**: Layer-ahead async KV prefetch (`STRATA_KV_PREFETCH=1`) overlaps PCIe KV DMA with MoE on NVIDIA CUDA, **but on Intel Arc Pro B70 SYCL (`ze_command_list`) it corrupts output from token 1 and runs 15% slower** — must be hard-disabled on SYCL (`INTEL_ARC.md`).

---

### 3.4 Cross-Model `Cache Bridge` (`3b4c803c4`, `q4_cache_bridge.hpp`) & Agentic Hybrid Checkpointing
1. **Strata `Cache Bridge` (`arXiv:2611.12062v1`, `q4_cache_bridge.hpp`)** `[Common]`:
   - Translates live hybrid QSA + GDN conversation caches **from a source model to a different target model** without re-prefilling:
     1. **FP64 Analytic RoPE Un-Rotation**: Applies inverse partial RoPE (`64` rotary dims out of `256`) in **IEEE FP64** (`rope_rotate_inplace(..., inverse=true)`) so fitted ridge maps $W^K, W^V$ are strictly **position-invariant**, plus token-embedding residual injection $E^K e_T(\text{id}_t)$ and raw 128-d QSA indexer projection $W^{\text{ix}} k^{\text{unrot}} + E^{\text{ix}} e_T(\text{id}_t)$, followed by target forward RoPE and rebuild of 4-token pooled `ix_pooled` envelopes.
     2. **$O(1)$-in-Length Two-Sided Linear GDN State Map**: Maps `[128, 128]` recurrent state in constant time regardless of prompt length via learned left/right linear transforms:
        $$S'_{l, qh, u} = \sum_{v=0}^{\text{VPK}-1} A_{l, qh, u, v} \, S_{s(l), qh, v} \, B_{l, qh, u, v}$$
        explicitly translating between `.strata` grouped (`qh * 3 + v`) and GGUF tiled (`v * 16 + qh`) head indices!
     3. **12-Token Exact Tail Replay (`replay_tail = 12`)**: Replays only the final 12 tokens (`>= 3` GDN conv1d states + `>= 9` PLE n-gram history) through the target model, tagged in `SegmentTable` (`native | bridged | tail_replayed`) so multi-turn agentic handoffs never compound bridge error.

2. **Agentic Hybrid State Checkpointing (`MESSAGE_BOUNDARY_CACHE.md`, `PROMPT_CACHE_TAIL.md`, `DETAILS.md`)** `[Common]`:
   - Because GDN `[128, 128]` recurrent states cannot simply truncate a KV pointer on prefix edits/rewinds, Strata pairs token-KV prefix reuse with:
     - **Geometric Checkpoint Thinning (`--prompt-cache-spread`)** + **Non-Chunk-Splitting Near-Tail Checkpoint (`--prompt-cache-tail`)** (saves GDN + conv state at the end of existing prefill chunks rather than splitting chunks and hurting Tensor Core batch efficiency).
     - **Last-User-Message Boundary Checkpoint** (**`-33.1%` edit/regenerate latency**).
     - **Harness-Specific Prefix Normalizers**: Strips varying **Claude Code `x-anthropic-billing-header`** strings and preserves **OpenAI Codex `/compact`** system+tool prefixes across compactions.
     - **Zero-Copy `<think>` Reasoning Rewind (`--conversation-cache-rewind-keep N`)**: Rewinds out completed `<think>...</think>` reasoning spans on subsequent agent turns using pinned GDN checkpoints with **zero KV memory copy**.
     - **In-Place Host Swap (`--conversation-cache-swap-block-mib`)**: Parks inactive 100K-token conversations to host RAM in **`1.1 s` vs `30 s` re-prefill** (and `ple_residency.hpp` `#4518` deliberately **refuses to `mlock` the PLE table** if doing so would shrink `--conversation-cache`!).

---

## 4. Running Models Larger Than VRAM: Why Strata & RustingStrata Beat `llama.cpp`

### 4.1 Root-Cause Diagnosis: Why `llama.cpp` Bottlenecks on Out-of-Core MoEs
When a 25–250 GB MoE model overflows a 12–24 GB GPU, `llama.cpp` either:
1. Splits whole layers (`-ngl`), forcing activations across PCIe and leaving the GPU **100% idle** during CPU layers, OR
2. Uses `-ot exps=CPU`, which keeps attention/shared-experts on GPU but suffers **four compounding penalties**:
   - **48 synchronous stream stalls/token**: `cudaStreamSynchronize` + thread-pool condvar wakeups (`~12–25 us/layer` × 48 = `0.6–1.2 ms/tok` pure sync waste).
   - **Static placement**: VRAM sits half-unused or pinned to uniform layers instead of dynamically caching the skewed power-law hot experts (`~60–80%` hit rate achievable with only `1/3` of experts in VRAM!).
   - **Tensor Core lane waste at `M = 1..8`**: Token-major MMA wastes `50%–93.75%` of `m16` rows on sparse decode/verify groups.
   - **OS `mmap` page-cache thrashing**: Sequential/random page faults evict hot experts when model > host RAM.

---

### 4.2 Kernel- & Systems-Level Breakthroughs Across `Niko1221/Strata` & `RustingStudio/RustingStrata`

#### 1. `MonoMoE` Weight-Major `SwapAB` (`78c384e0a`, `q4_monomoe_swapab.cuh`) & Fused `s_gemv_pair` (`s_gemv_pair.cu`) — `[Platform-Specific: cuda-nvidia]`
- **Zero-Waste `SwapAB` MMA**: Standard `m16n8k32` maps Tokens to `M=16` (`15/16` lanes wasted at `M=1`!). `MonoMoE` swaps operands so **Weight rows occupy `M = 16`** and **Tokens occupy `N = 1..8` (`N_hw = 8`)** — **0% wasted Tensor Core work even at `T = 1`**, keeping quantized `xq` (`16 KB`) in SMEM across `gate` and `up`, folding the shared expert as `virtual expert id = 256` (saving 3 launches/layer = 144/step), sorting `W2_TABLE` by ascending `tok_cnt` to pack tail waves, and issuing cross-step `LAST-32` L2 header prefetches.
- **Bitwise-Identical Shared-Expert `s_gemv_pair_silu` (`s_gemv_pair.cu`)**: Fuses 3 launches (`gate` GEMV, `up` GEMV, `SwiGLU`) into 1 warp-per-row-pair kernel, reading `x_q8` once and never writing `up` to HBM while calling the exact same `s_rowdev.cuh` + `swiglu.cuh` device functions for **100.000% bitwise parity**.
- **Intel Arc Xe2 ESIMD + XMX `f16_expert_pair` (`f16_expert_pair.hpp`)** `[Platform-Specific: vulkan-intel-xpu-webgpu]`: Pairs 2 experts in one SYCL ESIMD kernel using hardware 2D block loads (`load_2d` w/ hardware VNNI pack) + `xmx::dpas<8, NT, float>` + fused clamped `div_ieee` SwiGLU + ternary 2-bit `PairDown` (`RowBytes = 180`).

#### 2. Zero-Sync CPU-GPU Mailboxes + Watchdog-Safe Vulkan Spin-Wait (`cpu_worker.rs`, `hybrid_doorbell.cu`, `mb_wait.glsl`)
- **`RustingStrata` Zero-Sync Mailbox (`src/cpu_worker.rs`)** `[Common]` + `[Platform-Specific: vulkan-intel-xpu-webgpu]`:
  - GPU kernel partitions routed experts into VRAM-resident hits vs misses; if `misses == 0`, CUDA writes `SKIP` without even touching the activation buffer! Otherwise GPU writes `[IDS, WEIGHTS, SLOTS, H]` (`TMAX = 17` tokens) to host-mapped memory, raises `REQ`, and **immediately executes GPU-resident experts + shared expert in parallel** while `strata-cpu-experts` computes misses on physical-core-pinned Rayon threads (`pool.install` stay-resident loop saves `~12 us/layer`; core 0 reserved for GPU driver thread) and batches `nt > 1` MTP tokens in a single expert weight pass (`experts_multi`).
  - **x86 BAR Write-Combining Trap Fixed (`read_wc` + `SeqCst`)**: On Vulkan, the mailbox lives in `HOST_VISIBLE | HOST_COHERENT` BAR/WC memory where uncached scalar loads cost **`~130 us/call`** and Rust `Ordering::Acquire` compiles to a plain load without `mfence`, letting x86 speculate stale WC buffers! `cpu_worker.rs` uses **`_mm_stream_load_si128` (`MOVNTDQA`) + `Ordering::SeqCst` (`mfence`)**.
  - **Vulkan TDR Watchdog Recovery (`mb_wait.glsl`, `moe_combine.comp`)** `[Platform-Specific: vulkan-intel-xpu-webgpu]`: Bounds total GPU spin-wait iterations across an entire Vulkan command buffer (`SPINS = 1 << 19`, `~0.1 s` + host deadline `err[2]`), uses **`gl_ScopeDevice` + `gl_SemanticsAcquireRelease`** (`#346` wave64 stale-cache fix), and wraps downstream dispatches in **`VK_EXT_conditional_rendering`** so if cold NVMe faults delay the CPU worker, the GPU aborts cleanly in `<100 ms` (never triggering 2s Windows TDR or 10s Linux `amdgpu` ring reset!) and replays from the failed `moe_combine`.
- **`Niko1221/Strata` CUDA-Graph Sense-Reversing `HybridDoorbell` (`hybrid_doorbell.cu`)** `[Platform-Specific: cuda-nvidia]`:
  - Uses monotonically incrementing `step_seq` (`atomicAdd(..., 1) + 1`) inside **captured CUDA Graphs** paired with a sense-reversing `SpinBarrier` (`20 ms` active `_mm_pause`/`yield` spin before `100 us` sleep backoff so idle servers burn `0%` CPU).

#### 3. Speculative Offload (`SpecMoEOff++` / `MoRE`), 2-Layer `RouterLookahead v2`, `ForesightSwap` & `STRATA_ROUTE_PRIOR`
- **`SpecMoEOff++` + `MoRE` (`04bc7e159`, `q4_specmoeoff.hpp`, `arXiv:2609.18176v2`)** `[Common]`:
  - Exploits multi-token verify windows (`W = k + 1`): cold experts hit by **`>= 2` tokens in the verify window** are deduplicated and DMA-streamed once into double-buffered VRAM slabs (`dma_stream`), while **`1`-hit cold misses** run concurrently on AVX-512/AVX2 CPU workers!
  - **`RouterLookahead v2` (`router_lookahead_v2.hpp`)**: Uses **shared-expert residual input** $x_{\text{pred}} = x_{\text{post\_attn}} + \alpha \cdot x_{\text{shared}}$ (`CKA = 0.91` cross-layer similarity), **RMSNorm-folded FP32 router weights** $W'(e,d) = W(e,d)\gamma(d)$, and a **non-dropping `LatestLookaheadMailbox`** (overwrites stale unconsumed jobs instead of failing `try_lock`) to prefetch `L+1`/`L+2` cold experts into **`ForesightSwap` (`foresight_swap.hpp`)** transient VRAM slots (`depth = 4` window reuse barrier + `#2134` `hold`/`unhold` guard against adaptive host-RAM byte rotation!).
  - **PLE NVMe `O_DIRECT` + 72-Byte `IQ4_NL` Upload (`04bc7e159`)**: Speculatively prefetches `16 * (k + 1)` token-row PLE embeddings (`28.8 GB` table on NVMe) across thread-pool workers (`pread` / `ReadFile` `O_DIRECT`) and uploads **compressed 72 B `IQ4_NL` rows** (`3.56×` smaller than 256 B BF16) on `ple_copy_stream` for 0-ULP GPU dequantization!
- **Training-Free Cache-Conditioned Routing Prior (`STRATA_ROUTE_PRIOR=lambda`, `route_prior.cu`, `arXiv:2412.00099`)** `[Common]`:
  - Adds `+\lambda` **only to the top-$K$ selection logits** of VRAM-resident experts (`res[e] >= 0`) while gathering **unmodified router weights** renormalized over the selected 10 experts (with atomic full-row fallback if `<10` finite candidates exist so prior and native IDs never mix) — boosting VRAM expert hit rates with **zero retraining and unbiased gating magnitudes**!

#### 4. Zero-Copy Slot Rotation (`ExchangeStorage`), Dual-Timescale `adapt`, `Pages::Drop` 2/3 Rule & `stage_lend_regions`
- **Zero-Copy Atomic Slot-ID Rotation (`STRATA_EXCHANGE_ROTATE`, `exchange_storage.hpp` & `numa_pool.hpp`)** `[Common]` + `[Platform-Specific: mobile-npu-arm-cpu]`:
  - Pre-allocates size-classed immutable pinned host + UVA device aliases (`spares_[class * count + q]`) across mixed-i-quant GGUF layers and swaps evicted/admitted experts via **pure atomic slot-ID rotation (`0` `memcpy`, `0` `cudaHostRegister`)**. *Hard conflict (`numa_pool.hpp:97`)*: mutually exclusive with 2-socket `STRATA_NUMA_POOL` because NUMA worker slicing requires fixed physical node placement per expert index.
- **`RustingStrata` Dual-Timescale Profile + Prompt Isolation + `Pages::Drop` 2/3 Rule (`src/expert_cache.rs`)** `[Common]`:
  - Separates fast `counts` (`KEEP = 0.95` / 8 steps) for online `adapt` swaps from slow `long` (`LONG_KEEP = 0.999`, ~10K tokens) persisted to `.strata-profile` so CPU/GPU FP rounding differences don't cause greedy placement oscillation across runs; **strictly excludes `prompt` prefill routing from `long` (`Issue #44`)** so long prompts don't pollute decode expert residency!
  - **`Pages::Drop` (`POSIX_FADV_DONTNEED` / `DiscardVirtualMemory`) 2/3 Rule**: When model > RAM, drops OS page-cache pages for the **hottest 2/3** of VRAM-resident experts (which will stay in VRAM) while keeping the **coldest 1/3** in RAM page cache (likely `adapt` eviction candidates), cutting cold->warm `pp512` **`5.5 s -> 1.6 s` (`3.44×`)**!
- **Shared-Arena Dynamic Prefill Eviction (`fit_below` + `Evicted`) & HIP `64 MiB` `WeightArena` (`arena.rs`)**:
  - `fit_below` temporarily evicts cold tail expert slots to page-locked RAM during `--chunk dynamic` prefill (`+15%–21%` @ 67K) and `restore_slot` DMAs them back before decode.
  - `WeightArena` (`64 MiB` chunks, `256 B` align) eliminates `hipMalloc`'s 2 MiB rounding across 487 small dense tensors on AMD ROCm (**saves `507 MB` VRAM -> `+251` cached experts -> `+20.5%` decode `76.2 -> 91.8 tok/s` on RX 9070 XT**).
- **Multi-GPU Pipeline `stage_lend_regions` (`split_lend_complement_test.cpp`, `#848`)** `[Common]`:
  - When 2 GPUs collectively cache 100% of experts (`50%` each), naive `pin_cache_complement` pins `0 B` in host RAM — causing **`3.7 GB` of NVMe page faults** when `--prompt-evict` lends high VRAM slots for a 73K prompt! `stage_lend_regions` explicitly pins each stage's lent expert range in host RAM.
- **Analytical PCIe/CPU Prefill Split (`L / (L + k R)`) & Triple-Buffered Staging (`prefill.rs`, `DETAILS.md`)** `[Common]`:
  - Closed-form crossover $T^* \approx 3.4 \cdot F_{\text{ms}}$ (`~170` active tokens/expert @ `50 ms` CPU layer); `RustingStrata` triple-buffers `3 × 16` expert DMA slabs (`2.91 ms vs 4.18 ms` zero-copy PCIe stall, `14.1 vs 11.8 GB/s`) and closed-loop tunes `cpu_frac` by `±0.02`.

#### 5. Exact 2-Stage Bit-Plane LM Head (`vhead_bitplane.cu`), `DFlash2`, `CoupledDraft` & Acceptance-Adaptive MTP
- **Exact 2-Stage Bit-Plane LM Head (`vhead_bitplane.cu`)** `[Common]` + `[Platform-Specific: cuda-nvidia]`:
  - Losslessly splits `248K × 2048` quantized LM heads (`Q8_0`/`Q6_K`/`Q5_K`/`Q4_K`) into a 4-bit `hi_tiled` plane (`254 MiB`) + upward-rounded FP16 residual norms `rho_sb[n_out][8]` (`3.8 MiB`). Stage 1 runs INT8 Tensor Cores (`m16n8k32`) to get exact Cauchy-Schwarz upper bounds + `seed_best`; a **`1.5 us` 1-warp Seed Pass** evaluates `exact(seed_best)` to tighten the pruning threshold by **2×**; Stage 2 (`~3 us` L2 scan) computes exact rows only on surviving tiles (**100.000% exact greedy argmax**).
- **`DFlash2` Zero-Rollback Block-Diffusion Drafter (`dflash2.hpp`) & Gumbel-Max `CoupledDraft` (`coupled_draft.hpp`)** `[Common]`:
  - `DFlash2` drafts 7 tokens (`kRows = 8`) in one pass over a **committed-only 2064-slot ring** (`0` rollback on rejection), shares the `~213 MiB` gathered draft head with MTP (`DF-05`), and logs INT8 post-norm activations (`STRATA_DF2_RING_LOG`, `256 MiB` host stash) to rebuild overwritten ring slots bit-identically on conversation switches/rewinds.
  - **`STRATA_SPEC_COUPLED=1` + `STRATA_SPEC_GUMBEL=1`**: Couples MTP draft sampling to the target's exact Philox counter (`c + 1`), device penalty ring (`kCoupledHistCap = 4096`), and **token-ID-keyed Gumbel-Max noise** $\arg\max_i p_i / E_i$ so stochastic `temp > 0` / `top_p` sampling achieves near-greedy speculative acceptance with **zero change to target output distribution**!
- **Acceptance-Adaptive MTP Cap Under Offload (`RustingStrata` `ee3ab24`, `f11b90a`)** `[Common]`:
  - Under heavy PCIe/CPU expert offload, verifying `K = 3` low-acceptance drafts wastes multi-token CPU expert work; `RustingStrata` tracks rolling acceptance `ema` and dynamically throttles `mtp_cur` (`K = 3` only when `ema > 0.70`, down to `1` when `ema < 0.45`).

---

## 5. Distilled Laws, Quantitative Crossover Thresholds & Failure Traps

### 5.1 Master Laws & Quantitative Thresholds (`[Common]` vs `[Platform-Specific]`)
| ID | Tag | Law / Crossover Formula | Quantitative Evidence |
|---|---|---|---|
| **L1** | `[Common]` | **Orthogonal In-Domain KV Rotation Law**: Apply signed `FWHT-128` to `K`, `V` on write and `Q` on read; compute attention in rotated space and inverse-rotate only the final `O` vector (`2` FWHTs/head total, `0` per KV token). Pair with Block-16 4-bit channel mean + Lloyd-Max (`SealKV`) and `lag = 32 > W_verify` FP16 ring. | `5.00 GiB -> 1.39 GiB` (`seal4`, **100% Top-1 match**) or `0.76 GiB` (`seal2`) @ 256K; `0` rollback cost. |
| **L2** | `[Common]` | **Outward-Rounded 2-Pass Exact Sparse Screening Law**: Screen with cheap `1xTF32` / `hi_tiled` INT8 + IEEE-upward Cauchy-Schwarz bounds (`__fadd_ru`/`__fmul_ru`), evaluate exact `seed_best` first to halve the pruning band, and re-score only straddling blocks/tiles. | **100.000% bit-exact** top-$k$ / argmax; `+5.2%` 256K QSA prefill; `~50%` LM-head bandwidth reduction. |
| **L3** | `[Common]` | **Zero-Materialization Sparse Indexer Law**: Never write `[T_chunk, N_blocks]` sparse attention scores to HBM at `N >= 128K`; use sampled SMEM histogram ($\theta_i$) -> tiled register filter -> radix cutoff. | Cuts 1M-context score HBM writes **`40 GiB -> ~250 MiB` (`160×`)**. |
| **L4** | `[Common]` | **Host-RAM KV Sparse-vs-Dense Crossover Law**: Offloading KV to host RAM (`STRATA_KV_HOST`) to buy VRAM for MoE experts is net-positive **iff** attention is top-$k$ sparse (`k << T`); for dense GQA it is catastrophic. | GTX 1660S (28K, `7.4×` experts): Sparse QSA **`+16.6%`** (`34.3 -> 40.0 tok/s`) vs Dense GQA **`-55.0%`** (`39.8 -> 17.9 tok/s`). |
| **L5** | `[Common]` | **Dual-Timescale Expert Residency & `2/3` Page-Cache Drop Law**: Isolate prefill routing from long-term decode profiles (`0.999` decay); when `Model > Host RAM`, drop OS page cache (`DONTNEED`) for the **hottest 2/3** of VRAM-cached experts while retaining the **coldest 1/3** for `adapt` swaps. | Fixes long-prompt decode thrash (`#44`); cuts cold->warm `pp512` **`5.5 s -> 1.6 s` (`3.44×`)**. |
| **L6** | `[Common]` | **Analytical MoE Prefill Split & Speculative Window Split Law**: Stream cold expert weights to GPU iff active tokens $T_e > T^* \approx 3.4 \cdot F_{\text{ms}}$ (`~170` tokens); in verify windows (`W = 2..16`), DMA `>=2`-hit cold experts and run `1`-hit misses on NUMA-pinned CPU workers. | Triple-buffered DMA beats zero-copy (`2.91 vs 4.18 ms`); `SpecMoEOff++` hides single-hit PCIe amplification. |
| **L7** | `[Common]` | **Token-Keyed Gumbel-Max Speculative Coupling Law**: Under stochastic sampling (`temp > 0`), couple draft and target draws via $E_i \sim \text{Exp}(1)$ keyed by `(seed, pos_counter, token_id)` + shared device penalty ring; cap draft depth `K` when `ema < 0.45..0.70` under offload. | Prevents 1-token top-$p$ list shifts from decorrelating inverse-CDF draws while preserving exact target distribution. |
| **L8** | `[Platform-Specific: cuda-nvidia]` | **CUDA VMM Elastic Donation + `SwapAB` + Early-Signal PDL Law**: Donate 2 MiB VMM physical chunks from coldest (`1×`-visit) experts to growing KV/indexer pools; swap Weight->`M=16`, Token->`N=8` in MoE MMA; signal `done_cnt` + `PDL` *before* recurrent state HBM writeback. | **`5.27×–6.78×`** faster 128K–262K decode on 12 GB 5070; `0%` MMA lane waste at `M=1..8`. |
| **L9** | `[Platform-Specific: amd-rocm-hip]` | **AMD ROCm KV-FP16 Default, Sub-Allocator & Strix Halo `userptr` Law**: Default `--kv auto` to **FP16** on RDNA4 (`<16` slots); sub-allocate small dense tensors in `64 MiB` slabs (`WeightArena`); on `gfx1151` APU use unpinned `userptr` (`VmPin = 0` `amdgpu` HMM) + `STRATA_HALO_Q4` INT8 envelope indexer. | Avoids `-17%` FP8 KV regression on R9700; saves `507 MB` (`+20.5%` tok/s) on RX 9070 XT; bypasses 50% Linux TTM pin limit on Strix Halo. |
| **L10** | `[Platform-Specific: apple-silicon-metal]` | **Apple Metal FP16 KV + `<60%` `mlock` + Contiguous `.experts` Repack Law**: Keep KV in **FP16** on M1–M5 Max; cap `mlock` below `60%` physical RAM; repack strided GGUF experts into sequential `.experts` sidecars for NVMe SSD streaming. | Avoids `-10%..-12%` FP8 unpack penalty on M5 Max; prevents macOS compressor thrash; turns 256 KB random SSD amplification into sequential DMA. |
| **L11** | `[Platform-Specific: vulkan-intel-xpu-webgpu]` | **Vulkan WC `MOVNTDQA + mfence` + Conditional-Rendering TDR Guard + Arc Prefetch Ban**: Read BAR mailboxes via streaming SIMD + `SeqCst` fence; cap GPU spin-wait at `2^19` polls with `VK_EXT_conditional_rendering` abort/replay; disable async KV prefetch on Intel Arc SYCL. | Eliminates `130 us` uncached BAR reads, x86 WC reorderings, 2s TDR resets (`99.2%` of CUDA speed on Vulkan), and Arc token-1 corruption. |

---

### 5.2 Forensic Failure Traps & Negative Results Catalog
1. **`[Common]` Silent GDN `Grouped` vs `Tiled` Head-Pairing Corruption (`GDN_CONTRACT.md`)**: `cos = 0.41` at layer 0 -> `0.008` at layer 47 with zero NaNs when mixing GGUF (`vh % HK`) and HF/`.strata` (`vh / VPK`).
2. **`[Common]` Opposite-Sign Warp `amax` Tie-Breaking Divergence (`kv_q4.cu:38`)**: Without `a > amax || (a == amax && v > mval)`, `+x` and `-x` ties produce two different scales inside one warp's quantized KV group.
3. **`[Common]` Multi-GPU `pin_cache_complement == 0` Trap (`#848`)**: When `N >= 2` GPUs collectively hold 100% of experts, prompt-time slot lending (`--prompt-evict`) triggers `3.7 GB` of NVMe faults unless `stage_lend_regions` explicitly pins lent slots in RAM.
4. **`[Common]` `ForesightSwap` vs Adaptive Host-RAM Rotation Race (`#2134`)**: Async PCIe prefetch from an expert's host buffer races with adaptive host-slot rotation unless guarded by `hold(layer, expert)` / `unhold` (`kHeld = -2`).
5. **`[Common]` Negative Result — Learned Linear KVA Projector (`KVA.md`)**: Rank-256 ridge projector $h_L \approx h_{36} A B$ gave `> 0.80` relative error vs `0.153–0.339` for **zero-parameter identity reuse** of `h_36`.
6. **`[Platform-Specific: cuda-nvidia]` Negative Result — `cudaMemcpyBatchAsync` (`BATCHED_DMA.md`)**: CUDA 12.8 batched async H2D cut microbenchmark submit overhead `5.4×`, **but yielded `0.0%` E2E gain** because PCIe 4.0 transfer time (`4–7 ms`) completely hides `130 us` host submit latency.
7. **`[Platform-Specific: cuda-nvidia]` Negative Result — Zero-Copy Expert Reads (`prefill.rs`)**: Direct GPU PCIe reads (`STRATA_ZERO_COPY_EXPERTS`) stalled SMs/CUs (`4.18 ms`, `11.8 GB/s`) vs triple-buffered async DMA (`2.91 ms`, `14.1 GB/s`).
8. **`[Platform-Specific: amd-rocm-hip]` HIP VMM Map-Before-Zero Page Fault (`5173db096`)**: Zeroing VMM arrays between `hipMemMap` calls faults `gfx1201` shaders on 50% of runs; map **all** pool arrays before zeroing **any**.
9. **`[Platform-Specific: amd-rocm-hip]` ROCm `<1 TiB` VA Cliff (`#3431`) & RDNA4 Doorbell (`#7915`)**: `mmap` >1 TiB fails `hipHostRegister` (`EINVAL`); RDNA4 needs device-scope atomics for host-pinned doorbells.
10. **`[Platform-Specific: vulkan-intel-xpu-webgpu]` Intel Arc Async KV Prefetch Corruption (`48db640eb`)**: Corrupts output from token 1 and loses `15%` on Arc Pro B70 SYCL.
11. **`[Platform-Specific: mobile-npu-arm-cpu]` OS Memory & Scheduling Traps**:
    - **Windows `Below Normal` + `SeLockMemoryPrivilege` (`DETAILS.md`)**: `30×` stall (`21.6 s/tok` vs `43 tok/s`) when background priority combines with `VirtualLock`.
    - **Windows `PrefetchVirtualMemory` (`cpu_worker.rs`)**: Regresses MTP 2/3 decode by **`25%–30%`** due to syscall/TLB churn.
    - **Linux Random `mmap` Readahead (`DETAILS.md`)**: `120.5 s -> 23.5 s` (`5.1×`) startup trap unless `MADV_SEQUENTIAL` + sorted page warm is used.
    - **Linux `MemAvailable` Over-Counting (`ple_residency.hpp`, `#4846`, `#5327`)**: Naive `MemAvailable` ignores non-reclaimable `Shmem + Dirty + Mlocked` (wedging Linux reclaim) yet misses `MAP_HUGETLB` `(HugePages_Free - HugePages_Rsvd) * 2 MiB`.
    - **`ExchangeStorage` vs `STRATA_NUMA_POOL` Incompatibility (`numa_pool.hpp:97`)**: Slot-ID rotation breaks fixed NUMA node affinity on dual-socket hosts.

---

## 6. Compare/Contrast & Beyond-SOTA Cross-Pollination Against Our 10-Runtime Synthesis

### 6.1 Capability Matrix: Strata & RustingStrata vs the 10 Baseline Runtimes
| Architectural Dimension | Best in Prior 10-Runtime Synthesis | `Niko1221/Strata` + `RustingStudio/RustingStrata` | Net Advancement Over 10-Runtime SOTA |
|---|---|---|---|
| **KV Quantization** | `MLX` / `llama.cpp` group `Q4_0`/`FP8`; `TRT-LLM` FP8 KV | **In-domain orthogonal `FWHT-128` (`SealKV` `seal4`/`seal2` + `TurboQuant` `turbo3` + QJL)** w/ `lag=32` speculative-safe FP16 ring & vendor-gated `--kv auto` | **Near-lossless 2.4–4.4 bit KV (`0` per-token inverse FWHT, `0` speculative rollback cost)** + avoids `-12%..-17%` FP8 trap on Metal/RDNA4 |
| **KV Memory Elasticity** | `vLLM`/`SGLang` PagedAttention (`HBM-only` or naive host swap) | **Unified 2 MiB VMM physical-chunk donation** (`cold experts <-> KV/indexer`) + **3-tier `VRAM -> cgroup RAM -> O_DIRECT 64 KiB NVMe`** | **`5.3×–6.8×` faster long-context decode** on 12–16 GB GPUs; **1M context in `<13.5 GiB` host RSS** |
| **Hybrid State & Prefix Reuse** | `SGLang` RadixCache + Mamba tombstones; `vLLM` hybrid allocator | **Geometric + message-boundary + non-chunk-splitting GDN checkpoints** + **`<think>` zero-copy rewind** + **Cross-Model `Cache Bridge` (`FP64` RoPE un-rotate + $O(1)$ $A\cdot S\cdot B$ GDN map)** | **First live cross-model hybrid cache migration** + harness-aware agentic compaction/billing normalization |
| **Sparse / Latent Attention** | `SGLang` / `vLLM` FlashMLA (`HBM-resident`) | **2-pass IEEE outward-rounded exact TF32 filter** + **LSA 3-pass `160×` zero-materialization** + **Mutual-NN Ward centroids** + **CUDA-Graph tree rollback (`AttnWinDev`)** | **100% bit-exact top-$k$** at `1xTF32` speed + **`40 GiB -> 250 MiB`** 1M score traffic + full graph capture |
| **VRAM-Exceeding MoE Execution** | `llama.cpp` `-ot exps=CPU` (`48` stream syncs/tok, static split) | **Zero-sync mapped mailboxes** + **`MonoMoE SwapAB`** + **`SpecMoEOff++`/`MoRE` (`L+1/L+2` shared-residual lookahead)** + **`ExchangeStorage` slot rotation** + **`STRATA_ROUTE_PRIOR`** | **`+25% to +73%` raw (`2.34×` w/ MTP)** over `llama.cpp` on 12 GB GPUs; **99.2% CUDA parity on Vulkan** |
| **Speculative Decoding** | `vLLM`/`SGLang`/`TRT-LLM` EAGLE-3 / MTP (`argmax` or rejection) | **Zero-rollback `DFlash2` 7-token block diffusion** + **Token-ID Gumbel-Max `CoupledDraft`** + **Acceptance-adaptive MTP cap under offload** + **2-Stage Bit-Plane Exact LM Head** | Solves stochastic `temp > 0` draft acceptance collapse + halves `248K`-vocab LM-head bandwidth with **100% exact argmax** |

---

### 6.2 Six Concrete "Beyond-SOTA" Cross-Pollinated Designs for Our Runtime Blueprint

1. **`[Common]` `RadixSealKV` (`SGLang` RadixAttention + `Strata` `SealKV` + `RustingStrata` `Turbo3+QJL`)**:
   - **Design**: Integrate `SealKV`'s 3-zone invariant (`128`-tok FP16 sink + `256`-tok FP16 tail ring lagging `end` by `32` tokens + `16`-token `FWHT-128` channel-mean-subtracted `Seal4`/`Turbo3+QJL` blocks) directly into `SGLang`/`vLLM`'s 16-token Paged/Radix block manager. Radix tree nodes seal immutable 16-token prefix pages once on commit; EAGLE-3/MTP tree verification operates strictly inside the unsealed FP16 ring (`0` unseal/rollback overhead), quadrupling HBM prefix-tree capacity while keeping attention in the rotated Hadamard domain.

2. **`[Platform-Specific: cuda-nvidia]` + `[Platform-Specific: amd-rocm-hip]` Unified VMM `Expert<->KV` Physical Pool (`vLLM`/`llama.cpp` + `Strata` `KvElastic` + `RustingStrata` `fit_below`)**:
   - **Design**: Replace static `--gpu-memory-utilization` KV pools and static `-ngl` splits with a single **2 MiB VMM physical chunk broker** (`cuMemMap` / `hipMemMap`, obeying the `5173db096` *map-all-before-zero* HIP invariant). At short context or `T=1` decode, spare physical chunks cache power-law hot MoE experts (`LONG_KEEP = 0.999`, prompt-isolated); during long-prompt prefill (`fit_below`) or 128K–1M KV growth, cold `1×`-visit expert slots donate 2 MiB chunks directly to KV/activation arenas and reclaim them immediately upon sequence completion.

3. **`[Common]` + `[Platform-Specific: vulkan-intel-xpu-webgpu]` Universal Zero-Sync Hybrid MoE Offload Engine (`llama.cpp` + `RustingStrata` Mailbox + `Strata` `RouterLookahead v2` + `SpecMoEOff++`)**:
   - **Design**: Eliminate `llama.cpp`'s per-layer `ggml` stream syncs in `-ot exps=CPU` by adopting `RustingStrata`'s cache-line-separated mapped mailbox (`MOVNTDQA + mfence` on Vulkan BAR, `VK_EXT_conditional_rendering` `2^19`-poll TDR guard, `HybridDoorbell` monotonic sequence in CUDA Graphs) + `SpecMoEOff++` (`>=2`-hit verify-window misses DMA'd via `RouterLookahead v2` $x_{\text{post\_attn}} + x_{\text{shared}}$ into `ForesightSwap` slots; `1`-hit misses on physical-core-pinned NUMA workers).

4. **`[Platform-Specific: apple-silicon-metal]` + `[Platform-Specific: mobile-npu-arm-cpu]` Edge/UMA Out-of-Core MoE + Bit-Plane Exact LM Head (`MLX`/`LiteRT-LM`/`ExecuTorch` + `Strata` `.experts` + `vhead_bitplane` + `Pages::Drop`)**:
   - **Design**: Bring `vhead_bitplane`'s lossless 4-bit `hi_tiled` + upward-rounded `rho_sb` + `1.5 us` Seed Pass to `MLX`, `LiteRT-LM`, and `ExecuTorch` (where `150K–256K` vocab LM heads consume `20–35%` of small-model decode bandwidth on mobile/UMA), paired with sequential `.experts` sidecar repacking, `<60%` UMA `mlock` budgeting, and `Pages::Drop` `2/3` page-cache eviction for models exceeding Mac/mobile RAM.

5. **`[Common]` Agentic Multi-Model `Cache Bridge` Router (`vLLM`/`SGLang` Model-Router + `Strata` `q4_cache_bridge.hpp`)**:
   - **Design**: In multi-model coding agents (e.g., routing fast turns to a 35B-A3B hybrid flash model and hard turns to a heavier verifier/reasoner), replace `30 s` full re-prefills on model handoff with `Strata`'s **FP64 RoPE un-rotation + $O(1)$ two-sided linear $A \cdot S \cdot B$ GDN state map + 12-token exact tail replay**, preserving `SegmentTable` provenance across turns and stripping `<think>` blocks via zero-copy GDN checkpoint rewinds.

6. **`[Common]` Token-Keyed Gumbel-Max Coupled Speculative Pipeline (`TRT-LLM`/`SGLang`/`MLX` + `Strata` `CoupledDraft` + `DFlash2`)**:
   - **Design**: Replace independent draft `argmax`/multinomial sampling and rejection recovery in `TRT-LLM`, `SGLang`, and `MLX` with `Strata`'s **`(seed, pos_counter, token_id)`-keyed Gumbel-Max coupling** + shared 4096-token device penalty ring + `DFlash2` committed-only ring (`0` rollback cost) + `RustingStrata`'s EMA offload throttle (`K -> 1` when `ema < 0.45`).
