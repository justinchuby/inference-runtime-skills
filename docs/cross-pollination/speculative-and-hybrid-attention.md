# Phase 2 Cross-Runtime Synthesis: Speculative Decoding, Hybrid Recurrent + Sparse State & Low-Bit Matrix Kernels

> **Live Suite Update (14 Engines · 26 Skills · 6 Platform Tracks)**: Wave 3 and Wave 4 expand the 10-engine Phase 2 baseline below to **14 production engines** (`+ uzu, Basalt, Strata/RustingStrata, Magnitude`) and **26 canonical skills** (`1` Router + `14` Common + `11` Platform across `6` hardware tracks, adding `host-os-storage-io`). See [`wave3-14-runtime-synthesis.md`](wave3-14-runtime-synthesis.md), [`multi-agent-and-multi-model-serving.md`](multi-agent-and-multi-model-serving.md), and Section 5 below for the live implemented `skills/` paths.

- **Specialist Anchor:** `NVIDIA/TensorRT-Edge-LLM` (`origin/main` @ `e2ade51c`, `v0.4.0`..`v0.12.1` + MLPerf `bb8a1d18`)
- **Cross-Pollinated Corpus (All 7 Phase 1 Reports):**
  1. `NVIDIA/TensorRT-Edge-LLM` (`tensorrt-edge-llm-findings.md`)
  2. `ashhart/TensorFold` (`tensorfold-findings.md`, `bc3a21ed7`)
  3. `ggml-org/llama.cpp` (`llama-cpp-findings.md`, `39e0748777`)
  4. `ml-explore/mlx-lm` (`mlx-lm-findings.md`, `3c5fda5c25`)
  5. `ml-explore/mlx` (`mlx-core-findings.md`, `c22548bf9`)
  6. `google-ai-edge/LiteRT-LM` (`litert-lm-findings.md`, `71edb0efa2`)
  7. SOTA Ecosystem: `sgl-project/sglang`, `vllm-project/vllm`, `flashinfer-ai/flashinfer`, `pytorch/executorch` (`sota-ecosystem-findings.md`)
- **Mandatory Taxonomy Convention:** Every optimization law, crossover threshold, failure trap, Beyond-SOTA design, and implemented skill in this synthesis is explicitly partitioned into:
  - **`[Common]`** — Hardware-agnostic mathematical, algorithmic, memory-lifecycle, and control-plane laws valid across all inference runtimes.
  - **`[Platform-Specific]`** — Hardware- and driver-coupled mechanisms across **six** canonical backend tracks:
    - **`cuda-nvidia`** (Turing `SM75` $\rightarrow$ Hopper `SM90`, Thor `SM110`, Blackwell B200/B300 `SM100/103`, RTX 5090 `SM120`, DGX/RTX Spark GB10 `SM121`)
    - **`apple-silicon-metal`** (M1–M4 `simdgroup_matrix` Metal 3, M5/M6 `NAX` `matmul2d` Metal 4, macOS 27 `MTLResidencySet`, `jaccl` TB5 RDMA, Apple ANE)
    - **`amd-rocm-hip`** (CDNA3 `MFMA`, RDNA3/3.5 Strix Halo `gfx1100/1151`, RDNA4 `gfx1201` WMMA)
    - **`vulkan-intel-xpu-webgpu`** (Vulkan `coopmat1`/`coopmat2`/Mesa Honeykrisp/Mali Valhall, Intel Arc Xe2 `BMG-G31` OpenCL/SYCL/ESIMD XMX, WebGPU/Wasm)
    - **`mobile-npu-arm-cpu`** (Qualcomm QNN HTP/Hexagon HVX+HMX+VTCM, MediaTek NeuroPilot, Google Tensor EdgeTPU, OpenVINO NPU, ARM NEON/KleidiAI/SME, x86 AVX-512/AMX)
    - **`host-os-storage-io`** (4-Quadrant UMA `mmap` vs `O_DIRECT`/`io_uring`/`IOCP` streaming, macOS `100 ms` residency renewal, WDDM/RADV/WSL2 budget clamps, NVMe APST keepalive)

---

## 1. Speculative Decoding Unified Decision Matrix & Control Plane

### 1.1 Cross-Runtime Comparative Matrix

| Dimension | `TensorRT-Edge-LLM` | `TensorFold` | `SGLang` & `vLLM` | `LiteRT-LM` | `llama.cpp` & `MLX` (`mlx-lm` + `mlx-core`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Draft Architecture Portfolio** | **9 drafters, 1 fixed-ABI base engine**: serial feature-fused **EAGLE-3 / EAGLE-4** (`471d34d6`), 1-pass diffusion **DFlash / DFlash2** (`30941a6c`, `23aa9e4d`), **Domino** (block-16 + GRU correction, `471d34d6`), **LiLiCorr**, **DSpark**, **JetSpec**, **MTP**, **CodePredictor** (`e649dadc`). | Native **MTP** (`affine4` group-32 draft head + `MXFP8` on-load linear recoding, `b43b10f46d`), **DFlash2** tree verify, and boot-calibrated **48-row N-gram copy window** (`a13efbe9d9`). | **Spec-V2** (`sglang #23000`, `vllm #36847`/`#52816`): **EAGLE-3**, **DeepSeek MTP** (`#3582`), and **DFlash2** (grouped dynamic depthwise conv + register-walked low-rank bilinear transition selector). | Multi-signature **MTP** (dynamic INT8 drafter + split per-step `head_<i>` signatures for 15-codebook TTS, `c31744fe85`) across GPU & static-shape NPU. | `llama.cpp`: **11 composable drafters** (`eagle3`, `mtp`, `dflash/dflash2/dspark` with fused target K/V context projections `#27310`, 5 zero-VRAM `ngram-*`). `mlx-lm`: draft-model + MTP with double-buffered `mx.async_eval`. |
| **Entropy / Predictability Crossover** | **Quantified on `Qwen3.8-27B` NVFP4 (Thor `SM110`, base `16.39 tok/s`)**: High predictability (`HumanEval`) $\rightarrow$ **EAGLE-4** wins (`99.05 tok/s`, **6.04×**, `AL=9.13`, `23.81 ms` 12-step draft). Moderate entropy (`MT-Bench`/`SPEED-Bench`) $\rightarrow$ EAGLE-4 drops to `AL=4.37` (`47.41 tok/s`); 1-pass **DFlash2 + DDTree** wins (`62.95 tok/s`, **3.86×**, `AL=5.01`, `9.75 ms` draft). `Qwen3-8B` **Domino + DDTree**: `307.21 tok/s` (**18.97×** vs FP16). | Solo copy-heavy spans exploit **48-row N-gram** (`+15.6–16.1%`); code/chat routes through **`affine4` MTP** (`+16.4%` 1-stream code, `+9.0–9.5%` chat/`T=1`, greedy acceptance `0.679 -> 0.697`). | On B200 (`Qwen3-8B`, `AL=6.48`), 1-pass **DFlash** lifts `BS=1` `846 -> 1,162 tok/s` (**+37.3%**) and `c=32` `11.4k -> 15.3k tok/s` (**+34.4%**). **DFlash2** bilinear selector resolves parallel mode-mixing without extra passes. | Closed-loop empirical **`MtpGatingPolicy`** (`952bf286`, `e9b9db2a`) shuts off MTP automatically on high-entropy turns when wall-clock `ms/emitted_token` loses to plain decode. | `llama.cpp` `spec_retune` (`#30213`) dynamically sweeps draft count; zero-VRAM `ngram-mod` provides opportunistic speedups when RAM cannot fit a draft model. |
| **Tree Construction & Verification Budget** | **DDTree (`ddtreeKernels.cu`, `f98267ff`)**: 2-stage GPU log-prob prefix pruner (`[T_exec, ceil(S/32)]` packed bitmask consumed by `fmha_decode_ctm`), turning *any* block/lattice marginal output into top `16–64` tree nodes (**+3.5% to +36.8%** E2E for only `+4–9%` verify time at `BS=1`). | **Context-Priced Tree Width (`xpu-qwen27-lone-tree-width`)**: Fixed 15-node tree beats width-3 at short ctx (`127 vs 85 tok/s`) **but collapses −51% at 121K (`13.12 vs 26.89 tok/s`)** due to unshared long-KV reads! Pricing tree width by live KV length keeps `127 tok/s` short and wins **+6.17%** at 121K. | **Survival-Product $\times$ Step-Cost Verifier (`vllm #47808`, `#52228`)**: Maximizes $\frac{1 + \sum_{i=1}^m \prod_{j\le i} c_j}{T_{\text{draft}} + T_{\text{verify}}(B + \sum m)}$ over startup-profiled CUDA-graph latency curves + double-buffered EMA ($\alpha=0.8$), preventing **−33% collapse at $c=256$** on B300. | **Ratio-of-EMAs Probe Gate (`mtp_gating_policy.cc:23-348`)**: $\hat{C}_{\text{spec}} = \frac{\text{EMA}(\text{ms})}{\text{EMA}(\text{tokens})}$ (`half_life=32`, `min_samples=16`, skip cold step 0); disables if $>1.05 \hat{C}_{\text{plain}}$; 4-step probe every `64` steps with geometric backoff (`128 -> 512`). | `mlx-core` **`sdpa_split` (`#4723`)** fixes the `33..128` `qL * gqa_factor` verification gap (**2.20×** `54 -> 119 tok/s` @ 32K on M5 Max) + capacity-padded cuDNN SDPA graph reuse (`#5061`, **106×**). |
| **Host-Device Sync & Graph Stitching** | Full-snapshot CUDA Graphs + XGrammar deterministic **jump-forward grafting** directly into verify tree (`471d34d6`). | **Batched `T > 0` Sampled MTP Lanes (`TF_FLASHNEXT_SAMPLED_HEADS=1`)**: Keeps temperature-sampled lanes inside shared multi-stream MTP GEMMs with `(seed, pos)` PRNG (**+15% to +24%** @ 4–5 streams). **Non-final chunk early-exit (`#2941`)**: skips final-layer O/MLP/LM-head when drafter taps mid-layers (**−9.2% to −11.7% TTFT**). | **Zero-D2H 3-Graph Stitching (`sglang #32219`, `#56601`)**: `[Draft Graph -> Verify Graph -> Extend Graph]` updates `seq_lens`, FlashMLA block tables, and GDN indices via **in-graph Triton hooks** (saving `~0.5 ms/step`) + `FutureMap` negative-slot relay (`#11210`). | **GPU-Chained Input Staging (`faba3507`)**: GPU TopK/TopP $\rightarrow$ async 4B `int32` readback + GPU input-handler writes `(tok, pos+1, mask)` before CPU sync (`WFE` on iOS ARM64 `39889f6f68` **+15–25%**; `EM_ASYNC_JS` `mapAsync` on WebGPU `fd03d1c326` **−4 ms/tok**). | `llama.cpp`: **Static multi-output GPU sampling (`#25532`, `#30223`)** copies `int32` IDs instead of `2.5 MB` `[D+1, V]` logits; zero-copy hidden-state view (`#31927`). `mlx-lm`: **$O(1)$ asymmetric KV rewind** (`dfd2d3e`: target `D-A`, draft `max(D-A-1, 0)`). |
| **Draft Head & Precision Compression** | Draft-only vocab truncation **`152K -> 64K` (`1.04×`, lossless)** vs `32K` cliff (`0.97×`, `f98267ff`). EAGLE-4 keeps `fc` + `lm_head` FP16 while quantizing layers to NVFP4 (`471d34d6`). | **`affine4` 4-bit Draft Head**: Saves **267 MiB** (`407.5 -> 140 MB`) on 79.6K vocab, **+16.4%** 1-stream code, zero target distribution drift. | `vllm #71717`: Zero-copy host UVA grammar bitmasks read once over PCIe/C2C (**−80 to −300 µs/step**). | Dynamic INT8 MTP weights avoid `440 MB/step` CPU FP16$\to$FP32 upcast (**2.7–3× faster MTP**, **−415 MB RSS**, `c31744fe85`). | `llama.cpp` `d2t` draft-to-target vocab mapping (`#29143`) for EAGLE-3/MTP. |

---

### 1.2 Optimization Laws, Crossovers & Traps (Categorized: Common vs Platform-Specific)

#### `[Common]` Cross-Platform Laws & Traps
1. **Law 1 — Draft-Seriality vs. Predictability Crossover (`TensorRT-Edge-LLM v0.12.1`, `vLLM #52816`):**
   - Deep autoregressive feature-fused drafters (**EAGLE-4**, 12 serial steps) dominate low-entropy domains (`HumanEval` `AL = 9.13`, `6.04×`) because token $t+k$ conditions on exact token $t+k-1$ embeddings, but pay $k \times T_{\text{draft\_step}}$ serial weight-streaming latency (`23.81 ms`). When domain entropy rises (`MT-Bench` `AL = 4.37`), single-forward block-diffusion drafters with local depthwise conv + register bilinear transition selection (**DFlash2**) or GRU rollout (**Domino**) + **DDTree** win by **+33%** (`62.95 vs 47.41 tok/s`) because $T_{\text{draft}}$ is $O(1)$ (`9.75 ms`).
2. **Law 2 — Joint Batch-Compute AND Context-KV Cost Pricing (`vLLM #47808` + `TensorFold xpu-qwen27-lone-tree-width`):**
   - Expected speculative throughput is governed by **both** total verify tokens across the batch $M_{\text{tot}} = B + \sum_{b=1}^B m_b$ (which pushes linear/MoE tiles across compute cliffs at high $B$, `vLLM #47808` `-33%` at $c=256$) **and** live KV context length $L_{\text{kv}}$ per sequence (where unshared verify-attention KV reads scale poorly on bandwidth-bound long contexts, `TensorFold` `-51%` at $L_{\text{kv}}=121\text{K}$). Optimal verify budget $m_b^*$ maximizes:
     $$m_b^* = \arg\max_{m \in [0, M_{\max}]} \frac{1 + \sum_{i=1}^m \prod_{j=1}^i c_{b,j}}{T_{\text{draft}}(m) + T_{\text{verify\_linear}}\!\left(B + \sum m\right) + T_{\text{verify\_kv}}(m, L_{\text{kv}, b})}$$
3. **Law 3 — Target Verification Grants Free Draft Lossiness With Sharp Sensitivity Cliffs (`TensorFold`, `TensorRT-Edge-LLM`, `LiteRT-LM`):**
   - Because target rejection sampling mathematically guarantees exact target distributions, the draft `lm_head` can be quantized to **4-bit group-32 `affine4`** (`-65%` head bytes, `+16.4%` tok/s) **and** vocab-trimmed to top **`64K` tokens** (`+4%` tok/s) with zero target degradation.
   - *Sharp Cliffs*: Trimming draft vocab below **`32K`** crosses an OOV cliff (`0.97×` net slowdown, `TRT-Edge f98267ff`); quantizing EAGLE-4's feature-fusion `fc` or DFlash's final decoder layer (`EDGELLM_DFLASH_DENSE_LAST_LAYER=1`) collapses `AL`.
4. **Law 4 — Closed-Loop Wall-Clock Ratio-of-EMAs Circuit Breaker (`LiteRT-LM 952bf286`, `e9b9db2a`):**
   - Analytical survival models drift under thermal throttling, heterogeneous co-scheduling, or calibration misfit. Maintain a runtime circuit breaker $\hat{C}_{\text{spec}} = \text{EMA}_{32}(\Delta t_{\text{round}}) / \text{EMA}_{32}(\Delta n_{\text{emitted}})$ (discarding step 0 cold warmup). Trip to plain decode whenever $\hat{C}_{\text{spec}} > (1 - \epsilon)\hat{C}_{\text{plain}}$ ($\epsilon = 0.05$), and probe 4 rounds every $64 \cdot 2^{\text{failures}}$ steps (capped at `512`).
5. **Law 5 — Asymmetric Off-by-One Draft Rewind & Non-Final Prompt Chunk Early-Exit (`mlx-lm dfd2d3e`, `TensorFold #2941`):**
   - When $A$ of $D$ draft tokens are accepted: target KV rewinds by $D - A$, whereas autoregressive draft KV rewinds by $\max(D - A - 1, 0)$ (feeding `[draft[-1], bonus]` on $A = D$). During chunked prefill, if the drafter taps intermediate target layers $\le L_{\text{tap}} < L_{\text{total}}$, skip layers $(L_{\text{tap}}, L_{\text{total}}]$ + final norm + `lm_head` on all non-final chunks (`-9.2% to -11.7%` TTFT).
6. **Common Traps:**
   - **Controller-Coupled Kernel Speedup Regression (`TensorFold #3305`):** Speeding up a 3–4 row verify kernel by `+5%` can shift a heuristic adaptive-depth controller's operating point (`3.08 -> 2.98` tok/chunk) and **regress** 2-stream throughput by `-3.2%`. Always re-Sweep controller thresholds after kernel optimization.
   - **Non-Deterministic MoE Reduction Breaking Greedy `AL` (`TRT-Edge 23aa9e4d`):** Atomic FP16 scatter-add across `topK` experts flips borderline greedy tokens between draft/verify, tanking `AL`. Always reduce MoE partials in **deterministic `topK` order in FP32**.
   - **Unmasked Padded Verify-Tree Slots (`TRT-Edge 23aa9e4d`):** Fixed-size verify buffers (`T_exec = 64`) leave garbage tokens/positions in unused slots `[M_valid..T_exec)`, generating `NaN` in attention/norm that leaks into valid rows unless masked to self-attending valid dummy state.
   - **Draft `log_softmax` vs. Target Raw Logits Contract Mixup (`TRT-Edge AGENTS.md`) & Speculative Grammar Parser Corruption (`sglang #49655`):** Never feed unverified draft tokens into stateful CFG/JSON `consume_token()` without rollback snapshots; graft deterministic grammar substrings directly into the verify tree (`TRT-Edge 471d34d6`).

#### `[Platform-Specific]` Speculative Decoding Specializations
- **`cuda-nvidia`:**
  - Stitch `[Draft Graph -> Verify Graph -> Extend Graph]` with **zero host sync** using in-graph Triton metadata/block-table/GDN fixups (`sglang #32219`, `#56601`), `FutureMap` negative-slot token relay (`sglang #11210`), and double-buffered EMA ($\alpha=0.8$) bucket selection (`vllm #47808`).
  - Feed `DDTree` packed `[T_exec, ceil(S/32)]` bitmasks directly into `fmha_decode_ctm` (`TRT-Edge f98267ff`) and pad cuDNN SDPA KV slices to capacity (`mlx-core #5061`, **106×** faster graph replay).
  - Read vocabulary grammar bitmasks zero-copy over PCIe/NVLink-C2C via host pinned `UvaBufferPool` (`vllm #71717`, saves `80–300 µs/step`).
  - On DGX/RTX Spark (`SM121`), inject a single dummy root kernel before multi-stream speculative graph branches (`mlx-core #4745`, **+45–51%**) and raise graph op capture limits (`#5027`, **+27%**).
- **`apple-silicon-metal`:**
  - Route multi-query verification where `qL * gqa_factor` lands in `33..128` to **`sdpa_split`** (`mlx-core #4723`, **2.20×** at 32K on M5 Max; `#4973` `>8` threshold on M1/M2 **up to 6.5×**), and linear layers for $M \in [3, 16]$ to **`qmv_mma` / `qmv_nax`** (`mlx-core #4787`, **2.89×**).
  - Overlap step $t+1$ symbolic lazy graph build via `mx.async_eval` before calling `.item()` on step $t$ (`mlx-lm b43194c`), or on Metal C++ runtimes replace `MTLCommandBuffer waitUntilCompleted` with user-space ARM64 `LDAXR`/`WFE` event waits (`LiteRT-LM 39889f6f68`, **+15–25%** decode).
- **`amd-rocm-hip`:**
  - Use **shared KV-walk multi-row verification** scoring 2 verify rows per K load and 4 verify rows per V load at $L_{\text{kv}} \ge 16\text{K}$, strictly bypassed at 1-row plain decode (`TensorFold #4673`, **+4–10%** on `gfx1151`).
  - On RDNA4 (`gfx1201`), gate BF16 WMMA verify tiles vs `v_dot2_f32_bf16` 1-row decode: a **1-ULP internal accumulator difference** shifts greedy trajectories and regresses 1-stream code by `-6.2%` if mixed inconsistently (`TensorFold 57805d5f2`).
  - Insert explicit `schedule_stream.wait_event(last_forward_done_event)` to prevent ROCm WAR hazards on shared `req_to_token_pool` tables (`sglang #27967`).
- **`vulkan-intel-xpu-webgpu`:**
  - **Intel Arc Xe2 (`BMG-G31`)**: Combine context-priced tree width (`15 -> 3` across `4K..121K`, fixing `-51%` collapse) with L2-warm `(rows, heads, kv_slices)` grid ordering (`+23%` @ 32K, `+33%` @ 131K, `TensorFold`) and multi-column ESIMD XMX DPAS for $M \in [2, 80]$ (`llama.cpp #29864`).
  - **Vulkan**: Fold GQA heads into `coopmat1` M-tiles (`llama.cpp #33267`, **3.68×**) and keep a single `VkCommandBuffer` open across draft+verify dispatches, flushing every 128 dispatches (`TensorFold f176c9f52`).
  - **WebGPU / Wasm**: Replace `emscripten_sleep(1)` (`setTimeout` $\ge 4\text{ ms}$ browser clamp) with `EM_ASYNC_JS` `buffer.mapAsync()` (`LiteRT-LM fd03d1c326`, **−4 ms/step**), and set command-buffer pre-encoding depth to `0` when main + drafter interleave on one `GPUDevice` (`b3c1a85366`).
- **`mobile-npu-arm-cpu`:**
  - Export shared-backbone multi-signature `.tflite`/NPU graphs (`MtpStep` + per-step `head_<i>`, `LiteRT-LM c31744fe85`, **2.7–3×**), warm up *only* the smallest static context bucket at init (`474a7e0caa`), and cap Qualcomm QNN HTP context-binary file reads at `16 MB` (`60bcb0a9f3`).
  - On CPU fallback sampling over 128K–256K vocabs, use SIMD 4-vector min-heap root-threshold pruning (`LiteRT-LM 4dcc05f8a3`, **4.8×** `TopK=40`).

---

### 1.3 Unified Skill Specification: `speculative-decoding-control-plane`

```yaml
skill_name: speculative-decoding-control-plane
scope: [Common, cuda-nvidia, apple-silicon-metal, amd-rocm-hip, vulkan-intel-xpu-webgpu, mobile-npu-arm-cpu]
goal: >
  Select, compress, graph-stitch, budget, and circuit-break speculative decoding across BS=1..256
  and 1K..256K+ context so speculative execution strictly dominates or cleanly yields to plain decode.
```

1. **Static & Load-Time Drafter Preparation (`[Common]`):**
   - Quantize draft/MTP `lm_head` to **4-bit group-32 `affine4`** + top-**`64K` `d2t` vocab map** (never `< 48K`); recode BF16 MTP decoder linears to `NVFP4`/`MXFP8`/`INT8` while preserving **FP16/BF16** on feature-fusion `fc` and final DFlash decoder layer.
   - Route architecture by expected acceptance regime: **DFlash2 / Domino + DDTree** as default general-purpose 1-pass drafter; **EAGLE-4** when code/structured `AL > 6.5`; **48-row boot-calibrated N-gram** when zero extra VRAM is available.
   - Enable non-final prompt chunk early-exit past `max(draft_tap_layers)` during chunked prefill.
2. **Per-Round Adaptive Tree & Batch Budgeting (`[Common]`):**
   - At engine init, record $T_{\text{verify}}(M_{\text{tot}})$ across token buckets and $T_{\text{verify\_kv}}(m, L_{\text{kv}})$ slope per KV block.
   - Batch all `T = 0` and `T > 0` lanes into one shared draft forward pass (sampling per-lane with deterministic `(seed, pos)` PRNG); prune candidate lattices via **DDTree** to exact budget $m_b^*(B, L_{\text{kv}, b}, \{c_{b,i}\})$ and mask unused verify slots `[M_valid..T_exec)` to self-attending dummy state.
   - Graft deterministic XGrammar/llguidance jump-forward tokens directly into the verify tree; snapshot parser stack prior to speculative validation.
3. **Zero-Sync Execution & Closed-Loop Guard (`[Platform-Specific]` + `[Common]`):**
   - Dispatch platform-native zero-D2H chaining (`cuda-nvidia`: 3-graph Triton-hooked `[Draft->Verify->Extend]` + `FutureMap`; `apple-silicon-metal`: `mx.async_eval` + `sdpa_split` + `qmv_mma/nax` + `WFE`; `amd-rocm-hip`: shared 2K/4V verify walk + `dot2`/`WMMA` parity guard; `vulkan-intel-xpu-webgpu`: 128-dispatch open cmdbuf + Xe2 L2 grid + `mapAsync`; `mobile-npu-arm-cpu`: lazy context-tier warmup + `head_<i>` split).
   - Update `MtpGatingPolicy` ratio-of-EMAs every round; suspend speculation when $\hat{C}_{\text{spec}} > 1.05 \hat{C}_{\text{plain}}$ and probe 4 rounds every $64 \cdot 2^k$ steps ($\le 512$).

---

## 2. Hybrid Recurrent + Sparse Attention State Management

### 2.1 Cross-Runtime Comparative Matrix

| Mechanism | `TensorRT-Edge-LLM` | `llama.cpp` | `SGLang` / `vLLM` / `FlashInfer` | `mlx-core` & `mlx-lm` | `TensorFold` & `LiteRT-LM` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **GDN / Linear-Attn State Layout & Inner Math** | Persistent FP32 `h0_source [R_pool, HV, K, V]` indexed by `state_indices`; `SM100/110` TMA/UMMA vs `SM120/121` 64-tok warp-MMA; Mamba2 SSD keeps inter-chunk FP32 state in registers/TMA (`ssd_cutedsl`). | **Double-BF16 Residual MMA (`#33868`, `eb9ac7fc6`)**: Splits FP32 `x -> bf16_hi + bf16_lo` and runs **3 BF16 Tensor Core MMAs** (`hi*hi + hi*lo + lo*hi`) into warp-resident FP32 state (~22-bit mantissa precision at Tensor Core speed!) + fused `SSM_CONV+SiLU+L2`. | **SGLang `[N, HV, V, K]` Transpose (`#20283`)**: Makes `K=128/256` contiguous (**16–32× wider coalesced loads**) + 6-op `packed_decode` (`#20627`). **FlashInfer `qwen_3_5_gdn_block.py`**: **1-launch SM100 CuTe-DSL megakernel** (`in_proj_ba -> conv1d+SiLU -> paged GDN -> RMSNorm -> FP8`). | **`mlx-core #5074` (`7666ea571`)**: Replaces 15-mul $(I+A)^{-1}$ with **6-mul masked Neumann series** + re-associates `diag(gamma)*X*(diag(beta)*(K*S))` (**`64 -> 8` state regs/thread, −44% FMAs, −59% LLC writes, 1.51×**). **`mlx-lm #1559`**: 8 value rows/warp + 2 `simd_shuffle_xor` (**1.88×**, 0 SMEM). | **TensorFold Dead-Half Elision (`d3e06e76`, `TF_GLM_KV_LIVE_HALF=1`)**: Omits unread `1 - cur` ping-pong bank via 1 parity bit (**−68 MiB/rank/turn, −22.5% cache IO**). **LiteRT-LM (`987620d48a`)**: `Duplicate()` ping-pong / in-place without COW-faulting masked KV. |
| **Zero-Clone Speculative State Verification** | **Read-Only Ancestor-Masked Tree Chunk (`gdnTreeChunkKernels.cu:82-110`, `bb8a1d18`)**: Evaluates $\le 64$ tree nodes reading `h0` **read-only**, stashing compact 1-D `(k_norm, log_decay, beta, v)` per node, then replays exact rank-1 update strictly along $\le 16$ accepted nodes (`mamba2CommitPolicy.cpp`). | **`rs_replay` Pending-Input Ring (`d35dc4d9e`, `#31669`)**: Zero state-clone VRAM & static `GGML_SCHED_NO_REALLOC` topology—defers accepted-token commit to *next* round's prologue (`n_pend` step inputs replayed into base state before $D$ ephemeral draft tokens). | **SGLang Parent-Pointer Tree Delta (`#11133`, +6%)** & **vLLM Fused Rewind (`#51674`, `#52539`)**: `fused_gdn_decode_post_conv_mtp` runs 8 speculative steps + automatic rewind to `num_accepted_tokens` in 1 kernel. | `BatchRotatingKVCache` + `ArraysCache` trim/rewind in `generate.py`; requires `mx.contiguous(conv[:, -3:])` (`#1077`) so 3-token conv state never pins 2048-token prefill buffers, plus `mx.depends` (`#1790`). | **LiteRT-LM Selective Rewind (`920b8452`, `ff537252f4`)**: Rewinds global KV in $O(1)$ while snapshotting **only** modulo-wrapping SWA ring buffers (`p mod R` overwrite!) and recurrent states. |
| **Sparse Attention, Indexer & Softmax Pruning** | **Skip-Softmax (`471d34d6`)**: Decoupled 2k-step `(seqlen_bin, S)` prefill/decode threshold tables + `dense_cubin`/`skip_cubin` + **offline mass-share gate ($r = m/s < 0.3$)** preventing **−18.2% LongBench collapse** on hybrid models! **Qwen4 QSA (`e649dadc`)**: `512×4 + tail = 2051` budget, 8-split decode. | **DSA `LIGHTNING_INDEXER` + PDL (`#24231`, `#33682`)**: Warp `__ballot_sync` + `__popc` prefix scan compacts active KV indices (gated on `n_kv_max <= n_kv / 4`) and chains into compact FA via **CUDA PDL**. | **FlashInfer `qwen_3_8_block.py`**: 1-launch SM107 sparse attn + indexer + top-k + GQA + O-proj; **MLA Matrix Absorption (`#551`)** ($2,821\text{ GB/s}$ on H100); **SGLang `HiSparse` (`#20343`)** offloads cold KV to host DRAM while streaming top-$k$ hot slots. | **4-Stage DSA Sparse MLA (`mlx-lm #2013, #2027, #2046`)**: `blocked_topk(4096)` + `mx.depends` block ordering (**−19.8 GB, 1.73×**) + `sparse_mla_attend` sharing `[BK=32, 576]` latent tile in SRAM across 16 Q heads (**3.69× @ 128K**, `150.8 tok/s`). | **TensorFold Cross-Stream Shared DSA Index (`1ed0204b8a`, `TF_GLM_INDEX_SHARE=1`)**: Runs `glm_index_scores` **once** across concurrent streams sharing a prefix (**−22.2% step time @ 1M ctx**, `98.47 -> 76.56 ms` on 4× GB10). |
| **Hybrid Paged Memory, SWA & Multi-Turn Cache** | **Bounded SWA Pool (`boundedSwaKVPageManager.cpp`)** (>70% KV savings on Gemma 4); **MLPerf 4× Lease Ratio** (`maxKV=32768` vs `maxInput=8192`) + 1-slot `160 MB` turn-boundary recurrent snapshot (**6.4× Thor speedup**, `bb8a1d18`); multimodal `block_extras` hash (`blockHash.cpp`). | Dual `iswa` KV pools + shared-prefix SWA min-pos reclamation (`#32309`); transposed `kv_rows` bitmaps (`#29510`); **unconditional `fill(0)` reset** fixing `NaN * 0.0f` state poison (`#31913`). | **Unified `LCM` Byte Arena (`vllm #37853`, `sglang #14792`)** + **`cuMemMap` virtual KV (`vllm #56492`)** + **Mamba$\to$Attention recycle pre-zeroing (`vllm #35219`)** + **atomic draft/DSA sidecar co-restore (`sglang #30393`)** + **`<think>` offload skip (`vllm #43797`)**. | `PromptTrie` exact/LCP checkpointing (`mlx-lm`) + `RotatingKVCache` sink-preserving ring (`[0:keep]`) + `mx.clear_cache()` periodic pool hygiene. | **LiteRT-LM Async `<thought>` Strip (`c3724b0d9e`)**: Re-prefills thought-stripped context on background worker while user reads/types next turn. |

---

### 2.2 Optimization Laws, Crossovers & Traps (Categorized: Common vs Platform-Specific)

#### `[Common]` Cross-Platform Laws & Traps
1. **Law 1 — Read-Only Deferred-Replay Speculative Recurrence (`TRT-Edge bb8a1d18` + `llama.cpp #31669`):**
   - Never clone `[HV, K, V]` recurrent states across speculative draft steps or tree branches (`64 × 160 MiB = 10 GiB` bandwidth explosion). Evaluate all $T_{\text{tree}} \le 64$ candidate nodes in parallel masked-chunk/surrogate-attention form reading base state `S_0` **read-only**, stash compact 1-D per-node vectors `(k_norm, log_decay, beta, v)` (`~2 KB/node`), and commit only the $A \le 16$ accepted steps—either immediately after verify (`TRT-Edge`) or fused into the **next step's prologue (`rs_replay`, `llama.cpp #31669`)** so graph topology stays 100% static across variable $A$.
2. **Law 2 — Algebraic Register Diet Before Hardware Tiling (`mlx-core #5074` + `SGLang #20283`):**
   - Chunkwise Gated DeltaNet spills registers across every GPU architecture if $(I+A)^{-1}$ is expanded naively (15 matrix muls, 64 state floats/thread) or if `[N, HV, K, V]` forces strided `V`-minor loads. Two hardware-agnostic transformations eliminate both bottlenecks simultaneously:
     1. **Transpose recurrent state to `[N, HV, V, K]`** so inner reduction `K = 128..256` is contiguous in memory (**16–32× wider vector loads**).
     2. **Replace $(I+A)^{-1}$ with a 6-multiply masked Neumann series + right-to-left associative reorder** $\text{diag}(\gamma) X (\text{diag}(\beta)(K S))$, shrinking per-thread live state registers by **8× (`64 -> 8` floats)** and cutting FMAs by **44%**.
3. **Law 3 — Softmax-Mass-Share Gate ($r < 0.3$) for Dynamic KV Sparsity on Hybrid Models (`TRT-Edge 471d34d6`):**
   - In pure Transformers, early layers concentrate sink attention mass while many heads carry negligible non-sink mass. In **hybrid linear/SWA + sparse global-attention models** (`Qwen3.5/3.8`, `Gemma 4`, `GLM-5`), the few remaining global-attention layers carry almost *all* long-range retrieval with flat, diffuse softmax distributions. Applying Skip-Softmax blindly causes **−15.4% to −18.2% LongBench collapse**! Gate dynamic tile skipping offline per architecture using non-sink attention mass share $r = m / s$: enable only when $\text{median}(r) < 0.3$.
4. **Law 4 — Shared-Prefix Indexer Deduplication & Sparsity Profitability Gate (`TensorFold 1ed0204b8a`, `llama.cpp #33682`):**
   - When $B_{\text{share}}$ concurrent decode lanes share a cached prefix of length $P$, compute sparse-attention / DSA Lightning Indexer scores over $[0..P)$ **once per round** instead of $B_{\text{share}}$ times (**−22.2% step latency at 1M context**), evaluating per-lane indexers only on unshared suffixes $[P..L_b)$. Gate index compaction + gather attention on `n_kv_selected <= n_kv_total / 4`; above 25% density, dense FlashAttention wins.
5. **Law 5 — Unified Hybrid Memory Lifecycle: 4× Lease Headroom, Dead-Half Elision & `<think>` Compaction (`TRT-Edge bb8a1d18`, `TensorFold d3e06e76`, `vLLM #43797`, `LiteRT-LM c3724b0d9e`):**
   - Size KV page capacity to $\ge 4 \times \text{maxInputLen}$ on multi-turn agentic workloads (**6.4× MLPerf speedup**), capture 1-slot turn-boundary recurrent snapshots omitting dead ping-pong banks (**−22.5% cache IO**), skip host KV offload during ephemeral `<think>` blocks whose subsequent stripping shifts token positions, and re-prefill stripped turns asynchronously during user think-time.
6. **Common Lethal Traps:**
   - **Trap A — Unified Byte-Pool Mamba `fp32` $\to$ Attention `fp8`/`fp16` `NaN` Poison (`vLLM #35219`, `llama.cpp #31913`):**
     - Recycling a physical memory block from recurrent state (`fp32`) to paged KV (`fp8_e4m3`/`fp16`) reinterprets valid `fp32` bit patterns as `NaN`/`Inf`. FlashAttention's `0.0 * NaN = NaN` padding mask then poisons the entire sequence! Similarly, resetting poisoned recurrent slots via `state *= 0.0f` preserves `NaN` (`#31913`). **Mandatory invariant:** Pre-zero blocks with unconditional `memset`/`fill(0)` on every cross-dtype pool transition, and run tests on `0xFF`-filled arenas.
   - **Trap B — SWA Modulo-Ring Overwrite Breaking $O(1)$ Speculative Rewind (`LiteRT-LM 920b8452`, `ff537252f4`):**
     - Sliding-window caches writing in-place at `pos % W` overwrite historical keys from `pos - W`. If $D$ draft tokens are rejected, decrementing `offset -= (D - A)` leaves corrupted keys at `(pos - W) % W`! Either allocate `window_size + max_draft_slack` physical slots (`TRT-Edge boundedSwaKVPageManager`) or snapshot the $D$ overwritten SWA ring slots before verify.
   - **Trap C — Non-Atomic Sidecar Eviction (`sglang #30393`) & Multimodal Hash Collision (`TRT-Edge blockHash.cpp`):**
     - Evicting/restoring target KV without co-restoring draft KV, recurrent snapshot, and DSA indexer cache causes silent speculative acceptance collapse; hashing `<image>` token IDs without folding `SHA256(media_bytes) + mRoPE_coords + lora_id` causes cross-image hallucination.

#### `[Platform-Specific]` Hybrid & Sparse State Specializations
- **`cuda-nvidia`:**
  - Fuse `in_proj_ba -> conv1d+SiLU -> paged [N,HV,V,K] GDN -> gated RMSNorm -> FP8 quant` into a **1-launch SM100/110 CuTe-DSL megakernel** (`FlashInfer qwen_3_5_gdn_block.py`), or on `SM80–SM120` execute chunked prefill via **3-MMA `bf16_hi + bf16_lo` residual Tensor Cores** (`llama.cpp #33868`, ~22-bit mantissa precision without FP64/FP32 ALU bottlenecks).
  - Chain `LIGHTNING_INDEXER` `__ballot_sync`/`__popc` compaction into sparse FA via **CUDA PDL**, enforcing **both** static SASS/PTX checks: (1) `griddepcontrol.wait` is emitted (`-DCUTLASS_ENABLE_GDC_FOR_SM100=1`, `FlashInfer #2780`), and (2) **zero `ld.global.nc` precedes `griddepcontrol.wait`** (never mark cross-kernel activation pointers `__restrict__`, `TensorFold #3652`!).
  - Use `cuMemAddressReserve` + `cuMemMap` (`vLLM #56492`) so CUDA-graph base pointers stay immutable while physical KV/recurrent capacity grows/shrinks dynamically.
- **`apple-silicon-metal`:**
  - Use `gated_delta_fused_nax` (`mlx-core #5074` Neumann + associative reorder) for chunked prefill on M5+ NAX, and SIMD-packed 8-rows/warp butterfly reductions (`mlx-lm #1559`, 0 threadgroup SMEM, **1.88×**) for decode.
  - For DSA / Sparse MLA (`mlx-lm #2013, #2027, #2046`), run `blocked_topk(4096)` serialized via `kb = mx.depends(kb, best_v)` (**−19.8 GB**), then load each selected `[BK=32, 576]` latent tile once into threadgroup SRAM across 16 Q heads via `matmul2d`/`simdgroup_matrix` (routing attention `P × V` around M5 NAX's 10-bit probability truncation when exactness requires it, `TensorFold m5-attention-precision`).
  - Always call `mx.contiguous(conv_input[:, -3:])` (`mlx-lm #1077`) and `mx.depends(out, mutated_state)` (`#1790`), and shard `MTLResidencySet` into $\le 32$ sets ($\le 5\%$ working set each) to avoid macOS 27's **56× eviction cliff** (`mlx-core #4211`).
- **`amd-rocm-hip`:**
  - Map `[N, HV, V, K]` coalesced state loads to `wave32` (`gfx1100/1151/1201`) or `wave64` (`CDNA3`) vector registers with zero LDS spills, fold GQA query heads into WMMA/MFMA M-tiles (`llama.cpp #32930`), and cancel aborted long-context prefill chunks *before* enqueueing remaining sub-chunks (`TensorFold 5429554e`, **130× faster** `4.74 s -> 0.035 s` cancel-to-idle).
- **`vulkan-intel-xpu-webgpu`:**
  - On Intel SYCL/Arc, route strided-V MLA (`nb2 > elem_size * head_dim_v`) to `oneMKL` SDPA (`llama.cpp #29171`, **2.99×**) and compile K-quant/indexer shaders at `SIMD8` (`16×16` subgroup matrix, `#32706`) to avoid Xe register spills.
  - On Vulkan (`flash_attn_base.glsl`), fold attention sinks into online softmax post-loop rescaling and cap `split_k = 1` when `head_dim_v >= 512` (`llama.cpp #33267`, **+13.8%**).
  - On ML Drift / WebGPU / OpenCL, declare KV and recurrent state buffers as **external GPU tensors** (`LiteRT-LM fad4bbac21`) to eliminate per-step linear$\leftrightarrow$texture layout conversion shaders.
- **`mobile-npu-arm-cpu`:**
  - Disaggregate ring-buffer `HWKVCacheUpdate` onto ARM NEON (`vst1q` hidden-major / 2-memcpy sequence-major) and bind into static NPU transformer blocks via zero-copy `AHardwareBuffer`/`DMA-BUF`/`FastRPC` `TensorBuffer::Duplicate()` (`LiteRT-LM`), while gating all other handwritten ops behind model `ExecutorMetadata` (`fd79fb1592`).
  - Never `memset(0)` masked KV caches at conversation reset on mobile OSes (`LiteRT-LM 987620d48a`), preventing COW zero-page physical fault storms.

---

### 2.3 Unified Skill Specification: `hybrid-recurrent-sparse-state-engine`

```yaml
skill_name: hybrid-recurrent-sparse-state-engine
scope: [Common, cuda-nvidia, apple-silicon-metal, amd-rocm-hip, vulkan-intel-xpu-webgpu, mobile-npu-arm-cpu]
goal: >
  Manage Gated DeltaNet / Mamba2 recurrent states, sliding-window rings, and sparse/DSA KV caches
  under speculative tree verification, continuous batching, and multi-turn prefix reuse without state
  cloning, NaN pool contamination, or hybrid accuracy collapse.
```

1. **Canonical Memory & Layout Contract (`[Common]`):**
   - Store linear-attention states as **`[Pool, HV, V, K]`** (`K`-contiguous) with 1-bit parity live-bank tracking (never serializing dead ping-pong halves).
   - Allocate from a single `LCM(group_page_bytes)` arena (backed by `cuMemMap` on CUDA or sharded `MTLResidencySet` on Metal) with **mandatory `fill(0)` on any recurrent$\to$KV dtype transition**, `window_size + max_spec_tokens` SWA page pools (no overwrite hazard on speculative rewind), and `>= 4x maxInputLen` total KV lease capacity.
   - Key prefix caches by `Hash(parent_hash, tokens, media_sha256, mrope_coords, lora_id)` and co-evict/co-restore `(target_kv, draft_kv, dsa_index_cache, recurrent_snapshot)` atomically.
2. **Speculative & Chunked Execution (`[Common]` + `[Platform-Specific]`):**
   - Verify speculative trees ($T \le 64$) via read-only base state `S_0` + compact per-node `(k_norm, log_decay, beta, v)` scratch, replaying accepted steps in the **next round's fused prologue (`rs_replay`)** for static graph shapes.
   - Use 6-multiply masked Neumann $(I+A)^{-1}$ + right-to-left associative reorder in chunked kernels, paired with `bf16_hi + bf16_lo` 3-MMA Tensor Cores (`cuda-nvidia`), `gated_delta_fused_nax` (`apple-silicon-metal`), or `wave32` register loops (`amd-rocm-hip`).
3. **Sparse Attention & Skip-Softmax Governance (`[Common]`):**
   - Deduplicate sparse indexer scoring across concurrent requests sharing a cached prefix; compact indices only when `selected_kv <= total_kv / 4`; enable Skip-Softmax **only** on layers passing offline non-sink mass-share calibration ($r = m/s < 0.3$).

---

## 3. Low-Bit Tensor Core, Matrix Unit & Micro-Batch Kernel Co-Design

### 3.1 The Universal 4-Regime $M$-Dispatch Law (`[Common]`)

Across **all seven** runtimes (`TRT-Edge`, `TensorFold`, `llama.cpp`, `mlx-core`, `FlashInfer`, `ExecuTorch`, `LiteRT-LM`), relying on a binary `GEMV (M=1)` vs `Vendor GEMM (M>1)` split creates a **2× to 11× performance chasm** for $M \in [2, 64]$—the exact regime where speculative tree verification (`M = 4..64`), small continuous decode batches, and skewed sparse MoE experts live!

```mermaid
flowchart LR
    M1["Regime 1: M = 1\nPure Decode GEMV\n• Coalesced 128b weight stream\n• Register dequant + warp shuffle\n• Companion int8/bsums[16] dot"] --> M2["Regime 2: M = 2..24\nSpeculative & Skewed-MoE Micro-MMA\n• W4A16 / W2A16 (skip A-quant M<=6)\n• Streaming weight + small MMA tile\n  (mmq-few, qmv_mma/nax, tn8..tn16)"]
    M2 --> M3["Regime 3: M = 25..256\nOccupancy-Boosted Split-K / Narrow Tile\n• SM-count-aware 16x128 / 32x32 tiles\n• Deterministic FP32 slice reduction\n• 64-col narrow-expert fast path"]
    M3 --> M4["Regime 4: M > 256\nCompute-Bound Block-Scaled GEMM\n• W4A4 NVFP4/MXFP4 or W8A8 MMA\n• TMA / UMMA / WMMA / NAX / AMX / HMX\n• Column-outermost L2 tile reuse"]
```

#### `[Common]` Low-Bit Kernel Laws
1. **Companion Activation Block & Zero-Point Hoisting (`llama.cpp #1684`, `TRT-Edge`, `TensorFold`):** Quantize activations *once* per row into companion blocks (`q8_K` with 16-element `int16 bsums[16]`, `UE4M3`, or `UE8M0`)—and for MoE `topK` routing, **quantize once before scattering** (`llama.cpp #25441`, **−61% quant time**). Asymmetric zero-point terms reduce to $1$ scalar MAC per 16 elements; super-block scales multiply *after* FP32 MMA accumulation to prevent BF16 double-rounding (`TRT-Edge w2a16_gemm`).
2. **Dynamic Activation-Quant Crossover at $M \le 6$ (`TRT-Edge e649dadc`, `TensorFold #2238`):** Dynamic FP4/INT8 activation quantization overhead exceeds W4A4/W8A8 Tensor Core savings for tiny $M$. Below $M \le 6$ (or bandwidth-bound decode), dequantize sub-4-bit weights (`NVFP4`, `IQ2_XXS` with separated payload vs scale planes) directly into W4A16/W2A16 registers/TMEM.
3. **Tail-Tile & Narrow-Expert Adaptation (`mlx-core #4554, #4853`, `TRT-Edge e649dadc`, `TensorFold #4951`):** Choose tile height dynamically (`tn8, tn16, tn32, tn64, tn128` or `16×128` when `blocks <= 0.5 * num_sms`, **4.1× speedup**) and provide a `BN=64` fast path for experts with $N \equiv 64 \pmod{128}$ (**2.3–3.8× speedup**).
4. **Zero-Copy Page-Aligned Load-Time Repack (`TRT-Edge`, `llama.cpp #5780`, `LiteRT-LM #32172`, `TensorFold`):** Repack standard checkpoint weights into target-interleaved panels (`64-row` UMMA, `32-col` Vulkan `uvec4`, `VNNI 16×64`, XOR-`0x8` signed nibbles) directly into the persistent device arena while streaming via `O_DIRECT` or immediately calling `madvise(MADV_DONTNEED)` (**−43% to −66% peak RSS**).
5. **Selective Outlier Escapes (`TRT-Edge`, `llama.cpp #5453`):** Preserve FP16/BF16 on `< 3%` bottleneck tensors (final decoder layer `o_proj`/MLP when activations exceed `65,504`, EAGLE-4 `fc`, shared PLE projections, `attn_v`/`attn_o` in `< 2 bpw` `IQ1_S`).

#### `[Platform-Specific]` Low-Bit Kernel Tracks
- **`cuda-nvidia`:**
  - **ISA Split (`SM100/110` vs `SM120/121`)**: Never conflate datacenter/Thor Blackwell (`tcgen05.mma` UMMA + TMEM warp-specialized `nvfp4_a16_blackwell_moe` / `nvfp4_moe_cutedsl`) with GeForce/Spark Blackwell (`mma.sync.aligned.kind::mxf4nvf4.block_scale` + PTX 9.2 `fp4pair` + single-launch resident-grid `nvfp4_fused_moe_cutedsl` below `640` routed rows). Check `NVML` SKU brand for GeForce halved FP32-accum MMA throughput (`llama.cpp #30672`).
  - **GB10 (`SM121`) Unified LPDDR5X**: Enable software `prefetch.global.L1` in `MMVQ` *only* on GB10 (`llama.cpp #26705`), use `cudaMallocAsync` never `cudaMallocManaged` (`mlx-core #2725` **7.9×**, `TRT-Edge`), compile `aarch64 nvcc` under `setarch -R` (`TensorFold fad7e142` fixing 8–18% ASLR register-count lottery), and never attach `ncu` to a live multi-GB unified-memory server.
  - **Compiler Guard**: Avoid FFMA fusion when Gate-1 IEEE `±Inf` overflow parity against unfused BF16 product reference is required (`TensorFold inkling2-sm120-prompt-64x16`).
- **`apple-silicon-metal`:**
  - Route $M=1 \to$ `qmv_fast` (halving rows/simdgroup $4 \to 2$ on M5 Max NVFP4 when $N \ge 4096$, `mlx-core #3961`), $M \in [3, 16] \to$ **`qmv_mma` / `qmv_nax`** (`#4787`, **2.89×**), $M \in [17, 256] \to$ 1-barrier `4×(16×64)` `qmm_t_nax_splitk` (`#4682`, `#4781`, **2.07–2.6×**).
  - Decode `F8_E4M3` on Apple GPUs via a **512-byte `half[256]` threadgroup LUT** (`llama.cpp #33533`, **75× PP speedup**, reaching 97% of `Q8_0` TFLOPS), support direct `BF16` activations (`#32677`, **+25%**), parallelize MoE router + expert dedup across threadgroups (`TensorFold #5471`, **+8%**), cap M5 NAX integer partial-sum loop bounds (`TensorFold dsv41-xmma-units`), validate M1/M2 register-shrunk `maxTotalThreadsPerThreadgroup` (`224/512`), and keep Apple ANE column-split off by default (`TensorFold qwen35-ane-share`, IOSurface/FP16 drift).
- **`amd-rocm-hip`:**
  - Use **0-bit-exact `16×16×16` INT8 WMMA** (`__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32`, 0 spills, `143–185 VGPRs`) for quantized MoE prefill on `gfx1151`/`gfx1201` (`TensorFold 731c6c1f1`, **+38–45% prefill**), lower `MMVQ -> MMQ` crossover (`ne11 >= 4`, `llama.cpp #33448`, **+34–39%**), and account for unified-memory Linux/Windows iGPU `mmap` $2\times$ allocation on Strix Halo (`llama.cpp`).
- **`vulkan-intel-xpu-webgpu`:**
  - **Vulkan**: Repack Q4 into 32-col `uvec4` tiles (`TensorFold 1672502d4`, **3.0×**), cap multi-row shaders at **4 rows/thread** (8 rows spills NIR$\to$AIR on Honeykrisp, `7ef716e5c`), use `coopmat1` INT8 `Q8_1` (`llama.cpp #27952`) + `coopmat2` Stream-K (`#28528`), and hoist scale decode per row on Mali Valhall (`#33704`, **+17–22%**).
  - **Intel Arc / SYCL**: Use SIMD8 `16×16` subgroup matrices (`llama.cpp #32706`, **1.72×**), ESIMD XMX DPAS for $M \in [2, 80]$ (`#29864`), and device-side MoE token-binning (`#30156`, **1.73×**).
- **`mobile-npu-arm-cpu`:**
  - **ARM / x86 CPU**: Integrate KleidiAI `8da4w` + SpinQuant integer FHT (`ExecuTorch #19866`, **2.6× decode / 4.3× prefill**), cap ARM SME threads to physical SMCUs via `smidr_el1` / `cpusperl2` (`llama.cpp #30808`), use bit-split SVE `svusdot` on `Q5_K` (`#31736`, **1.75×**), L2-panel (`256×256`) K/IQ unpack for $B \ge 32$ (`#27851`, **3–6×**), LUT-free base-3 `TQ1_0` multiply-shift (`#8151`), and pin workers exclusively to Prime+Mid cores while disabling Windows EcoQoS (`LiteRT-LM 62f7a8ec35`, `e3faa91f28`).
  - **Hexagon / OpenVINO NPU**: Ping-pong `32×32` weight tiles via async `dma_queue` into VTCM SRAM for HVX dequant $\to$ HMX `W8A8` (`llama.cpp #33831`), and share `NPUW_WEIGHTS_BANK` (`NPUW_FOLD=YES` prefill, `NO` decode) + immediate `MADV_DONTNEED` (`#32172`, **−43% RSS**).

---

## 4. Beyond-SOTA Synthesis: Five Cross-Pollinated Optimizations No Single Engine Combines Today

Each blueprint below fuses battle-tested components from **3 to 6 independent runtimes** into a compound architecture that does not exist in any single repository today.

---

### Beyond-SOTA #1: Zero-D2H Context- & Batch-Priced `affine4` DFlash2 + DDTree Pipeline with Closed-Loop Probe Gating

- **Cross-Pollinated Lineage:**
  - `TensorRT-Edge-LLM`: 1-pass `DFlash2` (`23aa9e4d`) + 2-stage GPU `DDTree` packed bitmask (`f98267ff`) + `64K` draft vocab trim + XGrammar jump-forward grafting (`471d34d6`).
  - `TensorFold`: `affine4` 4-bit draft head (`-267 MiB`, `+16.4%`) + `T > 0` batched sampled draft lanes (`+15–24%`) + context-priced tree width (`xpu-qwen27-lone-tree-width`) + non-final prompt chunk early-exit (`#2941`, `-11.7%` TTFT).
  - `vLLM`: Profiled CUDA-graph step-cost $\times$ survival-product optimizer + double-buffered EMA ($\alpha=0.8$) (`#47808`, `#52228`).
  - `SGLang`: Zero-D2H 3-graph `[Draft -> Verify -> Extend]` Triton-hooked stitching (`#32219`, `#56601`) + `FutureMap` relay (`#11210`).
  - `LiteRT-LM`: Ratio-of-EMAs wall-clock circuit breaker with geometric-backoff 4-step probing (`952bf286`, `e9b9db2a`).
- **Why No Engine Combines This Today:**
  - `TensorRT-Edge-LLM` has `DFlash2 + DDTree` at `BS=1`, but uses static tree widths (regressing at 128K context and high batch) and lacks `affine4` draft heads, `T > 0` multi-lane draft batching, or closed-loop probe gating. `vLLM` and `SGLang` have multi-batch overlap and survival scheduling, but verify linear chains rather than `DDTree`-pruned block-diffusion trees with context-KV pricing or wall-clock probe circuit breakers.
- **Unified Mechanism:**
  1. Compress the `DFlash2` drafter with **NVFP4/MXFP8 middle layers + FP16 final layer + `affine4` 64K-vocab `lm_head`** (cutting draft footprint by ~3× and draft latency to `< 6 ms` on 27B models).
  2. During chunked prefill, exit non-final chunks right after the highest DFlash tap layer (`L_tap`).
  3. On every decode round, execute `[DFlash2 Draft -> DDTree Prune -> Target Verify -> Draft/State Extend]` with **zero D2H sync**: `DDTree` reads the double-buffered survival EMA + live $(B, L_{\text{kv}, b})$ cost table on device to dynamically size each request's tree $m_b^* \in [0, 64]$ (and grafts deterministic CFG tokens when grammar-constrained), keeping both `T=0` and `T>0` lanes batched.
  4. An asynchronous host completion callback feeds `(round_ms, emitted_tokens)` into `LiteRT-LM`'s ratio-of-EMAs gate, tripping cleanly to `m_b^* = 0` under extreme batch/context contention and probing 4 steps every `64..512` rounds.
- **Taxonomy Split:**
  - `[Common]`: Joint $(B, L_{\text{kv}})$ tree-budget equation, `affine4` + `64K` draft head compression, `T > 0` seeded lane batching, non-final chunk early-exit, ratio-of-EMAs probe circuit breaker.
  - `[Platform-Specific]`: `cuda-nvidia` (3-graph Triton-hooked stitching + `fmha_decode_ctm` bitmask + UVA bitmasks); `apple-silicon-metal` (`mx.async_eval` + `sdpa_split` + `qmv_nax`); `amd-rocm-hip` (2K/4V shared KV verify walk); `vulkan-intel-xpu-webgpu` (Xe2 L2 grid + 128-dispatch batching).
- **Hardware Conditions & Expected Gains:**
  - Across `BS = 1..256` and `L_kv = 1K..128K`: **+25–40% higher `BS=1..16` chat/agentic throughput** over EAGLE-4/chain-MTP, **−9% to −12% drafted TTFT**, **zero −33% high-batch collapse** at $c=256$, and **+115% recovery** over fixed-tree speculation at $\ge 120\text{K}$ context.
- **Failure Guards:**
  - Never trim draft vocab `< 48K`; keep DFlash final layer + selector in FP16/BF16; mask padded verify nodes `[M_valid..T_exec)`; re-profile $T_{\text{verify}}(M_{\text{tot}}, L_{\text{kv}})$ automatically per engine build so controller thresholds never go stale after kernel upgrades (`TensorFold #3305` guard).

---

### Beyond-SOTA #2: Deferred-Replay (`rs_replay`), `[N, HV, V, K]`-Transposed, Neumann + Double-BF16 Hybrid Speculative Megakernel

- **Cross-Pollinated Lineage:**
  - `TensorRT-Edge-LLM`: Read-only base-state ancestor-masked tree evaluation (`gdnTreeChunkKernels.cu`, `bb8a1d18`).
  - `llama.cpp`: `rs_replay` next-step prologue commit (`#31669`) + `bf16_hi + bf16_lo` 3-MMA residual Tensor Core chunk kernel (`#33868`).
  - `SGLang`: `[N, HV, V, K]` K-contiguous state transpose (`#20283`) + packed recurrent decode (`#20627`).
  - `mlx-core`: 6-multiply masked Neumann $(I+A)^{-1}$ + right-to-left associative reorder (`#5074`, `64 -> 8` state regs/thread).
  - `FlashInfer`: 1-launch sublayer megakernel (`qwen_3_5_gdn_block.py` "frost").
  - `TensorFold`: 1-bit parity dead-half recurrent elision (`d3e06e76`).
- **Why No Engine Combines This Today:**
  - `FlashInfer`'s 1-launch megakernel and `SGLang`'s `[N, HV, V, K]` layout target small chain MTP ($\le 8$ tokens), whereas `TRT-Edge` verifies 64-node `DDTree` topologies using a post-verify host-scheduled replay launch on `[HV, K, V]` states, and neither uses `mlx-core`'s Neumann 8× register diet or `llama.cpp`'s 22-bit `bf16_hi + bf16_lo` Tensor Core chunk decomposition + `rs_replay` zero-realloc prologue fusion.
- **Unified Mechanism:**
  1. Store persistent GDN/KDA state in **`[Pool, HV, V, K]`** (`K=128/256` contiguous, single live bank).
  2. Fuse **two phases into one persistent sublayer megakernel**:
     - *Prologue (`rs_replay`)*: Reads `accepted_node_ids[0..A_prev)` written on GPU by the *previous* round's verifier and advances `S_0` in warp registers along those $A_{\text{prev}}$ stashed `(k_norm, log_decay, beta, v)` tuples—**zero extra kernel launch and 100% static graph topology**.
     - *Main Tree / Chunk Evaluation*: Evaluates the current round's 64-node `DDTree` (or prefill chunk) reading updated `S_0` in registers without writing speculative states to HBM, computing intra-chunk $(I+A)^{-1}$ via **6-multiply masked Neumann series** and executing chunk matrix products via **3-MMA `bf16_hi + bf16_lo` Tensor Core ops** (`cuda-nvidia`/`amd-rocm-hip`) or **NAX `tile_matmad_nax`** (`apple-silicon-metal`), followed inline by gated RMSNorm + FP8/FP4 output quantization.
- **Taxonomy Split:**
  - `[Common]`: `[Pool, HV, V, K]` transpose, 6-mul Neumann series + right-to-left associative reorder, read-only tree verify + `rs_replay` next-round prologue commit, single-bank parity serialization.
  - `[Platform-Specific]`: `cuda-nvidia` (SM100/110/120 CuTe-DSL megakernel + `bf16_hi+bf16_lo` 3-MMA); `apple-silicon-metal` (`NAX` + 8-row/warp `simd_shuffle_xor`); `amd-rocm-hip` (`wave32` BF16 WMMA 3-pass residual); `mobile-npu-arm-cpu` (in-place `Duplicate()` external state + KleidiAI SME).
- **Hardware Conditions & Expected Gains:**
  - Hybrid models (`Qwen3.5/3.8`, `GLM-5`, `Nemotron-H`, `Kimi Linear`): **1.6×–2.2× faster GDN/SSM sublayer latency** during both prefill and 64-node speculative tree verification, **0 bytes speculative state-clone VRAM**, **−50% recurrent checkpoint RAM/IO**, and **22-bit FP32-equivalent numerical stability** over 128K+ tokens.
- **Failure Guards:**
  - Validate 4-layer teacher-forced **both cosine similarity (`>0.995`) AND norm ratio (`[0.98, 1.02]`)** (`TRT-Edge` dual gate) to verify Neumann + `bf16_hi/lo` accuracy; enforce `fill(0)` on pool slot init (`llama.cpp #31913` guard).

---

### Beyond-SOTA #3: Cross-Stream Shared-Prefix Sparse Indexer + Mass-Share-Gated Skip-Softmax + SRAM-Fused Latent Verify

- **Cross-Pollinated Lineage:**
  - `TensorFold`: Cross-stream shared DSA prefix index scoring (`1ed0204b8a`, **−22.2% @ 1M ctx**) + multi-query-row shared KV walk (`#4673`).
  - `llama.cpp`: Warp `__ballot_sync` + `__popc` active-KV index compaction + CUDA PDL overlap gated on `n_kv_max <= n_kv / 4` (`#33682`).
  - `TensorRT-Edge-LLM`: Decoupled length-binned Skip-Softmax tables + offline non-sink mass-share gate $r = m/s < 0.3$ (`471d34d6`).
  - `mlx-lm`: `blocked_topk(4096)` + `sparse_mla_attend` loading each selected `[BK=32, 576]` compressed latent tile once into SRAM across all query heads (`#2013`, `#2027`, `#2046`).
  - `SGLang`: `HiSparse` cold-KV NUMA host offload with hot-cache top-$k$ streaming (`#20343`).
- **Why No Engine Combines This Today:**
  - `TensorFold` shares prefix index scoring across streams on dense/DSA decode, `mlx-lm` shares gathered MLA latents across heads in SRAM, `llama.cpp` compacts indices with PDL, and `TRT-Edge` skips negligible softmax tiles inside the attention loop—each operates at a different stage of the attention hierarchy!
- **Unified Mechanism:**
  1. **Stage 1 — Prefix-Deduplicated Block Indexer**: Partition live batch sequences by shared Radix/Trie prefix node $P$. Run `blocked_topk` Lightning/QSA Indexer **once per shared prefix node** over $[0..P)$ and per-sequence only on delta $[P..L_b)$ (sharing prefix KV across multi-row speculative verify trees too).
  2. **Stage 2 — Density-Gated Warp Compaction + PDL**: Compact selected blocks via `__ballot_sync` + `__popc`. If `selected_blocks > total_blocks / 4` (or $L_b \le 2048$), dispatch zero-overhead `dense_cubin`; otherwise trigger Programmatic Dependent Launch into Stage 3 while cold evicted blocks remain on NUMA host DRAM (`HiSparse`).
  3. **Stage 3 — SRAM-Shared Latent Gather + Calibrated Inner-Loop Skip-Softmax**: Load each indexed compressed latent/KV block **once into SMEM/TMEM** across all `GQA * T_verify` folded query rows, and apply length-binned **Skip-Softmax** to bypass `V`-loads/`P@V` on surviving tail tiles **exclusively on layers that passed offline $r = m/s < 0.3$ calibration**.
- **Taxonomy Split:**
  - `[Common]`: Shared-prefix indexer deduplication, `<= 25%` sparsity compaction gate, offline $r = m/s < 0.3$ mass-share calibration gate.
  - `[Platform-Specific]`: `cuda-nvidia` (PDL compaction$\to$FA with SASS no-`__restrict__`/GDC audit + `tcgen05` latent absorption); `apple-silicon-metal` (`mx.depends` block ordering + `sparse_mla_attend` `NAX` SRAM sharing); `amd-rocm-hip` (2K/4V multi-row walk); `vulkan-intel-xpu-webgpu` (`coopmat1` GQA M-folding).
- **Hardware Conditions & Expected Gains:**
  - Long-context (`32K–1M`) multi-stream agentic/RAG serving on DSA/QSA/MLA & hybrid models: **−20% to −35% long-context decode/verify step time**, **3.5×+ prefill speedup at 128K**, and **zero −18% LongBench accuracy cliff** on hybrid global-attention layers.
- **Failure Guards:**
  - Mandatory offline $r < 0.3$ gate per layer before enabling Skip-Softmax; static SASS/PTX gate forbidding `ld.global.nc` before `griddepcontrol.wait` (`TensorFold #3652` + `FlashInfer #2780`).

---

### Beyond-SOTA #4: Speculative-Tree & Skewed-MoE Micro-Batch (`M = 2..24`) Deterministic Sub-4-Bit Matrix Engine

- **Cross-Pollinated Lineage:**
  - `TensorRT-Edge-LLM`: `w2a16_moe_cutedsl` `IQ2_XXS` separated payload/scale planes (`471d34d6`) + `M <= 6` W4A16 crossover + `nvfp4_a16_blackwell_moe` CUDA-graph-stable `tn8..tn128` adaptive tiles with PDL (`e649dadc`) + **deterministic top-k FP32 reduction** (`23aa9e4d`).
  - `llama.cpp`: `mmq-few` 16-row 2-stage ring (`#32610`) + **quantize-once broadcast scatter** (`#25441`, **−61% quant time**) + `bsums[16]` zero-point hoisting (`#1684`).
  - `mlx-core`: `qmv_mma` / `qmv_nax` streaming-weight micro-MMA (`#4787`, **2.89×**) + **64-column narrow-expert tile** (`#4853`, **2.3–3.8×**).
  - `TensorFold`: SM-occupancy-triggered `16×128` small-M tiles (`blocks <= 0.5 * num_sms`, `#4951`, **4.1×**) + parallel multi-row router & per-expert-slot dedup (`#5471`, **+8%**).
  - `FlashInfer` / `vLLM`: Per-`block_m` atomic signal pipelining (`Down GEMM -> Combine / AllReduce`, `vllm #62603` **−48% MoE latency**, `TRT-Edge FusedNvfp4GemmAllReducePlugin`).
- **Why No Engine Combines This Today:**
  - Every engine has solved *one* piece of the $M = 2..24$ speculative-MoE bottleneck: `mlx-core` has narrow-64 expert tiles and `qmv_mma` but uses non-graph-fused sorting; `TRT-Edge` has deterministic FP32 MoE reduction and adaptive `tn8..tn128` tiles on `SM110` (`nvfp4_a16`) and resident-grid fusion on `SM120`, but lacks narrow-64 tiles, broadcast quantize-once scatter, and per-tile `Down -> AllReduce` overlap on `TP=2` Spark.
- **Unified Mechanism:**
  1. Fuse parallel multi-row router + active-expert dedup onto the tail of the preceding norm/RoPE kernel; if W4A4/W8A8 is selected (`routed_M > 6`), quantize each token's activation **once** with `bsums[16]`/`UE4M3` before scattering to `topK` expert slots; if `routed_M <= 6`, stay in W4A16/W2A16 (`IQ2_XXS` split payload/scale planes) with zero activation-quant launch.
  2. Dispatch into a **CUDA/Metal/HIP-graph-stable fixed grid** selecting adaptive `(BM, BN)` per expert segment: `BM in {8, 16, 32, 64}` based on `blocks vs 0.5 * num_sms` (using `qmv_mma`/`mmq-few` streaming weight layout at `BM <= 16`) and `BN = 64` whenever $N_{\text{expert}} \equiv 64 \pmod{128}$.
  3. Write FC2 partials to `[T, topK, H]` (signaling per-tile completion for overlapped `TP >= 2` RDMA/RoCE/TB5 `AllReduce`) and reduce in **strictly deterministic `0..topK-1` FP32 order** so speculative `Draft == Verify` greedy acceptance never degrades.
- **Taxonomy Split:**
  - `[Common]`: Quantize-once pre-scatter, `M <= 6` W4A16 crossover, `blocks <= 0.5 * num_sms` narrow-M + `BN=64` narrow-N tile selection, deterministic `topK`-ordered FP32 reduction.
  - `[Platform-Specific]`: `cuda-nvidia` (`tcgen05` TMEM W4A16 on `SM100/110` vs resident-grid `mma.sync` on `SM120/121` + RoCE/NVLS fused AllReduce); `apple-silicon-metal` (`qmv_nax` + `#5471` parallel dedup + `jaccl` dual-TB5 RDMA `8.9 µs`); `amd-rocm-hip` (0-bit-exact `iu8` WMMA `tfq6_moe_wmma_v2`); `vulkan-intel-xpu-webgpu` (device-side MoE binning `#30156` + ESIMD DPAS); `mobile-npu-arm-cpu` (KleidiAI SME SMCU-capped `8da4w` + `O_DIRECT` CLOCK expert cache).
- **Hardware Conditions & Expected Gains:**
  - Sparse MoE models (`Qwen3-30B-A3B`, `Qwen3.8`, `Gemma-4-26B-A4B`, `DeepSeek-V3.2`, `Nemotron-3-Super-120B`) under speculative verification (`M = 8..64`): **1.8×–3.8× MoE layer speedup** in the micro-batch verify regime, **+5–12% higher greedy speculative `AL`** (zero atomic-reduction drift), and **−15% to −25% TP=2/4 multi-node latency**.
- **Failure Guards:**
  - Enforce `token_sha256` bit-identity across `solo == concurrent` and `drafted == undrafted` (`TensorFold` Gate 1–5); verify MoE router boundary flips via KV/recurrent state cosine `> 0.991` (`TRT-Edge` diagnostic rule).

---

### Beyond-SOTA #5: Type-Tagged Virtual Byte-Pool with Modulo-SWA Delta Checkpoints, Dead-Half Elision & Idle-Window `<think>` Compaction

- **Cross-Pollinated Lineage:**
  - `vLLM` & `SGLang`: `ChainAllocator` / `CanonicalKVCaches` unified `LCM` byte pool (`vllm #37853`, `sglang #14792`) + `cuMemMap` post-graph virtual resize (`vllm #56492`) + Mamba$\to$Attention recycle zeroing (`vllm #35219`) + `<think>` host-offload skip (`vllm #43797`) + atomic sidecar co-restore (`sglang #30393`).
  - `TensorRT-Edge-LLM`: `boundedSwaKVPageManager` (`e649dadc`) + 4× KV lease capacity ratio + turn-boundary recurrent snapshot (`bb8a1d18`, **6.4× MLPerf**) + multimodal `block_extras` hash (`blockHash.cpp`) + 64 MiB-budgeted CLOCK PLE slot cache (`471d34d6`).
  - `LiteRT-LM`: Modulo-SWA-only rewind snapshot (`920b8452`) + COW-safe no-`memset` reset (`987620d48a`) + background async `<thought>` strip & re-prefill (`c3724b0d9e`).
  - `TensorFold`: 1-bit parity dead-half recurrent elision (`d3e06e76`, **−22.5% cache IO**).
  - `mlx-core`: Sharded `<= 32` `MTLResidencySet` pools (`#4211`, **28–56× macOS 27 cliff fix**).
- **Why No Engine Combines This Today:**
  - Server engines (`vLLM`/`SGLang`) have unified virtual byte pools and `<think>` offload skipping, but do not run background idle-window `<think>` re-prefill compaction, dead-half recurrent parity elision, or 64 MiB-capped CLOCK PLE slot caching. Edge engines (`TRT-Edge`, `LiteRT-LM`) have bounded SWA pools and turn-boundary snapshots, but separate static pools per state type rather than dynamically trading physical pages via `cuMemMap` / sharded residency sets.
- **Unified Mechanism:**
  1. Manage all global KV pages, `window + max_draft` SWA ring pages, single-live-bank `[HV, V, K]` recurrent states, and CLOCK-evicted PLE embedding slots inside **one virtual-address-stable byte pool** tagged with per-block `DataTypeGeneration` (`FP32_STATE`, `FP8_KV`, `FP16_KV`, `INT4_KV`). Zero physical memory *strictly* on `FP32_STATE -> {FP8_KV, FP16_KV}` transitions (avoiding both `NaN` bit-reinterpretation poison and unnecessary COW zero-page faults).
  2. Suppress L2 host DRAM / disk cache writes while inside `<think>...</think>`. The instant `</think>` closes and final answer generation completes, hold the post-answer state live for immediate streaming follow-up while scheduling a **low-priority background prefill lane** during user read/type idle time to compute and atomically swap in the compact thought-stripped `(KV pages + single-bank recurrent + draft/DSA sidecars)` prefix entry!
- **Taxonomy Split:**
  - `[Common]`: Dtype-transition-gated zeroing, `4x maxInputLen` lease sizing, single-bank parity snapshots, atomic sidecar co-restore, `<think>` offload suppression + idle-window async compaction, multimodal `block_extras` hashing.
  - `[Platform-Specific]`: `cuda-nvidia` (`cuMemAddressReserve`/`cuMemMap` + downstream-higher CUDA stream priority so background `<think>` compaction never starves active decode); `apple-silicon-metal` ($\le 32$ sharded `MTLResidencySet`s + `wired_limit` synchronized teardown); `mobile-npu-arm-cpu` (`CL_QUEUE_PRIORITY_LOW_KHR` compositor-safe background re-prefill + `AHardwareBuffer` `Duplicate()`).
- **Hardware Conditions & Expected Gains:**
  - Multi-turn reasoning + multimodal agentic sessions (`100–1,000+` turns on `Qwen3.8`, `Gemma 4`, `DeepSeek-R1/V3.2`): **3×–6.4× multi-turn throughput**, **−35% to −60% effective KV + recurrent RAM footprint**, **−22.5% prefix-cache I/O**, and **zero `NaN` pool-recycling or macOS 27 residency cliffs**.
- **Failure Guards:**
  - Assert `prefill_executed_tokens` drops on turn $t+1$ ("assert the work, not `cache_hits`", `TRT-Edge` test law); poison recycled free-list blocks with `0xFF` in CI to verify cross-dtype zeroing; verify background compaction aborts in `< 40 ms` (`TensorFold 5429554e` chunk-drain guard) if the user submits turn $t+1$ immediately.

---

## 5. Implemented Skill Mapping (`skills/`)

| Implemented Common Skill (`skills/common/`) | `[Common]` Core Invariants | Paired Platform Skills (`skills/platforms/*`) | Primary Source Runtimes |
| :--- | :--- | :--- | :--- |
| [`adaptive-speculative-decoding`](../../skills/common/adaptive-speculative-decoding/SKILL.md) + [`zero-bubble-async-pipeline-and-sampling`](../../skills/common/zero-bubble-async-pipeline-and-sampling/SKILL.md) | Entropy drafter routing (`EAGLE-3/4` vs 1-pass `DFlash2`/`Domino` + `DDTree`); joint $(B, L_{\text{kv}}, E)$ survival pricing (`spec_decode_advisor.py`); `affine4` + `64K` draft head; asymmetric $O(1)$ rewind; non-final chunk early-exit; closed-loop EMA gating. | `cuda-nvidia`: [`cuda-graphs-pdl-and-virtual-kv`](../../skills/platforms/cuda-nvidia/cuda-graphs-pdl-and-virtual-kv/SKILL.md)<br>`apple-silicon-metal`: [`unified-memory-residency-and-command-encoders`](../../skills/platforms/apple-silicon-metal/unified-memory-residency-and-command-encoders/SKILL.md)<br>`amd-rocm-hip`: [`rdna-cdna-wmma-and-vgpr-discipline`](../../skills/platforms/amd-rocm-hip/rdna-cdna-wmma-and-vgpr-discipline/SKILL.md)<br>`vulkan-intel-xpu-webgpu`: [`intel-xe2-sycl-and-webgpu-streaming`](../../skills/platforms/vulkan-intel-xpu-webgpu/intel-xe2-sycl-and-webgpu-streaming/SKILL.md)<br>`mobile-npu-arm-cpu`: [`heterogeneous-npu-disaggregation-and-zero-copy`](../../skills/platforms/mobile-npu-arm-cpu/heterogeneous-npu-disaggregation-and-zero-copy/SKILL.md) | `TRT-Edge`, `TensorFold`, `vLLM`, `SGLang`, `LiteRT-LM`, `llama.cpp`, `MLX`, `uzu`, `Basalt` |
| [`hybrid-recurrent-and-sparse-attention`](../../skills/common/hybrid-recurrent-and-sparse-attention/SKILL.md) + [`attention-kernel-scheduling-and-split-kv`](../../skills/common/attention-kernel-scheduling-and-split-kv/SKILL.md) | `[Pool, HV, V, K]` transpose; 6-mul Neumann $(I+A)^{-1}$ + associative reorder; zero-clone ancestor-masked tree verify + `rs_replay` ring; `fill(0)` NaN-safe reset; `L==1` MLA absorption + zero-V-load reverse-K MLA; offline $r < 0.3$ Skip-Softmax gate; `1xTF32->3xTF32` / LSA / `RadixTopK` sparse indexers. | `cuda-nvidia`: [`blackwell-sm100-vs-sm120-kernels`](../../skills/platforms/cuda-nvidia/blackwell-sm100-vs-sm120-kernels/SKILL.md)<br>`apple-silicon-metal`: [`metal-simdgroup-nax-and-quant-kernels`](../../skills/platforms/apple-silicon-metal/metal-simdgroup-nax-and-quant-kernels/SKILL.md)<br>`amd-rocm-hip`: [`rdna-cdna-wmma-and-vgpr-discipline`](../../skills/platforms/amd-rocm-hip/rdna-cdna-wmma-and-vgpr-discipline/SKILL.md)<br>`vulkan-intel-xpu-webgpu`: [`vulkan-coopmat-command-batching-and-tp`](../../skills/platforms/vulkan-intel-xpu-webgpu/vulkan-coopmat-command-batching-and-tp/SKILL.md) | `TRT-Edge`, `llama.cpp`, `SGLang`, `FlashInfer`, `mlx-core`, `mlx-lm`, `TensorFold`, `Strata`, `Magnitude` |
| [`m-regime-matmul-and-quant-ladders`](../../skills/common/m-regime-matmul-and-quant-ladders/SKILL.md) + [`moe-routing-and-out-of-core-streaming`](../../skills/common/moe-routing-and-out-of-core-streaming/SKILL.md) | 4-tier `calibrate:` $M$-routing (`matmul_regime_advisor.py`); `W4A4` small-$M$ decode ban (`M >= 1,024`); `bsums[16]` zero-point hoist; quantize-once MoE scatter; `BN=64` & `N72/N80` single-wave expert tiles; deterministic `topK` FP32 sum; `<3%` FP16 outlier escapes. | `cuda-nvidia`: [`blackwell-sm100-vs-sm120-kernels`](../../skills/platforms/cuda-nvidia/blackwell-sm100-vs-sm120-kernels/SKILL.md)<br>`apple-silicon-metal`: [`metal-simdgroup-nax-and-quant-kernels`](../../skills/platforms/apple-silicon-metal/metal-simdgroup-nax-and-quant-kernels/SKILL.md)<br>`amd-rocm-hip`: [`rdna-cdna-wmma-and-vgpr-discipline`](../../skills/platforms/amd-rocm-hip/rdna-cdna-wmma-and-vgpr-discipline/SKILL.md)<br>`mobile-npu-arm-cpu`: [`arm-kleidiai-sme-sve-and-big-little-scheduling`](../../skills/platforms/mobile-npu-arm-cpu/arm-kleidiai-sme-sve-and-big-little-scheduling/SKILL.md) | `TRT-Edge`, `llama.cpp`, `mlx-core`, `TensorFold`, `FlashInfer`, `ExecuTorch`, `LiteRT-LM`, `Basalt` |
| [`memory-arbitration-elastic-kv-and-expert-tiering`](../../skills/common/memory-arbitration-elastic-kv-and-expert-tiering/SKILL.md) + [`radix-kv-prefix-and-swa-caching`](../../skills/common/radix-kv-prefix-and-swa-caching/SKILL.md) + [`liveness-safe-graph-fusion-and-arenas`](../../skills/common/liveness-safe-graph-fusion-and-arenas/SKILL.md) | Marginal `s/B` shadow-priced memory arbitration (`memory_arbiter_advisor.py`); side-by-side `PooledKv` VMM cells; `<think>` 3-phase compaction; multimodal `mRoPE`-preserving pruning; `1.02x`-RSS stream-repack-evict. | `cuda-nvidia`: [`cuda-graphs-pdl-and-virtual-kv`](../../skills/platforms/cuda-nvidia/cuda-graphs-pdl-and-virtual-kv/SKILL.md)<br>`apple-silicon-metal`: [`unified-memory-residency-and-command-encoders`](../../skills/platforms/apple-silicon-metal/unified-memory-residency-and-command-encoders/SKILL.md)<br>`host-os-storage-io`: [`tiered-nvme-uma-and-os-vm-streaming`](../../skills/platforms/host-os-storage-io/tiered-nvme-uma-and-os-vm-streaming/SKILL.md) | `vLLM`, `SGLang`, `TRT-Edge`, `LiteRT-LM`, `TensorFold`, `mlx-core`, `llama.cpp`, `Strata` |
| [`five-gate-verification-and-negative-results`](../../skills/common/five-gate-verification-and-negative-results/SKILL.md) + [`determinism-batch-invariance-and-autotuning`](../../skills/common/determinism-batch-invariance-and-autotuning/SKILL.md) | 4-layer teacher-forced **cosine AND norm-ratio** dual gate (`dual_accuracy_gate.py`); MoE router-flip check; `0xFF` poison pool test; associative int32 Split-K invariance; `ROTATION_LAYERS >= 4` cold-LLC served `ABBA` receipts (`G1–G11`). | `cuda-nvidia`: `audit_ptx_pdl_and_spills.py` SASS `ACQBULK` check + `nsys` interval union<br>`apple-silicon-metal`: offline `xcrun metal` M1/M2 threadgroup ceiling check<br>`amd-rocm-hip`: HSACO `scratch_byte_size == 0` gate | `TRT-Edge`, `TensorFold`, `llama.cpp`, `LiteRT-LM`, `Basalt` |
