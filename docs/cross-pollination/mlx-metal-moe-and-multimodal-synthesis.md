# Apple Silicon, Metal 3/4 (`NAX`), MLX, UMA MoE & Multimodal Synthesis (`B46–B59`)

**Scope**: 14-runtime adversarial source synthesis across `ml-explore/mlx` (`c22548bf9`), `ml-explore/mlx-lm` (`3c5fda5c25`), `Neywa-Labs/mlx-vlm` (`b62c1b58fc`), `ggml-org/llama.cpp` (`4f70dda5`), `trymirai/uzu` (`c359fa0`), `ashhart/TensorFold` (`daa4094`), `magnitudedev/magnitude` (`d21dd16`), `Niko1221/Strata` (`a370af7`), `vllm-project/vllm-metal` (`7c93bc0`), `pytorch/executorch` (`9dc0cc9`), `google-ai-edge/LiteRT-LM` (`71edb0ef`), and `sgl-project/sglang` (`49ae377`).

Companion artifacts:
- Forensics & 41-Mechanism Ranking: [`../forensics/mlx-and-metal-fastpath-and-effectiveness.md`](../forensics/mlx-and-metal-fastpath-and-effectiveness.md)
- Visual Decision Router: [`../diagrams/apple-silicon-mlx-metal-router.mmd`](../diagrams/apple-silicon-mlx-metal-router.mmd)
- Platform Skills & Advisor: [`metal-simdgroup-nax-and-quant-kernels`](../../skills/platforms/apple-silicon-metal/metal-simdgroup-nax-and-quant-kernels/SKILL.md) ([`apple_metal_mlx_and_uma_advisor.py`](../../skills/platforms/apple-silicon-metal/metal-simdgroup-nax-and-quant-kernels/scripts/apple_metal_mlx_and_uma_advisor.py)) · [`unified-memory-residency-and-command-encoders`](../../skills/platforms/apple-silicon-metal/unified-memory-residency-and-command-encoders/SKILL.md) · [`tiered-nvme-uma-and-os-vm-streaming`](../../skills/platforms/host-os-storage-io/tiered-nvme-uma-and-os-vm-streaming/SKILL.md)

---

## 1. Cross-Engine Reconciliation Ledger (`C1–C11`: Source Truth vs Common Folklore)

| # | Claim Under Audit | Verified Source Ground Truth | Exact Citation |
|---|---|---|---|
| **C1** | "`qmv_mma` / `qmv_nax` row cap is `<= 8` (`M1/M2`), `<= 16` (`M3/M4`), `<= 32` (`M5`)" | **False** — `use_qmv_mma` caps at **`M <= 16` across ALL generations (`g13..g18`)** (`8` and `32` are `sdpa_vector` GQA row caps!). Minimum rows `min_rows = 3` (`g13/g14` non-Ultra affine), `4` (Ultra, `g15+` affine, NAX 4-bit affine), `6` (FP quant or non-4-bit NAX affine), `K % 128 == 0`, 16B weight align, plus `2^20 / 2^21 / 2^22` & Ultra `N,K >= 4096` gates. | `mlx/backend/metal/quantized.cpp:640–745, 2467`; `sdpa_vector.h:35` |
| **C2** | "`MLX` lacks `INT8` NAX matrix multiply on M5" | **False for `M >= 32` GEMM; True for SDPA `P*V` & `8x16x16` narrow tiles** — `MLX` ships `use_qmm_int_nax` (`quantized.cpp:1130–1154`) via public Metal Performance Primitives `matmul2d` (`int8 -> int32`, `gs >= 64`, `K,N % 64 == 0`, `M >= 32`, `2 * tiles >= 3 * cores`). What `uzu` adds via `.ll` AIR (`intrinsics/nax.rs:49–126`) is `igemm` with `_fp` fused `I32->F32` epilogue, M6 (`Apple11`/`g18`) `8x16x16` `2×`-issue narrow tiles, and unsigned `UINT8` `P*V` attention. | `mlx quantized.cpp:1130–1154`; `uzu intrinsics/nax.rs:49–126` |
| **C3** | "`BypassL1L2 = 3` is an M5-only (`Apple10`) feature" | **False** — `uzu` gates `device_load<BypassL1L2>` on **`__METAL_MACOS__ && __HAVE_BFLOAT__` (`Apple9` / `M3` / `g15+`)**, falling back to `__builtin_nontemporal_load` on `M1/M2`. It bypasses GPU L1+L2 while **still hitting SLC**, and requires **`>= 64 B` contiguous sector consumption** (`<64 B` strided loads suffer `2–4×` sector amplification on M5 Max) and **`>= 320 KiB`** in-flight bytes (`moe_common.h:259`). | `uzu shaders/common/cache_control.h:7–25`; `moe_common.h:259` |
| **C4** | "NAX `fgemm` is lossless for FP16/BF16 attention `P*V`" | **False** — Apple's NAX `fgemm16x16x16` truncates FP32 inputs to **10-bit mantissa TF32 round-toward-zero**, introducing a **one-sided negative bias up to $2^{-10}$ per element** on non-negative softmax probabilities $P \ge 0$. `uzu` eliminates this by folding $\log_2(v_{\text{scale}})$ into base-2 scores and quantizing $P$ to `0..255` `uint8_t` (`rint(exp2(v - (max - log2 255)))`) for exact integer `igemm` $PV$. | `uzu nax.h:8`; `matrix_mxu.h:55–92, 348–594`; `TensorFold docs/kernel-contract.md:349–356` |
| **C5** | "`llama.cpp #33533` got `75×` from its `512 B` `F8_E4M3` LUT" | **Split Mechanism** — The **75.6×** PP (`4.5 -> ~340 tok/s`) and **8.3×** TG (`~3 -> ~25 tok/s`) in `#33533` (`0826430`) came from **eliminating CPU fallback** (`290 -> 2` Metal graph splits on mixed-quant `Qwen3.8-27B-NVFP4` on M5 Ultra). The isolated `512 B` (`half[256]`) threadgroup `F8_E4M3` LUT commit (`8fe6fb6`) delivers **+30.8%** on M2 Ultra legacy MM (`13.65 -> 17.85 TFLOP/s`) and **+5.2%** on M5 Max tensor MM (`35.09 -> 36.90 TFLOP/s`). | `llama.cpp` PR `#33533` (`0826430`, `8fe6fb6`); `mul_mm_tensor.metal:83–126` |
| **C6** | "`mlx-core #4853` narrow-64 MoE `2.3–3.8×` was a Metal win" | **False** — `#4853` (`gather_qmm.cu`) was **CUDA**. On Metal, `MLX` sorted NAX `gather_qmm_rhs_nax_32_64_64` (`#4023`, `#4572`) yields **1.17–1.46×**, while `mlx-lm` suffers a `[64, 4E)` dead zone where it sorts tokens (`R >= 64`) while `mlx-core` stays on vector `gather_qmv` (`R // E < 4`). | `mlx quantized.cpp:2723–2729`; `mlx-lm switch_layers.py:203, 243` |
| **C7** | "`MLX` evenly hashes buffers across 32 `MTLResidencySet`s (`5%` RAM each)" | **Refined** — `MLX` uses **capped first-fit** across at most `kMaxSets = 32` sets (`resident.h:83`), sizing each set's target to `max(64 MiB, 5% of recommendedMaxWorkingSetSize)` (`resident.cpp:20–43`) and skipping caller-owned/no-copy `mmap` buffers (`allocator.cpp:233–258`, `#4883`). | `mlx resident.cpp:20–43, 115–145`; `allocator.cpp:233–258` |
| **C8** | "Idle residency renewal across macOS runtimes" | **Verified Across 4 Engines** — `Magnitude` runs a **`100 ms` background `MTLResidencySet` worker** (`d21dd16`, `device.rs:180–210, 344–373`, fixing Issue `#318` where `78.9%` of decode time paused display-on on M5 Max 128 GiB). `llama.cpp` runs a default-on **`5 ms` `requestResidency` heartbeat** for `3 min` + **1-byte dummy blit** on set teardown (`ggml-metal-device.m:983–1031`). `TensorFold` runs a default-on idle GPU keepalive (**15×** post-idle TTFT `1.95–2.61s -> 0.13–0.15s` on M3 Ultra). `MLX` ships a refresh thread (`resident.cpp:52`) **disabled by default (`0`)**! | `Magnitude d21dd16`; `llama.cpp ggml-metal-device.m:983–1031`; `TensorFold CHANGELOG:5893`; `mlx resident.cpp:52` |
| **C9** | "`macOS` lacks `O_DIRECT` so out-of-core MoE uses `mmap` or `MTLIO` with a `256 KiB * 11/5` NVMe ramp" | **Three Fixes** — (1) Never `mmap` cold experts (`QD=1` 16 KiB faults = `~21×` slower) and avoid `MTLIOCommandQueue` on small random reads (`2–5×` slower, `uzu utils/file.rs:68`). (2) Use a `pread` pool with `fcntl(fd, F_NOCACHE, 1)` + `F_RDAHEAD = 0` (`QD >= 8`, `~1 MiB` reads): **`llama.cpp #34226` (`4f70dda5`) gets `5.07×` M2 Pro & `7.43×` M4 Max decode (`5.25–12.50×` PP)**; **`Strata` gets `2.37×` decode / `3.5×` PP**; **`TensorFold` gets `+84.8%` M6 FSR & `+38.7%` M5 Max batched SSD PLE (`#1462`)**. (3) `uzu`'s `256 * 11/5` ramp (`stream.rs:207–246`) grows **n-gram prefill token chunks** (`256, 563, 1239...` tokens), not byte spans! | `llama.cpp #34226` (`4f70dda5`); `Strata`; `TensorFold #3667, #1462`; `uzu utils/file.rs:48,68`, `stream.rs:207–246` |
| **C10** | "`LiteRT-LM` `LDAXR/WFE` gives `+15–25%` on Mac Studio" | **Scope Guard** — The **15–25% decode loss avoided** (`39889f6f`, `top_k_metal_sampler.mm:375–422`) was measured on **iPhone 15 Pro (`A17 Pro`)**, where kernel-blocking wait let XNU migrate the caller thread to an E-core (`+150–400 µs`). Still sound on macOS ARM64 (`WFE` + `__sev()` in `addCompletedHandler`), though smaller relative to desktop P-core wakeups. | `LiteRT-LM 39889f6f` (`top_k_metal_sampler.mm:375–422`) |
| **C11** | "Offload ViT / dense MLP to Apple Neural Engine (ANE)" | **Bimodal Form-Factor & Sequence-Length Law** — On **phones (`A18 Pro`)**, CoreML ANE wins ViT by **`~8×`** (`61.8 vs 487.8 ms`). On **Max/Ultra Macs**, ANE loses at short $L$ (handoff overhead) and large $L$ (`32 MB` ANE SRAM $O(L^2)$ spill; `M1 Ultra` MLP column-split = `-0.01%` decode, `-75%` TTFT @ 5.6K, FP16 token flips), winning only inside a narrow `[75, 1205)` window or as **concurrent ANE ViT + GPU decode** (`0.04` vs `3.36` decode tokens lost), subject to `ane_weight_fp16 + model_bytes <= 0.70 * RAM`. | `uzu` A18 Pro vs M5 Max ViT receipts; `TensorFold` M1 Ultra ANE receipts |

---

## 2. Apple GPU Microarchitecture & $M$-Regime Dispatch (`g13..g18`, `B46–B49`)

### 2.1 Four-Stage Quantized Linear Ladder on Metal

For weight matrix $W \in \mathbb{Q}^{N \times K}$ and $M$ active tokens:

1. **Stage I (`M = 1..2`, or `M < min_rows`)**: Streamed vector `qmv` / `qmv_quad` / `qmv_wide` (`8` SIMD lanes per row × `4` rows per simdgroup, `NR0=2` on `g13/g14` static registers vs `NR0=4` on `g15+` Dynamic Caching).
2. **Stage II (`min_rows <= M <= 16`, non-batched, `K % 128 == 0`, 16B aligned)**: `qmv_mma` (`g13–g16`, `8x8` `simdgroup_matrix`) or `qmv_nax` (`g17+`, `16x16` `NAX`), streaming quantized weights once per tile instead of `M` separate vector passes:
   $$\text{Speedup}_{\text{qmv\_mma}}(M) \approx \frac{M}{1 + \eta_{\text{tile}}(M)} \quad \Longrightarrow \quad \mathbf{2.89\times}\text{ at }M=8\text{ on M2 Pro, }\mathbf{2.00\text{–}2.10\times}\text{ FP4 at }M=16\text{ on M5 Max.}$$
3. **Stage III (`16 < M < 32` on `g17+` when `tiles < 3 * G_cores` and `K >= 1024`)**: `splitk_nax` (`split_k = 2..16`), trading atomic/reduce epilogue bandwidth to fill idle NAX cores (**1.25–1.8×**).
4. **Stage IV (`M >= batch_limit(gen, tier, max(K, N))` or `M >= 32` NAX)**:
   - Public MPP INT8 `qmm_int_nax` (`affine 4/6/8b`, `gs >= 64`, `K,N % 64 == 0`, `M >= 32`, `2 * tiles >= 3 * G_cores`: **1.3–1.9×** over FP16 dequant+MMA),
   - Build-time `.ll` AIR `llvm.agx3.igemm16x16x16` + `_fp` fused `I32 -> F32` epilogue (`uzu`) and M6 (`Apple11`/`g18`) narrow `8x16x16` / `16x8x16` (`2×` issue rate for `M = 8..16`),
   - Or native FP4/FP8 `qmm_nax` (**8.25–11.09×** NVFP4/MXFP4 `gather_qmm`).

### 2.2 `BypassL1L2 = 3` Cache-Streaming Law (`Apple9` / `M3+`, `B48`)

On `Apple9+` (`g15..g18`), `device_load<BypassL1L2>` keeps reusable activations/KV in GPU L1/L2 while streaming cold weights directly from **SLC / DRAM** — **if and only if**:
1. Each simdgroup consumes **full `>= 64 B` contiguous cache sectors** (strided `< 64 B` loads suffer **2–4× sector amplification** because bypassed lines cannot coalesce across lanes in L1), and
2. Total streamed weight bytes per dispatch exceed **`320 KiB`** (`uzu moe_common.h:259`), so L1/L2 preservation outweighs losing intra-threadgroup L1 reuse.

---

## 3. MoE Routing & Out-of-Core Streaming on Apple UMA (`B50`, `B57`, `B59`)

### 3.1 Eliminating the `[64, 4E)` Sort-Without-Grouped-GEMM Dead Zone

Let $R = B \cdot L \cdot k$ be total routed `(token, expert)` pairs across $E$ experts:
- **Decode / Small-Batch (`B <= 32`, `R < 4E`)**: Do **not** run `argsort` + unsort when the backend will still execute `M = 1` vector `gather_qmv`! Either:
  - Dispatch a **single-launch persistent `MoeMega` kernel** (`uzu moe/mod.rs:110–178` on `Apple9+` for `B <= 32`), fusing router top-$k$, shared-activation broadcast, `gate+up` SwiGLU, `down_proj`, and weighted reduction with grid-barrier `yield_simdgroup(1)` waits (collapsing `6–9` launches/layer to `1`), or
  - Gate token sorting strictly on the **exact grouped-GEMM entry predicate** $R \ge \max(64,\, 4E)$ (or lower `gather_qmm_rhs` entry to mean bucket density $R / E_{\text{active}} \ge 2$ using `BM=16/32, BN=64` tiles).
- **Prefill (`R >= 4E`)**: Sort once, pack non-empty expert offsets on GPU, and run `gather_qmm_rhs_nax_32_64_64` (**1.17–1.46×**).

### 3.2 Why CPU Expert Offload Fails on UMA (`<= 1.0×`) & The `F_NOCACHE` `pread` Law

On discrete PCIe systems, GPU HBM ($\text{BW}_{\text{VRAM}}$) and host DDR5 ($\text{BW}_{\text{RAM}}$) are independent buses, so running cold experts on CPU adds parallel bandwidth. On **Apple UMA**, CPU cores, GPU cores, ANE, and NVMe DMA share **one physical LPDDR fabric** $\text{BW}_U$:

$$T_{\text{UMA-hybrid}} \ge \frac{B_{\text{GPU-hot}} + B_{\text{CPU-cold}}}{\eta \cdot \text{BW}_U} + T_{\text{sync}} \ge T_{\text{GPU-only}} \quad (\text{measured }\mathbf{0.99\times}\text{ on M4 Pro}).$$

When total model + KV exceeds wired RAM budget $W_{\text{wired}}$, the optimal out-of-core MoE/PLE architecture is:
1. **Never `mmap` cold experts** (`QD=1` synchronous `16 KiB` page faults = `~0.40 tok/s`, **21× slower** than `QD >= 8` `pread` `~8.37 tok/s` at hit rate $h = 0.60$, and risks XNU compressor/swap death spirals).
2. **Never use `MTLIOCommandQueue` for small random expert/row reads** (`2–5×` slower than `pread` thread pools due to per-command submission overhead, `uzu utils/file.rs:68`).
3. **Open weights with `fcntl(fd, F_NOCACHE, 1)` + `fcntl(fd, F_RDAHEAD, 0)`** (`~1 MiB` expert chunks, `8–16` `pread` worker threads) and stream misses into a **fixed ring of pre-wired `MTLBuffer` staging slots** managed by CLOCK / `ClassLRU` (`llama.cpp #34226` `4f70dda5` **5.07× M2 Pro / 7.43× M4 Max decode**; `Strata` **2.37× decode / 3.5× prefill**; `TensorFold #3667` **+84.8% M6 FSR** & `#1462` **+38.7% M5 Max batched Darwin SSD PLE**).
4. **Decode Throughput & Hit-Rate Knee**:
   $$T_{\text{step}}(h) = \frac{B_{\text{dense}} + h \cdot B_{\text{routed}}}{\text{BW}_U} + \max\!\left(0,\; \frac{(1 - h) B_{\text{routed}}}{\text{BW}_{\text{NVMe,QD8}}} - T_{\text{lookahead}}\right), \qquad h_{90} = 1 - \frac{0.10 \cdot T_{\text{RAM-resident}} \cdot \text{BW}_{\text{NVMe,QD8}}}{B_{\text{routed}}} \approx 0.93\text{–}0.95.$$
5. **`uzu` Geometric `256 × 11/5` Token-Chunk Ramp (`stream.rs:207–246`)**: When overlapping CPU/SSD n-gram or PLE lookups (`t_io ≈ 55 µs/tok` at QD-64) with GPU prefill (`t_gpu ≈ 125 µs/tok`), chunk $n+1$ completes during chunk $n$'s GPU compute when $N_{n+1} \le (t_{\text{gpu}} / t_{\text{io}}) N_n \approx 2.27 N_n \implies \mathbf{256 \times (11/5)^n\text{ tokens}}$ (`256, 563, 1239, 2725...` tokens).

---

## 4. Attention, Quantized KV & NAX 10-Bit TF32 Truncation Bias (`B51`, `B54`)

1. **Fuse Quantized-KV SDPA (Never Materialize `[B, H_q, qL, kL]`)**:
   - Replace `mlx-lm`'s 3-launch unfused quantized-KV path with a single online-softmax FlashDecode (`sdpa_vector_2pass` / `sdpa_split`) kernel dequantizing tiles in registers/threadgroup memory.
   - Note that pure software `FP8 E4M3` bit-manipulation KV on Metal (`Strata #6983`) trades **-10% to -12% decode speed** on M5 Max (`-7.1% to -11.2%` on M1 Pro) for `2×` KV capacity, whereas hardware-assisted `512 B` threadgroup `half[256]` LUTs (`llama.cpp 8fe6fb6`) recover **+30.8%** on M2 Ultra and **+5.2%** on M5 Max.
2. **Fix NAX `fgemm` 10-Bit TF32 Bias on $P \cdot V$ via `log2(v_scale)` Integer `igemm` (`uzu`)**:
   - Because NAX `fgemm16x16x16` truncates FP32 mantissas to 10 bits round-toward-zero, accumulating $P \cdot V$ in `fgemm` systematically underestimates probability mass ($\mathbb{E}[\Delta P_i] \approx -2^{-11} P_i$).
   - **Solution**: Apply randomized Walsh-Hadamard rotation (`RHT`) to $Q, K$ (`INT8`), fold $\log_2(v_{\text{scale}})$ into the base-2 softmax exponent, quantize $P$ on the fly to unsigned `uint8_t` `[0..255]` (`rint(exp2(score_log2 - (m_new - log2(255))))`) with lazy rescale threshold `8.0` $\log_2$ units (**-90% rescales**), and execute $P \cdot V$ on exact integer NAX `igemm` (`uint8 × int8 -> int32`).
3. **Packed Varlen Ragged Batching + Paged KV (`vLLM Metal 7c93bc0`)**:
   - For multi-request serving with skewed prompt/KV lengths, replace dense left-padded `[B, S_max, ...]` tensors with packed `cu_seqlens` varlen tokens + block-table paged KV (**3.02×** faster batch completion `10.99 s -> 3.64 s` on 8 ragged requests).

---

## 5. Sharded Residency, Idle Keep-Alive, Multimodal ANE Law & TB5 `jaccl` (`B52–B53`, `B55–B56`, `B58`)

1. **Sharded `MTLResidencySet` + Mandatory Default-On Idle Keep-Alive**:
   - Place dynamic `MTLHeap` / `MTLBuffer` allocations via capped first-fit into **`<= 32` `MTLResidencySet`s** (`target = max(64 MiB, 0.05 * recommendedMaxWorkingSetSize)`), **strictly excluding `mmap`/no-copy buffers** (`mlx #4883`) and refusing single allocations above wired budget (`mlx #4211`, **56.3×** recovery).
   - When `model_bytes > 0.50 * RAM`, enable an **automatic background residency keep-alive** during inter-turn idle windows (`Magnitude d21dd16` `100 ms` `requestResidency` worker; `llama.cpp` `5 ms` tick for `180 s` + 1-byte dummy blit on set release; `TensorFold` idle tick = **15×** post-idle TTFT recovery).
2. **Multimodal Vision / Audio / PLE Placement Law**:
   - **Phone (`A17 Pro` / `A18 Pro`)**: Route static-bucketed ViT/Conformer encoders to **CoreML ANE** (**~8×** faster than phone GPU, `61.8 vs 487.8 ms`) and use `LDAXR/WFE` + `__sev()` completion waits (**+15–25%** decode by preventing E-core thread migration).
   - **Desktop Mac (`M1–M5 Max/Ultra`)**: Keep single-stream ViT/Audio on **Metal GPU** (`patchify-as-linear` + `sdpa_split`/`sdpa_nax` + `VisionFeatureCache` **6.1×** / `-41%` vision / **10.4×** audio reuse) unless `L_patches in [75, 1205)` **or** pipelining Turn $t+1$ ANE ViT concurrently with Turn $t$ GPU decode (`0.04` vs `3.36` tokens lost), gated on `ane_fp16_weights + metal_working_set <= 0.70 * RAM`. Never column-split dense LLM MLPs across ANE+GPU (`-75%` TTFT @ 5.6K + FP16 token flips).
   - **Large PLE / N-Gram Tables (`Gemma 4`, `DeepSeek Engram`)**: Deduplicate unique token IDs per step and stream rows via batched `F_NOCACHE` `pread` (`TensorFold #1462` **+38.7% decode, 3.2× cold TTFT**) or geometric `256 × 11/5` token chunks (`uzu`), rather than wiring 5–30 GB of cold embedding rows in Metal RAM.
3. **Thunderbolt 5 `jaccl` RDMA TP vs Reverse-Rank PP Crossover (`B56`)**:
   - Reverse-Rank PP (`mlx-lm pipeline.py`) adds memory capacity and `1.8×` chunked-prefill TTFT at 64K, but yields `~1.0×` single-stream decode (`1` active rank at a time).
   - Tensor Parallelism (`TP = N`) over TB5 `ibverbs` UC QPs speeds up single-stream decode (`15.74 -> 24.99 -> 36.73 tok/s` from 2-PP -> 2-TP -> 4-TP on 816B-A42B) **iff** per-allreduce latency $\alpha$ (`8.9 µs` 2-node direct, `~15–22 µs` 4-node ring with `USER_INTERACTIVE` QoS) satisfies:
     $$\alpha < \alpha^* = \frac{(1 - 1/N)\, B_{\text{active}}}{\text{BW}_U \cdot N_{\text{allreduce}}} - \frac{M \cdot d_{\text{model}} \cdot b_a}{\text{BW}_{\text{TB5}}}.$$
   - For a `400 GB` dense model ($B_{\text{active}} = 400\text{ GB}$, $N_{\text{allreduce}} = 160$), $\alpha^* \approx \mathbf{547\ \mu\text{s}}$ (TP wins easily even over TCP). For a `20 GB`-active MoE ($B_{\text{active}} = 20\text{ GB}$, $N_{\text{allreduce}} = 120$ on `4× M3 Ultra` at `819 GB/s`), **$\alpha^* \approx \mathbf{25\ \mu\text{s}}$** — TCP (`~250 µs`) regresses catastrophically, making `8.9 µs` TB5 RDMA + `QOS_CLASS_USER_INTERACTIVE` mandatory!
