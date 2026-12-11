# Basalt (`jesdga95/basalt` & `aesoteric-labs/basalt`): Forensic Commit, Kernel, Attention, KV & MoE Synthesis + 10-Runtime Cross-Pollination

## 1. Executive Summary & Forensic Lineage

**Basalt** (`jesdga95/basalt`, 6,060 commits, 2,358 source/test/doc files at tip of `main`; plus enterprise multi-tenant/Hopper-B200 fork `aesoteric-labs/basalt`, 5,870 commits) is an opinionated, local-first Blackwell (`sm_120` discrete / `sm_121` integrated Arm64) C++/CUDA inference runtime engineered to serve **70B–1T+ sparse Mixture-of-Experts (MoE) and hybrid linear/sparse-attention models at 262K–1M+ context** on single or dual consumer GPUs (e.g., 32 GB RTX 5090, RTX PRO 6000, 128 GB DGX Spark GB10, Windows-on-Arm N1X) with system-RAM and NVMe SSD spill.

### Forensic Genealogy (`THIRD_PARTY_LICENSES`, `CONTRIBUTING.md`, Git History)
Basalt is not a clean-room monolith; its speed comes from synthesizing and hardening seven distinct lineages under ruthless bitwise-parity and SASS-audit invariants:
1. **`Niko1221/Strata` (MIT)**: Direct ancestor of Basalt's `.basalt` container format, `serve` daemon (`strata_cache_scope` still survives in `aesoteric-labs/basalt`), and multi-tier expert/KV runtime.
2. **`mw00/project-maya` v1.1.17 (`cache_rows.cuh`)**: Reference-exact DeepSeek-V4.1 3-format MLA/DSA row packers (`E4M3+UE8M0`, `E2M1+E4M3`, `E2M1+UE8M0`) achieving **920 B/token** (0.97 GiB at 1M tokens).
3. **`Wallawalla47/Infernix` & `Neroued/ninfer`**: Early FP8/INT8 native MMVQ and low-latency MoE dispatch lineage, subsequently rewritten around TMA/`cp.async.bulk` grouped tiles (`nvfp4_grouped_mma.cuh`) and mapped-memory GPU doorbells (`dec_moe.cuh`).
4. **`ggml-org/llama.cpp`**: CPU AVX-512/NEON quantized dot products (`ggml-quants`), batched `mmq` prefill tiles (`moe_mmq.hpp`), DeepSeek `DSpark` stage topology (`dspark.cpp`), and GBNF/JSON-schema grammar state machines.
5. **`turboderp/ExLlamaV3` (`bd1f5191`) & `beamivalice/sushi` (`1334bb2d`)**: Hadamard-128 tail-biting trellis quantization (`mul1`) extended with **STQ `PAIR1`** (21 even bitrates `n = 24..64`, **1.50–4.00 bpw per-expert mixed bitrates**).
6. **`ingine-batch` (Apache-2.0)**: Confidence-scaled multi-slot speculative batch shares (`batch_plan.hpp::batch_confident_shares`) and contiguous-byte FP16/INT8 grouped MoE tile layouts (`nvfp4_grouped_mma.cuh`).
7. **`Sylvan820/sglang-dmtp` (`arXiv:2611.37561`, commit `12932954` / PR #1700)**: Hybrid **DMTP** speculative decoding combining MTP token $T_1$ with a 5-layer hyper-connection DFlash 2 block `[A, T1, MASK*6]` in a single fire-and-forget CUDA graph.

### Headline Quantitative Benchmarks (RTX 5090 32 GB unless noted, v0.7.2–0.7.3)
| Model (`arch`) | Total / Active Params | Attention + Recurrence Mix | KV Bytes / Token @ Precision | 1M Context Throughput (RTX 5090 32 GB) | Default Speculative Drafter |
|---|---|---|---|---|---|
| **Qwen4-35B-A3B** (`qwen4exp`) | 35B / 3B (256E top-8 + 1 shared) | 30 GDN + 10 QSA + 4-stream `GR` (Gated Residual, not Sinkhorn `mHC`) | **7.0 KB/tok** (`nvfp4` w/ FWHT-256) vs 11.8 KB (`int8`) | **291 tok/s decode**, **19.4K tok/s prefill** @ 1M (all 256E in VRAM!) | `DFlash 2` / `DMTP` (1 GPU), `MTP` (multi-GPU), `--spec 8` |
| **DeepSeek-V4.1-Flash** (`deepseek41`) | ~685B-class / 384E top-6 + 1 shared | 40 Sparse MLA + DSA Indexer + `mHC` + PLE | **920 B/tok** (3-format FP8/FP4 exact, **0.97 GiB @ 1M**) | 1M ctx in <1 GiB KV; layers 21..39 skipped past 2,668-tok horizon | `DSpark` (3-stage MXFP4 block-5), `--spec 6` |
| **ERNIE-5.5-Flash** (`ernie55`) | 512E top-10 + 1 shared | 37 HCA (128:1 compressed) + 6 MLA-DSA | **4.5 KB/tok** total across all 43 layers | Full 1M ctx in ~4.3 GiB KV | `DSpark`, `--spec 8` |
| **Hy4-flash** (`hy4flash`) | 512E top-16 + 1 shared + Engram | 12 Sparse MLA (pool-4) + 30 SWA-512 | **8.6 KB/tok** (`fp8`, 8.4 GiB @ 1M vs 14.3 GiB BF16) | 1M ctx w/ 56 MB L2 idle-SM weight prefetch | `DFly2` (Q8/Q4 block drafter), `--spec 6` |
| **Inkling 2 Mini** (`inkling2`) | 24 physical layers $\to$ **48 visits/tok** (128E top-8) | 8 full-attn visits + 40 SWA-1024 visits (no RoPE) | **10 KB/tok** (`nvfp4` w/ FWHT-128) + **84.5 MiB** fixed SWA rings | **~9.8 GiB KV @ 1M**; borrows prefill staging for "Prompt Loan" experts | `DSpark`, `--spec 8` |
| **GLM-5.3-Flash** (`glm5next`) | 288E top-8 + 1 shared (78 GiB RAM experts) | 45 blocks: KDA linear + Sparse MLA + 20-step Sinkhorn `mHC` | Compact MLA latents + pooled-4 indexer + KDA state | `35.5–40.7 tok/s` plain vs `31.7–35.6 tok/s` w/ `--spec 2` (RAM MoE bound) | `blk.45` `next-n` **OFF by default (`--spec 0`)** |
| **Gemma 4** (`gemma4`) | 26B-A4B (128E top-8 + dense MLP), 31B, 12B | 5:1 SWA + Full Attention (`attention_k_eq_v`) + PLE | **2× lossless KV cut** (single-cell unrotated $V$ only!) | 262K ctx native | Pack Assistant Drafter, `--spec N+1` |

---

## 2. Basalt's Engineering Constitution & Verification Gates

Four non-negotiable architectural invariants in `CONTRIBUTING.md` (`316596e0`), `include/basalt/kernels/pdl.hpp`, and `tools/` explain why Basalt sustains extreme quantization and concurrency without silent drift:

1. **Strict Prohibition on W4A4 Decode (`[Common]` Law, `[Platform-Specific: cuda-nvidia]` NVFP4 Kernel Split)**:
   - Even on native Blackwell `sm_120` FP4 Tensor Cores, **decode never quantizes activations to 4-bit (W4A4)**. On `Qwen4-35B-A3B` (`docs/precision/qwen4-35b-a3b.md`), W4A4 decode degraded WikiText/fixture KLD from **`0.0718` $\to$ `0.1074`** and dropped top-1 token agreement from **`93.62%` $\to$ `92.08%`**.
   - **Rule**: Decode runs **W4A16 (`bf16`/`fp16`)** or **W4A8 (`q8_1`, exact integer `mma.m16n8k16.s32.s8.s8.s32` for gate/up and exact-FP16-cast `f16` MMA for down)** — KLD `0.0708` vs `0.0713`, statistically indistinguishable, chosen per shape by an ABBA timing harness. W4A4 Tensor Core products are enabled **only on prefill chunks $\ge 1,024$ tokens** (~2× prefill speedup, KLD `0.0611` vs `0.0537` only on long prefills).
2. **Blackwell TMA Cluster Ban (`[Platform-Specific: cuda-nvidia]`)**:
   - Never emit `cp.async.bulk.shared::cluster` on `sm_120`/`sm_121`; always emit `cp.async.bulk.tensor.*.shared::cta` or `cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes` (`nvfp4_grouped_mma.cuh`, `expert_tma.cuh`).
3. **SASS-Level Programmatic Dependent Launch (PDL) Hoist Auditor (`tools/check_pdl_order.py`, commit `8973f6cc`, `[Platform-Specific: cuda-nvidia]`)**:
   - Source-level placement of `griddepcontrol.wait` (`pdl_wait()`) is **insufficient**: `nvcc`/`ptxas` aggressively hoists `ld.global.nc` (`SASS LDG.E*.CONSTANT`) through `const T* __restrict__` pointers **above** `ACQBULK` (`griddepcontrol.wait`), causing dependent kernels to read producer buffers before the producer CTA finishes!
   - `check_pdl_order.py` disassembles built `sm_120`/`sm_121` `.cu.o` binaries via `cuobjdump`, backward-traces every `LDG*.CONSTANT` reachable from entry prior to `ACQBULK` back to constant-bank parameter offsets (`c[0x0][0x380 + N] -> p+N`), and **fails CI** unless the exact `(kernel_family, p+N)` pair is whitelisted as immutable weights/plan metadata in `tools/pdl_order.allow`.
4. **Batch-Width & Slot-Position Bitwise Invariance (`tools/batch_identity.py`, `[Common]`)**:
   - Every attention, recurrence, hyper-connection, and GPU MoE kernel (`attn_mqa`, `gqa_attn`, `mhc`, `kda_scan`, `gdn_window`, `nvfp4_grouped_mma`) accumulates each token's reductions in a **fixed tree order independent of batch width or peer entries**, verified bitwise across width 1, 2, 8, 16, and 64 slots.

---

## 3. Attention Architectures & 262K–1M+ Long-Context Kernels

### 3.1 DeepSeek-V4.1-Flash (`deepseek41`): 920 B/tok 3-Format Exact KV + 2,668-Token Causal Horizon Skip
* **3-Format Reference-Exact KV Layout (`src/models/deepseek41/kernels/cache_rows.cuh`)**:
  Instead of uniform FP8 or uniform INT4 KV quantization, DeepSeek-V4.1's MLA+DSA state is partitioned into three precision-matched sub-structures totaling **920 bytes/position** across the model (**0.97 GiB at 1,048,576 tokens** vs 3,200 B/pos FP16):
  1. **Sliding Window Ring (latest 128 latents/layer)**: `E4M3` values + `UE8M0` power-of-2 exponent scale per 32 elements (`put_fp8`).
  2. **Shared Compressed KV Rows (Layer 20)**: `E2M1` (NVFP4) + `E4M3` scale per 16 elements (`put_fp4`). Unpacked on GPU without lookup tables or branches via `e2m1_value14`:
     ```cuda
     // Exact value * 2^-14 in IEEE-754 FP16 — works identically for normal AND subnormal E2M1 codes!
     uint32_t bits = ((c & 8u) << 12) | ((c & 7u) << 9);
     ```
     Vectorized 4-at-a-time with `__byte_perm` (`0x5140` / `0x7362`) and rescaled by `16384.0h * scale` in `__half2` (zero precision loss because `E2M1 × E4M3` has $\le 6$ significand bits vs FP16's 11).
  3. **DSA Indexer Keys/Queries**: `E2M1` + `UE8M0` power-of-2 scale per 32 elements (`put_fp4p`).
* **Single-Read Split-K FP16 Tensor-Core Sparse MQA (`attn_mqa.cu::mqa_tc_chunk`)**:
  - Stages each selected sparse KV row (FP8, FP4, or FP16) **once** into `+8`-padded shared memory (`kTcLd = 520` halves $\to$ bank-conflict-free `ldmatrix`).
  - Runs `mma.m16n8k16` with **FP16 accumulators flushed to FP32 registers every 32 dims on $QK^T$ and every 16 keys on $PV$**, cutting register pressure while maintaining `~3e-4` relative RMS vs scalar FP32 (KLD `0.25867` vs `0.25980`).
  - Fuses **cancelled YaRN `mscale`** on compressed rows (`rope_table_compressed`, since compressed latents omit temperature scaling) and **inverse RoPE** on output.
* **Exact 2,668-Position Causal-Horizon Prompt Skip (`docs/models/deepseek41.md`)**:
  - In DeepSeek-V4.1-Flash, layers $21 \dots 39$ read *only* their own 128-token local window (`127`-token lookback) plus **layer 20's shared compressed KV rows**.
  - Consequently, during chunked prefill, any prompt token more than $20 \times 127 + 128 = \mathbf{2,668}$ positions before the end of the prompt read **cannot causally influence the final token or any future decode token through layers $21 \dots 39$**! Basalt terminates forward execution of all earlier prompt chunks at **layer 20**, cutting upper-half prefill compute by **~50% (nearly 100% of layers 21..39)** with **zero mathematical approximation**.

### 3.2 Qwen4-35B-A3B & Qwen3.8-Flash-Next (`qwen4exp`): Register FWHT-256, Interval-Exact Two-Pass QSA Indexer & 4-CTA DSM GDN
* **Zero-SMEM Register+Shuffle FWHT-256 + Dual-Group NVFP4 KV (`fwht256.cuh`, `kv_q4.cu`)**:
  - Applies a self-inverse ($1/16$) 256-point Fast Walsh-Hadamard Transform inside registers (`8` floats/lane strided by 32: **5 warp-shuffle `__shfl_xor_sync` butterflies + 3 register butterflies, 0 bytes shared memory**), fused into the attention prologue/epilogue.
  - Packs two 16-element NVFP4 (`E2M1 + E4M3`) sub-blocks into a single 18-byte `block_q4_0` cell (**7.0 KB/tok** vs 11.8 KB/tok INT8, only `+0.0063` KLD), freeing ~4.8 GB at 1M context so **all 256 routed experts/layer fit simultaneously inside 32 GB VRAM at 1M context** (`291 tok/s` decode, `19.4K tok/s` prefill on RTX 5090).
  - **Critical Warp Tie-Break Bug Avoided (`kv_q4.cu::q4_group`)**: When finding signed argmax `mval` for asymmetric INT4 scale `d = mval / -8.0f`, ties in $|x|$ across lanes (`+5.0` vs `-5.0`) **must** break deterministically (`o > amax || (o == amax && ov > mval)`). Without deterministic sign tie-breaking, opposite-sign lanes compute negated scales inside the *same* warp block and corrupt KV values!
* **Provably Exact Interval-Bounded Two-Pass `1xTF32 -> 3xTF32` QSA Indexer (`qsa_two_pass.hpp`, `qsa_select.cu`)**:
  - Above `kQsaTwoPassMinBlocks = 16,384` blocks (`65,536` KV positions), scoring every block with 48-MMA `3xTF32` (`qh*kh + qh*kl + ql*kh`) becomes memory- and Tensor-Core-bound.
  - **Mechanism**:
    1. Pass 1 scores all blocks using 16-MMA **`1xTF32`** (`S1 = qh*kh`) while computing rigorous IEEE-754 outward-rounded error bounds (`__fadd_ru`, `__fmul_ru`, `kUlps = 16` hardware MMA slack) for the omitted residual terms:
       $$|S_3(b) - S_1(b)| \le \epsilon_b = Q_{\text{hi}} K_{\text{lo}}(b) + Q_{\text{lo}} K_{\text{hi}}(b) + \eta_{\text{mma}}$$
    2. Finds rough top-$K$ threshold $T_1$ and max error $E = \max_b \epsilon_b$.
    3. Pass 2 re-scores with full 48-MMA **`3xTF32`** *only* candidate blocks whose interval straddles the cutoff ($|S_1(b) - T_1| \le \epsilon_b + E$).
    4. Selects exact top-$K$ via a **4-pass 256-bin shared-memory radix select (`block_topk_kernel`)** supporting non-uniform block occupancy weights (`R=4` tokens/block) and deterministic lowest-index tie-breaking.
  - **Impact**: **100% bitwise-identical block selection** to exhaustive `3xTF32`, accelerating long-context decode by **+30% past 770K tokens**.
* **4-CTA Cluster Distributed-SMEM Fused Gated DeltaNet Window (`src/kernels/cuda/gdn_window.cu`)**:
  - Launches `__cluster_dims__(4, 1, 1)` (4 CTAs per value head, partitioning $D_v = 128$ into 32 rows/CTA) across verify/draft trees:
    - **PDL State Preload**: Loads the `[128, 128]` recurrent state from global memory *before* `pdl_wait()` (`griddepcontrol.wait`) because verify windows never overwrite committed state in-place.
    - **Tree-Aware Causal `conv1d` (`conv_silu_tree`)**: Walks parent pointers `par[t]` directly over speculative draft trees in registers.
    - **Distributed Shared Memory (DSM) Output RMSNorm**: `cluster.map_shared_rank(&s_part, r)` exchanges partial sum-of-squares across the 4 sibling CTAs in fixed rank order (`0..3`) without touching global memory or L2!

### 3.3 Additional Novel Attention & Recurrence Kernels Across the Model Zoo
1. **ERNIE-5.5-Flash 128:1 Heavily Compressed Attention (`ernie55/kernels/hca.cu`, `4.5 KB/tok`)**:
   - 37 HCA layers compress every 128 tokens into 1 summary slot using learned additive positional embeddings `APE[pos % 128]`. Summary keys store `nope [0..448)` in **E4M3** (pow2 scale/64) and `rope [448..512)` in **unquantized BF16** (preserving phase sensitivity!), paired with weightless per-head Q-RMSNorm prior to RoPE, VHA PostMix, and inverse RoPE on output.
2. **Hy4-flash Idle-SM 56 MB L2 Weight Prefetch (`docs/models/hy4-flash.md`)**:
   - Combines 12 pooled-of-4 sparse MLA layers (`top-511` groups + current = 2,048 positions) with 30 SWA-512 layers. During decode MoE windows where GPU 0 finishes its local experts early and waits on CPU/peer PCIe rows, idle SMs **prefetch the next layer's attention gate/output weights (up to 56 MB) directly into Blackwell's L2 cache**.
3. **GLM-5.3-Flash Single-Scan KDA w/ Zero-Cost $t=0$ Speculative Rollback + Wave-Sized `mHC` (`glm5next/kernels/kda.cu`, `mhc.cu`)**:
   - **Single-Pass KDA Algebra**: Rewrites output projection via $o = \langle h \odot g, q \rangle + u \langle q, k \rangle$ (`u = beta * (v - (h * g) @ k)`), eliminating a third state read/write pass. Keeps recurrent state in registers across all $T$ verify tokens, prefetches $t+1$ inputs during $t$'s scan, and **writes `first` (post-$t=0$ state snapshot) on the fly** so rejecting all drafts rolls back in $O(0)$ compute!
   - **Bit-Exact Wave-Sized `mHC` (`mhc.cu`)**: 4-stream 20-step Sinkhorn-Knopp manifold-constrained hyper-connections launch 192 CTAs (1 Blackwell wave) for `T = 2..12` verify windows, reading `hc_fn` weights once while preserving single-token reduction order bit-for-bit.
4. **Inkling 2 Mini Recurrent-Depth Looped MoE (`inkling2`)**:
   - 24 physical layers executed **48 times/token** (`0..5` prelude $\to$ `6..17` core $\times 3$ with learned loop controllers + **Attention Residuals** softmax over 6-layer block outputs $\to$ `18..23` coda). Uses **zero RoPE** (4 short-conv rings/visit + learned 1,024-pos relative bias + attention sink + gate); only 8 of 48 visits use full KV (`10 KB/tok` NVFP4 w/ FWHT-128), while 40 visits use fixed SWA-1024 FP8 rings (`84.5 MiB` total).
5. **Gemma 4 `attention_k_eq_v` Unrotated Single-Cell KV & Two-Term FP16 Query Split (`docs/models/gemma4.md`)**:
   - On full-attention layers where $K = V$, Basalt caches **only a single unrotated normed $V$ vector per position** (2× lossless KV reduction!) and applies **proportional RoPE $\times$ key-norm weights on the fly** inside the attention kernel.
   - Splits FP32 queries into **`q_hi + q_lo`** (two FP16 terms) so FP16 Tensor Core FlashDecoding retains full FP32 query dynamic range across 262K context.

---

## 4. KV Cache Management, Multi-Tier VMM Pooling & `<think>` Controls

### 4.1 Interleaved Cell-Stride VMM (`PooledKv`) & Zero-VRAM Idle Slots (`vmm.cpp`, `pooled_kv.hpp`, `kv_pool.hpp`)
* **Side-by-Side Per-Position Cell Interleaving (`PooledKv::add_cells`)**:
  - Standard VMM KV allocators give each layer its own virtual address range; with CUDA VMM's **2 MiB physical allocation granule**, 64 layers $\times$ 64 batch slots waste up to **8 GiB** of physical slack on short conversations!
  - Basalt packs *every layer's cell for position $p$ side-by-side* at 16-byte aligned offsets inside **one shared VMM virtual range per slot** (`layer_offset[l] + p * total_stride`). Growing a slot maps **one 2 MiB granule across all layers simultaneously**, eliminating $N_{\text{layers}}\times$ internal fragmentation.
* **Lazy Recurrent State Mapping (`PooledKv::add_fixed`)**:
  - Fixed-size per-slot state (GDN `[128,128]` matrices, KDA state, conv rings, HCA 128-token compressors, drafter KV rings, captured CUDA graph workspaces) is backed by `KvPool` physical pages **only while `positions >= 1`** and unmapped on `trim(0)`. Configuring `--max-running 64` consumes **0 bytes of physical VRAM** for idle slots.
* **Multi-GPU Chunked NUMA Host VMM (`vmm.cpp`)**:
  - Dynamically resolves CUDA 12 Driver VMM symbols via `cudaGetDriverEntryPointByVersion(..., 12000, ...)` without linking `libcuda.so`/`nvcuda.dll`, and maps `CU_MEM_LOCATION_TYPE_HOST_NUMA` host VMM in 2 GiB chunks with multi-GPU `cuMemSetAccess` descriptors.
* **Three-Way Dynamic VRAM Lending (`KV Pool` $\leftrightarrow$ `ExpertTier` $\leftrightarrow$ `Prefill / Vision`)**:
  1. Unmapped `KvPool` budget holds promoted hot RAM expert copies (`ExpertTier::lend`), reclaimed in 256 MiB segments (`kExpertLendSegment`) as context grows and returned as conversations finish.
  2. Idle prefill staging buffers hold **"Prompt Loan"** expert copies during decode (`inkling2`, `qwen4exp`).
  3. `--vision dynamic` borrows expert/prefill VMM pages only during ViT image/video encoding (**0 resting vision VRAM**).

### 4.2 GPU-Autonomous SIMD Clock-Sweep Streamed KV (`kv_stream.cu`, `--kv-resident N`)
* When KV exceeds VRAM budget, `kv_stream.cu` pages KV blocks directly from pinned host RAM **inside the CUDA decode stream with zero CPU participation**:
  1. Parallel CTAs check a GPU-resident page table (`stamp[slot] = epoch` on hit).
  2. Misses enqueue into a shared list; the **last arriving CTA** executes `__threadfence()`, scans `stamp[]` **1,024 entries/step via `__ldcg`** using **Clock (Second-Chance) eviction** while strictly pinning current-step pages (`stamp == epoch`), and issues PDL-linked H2D page copies before attention runs.
  3. Produces **bitwise-identical tokens** to all-VRAM KV with only **-2.2% overhead at 32K context** (`1,152` vs `1,178 tok/s`).

### 4.3 `BYIELD` Skip-Ahead, Oldest-First Swap Preemption & 4-Boundary Semantic Checkpoints
* **`BYIELD <slot>` Chunked Prefill Skip-Ahead (`session_engine.cpp`, `request_prefill.cpp`)**:
  - When a long prompt is prefilling in chunks and a short request arrives, `serve` emits `BYIELD <slot>`: the long prefill yields cleanly at the current chunk boundary (`yielded_at`), parks its partial KV + recurrent state in-place in its slot, and lets the short request skip ahead to prefill and decode immediately.
* **Oldest-First Swap Preemption (`session_engine.cpp::preempt_for`)**:
  - If `KvPool` runs out of physical VMM granules mid-generation (`Status::Refused`), the scheduler preempts the **newest** running slot (younger than the starved slot), copies its interleaved KV cells + recurrent state to pinned RAM (`swap`), returns its VMM granules, and resumes preempted slots **oldest-first** to guarantee starvation freedom.
* **4-Boundary Semantic Prompt Checkpointing (`request_prefill.cpp`)**:
  - A single cold prefill automatically splits its read (`read_to`) to snapshot reusable prefix checkpoints at four exact structural boundaries:
    1. `root_at`: End of system prompt + tool schemas ($\ge$ `--prompt-cache-root` tokens), **pinned as chain root** across all chats.
    2. `media_prefix_at` & `media_at`: Immediately after image/video token blocks so follow-up questions on the same media skip ViT + media prefill.
    3. `turn_at`: End of prior conversation history *before* trailing `--tail-role-token` reasoning-effort directives and *excluding* stripped `<think>` blocks, guaranteeing **100% multi-turn prefix cache hits** even when chat templates strip prior `<think>...</think>` or change reasoning effort!
* **3-Tier Conversation Memory, `PooledAlloc` 7× Copy Speedup & `WorkingSetLedger` (`conversation_cache.hpp`, `working_set.hpp`)**:
  - **Tier 1 (VRAM Parked Slot)** $\to$ **Tier 2 (Page-Locked RAM Slab)** $\to$ **Tier 3 (Streaming `.bcs` Disk Checkpoints $\ge 2,048$ tokens)**.
  - **`PooledAlloc` C++ `std::vector` Trap (`conversation_cache.hpp`)**: Buddy-split/neighbor-coalesced `>= 1 MiB` page-locked slabs intentionally **omit `construct(p, args...)`**. Defining a custom `construct()` disables `std::allocator_traits` trivial-copy detection, forcing `std::vector` to copy a 112 MiB KV checkpoint element-by-element (**31 ms on N1X**) instead of a single `memmove` (**4.4 ms — 7.0× faster**)!
  - **`WorkingSetLedger` (`working_set.hpp`, PR #2115 / `66240297`)**: Without `VirtualLock` + `SetProcessWorkingSetSizeEx`, Windows paged out parked RAM KV at **212k pages/s (`0.81 GiB/s` swap storm)**. Raising the hard working-set floor naively leaked physical RAM limits over time; `WorkingSetLedger` tracks exact live locked bytes with a **512 MiB hysteresis band (`kSlack`)**.
* **`aesoteric-labs/basalt` Multi-Tenant Prefix-Cache Isolation (`43e47bd0`)**:
  - Adds cryptographic domain-hashed `strata_cache_scope` (`Kind::kScope = 5` persisted inside `.bcs` disk headers so tenants can never collide or leak prefixes across restarts), monotonic `conversation-cache-ttl-s` expiry, per-request `prompt_cache_retention: "none"` (`no_store`), and `--disable-vision-cache`.

### 4.4 `<think>` / Reasoning KV & Live Mid-Flight Controls (`docs/configuration/sampling.md`, `request_prefill.cpp`)
1. **Dual-Phase `thinking_temperature`**: Samples `<think>...</think>` at `thinking_temperature` (e.g., `0.6` for exploratory reasoning) and **automatically switches inside the sampler to `temperature` (e.g., `0.0` greedy)** the instant the `</think>` token/sequence is emitted!
2. **`answer-room` Token Budget Guard**: Defaults to `auto = min(max(512, max_tokens // 4), max_tokens // 2)`, injecting a natural wrap-up clause + `</think>` before `max_tokens` is exhausted so reasoning never truncates the final answer.
3. **Live Zero-Recompute `POST /v1/answer_now`**: Callers pass `X-Request-Id` or `session_id` mid-stream to force immediate answer generation. Basalt finishes the in-flight speculative window, appends the close/wrap-up tokens **directly onto the live KV slot** (`pp = close_tokens` only — **0 tokens of `<think>` recomputed** regardless of whether `<think>` ran 500 or 100,000 tokens!), and seamlessly streams the answer on the same HTTP connection.
4. **Pathological Reasoning Breakers (`thinking-loop-tokens = 256`, `thinking-max-codeblocks`)**: Instead of failing a request when `<think>` enters a single-token repeat loop or endless ` ``` ` code-rewrite oscillation, Basalt **gracefully closes `</think>`** and transitions to the final answer using the reasoning gathered so far.
5. **Split `logprobs.reasoning_content` & `logprobs.tool_calls`**: Tracks minimum token logprob separately over emitted tool-call JSON arguments to flag hallucinated/uncertain tool invocations without `<think>` entropy polluting the confidence score.

### 4.5 Integrated `sm_121` Arm64 Unified-Memory Traps (`docs/arm64.md`, PR #1477 `f23c76d3`)
* **Linux DGX Spark (GB10, 128 GB LPDDR5x)**: `cudaMemGetInfo` reports Linux `MemFree` instead of `MemAvailable`, misclassifying evictable OS page cache holding the `.basalt` model file itself as "unavailable VRAM"! Basalt queries NVML first; when NVML reports an integrated GPU without a fixed carve-out, it substitutes `/proc/meminfo`'s `MemAvailable`.
* **Windows-on-Arm N1X (RTX Spark)**:
  1. `cudaMemGetInfo` adds shared host RAM *and* **is completely blind to physical pages mapped via `cuMemMap` (VMM)**! Basalt caps budgets by the NVML hardware carve-out and internal VMM accounting.
  2. **Modern Standby Display-Off Eviction**: Turning off the monitor triggers Windows Modern Standby to **evict active GPU allocations to the SSD pagefile**, stalling inference for tens of seconds.
  3. **Pageable `cudaMemcpy` Coherence Hazard**: On N1X, synchronous `cudaMemcpy` from pageable host memory can return before writes are visible to `sm_121` SMs; `device_copy.hpp` enforces explicit stream-0 synchronization or pinned staging.

---

## 5. Speculative Decoding Zoo & Online Scheduling Policies

### 5.1 Online Expected-Tokens/ms `DraftPolicy` & 15-Class Bandit `GroupPolicy`
* **`DraftPolicy` (`include/basalt/spec/draft_policy.hpp`)**:
  - Naive prompt-lookup / suffix drafting **lost 2–8% throughput on ordinary prose** whenever it proposed wider windows than MTP (3–4 tokens), because verifying 12–16 rows on RAM-spilled MoEs triggers $2\text{–}4\times$ more distinct CPU expert fetches!
  - Basalt learns **both** acceptance probabilities (decayed counts across 4 suffix match-length buckets and 9 drafter confidence bins) **and** hardware round latency $\text{cost}(t) = \text{scale} \times \text{base}(t)$ online, choosing window length $t^*$ and `{drafter vs SuffixDrafter}` purely to maximize **expected committed tokens per millisecond**:
    $$t^* = \arg\max_{1 \le t \le T_{\max}} \frac{1 + \sum_{j=0}^{t-2} \prod_{m=0}^{j} \hat{q}(c_m)}{\widehat{\text{cost}}_{\text{ms}}(t)}$$
  - `may_verify(chance, j, n)` provides **early stopping** for autoregressive drafters the moment no extension past step $j$ can beat the current best $E/\text{ms}$.
* **`SuffixDrafter` (`include/basalt/spec/suffix_drafter.hpp`)**:
  - Zero-weight, zero-GPU CPU suffix drafter maintaining **dual open-addressing hash tables** (`WAYS = 8` most recent positions per key): a **3-gram table** (for local edits) and an **8-gram (`LONG_ORDER = 8`) table** (so common trigrams flooded by recent tokens don't shadow exact long quotes from 100K+ tokens earlier!). Tracks `dirty_` slots for $O(\text{used})$ reset and runs in microseconds.
* **Batch Speculative Share Allocation & `GroupPolicy` (`src/program/serve/batch_plan.hpp`)**:
  - `batch_confident_shares`: Allocates batch verify rows across active slots while joint acceptance stays above $\theta = \max(0.05, 0.5 \times \text{busy}/\text{slots})$.
  - `GroupPolicy`: Because verify latency per row has sharp non-monotonic tile/SM-wave cliffs, a **15-row-class $\times$ 4-arm online bandit** tests splitting a round's total verify rows into `1..4` sub-groups (requiring `kClear` speedup to split, with exponential backoff on losing arms and periodic staleness refresh every 24 rounds).

### 5.2 Architecture of Every Drafter in the Zoo
1. **`DSpark` (`deepseek41`, `ernie55`, `inkling2` — `src/models/deepseek41/dspark.cpp`)**:
   - 3-stage, 128-expert (top-3 MXFP4), block-5 (`1 anchor + 4 mask rows`) non-autoregressive drafter with single-pass hyper-connections, latent rotation, and a rank-256 Markov + confidence head.
   - **Low-Priority Asynchronous Latent Staging (`stage_st`)**: Projects target-layer feature taps into drafter KV rings on a **background low-priority CUDA stream** alongside target verification (`kInjectRows = 8`).
   - **CUDA Graph Topology**: Captures solo (`g_body`, `g_head[1..5]`) and batched (`S = 2..kDsparkMaxBatchSlots`) graphs split into 4 segments around `sparse_mqa_batch`, reading anchor embeddings and metadata directly from zero-copy mapped pinned host memory (`h_emb_dev`, `h_meta_dev`).
   - **Forensic Trap — Reverted Proxy Head (`c6fb553e` reverting PR #1824)**: Replacing the exact `Q8_0` `native_mmvq` LM head with a 2-stage `Q6_K` proxy head (`q6k_vhead`) on DeepSeek-V4.1 was **3× slower on small secondary drafter GPUs** and regressed end-to-end decode by **6–8%** (`#2143`/`#2154`), prompting a full revert on `deepseek41` while keeping `q6k_vhead` only on `qwen4exp`.
2. **`DFlash 2` (`qwen4exp` — `include/basalt/models/qwen4exp/decode/dflash2.hpp`)**:
   - Taps intermediate target 4-stream `GR` (`hc_count=4` Gated Residual, distinct from Sinkhorn `mHC`) block inputs across designated layers, projects into per-session sliding-window KV rings (lazily allocated per session via `rings_for(sess)`), and runs a parallel `[anchor, MASK, ...]` block wrapped in **2-tap grouped dynamic convolutions** around attention and SwiGLU.
   - Scores rows `1..block-1` with the target's INT8/Q8 head **without materializing full vocab logits** (`head_topk.hpp`: top-16 candidates/row directly on Tensor Cores; since candidate softmax is shift-invariant to row LSE, raw scores substitute exactly for log-probs!), then walks a **rank-$R$ bilinear `candidate_path` selector** to pick a coherent joint token sequence + per-step confidence.
   - **Dynamic Context-Row Draft Vocabulary (`dflash2_vocab_map.hpp`)**: Scores static frequent draft-vocab rows plus **`kCtxRows` LRU context rows** populated on the fly from the prompt and recent anchors (`note_prompt`), capturing domain-specific identifiers/code symbols missed by static draft vocabularies!
3. **`DMTP` (`qwen4exp` — commit `12932954` / PR #1700, `arXiv:2611.37561`)**:
   - Chains **MTP's exact first draft token $T_1$** (conditioned via `frozen_t1_lowrank_rmsnorm`) into a **5-layer hyper-connection gated-attention DFlash 2 block `[A, T1, MASK*6]`**, proposing **7 tokens per verify round**!
   - **Single Fire-and-Forget CUDA Graph**: Eliminates host synchronization for $T_1$ mid-round by reading device-side `pos_dev` and `T1` hidden states inside one captured graph per session — cutting draft latency from **`6.5 ms` $\to$ `5.0 ms` median** (eliminating the `8.4 ms` tail) at `1.3 MiB`/session!
   - **Device-Position Sliding-Window Scan Fix (`12932954`)**: Previously, `pos_dev` captured graphs defaulted chunk start to `0`, scanning all `8K+` KV cells (`163 µs/layer`, `0.63 ms/round`) only to mask them to `-inf`; reading `seg_base` on-device from `window + 64` shrunk the scan to the exact active ring.
   - **Overlapped SSD PLE Prefetch**: Queues `DMTP`'s NVMe Per-Layer Embedding (PLE) row reads *before* collecting mapped $T_1$ so SSD I/O overlaps the 5-layer GPU draft block!
4. **`DFly2` & Plane-Aware 2-Bit `q80_screen` (`hy4flash` — `dfly.cpp`, `q80_screen.cu`)**:
   - Draft layers cross-attend directly over the target model's sparse MLA KV + indexer layers (`kv_layers`, `idx_layers`).
   - Screens 150K+ vocabulary `Q8_0` / bit-plane `q80p` heads using a **2-bit packed shortlist (`q80_screen_score_kernel`)** followed by **warp-exact `RescoreRow`** reproducing `native_mmvq`'s exact accumulation tree (`DP4A` over 4 warps).
5. **Why `next-n` Is OFF by Default (`--spec 0`) on Certain Packs (`docs/models/glm-5-3-flash.md`, `tools/convert/arch/qwen4exp.py`)**:
   - **Forensic Proof #1 (`GLM-5.3-Flash`, `blk.45` `next-n`)**: Although `GLM-5.3-Flash`'s `blk.45` `next-n` achieves a high **84–87% draft acceptance rate**, its 78 GiB of 288 routed experts/layer reside in **CPU system RAM** (`26/288` cached in VRAM). In a 2-token verify window, row 2 routes to mostly *disjoint* top-8 experts from row 1, forcing CPU RAM to stream **~2× the expert bytes per round** while sharing only the 5.88 GiB dense backbone! Measured on RTX 5090 + 5060 Ti (`UD-IQ3_XXS`, 32K ctx): `--spec 2` **regresses throughput from `35.5 / 40.7 tok/s` $\to$ `31.7 / 35.6 tok/s` (-11% to -13%)**, and 2-row window arithmetic loses token-exactness vs 1-row decode. Hence `--spec` stays `0` unless explicitly requested (e.g., when sufficient RAM/VRAM bandwidth or multi-GPU homes exist).
   - **Forensic Proof #2 (Community Qwen4 GGUFs)**: Unsloth and bartowski Qwen4 GGUFs append `next-n` as trailing `blk.40` (`block_count = 41`) with `blk.40.nextn.*` tensors incompatible with standard decoder blocks; `convert.py` (`qwen4exp.py::drop_nextn`) strips `blk.40` unless packaged into Basalt's native `mtp/*`, `dflash2`, or `dmtp` sections.

---

## 6. RAM-Streamed MoE Experts, STQ/NVFP4 Kernels & `aesoteric-labs` Diffs

### 6.1 Four-Tier Routed-Expert Hierarchy & GPU-Driven Mapped Doorbells (`expert_tier.cpp`, `dec_moe.cuh`)
* **4-Tier Placement (`VRAM Homes / Copies` $\to$ `Peer GPU Homes` $\to$ `Pinned Host RAM` $\to$ `Direct-I/O File Ring`)**:
  - Ranks experts offline/online by routing frequency; pins hottest `main_homes` in GPU 0 VRAM, assigns contiguous layer blocks of secondary homes to peer GPUs (`sm_120` or `-DPEER_ADA=ON` `sm_89` over host-staged pinned buffers since consumer GeForce cards return `cudaDeviceCanAccessPeer == 0`), pins cold experts in `mlock`/`VirtualLock` host RAM, and streams any overflow through an OS-bypassing file ring.
  - **Adaptive Promotion w/ Decay (`glm5next/model.cpp`)**: Victim frequency counters halve every `kVictimHalfLife = 256` tokens and require `kAdmitMargin = 2` extra hits (`kClaimsPerRow = 128` max PCIe promotions/window) so transient burst experts don't thrash long-term hot experts.
  - **Unified-Memory Non-Duplication Rule (`expert_tier.cpp`)**: On `sm_121` unified memory (DGX Spark / N1X), `ram_cap` is forced to `0` (`plan_homes` keeps GPU homes in-place rather than switching to "RAM homes + GPU copies", which would duplicate the same weights twice in the same physical LPDDR5x!).
* **Zero-CPU-Launch-Overhead Mapped Doorbells & Hardware Cycle Telemetry (`dec_moe.cuh`)**:
  - `dm_route_kernel` deduplicates routed `(token, expert)` pairs 4-at-a-time via `int4` + warp prefix scans (`dm_group_keys`), classifies each expert into `{VRAM=0, PeerGPU=2, ExtraPeers=3+q, CPU=-1}`, writes pinned `DmRing` headers, and rings volatile mapped doorbells (`xseq_m`) directly from the GPU!
  - `dm_poll_tiers` polls both peer-GPU and CPU-threadpool completion words (`__nanosleep(32)` + `__threadfence_system()`) while recording 5-point `%%globaltimer` (`dm_clock()`) nanosecond attribution (`doorbell`, `GPU0_done`, `peer_landed`, `CPU_landed`, `all_landed`) per bucket and layer!
* **Direct-I/O NVMe `PleReader` w/ SSD APST Keepalive (`src/ngram/ple_reader.cpp`)**:
  - Streams massive Per-Layer Embedding / Engram / N-gram tables from NVMe via a lock-free-submission `DirectFile` (`O_DIRECT` / `FILE_FLAG_NO_BUFFERING`) worker thread, an 8-way set-associative RAM `RowCache`, a `2,000 µs` spin-before-sleep window (`COLLECT_SPIN_US`), and **`set_keepalive` periodic dummy reads** that prevent consumer NVMe SSDs from entering Autonomous Power State Transition (APST) deep sleep (`5–30 ms` wake latency spike!).

### 6.2 Bit-Exact Grouped NVFP4/MXFP8 TMA Kernels & STQ `PAIR1` Trellis Decode
* **Bit-Exact Grouped `nvfp4_grouped_mma.cuh`**:
  - Streams 16-row weight tiles (`kNvSubRows = 16`) via `cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes` (`2` stages for gate/up, `3` stages for down) + `cp.async.bulk.prefetch.L2.global` for the lookahead tile.
  - **NVFP4 Gate/Up**: Unpacks E2M1 nibbles into exact signed INT8 (`2×` E2M1 values in `[-12..+12]`) via 3 `__byte_perm` instructions (`nvfp4_frag_s8`) and executes **exact integer `mma.m16n8k16.s32.s8.s8.s32`** against `q8_1` activations, scaling in FP32 in `row_dot_sub8`'s fixed tree order!
  - **MXFP8 & NVFP4 Down**: Converts both `E4M3`/`E2M1×UE4M3` weights and `int8` activations (exact in FP16!) to FP16 fragments and sums each 32-element block on two `mma.m16n8k16.f32.f16.f16.f32` from zero before chaining in fixed order.
* **STQ `PAIR1` Subnormal-Free Hadamard-128 Trellis Decode (`src/kernels/cuda/exl3_kernels.cu`)**:
  - Supports 21 even bitrates (`n = 24..64`, **1.50 to 4.00 bpw per individual expert**!).
  - **Two Brilliant Micro-Optimizations in `pair_bits_rot3`**:
    1. **Subnormal Elimination (`0x6c00` = `4096.0h`)**: Raw `PAIR1` FP16 codebook outputs land in the **FP16 subnormal range (`exp == 0`) ~25% of the time**, which triggers microcode/denormal slowdowns or flush-to-zero errors in HMMA! Multiplying by `4096.0h` in `__hmul2` lifts 100% of weights into normal FP16 and cancels the $2^{-12}$ factor in the FP32 block scale!
    2. **Compile-Time Rotation Collapse (`rot ∈ {3, 19} -> rot = 3`)**: Because `__hadd2(lo, hi)` is commutative across its two 16-bit halves after `__byte_perm`, pre-swapping the 16-bit halves of `mask1` at compile time (`pair_mask1_rot3`) collapses all `rot == 19` bitrates into a uniform `__funnelshift_l(product, product, 3)`!
* **Non-Determinism Trap of Adaptive Hybrid GPU+CPU Expert Tiering (`docs/models/glm-5-3-flash.md`)**:
  - GPU `q8_1` activation quantization and CPU `native_quant_act` (`Q8_K`) differ by `~1e-3` in opposite directions (`0.4%` logit delta at token 1, `2.5%` by token 3). Because `ExpertTier` promotes/evicts experts dynamically based on live routing counts, **greedy runs diverge by token 6 across identical requests unless frozen** (`--diag-tier-frozen` or `--diag-tier-vram n_used`).

### 6.3 `aesoteric-labs/basalt` Enterprise & Datacenter GPU Additions
1. **Multi-Tenant Prefix-Cache Isolation (`43e47bd0`)**: Domain-prefixed SHA-256 `strata_cache_scope` (`Kind::kScope = 5` in `.bcs`), monotonic `conversation-cache-ttl-s`, `prompt_cache_retention="none"`, and `--disable-vision-cache`.
2. **Hopper `sm_90a` (H100/H200) & Datacenter Blackwell `sm_100a` (B200) Support (`00bbcac4`, PR #1)**:
   - Hardware `cvt.rn.f16x2.e2m1x2` PTX exists only on `sm_100a`/`sm_120a`, not `sm_90a` Hopper! Replaces hardware E2M1 convert on `sm_90a` with a **2-instruction `__byte_perm` register LUT** reconstructing exact IEEE-754 `__half2` pairs in registers without shared-memory bank conflicts.
3. **Exact Per-Expert STQ Permanent Home Sizing (`134f0a33` / `88652021`, PR #2)**:
   - Upstream sized permanent GPU expert homes using `max_expert_blob_bytes * n_experts` (needed only when fixed-stride swap slots exchange arbitrary bitrates). On H200 (141 GiB HBM3e) / B200 (192 GiB) where all variable-bitrate STQ experts (`1.5–4.0 bpw`) reside permanently in HBM, summing **exact per-expert byte lengths (`compact_ram_total`)** saves **40–50 GiB of HBM3e** on `DeepSeek-V4.1` STQ packs! Also adds `NWARP = 6` specialization for `nb = 18` (`K = 576` down-proj tiles).

---

## 7. Compare & Contrast Against the 10-Runtime Synthesis Baseline

| Dimension | Existing 10-Runtime SOTA (`TRT-Edge`, `llama.cpp`, `TensorFold`, `MLX`, `FlashInfer`, `vLLM`, `SGLang`, `ExecuTorch`, `LiteRT-LM`) | **Basalt (`jesdga95/basalt` + `aesoteric-labs/basalt`)** | Net Delta / Who Wins Where |
|---|---|---|---|
| **KV Cache Quantization & Rotation** | `llama.cpp` Hadamard KV rotation (`Q4_0`/`Q8_0`); `TRT-Edge` / `vLLM` uniform FP8 KV; `MLX` grouped affine Q4/Q8 KV. | **Per-subtensor heterogeneous KV** (`920 B/tok` 3-format E4M3/E2M1 exact on DS-V4.1; `HCA` E4M3-nope + BF16-rope on ERNIE-5.5; **zero-SMEM FWHT-256 + dual-16 NVFP4 `7.0 KB/tok`** on Qwen4; **unrotated V-only `attention_k_eq_v`** on Gemma 4). | **Basalt leads the entire field** on 262K–1M KV compression density (`0.97–9.8 GiB @ 1M`) and subtensor-aware mixed precision. |
| **Sparse / Long-Context Indexers** | `SGLang` / `vLLM` / `FlashInfer` run full-precision or approximate top-$K$ DSA/NSA indexers. | **Provably exact IEEE-754 interval-bounded `1xTF32 -> 3xTF32` two-pass QSA indexer** (`+30%` past 770K, bitwise identical!) + **2,668-token causal-horizon layer skip** (skips layers 21..39 on long prompts). | **Basalt introduces two genuinely new mathematical speedups** (interval-exact low-precision screening + bounded-lookback upper-layer prompt skipping) absent from all 10 baseline runtimes. |
| **VMM & Hybrid Mamba/GDN/KV Memory** | `vLLM` Hybrid KV Connector / Mamba prefix alignment; `llama.cpp` unified recurrent+KV slots; `TensorFold` CUDA VMM arenas. | **`PooledKv` side-by-side 16B-aligned per-position cells across ALL layers in 1 VMM range** + lazy `add_fixed` (0 B idle slots) + **3-way VMM lending (KV $\leftrightarrow$ MoE Experts $\leftrightarrow$ Vision/Prefill)** + **GPU-autonomous Clock-Sweep `kv_stream.cu`**. | **Basalt solves the 2 MiB VMM granule × $N_{\text{layers}}$ fragmentation problem** and unifies KV, MoE weights, and ViT scratch into one elastic physical pool. |
| **PDL (`griddepcontrol`) Safety** | `TensorFold` `check-pdl-loads` audits PTX before `griddepcontrol.wait`; `TRT-Edge` uses Eagle CUDA graphs without PDL audit. | **`tools/check_pdl_order.py` audits compiled SASS (`cuobjdump`)** tracing `LDG*.CONSTANT` back to `c[0x0][0x380+N]` parameter offsets, catching post-`ptxas` `const __restrict__` hoists! | **Basalt's SASS-level PDL audit is strictly stronger than PTX-level auditing** because `ptxas` reorders loads across PTX barriers when pointers carry `__restrict__`. |
| **Speculative Decoding & Scheduling** | `TRT-Edge` EAGLE3 trees; `SGLang` EAGLE/MTP + `sglang-dmtp`; `llama.cpp` n-gram lookup + draft model with static thresholds. | **Online $E/\text{ms}$ `DraftPolicy`** (auto-throttling lookup vs neural drafter on RAM-MoE!) + **`DMTP` 1-graph `[A, T1, MASK*6]`** + **`DFlash 2` dynamic context-row draft vocab** + **2-bit `q80_screen`** + **bandit `GroupPolicy`**. | **Basalt uniquely models hardware-measured verify cost per row** (critical when MoE spills to CPU RAM, explaining why `next-n` loses 12% on GLM-5.3-Flash!). |
| **RAM/SSD-Spilled MoE & Sub-4-Bit Weights** | `llama.cpp` `mmap` / CPU+GPU split MoE; `MLX` unified-memory `gather_qmm`; `vLLM`/`SGLang` HBM-centric EP/TP. | **4-tier `ExpertTier`** + GPU mapped-memory doorbells (`dec_moe.cuh`) + **56 MB L2 idle-SM weight prefetch** + **STQ `PAIR1` 1.5–4.0 bpw mixed-expert trellis** + **NVMe `O_DIRECT` `PleReader` w/ APST SSD keepalive**. | **Basalt is unmatched on single-workstation 32 GB VRAM + 128 GB RAM + NVMe MoE serving**, turning PCIe/CPU wait bubbles into L2 weight prefetches. |
| **`<think>` / Reasoning Runtime UX** | Most engines treat `<think>` as opaque tokens (`vLLM`/`SGLang` parse output post-hoc; `llama.cpp` grammar/budget). | **In-sampler `thinking_temperature` auto-switch at `</think>`**, **`answer-room` reserve**, **live zero-recompute `POST /v1/answer_now`**, **loop/code-fence breakers**, and **turn-boundary checkpoints immune to `<think>` stripping**. | **Basalt treats `<think>` as a first-class KV & sampler lifecycle primitive**, directly portable to every reasoning runtime. |

---

## 8. Distilled Laws, Crossover Thresholds, Failure Traps & Beyond-SOTA Cross-Pollinations

Every item below is explicitly classified as **`[Common]`** (portable across all hardware backends) or **`[Platform-Specific: <target>]`** (`cuda-nvidia`, `apple-silicon-metal`, `amd-rocm-hip`, `vulkan-intel-xpu-webgpu`, `mobile-npu-arm-cpu`).

### 8.1 Universal & Hardware-Specific Laws + Crossover Thresholds
1. **`[Common]` The W4A4 Decode Degradation Law (`crossover = 1,024 prefill tokens`)**:
   - Never quantize decode activations to FP4 (`W4A4`): KLD jumps **+50% (`0.0718 -> 0.1074`)** and top-1 agreement drops **`-1.54%`**. Keep decode at **W4A8 (`q8_1`)** or **W4A16**, and gate W4A4 strictly to **prefill chunks $\ge 1,024$ tokens** (~2× speedup).
2. **`[Common]` The RAM-MoE Speculative Amplification Law (Why `next-n` Loses at High Acceptance)**:
   - Even at **84–87% draft acceptance**, verifying $T=2$ tokens on a RAM-resident MoE (`26/288` experts in VRAM) activates ~2× distinct cold experts per layer, **reducing tok/s by 11–13% (`40.7 -> 35.6 tok/s`)**. Speculative window controllers (`DraftPolicy`) **must** divide expected accepted tokens by *measured round latency* $\widehat{\text{cost}}_{\text{ms}}(t)$, never static acceptance thresholds.
3. **`[Common]` Bounded-Horizon Upper-Layer Prompt Skip Law (`crossover = L_upper * (W - 1) + W` tokens)**:
   - Whenever layers $L_0 + 1 \dots L_{\max}$ attend only to local sliding windows $W$ plus a shared KV representation emitted at layer $L_0$ (e.g., DeepSeek-V4.1 layer 20, `horizon = 2,668` tokens), **stop prefill at layer $L_0$** for all prefix positions earlier than `prompt_end - horizon`. Exact, lossless, ~50% upper-stack prefill savings.
4. **`[Common]` Outward-Rounded Interval Two-Pass Sparse Indexer Law (`crossover = 65,536 KV tokens`)**:
   - Score all KV blocks in low precision ($S_1$) alongside IEEE-754 outward-rounded residual bounds $\epsilon_b$, then re-score in high precision ($S_3$) *only* blocks satisfying $|S_1(b) - T_1| \le \epsilon_b + \max \epsilon$. Guarantees **100% bitwise-exact top-$K$ selection** with **+30% long-context speedup**.
5. **`[Common]` Side-by-Side Per-Position VMM Cell Interleaving Law**:
   - Interleave all $N_{\text{layers}}$ per-position KV cells at 16B-aligned offsets inside a **single VMM virtual range per sequence** (`offset[l] + pos * total_stride`) rather than $N_{\text{layers}}$ separate ranges; cuts 2 MiB VMM granule waste by **$N_{\text{layers}}\times$ (`40–64×`)**.
6. **`[Common]` Exact Per-Expert Byte Packing Law for Mixed-Bitrate MoEs (`crossover: permanent residency`)**:
   - Allocate uniform `max_blob_bytes` stride *only* for mutable swap/copy caches; pack permanent HBM/RAM homes at **exact per-expert byte offsets** (`aesoteric-labs/basalt` `134f0a33`), reclaiming **40–50 GiB HBM3e** on mixed 1.5–4.0 bpw STQ models.
7. **`[Platform-Specific: cuda-nvidia]` Zero-SMEM Register FWHT-256 + Subnormal-Free `0x6c00` FP16 Unpack**:
   - Execute 256-dim Hadamard rotations in `8` regs/lane (`5` warp shuffles + `3` reg butterflies, 0 SMEM). When unpacking E2M1 (`((c&8)<<12)|((c&7)<<9)`) or STQ `PAIR1` codewords into HMMA, scale by `4096.0h` (`0x6c00`) or `16384.0h` in `__half2` to eliminate the **~25% FP16 subnormal penalty**.
8. **`[Platform-Specific: apple-silicon-metal & mobile-npu-arm-cpu]` Unified-Memory Single-Home Law**:
   - On unified LPDDR systems (`sm_121` DGX Spark/N1X, Apple M-series Metal, Snapdragon/Dimensity UMA), **disable "RAM home + GPU copy" tiering (`ram_cap = 0`)** so weights are never duplicated in the same physical DRAM; query OS reclaimable page cache (`MemAvailable` on Linux, carve-out + VMM ledger on Windows/macOS) rather than raw `MemFree`.

### 8.2 High-Severity Failure Traps Discovered
1. **`[Platform-Specific: cuda-nvidia]` `nvcc` `__restrict__` Hoisting Across `griddepcontrol.wait`**: `ptxas` hoists `LDG.E.CONSTANT` loads above `ACQBULK` (`pdl_wait()`), silently reading stale producer activations! **Fix**: Enforce SASS-level `check_pdl_order.py` in CI (`8973f6cc`).
2. **`[Common]` Parallel Block-Quantization Signed-Argmax Tie Corruption (`kv_q4.cu`)**: Parallel reductions for asymmetric signed scales (`d = mval / -8`) with equal $|x|$ (`+5.0` vs `-5.0`) produce opposite-sign scales across lanes in the same warp unless ties break deterministically toward positive (`a > amax || (a == amax && v > mval)`).
3. **`[Common]` C++ Custom Allocator `construct()` Destroying `std::vector` `memmove` (`conversation_cache.hpp`)**: Defining `PooledAlloc::construct()` disables `std::allocator_traits` trivial `memmove` optimization, slowing 112 MiB KV checkpoint copies **7× (`4.4 ms -> 31 ms`)**. Omit `construct()` on byte/trivial pools!
4. **`[Common]` Hybrid GPU+CPU MoE Non-Reproducibility (`glm5next`)**: Separate GPU (`q8_1`) vs CPU (`Q8_K`) activation quantizers drift by `~1e-3` and cause adaptive expert caches to diverge greedy token picks by step 6. **Fix**: Share quantized activation buffers (like peer GPUs do) or support frozen-tier deterministic mode.
5. **`[Platform-Specific: cuda-nvidia]` Proxy LM Head Regression on Small Secondary GPUs (`c6fb553e`)**: Two-stage `Q6_K` proxy heads (`q6k_vhead`) can run **3× slower** than exact `Q8_0` `native_mmvq` on bandwidth/SM-constrained secondary drafter cards (`-6% to -8%` E2E decode). Benchmark proxy heads per card tier!
6. **`[Platform-Specific: cuda-nvidia & mobile-npu-arm-cpu]` Consumer NVMe APST Sleep & Windows Modern Standby**: Idle NVMe SSDs drop into APST sleep (`5–30 ms` PLE/Engram tail spikes $\to$ cured by `PleReader::set_keepalive`), while Windows-on-Arm Modern Standby evicts active GPU memory to pagefile on display-off (`docs/arm64.md`).

### 8.3 Five "Beyond-SOTA" Cross-Pollinated Designs for Our Runtime Blueprint

1. **Design A — Elastic Unified Physical Pool (`PooledKv` Side-by-Side Cells + 3-Way KV/Expert/Vision Lending)**
   - **Target**: **`[Common]`** virtual-memory architecture across **`[Platform-Specific: cuda-nvidia]`** (`cuMemMap`), **`[Platform-Specific: amd-rocm-hip]`** (`hipMemMap`), **`[Platform-Specific: apple-silicon-metal]`** (`MTLHeap` sparse/placement heaps), and **`[Platform-Specific: vulkan-intel-xpu-webgpu]`** (Vulkan sparse residency / Level Zero virtual mem).
   - **Synthesis**: Combine **vLLM/SGLang's Radix Prefix Tree** with **Basalt's side-by-side 16B interleaved per-position VMM layout** + **lazy `add_fixed` recurrent state** + **dynamic 256 MiB lending** into hot MoE expert slots and dynamic ViT encoders. Eliminates VMM layer fragmentation, gives 0 B idle slots, and turns unused KV memory directly into higher MoE tok/s!

2. **Design B — Interval-Exact Multi-Precision Sparse Attention + Register FWHT Dual-NVFP4/Q4 KV**
   - **Target**: **`[Common]`** algorithm with **`[Platform-Specific: cuda-nvidia]`** (`1xTF32 -> 3xTF32` + shuffle FWHT), **`[Platform-Specific: apple-silicon-metal]`** (`simdgroup_matrix` FP16 $\to$ FP32 + `simd_shuffle_xor` FWHT), and **`[Platform-Specific: amd-rocm-hip]`** (MFMA + `ds_swizzle` FWHT).
   - **Synthesis**: Pair **Basalt's zero-SMEM FWHT-256 + subtensor-split KV** (`BF16` RoPE slice + `FP4/FP8` content slice, or Gemma 4's unrotated V-only single-cell cache) with **Basalt's IEEE-754 interval-bounded two-pass indexer** and **FlashInfer's paged ragged tiles**. Delivers **1M-token context in 1–7 GiB VRAM** with **provably zero top-$K$ approximation loss**.

3. **Design C — Hardware-Cost-Aware Hybrid Speculative Engine (`DMTP` Single-Graph + Context-Vocab + Online $E/\text{ms}$ `DraftPolicy`)**
   - **Target**: **`[Common]`** scheduler (`DraftPolicy` + `SuffixDrafter` dual 3/8-gram + `GroupPolicy` bandit) + **`[Platform-Specific: cuda-nvidia | amd-rocm-hip | apple-silicon-metal]`** captured graph execution (`cudaGraphExec_t` / `hipGraphExec_t` / `MTLIndirectCommandBuffer`).
   - **Synthesis**: Fuse **SGLang/Basalt's `DMTP` (`[A, T1, MASK*6]` in one device-indexed graph)** + **Basalt's dynamic LRU context-row draft vocabulary** + **2-bit `q80_screen` head shortlist** under **Basalt's online $E/\text{ms}$ `DraftPolicy`**. Automatically shifts from 7-token neural blocks on GPU-resident models down to 0–2 tokens or exact 8-gram suffix matches when RAM-MoE or batch pressure makes wide verify windows net-negative.

4. **Design D — Overlap-Everything Workstation MoE Pipeline (GPU Doorbells + Idle-SM L2 Weight Prefetch + APST-Awake Direct-I/O PLE)**
   - **Target**: **`[Platform-Specific: cuda-nvidia]`** & **`[Platform-Specific: amd-rocm-hip]`** discrete PCIe GPUs; **`[Platform-Specific: mobile-npu-arm-cpu]`** NPU+CPU heterogeneous SoCs.
   - **Synthesis**: Combine **llama.cpp's CPU SIMD `Q8_K` / `sushi` STQ `PAIR1` 1.5–4.0 bpw variable-size experts** with **Basalt's GPU-written volatile ring doorbells (`dec_moe.cuh`)**, **idle-SM next-layer L2 weight prefetch (`56 MB` during PCIe/CPU waits)**, and **overlapped `O_DIRECT` NVMe PLE prefetch with SSD APST keepalive**. Hides both PCIe MoE latency and SSD embedding latency behind useful cache warming.

5. **Design E — Reasoning-Native (`<think>`) Serving & Multi-Boundary Semantic Prefix Checkpointer**
   - **Target**: **`[Common]`** across all cloud, desktop, and mobile runtimes (`vLLM`, `SGLang`, `TRT-Edge`, `llama.cpp`, `MLX`, `LiteRT-LM`, `ExecuTorch`).
   - **Synthesis**: Adopt **Basalt's 4-boundary prefill checkpointing** (`root_at` pinned system/tools, `media_at` post-ViT tokens, `turn_at` pre-`<think>`/pre-effort history) + **in-sampler `thinking_temperature` $\to$ `temperature` transition** + **`answer-room` budget guard** + **zero-recompute `POST /v1/answer_now`** + **SASS/ISA-verified PDL/barrier static CI checker (`check_pdl_order.py`)**. Solves multi-turn `<think>` cache invalidation, runaway reasoning loops, and live user "answer now!" interrupts with zero wasted FLOPs.
