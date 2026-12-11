---
name: metal-simdgroup-nax-and-quant-kernels
description: Optimize Apple Silicon Metal kernels across M1-M6 (g13-g18) via 4-stage qmv/qmv_mma/splitk/qmm_int_nax dispatch, [64, 4E) MoE sort guards + MoeMega, >=64B BypassL1L2 streaming, RHT-INT8 log2(v_scale) KV SDPA, and 512B F8_E4M3 LUTs.
surprise_score: 9.8
surprise_tier: 4
effectiveness_score: 7.9
effectiveness_tier: 3
---

# Apple Silicon Metal SIMDGroup, M5/M6 NAX & Quantization Kernels

## When to Use

Load this skill whenever writing or tuning `.metal` shaders (`MSL`) or `.ll` AIR kernels on macOS / iOS Apple Silicon (`M1–M6` `g13–g18`, `A17–A19`) across `MLX`, `llama.cpp`, `uzu`, `TensorFold`, `Strata`, or `ExecuTorch` (complements [m-regime-matmul-and-quant-ladders](../../../skills/common/m-regime-matmul-and-quant-ladders/SKILL.md), [kv-quantization-and-tail-accuracy](../../../skills/common/kv-quantization-and-tail-accuracy/SKILL.md), and [moe-routing-and-out-of-core-streaming](../../../skills/common/moe-routing-and-out-of-core-streaming/SKILL.md)):

- **Speculative verify / MTP / small-batch (`M = 3..32`) falls into an occupancy valley** between `qmv` vector dots and `32×64` / `64×64` matrix tiles (`qmv_mma` caps at **`M <= 16`** on every `g13..g18` SKU, while `get_qmv_batch_limit` reaches `12..33`).
- **MoE routing at `B * L * k in [64, 4E)` regresses** because token sorting runs (`>= 64`) while `GatherQMM` still falls back to `gather_qmv` (`< 4E` rows/expert).
- **Quantized-KV attention regresses vs FP16 KV on Metal** (`mlx-lm` 3-launch `[B, Hq, qL, kL]` materialization) or **`NAX` `fgemm16x16x16` 10-bit TF32 truncation** introduces systematic negative bias on non-negative softmax $P \cdot V$.
- **`BypassL1L2=3` streaming loads suffer `2–4×` LSU sector amplification**, `M1/M2` (`g13/g14`) spills registers under `M3–M6` unroll factors, or bitwise `F8_E4M3` emulation bottlenecks prefill.

Deep-dive reference: [references/apple-gpu-generations-and-msl-rules.md](references/apple-gpu-generations-and-msl-rules.md), [mlx-and-metal-fastpath-and-effectiveness.md](../../../docs/forensics/mlx-and-metal-fastpath-and-effectiveness.md), and [mlx-metal-moe-and-multimodal-synthesis.md](../../../docs/cross-pollination/mlx-metal-moe-and-multimodal-synthesis.md).

## Quantitative Crossovers & Equations

1. **4-Stage `g13..g18` Quantized Linear Dispatch (`mlx-core quantized.cpp:89–745, 2467`)**:
   - **`qmv_mma` / `qmv_nax` (`M <= 16` non-batched ONLY)**: Requires `K % 128 == 0`, 16B weight alignment, `min_rows = 3` (`g13/g14` non-Ultra affine), `4` (Ultra/`g15+` affine or NAX 4-bit), or `6` (FP/non-4b NAX), plus size gates `N*K >= 2^21` (`g13/g14`), `2^20` (`g15+` affine), `2^22` (non-NAX FP), or `N,K >= 4096` (Ultra) -> **`2.89×`** at `M=8` (M2 Pro) and **`2.0–2.1×`** at `M=16` FP4 (M5 Max).
   - **Vector ceiling $M_{\text{vec}}(g, \text{size}, K, N)$ (`(<=2048, <=4096, >4096)`)**: Ultra `32 / 18 / 12`; `g17+` `33 / 25 / 13`; `g15–16` `13 / 15 / 13`; `g13–14` `14 / 10 / 7(g13s)-or-6`. Bridge `M in [17, M_vec)` on `g17+` via `qmm_splitk_nax` (`M >= 8`, `M*N >= 16384`, `2*tiles <= 256`).
   - **Public MPP INT8 `qmm_int_nax` (`mlx-core #5072`)**: `execution_simdgroups<4>()` `matmul2d<int32_t>` for `M >= 32`, affine `{4,6,8}`-bit, `gs >= 64`, `K,N % 64 == 0`, and `2 * (N/64) * ceil(M/64) >= 3 * N_cores` -> **`1.3–1.9×`** (`1.5–1.9×` vs Steel).

2. **MoE `[64, 4E)` Sort Dead Zone & Persistent `MoeMega` (`mlx-lm moe.py` × `uzu mega.rs`)**:
   $$\text{Dead Zone}: 64 \le B \cdot L \cdot k < 4E \quad (\text{e.g. } E=256 \implies [64, 1024): \text{pays argsort+unsort while running } \texttt{gather\_qmv}!)$$
   Skip `argsort` whenever $B \cdot L \cdot k < 4E$, or run single-dispatch grid-barrier `MoeMega` (`Apple9` `g15+` Dynamic Caching, `batch <= 32`, `-70%` MoE launch overhead). Sorted NAX `BM=32, BN=64` yields **`1.17–1.46×`** on Metal (`#4853`'s `2.3–3.8×` was CUDA).

3. **`BypassL1L2=3` Sector Law & `NAX` TF32 `log2(v_scale)` Integer `PV` (`uzu`, `mlx-core`)**:
   - `BypassL1L2 = 3` (`llvm.agx3.load.with.cachectl` on **`Apple9` / `M3` `g15+`**, hitting SLC; `__builtin_nontemporal_load` on `M1/M2`) requires **`>= 64 B` contiguous sector reads** and **`>= 320 KiB`** in-flight bytes; sub-`64 B` strided gathers suffer **`2–4×` sector amplification**.
   - `NAX` `fgemm16x16x16` truncates FP32/BF16 inputs to **10-bit TF32** (round-toward-zero), biasing $P \cdot V \ge 0$ downward across long contexts. Fold `log2(v_scale)` into base-2 online-softmax scores (`8.0`-unit lazy rescale) and execute $P \cdot V$ via exact unsigned `uint8_t` `[0..255]` `igemm16x16x16`.

4. **512B Threadgroup `F8_E4M3` LUT vs Software KV FP8 (`llama.cpp #33533`, `8fe6fb6`, `Strata #6983`)**:
   Staging `threadgroup half shared_lut[256]` (`512 B`, zero bank conflicts) yields **`+30.8%`** on M2 Ultra (`13.65 -> 17.85 TFLOP/s`) and **`+5.2%`** on M5 Max (`35.09 -> 36.90 TFLOP/s`) in isolated matmuls (`8fe6fb6`), while `#33533`'s `75.6×` (`4.5 -> ~340 tok/s`) came from eliminating `290 -> 2` CPU-fallback graph splits. Conversely, software bitwise `E4M3` on **KV decode** costs **`-10% to -12%`** on M5 Max (`Strata #6983`) — trade it only for `2×` KV capacity.

## Step-by-Step Optimization Recipe

1. **Specialize `g13/g14` Static Regs vs `g15+` Dynamic Caching vs `g17/g18` NAX / `.ll` AIR**:
   - Gate `g13/g14` (`M1/M2`) to `UNROLL=1`, `NR0=2`, and `GQA vector rows <= 8` (`<= 32` on `g15+`, `sdpa_vector.h:975`); gate NAX on **`OS >= 26.2`** and `gen >= 17` (Mac) or `gen >= 18` (phone, `device.cpp:178`).
   - Prefer public MPP `qmm_int_nax` (`M >= 32`) first; drop to build-time `.ll` AIR (`@llvm.agx3.simdgroup.igemm16x16x16[.fp]`, M6 `g18` dual-issue `igemm8x16x16`, and `yield_simdgroup(1)` inside grid-barrier spin loops, `uzu mega.h:24,78`) only for `M < 32`, `gs = 32`, or fused `I32->F32` scale epilogues.
2. **Eliminate the `[64, 4E)` MoE Sort Gap & Gate `BypassL1L2` Strictly on `>= 64 B` Streams**:
   - Couple upper-layer token sorting directly to the `GatherQMM` matrix threshold (`rows >= max(64, 4 * E)`), or fuse routing + `up/gate/down` into persistent `MoeMega` (`g15+`, `batch <= 32`).
   - Apply `BypassL1L2=3` **only** to cold `>= 64 B` contiguous expert/KV streams exceeding `320 KiB`; keep reused `< 64 B` tiles `Cached` (or `BypassL1` on `g15+`).
3. **Fuse Quantized-KV Online-Softmax SDPA & Absorb `log2(v_scale)`**:
   - Never fall back to 3-launch quantized `Q @ K^T -> softmax -> P @ V` (`O(B * Hq * qL * kL)` DRAM materialization in `mlx-lm`). Fuse blockwise dequantization (`qmul = H_q / H_kv` shared in threadgroup SRAM + 2-pass FlashDecode when `B * H_kv < 2 * N_cores` and `L_kv >= 1024`) or `RHT-INT8` `QK^T` + `log2(v_scale)` `UINT8` `igemm` $PV$.
4. **Neumann GDN Inverse (`mlx-core #5074`) & Double `threadgroup_barrier` (`llama.cpp #32461`)**:
   - Compute chunk-32 $(I+A)^{-1} = (I-A)(I+A^2)(I+A^4)(I+A^8)(I+A^{16})$ (`64 -> 8` regs/thread), and guard every reused `threadgroup` union (`512B` `F8_E4M3` LUT $\leftrightarrow$ reduction scratch) with `threadgroup_barrier(mem_threadgroup)` **both after Stage-1 reads and after Stage-2 writes**.

### Reference `512B` Threadgroup `F8_E4M3` LUT & `>=64B` Streaming Guard

```metal
kernel void dequant_f8_e4m3_qmm_tile(
    device const uint4* w_fp8_64b [[buffer(0)]],    // 16B/lane * 4 lanes = >=64B contiguous sector!
    constant half* global_e4m3_table [[buffer(1)]], // 256-entry table (+30.8% M2U, +5.2% M5 Max)
    threadgroup half shared_lut[256],               // 512B SRAM LUT (zero bank conflict)
    uint tid [[thread_index_in_threadgroup]]) {
  if (tid < 256) shared_lut[tid] = global_e4m3_table[tid];
  threadgroup_barrier(mem_threadgroup);             // Mandatory full-TG barrier before reads!
  uint4 v = w_fp8_64b[tid];                         // Never BypassL1L2 on <64B strided loads (2-4x amp)
  half4 w0 = half4(shared_lut[v.x & 0xFF], shared_lut[(v.x >> 8) & 0xFF],
                   shared_lut[(v.x >> 16) & 0xFF], shared_lut[v.x >> 24]);
  threadgroup_barrier(mem_threadgroup);             // Mandatory barrier before aliasing shared_lut!
  (void)w0;
}
```

## Cross-Engine Evidence

| Runtime | Commit / PR | Mechanism | Measured Result |
| :--- | :--- | :--- | :--- |
| `mlx-core` | `#4787`, `#5072`, `#4046`, `#5074` | `qmv_mma`/`qmv_nax` (`M<=16`), MPP `qmm_int_nax`, NAX Steel, Neumann GDN | **2.89×** `M=8`; **1.3–1.9×** INT8 NAX; **3.3–4.5×** M5 PP; `8×` fewer GDN regs |
| `uzu` | `cache_control.h`, `mega.rs`, `attention.metal` | `Apple9+` `BypassL1L2=3` (`>=64B`), `MoeMega`, `.ll` `igemm` + `log2(v_scale)` PV | **`-70%`** MoE launch overhead (`batch<=32`); zero NAX TF32 PV truncation bias |
| `llama.cpp` | `#33533`, `8fe6fb6`, `#32461` | FP8 native graph (`290->2` splits) + `512B` `F8_E4M3` LUT + TG barrier fix | **75.6×** PP vs CPU fallback; **+30.8%** M2U / **+5.2%** M5 Max isolated LUT |
| `ExecuTorch` & `Strata` | `#26183`, `#6983` | Metal SIMDGroup INT4 `weight_int4pack_mm` (`M<=16`); software `E4M3` KV tradeoff | **+26.3–31.6%** M2 Ultra decode; `2×` KV capacity at `-10% to -12%` M5 Max decode |

## Anti-Patterns & Reverted Traps

- **Sorting MoE tokens at `B * L * k >= 64` when `GatherQMM` requires `B * L * k >= 4E` (`mlx-lm moe.py`)**: Pays two full routing passes over `[64, 1024)` at `E = 256` while still executing unsorted-speed `gather_qmv`.
- **Unfused 3-launch quantized-KV attention (`mlx-lm quantized_kv_cache`) or uncompensated NAX `fgemm` $PV$**: Materializing `[B, Hq, qL, kL]` makes quantized KV slower than FP16 KV; NAX 10-bit TF32 truncation biases $P \cdot V$ negative at long context.
- **Enabling `BypassL1L2=3` on `< 64 B` strided gathers or `< 320 KiB` working sets (`uzu`)**: Amplifies memory-sector traffic by **`2–4×`** and bypasses hot L2 reuse.
- **Using `simdgroup_barrier` across multi-simdgroup `threadgroup` scratch reuse (`llama.cpp #32461`) or applying `M4/M5` unrolls to `M1/M2` (`mlx-core #4973`)**: Causes silent warp-race corruption or fixed-register spills.

## Verification Contract

1. Run the bundled Apple Silicon / Metal / MLX + UMA advisor (`78/78` self-tests) to verify `g13..g18` dense/MoE routing, `[64, 4E)` mismatch windows, and `BypassL1L2` `64 B` sector amplification:
   ```bash
   python skills/platforms/apple-silicon-metal/metal-simdgroup-nax-and-quant-kernels/scripts/apple_metal_mlx_and_uma_advisor.py --self-test
   python skills/platforms/apple-silicon-metal/metal-simdgroup-nax-and-quant-kernels/scripts/apple_metal_mlx_and_uma_advisor.py \
     matmul-moe --chip m5max --M 8 --experts 256 --topk 8 --batch 16 --contiguous-bytes 256 --json
   ```
2. Compile offline for both `applegpu_g13s` and `applegpu_g17s` (`0` stack spill bytes, `threadsPerThreadgroup <= maxTotalThreadsPerThreadgroup`) and run `MTL_SHADER_VALIDATION=1` across 100 multi-SG iterations.
3. Enforce Gate `G13` and `dual_accuracy_gate.py --tier quantized` in [five-gate-verification-and-negative-results](../../../skills/common/five-gate-verification-and-negative-results/SKILL.md) (checking signed mean output drift on NAX `PV` at `>= 32K` context).

