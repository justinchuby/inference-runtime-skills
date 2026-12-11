---
name: determinism-batch-invariance-and-autotuning
description: Enforce bitwise batch/speculative determinism via associative int32 split-K, fixed_split_size, and row-class canonical grids, calibrate cold-LLC autotuners (>3% gate, ROTATION_LAYERS>=4), and apply LUT-free ALU bit-unpacking.
surprise_score: 6.9
surprise_tier: 3
effectiveness_score: 4.3
effectiveness_tier: 1
---

# Determinism by Construction, Cold-Cache Autotuning & ALU Bit-Unpack Cookbook

## When to Use

Load this skill whenever building reproducible serving, speculative verification (`AL` parity), download/startup kernel autotuners, or sub-8-bit register dequantization inner loops:

- **Greedy outputs or speculative acceptance lengths (`AL`) drift between `BS=1`, `BS>1`, and draft-tree verify** due to batch-dependent Split-KV counts, unordered FP16 `atomicAdd`, or tile-shape switches.
- **Autotuned GEMM/MoE kernels win in startup microbenchmarks yet regress end-to-end `tok/s`** because tuning timed warm L2/LLC weights or accepted `< 1%` clock-jitter noise (`Magnitude` `ROTATION_LAYERS = 4`, `Strata` `> 3%` rule).
- **Quantized kernel tests fail arbitrary FP16 tolerances** without distinguishing bug-induced error from fundamental storage-bit quantization noise (`Magnitude` $\alpha = 8$ yardstick).
- **Shared-memory LUT dequantization (`FP4`, `INT4`, `TQ1`, `IQ4`, trellis) causes bank conflicts or register spills** where 2–4 pure-ALU bit-ops run conflict-free at full math-pipe throughput.

Deep-dive reference: [`references/determinism-tuning-and-bit-unpack-cookbook.md`](references/determinism-tuning-and-bit-unpack-cookbook.md), [`docs/forensics/tip-of-main-silent-baselines.md`](../../../docs/forensics/tip-of-main-silent-baselines.md), and [`docs/cross-pollination/wave3-14-runtime-synthesis.md`](../../../docs/cross-pollination/wave3-14-runtime-synthesis.md).

## Quantitative Crossovers & Equations

1. **Batch-Invariant Reduction Law (`TensorFold` × `FlashInfer` × `Basalt` × `SGLang`)**:
   IEEE-754 floating-point addition is non-associative: $(a \oplus b) \oplus c \ne a \oplus (b \oplus c)$. Bitwise invariance across solo, batched, and speculative verify (`f(x)[i] == f([x, y])[i]`) holds **if and only if**:
   - **Split-K GEMM**: Accumulate partials via **exact associative `int32` `atomicAdd`** (after factoring block scales) *or* reduce fixed-order workspace slices in a **last-arriver `atom.add.acq_rel.gpu` CTA epilogue** using explicit IEEE round-to-nearest-even (`__fadd_rn` / `__fmul_rn`, no compiler FMA contraction!).
   - **Split-KV Attention**: Fix chunk size `L_split = fixed_split_size` independent of active batch size $B$ (`FlashInfer`), and merge split `(m_s, l_s, O_s)` states in strict index order `s = 0 .. S-1`.
   - **Row-Class Dispatch (`Basalt` / `Magnitude`)**: Map each logical sub-problem (canonical prompt chunk vs decode row) to a batch-invariant kernel class; note that hybrid GPU+CPU out-of-core MoE breaks bitwise invariance the instant KV growth evicts a GPU expert onto a different ISA's CPU accumulator (`Basalt` boundary law).

2. **Storage-Resolution Accuracy Yardstick (`Magnitude` $p = 1/24,\ \alpha = 8$ × `Opus G2`)**:
   For uniform/codebook step $\Delta$ (`b` effective bits over dynamic range $R$), theoretical quantization noise RMS is $\sigma_{\text{storage}} = \Delta / \sqrt{12}$. Gate kernel fused/reordered implementations against:
   $$\text{RMS}(y_{\text{kernel}} - y_{\text{fp32\_dequant\_ref}}) \le \alpha \cdot \sigma_{\text{storage}}, \qquad \alpha \le 8.0$$
   Any kernel exceeding $8 \cdot \sigma_{\text{storage}}$ has an unpacking, scale-alignment, or accumulator bug—not benign quantization loss.

3. **Cold-LLC Autotuning Condition (`Magnitude ROTATION_LAYERS = 4` × `Strata > 3%` Gate)**:
   Let $B_{\text{op}}$ be weight bytes per invocation and $C_{\text{L2/LLC}}$ be last-level cache size. Autotuning reflects served decode iff the harness rotates across $K_{\text{rot}}$ distinct buffers:
   $$K_{\text{rot}} \ge \max\!\left(4,\ \left\lceil \frac{2 \cdot C_{\text{L2/LLC}}}{B_{\text{op}}} \right\rceil\right), \qquad \text{override analytical default iff } \frac{T_{\text{default}} - T_{\text{cand}}}{T_{\text{default}}} > 0.03$$

## Step-by-Step Optimization Recipe

1. **Enforce Determinism by Construction on Split-K, Attention, and MoE**:
   - Compile reduction epilogues with `-fmad=false` / explicit `__fadd_rn` so compiler FMA fusion never differs across tile specializations (`TensorFold`).
   - Use single-kernel `atom.add.acq_rel.gpu` arrival counters (`TensorFold`) to reduce Split-K partials in deterministic CTA index order without launching a second reduction kernel.
   - Enable `fixed_split_size` in Split-KV (`FlashInfer`) and fixed `0 .. top_k - 1` FP32 combine in MoE whenever serving greedy `temperature = 0`, audit logs, or speculative verification.
2. **Build Cold-Cache Row-Class Autotuners with Jitter Immunity**:
   - Key persistent tuning profiles by **hardware capability fingerprint + row-class bucket** (`M in {1, 2, 4, 8, 16, 32, 64, 128+}`, `N`, `K`, `qtype`) — never raw PCI device IDs (`Magnitude .seismic` capability `where`-clauses).
   - Rotate across `>= 4` cold weight buffers (`>= 2 * L2_bytes`), measure trimmed median `service_cost`, and commit a non-default kernel only if it beats the analytical model by **`> 3.0%`** (`Strata`).
3. **Replace Shared-Memory Dequant LUTs with Pure-ALU Bit-Unpack Idioms**:
   - **LUT-free `E2M1` (`NVFP4` / `MXFP4`)**: `uint16_t fp16_bits = ((code & 0x8) << 12) | ((code & 0x7) << 9);` then multiply by subnormal-adjusted FP16 scale (`0x6c00` bias fix on STQ/E2M1 so `code = 1` subnormals remain exact without branches!).
   - **Marlin `INT4 -> FP16x2` (`lop3 + magic sub`)**: `lop3.b32(q, 0x000f000f, 0x64006400, 0xEA)` followed by `hsub2(v, 0x64006400)` (`2` instructions per 2 weights; use `| 0x43004300u` on `uzu` `UINT8 -> FP32`).
   - **Pure-ALU Reversed-Tape Trellis (`uzu QtipGaussian`)**: Walk the LCG trellis state backward in registers using integer multiply-xorshift + Box-Muller polynomial instead of shared-memory codebook gathers (`0` bank conflicts).
   - **CPU SIMD 1-Cycle Unpacks (`llama.cpp`)**: Use AVX2 2-op `_mm256_sign_epi8(ones, mask)` for ternary `TQ1_0`/`TQ2_0` and ARM NEON 1-register `vqtbl1q_s8` for 16-entry non-linear `IQ4_NL` codebooks.

### Reference Single-Kernel Deterministic Split-K Epilogue & LUT-Free E2M1

```cpp
// 1. LUT-free branchless E2M1 -> IEEE FP16 bit-shift (multiply by pre-biased scale * 2^13):
__device__ __forceinline__ uint16_t unpack_e2m1_raw_fp16(uint8_t nibble) {
  return uint16_t(((nibble & 0x8u) << 12) | ((nibble & 0x7u) << 9));
}

// 2. Last-arriver deterministic Split-K reduction (zero 2nd kernel launch, exact RNE order):
__device__ void deterministic_splitk_epilogue(float* partials, int* lock, int tile_id, int split_idx, int k_splits, float val, float* out) {
  partials[tile_id * k_splits + split_idx] = val;
  __threadfence(); // Release partial write before atomic arrival increment
  if (atomicAdd(&lock[tile_id], 1) == k_splits - 1) {
    float acc = 0.0f;
    for (int s = 0; s < k_splits; ++s) acc = __fadd_rn(acc, partials[tile_id * k_splits + s]);
    out[tile_id] = acc;
    lock[tile_id] = 0;
  }
}
```

## Cross-Engine Evidence

| Runtime | Commit / Module | Mechanism | Measured Result |
| :--- | :--- | :--- | :--- |
| `TensorFold` | `splitk_det`, `ByteHinge`/`TFQ6` | `int32` / `acq_rel` RNE last-arriver Split-K + `setarch -R` build gate | Bit-exact `token_sha256` across cold/warm ABBA runs; `-1` launch/GEMM |
| `Basalt` | `row_class`, `STQ 0x6c00` | Canonical prompt/decode row-class grid + branchless E2M1 subnormal fix | Bitwise solo == batch == draft verify parity; zero LUT bank conflicts |
| `Magnitude` | `solver`, `ROTATION_LAYERS=4` | Cold-LLC rotating autotuner + capability `where`-clauses + $\alpha=8$ gate | Eliminates warm-L2 false tile wins across CUDA, Metal, and Vulkan 1.4 |
| `uzu` | `QtipGaussian`, `0x43004300u` | Reversed-tape pure-ALU trellis synthesis + magic-bias `UINT8` unpack | Full math-pipe trellis decode without shared-memory LUT pressure |
| `FlashInfer` & `SGLang` | `fixed_split_size`, det-mode | Batch-invariant Split-KV chunking + batch-major tile ordering | `0` greedy token divergence across dynamic continuous batch sizes `1..64` |

## Anti-Patterns & Reverted Traps

- **Never autotune LLM decode kernels by repeating 100 iterations on the same `[M, K] × [K, N]` buffer**: A `32 MiB` expert or projection fits inside Blackwell/RDNA/M-Max L2/SLC, picking wide tiles that regress **-20% to -40%** when full-model streaming evicts L2 every layer.
- **Never use unordered FP16/BF16 `atomicAdd` across Split-K CTAs or MoE experts**: CTA scheduling jitter flips 1-ULP mantissa bits, collapsing speculative `AL` reproducibility and breaking batch invariance.
- **Never key saved autotune caches solely by GPU marketing name or PCI ID**: Driver upgrades, power caps, and ECC/MIG modes shift occupancy; key by `(arch_caps, driver_ver, sm_count, shmem_per_sm, row_class)` (`Magnitude`).
- **Never use 16-entry `shared` memory LUTs for `4-bit` formats on warp-saturated GPUs when `lop3` or bit-shift works**: Shared-memory `lds` instructions contend with activation tiles and serialize on bank conflicts.

## Verification Contract

1. **Batch & Speculative Invariance Gate**: Assert bitwise-identical `token_sha256` (or `0.0` max abs logit diff) for request `0` when run at `BS=1`, `BS=7` (padded with random peers), and `W_verify=8` tree verify.
2. **Storage-Noise Yardstick Gate (`Opus G2`)**: Pass [`dual_accuracy_gate.py`](../../../skills/common/five-gate-verification-and-negative-results/scripts/dual_accuracy_gate.py) with `--storage-noise-rms` (`ratio <= 8.0`) on pure-ALU bit-unpacked kernels against an exact FP32 reference dequantizer.
3. **Cold-Rotation Autotuner Audit**: Verify tuning harness allocates `>= max(4 * weight_bytes, 2 * l2_cache_bytes)` rotating buffers and rejects `< 3%` marginal winners.
