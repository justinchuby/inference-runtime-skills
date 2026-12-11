---
name: kv-quantization-and-tail-accuracy
description: Compress KV caches safely to 2..8 bits via orthogonal Walsh-Hadamard rotation, asymmetric K8V4/K8V5 layouts, log2(v_scale) integer PV folding, vendor-gated FP8 dispatch, and long-context tail-KL accuracy gates.
surprise_score: 9.0
surprise_tier: 4
effectiveness_score: 8.3
effectiveness_tier: 4
---

# KV Cache Quantization, Orthogonal Rotation & Tail Accuracy

## When to Use

Load this skill whenever enabling sub-FP16 KV caches (`FP8`, `INT8`, `K8V4`, `K8V5`, `Q4`, `SealKV`, `TurboQuant`, `TQ4`) to shrink decode memory bandwidth or fit `128K–1M` context windows:

- **Naive `Q4_0` KV quantization degrades reasoning, code `pass@1`, or JSON tool calls** even when synthetic Needle-in-a-Haystack (`NIAH`) scores stay at `100%`.
- **Enabling `FP8` KV quantization speeds up NVIDIA Hopper/Blackwell by `2.5×` yet slows down AMD RDNA4 (`-17%`) or Apple M5 Max (`-12%`)** when the runtime lacks capability-gated KV format selection (`Strata`).
- **Per-block KV dequantization inside FlashAttention burns ALU/FMA pipes** or forces per-tile online-softmax rescaling overhead on every KV block.
- **Speculative rollback or chunked prefill corrupts quantized KV rings** when quantization lag $L_{\text{lag}} \le W_{\text{verify}}$.

Deep-dive reference: [`references/kv-quant-rotation-and-tail-gates.md`](references/kv-quant-rotation-and-tail-gates.md), [`docs/cross-pollination/wave3-14-runtime-synthesis.md`](../../../docs/cross-pollination/wave3-14-runtime-synthesis.md), and [`beyond-sota-composites.md`](../../../skills/router/references/beyond-sota-composites.md).

## Quantitative Crossovers & Equations

1. **Orthogonal Rotation Invariance & Outlier Smoothing (`llama.cpp #21038` × `Strata SealKV` × `uzu RHT` × `RustingStrata TurboQuant`)**:
   For orthogonal block-Hadamard / randomized Hadamard $H \in O(d)$ applied *after* RoPE to both $Q$ and $K$ (and $H$ to $V$, $H^T$ to attention output $O$):
   $$\langle H q,\ H k \rangle = q^T H^T H k = \langle q,\ k \rangle, \qquad \text{kurtosis}(H k) \to 3\ \text{(Gaussian)}$$
   Outlier channels spread across $\sqrt{d}$ coordinates, rescuing `4-bit` (`seal4`, `TQ4`) and `2-bit + 1-bit QJL` (`seal2`, `TurboQuant`) KV without per-model calibration.

2. **Key-Value Precision Asymmetry Law (`Strata k8v4` × `Basalt K8V5` × `Magnitude K8V4`)**:
   Key quantization errors $\epsilon_K$ enter $\text{softmax}((QK^T + Q\epsilon_K^T)/\sqrt{d})$ **exponentially**, whereas Value errors $\epsilon_V$ average **linearly** across attended tokens $\sum_j p_j \epsilon_{V,j}$.
   - **Default sub-8-bit point**: `K8V4` (`INT8/FP8` Keys + Hadamard-rotated `INT4` Values) saves **-23% to -25% VRAM vs INT8 KV** while avoiding the `Q4_0` Key perplexity cliff.

3. **Vendor-Opposite `FP8` KV Hardware Gate (`Strata` × `Opus B4`)**:
   $$\text{Use } \texttt{FP8\_E4M3} \text{ KV iff } T_{\text{unpack\_fp8}} < \frac{\Delta B_{\text{kv}}}{\text{BW}_{\text{dram}}}$$
   - **CUDA (`SM89/90/100/120`)**: Hardware `cvt.rn.f16x2.e4m3x2` / TMA FP8 $\implies$ **+150% (`2.5×`)** long-context speedup.
   - **AMD RDNA4 (`gfx1201`) & Apple M-series (`M1–M5`)**: Software bit-shift / LUT unpack inside tight decode attention loops $\implies$ **-17% on RX 9070 XT** and **-12% on M5 Max** vs `FP16` or integer `RHT-INT8` / `K8V4`!

4. **`log2(v_scale)` Logit Absorption & Lazy FA-4 Rescaling (`uzu`)**:
   Fold per-token Value scale $s_{V,j}$ into attention score logits before `exp2`:
   $$s_{V,j} \cdot 2^{\ell_j - m} = 2^{(\ell_j + \log_2 s_{V,j}) - m}$$
   Now $P \cdot V$ runs as **pure unsigned integer `UINT8 × UINT8` MMA** (`igemm16x16x16` / `dp4a`), and deferring online-softmax rescaling until $\Delta m > 8.0$ `log2` units eliminates **90% of accumulator rescales**.

## Step-by-Step Optimization Recipe

1. **Gate KV format by `(vendor, arch, model_sharing)` — never hardcode global `FP8`**:
   - Route NVIDIA `SM89+` to `FP8` or `NVFP4`/`K8V4`; route Apple Metal 4 to `RHT-INT8` (`log2(v_scale)` integer $PV$) or `TQ4`/`FP16`; route AMD RDNA3/4 to `FP16` or `K8V4` (`dp4a`/`v_perm_b32`).
   - On architectures with `attention_k_eq_v` (`Gemma 4` upper global layers), store **unrotated `V` only** and alias `K` directly to `V` (**2× lossless KV reduction**, `Basalt` / `mlx-lm 1db7dd6`).
2. **Apply post-RoPE orthogonal Walsh-Hadamard rotation + deferred FP16 ring**:
   - Fuse block-`64`/`128` FWHT into the RoPE + KV-write kernel (`llama.cpp #21038`, `Strata SealKV`).
   - Keep the newest $L_{\text{lag}}$ tokens in an unquantized `FP16` ring with strict invariant **`L_lag > W_spec_verify`** (e.g., `L_lag = 32` for `W_verify <= 16`, `Strata SealKV`) so speculative token rejections rewind `FP16` slots without re-quantizing or accumulating drift.
3. **Eliminate per-step decode dequantization via weight absorption or integer `PV`**:
   - **Zero-decode affine fold (`Magnitude absorb_affine`)**: Absorb static channel-wise KV affine scales/offsets into $W_Q$ and $W_O$ at model load (`0` decode FMA overhead).
   - **Bit-exact symmetric `Q4` tie-breaking (`Basalt kv_q4.cu`)**: Quantize `4-bit` KV with deterministic signed-argmax tie-breaking `(q > best) || (q == best && sgn < best_sgn)` so batch-invariant tests never flip LSBs on half-way values.
4. **Enforce Opus Tail-Accuracy Gate `G3` (never ship on NIAH alone)**:
   - Validate every sub-8-bit KV format on **long-document token-level `KL(p_fp16 || p_quant)` p99** (`<= 5e-3`), multi-hop `RULER` (`>= 32K`), structured JSON tool-call exact match, and code `pass@1`.

### Reference `log2(v_scale)` Absorption, 1-Bit `QJL` Residual & Deferred Ring Invariant

```cpp
// 1. uzu + Strata SealKV: recent FP16 ring (lag > W_verify) + integer UINT8 PV score fold
inline float absorb_v_scale_into_score_log2(float qk_dot, float log2_scale_inv_sqrt_d, float log2_v_scale_j) {
  return fmaf(qk_dot, log2_scale_inv_sqrt_d, log2_v_scale_j); // Folds v_scale_j into 2^(score - m)!
}

// 2. RustingStrata TurboQuant 1-bit QJL inner-product residual correction (unbiased 2-bit/4-bit K):
inline float qjl_residual_dot(uint64_t q_proj_bits, uint64_t k_sign_bits, float q_norm, float r_k_norm) {
  int agree = 64 - 2 * __builtin_popcountll(q_proj_bits ^ k_sign_bits);
  return (1.25331414f / 64.0f) * q_norm * r_k_norm * float(agree); // sqrt(pi/2)/m * ||q|| * ||r_k|| * <S q, sign(S r_k)>
}

// 3. Deterministic signed-argmax Q4 tie-breaker (Basalt kv_q4.cu) + speculative ring guard:
static_assert(SEAL_KV_FP16_LAG >= 2 * MAX_SPEC_VERIFY_TOKENS,
              "FP16 ring lag must exceed speculative verify window so rollback never touches quantized pages");
```

## Cross-Engine Evidence

| Runtime | Commit / Module | Mechanism | Measured Result |
| :--- | :--- | :--- | :--- |
| `uzu` | `attention/rht_int8`, `fa4` | Post-RoPE RHT-INT8 + `log2(v_scale)` `UINT8×UINT8` $PV$ + `8.0`-log2 lazy rescale | **2×** KV BW cut + integer tensor-core $PV$ + **-90%** softmax rescales |
| `Strata` & `RustingStrata` | `SealKV`, `TurboQuant`, capability KV router | `seal4`/`seal2` (`lag=32`), `WHT-128+QJL`, vendor-gated `FP8` vs `FP16`/`k8v4` | **+150%** CUDA `FP8`; avoids **-17% RDNA4** & **-12% M5 Max** regressions |
| `Basalt` | `kv_q4.cu`, `attention_k_eq_v` | `920 B/tok` 3-format (`Q8/Q4/V-only`) + Gemma 4 unrotated V-only | **`1M` context in `< 1 GiB` VRAM**; **2×** lossless `K==V` savings |
| `Magnitude` | `absorb_affine`, `K8V4` | Load-time $W_Q/W_O$ affine scale fold + INT8-K / rotated INT4-V | Zero decode dequantization instructions; near-FP16 reasoning accuracy |
| `ExecuTorch` & `llama.cpp` | `#19866` (`TQ4`), `#21038` (WHT) | 4-bit codebook + L2-norm `TQ4` & block Walsh-Hadamard KV rotation | `64K` context on laptop/mobile with `< 3%` PPL delta vs catastrophic raw Q4 |

## Anti-Patterns & Reverted Traps

- **Never validate `4-bit` KV caches using single-needle NIAH alone (`Opus B4`)**: Unrotated or poorly scaled `Q4` KV passes `100%` NIAH (one dominant attention spike survives noise) while suffering **+8–12% perplexity degradation** and broken multi-hop/JSON tool arguments.
- **Never apply Hadamard rotation to shared `K==V` layers (`Basalt`)**: Rotating `K` on `attention_k_eq_v` layers breaks raw `V` readout unless un-rotated on `O`, destroying the zero-cost `V`-only aliasing win.
- **Never dispatch `FP8` KV blindly on RDNA4 or Apple Silicon**: Without native hardware FP8 unpack in the attention inner loop, bit-manipulation instructions cost more than the `2×` DRAM savings (`-17%` RX 9070 XT, `-12%` M5 Max).
- **Never quantize the active speculative verification tail (`lag <= W_verify`)**: Quantizing tokens before verification settles forces lossy re-writes or stale KV scales after draft rejection.

## Verification Contract

1. **Tail-KL & Multi-Hop Gate (`Opus G3`)**: Run [`dual_accuracy_gate.py`](../../../skills/common/five-gate-verification-and-negative-results/scripts/dual_accuracy_gate.py) with `--tier quantized --kl-p99 0.005` on `>= 32K`-token teacher-forced traces, plus verify `< 1.0%` drop on multi-hop `RULER` and `< 0.5%` drop on JSON schema / code `pass@1`.
2. **Backend Speedup Gate**: Measure cold-L2 ABBA decode latency at `L = 4K, 32K, 128K` on the target GPU/SoC and assert KV quantization beats `FP16` KV (`> 1.05×` throughput or enables otherwise-OOM context).
3. **Speculative Rollback Invariant**: Fuzz random accept lengths `1..W_verify` across `lag`-ring wraparound boundaries and assert bit-exact hidden-state parity against `W_verify = 1` greedy decode.
