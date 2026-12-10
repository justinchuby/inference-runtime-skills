---
name: adaptive-speculative-decoding
description: Select, compress, budget, graph-stitch, and circuit-break speculative decoding across EAGLE-3/4, 1-pass DFlash2/Domino block diffusion, GPU DDTree pruning, context- and batch-priced survival budgets, and closed-loop EMA gating.
---

# Adaptive Speculative Decoding (`CAPE-Spec`)

## When to Use

Load this skill whenever building, tuning, or debugging speculative decoding, Multi-Token Prediction (MTP), or grammar-constrained fast-forwarding:

- **Autoregressive drafter (`EAGLE-3/4`) slows down** on moderate-entropy chat/reasoning (`AL` drops from `9+` on code to `~4`), where 8–12 serial draft steps dominate wall-clock round latency.
- **Fixed-width speculative trees collapse at long context (`-51%` at `121K`) or high concurrency (`-33%` at `c=256`)** because unshared KV reads or compute-bound target verify tiles explode.
- **Draft `lm_head` consumes excessive VRAM/bandwidth** on `128K–256K` vocabularies.
- **Host-device sync stalls (`~0.5 ms/round`)** between `[Draft -> Verify -> Extend]` or broken greedy acceptance on MoE targets.

Deep-dive matrices: [`references/drafter-and-controller-matrix.md`](references/drafter-and-controller-matrix.md) and [`docs/cross-pollination/speculative-and-hybrid-attention.md`](../../../docs/cross-pollination/speculative-and-hybrid-attention.md).

## Quantitative Crossovers & Equations

1. **Serial (`EAGLE-4`) vs 1-Pass Block-Diffusion (`DFlash2` / `Domino` + `DDTree`) Crossover**:
   $$\text{Choose DFlash2 + DDTree iff } \frac{\text{AL}_{\text{DFlash2}}}{T_{\text{draft,1-pass}} + T_{\text{verify}}(M_{\text{tree}})} > \frac{\text{AL}_{\text{EAGLE}}}{k \cdot T_{\text{draft,step}} + T_{\text{verify}}(M_{\text{tree}})}$$
   - **Code / Low-Entropy (`AL_EAGLE >= 6.5`)**: Serial feature-fused `EAGLE-4` wins (**6.04×**, `99.05 tok/s` on Qwen3.8-27B Thor, `AL=9.13`).
   - **Chat / Reasoning (`AL_EAGLE < 5.5`)**: 1-pass `DFlash2` (`9.75 ms` vs `23.81 ms` draft) + GPU `DDTree` wins by **+33%** (`62.95 vs 47.41 tok/s`, **3.86×**). Zero-VRAM fallback: 48-row boot-calibrated N-gram (`+15.6%`).

2. **Joint Batch-Compute & Context-KV Tree Budget (`vLLM #47808` × `TensorFold`)**:
   Size per-sequence verify budget $m_b^* \in [0, M_{\max}]$ using startup-profiled step latency and survival probabilities $c_{b,j}$ (double-buffered EMA $\alpha = 0.8$):
   $$m_b^* = \arg\max_{m \in [0, M_{\max}]} \frac{1 + \sum_{i=1}^m \prod_{j=1}^i c_{b,j}}{T_{\text{draft}}(m) + T_{\text{verify\_linear}}\!\left(B + \sum_{s=1}^B m_s\right) + T_{\text{verify\_kv}}(m, L_{\text{kv}, b})}$$
   - Shrinks `15 -> 3` nodes at $L_{\text{kv}} \ge 64\text{K}$ (turning `-51%` collapse at `121K` into **+6.17%**) and drops to $m_b^* = 0$ at $c \ge 128$ (eliminating `-33%` collapse on B300).

3. **Closed-Loop Wall-Clock Ratio-of-EMAs Circuit Breaker (`LiteRT-LM 952bf286`)**:
   $$\hat{C}_{\text{spec}} = \frac{\text{EMA}_{32}(\Delta t_{\text{round}})}{\text{EMA}_{32}(\Delta n_{\text{emitted}})} > 1.05 \cdot \hat{C}_{\text{plain}} \implies \text{Disable speculation; probe 4 steps every } \min(512, 64 \cdot 2^{n_{\text{fail}}}) \text{ steps.}$$

4. **Asymmetric KV Rewind Law (`mlx-lm dfd2d3e`)**:
   When $A$ of $D$ linear draft tokens are accepted: rewind **target KV** by $D - A$, and rewind **autoregressive draft KV** by $\max(D - A - 1, 0)$ (feeding `[draft[-1], bonus]` when $A = D$).

## Step-by-Step Optimization Recipe

1. **Run the speculative crossover & tree-budget advisor**:
   ```bash
   python skills/common/adaptive-speculative-decoding/scripts/spec_decode_advisor.py \
     --batch-size 1 --kv-len 32768 --mean-accept-rate 0.72 --draft-ms-serial 23.8 --draft-ms-onepass 9.75 --verify-base-ms 14.0
   ```
2. **Compress the drafter without losing acceptance (`affine4` + `64K` `d2t` map)**:
   - Quantize draft/MTP `lm_head` to **4-bit group-32 `affine4`** (`-65%` head bytes, **+16.4% decode**, `TensorFold`) and map draft output to the top **`64K` target tokens** (`1.04×` lossless speedup; **never `< 48K`**, `TRT-Edge f98267ff`).
   - Keep EAGLE-4 feature-fusion `fc` and DFlash's final decoder layer in **FP16/BF16** (`471d34d6`).
   - On chunked prefill where the drafter taps layers $\le L_{\text{tap}} < L_{\text{total}}$, exit non-final prompt chunks right after $L_{\text{tap}}$ (**-9.2% to -11.7% TTFT**, `TensorFold #2941`).
3. **Prune trees on-device (`DDTree`) & keep `T > 0` lanes batched**:
   - Run 2-stage GPU log-prob prefix pruning (`DDTree`) emitting a packed `[T_exec, ceil(S/32)]` ancestor bitmask directly into verify attention (`+3.5% to +36.8%` E2E for `+4–9%` verify cost).
   - Keep temperature-sampled (`T > 0`) lanes batched inside shared draft matmuls using per-lane `(seed, pos)` PRNG (**+15–24%**, `TensorFold`).
   - Mask unused padded verify slots `[M_valid .. T_exec)` to a self-attending valid dummy state so garbage positions never inject `NaN` into Softmax/RMSNorm (`TRT-Edge 23aa9e4d`).
4. **Stitch `[Draft -> Verify -> Extend]` with zero D2H sync & grammar jump-forward**:
   - Update `seq_lens`, paged KV block tables, and recurrent state indices via **in-graph GPU fixup kernels** (`SGLang #32219`, `#56601`) + `FutureMap` / `HandlesInput()` token relay.
   - Snapshot CFG/JSON parser stacks before speculation (`SGLang #49655`) and graft deterministic forced grammar substrings straight into the verify tree without running the drafter (`TRT-Edge 471d34d6`).
5. **Wrap with `MtpGatingPolicy` closed-loop probe breaker**:
   - Discard cold step `0`, require `min_samples = 16`, trip when $\hat{C}_{\text{spec}} > 1.05 \hat{C}_{\text{plain}}$, and re-sweep adaptive depth thresholds whenever verify kernels speed up.

### Reference `CAPE-Spec` Controller & Asymmetric KV Rewind

```python
class CapeSpecController:
    def __init__(self, plain_ms_per_tok: float, decay: float = 0.90):
        self.plain_ms = plain_ms_per_tok
        self.ema_dt, self.ema_dn = plain_ms_per_tok, 1.0
        self.samples, self.disabled_left, self.fail_streak = 0, 0, 0

    def on_round_end(self, dt_ms: float, emitted_tokens: int, is_warmup_step0: bool = False) -> bool:
        if is_warmup_step0:
            return True  # Never poison EMA with cold step-0 compile/page-in latency
        self.ema_dt = 0.90 * self.ema_dt + 0.10 * dt_ms
        self.ema_dn = 0.90 * self.ema_dn + 0.10 * max(1, emitted_tokens)
        self.samples += 1
        if self.samples >= 16 and (self.ema_dt / self.ema_dn) > 1.05 * self.plain_ms:
            self.fail_streak += 1
            self.disabled_left = min(512, 64 * (2 ** (self.fail_streak - 1)))
            return False
        self.fail_streak = 0
        return True

def rewind_asymmetric_kv(target_kv, draft_kv, drafted: int, accepted: int) -> None:
    target_kv.rewind(drafted - accepted)             # Target verified all D+1 positions
    draft_kv.rewind(max(drafted - accepted - 1, 0))  # Drafter skipped its final token's KV write
```

## Cross-Engine Evidence

| Runtime | Commit / PR | Mechanism | Measured Result |
| :--- | :--- | :--- | :--- |
| `TensorRT-Edge-LLM` | `471d34d6`, `23aa9e4d`, `f98267ff` | EAGLE-4 vs DFlash2+DDTree + `64K` draft vocab + Domino | **6.04×** code (`AL=9.13`), **3.86×** chat (`+33%` vs EAGLE-4), **18.97×** Domino |
| `TensorFold` | `b43b10f4`, `#2941` | `affine4` draft head + context-priced tree + chunk early-exit | **+16.4%** decode, **`121K` `-51% -> +6.17%`**, **-11.7%** TTFT |
| `vLLM` | `#47808`, `#52228`, `#52816` | Survival-product × profiled CUDA-graph cost + DFlash2 | Prevents **-33% collapse** at $c=256$; **+34.4%** at $c=32$ |
| `SGLang` | `#32219`, `#56601` | Zero-D2H 3-graph `[Draft->Verify->Extend]` Triton hooks | Eliminates **`~0.5 ms/round`** host sync seam |
| `LiteRT-LM` | `952bf286`, `c31744fe` | Ratio-of-EMAs probe circuit breaker + INT8 split `head_<i>` | Zero negative-speedup turns; **2.7–3×** faster MTP (**-415 MB RSS**) |

## Anti-Patterns & Reverted Traps

- **Draft vocab truncation to `32K` (`TRT-Edge f98267ff`)**: Crosses a sharp OOV cliff (`0.97×` net regression); stay at `>= 64K`.
- **Controller-coupled kernel speedup regression (`TensorFold #3305`)**: Making a 3–4 row verify kernel `+5.9%` faster shifted a time-based depth heuristic (`3.08 -> 2.98` tok/round) and **regressed 2-stream throughput by `-3.2%`**. Always re-profile controller cost tables after kernel changes.
- **Unordered atomic FP16 MoE scatter-add (`TRT-Edge 23aa9e4d`)**: Flips borderline greedy tokens between draft and verify, crushing `AL`; reduce MoE partials in deterministic `0..topK-1` FP32 order.
- **Draft `log_softmax` vs target raw logits mismatch (`TRT-Edge`)**: Silently biases rejection sampling; enforce explicit unit tests on the rejection sampler's probability-space contract.

## Verification Contract

1. Run `python skills/common/adaptive-speculative-decoding/scripts/spec_decode_advisor.py --self-test`.
2. Verify greedy `drafted == undrafted` exact `token_sha256` parity (`T = 0`) and KL $< 0.002$ distribution parity (`T = 1.0`).
3. Benchmark across **3 regimes**: short code (`4K`), moderate-entropy chat (`32K`), and long-context/high-batch (`128K` or `c >= 64`) confirming zero negative speedup (`>= 0.99×` plain decode worst-case via EMA circuit breaker).
