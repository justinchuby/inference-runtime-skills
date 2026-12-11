---
name: adaptive-speculative-decoding
description: Select, compress, budget, graph-stitch, and circuit-break speculative decoding across EAGLE-3/4, 1-pass DFlash2/Domino block diffusion, GPU DDTree pruning, context- and batch-priced survival budgets, and closed-loop EMA gating.
surprise_score: 7.7
surprise_tier: 3
effectiveness_score: 8.9
effectiveness_tier: 4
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

> *Note (`Opus B11`)*: Specific `ms` and `AL` examples below are SKU-tagged (`calibrate:` on your target GPU/UMA via startup sweep or `spec_decode_advisor.py`).

1. **Serial (`EAGLE-4`/`DFly2`) vs 1-Pass Block-Diffusion (`DFlash2`/`DSpark`/`DMTP` + `DDTree`) Crossover**:
   $$\text{Choose 1-pass iff } \frac{\text{AL}_{\text{1-pass}}}{T_{\text{draft,1-pass}} + T_{\text{verify}}(M_{\text{tree}})} > \frac{\text{AL}_{\text{serial}}}{k \cdot T_{\text{draft,step}} + T_{\text{verify}}(M_{\text{tree}})}$$
   - **Code / Low-Entropy (`calibrate: AL >= 6.5` on Thor/Blackwell)**: Serial `EAGLE-4` or `Strata DFly2` (`0.8B` self-recurrent anchor-conditioned head) wins (**6.04×** on Qwen3.8-27B Thor).
   - **Chat / Reasoning (`calibrate: AL < 5.5`)**: 1-pass `DFlash2` (`9.75 ms` vs `23.81 ms` on Thor, **+33%**), `Strata DSpark` (cross-attention tap of `[3,12,21,30,39]` + adaptive `ConfidenceHead`), or `Basalt DMTP` (reusing native MTP layer in parallel on `[A, T1, MASK*6]` with zero extra weights, `AL=2.87`, **1.92×**!).
   - **Zero-Weight Fallbacks**: `Strata LiLiCorr` rank-16 bonus projector (`< 1 MB`) or 48-row N-gram (`+15.6%`).

2. **Out-of-Core MoE Speculative Expert-Union Equation (`Opus B1, D11`)**:
   Evaluating $m$ tree candidates on an $E$-expert top-$k$ MoE activates a coupon-collector union of unique experts:
   $$U(m) = E \left(1 - \left(1 - \frac{k}{E}\right)^m\right), \qquad \text{Speedup}(m) = \frac{\text{AL}(m) \cdot T_1}{T_{\text{draft}}(m) + T_c(m) + L_{\text{MoE}} \cdot \tau_{\text{miss}} \cdot \mu_m \cdot U(m)} > 1$$
   On `Qwen3.5-397B` ($E=512, k=10$): $U(1)=10$ vs $U(16) \approx 140$ (`14×` NVMe/PCIe miss amplification!). Cap $m \le 2..4$ or disable speculation whenever $\mu_m > 0.05$ (`spec_decode_advisor.py --num-experts 512 --top-k 10 --expert-miss-rate 0.15 --expert-miss-ms 0.08`).

3. **Joint Batch-Compute, Context-KV & Closed-Loop EMA Circuit Breaker (`vLLM #47808` × `TensorFold` × `LiteRT-LM 952bf286`)**:
   Shrinks `15 -> 3` nodes at $L_{\text{kv}} \ge 64\text{K}$ (`-51% -> +6.17%`) and $m=0$ at $c \ge 128$; trips when $\text{EMA}_{32}(\Delta t)/\text{EMA}_{32}(\Delta n) > 1.05 \cdot \hat{C}_{\text{plain}}$.

4. **Asymmetric KV Rewind (`mlx-lm dfd2d3e`) & Coupled Gumbel-Max (`Strata`)**:
   Rewind target KV by $D - A$ and autoregressive draft KV by $\max(D - A - 1, 0)$. At $T > 0$, share deterministic token-keyed Gumbel noise `hash(seed, step, token_id)` (`CoupledDraft`) across draft and target to lift $T>0$ acceptance above independent Neumann rejection!

## Step-by-Step Optimization Recipe

1. **Run the speculative crossover & tree-budget advisor**:
   ```bash
   python skills/common/adaptive-speculative-decoding/scripts/spec_decode_advisor.py \
     --batch-size 1 --kv-len 32768 --mean-accept-rate 0.72 --draft-ms-serial 23.8 --draft-ms-onepass 9.75 --verify-base-ms 14.0
   ```
2. **Compress `lm_head` via Exact 2-Stage Readout (`q2g64` / `vhead_bitplane`) or `64K` `d2t` Map**:
   - On `248K–256K` vocabs (`Qwen3.5`), run a **2-stage coarse-to-fine readout**: `Basalt q2g64` (`Q2` scan $\to$ exact `BF16` top-`256`, **`0.51 ms -> 0.08 ms`, `6.4×`**, `100%` argmax match) or `Strata vhead_bitplane` (`1.5 µs` MSB seed pass $\to$ full weights on `~0.6%` survivors), or map draft `lm_head` to top **`64K` target tokens** (`affine4`, **never `< 48K`**, `TRT-Edge f98267ff`).
   - Keep EAGLE-4 `fc` and DFlash's final decoder layer in **FP16/BF16**, and early-exit non-final prompt chunks at $L_{\text{tap}}$ (**-11.7% TTFT**, `TensorFold #2941`).
3. **Prune trees on-device (`DDTree` + Euler-tour `dead_until` grammar skip)**:
   - Run 2-stage GPU log-prob pruning (`DDTree`) emitting packed `[T_exec, ceil(S/32)]` ancestor masks; when grammar rejects node $i$, set `i = dead_until[i]` via precomputed Euler-tour subtree bounds (`uzu`, $O(1)$ dead-branch skip) and mask unused verify slots to a self-attending dummy state (`TRT-Edge 23aa9e4d`).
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
