---
name: five-gate-verification-and-negative-results
description: Enforce the mandatory 5-Gate Optimization Verification Contract (ISA/PDL/spill audit -> isolated microbench -> teacher-forced dual cosine + norm-ratio gate -> cold/warm ABBA multi-stream serve -> signed receipt) and consult the cross-engine negative-result catalog before coding.
---

# Five-Gate Verification Contract & Master Negative-Result Catalog

## When to Use

Load this skill **before** attempting risky low-level optimizations (to avoid known dead-ends across 10 production engines) and **mandatorily before declaring any kernel, quantization, graph, or speculative optimization complete**:

- Validating a new CUDA/PTX/CuTe, Metal/NAX, HIP/WMMA, Vulkan/SPIR-V, SYCL, or ARM/NPU kernel.
- Checking numerical parity when quantized/recurrent errors compound across 30–100 layers or cancel out in cosine similarity alone.
- Auditing whether a warm microbenchmark speedup actually survives cold-DRAM multi-layer, multi-stream serving.

Deep-dive ledger: [`references/master-negative-result-ledger.md`](references/master-negative-result-ledger.md), [`docs/forensics/tensorfold.md`](../../../docs/forensics/tensorfold.md), and [`docs/cross-pollination/master-blueprint.md`](../../../docs/cross-pollination/master-blueprint.md).

## Quantitative Crossovers & Equations

1. **Gate 3 — Dual Teacher-Forced Accuracy Law (`TRT-Edge` × `TensorFold`)**:
   Cosine similarity alone is **scale-blind** (a kernel scaled by $2.0\times$ has $\cos = 1.0000$ yet explodes RMSNorm residuals and FP16/FP8 ranges!). Every kernel/quantization change must pass **both** metrics simultaneously on teacher-forced 4-layer and full-model hidden states $y$ vs reference $y_{\text{ref}}$:
   $$\cos(y, y_{\text{ref}}) = \frac{\langle y, y_{\text{ref}} \rangle}{\|y\|_2 \, \|y_{\text{ref}}\|_2} \ge \tau_{\cos}, \qquad \rho_{\text{norm}}(y, y_{\text{ref}}) = \frac{\|y\|_2}{\|y_{\text{ref}}\|_2} \in [1 - \epsilon_{\text{norm}},\, 1 + \epsilon_{\text{norm}}]$$
   - **Lossless kernel / graph rewrite**: $\tau_{\cos} = 0.9995$, $\epsilon_{\text{norm}} = 0.005$ (+ `token_sha256` exact match where deterministic).
   - **4-bit / FP8 / Neumann / `bf16_hi+lo` approximation**: $\tau_{\cos} = 0.9950$, $\epsilon_{\text{norm}} = 0.020$.
   - **MoE router boundary diagnostic**: If output logits diverge at greedy argmax while KV/recurrent state $\cos > 0.991$, the bug is an **expert router top-$k$ boundary flip** (`1-ULP` accumulation or non-deterministic `atomicAdd`), not attention corruption!

2. **Gate 4 — Interleaved ABBA Cold-Weight Serving Significance**:
   $$\text{Speedup}_{\text{ABBA}} = \frac{\text{median}(T_{A_1}, T_{A_2}, \dots)}{\text{median}(T_{B_1}, T_{B_2}, \dots)} > 1.015 \quad \text{with } 0 \text{ regressions across } \{1\text{-stream}, N\text{-stream}, \text{short}, \text{long}\}.$$
   Interleaving `A -> B -> B -> A` cancels thermal throttling and DVFS drift on laptops, phones, and GPUs.

## Step-by-Step Optimization Recipe

Execute all **5 Gates** in strict order — **stop immediately if any gate fails**:

1. **Gate 1 — Static ISA, Register-Spill & Memory-Ordering Audit**:
   - **CUDA (`ptxas` / `cuobjdump -sass`)**: Verify `0 bytes stack frame, 0 bytes spill stores/loads`; if PDL (`griddepcontrol`) is enabled, verify `griddepcontrol.wait` is actually emitted (not silently compiled out by missing `-DCUTLASS_ENABLE_GDC_FOR_SM100=1`, `FlashInfer #2780`) and **zero `LDG.E.CONSTANT` / `ld.global.nc` loads** hoist above `griddepcontrol.wait` (`TensorFold #3652`). Run `skills/platforms/cuda-nvidia/cuda-graphs-pdl-and-virtual-kv/scripts/audit_ptx_pdl_and_spills.py`.
   - **ROCm (`-Rpass-analysis=kernel-resource-usage`)**: Assert `VGPR_spill == 0` and occupancy meets target wave count (`llama.cpp #32365`).
   - **Metal & Vulkan**: Check `pipeline.maxTotalThreadsPerThreadgroup` on **both** fixed-register (`M1/M2 g13/g14`, `< 512` threads if $>64$ regs!) and Dynamic-Caching (`M3–M5 g15–g17`) GPUs (`mlx-core #4973`), and ban SPIR-V `SpecConstant` loop bounds that prevent scalarization (`llama.cpp`).
2. **Gate 2 — Roofline-Grounded Isolated Microbenchmark**:
   - Measure achieved `GB/s` (bandwidth-bound) or `TFLOPS` (compute-bound) across **both** warm-L2 and L2-flushed (rotating buffer `>= 2 * L2_size`) sweeps across all relevant $M$ buckets.
3. **Gate 3 — Dual Numerical Gate + Determinism Matrix (`dual_accuracy_gate.py`)**:
   ```bash
   python skills/common/five-gate-verification-and-negative-results/scripts/dual_accuracy_gate.py \
     --ref-json ref_hidden.json --cand-json cand_hidden.json --mode lossless
   ```
   - Also check the **5-invariant determinism contract** (`TensorFold`): `run 1 == run 2`, `solo == concurrent`, `fresh == resumed prefix`, `TP=1 == TP=k` (when symmetric wire rounding applies), and `drafted == undrafted` (`T=0`).
4. **Gate 4 — Cold/Warm Multi-Stream ABBA End-to-End Serving**:
   - Run interleaved `ABBA` full-model serving across `BS=1` and `BS=8..32` at both short (`4K`) and long (`32K–128K`) contexts. If speculative decoding is active, verify adaptive depth controllers did not shift into a slower operating point (`TensorFold #3305`).
5. **Gate 5 — Reproducible Receipt & Negative-Result Recording**:
   - Record commit SHA, exact hardware SKU (`SM120` vs `SM100`, `M2` vs `M5`, `gfx1151` vs `gfx1201`), compiler version, Gate 1–4 metrics, and log any failed/reverted hypotheses so future sessions never repeat them.

### Reference 5-Gate Execution Checklist

```bash
# Gate 1: Static ISA / spill / PDL ordering audit (0 spills, 0 hoisted LDG.E.CONSTANT)
python skills/platforms/cuda-nvidia/cuda-graphs-pdl-and-virtual-kv/scripts/audit_ptx_pdl_and_spills.py \
  --input build/kernel.ptx --require-pdl-wait

# Gate 2: Cold-L2 (rotating >= 2*L2 buffer) + Warm-L2 isolated kernel sweep across M={1,4,8,16,64,256}
# Gate 3: Teacher-forced 4-layer + full-model Dual Accuracy Gate (Cosine AND L2 Norm Ratio)
python skills/common/five-gate-verification-and-negative-results/scripts/dual_accuracy_gate.py \
  --ref-json artifacts/ref_4layer.json --cand-json artifacts/cand_4layer.json --mode quantized

# Gate 4: Interleaved A-B-B-A cold-weight multi-stream E2E serve + token_sha256 determinism check
# Gate 5: Commit receipt (SHA, GPU SKU, compiler, spill=0, cosine/norm, ABBA median speedup)
```

## Cross-Engine Evidence

| Runtime | Commit / PR | Caught Failure / Enforced Gate | Prevented Regression |
| :--- | :--- | :--- | :--- |
| `TensorFold` | `#3652`, `#1741`, `#3305`, `57805d5f` | 5-Gate Contract + SASS PDL check + ABBA receipts + 5 determinism invariants | Caught `ptxas` `__restrict__` PDL race, `-6.7%` warm-L2 tile mirage, `-3.2%` spec-controller shift, `-6.2%` RDNA4 1-ULP drift |
| `TensorRT-Edge-LLM` | `471d34d6`, `23aa9e4d` | 4-layer teacher-forced Cosine (`>0.995`) + Norm Ratio (`[0.98, 1.02]`) | Caught scale-drift bugs invisible to cosine similarity + `IQ2_XXS` BF16 double-rounding |
| `FlashInfer` | `#2716`, `#2780` | SM100 PTX `griddepcontrol.wait` emission audit | Caught silent no-op GDC macro compilation causing intermittent Blackwell races |
| `llama.cpp` | `#32365`, `#28551`, `#31913` | CI ROCm VGPR spill gate + Zipf MoE bench + `NaN` pool poison test | Prevented register-spill occupancy cliffs & `0.0 * NaN` hybrid state crashes |
| `LiteRT-LM` | `df33afed`, `952bf286` | `MAP_PRIVATE` COW page audit + empirical `ms/tok` EMA gate | Prevented silent prime-shape reversion & negative-speedup MTP turns |

## Anti-Patterns & Reverted Traps

Consult [`references/master-negative-result-ledger.md`](references/master-negative-result-ledger.md) before implementing any of these **12 seductive optimizations that failed in production**:
- Warm single-layer tile tuning (`-6.7%` multi-stream E2E).
- Un-gated Skip-Softmax on hybrid global attention (`-18%` LongBench).
- Fixed 15-node speculative trees at `121K` context (`-51%` tok/s) or `c=256` (`-33%` tok/s).
- `32K` draft vocabulary truncation (`0.97×` OOV cliff).
- `const __restrict__` on PDL-waited pointers (silent stale activation read).
- Single monolithic macOS `MTLResidencySet` (`56×` paging collapse) or Linux/Windows iGPU `mmap` (`2×` RAM OOM).
- Apple ANE column-split decode (`IOSurface` sync + FP16 drift slower than Metal GPU).
- `aarch64 nvcc` without `setarch -R` (`8–18%` ASLR register-allocation lottery!).

## Verification Contract

1. Run `python skills/common/five-gate-verification-and-negative-results/scripts/dual_accuracy_gate.py --self-test`.
2. Attach Gate 1–5 outputs (spill/PDL count = `0`, dual accuracy `PASS`, interleaved ABBA median delta) to every optimization PR or commit message.
