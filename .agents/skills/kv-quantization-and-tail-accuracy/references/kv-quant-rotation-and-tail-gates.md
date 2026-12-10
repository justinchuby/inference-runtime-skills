# KV Quantization, Orthogonal Rotation & Tail-Accuracy Matrix

## 1. Cross-Engine KV Compression Schemes

| Engine | Format Name | Key Representation | Value Representation | Rotation / Outlier Guard | Hardware Target |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `uzu` | `RHT-INT8` + FA-4 | `INT8` post-RoPE RHT | `UINT8` + `log2(v_scale)` in score | Randomized Hadamard (`RHT`) | Apple Metal 4 (`igemm16x16x16`), Vulkan |
| `Strata` | `SealKV` (`seal4`, `seal2`) + `k8v4` | Rotated `4b`/`2b` or `INT8` (`k8v4`) | Rotated `4b`/`2b` (`lag=32` FP16 ring) | Block Walsh-Hadamard + recent FP16 ring | CUDA, ROCm, Metal, SYCL |
| `RustingStrata` | `TurboQuant` | `WHT-128` + `1-bit QJL` residual | `WHT-128` `4-bit` | `128`-dim Hadamard + Johnson-Lindenstrauss sign sketch | Vulkan `coopmat`, CUDA |
| `Magnitude` | `K8V4` (`absorb_affine`) | `INT8` (affine folded into $W_Q$) | Rotated `INT4` (folded into $W_O$) | Load-time static affine absorption | CUDA, Metal, Vulkan 1.4 |
| `Basalt` | `920 B/tok` 3-format | `NVFP4`/`Q8` (`0 B` on `K==V` layers) | `Q4`/`V-only` (`16 B` pooled cells) | Deterministic signed-argmax + `K==V` unrotated V-only | Blackwell `SM100/120`, Hopper |
| `ExecuTorch` | `TQ4` (`#19866`) | 4-bit codebook + explicit L2 norm | 4-bit codebook | Norm decoupling + Walsh-Hadamard | MLX / ARM KleidiAI / Mobile |

## 2. Why `NIAH` Lies and Why Tail `KL p99` Catches KV Bugs (`Opus G3`)

In single-needle `NIAH`, the query-needle dot product exceeds distractor keys by `+8..+15` logit units; adding $\sigma \approx 0.3$ quantization noise leaves `argmax` unchanged (`100%` pass). In code generation, math reasoning, and multi-hop retrieval, **2–5 candidate tokens or key positions sit within `< 0.5` logit units**:
- Mean cosine similarity across `32K` tokens stays `> 0.995` because `98%` of boilerplate tokens are easy.
- **99th-percentile per-token `KL(p_fp16 || p_quant)`** directly measures worst-case distribution distortion on the `1%` pivotal reasoning/syntax tokens where `Q4_0` Keys silently fail.
