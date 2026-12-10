# Attention Kernel Dispatch, Sparse/Exact Indexers & Reverse-`K` MLA Reference

## 1. Cross-Engine Attention Scheduling Matrix

| Problem Regime | Winner Kernel Strategy | Reference Engines & Source Locations |
| :--- | :--- | :--- |
| `M=1..2`, quant KV, `GQA <= 4`, `D <= 128`, `L < 8K` | Scalar/Vector `VEC` (`dp4a` / SIMD subgroup dot) + 2-pass Split-KV | `llama.cpp ggml-cuda/fattn.cu:761`, `ggml-vulkan.cpp:1510` |
| `M=1..2`, `GQA > 4` (`M_eff = M * GQA >= 8`) or `D >= 256` | GQA-folded `MMA` / `coopmat` / `NAX` (`qmul` query-head packing) | `mlx-core sdpa_vector`, `uzu` single-query GQA tile (`110` GPRs), `FlashInfer` |
| Absorbed MLA decode (`L_q == 1`, `D_K=576, D_V=512`) | Latent MQA (`W_UK` absorbed into `Q`, `W_UV` into `O`) + **reverse-`K` SRAM `tile_V` alias** | `mlx-lm 27a663b` (**2.57×**), `llama.cpp fattn-mma-f16.cuh` (**0 global V loads**) |
| MLA prefill / wide verify (`L_q > 1` compute-bound) | Uncompressed `D=192/128` SDPA (`O(L_q d_{qk})` vs `O(L_q d_{kv\_lora})` crossover) | `mlx-lm`, `FlashInfer`, `SGLang` |
| Sparse `DSA` / `Lightning` prefill (`L <= 128K+`) | `256`-row tiled zero-materialization online top-$k$ + `<sorted=false>` radix select | `Strata LSA` (`40 GiB -> 250 MiB`), `uzu RadixTopKSmall` (**4.7×**) |
| Ultra-long exact attention (`L > 256K..1M`) | IEEE outward-rounded (`_ru`/`_rd`) `1xTF32` interval filter $\to$ boundary-only `3xTF32` | `Basalt qsa_interval.cu` (**+30% >770K**), `Strata` exact top-$k$ |

## 2. Outward-Rounded `1xTF32 -> 3xTF32` Exact Interval Pruning (`Basalt` / `Strata`)

Standard `TF32` truncates `FP32`'s 23-bit mantissa to 10 bits, risking false negatives on close attention keys at `1M` context. By bounding each key block's score with directed IEEE-754 rounding (`fma.rp.f32` / `fma.rm.f32`) or precomputed residual norm bounds $\Delta_j = \|q - q_{\text{tf32}}\|_2 \|k_j - k_{j,\text{tf32}}\|_2$:
- Every block with $u_j < \tau_k^{\text{lower}}$ is **provably excluded with zero recall loss**.
- Only the `< 2%` ambiguous blocks with $[l_j, u_j]$ straddling $\tau_k$ run full `3xTF32` (`FP32`-equivalent) refinement.
