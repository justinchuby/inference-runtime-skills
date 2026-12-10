# Determinism, Cold-LLC Autotuning & Pure-ALU Bit-Unpack Cookbook

## 1. Cross-ISA Register Bit-Unpack & Trellis Idioms

| Format / Quant Family | Target ISA | Pure-ALU / Single-Instruction Idiom | Why It Wins Over Naive LUT / Cast |
| :--- | :--- | :--- | :--- |
| `NVFP4` / `MXFP4` (`E2M1`) | CUDA / HIP / Metal / Vulkan | `((c & 8) << 12) | ((c & 7) << 9)` $\times$ `scale * 2^13` (`0x6c00` STQ subnormal bias) | Branchless `2`-op shift+OR handles `0.0`, subnormal `0.5`, and normals `[1..6]` with `0` LUT reads (`Basalt`) |
| Symmetric `INT4` (`W4A16`) | NVIDIA Ampere/Hopper/Blackwell | `lop3.b32(q, 0x000f000f, 0x64006400, 0xEA)` then `hsub2(v, 0x64006400)` | Unpacks 2×`INT4` into `FP16x2` in 2 ALU ops without `cvt.rn.f16.s32` pipe stalls (`Marlin` / `vLLM`) |
| Unsigned `UINT8` (`RHT-INT8` / `Q8`) | Apple Metal / Vulkan / CUDA | `(u8_pair & 0x00ff00ffu) | 0x43004300u` minus `128.0f` bias | Converts packed bytes directly into IEEE FP32 `[128..383]` mantissas (`uzu`) |
| Split-plane `6-bit` (`Q6_K`, `TFQ6`, `ByteHinge`) | CUDA (`prmt.b32`), ROCm (`v_perm_b32`) | Hardware 4-byte crossbar permute + `lop3` high-2-bit merge | Eliminates byte-shift funnel bottlenecks (`TensorFold`, `llama.cpp`) |
| `QtipGaussian` Trellis | Apple Metal 4 / Vulkan / CUDA | Reversed-tape register LCG step + rational Gaussian approx | Synthesizes Gaussian codebook weights in ALU without shared-memory LUT bank conflicts (`uzu`) |
| Ternary `TQ1_0` / `TQ2_0` (`{-1, 0, +1}`) | x86 AVX2 / AVX-512 | `_mm256_sign_epi8(ones, two_bit_shifted)` | Unpacks 32 ternary weights per 2 SIMD ops (`llama.cpp`) |
| Non-linear 4-bit (`IQ4_NL`) | ARM64 NEON / SVE | `vqtbl1q_s8(lut16_vec, nibbles)` | 1-cycle in-register 16-byte vector table lookup (`0` L1/SRAM traffic, `llama.cpp`) |

## 2. Exact Batch-Invariance Failure Modes Checklist

1. **Dynamic Split-KV heuristic (`n_split = f(B)`)**: Changing `B=1 -> B=4` alters `n_split = 32 -> 8`, re-grouping online-softmax tree reductions (`1–3 ULP` drift). Fix: `fixed_split_size` (`FlashInfer`).
2. **M-Regime GEMV -> GEMM switch on prompt chunks**: If solo prefill runs `M=512` MMA while batched prefill splits `512` across uneven ragged tiles (`192 + 320`), `K`-loop accumulation stays identical *only* if `K`-blocking and FMA contraction match. Fix: canonical row-class chunking (`Basalt`).
3. **Out-of-core GPU/CPU hybrid MoE**: When KV expansion evicts cold experts from GPU VRAM (`FP16/FP8` Tensor Core) to CPU RAM (`AVX-512 VNNI` / `AMX`), accumulation precision changes at the eviction boundary (`Basalt` documented invariant).
