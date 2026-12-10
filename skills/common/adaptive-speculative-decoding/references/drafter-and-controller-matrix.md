# Speculative Decoding Drafter, Compression & Controller Reference Matrix

Distilled from [`docs/cross-pollination/speculative-and-hybrid-attention.md`](../../../../docs/cross-pollination/speculative-and-hybrid-attention.md) and [`docs/forensics/`](../../../../docs/forensics/README.md).

## 1. Drafter Family Selection Table

| Drafter Class | Extra RAM | Draft Passes / Round | Best Operating Regime | Mandatory Precision Escapes |
| :--- | :--- | :--- | :--- | :--- |
| **48-Row Boot-Calibrated N-Gram** (`TensorFold`, `llama.cpp ngram-mod`) | `0 MB` | `0` (CPU/GPU table lookup) | Copy-heavy editing, RAG, severely RAM-constrained edge | None (exact token IDs) |
| **1-Pass Block Diffusion + `DDTree`** (`DFlash2`, `Domino`) | `0.2–0.6 GB` (`affine4` head) | **`1` forward pass** (`8–16` pos) | Moderate-entropy chat, reasoning, `c = 1..64` serving | Final DFlash decoder layer + bilinear transition selector in **FP16/BF16**; vocab `>= 64K` |
| **Feature-Fused Serial `EAGLE-3 / EAGLE-4`** | `0.3–0.8 GB` | `4–12` serial passes | High-predictability code, JSON/SQL, tool calls (`AL >= 6.5`) | Feature-fusion `fc` projection in **FP16/BF16** (`lm_head` safe in `affine4` @ `64K` vocab) |
| **Native `MTP` (`1–3` heads / split `head_<i>`)** | `1–2 layers` | `1–3` passes | Pre-trained MTP models (`DeepSeek-V3`, `Qwen3.5`, `Qwen3-TTS`) | Dynamic INT8 / `MXFP8` trunk + `affine4` / split INT8 `head_<i>` |

## 2. Platform Verify-Attention & Sync Pairings

| Platform Track | Verify Attention Fast Path | Zero-Sync Stitching Mechanism |
| :--- | :--- | :--- |
| `cuda-nvidia` | `fmha_decode_ctm` consuming packed `[T_exec, ceil(S/32)]` `DDTree` bitmask; capacity-padded cuDNN SDPA (`106×`, `mlx-core #5061`) | 3-graph `[Draft -> Verify -> Extend]` with in-graph Triton metadata/KV/GDN fixups (`SGLang #32219`, `#56601`) + UVA grammar bitmasks (`vLLM #71717`) |
| `apple-silicon-metal` | `sdpa_split` when `qL * gqa_factor` $\in [33, 128]$ (**2.20×** M5 Max `#4723`; `>8` on M1/M2 **6.5×** `#4973`) + `qmv_mma`/`qmv_nax` | `mx.array` device-resident KV `offset` + persistent encoder + ARM64 `LDAXR`/`WFE` (`LiteRT-LM 39889f6f`) |
| `amd-rocm-hip` | Shared KV-walk verify (`2` Q rows / K load, `4` Q rows / V load at $L_{\text{kv}} \ge 16\text{K}$, `TensorFold #4673` **+4–10%**) | `schedule_stream.wait_event(last_forward_done_event)` preventing ROCm `req_to_token_pool` WAR race (`SGLang #27967`) |
| `vulkan-intel-xpu-webgpu` | Xe2 `(rows, heads, kv_slices)` L2-warm verify grid (`+33%` @ 131K); Vulkan `coopmat1` GQA M-fold (**3.68×** `#33267`) | 128-dispatch open `VkCommandBuffer` (`TensorFold f176c9f52`); WebGPU `EM_ASYNC_JS` `mapAsync()` (`-4 ms/step`, `pre_encode_depth=0`) |
| `mobile-npu-arm-cpu` | Static `verify_K` shared-weight signature (`K in {4, 8}`) + lazy 1st-tier context warmup (`474a7e0c`) | `Sampler::HandlesInput()` GPU/CPU input staging + `MtpGatingPolicy` geometric probe backoff |
