# Radix Prefix, 3-Phase `<think>` Lifecycle & `TQ4` KV Reference Matrix

Distilled from [`docs/cross-pollination/async-pipeline-kv-lifecycle-and-moe.md`](../../../../docs/cross-pollination/async-pipeline-kv-lifecycle-and-moe.md) and [`docs/cross-pollination/cold-start-npu-disaggregation-and-sampling.md`](../../../../docs/cross-pollination/cold-start-npu-disaggregation-and-sampling.md).

## 1. Cross-Runtime KV & Prefix Cache Feature Matrix

| Capability | Champion Implementations | Exact Invariant |
| :--- | :--- | :--- |
| **Bidirectional Radix Match** | `mlx-lm PromptTrie`, `SGLang HiRadixCache` | Match longest cached prefix *or* trim longer cached superset down to query length on trimmable KV/MLA layers |
| **3-Phase `<think>` Compaction** | `mlx-lm #911` + `vLLM #43797` + `LiteRT-LM c3724b0d` | (1) `C_pre` snapshot before `<think>`, (2) `NO_OFFLOAD` during `<think>`, (3) `0 ms` emit + async/lazy `[Answer]` refill from `C_pre` |
| **Decode-Side Tiered Offload** | `SGLang #19746` (`HiRadixCache` NIXL RDMA) | Stream only newly completed KV page deltas to L2 host DRAM during decode (never stall prefill on monolithic offload) |
| **Hadamard + `TQ4` 4-Bit KV** | `llama.cpp #21038` + `ExecuTorch #19866` | Keep hot window `W_hot=256..1024` in BF16; apply block-64 FWHT to `Q, K, V` and pack cold pages to 4-bit codebook + FP16 L2 norm |
| **Cross-Layer & `K=V` Sharing** | `mlx-lm` (`Gemma-3n/4`), `LiteRT-LM` | Bind shared KV layer handles to donor layer's physical pages (`0` extra writes, `0` extra HBM) |
| **VLM Media + mRoPE Keying** | `TRT-Edge bb8a1d18`, `2add2e29` | Hash `(token_ids, image_sha256, 3d_mrope_coords, lora_id)`; prune visual tokens *before* LLM while keeping original `(t,h,w)` |
