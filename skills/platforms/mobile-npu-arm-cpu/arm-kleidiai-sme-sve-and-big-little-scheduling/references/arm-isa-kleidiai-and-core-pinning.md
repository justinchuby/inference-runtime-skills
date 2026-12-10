# ARM64 (`NEON`, `i8mm`, `SVE2`, `SME2`) & `KleidiAI` Dispatch Matrix

Distilled from [docs/forensics/llama-cpp.md](../../../../../docs/forensics/llama-cpp.md), [docs/forensics/sota-ecosystem.md](../../../../../docs/forensics/sota-ecosystem.md), and [docs/forensics/litert-lm.md](../../../../../docs/forensics/litert-lm.md).

## 1. ARM CPU ISA Tier & Kernel Selection Table

| ISA Feature | Representative CPUs | Optimal `KleidiAI` / `ggml` Kernel | Threading & Topology Rule |
| :--- | :--- | :--- | :--- |
| **`FEAT_DotProd` (`sdot`/`udot`)** | Cortex-A78, Apple M1, Graviton2 | `1×4` / `1×8` `q8_0` $\times$ `q4_0` NEON dot | Pin to Big/P-cores only; `M >= 32` L2 panel gate |
| **`FEAT_I8MM` (`smmla`) + `BF16`** | Cortex-X2/X3/X4, Snapdragon 8 Gen 2/3, Graviton3/4, Grace | `KleidiAI` `kai_matmul_clamp_f32_qai8dxp4x8_qsi4cxp4x8_8x4x32_neon_i8mm` + rational `408/577` FHT | Pin to Prime + Big cores (`cpu_capacity >= 512`); exclude `A510/A520` |
| **`FEAT_SVE` / `SVE2`** | Cortex-X4/X925, Graviton3/4, Grace (`128b/256b`) | SVE bit-split `Q5_K`/`Q6_K` + vector-length-agnostic `sdot`/`smmla` | Query `cntb()` at init; never hardcode `256-bit` vector width |
| **`FEAT_SME` / `SME2`** | Apple M4 / M5, Cortex-X925 (selected SoCs) | `KleidiAI` `SME2` outer-product `MOPA` (`qai8dxp1vlx4_qsi4cxp4vlx4`) | **Cap threads to physical `SMCU` count (`smidr_el1`, `#26169`)**! |
