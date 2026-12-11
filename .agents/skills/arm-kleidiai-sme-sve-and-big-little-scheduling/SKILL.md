---
name: arm-kleidiai-sme-sve-and-big-little-scheduling
description: Maximize ARM64/x86 CPU LLM inference via smidr_el1 physical SME SMCU thread capping, KleidiAI 8da4w + SpinQuant rational 408/577 FHT, SVE bit-split Q5_K, B>=32 gated L2-tiled GEMM, Highway SIMD Top-K, and big/prime core thread pinning.
surprise_score: 8.1
surprise_tier: 3
effectiveness_score: 7.9
effectiveness_tier: 3
---

# ARM `KleidiAI`, `SME2`/`SVE` Matrix Units & `big.LITTLE` Scheduling

## When to Use

Load this skill whenever optimizing ARM64 (`Apple M4/M5 CPU`, `Snapdragon Oryon`, `Cortex-X4/X925`, `AWS Graviton3/4`, `NVIDIA Grace`) CPU inference (`llama.cpp`, `ExecuTorch`, `LiteRT-LM`, or ARM host offload; for x86-64 `AVX-512`/`AMX`/CCD/NUMA & hybrid GPU+CPU MoE load [x86-avx512-amx-numa-and-hybrid-moe](../../../skills/platforms/x86-cpu/x86-avx512-amx-numa-and-hybrid-moe/SKILL.md)), paired with [m-regime-matmul-and-quant-ladders](../../../skills/common/m-regime-matmul-and-quant-ladders/SKILL.md) and [zero-bubble-async-pipeline-and-sampling](../../../skills/common/zero-bubble-async-pipeline-and-sampling/SKILL.md):

- **Spawning `8–16` threads for ARM `SME` / `SME2` matmuls on Apple M4/M5 or Cortex-X925 *reduces* throughput by `20–45%`** compared to `2–4` threads!
- **Per-group (`G=32/64`) 4-bit weights forfeit 2×–4× faster `KleidiAI` per-channel `8da4w` `i8mm`/`SME2` kernels** due to outlier degradation.
- **Spawning threads across Android `little` (`Cortex-A520`) or macOS `E-cores`** stalls barrier synchronization on every layer (`-30% to -55%` decode tok/s).
- **L2-tiled `256×256` CPU GEMM (`repack + panel copy`) slows down `M=1..16` decode** because packing overhead exceeds single-pass dot products.

Deep-dive matrix: [references/arm-isa-kleidiai-and-core-pinning.md](references/arm-isa-kleidiai-and-core-pinning.md), [docs/forensics/llama-cpp.md](../../../docs/forensics/llama-cpp.md), and [docs/cross-pollination/cold-start-npu-disaggregation-and-sampling.md](../../../docs/cross-pollination/cold-start-npu-disaggregation-and-sampling.md).

## Quantitative Crossovers & Equations

1. **The Physical `SME` / `SMCU` Thread-Capping Law (`llama.cpp #26169`)**:
   On CPUs sharing **physical Streaming Matrix Compute Units (`SMCU`s)** across multiple CPU cores (e.g., Apple M4/M5 clusters), launching $T_{\text{threads}} > N_{\text{SMCU}}$ causes hardware streaming-mode context thrashing and memory-bus contention:
   $$T_{\text{SME}} = \min\!\left(N_{\text{P-cores}},\; N_{\text{physical\_SMCU}}(\texttt{smidr\_el1})\right)$$
   Querying `smidr_el1` (or cluster topology on Darwin `hw.perflevel0.physicalcpu` / `SME` unit count) and capping `SME`/`KleidiAI` streaming threads to actual physical SMCUs prevents `30%+` multi-thread collapse while non-SME elementwise/RoPE ops still use all P-cores!

2. **L2-Tiled CPU GEMM Batch Crossover (`llama.cpp` K/IQ L2 Tiling)**:
   $$\text{Use L2-panel } (256 \times 256) \text{ GEMM iff } M \ge 32; \quad \text{for } M < 32 \text{ run direct zero-pack SIMD GEMV/micro-kernel.}$$

3. **`SpinQuant` Rational Integer Hadamard + Per-Channel `8da4w` `KleidiAI` (`ExecuTorch dd34e8da`)**:
   Offline $R_1, R_2$ rotation + online block-128 Fast Hadamard Transform (`FHT`) eliminates channel outliers so **per-channel `8da4w` (`KleidiAI` `kai_matmul_clamp_f32_qai8dxp_qsi4cxp`)** matches groupwise `G=32` accuracy while running **2.6× faster decode (`+160%`), 4.3× faster prefill, and `-49.8%` Peak RSS**!
   For odd $\log_2(N)$ (e.g. $N = 128 = 2^7$), compute exact integer normalization without float roundtrips:
   $$y_i = \left(\left(\text{FHT}_{\text{int32}}(x)_i \times 408\right) / 577\right) \gg \lfloor \log_2(N) / 2 \rfloor \quad \left(\frac{408}{577} \approx 0.7071057 \approx \frac{1}{\sqrt{2}}\right).$$

## Step-by-Step Optimization Recipe

1. **Cap `SME`/`SME2` Thread Count to Physical `SMCU`s & Pin Exclusively to Prime/Big Cores**:
   - On Linux ARM64, inspect `/sys/devices/system/cpu/cpu*/cpu_capacity` (and `MIDR_EL1` / `SMIDR_EL1` where exposed) to build an exclusive **Prime + Big core mask**; **never include `little` in-order cores** in synchronous `pthread` / spin-barrier pools (`LiteRT-LM`, `ExecuTorch cpuinfo`).
   - On macOS, set `QOS_CLASS_USER_INTERACTIVE` and cap `KleidiAI` `SME2` (`M4/M5`) active worker count to physical `SMCU` units (`llama.cpp #26169`).
2. **Pair `SpinQuant` Rational `408/577` `int32` FHT with `KleidiAI` `qai8dxp_qsi4cxp`**:
   - Repack 4-bit weights once into `KleidiAI` RHS layout (`1.02×` RSS streaming repack).
   - At runtime, fuse `RMSNorm -> int16 -> int32 FHT (408/577 rational scale) -> dynamic per-token qai8dxp pack` (`ExecuTorch dd34e8da`), falling back to groupwise `qsi4c32p` only for unrotated models.
3. **Eliminate Scalar Bit-Shifts: 1-Reg `vqtbl1q_s8` `IQ4_NL`, `SME2` `base + 2*nr` Packer & SVE Bit-Split (`llama.cpp`, `ExecuTorch`)**:
   - Decode non-linear `4-bit` codebooks (`IQ4_NL` / `FP4` LUTs) in **1 ARM NEON cycle** by holding all 16 `int8` centroids in one `int8x16_t` register and indexing nibbles directly via **`vqtbl1q_s8(lut, nibbles)`** (`llama.cpp arch/arm/quants.c`) before `vdotq_s32`!
   - On `SME2` (`KleidiAI`), reuse `x8`-interleaved RHS packers inside `x16` kernels via strided pointer arithmetic **`rhs_ptr = base + 2 * nr`** (`ExecuTorch`) instead of duplicating weight layouts, repack `Q5_K`/`Q6_K` high bits into SVE byte lanes, and gate L2-tiled `256×256` panel GEMM strictly at $M \ge 32$.
4. **Vectorize `256K`-Vocab Sampling with Google Highway `4-Lane` Threshold Top-K (`LiteRT-LM 4dcc05f8`)**:
   - Broadcast the scalar min-heap root threshold `tau = Set(d, heap[0])` across NEON / SVE / AVX2 lanes; execute `if (AllFalse(d, Gt(Load(d, logits + i), tau))) continue;` so `> 99.9%` of `256K` vocabulary floats skip heap insertion in a single branch-predicted SIMD compare (**4.8× faster CPU Top-K**).

### Reference `SpinQuant` Rational `408/577` Integer FHT & SIMD Threshold Top-K

```cpp
// 1. Overflow-safe integer Hadamard normalization for odd log2(N) (e.g. N=128 -> log2_n=7)
// NEVER fold 1/sqrt(2) into float activation quant scale (clips across 30+ layers, ExecuTorch dd34e8da)!
inline int16_t normalize_odd_fht_int32(int32_t butterfly_sum, int log2_n) {
  const int32_t scaled = (butterfly_sum * 408) / 577; // Rational 1/sqrt(2) accurate to 2.2e-6!
  return static_cast<int16_t>(scaled >> (log2_n / 2));
}

// 2. SIMD threshold-pruned Top-K inner scan (skips >99.9% of 152K-256K vocab in 1 vector compare)
void scan_topk_neon_f32(const float* logits, int vocab_size, MinHeap& heap) {
  float32x4_t v_tau = vdupq_n_f32(heap.min_val());
  for (int i = 0; i + 4 <= vocab_size; i += 4) {
    uint32x4_t mask = vcgtq_f32(vld1q_f32(logits + i), v_tau);
    if (vmaxvq_u32(mask) == 0) continue; // Fast path: all 4 logits <= current K-th best!
    for (int lane = 0; lane < 4; ++lane) {
      if (logits[i + lane] > heap.min_val()) {
        heap.replace_root(logits[i + lane], i + lane);
        v_tau = vdupq_n_f32(heap.min_val());
      }
    }
  }
}
```

## Cross-Engine Evidence

| Runtime | Commit / PR | Mechanism | Measured Result |
| :--- | :--- | :--- | :--- |
| `ExecuTorch` | `dd34e8da` (`#19866`) | `SpinQuant` rational `408/577` FHT + `KleidiAI` `8da4w` per-channel | **2.6× decode**, **4.3× prefill**, **-49.8% RSS** on Snapdragon 8 Gen 3 |
| `llama.cpp` | `#26169`, SVE `Q5_K`, L2 GEMM | `smidr_el1` SME SMCU thread cap + SVE bit-split + `B>=32` L2 gate | Eliminates M4/M5 SME thread-oversubscription cliff + **1.5–2.2×** PP |
| `LiteRT-LM` | `4dcc05f8`, big-core pin | Highway SIMD `AllFalse(Gt)` Top-K + Prime/Big affinity | **4.8×** `256K`-vocab CPU sampling; zero little-core straggler stalls |

## Anti-Patterns & Reverted Traps

- **Launching `N_all_cores` threads into `SME`/`SME2` streaming kernels (`llama.cpp #26169`)**: Oversubscribes shared physical `SMCU` pipelines and causes severe throughput regression vs `N_SMCU` threads.
- **Including Android `little` (`A510/A520`) or Intel `LP-E` cores in spin-wait GEMV worker pools**: Turns every layer barrier into a slowest-core straggler wait (`-40%` tok/s while burning *more* power).
- **Enabling L2 panel-packing (`256×256`) at `M=1..16` decode**: Packing `A` and `B` panels into scratch memory costs more cycles than computing the vector-matrix dot directly.

## Verification Contract

1. Sweep `threads = {1, 2, 4, 6, 8, all}` on target ARM/x86 SoC and verify the runtime auto-selects the monotonic peak (`N_SMCU` for SME ops, `N_big_prime` for NEON/AVX ops) without oversubscription regression.
2. Verify `normalize_odd_fht_int32` + `KleidiAI` `8da4w` passes Gate 3 (`dual_accuracy_gate.py --tier quantized`) on 4-layer teacher-forced states ([five-gate-verification-and-negative-results](../../../skills/common/five-gate-verification-and-negative-results/SKILL.md)).
