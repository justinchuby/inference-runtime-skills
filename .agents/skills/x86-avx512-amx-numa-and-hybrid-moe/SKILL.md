---
name: x86-avx512-amx-numa-and-hybrid-moe
description: Optimize x86-64 CPU, NUMA/CCD, hybrid GPU+CPU MoE, and VLM/PLE inference via M-gated VNNI/AMX dispatch, VPMADDUBSW saturation guards, P-core/CCD barrier pinning, M_e* makespan crossover, WC BAR MOVNTDQA, and AMX-BF16 ViT tiling.
surprise_score: 8.8
surprise_tier: 4
effectiveness_score: 7.8
effectiveness_tier: 3
---

# x86-64 `AVX-512` / `AMX`, CCD/NUMA Pinning & Hybrid GPU+CPU MoE

## When to Use

Load this skill for x86-64 CPU (`Xeon SPR/EMR/GNR`, `Core Ultra/Raptor Lake`, `EPYC Genoa/Turin`, `Ryzen Zen 4/5`) or **hybrid discrete-GPU + x86-host MoE / VLM / PLE** pipelines (`llama.cpp`, `SGLang`/`kt-kernel`, `vLLM`, `Strata`, `RustingStrata`, `Magnitude`, `LiteRT-LM`, `ExecuTorch`), paired with [m-regime-matmul-and-quant-ladders](../../../skills/common/m-regime-matmul-and-quant-ladders/SKILL.md) and [moe-routing-and-out-of-core-streaming](../../../skills/common/moe-routing-and-out-of-core-streaming/SKILL.md):

- **Cold MoE experts exceed VRAM**: PCIe DMA (`24–56 GB/s`) stalls decode while DDR5 (`200–460 GB/s`) sits idle — *or* static CPU splits **regress** once GPU cache grows (`llama.cpp #30966`: `65.5 -> 54.1 tok/s`).
- **Intel `AMX` (`TDPBSSD`/`TDPBF16PS`) hits `SIGILL`**, loses to `AVX-512 VNNI` on `M_e = 1..3`, or causes `10 KB` `XSAVE` stalls without `_tile_release()`.
- **`VPMADDUBSW` (`u8 x s8 -> s16`) saturates `int16`** (`32,767`) or wraps `w = -128` under `vpsignb`.
- **Multi-CCD EPYC / 2-socket Xeon stalls `<40%` STREAM**, Stage-1-only MoE fusion spills `400–800 MB` `ic1[M·k, 2I]` to DDR5 at prefill, or E-core barriers and GPU-submit threads suffer jitter.
- **Unfused CPU sublayer boundaries** (`ggml-cpu`'s `F32`-only `RMS_NORM+MUL` missing `ADD`/`BF16`/`Q8_K`, or missing `TOPK_MOE` router+histogram fusion) waste cache passes, or **`ViT` / `PLE`** slows multimodal TTFT.

Deep-dive matrix & full corpus links: [references/x86-isa-numa-and-hybrid-moe-matrix.md](references/x86-isa-numa-and-hybrid-moe-matrix.md). Run [scripts/x86_cpu_moe_and_numa_advisor.py](scripts/x86_cpu_moe_and_numa_advisor.py) for exact crossovers and topology plans.

## Quantitative Crossovers & Equations

1. **Per-Expert `AMX` vs `AVX-512 VNNI` Row Crossover ($M_{\text{AMX}}^*$)**:
   Dispatch by **routed tokens per expert** ($M_e \approx B k_{\text{top}} / E$), never global $B$ (`128 * 8 / 256 => 4`):
   $$M_{\text{AMX}}^* = \left\lceil \frac{C_{\text{tile\_cfg}} + C_{\text{stage\_B}}(K, N)}{c_{\text{row,VNNI}}(K, N) - c_{\text{row,AMX}}(K, N)} \right\rceil \approx \begin{cases} 2, & \text{offline VNNI-prepacked (`16N x 64K`),} \\ 4\text{–}8, & \text{online dequant + stack staging.} \end{cases}$$
   At $M_e = 1$, every x86 ISA is **DDR-BW bound** (`I ~ 3.5 FLOP/B` at `Q4`); `M=1` gains come from cache-line weight repacking (`+3–25%`), while `AMX` / `AVX-512 BF16` unlocks **`1.5–2.64x` prefill (`M >= 32`)** (`llama.cpp #10714`, `#24806`).

2. **Hybrid GPU + x86 Host MoE Makespan & Token Crossover ($M_e^*$)**:
   For an uncached expert of $b_w = 3 H I \cdot (\text{bits}/8)$ bytes with $M_e$ tokens ($b_a \ll b_w$), host CPU beats PCIe weight DMA iff $M_e < M_e^*$:
   $$M_e^* \approx \frac{b_w \left(\frac{1}{\text{BW}_{\text{PCIe}}} - \frac{1}{\text{BW}_{\text{DDR}}}\right)}{6 H I \left(\frac{1}{F_{\text{CPU}}} - \frac{1}{F_{\text{GPU}}}\right)} \xrightarrow{\text{overlapped}} \frac{b_w}{2\,\text{BW}_{\text{PCIe}} \left(\frac{1}{F_{\text{CPU}}} - \frac{1}{F_{\text{GPU}}}\right)}.$$
   $H$ and $I$ cancel! On `PCIe 4.0 x16` + `SPR AMX` (`~25 TOPS`), **$M_e^* \approx 235$** (`~118` on `PCIe 5.0`, `~17` on `AVX2`): run sparse misses ($M_e < M_e^*$) in place on host RAM (`SGLang #11425`, `llama.cpp #30966` **`1.97x`** at `6.4 GiB` cache) and DMA hot misses ($M_e \ge M_e^*$) to GPU. Enforce $T_{\text{step}} = \max(T_{\text{GPU,hot}} + T_{\text{DMA,unhidden}},\; T_{\text{CPU,cold}} + T_{\text{doorbell}})$ so ample VRAM never regresses (`65.5 -> 54.1 tok/s` at `19.4 GiB` in `#30966`).

3. **`VPMADDUBSW` (`u8 x s8 -> s16`) Saturation & `-128` Sign-Trick Invariant**:
   $$\max |u_0 s_0 + u_1 s_1| \le 32,767 \quad \text{and for } \texttt{vpsignb}(a, w):\; w \in [-127, +127] \text{ strictly } (w = -128 \text{ wraps!}).$$
   Unshifted `u8[0,255] x s8[-127,127]` hits `64,770` and overflows `int16` before `VPMADDWD`! Use **`VPDPBUSD`/`VPDPBSSD`**, nibble-split `u4` (`max 3,810`), or shift `u_i = a_i + 128` with hoisted $128 \sum_k w_{k,n}$.

4. **Multi-CCD Floor, 2-Socket `TP` vs `EP` & L2-Resident `[BLOCK_M, I_tile=256]` MoE**:
   Span $N_{\text{CCD,min}} = \lceil \text{BW}_{\text{DDR,socket}} / \text{BW}_{\text{CCD}\to\text{IOD}} \rceil$ CCDs (`>= 6–8` on Genoa) with 2-level L3 barriers (`~1.5 us` vs `8–14 us` flat). On 2 sockets, `EP=2` suffers skew $1 + \sqrt{\ln S / (M k_{\text{top}} / S)} \approx 1.27\times$ at `M=1, top-8`, whereas `shm_allreduce` costs `< 4 us` below `1 MiB` — **use `TP=2` for decode (`M < 128`) and `EP` only above `~1 MiB`** (`vLLM`). At CPU MoE prefill (`M=4096, k=8, I=2048`), Stage-1 `SiLU(gate)*up` epilogue fusion alone (`SGLang moe.cpp`) still spills invocation-wide `ic1`/`ic2` (`400–800 MB`, **+90% DDR5 traffic**/layer); tiling inner **`[BLOCK_M=16..32, I_tile=256]` (`16 KB` L1d/L2)** into `[BLOCK_M, H]` FP32 partials eliminates 100% of `ic1` DRAM traffic.

## Step-by-Step Optimization Recipe

1. **Gate ISA by `CPUID + XGETBV + XCOMP_PERM` & Per-Expert $M_e$**:
   - Check `XCR0` (`0x6` AVX, `0xE6` AVX-512, `0x60000` AMX) **plus** Linux `syscall(SYS_arch_prctl, ARCH_REQ_XCOMP_PERM, 18)` before `LDTILECFG`/`TDPBSSD`/`TDPBF16PS`, and always emit **`_tile_release()`** on kernel exit (`SGLang`, `vLLM`, `llama.cpp`).
   - Decouple **`AVX-512 BF16` (`VDPBF16PS`)** from `AMX`: **AMD Zen 4/5 have `AVX-512 VNNI/BF16/VBMI` with zero `AMX` and zero ZMM turbo penalty** (`llama.cpp #24806` **`2.64x`** prefill; Skylake-X/Cascade Lake downclock `15–25%` on ZMM and must stay on `256-bit` at small $M$). Use **16-entry `VPSHUFB`** for 4-bit codebooks (`IQ4_NL`/`MXFP4`) and **`VPMULTISHIFTQB`** (`VBMI`) for 2-bit/unaligned sub-byte unpack (`#27851`, `Q2_0`).
2. **Prepack `16N x 64K` VNNI Panels, Tile `[BLOCK_M, I_tile=256]` MoE & Close Both x86 CPU Fusion Gaps**:
   - Stream-repack (`1.02x` RSS) weights at load into cache-aligned `16N x 64K` VNNI panels (`vLLM cpu_wna16`, `llama.cpp repack`, `ExecuTorch`) with precomputed `col_sum[n] = 128 * sum_k w[k,n]`, converting signed `s8` activations via `XOR 0x80` for overflow-free `VPDPBUSD`.
   - Fuse CPU MoE prefill across **`Gate+Up -> in-register SiLU -> Down`** over inner slices **`[BLOCK_M=16..32, I_tile=256]`** (`16 KB` BF16/INT8 in L1d/L2) accumulating deterministically into a per-thread `[BLOCK_M, H]` FP32 tile (eliminating `SGLang moe.cpp`'s `400–800 MB` `ic1`/`ic2` DDR5 spill).
   - Close the **two x86 CPU graph-fusion gaps**: **(a)** fuse `ADD + RMS_NORM + MUL + Companion Quant (Q8_K+bsums)` in one AVX-512/AVX2 pass (fixing `ggml-cpu`'s `F32`-only `RMS_NORM+MUL`, which misses `ADD`, `BF16`, and quant), and **(b)** fuse `Router GEMV + AVX-512 register Softmax/SigmoidGroupTopK + Counting-Sort Histogram` (closing `ggml-cpu`'s missing `TOPK_MOE` fusion).
3. **Pin Workers to P-Cores Across `>= N_CCD,min` CCDs & Isolate GPU-Submit Cores**:
   - Bind threads (`sched_setaffinity`) and NUMA-local weight pages (`mbind(MPOL_BIND)`): **exclude Intel E-cores and SMT siblings from spin barriers** (`LiteRT-LM`, `llama.cpp`), span `>= N_CCD,min` CCDs, and reserve **`1–2` dedicated P-cores per GPU** exclusively for CUDA/Vulkan/ROCm stream submission and doorbell polling (`SGLang kt-kernel`).
4. **Co-Schedule Hybrid GPU + x86 Cold MoE via $M_e^*$ Waterfilling & `MOVNTDQA`**:
   - Route missed experts with $M_e < M_e^*$ to host `AMX`/`VNNI` until $T_{\text{CPU}} \approx T_{\text{GPU,hot}}$, and DMA larger misses to GPU behind hot/shared experts (`SGLang`, `Strata`, `RustingStrata`).
   - **Never read PCIe BAR / Write-Combining memory with `memcpy` / `VMOVDQU`** (`< 150 MB/s`): have the GPU write activations to **cached pinned host RAM**, or read Vulkan WC BAR spans exclusively via `64 B`-aligned **`_mm_stream_load_si128` (`MOVNTDQA`)** (`llama.cpp` **`7.8x`**).
5. **Run Compute-Bound `ViT` on `AMX-BF16` / `VDPBF16PS` & Gather `PLE` on Host**:
   - `ViT` patch GEMMs (`I = 500..1,800 FLOP/B`) are compute-bound at batch `1`: pad `3 * P^2` (`588 -> 608`) to multiples of `32` BF16 elements for `TDPBF16PS` / `VDPBF16PS` overlapped with prior-turn GPU decode. Keep multi-GB `PLE` tables (`Gemma 3n/4`) in host DDR5, `_mm_prefetch` all $L$ layer rows upon sampling, and DMA only `[B, d_ple]` (`LiteRT-LM`, `Magnitude`).

### Reference Linux `AMX` Gate, Safe `VPDPBUSD` `+128` Hoist & `MOVNTDQA` WC Readback

```cpp
#include <immintrin.h>
#include <sys/syscall.h>
#include <unistd.h>

bool enable_linux_amx_tiles() { // Prevents SIGILL on first LDTILECFG
  return syscall(SYS_arch_prctl, /*ARCH_REQ_XCOMP_PERM=*/0x1023, /*XTILEDATA=*/18) == 0;
}

// Overflow-free s8 x s8 -> s32 via VPDPBUSD + hoisted 128 * col_sum[n] (avoids VPMADDUBSW >32767)
inline __m512i dpbusd_s8s8_zmm(__m512i acc, __m512i act_s8, __m512i w_s8) {
  const __m512i act_u8 = _mm512_xor_si512(act_s8, _mm512_set1_epi8(static_cast<char>(0x80)));
  return _mm512_dpbusd_epi32(acc, act_u8, w_s8);
}

void copy_from_wc_bar_64b(void* __restrict dst_cached, const void* __restrict src_wc, size_t n_bytes) {
  auto* d = static_cast<__m128i*>(dst_cached);
  auto* s = static_cast<const __m128i*>(src_wc);
  for (size_t i = 0; i < n_bytes / 64; ++i) {
    __m128i r0 = _mm_stream_load_si128(s + 4 * i + 0), r1 = _mm_stream_load_si128(s + 4 * i + 1);
    __m128i r2 = _mm_stream_load_si128(s + 4 * i + 2), r3 = _mm_stream_load_si128(s + 4 * i + 3);
    _mm_storeu_si128(d + 4 * i + 0, r0); _mm_storeu_si128(d + 4 * i + 1, r1);
    _mm_storeu_si128(d + 4 * i + 2, r2); _mm_storeu_si128(d + 4 * i + 3, r3);
  }
  _mm_sfence();
}
```

## Cross-Engine Evidence

| Runtime | Commit / PR | Mechanism | Measured Result |
| :--- | :--- | :--- | :--- |
| `llama.cpp` | `#24806` (`b13bc81`), `#10714` (`52bc9fb`) | Zen 4/5 `AVX-512 BF16` (`VDPBF16PS`) + Xeon `AMX` VNNI tile backend + repack | **2.64x** Llama-13B `pp512` on Zen 4; **+45–92%** prefill & **+3–25%** `M=1` repack |
| `llama.cpp` | `#30966` (`7bf5a52`), `#27851`, Vulkan WC | Hybrid CPU cold-expert assignment (`M_e < M_e*`), `AVX-512 VBMI` `Q2_0`, `MOVNTDQA` | **1.97x** (`24.2 -> 47.6 tok/s`) at `6.4 GiB` cache (reverses at `19.4 GiB`!); **7.8x** WC read |
| `SGLang` | `#11425` (`kt-kernel` AMX/AVX-512 MoE) | Per-expert `M_e` AMX/VNNI hot/cold split + dedicated GPU-submit core isolation | Near-VRAM decode throughput on `671B` MoE with cold experts in DDR5 |
| `vLLM` | `cpu_wna16`, `shm_allreduce` | `16N x 64K` VNNI weight prepack + `< 1 MiB` ring/tree `shm_allreduce` across NUMA | Eliminates `k_pack` online permutes; sub-`4 us` 2-socket `TP=2` sync |
| `Strata` / `RustingStrata` | `gpu_moe_cache` + host cold path | GPU LRU expert cache + pinned host-DDR fallback for uncached MoE tail | Runs `235B–671B` MoE on single `24 GB` GPU without OOM or PCIe thrash |

## Anti-Patterns & Reverted Traps

- **Hardcoding static CPU expert shares regardless of free VRAM**: `llama.cpp #30966` won **1.97x** at `6,464 MiB` cache (`24.2 -> 47.6 tok/s`) yet **regressed `-17.4%`** (`65.5 -> 54.1 tok/s`) at `19,392 MiB`; recompute `M_e*` dynamically.
- **Gating `AMX` on global $B$ or omitting `_tile_release()`**: `B = 64` across `256` experts yields `M_e = 1..2` where `AMX` loses to `VNNI`, and dirty tiles trigger `10 KB` OS `XSAVE` traps.
- **Feeding unshifted `u8` to `VPMADDUBSW` or `w = -128` to `vpsignb`**: Pairwise `int16` saturation (`> 32,767`) and `-(-128) == -128` wrap silently corrupt logits.
- **Including Intel E-cores in spin barriers or starving GPU-submit cores**: One E-core stalls `80` barriers/tok; `100%` core saturation adds `50–200 us` GPU launch bubbles (`SGLang`).
- **Assuming Stage-1 `Gate+Up+SiLU` fusion makes CPU MoE L2-resident (`SGLang moe.cpp:875–942`)**: Invocation-wide `ic1[M·k, 2I]`/`ic2[M·k, I]` spills `400–800 MB` (`+90%` DDR5 traffic) per layer at `M=4096`; tile `I_tile = 256` inside `[BLOCK_M, I_tile]` with `[BLOCK_M, H]` FP32 partials.
- **Reading Write-Combining PCIe BAR via `memcpy` / `VMOVDQU`**: Collapses to `< 150 MB/s`; use cached pinned host RAM or `64 B`-aligned `MOVNTDQA`.

## Verification Contract

1. **ISA, `XCOMP_PERM` & Saturation Gate (`Gate G12a`)**: Verify runtime `CPUID + XGETBV + ARCH_REQ_XCOMP_PERM` gating, confirm `_tile_release()` executes on every `AMX` exit (`0` dirty-tile context switches in `perf`), and pass adversarial boundary tests (`a in {-128, 127}`, `w in {-128, 127}`) against FP32 reference (`0` `int16` saturation / `-128` wrap).
2. **CCD Bandwidth, P-Core Barrier & GPU-Submit Isolation Gate (`Gate G12b`)**: Run [scripts/x86_cpu_moe_and_numa_advisor.py](scripts/x86_cpu_moe_and_numa_advisor.py) (`--self-test` and `numa-plan`), verify active worker CCDs $\ge \lceil \text{BW}_{\text{DDR}} / \text{BW}_{\text{CCD}} \rceil$ achieving `>= 75%` STREAM Triad, `0` E-cores in barrier masks, and `< 10 us` GPU launch gap during concurrent CPU cold-expert execution.
3. **Hybrid MoE Makespan Crossover & Accuracy Gate (`Gate G12c`)**: Sweep `M_e in {1, 4, 32, 256}` across tight vs ample VRAM cache budgets, assert the dynamic `M_e*` scheduler never underperforms pure-GPU DMA when VRAM is ample (`0` `#30966` reversal), and pass [`dual_accuracy_gate.py`](../../../skills/common/five-gate-verification-and-negative-results/scripts/dual_accuracy_gate.py) (`quantized` tier).
