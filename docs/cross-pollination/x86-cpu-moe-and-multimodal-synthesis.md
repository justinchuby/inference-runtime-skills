# x86-64 CPU Inference Deep Dive: ISA Physics, MoE (Pure-CPU and GPU+CPU Hybrid), Multimodal, NUMA/CCD/P+E

**Track 4 of 4 — adversarial architect and microarchitectural audit (Claude Opus 5.5).**
Scope: engine and kernel mechanisms only across all 14 tracked inference runtimes (see [`../forensics/x86-cpu-across-14-runtimes.md`](../forensics/x86-cpu-across-14-runtimes.md) and [`../forensics/llamacpp-x86-cpu-fastpath-and-effectiveness.md`](../forensics/llamacpp-x86-cpu-fastpath-and-effectiveness.md)).
Companion advisor: [`x86_cpu_moe_and_numa_advisor.py`](../../skills/platforms/x86-cpu/x86-avx512-amx-numa-and-hybrid-moe/scripts/x86_cpu_moe_and_numa_advisor.py) (stdlib, Python 3.10+; `--self-test` passes **41/41** checks).

Sources pinned (read-only):
- llama.cpp `39e074877`, TensorFold `bc3a21e`, LiteRT-LM `71edb0e`, inference-runtime-skills `454e4d2`, plus MLX and MLX-LM (local).
- Shallow clones, deleted after the audit: SGLang `49ae377`, vLLM `27070fa`, KTransformers `48c983a`, Strata `7db5058`, RustingStrata `fb3a3d3`, Magnitude `cc597b7`.

Notation:
- $M$: rows that share one weight panel (tokens per GEMM, or tokens routed to one expert, $M_e$).
- $K, N$: reduction and output dims.
- $b_w$: stored bytes per weight including scales ($Q4\_K = 0.5625$).
- $F$: sustained FLOP/s or OP/s.
- $BW$: achieved read bandwidth.
- "c/64w": core cycles per 64 weights.

---

## 0. Verdicts (TL;DR)

1. **The x86 decode GEMV is DDR-bound on every ISA tier at $M=1$.** At $M=1$ with Q4 weights, AVX2, AVX-VNNI, AVX-512-VNNI and AMX all finish in the same 35.8 µs on a 7168×2048 panel (SPR, 230 GB/s effective).
   - The ISA decides prefill and the batch-per-expert tail, not decode.
   - Exception: plain AVX2 without VNNI on high-bandwidth desktop parts (Zen 4/5 at 4–5 GHz) can turn compute-bound at $M \ge 9$.
2. **AMX crossover law.** Dispatch AMX when $M > M^*_{AMX} = (c_{stage} + c_{amx}) / c_{vec}$.
   - $M^*_{AMX} = 2$ for prepacked VNNI-layout weights and $3$ when dequant must stage a tile panel.
   - The engines agree: SGLang `can_use_brgemm` uses $M>4$, KTransformers uses avg $M_e>4$, and vLLM uses INT8 $M>3$.
   - **llama.cpp is the outlier**: AMX from $M\ge2$, and **never for MoE** (`MUL_MAT_ID` is rejected).
3. **"512-bit wins on Zen 4 because of 32 ZMM registers" is false.** EVEX-256 (AVX-512VL) already provides 32 registers, masks, VNNI and BF16.
   - On double-pumped Zen 4 the zmm-over-ymm int8 gain is 1.0×. The only zmm-only wins are 64-entry `vpermb` LUTs and front-end uop density.
   - RustingStrata measured 512-bit "not faster on Zen 4" (7600X). Its AVX-512VL 256-bit runtime copy was the win: Q2_K 27.7→21.6 ms.
4. **Hybrid MoE crossover law (new, closed form).** For a missed expert:
   $$M_e^* = \frac{b_w}{2\,BW_{PCIe}\,(1/F_{CPU} - 1/F_{GPU})} \approx \frac{F_{CPU}\, b_w}{2\, BW_{PCIe}}$$
   - **$H$, $I$ and DDR bandwidth cancel out.** DDR only sets the CPU floor below the ridge $M_{ridge} = b_w F_{CPU}/(2 BW_{DDR})$, and $M_{ridge} < M_e^*$ whenever $BW_{DDR} > BW_{PCIe}$.
   - SPR AMX at 20 TOPS over PCIe4 x16 gives $M_e^* \approx 235$. PCIe5 gives 117. An AVX2-class 1.5-TOPS CPU gives **17**, which matches Strata's empirical `CPU_MISS_MAX=16` and its "≤8 tokens" prefill share.
   - At decode both paths should run concurrently: send fraction $L/(L+R)$ of misses over PCIe. Strata's measured $L/(L+kR)$ with $k \in [0.8, 1.85]$ brackets this ideal $k=1$ law.
5. **The "L2-resident fused Gate+Up→SiLU→Down" premise is false as stated for SGLang.**
   - `ic1[M·topk, 2I]` and `ic2[M·topk, I]` are invocation-wide buffers (`moe.cpp:875–942`). They fit in cache at decode (~24 KB) and spill to DRAM at prefill (≥100 MB).
   - Only `C_tmp` is per-thread. A truly L2-resident design needs a per-thread `[BLOCK_M, I_tile]` loop that accumulates Down partials into a per-thread output tile (§3.3).
6. **llama.cpp's MoE runs experts one at a time, each with the whole thread team.** On a 96-core Genoa with top-8 routing, every expert GEMV waits on a full-socket barrier, and a flat seq_cst counter costs ~7.5 µs per barrier.
   - Better: CCD-local expert groups, each with its own barrier, plus a hierarchical barrier. Flat ~7.5 µs vs hierarchical ~1.5 µs per barrier, or 8.3 ms vs 0.36 ms per token on a 2-socket box.
7. **CCD paradox.** One Zen 4 CCD pulls ~60 GB/s through GMI (assumed), so a weight-streaming GEMV must span **≥6 of 12 CCDs** to saturate Genoa's 345 GB/s effective DDR.
   - Only latency-bound, barrier-heavy small ops (norm, router top-k, sampling) belong on one CCD.
8. **Two-socket decode: TP beats EP.** Use tensor parallel with the expert intermediate dim split per node (KTransformers `moe-tp.hpp`).
   - EP with top-8 routing over 2 sockets has $E[\max]/E[\text{mean}] = 1.27$ load imbalance at batch 1.
   - DeepSeek-V3 on 2× Genoa: TP 30.8 ms, EP 42.3 ms, single socket 60.2 ms.
9. **The ViT encoder is compute-bound at batch 1.** Intensity is $2P/b_w = P$ FLOP/byte, i.e. 729–5184 for typical images, against a CPU ridge of ~130.
   - Gemma 3 SigLIP at 896² is 5.36 TFLOP: AMX 179 ms, AVX-512-BF16 671 ms, AVX2-FP32 2.7 s, GPU 18 ms.
   - The x86 ViT win is AMX-BF16: 15× AVX2-FP32 and 3.75× AVX-512-BF16. Zero-im2col patchify is worth <0.1% (§6.2). llama.cpp `mtmd` uses im2col + llamafile sgemm, with no AMX path for F16/BF16 encoders.
10. **Every engine but two lets OpenMP or worker teams starve the GPU-submit thread.** Only Strata (`--aux-cpus` sweeps CUDA driver threads onto SMT siblings) and llama.cpp `mtmd` (a separate `poll=0` threadpool) guard it.
    - Strata measured a pinned vision encoder at **74–193 s vs 10.1 s** unpinned, caused by pin collision.
11. **The skills repo has no x86 home.** `route.py` sends a Xeon to the Xe2/WebGPU skill and an EPYC to RDNA/CDNA. The detector reads no CPUID flags, NUMA, CCD or core-type data. Blind spots B32–B45, Gate G12 and Chimera D8 are below (§8).

---

## 1. x86-64 Silicon and ISA Physics Matrix

### 1.1 Matrix

| Part (preset) | int8 dot | bf16/fp16 | 512-bit behaviour | LUT | Tiles | Topology trap |
|---|---|---|---|---|---|---|
| Skylake-SP `skx` | AVX2 `maddubs` / AVX-512BW `vpmaddubsw` zmm | none (fp32 FMA) | **License-2 clock drop (~0.8×)** under heavy zmm | `vpshufb` (16) | — | Mesh; SNC2 |
| Cascade Lake `clx` | **AVX-512 VNNI `vpdpbusd`** (u8×s8→s32) | none | Still drops clock: zmm/ymm gain is 1.6×, not 2× | `vpshufb` | — | Mesh; SNC2 |
| Ice Lake-SP `icx` | VNNI | none | Small drop | **`vpermb` (VBMI, 64 entries)** | — | SNC2 |
| SPR / EMR `spr`, `emr` | VNNI + **AVX-VNNI** (VEX ymm) | **AVX512-BF16 `vdpbf16ps`, AVX512-FP16** | Near-flat | `vpermb`, `vpermi2b` | **AMX-INT8/BF16**: 8 × 1 KB tiles (16 rows × 64 B) | SNC4; 10 KB XSAVE area |
| Granite Rapids `gnr` | + AMX-FP16 | + AMX-FP16 `tdpfp16ps`; some parts AMX-FP8 (CPUID 0x1E.1) | Flat | as SPR | AMX | SNC3; MRDIMM |
| Raptor / Alder Lake `rpl` | **AVX-VNNI ymm only** (AVX-512 fused off) | none | n/a | `vpshufb` | — | **P+E hybrid, SMT on P** |
| Arrow / Lunar Lake `arl` | **AVX-VNNI-INT8 `vpdpbssd`** (s8×s8 native) | none | n/a | `vpshufb` | — | **P+E, no SMT** |
| Zen 4 `zen4-*` | VNNI (EVEX zmm/ymm) | AVX512-BF16 | **Double-pumped**: zmm = 2 × 256-bit µops, no clock drop. **zmm/ymm gain = 1.0×** | `vpermb` | — | **CCD: 8 cores / 32 MB L3 (96 MB X3D); GMI link** |
| Zen 5 `zen5-*` | VNNI + AVX-VNNI | AVX512-BF16 | **Full 512-bit datapath** (server, Granite Ridge). Strix Point mobile stays double-pumped. Gain 2.0× | `vpermb` | — | CCD; Zen 5c dense CCDs |

All throughputs are per core per cycle. These are the advisor's path constants, which you should check with a microbenchmark:

| Path | MAC/clk | c/64w per row | Advisor key |
|---|---|---|---|
| AVX2 `maddubs` + `madd` (2 ports × 16 u8·s8 pairs) | 32 | 2.0 | `avx2_int8` |
| AVX-VNNI ymm `vpdpbusd` | 64 | 1.0 | `avx_vnni_int8` |
| AVX-512 VNNI zmm × 2 ports (Intel / Zen 5) | 128 | 0.5 (Zen 4: 1.0) | `avx512_vnni_int8` |
| AVX2 fp32 FMA after bf16→fp32 widen | 16 | 4.0 | `avx2_fp32` |
| AVX512-BF16 `vdpbf16ps` zmm × 2 | 64 | 1.0 | `avx512_bf16` |
| AMX `tdpbssd` (16×16×64 per 16 clk) | 1024 | 1.0 per **16 rows** | `amx_int8` |
| AMX `tdpbf16ps` | 512 | 2.0 per 16 rows | `amx_bf16` |

### 1.2 The `maddubs` saturation trap (AVX2 / AVX-512BW without VNNI)

`vpmaddubsw` multiplies **u8 × s8** and adds adjacent pairs into a **saturating int16**.

- Range check: $2 \cdot 255 \cdot 128 = 65{,}280 > 32{,}767$, so unsigned activations against full-range int8 weights silently clip. This is why PyTorch fbgemm uses `reduce_range` (7-bit activations).
- **Sign trick** (llama.cpp `arch/x86/quants.c:69–73`): `u = vpsignb(x, x)`, `v = vpsignb(y, x)`, then `maddubs(u, v)`. It is safe only when both operands lie in $[-127, 127]$, which gives $2 \cdot 127 \cdot 127 = 32{,}258$.
  - **$y = -128$ with $x<0$ wraps**, because `vpsignb(-128)` returns $-128$.
  - Q8_0 quantizers clamp to ±127 and Q4 nibbles span $[-8, 7]$, so ggml is safe by construction. A generic int8 runtime is not.
- **+128 compensation** (SGLang/vLLM VNNI pack, `gemm.cpp:41–69, 555–618`): store activations as $x+128$ (u8), then subtract $128 \sum_k w_{k,n}$, which is precomputed per output column at pack time. This removes the per-MAC `vpsignb` cost, roughly ×1.5 on the dot loop. It is the right choice whenever weights are packed offline.
- **VNNI removes the overflow hazard.** `vpdpbusd` accumulates the four products directly into int32. AVX-VNNI-INT8 `vpdpbssd` (Arrow Lake / Lunar Lake / GNR-AP; llama.cpp `quants.c:122–134`) removes the sign problem too.
- Dispatch order, as in llama.cpp `quants.c:106–119`: `AVX512VNNI+VL → AVXVNNI → maddubs`.

`isa-regime --act-min -127 --act-max 127 --w-min -128 --w-max 127 --sign-trick` reports `sign_wrap: True`.

### 1.3 AMX physics

- **State.** There are 8 tile registers `tmm0..7`, each up to 16 rows × 64 B (1 KB), described by a 64-byte palette loaded with `LDTILECFG`.
  - `TDPBSSD`/`TDPBUSD`/`TDPBF16PS`/`TDPFP16PS` compute $C[16\times16] \mathrel{+}= A[16\times K_t] \cdot B[K_t\times16]$, with $K_t = 64$ int8 or 32 bf16 values.
  - **B must be VNNI-interleaved**: INT8 as `[K/4, N, 4]`, BF16 as `[K/2, N, 2]` (SGLang `gemm.cpp`, llama.cpp `amx/common.h` `VNNI_BLK=4`).
  - Weights are repacked once at load into `[N/16][K/K_t][16][K_t]` panels. Any runtime that "dequantizes to row-major BF16 then calls AMX" pays a second transpose.
- **Linux permission.** Linux requires `arch_prctl(ARCH_REQ_XCOMP_PERM=0x1023, XFEATURE_XTILEDATA=18)` per process before the first tile op, or the process gets SIGILL. llama.cpp `amx/amx.cpp:213–229` and KTransformers `amx_config.hpp:109–140` (GET_SUPP 0x1021 / GET_PERM 0x1022 / REQ_PERM 0x1023) do this. vLLM relies on torch to do it.
- **XSAVE cost.** XTILEDATA adds 8 KB to the XSAVE area, so a context switch with live tile state saves and restores ~10 KB.
  - `TILERELEASE` marks the state INIT, so XSAVEOPT skips it.
  - **llama.cpp never calls `_tile_release`**, so every preempted ggml worker carries dirty tile state. vLLM attention destructors (`cpu_attn_amx.hpp:414`) and KTransformers do release.
  - Rule: release at the end of each op's tile phase. Each release costs one `LDTILECFG` on the next op, which is cheap compared with 10 KB of XSAVE on every preemption of an oversubscribed host.
- **`LDTILECFG` caching.** Tile configuration is cached per thread only in llama.cpp (`static thread_local` in `mmq.cpp:160–225`). vLLM (`cpu_micro_gemm_amx.hpp`) reloads it on every micro-GEMM call. KTransformers has the guard commented out.
  - The brief's figure of ~50 cycles per reload is *unverified*. At that cost a 32×32×K micro-kernel with $K \ge 512$ amortizes it below 1%.
  - It matters only for tiny, frequent tiles such as attention at decode. Cache the config when the shape is stable, and invalidate the cache after `_tile_release`.
- **The M-crossover.** For $M \le 16$, one AMX op covers all rows, while the vector path pays once per row:
  $$t_{vec} \propto c_u + M c_{vec}, \qquad t_{amx} \propto c_u + c_s + \lceil M/16\rceil c_{amx} \;\Rightarrow\; M^*_{AMX} = \frac{c_s + c_{amx}}{c_{vec}}$$
  - On SPR INT8, $c_{vec}=0.5$ (zmm VNNI) and $c_{amx}=1.0$, giving $M^* = 2$ (prepacked, $c_s = 0$) or $3$ (staged, $c_s=0.5$). AMX then wins strictly from $M=4$.
  - This matches SGLang `can_use_brgemm` (`gemm.h:24–44`, $M>4$), KTransformers `bf16-moe.hpp:103–113` (`qlen > 4·E/topk`, i.e. avg $M_e > 4$) and vLLM INT8 ($M>3$).
  - llama.cpp (`mmq.cpp:2434–2508`) switches to AMX at $M \ge 2$. It is correct only because its weights are prepacked in the AMX buffer type ($c_s = 0$).
  - **Below the compute ridge the choice is irrelevant.** At $M=1$ Q4 every SPR path is memory-bound: 35.8 µs vs ≤6.1 µs of compute. AMX beats zmm VNNI only when $M \gtrsim 33$ (the zmm ridge), i.e. prefill or a hot expert.

### 1.4 LUT-width law (non-uniform codebooks: IQ4_NL, NF4, MXFP4, FP8→BF16)

| Codebook entries | Instruction | ISA | Who uses it |
|---|---|---|---|
| ≤ 16 (int8 out) | `vpshufb` (per-128-bit lane) | SSSE3/AVX2 | llama.cpp `repack.cpp:567–575, 721–731` (IQ4_NL) |
| 17–64 | **`vpermb`** (full-zmm cross-lane) | AVX512-VBMI (ICX+, Zen 4+; **not SKX/CLX**) | Strata `hy4_cpu_k512.cpp` (32-entry codebook), RustingStrata `cpu_moe.rs:2096` |
| 65–128 | `vpermi2b` (two-table) | VBMI | KTransformers FP8→BF16 (`amx_raw_kernels.hpp:326–448`) |
| ≤ 32 with bf16 out | `vpermw` / `_mm512_permutexvar_epi16` | AVX512BW | SGLang MXFP4 (`vec.h:218–244`) |
| no VBMI | split by the high bits, then 2–4 × `vpshufb` + blend | AVX2 | KTransformers VBMI emulation (`amx_config.hpp:36–62`) |

FP8 E4M3→BF16 needs no LUT: SGLang `vec.h:151–182` uses shift/or bit arithmetic with a denorm fix-up. `vpmultishiftqb` (VBMI) extracts arbitrary 8-bit fields at any bit offset, which Strata uses for odd bit widths (3/5/6-bit).
**Zen 4 nuance:** a 64-entry `vpermb` is a zmm-only win, since ymm `vpermb` covers only 32 entries. This is the one genuine reason to emit zmm on Zen 4.

### 1.5 Frequency, width and the "zmm vs ymm" law

$$\text{gain}_{zmm/ymm} = \frac{c_{ymm}}{c_{zmm}} \times f_{zmm}$$

| Part | Gain |
|---|---|
| SKX/CLX | 2 × 0.8 = **1.6** |
| SPR/EMR/GNR | ≈2.0 |
| Zen 4 | 1 × 1 = **1.0** (double-pumped) |
| Zen 5 server/desktop | **2.0** |

Consequences:
- **Zen 4:** build the AVX-512VL ymm path (32 regs, masks, VNNI, BF16) as the default and emit zmm only for 64-entry LUTs. This matches RustingStrata's measurement: its x86-64-v3 build plus a runtime AVX-512VL copy gave Q2_K 27.7 → 21.6 ms, while 512-bit was "not faster".
  - A *native* `-march=znver4` build reached 19.0 ms and Q4_K 28.5 ms, ahead of the 35.2 ms VL copy. That gain comes from compiler scheduling, not width (`DEEPSEEK_L40S.md:88–130`).
- **SKX/CLX:** keep zmm out of latency-critical single-thread code such as the sampler and tokenizer. The license drop is per core and lasts milliseconds.
- **Decode is DDR-bound everywhere**, so width only changes prefill and high-$M_e$ experts. RustingStrata: "Build does not change decode: memory bandwidth limits it."

`isa-regime --cpu zen4-epyc` prints `zmm_over_ymm_int8_gain: 1` and the double-pump note.

---

## 2. How Each Framework Optimizes for x86 (mechanism matrix, cited)

| Mechanism | llama.cpp (ggml-cpu) | SGLang `sgl-kernel` cpu | vLLM `csrc/cpu` | KTransformers `kt-kernel` | Strata / RustingStrata | TensorFold | LiteRT-LM | MLX / MLX-LM |
|---|---|---|---|---|---|---|---|---|
| ISA dispatch | Runtime per variant; `quants.c:106–119` VNNI+VL → AVX-VNNI → maddubs | Compile-time AVX-512 (+AMX via oneDNN brgemm) | `cpu_isa.cpp`; AMX-FP8 gated by CPUID 0x1E.1 EAX[4] | AMX / AVX-512 builds; VBMI emulation | x86-64-v3 + AVX-512VL runtime copy; no AVX2 → "~10× slower" (`main.rs:2339`) | Zig `@Vector(8,f32)` mulAdd, x86_64_v3 | XNNPACK/YNNPACK microkernels | x86 unsupported (scalar fallback) |
| AMX | Q4_0/Q4_1/Q8_0/Q4_K/Q5_K/Q6_K/IQ4_XS, TILE 16/16/32 (`amx/common.h`); **dense only** | `at::cpublas::brgemm` when $M>4$ | Hand micro-GEMM; per-call `_tile_loadconfig`; attention AMX + `_tile_release` | Raw `tdp*` 2×2×4 / 1×3×3 tile patterns; BF16/INT8/INT4 | none | none | none (via XNNPACK only) | none |
| Weight layout | Repack buffer: q4_0/q4_K/iq4_nl 8×8, q8_0 4×8 (`repack.cpp:4930–5143`); GEMM when nrows>3 | VNNI `[K/2,N,2]` / `[K/4,N,4]` + comp | VNNI-packed blocks | `[N_blk][K_blk]` VNNI panels, BLOCK INT8 (32,32,64; 64,3584) | Group-major Q-blocks; 32-entry LUT codebooks | row-major | XNNPACK packed | — |
| MoE CPU path | `mul_mat_id`: thread 0 counting-groups rows (`ggml-cpu.c:1736–1890`); **experts sequential, whole team**; tiled K-quant per expert at ≥8 rows | Counting sort `moe_align.h:20–68`; fused gate/up + SiLU + down; `avg_M = M·topk/E`; shared expert fused (`add_mul_stub`) | `cpu_fused_moe.cpp` OpenMP | Per-expert AMX at avg $M_e>4$; **TP split of intermediate dim per NUMA node** (`moe-tp.hpp:89–130`) | CPU computes *misses* only; `CPU_MISS_MAX=16`; VNNI-512 only for ≥8-token groups | — | — | — |
| Hybrid GPU+CPU MoE | `--override-tensor`-style placement only; no per-step split | — | — | Static `gpu_experts_mask` (top-frequency); `cudaLaunchHostFunc` + pinned slots | **Per-step makespan split** `share = L/(L+kR)`; prefill CPU share ≤8 tok, limit ≈ 3.4·F(ms); next-layer top-4 L3 prefetch (+5.8%) | — | — | — |
| CPU↔GPU signal | — | — | — | Host function in stream | **WC-BAR mailbox**: `_mm_stream_load_si128` 64 B line reads + SeqCst fences (`cpu_worker.rs:160–238, 349–360`) | — | — | — |
| Barrier / wait | Flat seq_cst counter + `_mm_pause` (`ggml-cpu.c:530–615`); poll `1024·128·poll` rounds | OpenMP / at::parallel | OpenMP | `std::barrier` on hwloc pool | Spin 2 ms → sleep 50 µs; `wait_req_hot` keeps peers spinning (10.4 → 9.1 ms/tok) | Spin 500k → park | pthreadpool | — |
| NUMA | `DISTRIBUTE = thread % nodes`; no weight partitioning; chunking off under NUMA; warns on numa_balancing | `numa_utils.cpp` membind + strict + setaffinity; `shm.cpp` all-reduce (32 MiB, fp32 sum) | `shm.cpp` 4 MiB/thread double-buffered, ≤8 ranks | hwloc; per-node TP slices + `merge_results` | Exactly 2 nodes: per-node slice + task counter (+9.7%); `iommu=pt` 7.7–9.2 → 12.3 GB/s | none | none | — |
| Core selection | `cpu_count_math_cpus` counts P-cores, skips SMT (CPUID 7/0x1A) **but never pins** | taskset by rank | OMP binding | hwloc | **1 worker / physical core; never SMT; main core excluded (+1 at ≥17 cores); hybrid P−1+E/2; ≤32**; `--pool-affinity measure` | ≤8 threads, setaffinity | Affinity on Android only | — |
| Multimodal x86 | `mtmd`: stb_image decode, `ggml_conv_2d` (im2col) patchify, llamafile sgemm F16/BF16 (`_mm512_dpbf16_ps`); **separate threadpool, `poll=0`**, 4 threads default | `conv3d.cpp` patch embed **without im2col**; conv1d im2col + brgemm; flash-attn BLOCK_M 512 / N 768; M-RoPE `rope.cpp:502–557` | Torch SDPA / custom attention AMX | — | CPU picture encoder capped at 16 threads (pinned: 74–193 s vs 10.1 s) | — | stb + stbir resize; PFFFT log-mel; PLE host gather | Apple-only |

**Takeaways:**
- (a) Nobody implements a closed-form CPU-vs-PCIe expert crossover. Strata is empirical, Magnitude only counts `cpu_misses_per_step`, and KTransformers uses a static mask.
- (b) Nobody runs MoE experts concurrently in CCD-local groups.
- (c) Only llama.cpp caches `LDTILECFG`, and it is also the only AMX user that never releases tiles.
- (d) Only SGLang's conv3d avoids im2col for patch embedding.

---

## 3. Pure-CPU MoE on x86

### 3.1 Regime law per expert

The tokens routed to expert $e$ form a GEMM with $M_e$ rows over $W_e$ ($3HI$ weights). Uniform routing gives $\bar M_e = M \cdot k / E$ (SGLang `moe.cpp:342–343`).
- Decode on a DeepSeek-V3-like model ($k=8$, $E=256$) gives $\bar M_e = 0.03 M$. **Every expert is at $M_e \in \{1,2\}$ until $M \gtrsim 130$**, so expert compute is DDR-bound on every ISA.
- The only lever is bytes: lower-bit weights, fewer CCD/NUMA hops, and no duplicate reads.
- **AMX dispatch per expert, not per layer.** At prefill $M_e$ is long-tailed. Use $M_e > M^*_{AMX}$ (≈3–4) per expert, which KTransformers approximates with the average.
- **Counting sort beats comparison sort.** Bucket `(token, slot)` pairs by expert with one histogram + prefix-sum + scatter. This costs $O(Mk + E)$ and is cache-friendly at $E \le 512$ (SGLang `moe_align.h:20–68`; llama.cpp does it serially on thread 0).
  - Parallelize the histogram by thread-private counts once $Mk > \sim 4\text{K}$. Below that the single-thread scan (~1 µs) is cheaper than a barrier.

### 3.2 Schedule: whole-team-per-expert vs CCD-local expert groups

llama.cpp runs `for e in active_experts: team(all threads).gemv(W_e)`, with a barrier after each. At decode that is $k$ GEMVs × (gate/up, down) = **16 full-team barriers per MoE layer**.

On Genoa with a 94-thread team:
- Flat counter: 94 × 80 ns ≈ **7.5 µs** per barrier.
- Hierarchical (per-CCD then cross-CCD): ≈ **1.5 µs** per barrier.
- Per token (61 layers × 4 barriers): flat 8.3 ms cross-socket vs hierarchical 0.36 ms (`numa-plan --cpu zen4-epyc --sockets 2`).

**Law (CCD-local expert groups).** With $C$ CCDs and $k$ active experts, give expert $e$ a CCD group of $g = \lfloor C/k \rfloor$ CCDs (Genoa top-8: 1 CCD each; Turin 16 CCD: 2) and run all experts concurrently.
- Each expert streams through its own GMI link.
- Each group syncs through its own L3, at ~20 ns per line instead of ~80 ns.
- The barrier tree has one cross-CCD stage per layer.
- Bandwidth is conserved: $k$ groups × 60 GB/s ≥ socket DDR once $k \ge 6$.
- **Fallback:** when $k < C_{needed}$, for example Mixtral top-2 on 12 CCDs, split each expert's $N$ across $\lceil C/k \rceil$ CCDs instead.

### 3.3 Fused expert: what "L2-resident" must actually mean

The brief's model says that keeping `[M_e, I_tile]` in a 1–2 MB L2 means intermediates never touch DDR. **SGLang does not do this.**
- `ic1 = [M·topk, 2I]` (gate‖up) and `ic2 = [M·topk, I]` are allocated per invocation (`moe.cpp:875–942`).
- Gate/up is a full GEMM pass, then SiLU, then Down is another full pass.
- At decode this is harmless: $M=1$, $k=8$, $I=2048$ bf16 gives ~24 KB, which stays in L2.
- At prefill $M = 4096$ gives $4096 \cdot 8 \cdot 2048 \cdot 2 \cdot 3 \approx 400$ MB written and read back. That is **~0.8 GB of extra DDR traffic per MoE layer**.
  - DeepSeek-V3: +13% on top of 6.3 GB of expert weights.
  - Qwen3-30B-A3B ($H = 2048$, $I = 768$, 128 experts): ~0.30 GB vs 0.34 GB of weights, i.e. **+90%**.

**Correct design (per thread, per expert):**
```
for each (expert e, M-block m of BLOCK_M rows, I-tile i of I_t columns)  -- one task
    G = A[m] · Wg[:, i] ; U = A[m] · Wu[:, i]        # AMX, [BLOCK_M, I_t] in tiles/L1
    Hm = silu(G) * U                                   # registers, bf16 → VNNI A-panel layout
    Y_partial[m] += Hm · Wd[i, :]                      # [BLOCK_M, H] fp32 per-thread accumulator
reduce Y_partial over I-tiles (owner-computes per m-block, or atomic-free 2-stage)
```

- **Footprint:** $BLOCK\_M \cdot I_t \cdot 2$ B for Hm plus $BLOCK\_M \cdot H \cdot 4$ B for Y. With $BLOCK\_M = 32$, $I_t = 256$, $H = 7168$ this is 16 KB + 917 KB, so it fits a 2 MB L2 (SPR/GNR) or a 1 MB L2 (Zen 4) with $BLOCK\_M = 16$. SGLang's own L2 budget constant is 1 MiB (`common.h:373`).
- **Trade-off:** splitting $I$ across threads forces a reduction of $Y$ over $I/I_t$ tiles. Per (expert, m-block) this costs $(I/I_t - 1)\cdot BLOCK\_M \cdot H \cdot 4$ bytes, but it stays in L2/L3, whereas the unfused design costs $2 \cdot 3 \cdot M k I$ bytes of DDR.
  - Use it when the $M\cdot k$ rows of the layer exceed ~1 MB of intermediates, i.e. prefill.
  - At decode keep SGLang's simpler form.
- The KTransformers `moe-tp.hpp` intermediate-dim split is the same decomposition at socket granularity.

### 3.4 Dequant into AMX (W4A16 / W4A8 / FP8)

1. **Unpack once per weight panel and reuse it over $M_e$ rows.** AMX needs the B panel in VNNI layout inside a ≤1 KB tile. Expand int4 with `vpand`/`vpsrlw` (uniform) or `vpermb` (codebook), write a 16×64 B staging panel, then `tileloadd`. The staging write is $c_s$ in §1.3.
2. **W4A8 (INT8 AMX):** keep per-group scales outside the tile, run one `tdpbssd` per K-group, and apply `scale_g × acc` in fp32 between groups. The K-group must be a multiple of 64 so a group never straddles a `tdp` op (KTransformers INT4 BLOCK_K 64).
3. **W4A16 / FP8 (BF16 AMX):** FP8→BF16 is a bit shift for the exponent rebias (SGLang `vec.h:151–182`) or `vpermi2b` 128-entry LUT (KTransformers). BF16 AMX has half the INT8 rate, so W4A8 is ~2× faster at prefill when the accuracy gate allows activation int8.
4. **Prepacking wins at load time:** $c_s = 0$, giving $M^*_{AMX} = 2$, at the cost of ~1.0–1.1× memory (llama.cpp AMX buffer type).

### 3.5 Across sockets: TP vs EP vs DP

| Strategy | Per-token decode time | Imbalance | Collectives / layer | Memory |
|---|---|---|---|---|
| Single socket | $A / BW_s$ | — | 0 | 1× |
| **TP (expert intermediate split per node)** | $A/(S\cdot BW_s) + L\,c\,(\lambda + \text{msg}/BW_x)$ | **1.0** (every expert balanced) | 1–2 small all-reduce (`shm`) | 1× |
| EP (experts striped by node) | $(1-\phi)A/BW_s + \phi A\,\iota/(S\,BW_s) + 2L(\lambda + \ldots)$ | $\iota = E[\max]/E[\text{mean}]$ = **1.27** (2 sockets, top-8, batch 1); 1.16 at 3 tokens | 2 all-to-all | 1× |
| DP (replicas) | $A/BW_s$ per request | — | 0 | **S×** |

DeepSeek-V3 decode ($A = 20.8$ GB active, Q4):

| Platform | Single socket | TP | EP |
|---|---|---|---|
| 2× Genoa | 60.2 ms | **30.8 ms** | 42.3 ms |
| 2× GNR | 45.1 ms | **23.2 ms** | 32.0 ms |

The collective is ~5.5 µs (5 µs latency + 7168×4 B / 60 GB/s). TP's overhead is $61 \cdot 2 \cdot 5.5$ µs = 0.67 ms, which is <3% of the step.

**Shm all-reduce physics.** SGLang `shm.cpp` uses a naive reduction below 1 MiB and fp32 sums, with a 32 MiB maximum buffer. vLLM uses 4 MiB per thread, double-buffered, ≤8 ranks.
- At decode the message is one hidden vector (28 KB fp32), so latency dominates and one-shot naive reduction is optimal.
- The reduction must be fp32 or a fixed-order bf16 tree for batch invariance.

**NPS / SNC law.**
- NPS4/SNC4 gives each node $BW_s/4$. Round-robin threads over unpartitioned weights fetch $(n-1)/n$ = 75% of bytes remotely.
- Use NPS>1 **only** with node-sharded weights (first-touch by the owning team, or `mbind`) and one barrier team per node. Otherwise use NPS1.
- llama.cpp `DISTRIBUTE` does `thread % nodes` without partitioning weights, which is the bad case. It also disables dynamic chunking under NUMA (`ggml-cpu.c:1507–1560`), which makes it worse.
- Disable kernel NUMA balancing; llama.cpp warns about it at `ggml-cpu.c:719–723`.

---

## 4. Hybrid GPU + x86 MoE: CPU-Computes-Misses vs PCIe Weight DMA

### 4.1 Derivation

Take one missed expert $e$ (weights not resident in VRAM) with $M_e$ routed tokens. Define $B_e = 3HI\,b_w$ and $\text{FLOPs}_e = 6 M_e H I$ (SwiGLU gate, up, down).

$$T_A(M_e) = \frac{B_e}{BW_{PCIe}} + \frac{6M_eHI}{F_{GPU}} \qquad \text{(stream the expert's weights to the GPU and compute there)}$$

$$T_B(M_e) = t_{fix} + \max\!\Big(\frac{B_e}{BW_{DDR}},\; \frac{6M_eHI}{F_{CPU}}\Big) \qquad \text{(compute in place on the CPU)}$$

Here $t_{fix} = t_{doorbell} + 2M_eH\,b_{act}/BW_{PCIe}$ for activation in and result out.

**Marginal law.** Once the layer's activations are on the host for any CPU expert, $t_{fix}$ is sunk. If $BW_{DDR} > BW_{PCIe}(1 - F_{CPU}/F_{GPU})$, the CPU's memory floor $B_e/BW_{DDR}$ is always below $T_A$, so the crossing lies on the CPU's compute branch:

$$\frac{6M_e^*HI}{F_{CPU}} = \frac{3HIb_w}{BW_{PCIe}} + \frac{6M_e^*HI}{F_{GPU}} \;\Longrightarrow\; \boxed{M_e^* = \frac{b_w}{2\,BW_{PCIe}\,\big(1/F_{CPU} - 1/F_{GPU}\big)} \approx \frac{F_{CPU}\,b_w}{2\,BW_{PCIe}}}$$

Properties, all asserted by `--self-test`:
- **Invariant to $H$, $I$ and $BW_{DDR}$.** Expert shape cancels because both the byte and FLOP terms scale with $HI$. DDR only sets $M_{ridge} = b_wF_{CPU}/(2BW_{DDR})$, the $M_e$ where the CPU turns compute-bound, and $M_{ridge} < M_e^*$ always holds when $BW_{DDR} > BW_{PCIe}$.
- **Halves per PCIe generation, and scales linearly with CPU TOPS and with weight bits.** Lower-bit experts favor PCIe *less*: fewer bytes make the DMA cheaper, but $b_w$ multiplies both sides equally. The crossover drops proportionally.
- **Standalone crossover** (the only CPU expert in the layer): solve $T_B = T_A$ including $t_{fix}$. This is piecewise linear and solved exactly by bisection in `MoeCfg.standalone_m_star`. It is always $< M_e^*$.

### 4.2 Worked numbers (`hybrid-moe`)

| Host (CPU TOPS, link) | $B_e$ | DMA/expert | CPU floor | $M_{ridge}$ | **$M_e^*$ marginal** | $M_e^*$ standalone |
|---|---|---|---|---|---|---|
| SPR AMX 20 T, PCIe4 x16 (25.2 GB/s), DDR 230 GB/s | 24.8 MB | 983 µs | 108 µs | 24 | **235** | 183 |
| same, PCIe5 x16 | 24.8 MB | 492 µs | 108 µs | 24 | **117** | 101 |
| Xeon 8352V-like 5 T, PCIe4 x8 (14 GB/s), 150 GB/s | 24.8 MB | 1.77 ms | 165 µs | 9.4 | **102** | 91 |
| 5950X-like AVX2 1.5 T, PCIe4 x16, 40 GB/s | 24.8 MB | 983 µs | 620 µs | 10.5 | **16.8** | 16.3 |
| Qwen3-30B-A3B expert ($H$ 2048, $I$ 768), SPR, PCIe4 | 2.65 MB | 105 µs | 11.5 µs | 24 | **235** (invariant) | 123 |

**Consistency with Strata (empirical, DETAILS.md:1214–1222):**
- Strata's `CPU_MISS_MAX=16` and its "CPU computes experts of ≤8 tokens (≤32/64 opt-in)" rule land exactly on the AVX2-class row ($M_e^* \approx 17$). Its 32/64 opt-in matches the AVX-512/AMX rows, scaled by the slower links that Strata targets.
- Strata's prefill limit "≈3.4 × F(ms) tokens", where F is missing-expert bytes over link bandwidth, grows as the link slows. That is the same $\propto 1/BW_{PCIe}$ dependence as $M_e^*$.
- Measured on Xeon 8352V + RTX 5090 over PCIe4 x8: a 4K prompt dropped from 4,272 to 1,828 ms.

**Standalone overhead is about the activation path, not the expert.** At $M_e=1$, $H=7168$:

| Activation path | CPU-side time |
|---|---|
| GPU writes to pinned host RAM | 119 µs |
| CPU reads activations via `MOVNTDQA` 64 B line loads from a WC BAR | 132 µs |
| Uncached 4 B BAR loads | **344 µs**, i.e. +226 µs per token, matching RustingStrata's ~130 µs comment at its 2048 hidden |

### 4.3 Decode: two parallel servers, not a binary choice

At $M_e = 1$ the CPU always wins per expert ($M_e^* \gg 1$), but the CPU pool is one server with rate $R$ (expert bytes/s), and PCIe plus the GPU is a second server with rate $L$. Minimizing the makespan over $n$ misses:

$$\frac{n_{PCIe}}{L} = \frac{n_{CPU}}{R} \;\Rightarrow\; f_{PCIe} = \frac{L}{L+R}$$

The advisor's `decode_pcie_share` is computed from the measured pool rate:

| CPU pool rate $R$ | $f_{PCIe}$ |
|---|---|
| 30 GB/s | 0.46 |
| 12 GB/s | 0.68 |
| 230 GB/s | 0.10 |

Strata ships $L/(L+kR)$ with $k$ fitted at 1.85 (R=30) down to 0.8 (R=12), clamped to [0.10, 0.95]: 4 workers went from 56 to 79 tok/s. Here $k \neq 1$ absorbs per-expert DMA setup and GPU-side compute, which the ideal model omits.

**Rule: fit $k$ on the host, but never ship a binary "all misses to CPU" or "all to PCIe" policy.** The greedy and local-search planner (`--miss-tokens 1,1,1,2,3,5,9,40,300 --gpu-busy-us 800`) gives:
- Experts with ≤40 tokens on the CPU, the 300-token expert over PCIe.
- Makespan 1.28 ms vs 8.9 ms all-PCIe (6.97×) and 2.6 ms all-CPU (2.03×).
- It stays within 0% of brute force on 25 random instances in the self-test.

### 4.4 Doorbell and mailbox physics (WC BAR)

- **Writes CPU→GPU BAR** are posted. WC buffers combine them into 64 B bursts, and `sfence` publishes them. Cost is ~link latency and does not block.
- **Reads GPU BAR→CPU** are non-posted. RustingStrata's ~130 µs per 2048-wide fp32 activation implies ~63 ns effective per 4 B uncached load. Use `MOVNTDQA` (`_mm_stream_load_si128`) on a WC mapping: each instruction fetches a whole 64 B line into a streaming-load buffer, and the next three 16 B loads of that line hit the buffer (RustingStrata `read_wc`, `cpu_worker.rs:349–360`).
  - Better still, have the GPU *push* activations into pinned host memory and poll a host-memory flag. Polling local DRAM costs 0 PCIe reads.
- **Ordering.** WC loads are weakly ordered. After observing `REQ`, issue `mfence`/SeqCst before reading the payload. Fence before and after writing `DONE` (RustingStrata `cpu_worker.rs:160–238`).
  - Mailbox flags sit on their own 64 B line, separate from the payload, so the GPU's write of the flag cannot be observed before the payload lines.
- **Spin policy.** Spin with `PAUSE` for ≤2 ms (one decode step), then sleep 50 µs or use `UMWAIT` on the flag line.
  - RustingStrata `wait_req_hot` keeps the whole pool spinning between layers: 10.4 → 9.1 ms/token.
  - The spinning threads must never sit on the CUDA submit core (§5.4).

---

## 5. Topology, Placement and Barrier Laws

### 5.1 Workers = physical cores − host − GPU submitters; SMT siblings are for aux only

$$W_0 = P_{phys} - 1 - n_{GPU}, \qquad W_{s>0} = P_{phys}$$

Example: SPR with 1 GPU gives 54 workers and 2 reserved cores.
- **No SMT siblings in a barrier team.** Siblings share the FMA/AMX ports, L1 and L2. For compute they add ≤5%. For DDR streaming they lose bandwidth, and stragglers show up in every barrier.
  - Strata, Ryzen AI MAX+ 395: 8 workers on logical CPUs 1–8 (4 cores × 2 threads) gave **67 GB/s**; 8 real cores, 94; 15 cores one each, **146**; 31 with SMT, **123**.
- **Counting cores is not the same as placing threads.** llama.cpp `cpu_count_math_cpus` (`common/common.cpp:172–200`) counts P-cores and skips siblings via CPUID 7.EDX[15] and 0x1A, but **never pins**, so the OS can still co-schedule two workers on one core.
- Pin collision is worse than no pinning. Strata's CPU picture encoder pinned one thread per core collided with the MoE pool: **74–193 s vs 10.1 s** unpinned. Pin disjoint sets, or don't pin.

### 5.2 E-cores (Gracemont/Skymont) and Zen 4c/5c

Let the E-core speed ratio be $r$ (≈0.5–0.6 for int8/bf16 SIMD):
- **Static equal chunks:** speed is $(P+E)\,r / P$, so E-cores help only if $(P+E)\,r > P$. On Raptor Lake with 6 workers + 16 E at $r=0.5$ that is 1.83×.
- **Dynamic chunking** (atomic work counter): $(P + E r)/P$, and no straggler tail.
- **Decode:** if $P \cdot BW_{core} \ge BW_{DDR}$ (here 6 × 25 GB/s ≥ 77 GB/s), E-cores add **zero** bandwidth and only lengthen the barrier. Exclude them from the decode team and include them in prefill with dynamic chunks.
- Strata's choice of $P - 1 + E/2$ workers with `--pool-affinity measure` is an empirical version of this. Its EfficiencyClass read is at `pool.cpp:384`.
- **Zen 4c/5c** cores are full-ISA but have half the L3 per core and lower clocks. Treat them as $r \approx 0.75$ and keep them in separate CCD groups.

### 5.3 CCD law (AMD) and mesh law (Intel)

$$C_{needed} = \Big\lceil \frac{BW_{DDR,eff}}{BW_{GMI}} \Big\rceil$$

Genoa: ⌈345.6 / 60⌉ = **6 of 12 CCDs**. A GEMV team packed onto 2 CCDs is capped at ~120 GB/s, about 35% of the socket.
- 3D V-Cache (96 MB per CCD) only helps if the *working set per CCD* fits, i.e. KV for local attention or a hot expert ≤ ~80 MB. It never helps a decode weight stream.
- Intel SPR/GNR has a monolithic mesh per die: no GMI cap, but SNC splits L3 and memory controllers. The same rule applies with "SNC domain" in place of "node".

### 5.4 Barrier cost and wait policy

- **Flat seq_cst counter:** $n \cdot t_{line}$. Every arrival is an RFO on one line (llama.cpp `ggml-cpu.c:585–615`). 94 threads × 80 ns = **7.5 µs**.
- **Hierarchical:** $c \cdot t_{intra} + g \cdot t_{cross}$. Arrive on a per-CCD/SNC line, then the group leaders arrive on a global line. For 8 × 20 ns + 12 × 80 ns ≈ **1.1–1.5 µs**.
- **Wait policy:**
  - Spin with `PAUSE`. On SPR `PAUSE` is ~140 cycles, on Zen ~65, so tune spin counts *in time, not iterations*.
  - Escalate after ~one decode step (≈2 ms) to `UMWAIT`/`TPAUSE` with a C0.1 deadline, or to a futex.
    - WAITPKG (CPUID 7.ECX[5]) exists on Intel Tremont, Alder Lake and SPR or later.
    - AMD offers `MONITORX`/`MWAITX` (CPUID 0x80000001.ECX[29]) instead. Probe for it; don't assume it.
  - llama.cpp polls `1024·128·poll` rounds with plain pause and has no WAITPKG.
- **GPU-submit reservation (B44):** spinning compute pools and OpenMP teams with `OMP_WAIT_POLICY=active` or a large GOMP spin count must exclude the cores running the CUDA/HIP/Vulkan submit and driver threads. If they don't, kernel launches are delayed by a full scheduler quantum (1–4 ms), which turns into GPU bubbles.
  - Strata `--aux-cpus auto` moves driver threads (found via `/proc/self/task`) onto the host core's SMT siblings.
  - llama.cpp `mtmd` gives the vision encoder a separate pool with `poll=0` (`mtmd-subcontext.cpp:36–55`).

---

## 6. Multimodal on x86: Encoders are GEMM-bound, Frontends are Placement-bound

### 6.1 ViT/SigLIP compute-bound law

For a token-batched bf16 GEMM with $N$ patches, arithmetic intensity is $2N\,dk/(2\,dk) = N$ FLOP per weight byte. The AMX ridge is $F/BW \approx 30\,\text{TFLOPS} / 230\,\text{GB/s} \approx 130$. Every real image is $N \in [729, 5184] \gg 130$, so **a vision encoder at BS=1 is compute-bound on every x86 path. Peak matrix FLOPs set the time; DDR does not.** Attention's share of FLOPs is

$$\phi_{attn} = \frac{4N^2d}{4N^2d + 2N\,d\,(4d + 2d_{ff})} \approx \frac{N}{N + 6d} \quad (d_{ff} = 4d)$$

Flash-style attention tiling matters when $N \gtrsim 6d$. Windowed attention (Qwen2.5-VL) moves $\phi$ from 0.39 to 0.08.

| Encoder (`multimodal-pipe`) | Patches → tokens | TFLOP | $\phi_{attn}$ | AMX bf16 | AVX-512 bf16 | AVX2 fp32 | GPU (reference) |
|---|---|---|---|---|---|---|---|
| Qwen2-VL 675M, 1008², p14, merge 2, t 2 | 5184 → 1296 | 11.4 | 0.386 | **380 ms** | 1425 ms | 5701 ms | 38 ms |
| Qwen2.5-VL windowed (64-patch windows, 4 full layers) | 5184 → 1296 | 7.6 | 0.079 | 253 ms | — | — | — |
| Gemma 3 SigLIP 400M, 896², p14 | 4096 | 5.36 | 0.389 | **179 ms** | 671 ms | 2682 ms | 17.9 ms |
| SigLIP 384² | 729 | 0.65 | — | 21.6 ms | — | 325 ms | — |
| Whisper-large-v3 encoder, 30 s (hand estimate at the same rates) | 3000 frames → 1500 | ~2.3 | ~0.16 | ~77 ms | ~290 ms | ~1.15 s | ~8 ms |

**Ratios are fixed by ISA, not model.** With the advisor's effective rates, AMX : AVX-512 BF16 : AVX2 FP32 = 3.75 : 1 : 0.25, so AMX is **15× faster than AVX2 and 3.75× faster than AVX-512 BF16**. The brief's "4–10×" understates AMX vs AVX2 and overstates it vs AVX-512.

On Zen 4/5 (no AMX), AVX-512 BF16 `vdpbf16ps` is the ceiling: Zen 4 has 2×256-bit and Zen 5 has 4 pipes. A 1008² image on a 96-core Zen 4 costs ~1–1.5 s.

**Engine status:**
- **llama.cpp mtmd** runs the encoder through ggml-cpu. AMX kernels exist only for Q4_0, Q4_1, Q8_0, Q4_K, Q5_K, Q6_K and IQ4_XS (`amx/common.h:106–114`). mmproj encoders typically ship as F16/BF16, so they run on llamafile-sgemm AVX-512/AVX2, leaving the 3.75–15× AMX gap unused.
  - It uses a 4-thread default pool (`mtmd.cpp:597`) with `poll=0`, separate from the LLM pool (`mtmd-subcontext.cpp:36–55`).
- **SGLang CPU** has AMX bf16 GEMM plus `conv3d.cpp` (35–162) and `rope.cpp` (502–557).
- **vLLM CPU** has AMX attention (`cpu_attn_amx.hpp:414`) and oneDNN GEMM.

### 6.2 Patchify: im2col is not the cost; K-padding and fusion are

- **Adversarial correction.** With stride = kernel (non-overlapping patches), im2col is a *permutation*, not a duplication.
  - llama.cpp's `ggml_conv_2d` patch embed (`mtmd-graph.cpp:344`) costs one image copy: 1008²×3×4 B ≈ 12 MB, ≈0.05–0.1 ms.
  - The patch GEMM itself is 5184·1176·1280·2 ≈ 15.6 GFLOP, **0.14% of the encoder**.
  - "Zero-im2col" is a memory-footprint nicety, not a speedup.
- **What matters:**
  1. **Pad K to the micro-kernel step** while packing:

     | Model | K | bf16 (32-element step) | int8 (64-element step) |
     |---|---|---|---|
     | Qwen2-VL | 1176 | → 1184 | → 1216 |
     | SigLIP | 588 | → 608 | — |

     Padding avoids a scalar K-tail on every one of the $N$ rows.
  2. **Fuse rescale, normalize and dtype cast into the panel pack.** One pass instead of three, and the fp32 image never materializes.
  3. For Qwen2-VL's temporal patch ($t=2$), SGLang's `conv3d.cpp` packs `[t, p, p, C]` directly into the GEMM panel.

### 6.3 M-RoPE, audio frontends and the PLE gather

- **M-RoPE** is $O(Nd)$ elementwise and negligible in FLOPs. Two things to get right:
  - **Hoist the trig.** Positions are identical across layers, so compute a `[N, d/2]` cos/sin table once per image, not per layer: 32× fewer `sin`/`cos` calls.
  - **Correctness.** The t/h/w sections (e.g. [16, 24, 24]) must index the *rotate-half* layout. A vectorized gather per section is the SGLang `rope.cpp` pattern.
- **Audio frontends** are negligible at ~50 MFLOP for 30 s:
  - llama.cpp `mtmd-audio.cpp:164` uses its own single-threaded mixed-radix FFT with an $O(n^2)$ DFT fallback for odd factors. Whisper's $n_{fft} = 400 = 2^4 \cdot 25$ hits the length-25 DFT.
  - LiteRT-LM uses PFFFT, which is 128-bit SSE on x86, at power-of-two sizes 512/1024 (`audio_preprocessor_pffft.cc:118–147`). It rebuilds `pffft_new_setup` on each `PcmFramesToSpectrogram` call: per-chunk twiddle recomputation in streaming mode.
  - Neither matters next to the encoder. The conv1d stem (k=3, 128→1280→1280, stride 2) is ~17 GFLOP, <1%.
- **PLE / large embedding gathers** (Gemma 3n style: 256 × 35 layers × 2 B = 17.9 KB per token-row):
  - **DRAM-resident:** a 17.9 KB row is 280 sequential lines, so hardware prefetchers already stream it. The gather is bandwidth-bound and `_mm_prefetch` of the next rows gains only ~6% (1.63 → 1.53 ms per 1024 tokens).
  - **mmap/SSD-resident** (80 µs per 4 KB page, 5 pages per row): page faults serialize, giving 409.6 ms per 1024 tokens. Issuing reads $D = \lceil t_{lat} \cdot BW / row \rceil$ rows ahead (async `madvise(WILLNEED)`/io_uring) at depth 10 gives **41 ms (10×)**.
  - In decode, issue the next token's PLE row *at sampling time*. It is needed at layer 0 of the next step.

### 6.4 CPU-frontend + GPU-LLM disaggregation traps

1. **Decode and preprocess are not the bottleneck.** At ~100 MP/s/core decode and ~200 MP/s/core resize/normalize (*assumed*), a 1 MP image costs ~15 core-ms. Four images/s need 0.06 cores. Size the pool as $\lceil \text{img/s} \cdot MP \cdot (1/r_{dec} + 1/r_{pre}) \rceil$ and *nothing more*.
   - llama.cpp decodes with stb_image (`mtmd-helper.cpp:464`, SSE2 IDCT). libjpeg-turbo AVX2 is ~2× faster, which is irrelevant at these rates.
2. **Thread explosion is the real trap.**
   - An image processor in the serving process (torch/OpenMP) spawns one spinning thread per logical CPU after every op.
   - Combined with a spinning MoE pool and a CUDA submit thread, it oversubscribes 2–3×. Every barrier then waits a scheduler quantum (1–4 ms), and kernel launches stall.
   - Frontend pools must be (a) bounded to the size above, (b) passive-wait, and (c) on a cpuset disjoint from both the barrier team and the submit cores (§5.4).
   - Strata's measured pin collision: 74–193 s vs 10.1 s.
3. **`mm_hash` must enter the prefix-cache key.** Placeholder token IDs are *identical* for every image.
   - A KV prefix cache keyed only on token IDs silently reuses another image's KV.
   - Mix a content hash of the media bytes into the block hash for blocks overlapping the image span. vLLM and SGLang both do this.
   - Separately, cache encoder outputs keyed by that hash: a repeat image skips the 179–380 ms AMX encode.
4. **CPU-vs-GPU ViT placement law.** Run the encoder on the CPU only if all three hold:
   - (a) $t_{vit,cpu} \le$ the TTFT budget.
   - (b) Image capacity $C_{free}/(t_{vit,cpu} \cdot C_{pool})$ img/s ≥ the arrival rate, using free cores *after* the MoE/barrier team.
   - (c) The GPU is the decode bottleneck. Every GPU ViT steals $t_{vit,gpu}$ (18–38 ms) from decode unless it runs on a separate stream with spare SMs.

   Example: `--moe-busy-cores 40 --images-per-s 4` on SPR leaves 13 free cores, a capacity of 0.61 img/s, so **GPU**. Since a compute-bound ViT reads only ~1.35 GB of bf16 weights per image, it adds negligible DDR contention, so (b) dominates, not bandwidth.

---

## 7. Adversarial Corrections to the Brief

| # | Brief claim | Verdict | Correction |
|---|---|---|---|
| 1 | Zen 4 wins because AVX-512 gives "32 ZMM registers" | **Partly wrong** | AVX-512VL on *ymm* also gets 32 registers plus masking. Zen 4 width gain is **1.0×** (double-pumped). zmm only helps for 64-entry `vpermb` LUTs and decode density (§1.5). |
| 2 | LDTILECFG is a "50-cycle reconfig hazard" | **Unverified** | No vendor number. Treat it as a cost to amortize: cache the config per thread as llama.cpp does, never reload per micro-tile (vLLM reloads per micro-GEMM; KTransformers' guard is commented out). The XSAVE cost (+8 KB tile data, ~10 KB total) is the larger trap. Release tiles once at the end of each op's tile phase (never per micro-tile) and invalidate the cached config. llama.cpp never releases, so preempted workers carry dirty tile state. |
| 3 | AMX beats AVX512-VNNI GEMV at $M \ge 2..4$ | **Refined** | $M^* = \lceil (c_s + c_{amx})/c_{vec} \rceil$ = 2 with prepacked weights, 3 with staging. With memory-bound $t_{mem}$ dominating at Q4, **AMX wins from M=4** on SPR K=7168. Below that, VNNI ties at the memory floor. |
| 4 | SGLang's fused MoE keeps `[M_e, I_tile]` L2-resident | **Wrong** | `ic1`/`ic2` are invocation-wide buffers (`moe.cpp:875–942`). At M=4096 this is ~400 MB of DDR round-trip per layer. True L2 residency needs a per-thread `[BLOCK_M, I_t]` loop with fp32 Y partials (§3.3). |
| 5 | x86 wins misses "because DDR5 > PCIe" | **Wrong mechanism** | $M_e^*$ is **independent of DDR bandwidth**: $M_e^* \approx F_{CPU} b_w / (2BW_{PCIe})$. DDR only sets the CPU's ridge. The CPU wins because its *compute* beats *DMA plus GPU compute* below $M_e^*$. |
| 6 | Decode: send all misses to CPU | **Suboptimal** | Two parallel servers. $f_{PCIe} = L/(L+R)$ is 0.10–0.68. All-CPU is 2× slower than the optimal split on the worked example. |
| 7 | Keep everything CCD-local | **Wrong for decode** | A decode GEMV must span ≥ $\lceil BW_{DDR}/BW_{GMI} \rceil$ CCDs (6 of 12 on Genoa). CCD-locality is for *barrier groups* and *per-expert teams*, not for the stream. |
| 8 | Vision encoders get "4–10×" from AMX | **Understated** | 15× vs AVX2 fp32, 3.75× vs AVX-512 BF16. "Zero-im2col" is worth <0.1%. |
| 9 | llama.cpp uses AMX for MoE | **False** | The AMX extra-buffer `supports_op` returns false for every op except `GGML_OP_MUL_MAT` (`amx.cpp:149`), so `MUL_MAT_ID` experts run on AVX-512/AVX2 repacked paths, sequentially per expert inside one op (`ggml-cpu.c:1736–1890`). |
| 10 | NPS4 always helps | **Conditional** | NPS4 gives 86 GB/s per node. A NUMA-unaware engine's reads are 75% remote. Use NPS4 only with per-node teams and a shm all-reduce; otherwise run NPS1. |

---

## 8. Audit of `inference-runtime-skills` (`454e4d2`) and Proposed Additions

### 8.1 x86 blind spots B32–B45

| ID | Location | Blind spot | Consequence |
|---|---|---|---|
| **B32** | `scripts/route.py:46`, `212–240` | `VALID_VENDORS` has no x86. The vendor branch runs *before* `driver == "cpu"`. | An `intel` CPU routes to the Xe2/WebGPU skill, an `amd` CPU to RDNA/CDNA, and `--driver cpu` to ARM KleidiAI. The `nvidia` branch is an `elif` chain, so a **GPU + x86-CPU MoE hybrid never receives any CPU skill**. The ARM skill's description claims "x86 (AVX-512 VNNI/AMX)" coverage but contains no x86 law, and its "L2-tile iff $M \ge 32$" gate contradicts AMX $M^* \approx 3$–4. |
| **B33** | `skills/router/scripts/detect_hardware_and_runtime.py:263–281`, `359–416` | No `/proc/cpuinfo` flags, `/sys/devices/system/node`, L3 `shared_cpu_list` groups, `thread_siblings_list`, or `cpu_capacity`/hybrid core type. | Cannot distinguish AVX2 / AVX-VNNI / AVX-512 / AMX, CCDs, SNC/NPS, or P vs E. |
| **B34** | none | AMX lifecycle: `ARCH_REQ_XCOMP_PERM` per process, LDTILECFG caching, tile release / 8 KB XSAVE. | SIGILL on first `tileloadd`, or a per-call reconfig/XSAVE tax. |
| **B35** | none | `maddubs` u8 × s8 → s16 saturation; the sign trick wraps at −128. | Silent accuracy loss in AVX2 Q8 kernels. |
| **B36** | none | LUT-width law: 16-entry `pshufb` vs 64-entry `vpermb` (VBMI). | Wrong dequant path for 5–6 bit and FP8/FP4 → bf16. |
| **B37** | none | CCD / GMI cap, NPS/SNC remote-read share. | Decode teams packed onto 2 CCDs run at ~35% of socket bandwidth. |
| **B38** | ARM skill only | SMT siblings, E-cores and Zen-c cores in barrier teams. | Straggler tails, and 67 vs 146 GB/s from SMT placement alone. |
| **B39** | `skills/common/moe-routing-and-out-of-core-streaming` (~line 39: UMA law only) | No discrete-GPU + x86 law $M_e^* = b_w/(2BW_{PCIe}(1/F_{cpu} - 1/F_{gpu}))$ and no $L/(L+R)$ decode split. | Binary CPU/GPU miss policies, 2–7× off optimal. |
| **B40** | forensics | Not recorded: llama.cpp never uses AMX for `MUL_MAT_ID`, and runs experts sequentially per op. | Mis-attributes x86 MoE slowness. |
| **B41** | — | The common belief that SGLang's fused MoE is L2-resident is false (`ic1`/`ic2` invocation-wide). | ~0.8 GB per layer of hidden DDR traffic at prefill. |
| **B42** | `sub-20us-pcie-roce-...` is NVIDIA-only | No multi-socket TP vs EP vs DP law, `shm_allreduce` or NPS policy. | EP chosen by default: ~1.38× slower than TP on 2S (Zen 4 and GNR). |
| **B43** | none | CPU multimodal laws: ViT compute-bound ($N \gg$ ridge), $\phi_{attn} = N/(N+6d)$, mm_hash in the prefix key, CPU/GPU ViT placement. | Encoders run on AVX2/F16; cross-image KV reuse. |
| **B44** | none | GPU-submit-thread core reservation for spinning CPU pools. | 1–4 ms launch stalls → GPU bubbles. |
| **B45** | none | Barrier topology (flat $n\,t_{line}$ vs hierarchical) and wait policy (PAUSE → UMWAIT/MWAITX → futex). | 7.5–10 µs barriers × 2–3 per layer × 61 layers. |

### 8.2 Implemented Skill Mapping (`skills/`)

| Layer | Canonical Skill | Role in x86-64 CPU, Hybrid MoE & Multimodal Stack |
| :--- | :--- | :--- |
| **Platform (`x86-cpu`)** | [`x86-avx512-amx-numa-and-hybrid-moe`](../../skills/platforms/x86-cpu/x86-avx512-amx-numa-and-hybrid-moe/SKILL.md) | Canonical 7th-track platform skill: `AVX2`/`AVX-VNNI`/`AVX-512`/`AMX` $M$-regime dispatch, `VPMADDUBSW` saturation & `TILERELEASE` guards, Zen 4/5 CCD `GMI` span & hierarchical `1.5 µs` barriers, 2-socket `shm_allreduce` TP > EP, $M_e^*$ + $L/(L+kR)$ hybrid GPU+x86 MoE with `MOVNTDQA` WC BAR vs cached mailboxes, and `AMX-BF16` `ViT` + host `PLE` gather ([`x86_cpu_moe_and_numa_advisor.py`](../../skills/platforms/x86-cpu/x86-avx512-amx-numa-and-hybrid-moe/scripts/x86_cpu_moe_and_numa_advisor.py)). |
| **Common** | [`m-regime-matmul-and-quant-ladders`](../../skills/common/m-regime-matmul-and-quant-ladders/SKILL.md) | 4-tier $M$-regime dispatch, `bsums` zero-point hoisting, and cold-LLC crossover calibration. |
| **Common** | [`moe-routing-and-out-of-core-streaming`](../../skills/common/moe-routing-and-out-of-core-streaming/SKILL.md) | Counting-sort expert bucketing, quantize-once scatter, and `ClassLRU` / `CLOCK` expert residency. |
| **Common** | [`memory-arbitration-elastic-kv-and-expert-tiering`](../../skills/common/memory-arbitration-elastic-kv-and-expert-tiering/SKILL.md) | Marginal `s/B` shadow pricing across GPU `ExpertBank`, `KV`, and host DRAM tiers. |
| **Platform (`host-os-storage-io`)** | [`tiered-nvme-uma-and-os-vm-streaming`](../../skills/platforms/host-os-storage-io/tiered-nvme-uma-and-os-vm-streaming/SKILL.md) | `O_DIRECT` / `io_uring` / `IOCP` staging rings, WDDM/UMA budget clamps, and async `PLE` SSD prefetch. |
| **Common** | [`five-gate-verification-and-negative-results`](../../skills/common/five-gate-verification-and-negative-results/SKILL.md) | Enforces Gate `G12` alongside the 5-Gate Verification Contract and negative-result ledger. |

### 8.3 Gate `G12`: x86 CPU and hybrid-MoE fabric

Use the existing `| Gate | Workload | Pass criteria | Catches |` table format (`docs/cross-pollination/multi-agent-and-multi-model-serving.md:118–124`).

| Gate | Workload | Pass criteria | Catches |
|---|---|---|---|
| **G12** | (a) DeepSeek-V3 / Qwen3-MoE Q4 decode on 1S/2S Xeon (AMX) and EPYC (Zen 4/5). (b) GPU + x86 hybrid with 30–60% of experts off-VRAM. (c) Qwen2-VL 1008² and Gemma 3 896² images through a CPU encoder while the LLM decodes. | (1) Decode reaches ≥80% of the STREAM-read roofline (active bytes / $BW_{ddr,eff}$), with the team spanning ≥ the CCD-law count and containing no SMT siblings or E-cores. (2) Measured AMX/VNNI crossover $M$ within ±1 of `isa-regime`. (3) A `maddubs` adversarial vector (a=255, w=−128/127) is bit-exact against a scalar s32 reference. (4) Per-step hybrid miss plan within 10% of the brute-force optimum. No binary CPU/PCIe policy while $0.1 < L/(L+R) < 0.9$. (5) Barrier p99 ≤ 2 µs at ≥64 threads. (6) GPU kernel-launch gap p99 within 5% of idle-CPU baseline while the CPU pool spins. (7) CPU ViT on AMX ≥ 3× faster than AVX-512 BF16. Two different images with identical prompts share **zero** KV blocks. (8) AMX processes start cleanly after `XCOMP_PERM`, and `perf` shows no per-micro-kernel `LDTILECFG`. | B32–B45: x86 misroute, ISA misdispatch, saturation, CCD/SMT/E-core stragglers, binary miss policy, spin-starved submit threads, cross-image KV reuse, AMX lifecycle faults. |

### 8.4 Chimera `D8`: `CCD-Tiled-Hybrid-Expert-Fabric` (KTransformers × SGLang × Strata × llama.cpp × vLLM)

1. **llama.cpp:**
   - Thread-local LDTILECFG cache (`mmq.cpp:160–225`) and repack-at-load extra buffer types (`repack.cpp:4930–5143`).
   - P-core counting via CPUID 0x1A (`common.cpp:172–200`), extended to *pinning* disjoint cpusets.
   - Add end-of-op `tilerelease`.
2. **SGLang sgl-kernel:**
   - Counting-sort `moe_align` (`moe_align.h:20–68`), `shm.cpp` all-reduce and `numa_utils.cpp` binding, `conv3d.cpp` patch pack, M-RoPE.
   - Replace `ic1`/`ic2` with a per-thread `[BLOCK_M, I_t]` gate/up → SiLU → down loop with fp32 Y partials (§3.3).
3. **KTransformers:**
   - AMX MoE kernels (`amx_raw_kernels.hpp:326–448`), per-NUMA TP of $I$ (`moe-tp.hpp:89–130`), XCOMP_PERM probe (`amx_config.hpp:109–140`).
   - Replace the static `gpu_experts_mask` with per-step $M_e^*$ classification.
4. **Strata / RustingStrata:**
   - WC mailbox with flag-line isolation and SeqCst fences, `MOVNTDQA` reads (`cpu_worker.rs:160–238`, `349–360`).
   - $L/(L+kR)$ decode split with online $k$ fit, measured pool affinity, and driver threads moved off pool cores.
   - Prefer GPU-push-to-pinned-host over BAR reads.
5. **vLLM:**
   - ISA dispatch registry (`cpu_isa.cpp:4–17`), AMX attention (`cpu_attn_amx.hpp:414`), and the media hash in prefix-block keys.
6. **New glue:**
   - Hierarchical CCD/SNC barrier with PAUSE → UMWAIT (Intel) / MWAITX (AMD) → futex escalation.
   - The zmm/ymm width probe (Zen 4 → ymm).
   - The G12 harness and `x86_cpu_moe_and_numa_advisor.py` as the planning oracle.

### 8.5 Router and detector patch (pseudocode)

```python
# scripts/route.py
VALID_VENDORS = ("nvidia", "apple", "amd", "intel", "qualcomm", "arm", "webgpu", "x86", "auto")
X86_ARCHES = {"x86_64", "amd64", "x86-64", "skx", "clx", "icx", "spr", "emr", "gnr",
              "rpl", "arl", "zen4", "zen5"}
X86_SKILL = "skills/platforms/x86-cpu/x86-avx512-amx-numa-and-hybrid-moe/SKILL.md"  # also add to the skill tuple
cpu_x86 = v == "x86" or a in X86_ARCHES or (d == "cpu" and v in ("intel", "amd", "auto"))
hybrid_offload = s in ("moe", "hybrid") and feats & {"cpu-offload", "cpu-experts", "ktransformers"}

# Evaluate BEFORE the vendor elif-chain, as an independent `if` so GPU vendors still add it.
if cpu_x86 or hybrid_offload:
    _add(platform_skills, X86_SKILL)
    _add(chimeras, "D8: CCD-Tiled-Hybrid-Expert-Fabric")
    guardrails.append("Price misses with M_e* = b_w/(2*BW_pcie*(1/F_cpu-1/F_gpu)); "
                      "decode split L/(L+kR); never spin pools on GPU-submit cores.")

# Inside the vendor chain, stop CPU requests falling into GPU/ARM branches:
#   elif v == "amd" and d != "cpu": ...
#   elif (v in ("intel", "webgpu") and d != "cpu") or d in ("sycl", "vulkan", "webgpu"): ...
#   elif v in ("qualcomm", "arm") or d in ("qnn", "npu") or (d == "cpu" and not cpu_x86): ...

# tests/test_repo_integrity.py: --vendor intel --driver cpu and --vendor amd --driver cpu must contain
# X86_SKILL + D8 and must NOT contain the Xe2/RDNA/KleidiAI skills.
# --vendor nvidia --symptom moe --features cpu-offload must contain X86_SKILL.
```

```python
# skills/router/scripts/detect_hardware_and_runtime.py: add to detect_live_hardware()
flags = set(re.search(r"^flags\s*:\s*(.*)$", cpuinfo, re.M).group(1).split())
isa = [f for f in ("avx2", "avx_vnni", "avx512f", "avx512vl", "avx512_vnni", "avx512_bf16",
                   "avx512_fp16", "avx512vbmi", "amx_tile", "amx_int8", "amx_bf16", "amx_fp16",
                   "waitpkg", "mwaitx") if f in flags]
l3_groups = unique(read(f"/sys/devices/system/cpu/cpu{c}/cache/index3/shared_cpu_list") for c in cpus)  # CCDs / SNC
numa = {n: read(f"/sys/devices/system/node/node{n}/cpulist") for n in nodes}
smt = unique(read(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list") for c in cpus)
core_types = read_if("/sys/devices/system/cpu/types/*/cpulist")   # intel_core vs intel_atom
# Windows: GetLogicalProcessorInformationEx(RelationCache L3 / RelationNumaNode / EfficiencyClass)
# Emit: vendor="x86", driver="cpu", arch=<preset>, plus isa/l3_groups/numa/smt/core_types.
```

---

## 9. The Advisor: `x86_cpu_moe_and_numa_advisor.py`

Python 3.10+, stdlib only. `--json` is accepted before or after the subcommand. Invalid inputs exit 2 with an actionable message naming the flag, the bad value and the valid range or presets.

**`--self-test`: 41/41 checks pass, exit 0** (Python 3.12.10). The checks cover:
- Closed-form vs bisected $M_e^*$.
- $H$/$I$/DDR invariance.
- PCIe-generation halving.
- Planner vs brute force on 25 random instances.
- Hypergeometric EP imbalance vs Monte Carlo.
- maddubs hazard cases.
- Zen 4 width = 1.0.
- K-padding.
- Error paths.

| Subcommand | What it computes | Example |
|---|---|---|
| `isa-regime` | Per-path time vs $M$ (memory/compute bound), AMX $M^*$, compute ridge per path, zmm/ymm gain, maddubs/sign-trick hazard | `isa-regime --cpu spr --K 7168 --N 2048 --w-bits 4.5` → AMX wins from M=4; ridges 9/17/33/241 |
| `hybrid-moe` | $B_e$, DMA vs CPU floor, ridge, marginal/standalone $M_e^*$, decode PCIe share, optional per-step miss plan | `hybrid-moe --miss-tokens 1,1,1,2,3,5,9,40,300 --gpu-busy-us 800` → 1.28 ms vs 8.9 (all-PCIe) / 2.6 (all-CPU) |
| `numa-plan` | Workers after reservations, CCDs to saturate DDR, flat vs hierarchical barrier, E-core gains, single-socket vs TP vs EP vs DP per token | `numa-plan --cpu zen4-epyc --sockets 2 --gpus 1 --nps 4` → TP 30.8 ms vs EP 42.3 ms; barrier 7.5 vs 1.5 µs |
| `multimodal-pipe` | Patches/tokens, padded K, FLOPs, $\phi_{attn}$, AMX/AVX-512/AVX2/GPU time, frontend cores, CPU-vs-GPU placement, PLE gather | `multimodal-pipe --moe-busy-cores 40 --images-per-s 4` → GPU (CPU capacity 0.61 img/s) |

---

## 10. Falsifiable Predictions and Unverified Assumptions

### 10.1 Predictions (each states what would falsify it)

| # | Prediction | Falsified if |
|---|---|---|
| F1 | SPR Q4 GEMV (K 7168, N 2048): AMX ≈ VNNI-512 at M ≤ 2, AMX faster from M = 4 | AMX >10% faster at M = 1 (memory floor mis-modeled) |
| F2 | Zen 4 ymm vs zmm VNNI dot kernel within ±10%; Zen 5 zmm ≥ 1.7× ymm | Zen 4 zmm ≥ 1.2× ymm on non-LUT kernels |
| F3 | Hybrid crossover $M_e^*$ moves ≤15% when DDR channels halve, and ~halves (±20%) PCIe4 → PCIe5 | DDR halving shifts $M_e^*$ by >30% |
| F4 | Best decode PCIe share within ±0.1 of $L/(L+kR)$ with one fitted $k$ | Optimum varies >0.2 across batch sizes at fixed $L$, $R$ |
| F5 | Genoa decode bandwidth saturates at 6 CCDs | 4 CCDs saturate (per-CCD GMI read > 86 GB/s) |
| F6 | Flat barrier grows ~linearly in $n$; hierarchical ≤ 1/3 of flat at $n \ge 64$ | Flat ≤ 2 µs at 94 threads |
| F7 | Qwen2-VL 1008² encoder: AMX ≥ 3× AVX-512 BF16, ≥ 10× AVX2 | AMX < 2× AVX-512 BF16 |
| F8 | SGLang fused MoE at M = 4096: uncore DDR traffic exceeds weight bytes by ≥0.6 GB per layer (DeepSeek-V3 shape) | Extra traffic < 0.1 GB per layer |
| F9 | PLE DRAM gather: prefetch gain < 10%; mmap/SSD gather: depth-10 prefetch ≥ 5× | DRAM prefetch gain > 25% |

### 10.2 Assumptions not verified on hardware (advisor defaults, all overridable)

- LDTILECFG ≈ 50 cycles (brief). No vendor latency is published.
- Per-CCD GMI read bandwidth ≈ 60 GB/s. Cache-line transfer latencies 20 / 80 / 180 ns (intra-CCD / cross-CCD or mesh / cross-socket).
- Per-core streaming bandwidth 12–25 GB/s. E-core speed ratio $r$ ≈ 0.5–0.6. PAUSE ≈ 140 cycles on SPR and ≈ 65 on Zen.
- Sustained rates:

  | Path | Rate |
  |---|---|
  | CPU expert kernel (SPR AMX, including dequant) | 20 TOPS |
  | AMX-BF16 dense | 30 TFLOPS |
  | AVX-512 BF16 | 8 TFLOPS |
  | AVX2 FP32 | 2 TFLOPS |
  | GPU | 300–400 TFLOPS |

- Uncached BAR load ≈ 63 ns, inferred from RustingStrata's ~130 µs per 2048-wide activation.
- JPEG decode 100 MP/s per core; resize and normalize 200 MP/s per core.
- The Whisper-large-v3 encoder row in §6.1 is a hand estimate at the same rates, not an advisor output.
- Strata/RustingStrata numbers are the authors' reported measurements on their hardware (Xeon 8352V + RTX 5090, Ryzen AI MAX+ 395, L40S). They were not reproduced here.

*End of report.*
