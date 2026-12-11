# Apple GPU generations and Metal kernel cookbook

Use the [skill](../SKILL.md) as the quick dispatch guide. This reference reconciles claims C1–C6 and the hardware, routing and attention mechanisms from B46–B54.
Pin the exact device, operating system (OS), driver/toolchain, shape, dtype, mask and workload when comparing receipts.
KiB means 1,024 bytes. Bandwidth in GB/s means decimal gigabytes per second.

## 1. Generation matrix and on-chip budgets

| Generation | Example hardware | Matrix path | Launch/cache implications |
|---|---|---|---|
| `g13`, Apple7 | M1, M1 Pro/Max/Ultra | 8×8 `simdgroup_matrix` half/float; no native bfloat16 matrix path | Static resources, conservative unroll, two output rows in the cited vector mapping. |
| `g14`, Apple8 | M2 series | 8×8 simdgroup and native `bfloat` primitives where supported | Use conservative fixed-register scheduling; `sdpa_vector` up to 8 folded query rows. |
| `g15–g16`, Apple9-class | M3/M4, corresponding later phone families | 8×8 legacy matrix with Dynamic Caching | Four rows in eligible `qmv`; `sdpa_vector` up to 32 folded rows; cache hints and persistent MoE where qualified. |
| `g17`, Apple10 | M5 family | Metal 4 Neural Accelerators (NAX), 16×16, public Metal Performance Primitives (MPP) | Gate NAX to OS and device capability; keep fallback for unsupported formats. |
| `g18`, Apple11 | M6 tier in the uzu report | NAX plus 8×16×16 / 16×8×16 narrow tiles | Narrow tiles can issue at 2× the wider instruction rate; use only for compatible shapes/OS. |

A simdgroup is a group of 32 lanes executing a single instruction on multiple data values (SIMD).
A threadgroup contains one or more simdgroups and has its own static random-access memory (SRAM) scratch. Budget at most 32 KiB here and query the per-device/pipeline limits.
An array of 256 `half` values takes 512 B; two tile stages with 2,048 `half`s each take 8 KiB before barriers, scales and reduction scratch.
Static register pressure limits older `g13/g14` more than later Dynamic Caching generations; check compiled `maxTotalThreadsPerThreadgroup`, scratch, and spills separately.
Public MLX NAX gating in the cited tree requires OS >= 26.2 and generation >= 17 for Macs, >= 18 for phone targets; do not infer availability from an A-series marketing name.
The Apple Neural Engine (ANE) is a separate device, not this shader's matrix unit.

## 2. Four-stage quantized linear ladder (C1, C2; B46–B49)

Let $W[N,K]$ be stored weights, $X[M,K]$ the activation rows. `gs` is weights per shared quantization scale.
For affine groups use the stored scale and bias convention; don't decode microscaled floating-point codes as affine integers.

### Stage 1: vector, wide or quad variants

For $M=1$ the launch is usually a parallel stream of dot products; use 16-byte `uint4` (four packed 32-bit words) loads on aligned sectors and `simd_sum` (reduce values across the simdgroup).
One cited mapping uses eight lanes per streamed output subset, four subsets per group. `NR0` (output rows processed per chosen unit) is commonly 2 on M1/M2 vs 4 on eligible later chips.
M5 Max `#3961` takes 4→2 rows/group for wide NVFP4 at $N\ge4096$ to avoid spills.
The vector-to-matrix `get_qmv_batch_limit` in `quantized.cpp:89–147` is a *separate* decision from the early `qmv_mma` gate:

| Architecture / suffix | `max(K,N) <= 2048` | `2048 < max(K,N) <= 4096` | `max(K,N) > 4096` |
|---|---:|---:|---:|
| Ultra `d`, overriding generation | 32 | 18 | 12 |
| non-`d` `g17+` | 33 | 25 | 13 |
| non-`d` `g15–g16` | 13 | 15 | 13 |
| `g13s` | 14 | 10 | 7 |
| other non-`d` `g13/g14` | 14 | 10 | 6 |

`gNN` is a generation code; `g`, `s`, `d`, `p` are tier observations in the receipt (base/single-die larger/Ultra/mobile in the relevant dispatchers), not a portable identifier for all APIs.
Preserve the exact `g13s` exception and `d` check; do not invent separate vector limits for `p` or `g` when the source uses generation alone.
`M < M_vec` typically stays vector if not intercepted by Stage 2.

### Stage 2: stream once, multiply several rows

- Require `w.ndim == 2`, `M <= 16` across **all** generations, `K % 128 == 0`, activation offset aligned to eight elements, and 16-byte aligned weight location.
- Minimum 3 rows for g13/g14 non-Ultra affine; 4 for Ultra, eligible g15+ affine and NAX 4-bit affine; 6 for floating-point quantization or non-4-bit NAX affine.
- Non-NAX size thresholds: $N K\ge2^{21}$ for g13/g14 affine, $2^{20}$ for later affine, $2^{22}$ for floating-point quantization.
- For the cited later Ultra/float branch require both $N$ and $K\ge4096$; keep it alongside format-specific predicates, not a blanket rule for all Ultra dimensions.
- Example: g14 affine $N=4096,K=1024,M=8$: 4,194,304 elements, satisfies the size cutoff and row cap if offsets are aligned.
- Legacy `qmv_mma` reuses streamed weights in 8×8 tiles, NAX `qmv_nax` uses 16×16. `#4787`: 70.0→202.1 tokens/s on M2 Pro batch 8, 2.47× vs newer `qmv_wide`; 2.0–2.1× FP4 batch 16 on M5 Max.

### Stage 3: split the contracted axis

When there are too few output tiles, one group per output tile leaves most cores idle. Split $K$ so multiple groups produce separate partials and reduce those once.
The medium-row NAX path tests alignment (`N,K % 64`, `K % (2 * max(64, gs))`), available tiles (`2*tiles <= 256` in the cited predicate), and effective work (bridge branch `M >= 8`, `M*N >= 16384`).
For low occupancy, compare `M < 32`, `tiles < 3*cores`, `K >= 1024` in the benchmark launch and tune splits `2..16` as supported.
Keep generic staged Split-K receipt (`#4781`) separate: a tuning law uses `min(256, 6*cores*max(K,2048)/2048)` workgroups and `K/splits >= 256`, with small split factors for those variants.
Budget $4 S M N$ bytes if all $S$ partitions store float32 output separately. At $M=24,N=4096,S=4$, that's 1.5 MiB before the reduction.
`#4781` measured 1.3–2.6× geometric mean at $M=17..256$; the $M<32$ snapshot measured 1.25–1.8×. Check them against the exact kernel and shapes, not interchangeable.

### Stage 4: full matrix multiply

C2: public MPP `matmul2d<int32_t>` already supports `qmm_int_nax` for `M>=32`, affine bits `{4,6,8}`, `gs>=64`, FP16/BF16 activation, `K,N % 64 == 0`, `2*tiles >= 3*cores`.
For $N=4096, M=64$ and 64×64 tiles there are 64 tiles; `2*tiles=128`, which is enough on 40 cores but not 48 under that rule.
Classic Metal Steel `#4961` 32×32 tile improves 1.52–1.82× on qualified shapes; it isn't a substitute for short streaming matvec. Public NAX integer gave 1.3–1.9× quantized prefill in its receipt.
Native FP4/FP8 NAX `gather_qmm` comparisons can be 8.25–11.09× versus slow base tactics; do not conflate dtype/layout changes with a uniform NAX speedup.
ExecuTorch `#26183` showed +26.3–31.6% M2 Ultra short INT4 decode, not a new Apple matrix instruction.

## 3. Private AIR, cache sectors, and routing (C2, C3, C6; B48–B50)

Apple Intermediate Representation (AIR) is the compiled Metal shader intermediate. uzu emits a C++ probe to learn exact mangled names, then links textual LLVM IR `.ll` wrappers as AIR.
Use compiler-matching names, types and `convergent` semantics. Test public dispatch first; version and fail back when an undocumented symbol cannot load.
`@llvm.agx3.igemm16x16x16[.sat][.fp]` maps integer operands to a 32-bit accumulator; `.sat` is the saturating variant and `.fp` directly converts the result to 32-bit float.
The wrappers also expose matrix floating `fgemm`, M6 narrow `igemm8x16x16/16x8x16` and corresponding float tiles, and `llvm.air.yield.simdgroup(1)` on qualified compiler/OS/device combinations.
Prefer measured narrow shapes (e.g. roughly 5–16 rows dispatched through narrow tiles) when the 2× issue rate and fewer accumulator registers actually improve throughput.
uzu compresses Metal libraries (`.metallib`) at build time with Apple's `COMPRESSION_LZMESH` (`0xE05`). Store target/version and integrity metadata; decode lazily, with a public/uncompressed recovery path.

`cache_control.h` exposes `Cached=0`, `BypassL1=1`, `BypassL1L2=3`; the last bypasses GPU caches but still uses SLC.
The guard `__METAL_MACOS__ && __HAVE_BFLOAT__` selects Apple9/M3+ for this path, not M5 only. M1/M2 may use `__builtin_nontemporal_load` as a hint.
A load/store unit sector is 64 B in the cited measurement. Four adjacent 16 B vector loads use a full sector; four loads 64 B apart request at least four sectors for the same useful bytes.
Use `BypassL1L2` only for full contiguous sectors and about 320 KiB or more of streamed work (`moe_common.h:259`); cold strides cost 2–4× sector traffic.
Check address alignment as well as length: 64 contiguous useful bytes misaligned across a boundary can touch two sectors.

With $R=B L k$ and $E$ experts, a sort cutoff `R>=64` may mismatch `gather_qmm_rhs` (`R>=16 && R//E>=4`). For $E=128$, the dead zone is `[64,512)`.
Evaluate the backend's grouped predicate first, then sort/pack/unsort only if grouped work actually runs. Preserve nonempty offsets and stable tie handling.
For batch <= 32, Apple9+ `MoeMega` can fuse routing/top-$k$, activation, both expert projections and weighted reduction. Use a resident grid and bounded signaling; yield is not a barrier.
Metal sorted `BM=32, BN=64` (`#4023/#4572`) delivered 1.17–1.46×. `#4853` narrow-64 2.3–3.8× used CUDA (`gather_qmm.cu`), not Metal.

## 4. Attention, recurrence and scratch correctness (C4, C5; B51, B54)

### Stable softmax and shared KV

Let $s$ be the new score, $m$ the prior maximum, $\ell$ the running probability mass, and $o$ the running weighted value.
Update $m'=\max(m,s)$; rescale $\ell,o$ by $\exp(m-m')$, then add $\exp(s-m')$ and $\exp(s-m')v$; divide $o/\ell$ once at the end.
For a segmented key length, store each partition's maximum, sum and weighted result and merge against the global max. Include any learned attention sink exactly once.
Single-pass vector attention uses at most 8 folded query rows pre-M3 versus 32 on later chips (`#4973`); compare when keys >= 128 and masks/windows qualify.
If there are too few useful query groups and >=1,024 keys, test two-pass decode; adapt 32–1,024 blocks to chip tier, visible keys, and GQA folded rows. Four-key load unroll (`#4596`) gave 1.41–1.66× on M1 Pro.
Use `sdpa_split` for 33–128 folded rows with small $qL$; `#4723` improved 54→119 tokens/s (2.20× vs regressed verify, ~1.39× vs previous best).
The shared-KV GQA route groups $G\in\{8,12,16\}$ heads, `kL>=8192`, `D==V` in `{64,128}` (`#4077/#4380`).
Scratch = $G\cdot\mathrm{HPT}\cdot D\cdot4$ bytes plus bookkeeping. At $D=128$, $G=8/12$ with HPT=4 uses 16/24 KiB; $G=16$ plus overhead exceeds 32 KiB.
At $G=16$ step HPT from 4→2; about 16.5–16.6 KiB including bookkeeping, within 32 KiB. HPT>=8 can instead hit a register cliff.
For prefill, fold shared query heads into rows and tune $B_Q,B_K$ per variant and mask; split wide head dimensions 256/512 using their dedicated kernels.

### Integer `P·V` without distorting the softmax denominator

The NAX `fgemm` truncates float mantissas to 10 bits (TF32, round toward zero), so nonnegative probabilities can be underestimated by up to roughly $2^{-10}$ relative per element.
RHT (randomized Hadamard transform) rotates $Q,K,V$ consistently; orthogonality leaves $QK^\top$ unchanged, and allows one inverse rotation on the final output.
For base-2 score $s_i$ and positive per-token value scale $a_i$, use $u_i=s_i+\log_2(a_i)$ for the integer numerator.
Set $p_i=\operatorname{rint}(255\,2^{u_i-m})$ with valid range 0–255; sum unsigned $p_i$ times integer value codes using `igemm` (signed inner values or the implementation's correctly rebased unsigned variant).
Recover original softmax mass through $2^{s_i}$ or undo $a_i$ on the unrounded probability term. Normalize numerator and denominator in consistent units; guard zero scales/masks and apply zero-point corrections.
The uzu lazy update rescale threshold is 8.0 base-2 log units (256×), reported to remove 90% of vector rescales; retain exact mask semantics.
The integer matrix operation is exact within accumulator range; quantized probabilities are not. Validate long-context error, overflow and signed bias.
mlx-lm's quantized attention path computes QK, softmax, and PV separately, materializing `[B,Hq,qL,kL]`. Fuse tilewise quantized KV reads instead.
Software FP8 E4M3 KV (`Strata #6983`) saves ~2× capacity but costs 10–12% on M5 Max. On M1 Pro the reported loss was about 7–11%.

### Reused SRAM and Gated DeltaNet

Lay out the 512 B `half[256]` LUT cooperatively; if fewer than 256 threads, each thread loads multiple entries by stride.
Use a full-threadgroup visibility barrier after initialization, before overwrite of a reused region, and before later consumers read the new content.
`mlx-lm #2010` (`bffc083`) is the reused-scratch race example: missing barrier caused up to 34% numerical error. `llama.cpp #32461` reinforces full-group synchronization for aliasing.
`llama.cpp #33533`: GPU coverage cut graph splits 290→2: 4.5→~340 prompt tokens/s (75.6×). Isolated LUT `8fe6fb6`: 13.65→17.85 trillion float operations/s M2 Ultra (+30.8%); 35.09→36.90 M5 Max (+5.2%).
`MLX #5074`: masked six-multiply Neumann inverse with residual correction, plus reassociation $(XK)S\to X(KS)$ (with correct diagonal gates). Live state 64→8 floats/thread, 59% fewer last-level cache write bytes, 1.99→1.32 ms (1.51×).
For a strictly lower-triangular $32\times32$ matrix $A$, $A^{32}=0$ gives $(I+A)^{-1}=(I-A)(I+A^2)(I+A^4)(I+A^8)(I+A^{16})$. Validate the actual masked implementation, not just the identity.

## 5. Porting and validation worksheet

### Choose variants using the real kernel inventory

| Workload | Start with | Compare | Disqualifier |
|---|---|---|---|
| Single token, wide affine weights | Register dequant, vector dot, fixed 8/32 lanes as layout permits | Two versus four outputs/group | Packed-tail error or register spill |
| Small speculative verification | Streamed 8×8/16×16 tile | Vector at row edges, narrow M6 tile | `M>16` or batched weights in the early streaming family |
| Underfilled prompt matrix | Split-K plus FP32 partial merge | One-shot Steel or integer NAX | Workgroup starvation or partial buffer time dominating |
| Long decode attention | Two-pass or shared GQA | Same cache precision with more splits, then quantized integer route | Different mask/window or denominator mass |
| Ragged expert dispatch | Direct vectors or one resident MoE kernel | Grouped selected with exact legality | Sorting without grouping, busy-wait grid oversubscription |
| E4M3 weights vs KV | Isolated LUT and full execution separately | Recompute or direct native instruction | Claim made without accounting for eliminated CPU work |

### Shape and numerical checks

1. Evaluate exactly `M={1,2,3,4,5,6,8,16,17,31,32,33}` with legal/illegal alignments; report which variant actually ran.
2. Sweep `N,K` either side of 2,048 and 4,096. Include NAX grouped integer and split-K shapes with equal output but different tile count.
3. Generate workload buckets with skewed density per expert, not just uniform `R/E`. Sorting uses routed count; grouped tiling is constrained by actual non-empty buckets.
4. In shared-KV mode, compare one key-head load stream against repeated loads by multiple query heads. Validate both unequal $D,V$ fallback and clipped windows.
5. Compare sum-of-exponent denominators, maxima, output signed mean, and worst token discrepancy for integer `PV`. Tiny errors can be directional across long context.
6. Near total underflow, insert fully masked tiles and large logits; denominator must match the selected empty-row semantics and stay finite when expected.
7. Test both supported and excluded compilation targets for AIR fallback, loading a correct library and deliberately incompatible artifact separately.
8. Use rotated cold weights for the model-level verification batch; a warm matrix timing can hide both poor sector occupancy and a bad submission threshold.
9. Keep LUT initialization and consumption in a fixture with more than one simdgroup and fewer than 256 total threads; verify nontrivial loop tails.
10. Check sign/zero/subnormal behavior for all 256 LUT inputs against format semantics, not just accuracy at values that happen to occur in one checkpoint.

Boundary repairs are independent: changing a tile's thread count shouldn't also choose an attention precision, and enabling NAX shouldn't remove a fallback for an unsupported layout.
Compare the same model data path before and after each change. Reject regression in normal unquantized or non-NAX paths when those weren't intentionally changed.

## 6. Source map

- [Metal synthesis, C1–C6/C9 and B46–B54](../../../../../docs/cross-pollination/mlx-metal-moe-and-multimodal-synthesis.md); [fastpath audit](../../../../../docs/forensics/mlx-and-metal-fastpath-and-effectiveness.md).
- [MLX Core](../../../../../docs/forensics/mlx-core.md), [mlx-lm](../../../../../docs/forensics/mlx-lm.md), [uzu](../../../../../docs/forensics/uzu.md), [TensorFold](../../../../../docs/forensics/tensorfold.md), and [llama.cpp](../../../../../docs/forensics/llama-cpp.md).
- [Strata](../../../../../docs/forensics/strata-and-rustingstrata.md): software KV codec penalty; [Wave 3 synthesis](../../../../../docs/cross-pollination/wave3-14-runtime-synthesis.md): integral `PV` and backend differences.
