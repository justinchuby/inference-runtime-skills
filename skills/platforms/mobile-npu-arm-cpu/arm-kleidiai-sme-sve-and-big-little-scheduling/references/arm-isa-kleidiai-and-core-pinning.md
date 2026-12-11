# Arm64 ISA, KleidiAI packing, and worker scheduling cookbook

Companion to [the Arm CPU skill](../SKILL.md). **Code** denotes implemented behavior, **Measured** denotes a named experiment, **Proposal** denotes a port to test, and sample numbers marked **Example** are worked arithmetic, not benchmarks.

## 1. Select by instruction set, OS support, and shape

An instruction set architecture (ISA) specifies instructions and register state. Armv8.2–v9.2 names do not imply every optional feature; qualify the real system on chip (SoC), operating system and allowed CPU set. Use `A[M,K] × W[K,N] → C[M,N]`: `M` is active rows/tokens, `K` the reduction dimension, `N` output columns.

| Feature | What a native instruction does | Typical route and validation |
| --- | --- | --- |
| NEON (Arm Advanced SIMD, single instruction, multiple data) | 128-bit vector registers, e.g. 16 signed bytes each | Baseline loads, table lookup, tails, and vector math. `vqtbl1q_s8` selects signed bytes from one 16-byte register by index. |
| NEON DotProd | `SDOT`/`UDOT` accumulate four 8-bit products per 32-bit lane (`vdotq_s32` for signed) | Small rows, activation sums, quantized general matrix-vector multiplication (GEMV). `4` lanes × `4` products per 128-bit instruction. |
| NEON I8MM (8-bit matrix multiply) | `SMMLA` via `vmmlaq_s32` multiplies signed `2×8` and `8×2` fragments into four 32-bit accumulators | Small/medium general matrix-matrix multiplication (GEMM); pack alternating fragments according to the kernel contract rather than feeding DotProd layout. |
| SVE / SVE2 (Scalable Vector Extension) | Vector length (VL) is runtime-defined. SVE2 adds integer operations; `svdot` is a dot-product intrinsic and `svusdot` uses unsigned first, signed second | Use predicates for tails on length-agnostic paths. Check exact instruction subfeatures: SVE I8MM and NEON I8MM are separate capabilities. |
| SME / SME2 (Scalable Matrix Extension) | Streaming SVE mode plus `ZA` matrix accumulator; `FMOPA` is floating-point outer-product accumulate; `SMOPA` is signed integer outer-product accumulate | Dense tile or selected GEMV kernel when packing and streaming-mode costs pay off. Check OS support for streaming/ZA state and streaming VL; use correctly declared streaming calls and never pass live ZA state through a mismatched ABI. |

ABI = application binary interface (including call state and packed layout). Representative test matrix, not an automatic dispatcher:

| Family | Test first | Likely pitfall |
| --- | --- | --- |
| Snapdragon Oryon (phone Elite or laptop X family) | NEON DotProd/I8MM and available matrix features on the exact part | Prime/performance clusters differ by SKU. Do not assume SME2 or SVE from the Oryon name. |
| Apple M1–M3 / A17 | NEON path; GPU optional for dense work | No assumption of SME merely because macOS/iOS reports Arm64. |
| Apple M4–M5 / A18–A19 | Probe SME-family support and streaming VL; compare with NEON | Shared SMCUs and performance/efficiency core scheduling. ExecuTorch `#22996` integrates SME2 KleidiAI on supported Apple targets. |
| AWS Graviton3 / Graviton4 | SVE/SVE2 as exposed, plus DotProd | Graviton3 VL 256 bits (32 bytes); Graviton4 VL 128 bits (16 bytes). A specialized SVE256 packed kernel is not portable between them. |
| MediaTek Dimensity `big.LITTLE` | Compare prime/big-only and single-core NEON/I8MM paths | Android kernel may mishandle SVE across migrations; do not infer feature symmetry or pin by topology copied from a different phone. |

**OS gate:** check Linux auxiliary-vector `HWCAP`/`HWCAP2` (hardware capability bitmasks), then on each eligible worker query the SVE vector length (e.g. `prctl(PR_SVE_GET_VL)`, removing flags; `svcntb()` counts bytes in the applicable mode). Where available query streaming VL separately. Run a vector-length and register-state preservation fixture over scheduling/context switches; whitelist known-good OS/device combinations, and use NEON if capability or state is untrustworthy. LiteRT-LM's `third_party/highway/highway.patch` disabled SVE-family Highway targets in affected Android builds. A length-agnostic kernel should still handle any permitted VL; a fixed-width packed layout needs a matching width before packing, not just a runtime loop bound.

## 2. Count physical matrix units and isolate barriers

A Streaming Mode Compute Unit (SMCU) may serve multiple cores. Linux exports `.../cpuN/regs/identification/smidr_el1` on some systems. Inspect allowed cores only; the `SH` field identifies sharing (`2` private, `3` shared in the implementation), shared affinity is grouped so one physical unit is not counted for each core, and `NSMC` informs the number of units in a shared group. Unknown/missing register data merits an explicit fallback search, not a privileged register read. On Darwin use supported performance-level `physicalcpu` and `cpusperl2` (cores per level-2 cache) topology as a validated proxy, not a universal hardware rule.

```text
eligible = allowed_os_cpuset & tested_fast_cores
eligible -= {Cortex-A510, Cortex-A520 and other barrier stragglers}
ordinary_pool = tune_threads(eligible, op_class, M)
smcu_groups = discover_allowed_physical_matrix_units(eligible)
if requested_kernel.uses_sme and not smcu_groups.verified:
    choose a validated vector fallback or benchmark a conservative streaming team
if requested_kernel.uses_sme:
    run_at_most_one_streaming_worker_per_physical_unit()
else:
    run(ordinary_pool)
```

* Keep the two budgets distinct. Some ggml paths choose all-NEON for narrow decode when a large team was requested, but can split large, independent output tiles between capped SME and non-SME workers. Avoid hybrid if its dispatch/sync cost exceeds the saved compute. [Issue #26547](https://github.com/ggml-org/llama.cpp/issues/26547) shows why a loaded-kernel banner alone is insufficient.
* **Tuning trigger:** at `threads >= 4*SMCUs` the corpus flags severe contention (roughly 3× reported in the oversubscribed regime). With four out of eight eligible cores sharing each of two units, eight streaming workers should not run just because there are eight cores: compare one worker per unit with an eight-worker ordinary pool. This threshold is a stress point, not a condition to wait for before capping an already-contended matrix team.
* **Code provenance:** inspect [`kleidiai.cpp` at `dfeea5200`](https://github.com/ggml-org/llama.cpp/blob/dfeea520058802ef3528d7a262d3fc4a91268cf9/ggml/src/ggml-cpu/kleidiai/kleidiai.cpp) for physical discovery and selection. [llama.cpp #30808](https://github.com/ggml-org/llama.cpp/pull/30808) is the revision carrying that code; its merged patch adds fixed-VL Q8_0 SVE kernels. Do not attribute the 4× stress threshold or the SME change itself to that SVE patch.
* For synchronous row partitions, ideal completion is approximately `max(work_time_each_worker) + barrier_overhead`, not the mean. **Example:** seven workers finish in `40 µs`, one in `110 µs`; each early worker can wait about `70 µs`. Rebalance disjoint tiles or omit slow cores from the barrier. Little cores can still tokenize, prepare input, or log telemetry independently. Intersect with OS restrictions (e.g. Android foreground `top-app` CPU set) and verify thread residency after permissions or power restrictions change.
* **Measured:** TensorFold [#4266](https://github.com/ashhart/TensorFold/pull/4266), Qualcomm CPU, exact Ling-3.0-tiny Q4_K_M, 37 prompt and 32 generated tokens: four workers confined to four fast cores gave `5.08 tok/s`; eight workers on those same four cores gave `0.73 tok/s`, same generated IDs, one run each. Spinning workers can occupy cores needed by preempted peers. Pin eligible workers, never oversubscribe a spinning team, and provide a park/wake path between jobs.
* Check thread stack headroom: LiteRT-LM `84a5c530` used 1 MiB worker stacks after tested Apple secondary threads' 512 KiB defaults overflowed during 128-row prefill. Right-size after measuring; no general rule requires all workers to reserve 1 MiB.
* Delegate by operator, not name: LiteRT-LM `5762b8d0`, `2ac0160a`, `22c01803` prefers YNNPACK for decomposed scaled dot-product attention but retains XNNPACK when its fused attention/cache-update kernel applies. Compare actual operator coverage and fused memory traffic.

## 3. Quantized weight layouts and row-regime choices

| Regime | Default candidate | Reason to switch |
| --- | --- | --- |
| `M=1` decode | Direct packed GEMV, most often memory-bound | Tune eligible workers until memory bandwidth saturates; avoid per-token RHS repack. A short SME GEMV can win if actual dispatch/wake overhead is low. |
| `M=2..15` (draft verify or short prompts) | Direct small-row kernel with shared packed weights | Test matrix tiles and optional affine pre-scaling; verify the 15/16 boundary, overflow and cancellation. |
| Around `M=32..64` and above | For complex K/IQ formats, test unpacking once per `256×256` panel into int8 and scales (`llama.cpp #27851`) | This is a measured amortization region, not a hardware constant; cold last-level-cache tests can move the knee. |
| Many dense visual patches | Measure Arm tiled GEMM/SME or accelerator placement | A roofline (arithmetic per weight byte vs hardware compute/bandwidth) transfers from the multimodal synthesis, not its x86 thresholds. Include preprocessing and output layout changes. |

`T_panel = T_unpack + M*t_panel`; `T_direct = M*t_direct`. **Example:** `T_unpack=40 µs`, `t_direct=3 µs`, `t_panel=1.75 µs` → break-even `M=32`; at `M=8`, direct `24 µs` beats panel `54 µs`. Rotate weight replicas larger than the last-level cache, then measure full requests to confirm.

**Code:** llama.cpp `0f1a39f34` (`#5780`) preserves a portable on-disk format and transparently repacks weights at load. Pack group or block, row interleave, scale/bias and nibble ordering for the selected kernel. XOR nibble `0x8` only when converting the source's offset-binary codes into the destination's signed encoding. Example: stored offset-binary zero is code 8; `8 XOR 8 = 0`; plain two's-complement source does not need that XOR. Avoid `vld4q_*` four-way structure-load deinterleaving where it regressed (`0bf7cf1b2`); compare simple vector loads and shuffles.

`8da4w` = dynamic per-token INT8 activation with 4-bit weight. The cited ExecuTorch recipe uses symmetric group-32 weight scaling (32 reduction elements per group), an `8da8w` per-channel output head and an 8-bit or grouped 4-bit embedding table. A group of 32 weights occupies 16 payload bytes plus its scale. Groupwise `qsi4c32p` and per-channel `qsi4cxp` name different signed 4-bit packed layouts; choose based on exported format and accuracy, never silently reinterpret. For affine weights `w=s_w*q_w + b_w`, precompute `Σ q_a` once per group and compute `s_a*(s_w*Σ(q_a*q_w) + b_w*Σ q_a)` for symmetric activation codes. Include the activation zero-point correction if its quantizer is affine too (`llama.cpp #1684`, `block_q8_K.bsums`).

### A BF16 SME2 packing example with byte offsets

The left-hand side (LHS) is the activation operand in ordinary GEMM; right-hand side (RHS) is the weight operand. ExecuTorch's [`KleidiBlas.cpp`](https://github.com/pytorch/executorch/blob/main/kernels/optimized/blas/KleidiBlas.cpp) adapts a column-major BLAS call (`Cᵀ = op(B)ᵀ × op(A)ᵀ` to match the row-major microkernel). The helper for that brain floating point 16-bit (BF16) path reuses the x16 LHS packer directly. For RHS, the 16-bit packer expects a bias prefix but the BF16 matrix consumer expects a 32-bit floating-point (FP32) prefix:

```text
consumer_rhs, one tile with nr output columns:
  [0 .. 4*nr)             zero FP32 bias, nr columns
  [4*nr .. tile_end)      interleaved BF16 payload
x16_packer destination = byte_base + 2*nr
  [2*nr .. 4*nr)          its nr 16-bit zero bias values
  [4*nr .. tile_end)      same BF16 payload; consumer still gets byte_base
```

**Example:** `nr=8` → zero bytes `0..31`, pass `base+16` to the RHS x16 packer, payload starts at `base+32`. Use kernel getters for panel strides/offsets, `mr/nr` tile rows/columns, `kr` reduction blocking and `sr` kernel stride factor. Zero-pad input tails, ensure output stores respect the real shape, and pre-size packing scratch. NEON BF16 RHS layout uses `nr*sizeof(float)` zero bias then `[K-block][row-in-panel][K-in-block]`. Do not apply the `2*nr` bias trick to arbitrary INT4 or nonzero bias. The upstream #30808 Q8_0 SVE pair shares RHS only after matching `nr/kr/sr` at 32-byte VL.

### Two bit-decoding recipes

```text
# IQ4_NL: nonlinear codebook with exactly 16 signed-byte entries
codes = load_16_packed_bytes(src)          # 32 four-bit indices
lo = codes & 15
hi = codes >> 4                            # unsigned logical shift in each byte
w0 = vqtbl1q_s8(lut16, lo)                 # table in one NEON vector
w1 = vqtbl1q_s8(lut16, hi)
acc = vdotq_s32(acc, w0, activation_low)
acc = vdotq_s32(acc, w1, activation_high)
# Match code order to activation lanes; apply group scales after the dot.
```

`IQ4_NL` code `0` is `-127`, not `0`, and code `15` is `113`. Those are lookup numbers before multiplication by the block scale. For blocked `Q5_K`, do not materialize each fifth bit into a decoded five-bit byte if the dot unit can consume a masked unsigned bit plane. For a chosen plane at bit `b`, `dot_u8s8(qh & (1<<b), a)` gives `2^b` times its contribution in units of one high bit. Rescale the plane dot to weight `16`, add its matching low-nibble dot, then apply the sub-block scale/min and `q8_K` activation sums. Use exact integer operations for this scaling, with arithmetic that preserves negative sums. **Example:** low bits `6`, bit `b=2` set and activation `-3` → `-18 + (16/4)*(-12) = -66` before scale or bias. `c053e54d6` / `#31736` measures Graviton3 Q5_K generation `1.7–1.8×` on one worker, `1.5–1.6×` multithreaded.

## 4. SpinQuant and the short-row scaling crossover

**Code (`dd34e8da`):** learn orthogonal Cayley rotations offline and fold `R1/R2` into adjacent weights consistently. Online `R3/R4` FHT (Fast Hadamard Transform) spreads outliers across each exported transform block. Each butterfly is `(a+b,a-b)`; correct normalization preserves the original vector norm before integer rounding. Do not add an FHT to an unrotated checkpoint or omit it for a checkpoint expecting it.

```text
function normalized_fht(q_input[0..N_h-1]):
    assert N_h > 0 and is_power_of_two(N_h)
    work = signed_int32_copy(q_input)
    for stride in 1, 2, 4, ..., N_h/2:
        for disjoint butterflies (i, i+stride):
            a,b = work[i], work[i+stride]
            work[i],work[i+stride] = a+b,a-b
    l = log2(N_h)
    for x in work:
        if l is odd: x = trunc_toward_zero(int64(x)*408 / 577)
        emit(arithmetic_shift_right(x, l//2))
```

`408/577 ≈ 0.70710572` approximates `1/√2`; odd-length exponent means odd `log2(N_h)`, not an odd element count. **Example:** `N_h=128`, `l=7`, `x=1131` → `799 >> 3 = 99`; verify negative rounding and any narrower final cast against the exporter. Bound stage sums by `N_h * max_abs_input`; for 128 signed 16-bit samples that is at most `4,194,304`, which fits signed 32-bit; widen intermediate products for other sizes. Normalize before clipping or packing activation scales. Moving the odd factor into the quantizer caused compounded clipping in the tested model.

| OnePlus 12, Snapdragon 8 Gen 3, ExecuTorch/XNNPACK + KleidiAI | BF16 → SpinQuant decode | BF16 → SpinQuant prefill | RSS (resident set size) |
| --- | --- | --- | --- |
| Llama 3.2 1B | `19.2 → 50.2 tok/s` (2.6×) | `60.3 → 260.5 tok/s` (4.3×) | `3,185 → 1,921 MiB` (−39.7%) |
| Llama 3.2 3B | `7.6 → 19.7 tok/s` (2.6×) | `21.2 → 89.7 tok/s` (4.2×) | `7,419 → 3,726 MiB` (−49.8%) |

**Measured, GPU analog only:** ExecuTorch [#26183](https://github.com/pytorch/executorch/pull/26183) (`220c6427`) dispatches `M=1..15` rows to MLX affine INT4 on Apple GPUs without NAX (Apple's newer matrix acceleration path). Predivide packed INT8 activations by a per-projection power of two `C`, perform the 16-bit floating-point (FP16) affine multiply, then apply `C*s` in FP32 before casting to BF16. `M=16` is the control; preserve FP32 fallback for outlier projections. At `q=64`, `C=8`, `s=0.02`, `8*0.16=1.28`. On M2 Ultra Muse-Glimmer-30B decode gained `26.3%` after 128 prompt tokens and `31.6%` after 512 (`17.97 → 23.64 tok/s`). **Proposal:** test the scaling trick separately for an Arm CPU kernel; borrow the numerical checks, not the crossover or speed claim.

## 5. CPU boundary kernels: KV, PLE, and MTP

Attention key/value (KV) state lasts across tokens. LiteRT-LM metadata (`fd79fb15`, `e66856d8`) gates handwritten NEON mask, embedding, quantization and sampling replacements. For an exported ring use the required layout-verified `HWKVCacheUpdate` or reject the incompatible fast path. CPU and delegate must agree on scales, offsets and effective positions.

```text
slot = absolute_pos % R
valid = clamp(num_valid_tokens - slice_offset, 0, slice_seq)
[B,H,S,D]: copy valid sequence spans, tail then wrapped head
[B,H,D,S]: for each hidden lane, vst1q contiguous spans, then scalar tail
before visible trial writes: save live overwritten local entries
after verification: only the input plus accepted drafts may remain committed
```

`R` is ring length, `B` batch, `H` heads, `S` allocated sequence, `D` head width; `vst1q` writes one 128-bit vector (8 INT16 or 16 INT8 elements). Do not vector-store beyond a span of a hidden-major strided row. For one-token non-contiguous destinations the source also uses vector loads plus unrolled scatter; either path requires explicit wrap handling. Quantized unused entries use the exact storage code for real zero; ring rollback restores content, not just the cursor.

**Code (`647215ff`, `cc1d024b`, `94239b94`):** per-layer embeddings (PLE) materialize only `[t-W+1..t]` for sliding window `W`. INT4 nibbles are sign-extended as the format specifies (NEON can unpack 32 per iteration); `wi8` denotes INT8 weight rows, and INT16 output conversion includes the exporter's scale and zero point. Treat negative padding IDs as sentinels rather than table offsets. **Example:** `W=128`, `t=31` → 96 padded positions then 32 real rows. At 256 values × 2 bytes, the 128-row activation staging is 64 KiB, vs 2 MiB for a 4,096-row buffer. Tabulate strides and affine formulas in metadata, including windowed verify positions.

**Measured (`c31744fe`):** for Qwen3-TTS multi-token prediction (MTP), a ~110M parameter drafter stored nominally as FP16 was expanded by a CPU delegate to ~440 MB FP32 and streamed per step. Dynamic INT8 avoided that (roughly 111 MB weights); split the shared backbone from 15 codebook heads and execute only `head_i`. Combined result: `190 → 71 ms/frame` (2.7×, up to ~3×), peak RSS `2,376 → 1,961 MB`. The report concerns a drafter, not baseline all-model decode; check each head, dispatch overhead and quality independently. Inspect actual resident datatype rather than relying on exporter metadata.

**Code transfer experiment:** Magnitude's `cpu/attention_decode.rs` lets the last atomic arrival for `(row, kv_head)` merge softmax partition triples and immediately quantize for projection while warm in level-1 (L1) cache. Publish partial sums before incrementing arrival and use acquire ordering before merge. Reset the counter per generation only once no old worker can arrive. Preserve deterministic merge order; treat fusing this with an Arm PLE-to-NPU pipeline as a proposal.

## 6. Vectorized sampling and completion without busy waits

Top-K operates on the `k` largest logits (unnormalized token scores). For `k=1` use argmax without normalizing if only the winner is needed. For `1<k<=1024`, LiteRT-LM `4dcc05f8` seeds a min-heap and uses Google Highway SIMD threshold comparison, unrolling by four vectors. At 16-byte NEON VL that is 16 FP32 scores per group; do not confuse four vectors with four lanes.

```text
heap = topk_seed(valid_logits, k, deterministic_score_id_order)
for four complete vectors in remaining_logits:
    tau = broadcast(heap.worst_score)
    if AllFalse(could_beat_or_tie(v0..v3, tau)): continue
    evaluate candidate lanes against updated heap root with token-ID tie break
finish remaining scalar lanes; normalize only required survivors
```

A block mask from the old threshold may admit excess candidates; it must not discard a valid tie winner. Define NaN/infinity handling before SIMD compare. With ascending-ID scan and earlier-ID tie preference, equal late scores cannot displace earlier ones, so strict `Gt` (greater than) is valid for that traversal. Reuse heap/logit buffers (`2ebb9b56`, `e727695a`) and prefer direct FP16-logit reads; for grammar masks reuse a 32-bit bitset and enumerate set bits with count-trailing-zeros (`0405a616`). **Measured:** `k=40`, 256K logits `0.177→0.037 ms` (4.8×); `k=256` `0.252→0.119 ms` (2.1×). Explicit vector-index argmax works around Android Clang not vectorizing scalar winner tracking (`a669e5e6`).

LiteRT-LM `39889f6f` replaces iOS Metal command-buffer sleep with completion publication and an Arm64 event wait; avoids the reported `15–25%` decode penalty on iPhone 15 Pro. `LDAXR` is an acquire load with exclusive monitor, `WFE` waits for an event, `SEV` sends one, and `CLREX` clears the exclusive monitor. The flag must be aligned, valid until callback and waiter retire, and use compatible atomics.

```text
callback: publish_result_or_error(); atomic_store_release(done, 1); SEV()
waiter:   while LDAXR_acquire(done) == 0:
              WFE()                  # recheck on every wake
          CLREX()
          consume_result_or_error()
```

Attach the callback before submission. Test callback-before-wait, event between load and wait, unrelated events and command failure. Use normal blocking completion when callback or supported hardware is unavailable; if adding a deadline, arrange an actual wake source, not just a timer check after an indefinite `WFE`. Do not hold executor/worker locks across callback dispatch.

## 7. Verification checklist and evidence trail

1. **Build/runtime parity:** audit actual `sdot`, `smmla`, table lookup and SME op emission; assert fallback on missing subfeatures, wrong normal/streaming VL, mismatched pack ABI, and restricted affinity. Include dot-product-only boards and migration/context-switch tests.
2. **Numerical parity:** compare forced-token fake-quant traces (quantization emulated explicitly) across four layers; include cosine similarity and output norm ratio, not cosine alone. Check group scales, bias compensation, FHT positive/negative rounding, tail canaries, KV wrap/reject and PLE sentinel masks. Test bad-scale, bad-tail and narrow-accumulator controls that must fail. Compare exact logits/IDs for pure layout/schedule refactors.
3. **Performance:** run alternating A/B/B/A with similar clocks/thermals and cache-cold full requests plus warm microbenchmarks. Sweep `M=1,2,4,15,16,31,32,64,128`; sweep ordinary and streaming worker counts and measure barriers, true selected kernel, memory bytes, joules/token, tokens/s, and startup. Record all-core/fast-core and oversubscribed negatives.
4. **OS memory/worker traps:** Strata reports `120.5→23.5 s` Linux startup by sorting warm page access and using sequential readahead for the weight phase, not metadata. Treat `MemAvailable` skeptically when dirty/shared/locked pages are unreclaimable. These are host-side observations, not Arm instruction gains; remeasure before porting. Strata's bit-plane output head and Magnitude's streamed PLE are separate proposals for an Arm integration, not shipped KleidiAI paths.

Evidence: [llama.cpp](../../../../../docs/forensics/llama-cpp.md), [LiteRT-LM](../../../../../docs/forensics/litert-lm.md), [silent baseline and packer notes](../../../../../docs/forensics/tip-of-main-silent-baselines.md), [ExecuTorch](../../../../../docs/forensics/sota-ecosystem.md), [Magnitude](../../../../../docs/forensics/magnitude.md), [Strata](../../../../../docs/forensics/strata-and-rustingstrata.md), [cold-start synthesis](../../../../../docs/cross-pollination/cold-start-npu-disaggregation-and-sampling.md), and [Wave 3 verification synthesis](../../../../../docs/cross-pollination/wave3-14-runtime-synthesis.md).
