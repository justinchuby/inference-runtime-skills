# Five-gate runbook and master negative-result ledger

The five delivery gates are ordered. `G1..G14` below are named subsystem fixtures, not a competing sequence.
Record exact model, method, hardware, driver and shape for each result, following the [profiling and timing pitfalls playbook](../../../../docs/checklists/profiling-and-timing-pitfalls.md) and [hardware caching and alignment playbook](../../../../docs/checklists/hardware-caching-and-alignment.md). A negative observation under one configuration is not a universal prohibition.

## Gate 1: qualify the actual binary and memory contract

Audit source and compiled code. Instruction selection, spill decisions and load movement can change after intermediate code inspection.

| Backend | Read out | Reject |
|---|---|---|
| CUDA | `cubin` ELF `.nv.info`, register/local metadata, `ptxas` output and final SASS via `cuobjdump` | Unexpected spills and producer-dependent loads above `ACQBULK` |
| AMD/HIP | `hsaco` ELF notes, vector/scalar register counts and scratch/spill metadata | Unexpected private scratch and occupancy cliff |
| Intel Xe | `zeinfo` / `.ze_info`, general-register file and spill sizes | Unexpected register/scratch growth and arithmetic model mismatch |
| Metal | Compile device target with `xcrun metal`; query pipelines' `maxTotalThreadsPerThreadgroup` | Failing pipeline, hidden threadgroup cap, or scratch/occupancy regression |
| Vulkan | Pipeline executable properties, reported scratch size and observed instruction eligibility | Missing support or unexpected scratch; absence of a counter is not zero |

CUDA programmatic dependent launch (PDL) allows a dependent grid to start early but not read a producer-controlled pointer before waiting.
Taint pointers derived from parameter-bank addresses in final assembly, following address arithmetic and copies. Allow early reads only for immutable independent buffers.
Check both PTX `griddepcontrol.wait` emission and final SASS `ACQBULK` ownership/order. `LDG.E.CONSTANT` is not safe just because the address is marked const.
Bind binary metadata to the dictionary of qualified targets. Unsupported tools or missing fields should cause an explicit unsupported/unverified receipt.
Count fusion patterns in CI: compare `test-fusion.cpp` multi-consumer graph twins and TensorRT-Edge-LLM `DualGemm` gate/up pairs.
Assert both fused-op instance counts and output parity; a fallback can be correct but much slower.

### Poison, canaries and red controls

- Fill recycled output, KV, recurrent and scratch arenas with `0xff`; interpreted as common IEEE floating formats these bits are a quiet NaN (qNaN), not a portable poison for every integer format.
- Surround them with known guard bytes on both sides; a 64-byte band detects over/under-writes but is not a bounds-proof.
- Exercise exact in-place aliasing and non-aliasing; force ragged `tile-1` and `tile+1`, half-packed tails and legal zero extents.
- Include `±Inf`, signed zeros, signaling/quiet NaN and subnormal classes according to the numerical contract.
- `0.0 * NaN` stays NaN. Reset using explicit fill or correct quantized zero-point, then test when block types change between layers or sessions.
- Plant `bad_scale`, `bad_tail`, `bad_accum`, altered poison and canary corruption. Require each fixture to fail where expected, and require the healthy twin to pass.
- TensorFold exercised 17 planted Intel Xe2 DPAS arithmetic faults. The model includes a floored 27-bit alignment window for groups of products, the prior accumulator added with round-to-nearest-even, and canonical NaN `0xffc00000`.
- Use large cancellation (`2^20..2^24`) to detect accidental half-width accumulators with small final magnitudes; test against a double-precision reference.
- Compare five byte-identical repeats for `replaces` contracts. For a numerical reorder, use model-specific tolerance and a defensible floating-point bound rather than demanding arbitrary bit parity.

For TensorRT-Edge-LLM's `edgellm_cuda_check`, inject the Nth driver/runtime failure, including allocation out of memory (OOM).
Once the failure triggers, allow cleanup/diagnostics per spec but reject any non-diagnostic submission following it.
Sweep through each significant call range (creation, reservation, submission, synchronization and teardown), not one convenient failure point.
Verify the correct error propagates and subsequent requests see recoverable state or a clearly failed engine. Test asynchronous errors explicitly, not just immediate return status.

## Gate 2: cold isolated benchmark

- Establish clock, thermal and memory-state controls and a stable timer resolution.
- Rotate at least four weight replicas and enough independent bytes to exceed twice last-level cache.
- Measure realistic warp/tile occupancy, scratch, bandwidth and launch time with warm controls.
- Sweep served dimensions, tile boundaries, short/long contexts and neighboring row classes.
- Predict the maximum application win (Amdahl's law). A kernel taking 4% of wall cannot save 6% by optimizing that kernel alone.
- For partial kernels, measure useful work: executed prefill tokens, valid split occupancy, padded rows and delivered output bytes.

## Gate 3: teacher-forced accuracy in layers and complete model

Bind candidate and reference to the same teacher-forced token sequence; feed token IDs even if candidate would have chosen another token.
For quick iteration use a four-layer fake-quant reference fixture (<60 s in the Edge-LLM report). Fake quantization reproduces scale/rounding before reference computation.
Test a true higher-precision checkpoint independently to measure model-quality loss rather than assuming fake-quant parity guarantees quality.
Compare cosine of candidate and reference vectors and the ratio of their Euclidean lengths. `[3,4]` versus `[6,8]` has cosine 1 and norm ratio 2.
Log maximum absolute and relative differences, finite classification and Kullback–Leibler divergence (KL) tails. State the KL reduction/bucket and logarithm base.
For compact top-20 KL, retain remaining probability mass as an explicit bucket or label a truncated/top-k-only metric.

| Policy | Cosine min | Norm ratio | KL p99 |
|---|---:|---|---:|
| Lossless | 0.9995 | 0.995–1.005 | 0.0001, plus exact token-hash policy |
| Quantized | 0.995 | 0.980–1.020 | 0.005 |
| Aggressive low-bit | 0.990 | 0.950–1.050 | 0.02 |

These are collection thresholds; individual fixtures (e.g. original four-layer Edge-LLM dense/FP4) used other documented bounds. Do not mix threshold suites in comparisons.
For a MoE (mixture-of-experts) greedy flip, first log the selected groups and the decision margin.
An observed one-unit-in-last-place route tie with KV/recurrent state cosine >0.991 and a logit cosine around 0.93 diagnoses a possible discrete choice rather than global corruption; isolate the row and compare fixed routing.
If state similarity also falls, narrow the fault to cache, recurrence or leading sublayer. Even a confirmed tie still fails a bitwise replacement policy.
Check run-repeat, solo vs concurrent, fresh vs resumed, allowed tensor-parallel partitioning, and draft target vs plain greedy.

## Gate 4: full serving with ABBA

Alternate baseline A, candidate B, B, A at fixed or recorded clocks. Repeat cold-load and fully warm cohorts separately.
Example: median A=10.4 ms, median B=10.0 ms yields 1.04x; report distribution and margin over noise, not just the mean.
As a starting evidence gate require >1.015x for the intended service shape and no meaningful neighbors below the promised threshold.
Use one and several streams, short and long inputs, dispatch transitions and memory pressure; include tool waits and media for applicable paths.
Record actual useful output, first-token delay (TTFT), per-output-token delay (TPOT), tail latency, resident high water, and throughput per completed request.
Validate speculative acceptance and controller movement; contract counters must represent real execution, not accounting.

## Gate 5: durable receipt

Record source and binary revisions, compiler and arch, model and input digests, device, memory budgets and clocks.
Attach pass/fail for the four earlier gates, active gates below, threshold/significance rationale, red-control detections and negative outcomes.
Use a content hash or signed release/CI record where required, not a claim that an unverified handwritten receipt is authenticated.

## Named subsystem gates G1–G21

| Gate | Fixture and passing condition |
|---|---|
| G1 bit-exact determinism | Identical token hash across allowed split/row configurations, solo, peers, resumed prefix and greedy verify |
| G2 logit tails | Teacher-forced top-20 KL p99 within tier limits; FP32 dequant reference and storage-noise RMS ratio <=8 where contracted |
| G3 quantized KV long-doc | >=32K, quantized KL p99 <=0.005; within one point on agreed multi-hop, tool JSON and code tests (stricter model contracts take precedence) |
| G4 multi-regime | Cold rows `{1,2,4,8,16,32,64,128}` and contexts `{4K,32K,128K}`; no cell below 0.98x baseline |
| G5 memory arbitration | Chat, 128K doc and tool loop; within 2% of best static per stage, at most one page migration per 256 steps in stable phase |
| G6 speculative MoE | Warm, 50% misses and cold experts; controller bypass before 2% loss at the agreed sampling horizon |
| G7 vendor binary | Zero disallowed spill/scratch bytes and zero tainted loads before the dependent-grid acquire |
| G8 startup memory | Peak RSS <=1.05x weights plus arenas on qualified load, and report TTFT p99 |
| G9 tenant/version | No unauthorized hits across tenant, adapter ID reuse or model reload, all side caches included; check timing separation within policy |
| G10 tool-loop goodput | 64 workflows, 1–30 s waits, fan-out four and churn at ~92% device memory; effective utilization <0.95, minority/cold TTFT p99 <=2.5x median and TPOT p99 <=1.05x target |
| G11 sleep/wake and bridge | 20 cycles, residual <=64 MiB with no backend/draft errors; bridge at >=32K, KL p99 <=0.02 and no unhealed two-hop state |
| G12 x86 and hybrid experts | No invalid instructions, saturated byte mismatch or dirty AMX tile-state preemptions; performance-core barrier p99 <5 us and calibrated >=1.15x baseline in qualified hybrid regime |
| G13 Apple UMA + NAX | <=32 capped residency sets, idle TTFT <=1.3x warm, no wasted `[64,4E)` sorts for `E` experts; quantized KV KL p99 <=0.005, test bypass sector eligibility and cold storage |
| G14 multimodal and PLE/ViT | Zero cross-media/tenant/adapter/epoch hits; retained 3D rotary positions match the original grid exactly; quality within preset per-task bound; zero stale lease use, cap overshoot or unhandled read errors |
| G15 text I/O and template parity | Pretokenizer regex fingerprint match, split UTF-8 byte hold-back without U+FFFD leaks, O(1) frontier stop/`<think>`/`<tool_call>` parity vs batch decode, control-only added-token masking, and multi-turn Jinja prefix stability |
| G16 Day-0 model golden parity | Zero unconsumed or duplicate checkpoint tensors, strict refusal on ambiguous config keys, and teacher-forced layer-by-layer parity (`diff_inference_trace.py`) at real dimensions and past `original_max_position_embeddings` before kernel tuning |
| G17 RoPE and numerical stability | FP64/FP32 range-reduced `pos * inv_freq` parity up to max context, `NORM` vs `NEOX` layout match, YaRN/LongRoPE `mscale` fidelity, and zero non-finite activations across FP16 residual/embed scales, `softcap`, and fully masked rows |
| G18 offline calibration and Pareto BPW | Chat-templated multilingual/code/JSON calibration coverage, rare-expert MoE token quotas, protected router/norm/sink tensors, and non-dominated KL-vs-BPW Pareto recipe verification (`bpw_budget_planner.py`) |
| G19 serving admission and fence-safe drain | Open-loop 2x burst + slow-reader + mid-flight disconnect soak with bounded `429`/`503` credit rejection, immediate first-token + `min(k, 10 ms)` SSE coalescing, `0` live-slot reuse before device/RDMA fences complete, and full memory recovery |
| G20 untrusted container hardening | 100% pre-allocation/pre-mmap checked-`u64` rejection across all 40 malformed `safetensors`/`GGUF`/alignment/offset/overflow classes (`safetensors_header_fuzz.py`), zero `pickle` in serving workers, bounded grammar/template budgets, and faulted-GPU worker quarantine |
| G21 cluster P/D and E/P/D goodput | Open-loop `req/s/GPU` win over tuned colocated chunked prefill under joint TTFT+TPOT SLO (`pd_disaggregation_advisor.py`), versioned KV/3D-mRoPE wire ABI validation, heterogeneous `TP_P != TP_D` shard parity, and bounded TTL orphan-lease reclamation on peer loss |

### G14 negative controls

1. Reuse placeholder tokens with different media bytes, frame sampling, position grids, adapter reload or tenant salt. Verify misses in features, prefixes and any coalescer.
2. Compare retained-patch 3D-mRoPE (multimodal rotary position embedding) coordinate tensors and text offsets before and after pruning, then test OCR, temporal QA and audio quality. A deliberately renumbered grid must fail.
3. Stress multiple media shape classes, expiry while requests run, expert eviction/reclaim, duplicate rows and asynchronous copies. Evicting a pinned encoder or PLE (per-layer embeddings) slot must fail a planted control.
4. Verify cold and reused TTFA (time to first audio), TTFT and p99 downstream decode latency under a preset cap/goodput target. Do not accept hash correctness while media thread starvation breaks service.

## Documented failures and traps: catalog

Entries include measured negative results, code-audited correctness failures, and specifically labeled negative controls. They are not all upstream reverts.

| # | Runtime / evidence | What failed | Guard or safe alternative |
|---|---|---|---|
| 1 | TensorFold #1741 | 2.6x warm tile choice became −6.7% in 16-stream serving | Cold multilayer rotation |
| 2 | TensorFold #3652 `60e67379` | `const __restrict__` producer pointer let final constant load run ahead of PDL wait | Remove erroneous qualifiers and taint-check final code |
| 3 | FlashInfer #2716/#2780 | Required SM100 dependent-grid wait compiled away | Check exact configuration and inspect emitted wait |
| 4 | TensorRT-Edge-LLM `f98267ff` | 32K draft vocabulary reduced speed to 0.97x | Check out-of-vocabulary rate; retain tested 48K–64K range |
| 5 | TensorFold fixed-15 receipt | Fixed wide verify lost 51% at 121K | Price long-context bytes |
| 6 | vLLM #47808 | Fixed speculation at concurrency 256 lost 33% | Bypass when saturated |
| 7 | TensorFold #3305 | +5.9% kernel win, adaptive controller shift, −3.2% serving | Recalibrate with controller active |
| 8 | TensorRT-Edge-LLM `471d34d6` | Hybrid skip-softmax lost 18% LongBench | Gate per layer by retained mass |
| 9 | llama.cpp #31913 | Multiply by zero did not reset poisoned recurrence | Fill actual zero |
| 10 | vLLM #35219 | Mamba-to-attention block recycle propagated NaN | Clear on repurpose |
| 11 | MLX #4211 | Single residency set hit paging collapse 21.96 to 0.39 tok/s | Capped first-fit residency |
| 12 | MLX #4883 | File-mapped buffers inside inappropriate residency set stalled | Exclude file-backed buffers |
| 13 | llama.cpp #26081/#28604 | UMA page cache duplicated weights or snooped bulk mappings | Classify memory quadrant |
| 14 | LiteRT-LM `df33afed` | Discarded COW shape patch | Advise only immutable pages |
| 15 | TensorFold ANE share receipt | Column splitting spent more on copies/sync and altered FP16 numerics | Place whole eligible stages |
| 16 | TensorFold `fad7e142` | Arm64 compiler ASLR changed generated registers/binary | Controlled builds and binary diff |
| 17 | llama.cpp AMX / SGLang kt-kernel audit | Tiny AMX tile padding and dirty tile context overhead | Measure crossover and release tile state |
| 18 | llama.cpp `368a80a6f` | Signed `-128` wrap/saturating packed multiply | Widen or prove range |
| 19 | MLX LM #1000 / MLX | Sorting at `[64,4E)` can run without grouped dispatch | Bind sort to execution choice |
| 20 | Strata Apple measurements | UMA CPU routing on the same memory bus measured 0.99x | Keep assets shared or stream with direct reads |
| 21 | uzu `f5b7aa4` / MLX #3601 | NAX truncated TF32 biases PV, extra launches materialize temporary arrays | Integer/qualified fused path |
| 22 | TensorFold #2014 | L2 side-stream prefetch stole bandwidth, −3.5% | Prefetch only with measured headroom |
| 23 | TensorFold `57805d5f` | RDNA4 BF16 mode caused greedy drift and −6.2% decode | Keep deterministic dot path |
| 24 | TensorFold #2238 | Faster FP8 unpack, 0.0% decode change | Change transferred bytes in a BW-bound loop |
| 25 | TensorFold #1603 | Glue fusion <2% service movement | Measure the idle/critical path, not op counts |
| 26 | TensorFold empty-block experiment | Removing 91% empty MoE blocks gave <=1.2% | Account for compaction overhead |
| 27 | TensorFold Vulkan 8-row receipt | −4.8% to −7.6% from spills | Smaller tiles and binary checks |
| 28 | TensorFold #3741 | Sub-percent bundle reverted | Use preselected significance margin |
| 29 | TensorFold `19f06dc5a` | Wider EXL3 input loads changed greedy outputs | Fused input reuse with verified order |
| 30 | TensorFold #2288 | Large NVFP4 prompt chunk overran cache sweet spot | Cold tune chunk length |
| 31 | Basalt W4A4 | Decode KLD rose about 50% in tested model | Preserve wider activations |
| 32 | Basalt/Strata `kv_q4.cu` | Opposite signed-max tie yielded split scale in one warp | Deterministic signed tie order |
| 33 | Strata `5173db096` | Clearing a partially mapped HIP arena faulted in ~half of trials | Map every span before launching clears |
| 34 | RustingStrata KV codec comparisons | Raw Q4 quality loss despite capacity gain | Rotate and run tail gate |
| 35 | ExecuTorch TQ4 audit | 64K capacity win but −30.4% speed at 8K | Separate speed and capacity admission |
| 36 | SGLang multi-agent serving synthesis | Greedy longest-prefix scheduling starved cold workflows | Age bound and fairness gate |
| 37 | vLLM #54108/#59909 | Sleep/wake hit collective unmap crashes or retained graph scratch | Quiesce ranks, verify 20 cycles |
| 38 | LiteRT-LM `4d4fd6e5` | Empty/zero-rank adapter path could consume poisoned buffer | Explicit guards and fill |
| 39 | MLX LM `3833c20` | Scalar type promotion caused ~35x recurrent regression | Audit dtypes before dispatch |
| 40 | llama.cpp #26727 | Reduced dtype image-to-column lowering corrupted OCR numerics | Use qualified float32 accumulation/lowering |
| 41 | TensorRT-Edge-LLM `23aa9e4d` | Empty KV and padded verify-tree rows produced `0*NaN` | Mask before exponentiation/contract |
| 42 | Strata x86 media receipt | Submit-thread starvation: 10.1 s baseline vs up to 193 s | Disjoint passive media pool |
| 43 | MLX #5069 | Shared memory assumption failed on devices with smaller opt-in limits | Query actual budget |
| 44 | Magnitude Vulkan port | Driver lowering reorganized precise fused math or crashed with duplicate cooperative-matrix zero constructors | Qualify `OpFmaKHR` and a single zero helper |
| 45 | llama.cpp #17786 / TensorFold `d5cca5aa0` | `std::regex` pretokenizer stack-overflowed on long ASCII runs; full-reply stop/think rescan went O(N^2) | Non-backtracking DFA/scanner and O(1) frontier cursors (`G15`) |
| 46 | TensorFold `ergo_rope64` / llama.cpp #30206 | BF16 `pos * inv_freq` hit 2–512 rad phase error; truncated YaRN dims collapsed long-context perplexity | FP64 Cody-Waite / FP32 phase reduction and exact `mscale` (`G17`) |
| 47 | MLX LM #1880 / TensorRT-Edge-LLM `zh_en_mixed` | Cross-group GPTQ Cholesky index shift and English-only static `amax` clipped CJK/tool activations | Global-to-group Hessian indexing and multilingual/code calibration (`G18`) |
| 48 | LiteRT-LM `79da172` / TensorFold `bafe90a` | Client disconnect recycled KV/pinned slots while async DMA or CUDA Graph still wrote to them | 5-state `draining -> reclaimed` lease gated on device/RDMA fences (`G19`) |
| 49 | TensorFold `2838386f5` / MLX #4887 / llama.cpp `b069e52` | Unchecked `8 + header_len` wrapped `u64` and unaligned GGUF metadata triggered UB before tensor reads | Checked `u64` interval bounds and aligned header copy before `mmap`/alloc (`G20`) |
| 50 | DistServe / SGLang #19746 / vLLM NIXL | Unpriced `P/D` KV wire transfer underperformed colocated chunked prefill on short-decode or slow-NIC fabrics | Require `T_xfer < T_colocated_interference` and open-loop `req/s/GPU` win (`G21`) |

The sources include the 14-engine synthesis; cross-engine rows are intentionally labeled by the actual measured or inspected runtime. Absence of a negative receipt for an engine is not proof of success.
Use this ledger as an admission checklist, then append newly qualified failures to the owning repository's ledger with the workload, testable replacement and uncertainty.
