# Opus 5.5 Second-Opinion Critique & Synthesis — Cross-Runtime Inference Optimization Skills

> **[ARCHIVED REVIEW ARTIFACT]**: This document is a point-in-time `Claude Opus 5.5` adversarial critique of the early `e037661` 18-skill / 10-engine snapshot. Every finding recorded here—including defects `D1–D14`, missing skills `N1–N5`, validator checks, unintegrated Wave-3/Wave-4 runtimes, Gates `G1–G11`, and Chimera designs `D1–D7`—has been integrated into the live 26-skill, 14-runtime suite. For current canonical specifications, see:
> - [`skills/router/references/beyond-sota-composites.md`](../skills/router/references/beyond-sota-composites.md) (Chimera architectures `D1–D7` + Composites `1–8`)
> - [`skills/common/five-gate-verification-and-negative-results/references/master-negative-result-ledger.md`](../skills/common/five-gate-verification-and-negative-results/references/master-negative-result-ledger.md) (14-engine negative-result ledger + canonical Gates `G1–G11`)
> - [`docs/cross-pollination/wave3-14-runtime-synthesis.md`](../docs/cross-pollination/wave3-14-runtime-synthesis.md) (Wave-3 14-runtime synthesis)
> - [`docs/cross-pollination/multi-agent-and-multi-model-serving.md`](../docs/cross-pollination/multi-agent-and-multi-model-serving.md) (Wave-4 multi-agent & multi-model synthesis)

**Reviewer:** Claude Opus 5.5 (independent, adversarial). **Mode:** read-only. Nothing was written under `repos\*`.

**What was reviewed**
- The master blueprint and 5 per-engine cross-pollination syntheses.
- `justinchuby/inference-runtime-skills` at `e037661`, plus the untracked `skills/platforms/`.
  - That repo was being edited while I reviewed it. Line counts were re-taken at the end against a temp copy.
- Tip-of-`main` source of 13 engines:
  - Local checkouts: TRT-Edge-LLM, TensorFold, llama.cpp, mlx, mlx-lm, LiteRT-LM.
  - Shallow clones: uzu, basalt (jesdga95 + aesoteric-labs), Strata (Niko1221 + RustingStudio), magnitude, sglang `ad696e4`, vllm `53d0920`, flashinfer `c1f3e300`.
- ExecuTorch was **not** surveyed at tip. Its row comes from the existing forensics.

**Evidence tags**

| Tag | Meaning |
|---|---|
| [V] | I read the source line myself |
| [A] | Reported by a read-only explore agent with path:line; not re-read by me |
| [C] | Commit-level evidence (hash or PR) |
| [F] | Taken from our existing forensics or syntheses |
| n/s | Not surveyed |
| — | Looked for and not found |

---

## 0. Executive Verdict (read this if nothing else)

1. **The 4 new engines are invisible to the skill suite.**
   - `uzu|basalt|strata|magnitude` appear **0 times** in `skills/**`, `AGENTS.md` and `README.md`. There is 1 mention in `docs/forensics/`.
   - `README.md:3,21,36,57` still says "10 production engines".
   - These engines are the only sources of the most novel techniques in this review: elastic KV↔expert arbitration, 3-tier NVMe experts, the DSpark/DFly2/LiLiCorr drafters, and rotated-domain KV.
2. **Speculative decoding laws are wrong for MoE.**
   - Under out-of-core MoE, verifying *m* tokens touches E[U(m)] = E·(1−(1−k/E)^m) distinct experts (an upper bound that assumes independence).
   - Example: 74.7 experts at m=8 versus 10 at m=1 (E=512, k=10), i.e. 7.5× the expert traffic.
   - No skill prices this term. Magnitude measured Apple speculation flipping from −7% to +10.7% depending on context length [C `79f9cc4`]. §1-B1 and §4-D2 give the fix.
3. **No skill owns memory arbitration.** Elastic KV is now mainstream:
   - vLLM `ExtensibleKVCache` [V];
   - LiteRT `kv_increment_size` [A];
   - uzu Metal sparse buffers [V];
   - Strata `--kv-grow` (HIP VMM) and `--kv-streaming`;
   - Basalt's elastic KV↔expert trade.

   The skills still treat KV as a fixed pool. §4-D1 proposes a unified value-density arbiter.
4. **The KV-quant acceptance gate is falsifiably too weak.**
   - `radix-kv…/SKILL.md:15,33` gates on needle-in-a-haystack and "<3% PPL".
   - Strata's q4_0+Hadamard KV **passes needle while long-document PPL rises 8–12%**.
   - The gate needs long-doc KL, RULER multi-hop, tool-JSON exact match and code pass@1. See §3-G3.
5. **The accuracy gate has 4 mutually inconsistent definitions:**
   - `AGENTS.md:40`: cos≥0.99 and norm∈[0.95,1.05]. This is looser than even the most permissive tier in the validator script.
   - `dual_accuracy_gate.py:14–16`: three tiers, 0.9995/±0.005, 0.995/±0.02 and 0.99/±0.035.
   - Four skills hard-code 0.995/[0.98,1.02].
   - `radix…:94` calls cos>0.999 "exact parity".
6. **The Vulkan platform skill states a rule that tip-of-`main` llama.cpp contradicts.** It bans spec-constant-sized register arrays and claims "100% register-promoted across RADV, ANV, NV, Adreno".
   - llama.cpp sizes its FA register arrays from spec constants: `flash_attn_base.glsl:5–11` and `flash_attn.comp:30–34,152,280` [V].
   - It then clamps per **vendor** where spills occur: Arc A770 at `:1319`, Qualcomm D>128 at 16 rows (≈40× slower, Windows TDR risk) at `:1344`, and Br=32 at `:1400` [V].
   - It measures spills with `VK_KHR_pipeline_executable_properties` (`ggml-vulkan.cpp:817–870`) [V].
   - The skill would cause agents to make wrong edits.
7. **Platform constants are written as universal laws.** Tip-of-`main` shows that every crossover is a per-chip table:
   - mlx `get_qmv_batch_limit` ranges 6–33 by GPU generation × size × D/O band [V];
   - TensorFold's M-ladder is 1/≤16/33–64/65–128 [V];
   - llama.cpp Metal minimum rows by dtype is 2–6 [A];
   - Strata `--adapt-mid` swings −8%…+9% by GPU.

   Laws must carry a `calibrate:` block, not a constant.
8. **Determinism and batch invariance are treated as an afterthought** ("token_sha256 where deterministic"). Four engines already implement them by construction, and none of these is in a skill:
   - TensorFold: int32 split-K, which is associative [V];
   - FlashInfer: `fixed_split_size` [V];
   - SGLang: batch-major tile order [A];
   - Magnitude: row-class tuning units [C].
9. **Eviction policy is a blind spot.** The skills say "LRU". SGLang tip ships LRU, LFU, priority, **TLRU** (a tail-latency budget), **SLRU** and **state-cost** eviction for recurrent checkpoints, using the restore-cost fit d=1.862e-5, e=3.33e-6 (`evict_policy.py:50–140`) [V]. LRU is wrong for hybrid models because restore cost is quadratic in position.
10. **Validator status at time of read:** FAILED with 2 errors (`heterogeneous-npu…` 86 lines, `vulkan-coopmat…` 89 lines vs MIN 90). Separately, a 90-line floor rewards padding; switch to a token ceiling with required sections (§3-A).

> Correction to my own earlier interim note: I previously reported "all SKILL.md < 90 lines". That count excluded blank lines. With the validator's counting, 16/18 pass and 2 fail.

---

## 1. Blind Spots & Contradictions (falsifiable; each has evidence and a fix)

### B1. Speculation × out-of-core MoE: the missing expert-union term — **Critical**

The current crossover in `adaptive-speculative-decoding` compares AL against draft+verify compute only. For MoE where some experts miss the cache, verify cost depends on the **union** of experts touched by all m verify rows.

$$U(m)=E\left(1-\left(1-\tfrac{k}{E}\right)^m\right)\quad\text{(independence upper bound; measure the real union)}$$

| Model shape | U(1) | U(4) | U(8) | U(16) |
|---|---|---|---|---|
| E=128, k=8 | 8 | 29.1 | 51.6 | 82.4 |
| E=256, k=8 | 8 | 30.5 | 57.4 | 102.0 |
| E=512, k=10 | 10 | 38.8 | 74.7 | 138.6 |

**Win condition.** Let μ = miss rate, τ = per-expert fetch time per layer (or CPU miss-compute time) and L = number of layers. Speculation is profitable only if

$$\frac{AL(m)\cdot T_1}{T_{draft}+T_c(m)+L\,\tau\,\mu_m U(m)}>1,\qquad T_1=T_c(1)+L\,\tau\,\mu_1 k.$$

**Worked example.** L=48, k=8, E=128, τ=0.3 ms, μ=0.2 and T_c=15 ms give T₁≈38 ms. At m=8, T_m≈172 ms, so the **break-even AL is about 4.5**. Most chat workloads never reach that.

**Evidence**
- Magnitude Apple: speculation measured −7% at short context and +10.7% at 65K [C `79f9cc4`].
- RustingStrata MTP grows the distinct-expert set from 10,240 to 10,496 [C].
- Strata gates drafting with `--spec-min-p`.

**Fix**
- Add the union term to `spec_decode_advisor.py`.
- Clamp the tree width per tier.
- Prefetch the experts predicted by the draft router during drafting (§4-D2).

### B2. No KV ↔ expert ↔ draft memory-arbitration law — **Critical**

Elastic KV is shipping in five places, and all of them trade KV against weights or workspace:
- vLLM `vllm/v1/worker/extensible_kv_cache.py:89–146` [V]: reserve the address space, `commit` blocks on demand, and track `torch_reserve_growth_bytes` and `reserved_headroom_bytes` against the torch caching allocator.
- LiteRT `kv_increment_size` (`llm_litert_compiled_model_executor.cc:3108,3180`) [A].
- uzu Metal sparse buffers [V].
- Strata `--kv-grow` (HIP VMM; pays off on ≤24 GB cards at ≥128K) and `--kv-streaming` (32K resident window, 13.7 KB RAM per token, from 64K, never under WSL).
- Basalt elastic KV↔experts [C `8de238b`, `3dd9e13`, `9bbe52c`].

Strata's own rule of thumb is that 1 GB of KV ≈ 700 experts. In RustingStrata, 4 slots @32K cost 2,560 MB and leave room for 5,567 experts, while a Q8 KV costs 1,360 MB and leaves room for 6,779 experts.

**The skill gap.** No skill states the equilibrium condition ∂goodput/∂byte_KV = ∂goodput/∂byte_expert = ∂goodput/∂byte_draft, and none covers hysteresis or migration cost.

**Fix:** a new common skill (§3-B N1) plus design §4-D1.

### B3. KV quantization is gated on the wrong metric — **High**

| What the skill says | Evidence against it | Fix |
|---|---|---|
| `radix-kv…/SKILL.md:15`: needle retrieval is the failure mode | Strata q4_0+Hadamard passes needle while long-doc PPL rises 8–12% | Gate with long-doc token KL plus RULER multi-hop, tool-JSON exact match and code pass@1 |
| `radix-kv…/SKILL.md:33`: TQ4 gives "<3% PPL" at 64K | That PPL delta comes from the source PRs, not from tail tasks | Report the KL at the p99 token, not the mean |
| No asymmetric K/V guidance | Strata k8v4 saves 23% memory but prompts run 2–5% slower | Add a K/V asymmetry rule: K is more sensitive (post-RoPE outliers) and V tolerates lower bits |

### B4. Four inconsistent accuracy gates — **High**

The definitions are listed in §0-5. Agents will choose whichever gate passes.

**Fix**
- Make `dual_accuracy_gate.py` TIERS the single source of truth.
- Skills cite tier **names** (`lossless`, `quantized`, `aggressive_lowbit`), never numbers.
- `AGENTS.md` must drop its own [0.95,1.05] gate.
- Add a logit top-k KL gate: cosine on hidden states can't see tail-token flips.

### B5. Vendor and driver regimes are missing from routing — **High**

The router keys on ISA family. llama.cpp tip keys on **vendor × driver × UMA × architecture** [V, `ggml-vulkan.cpp:1318–1445`]:
- **RDNA:** occupancy is deliberately limited with dummy shared memory (26/30 KB, giving 4 subgroups per SIMD). The comment says "values are guessed, tested on RDNA2".
- **coopmat1:** doubled block rows only on **UMA** RDNA3/4 with n_rows≥64, because it "regresses on discrete RDNA4".
- **NVIDIA:** shared-memory staging only when hsk and hsv < 256.
- **Qualcomm:** block_rows capped at 8 when D>128 (≈40× spill and a Windows GPU timeout).
- **Intel Arc A770:** one row per thread to avoid spills.
- **AMD proprietary driver:** crash workarounds.

**Fix:** the router input must be `(vendor_id, driver_id/version, deviceType∈{integrated,discrete}, ISA/arch, subgroup sizes)`, and every Vulkan rule must name the vendor scope.

### B6. Vulkan skill contradicts tip-of-`main` — **High**

The details are in §0-6. The correct rule:

> Spec-constant-sized arrays are acceptable and are used by llama.cpp. Register pressure is a function of (block_rows, D, vendor). Verify with `VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR` and clamp per vendor.

### B7. Contradictory zero-fill rules — **Medium**

| Source | Rule |
|---|---|
| `hybrid-recurrent…/SKILL.md:48` | memset attention blocks when recycling them into GDN/Mamba slots |
| LiteRT | never memset masked KV |
| vLLM `ExtensibleKVCache` | zero new blocks on commit |

**Unified rule:** zero a byte range **iff its consumer reads it without a validity mask**.
- Recurrent state, conv taps and padded MMA tiles are read in full, so zero them.
- Attention KV behind a causal or length mask is never read, so don't zero it.
- Freshly committed VMM pages: zero only if a fully-read consumer can map them.

This replaces three rules with one predicate an agent can check.

### B8. Fraction-based sparse-attention gate vs a byte-budget gate — **Medium**

The skill gates sparse attention on L_kv>2048 and k/L≤¼. The real crossover is about bytes:

$$\text{sparse wins iff } L\,b_{idx}+k\,b_{kv}+T_{topk}(L)\cdot BW < L\,b_{kv}\iff L>\frac{k\,b_{kv}+T_{topk}(L)\,BW}{b_{kv}-b_{idx}}.$$

**Evidence**
- uzu QSA ranks only when (prefix+suffix)/compression_ratio > token_budget [V].
- Top-k cost is itself regime-dependent: Basalt Hy4 FP8 two-pass top-K drops 21.4→15.1 µs at 12,288 rows and 34.1→18.6 µs at 131,072 rows on RTX 5090 [C `394f9e5`]; uzu's bitonic merge drops 22.2→7.5 µs [C `858e82a`].

### B9. The think-strip law over-generalizes — **Medium**

`radix…:94` asserts parity against a history with `<think>` blocks stripped. **Interleaved-thinking** templates keep reasoning across tool calls inside one agent turn, so stripping is wrong for them, and reusing KV across a strip boundary is template-specific.

**Fix:** derive the strip and keep spans by diffing the chat-template render of turn n vs turn n+1. Never use a fixed law.

### B10. Eviction is cost-blind — **Medium**

SGLang `evict_policy.py` [V]:
- **TLRU** budget = max(L_hist + Q̂ − threshold, 0). Nodes beyond the budget are "TEL-safe" and evicted first.
- **StateCost** restore cost = d·Δn + e·(end² − start²)/2e5 (quadratic in position, since attention re-prefill is O(n²)).
- **SLRU** protects nodes with ≥2 hits.

vLLM uses an O(1) doubly-linked LRU free queue and hashes at a granularity finer than one block [A].

**Fix:** the radix skill must define eviction as minimizing expected restore-seconds per byte, not recency.

### B11. Tree verify is under-specified for hybrid, sparse and looped-depth attention — **Medium**

The skills give m* without these state-handling costs:
- **GDN/Mamba tree verify** costs O(nodes²) or needs per-node state copies. TRT-Edge caps it at a 64-node tree [F]; uzu runs a fused GDN tree verify [C `653f788`, `8f474f1`].
- **SWA rings under verify:** uzu uses a 4096-row suffix region and accept-time dead-copy elision [V]. TRT-Edge rounds the retained range to whole pages (`boundedSwaKVPageManager.cpp:45–63`) [A].
- **DSA/QSA indexers:** each tree node may select a different top-k, so the cost of the shared-prefix indexer has to be amortized.
- **Looped-depth cores** (Magnitude Inkling 2 [C `eae8827`]): acceptance depends on the loop count.

**Fix:** add a per-architecture "verify-state cost" table to the spec skill and fold it into m*.

### B12. Shared bandwidth on UMA and host DRAM is ignored — **Medium**

The moe skill's CPU-miss fraction F* assumes CPU compute and H2D DMA are independent. They are not:
- On a discrete GPU, CPU expert GEMV and PCIe DMA both draw from **host DRAM bandwidth**.
- On UMA (Apple, GB10, Strix Halo), expert prefetch competes with the GPU's decode reads of the **same** DRAM.

Magnitude prices this: overlap-priced DMA and a UMA conveyor [C `4f8fc0c`]. Prefetch pays only if

$$\text{hit-time saved} > \frac{B_{prefetch}}{BW_{shared}}\cdot\text{(decode bytes per second displaced)}.$$

**Fix:** add `BW_shared` to the moe skill and `F*`.

### B13. Calibration knobs are per machine — **Medium**

**Evidence**
- Strata `--calibrate` keeps a setting only if it is more than 3% faster.
- TINY_CACHE rules cost 13–22% on RTX 5080.
- RustingStrata `CALIBRATION.md` and its first-run kernel compile cache.
- Magnitude runs tuning at download time [C].

**Fix:** every number in a law must be tagged `(hardware, model, commit)` or moved into a `calibrate:` block with a measurement command.

### B14. Prefix-cache timing side channel — **Low, but must be stated**

Shared prefix caches leak whether another tenant sent the same prefix, through TTFT. Basalt-fork `cache_scope/TTL/no_store` [C `43e47bd`, `db78f25`] controls retention, not the timing side channel.

**Fix:** per-tenant cache salt (vLLM-style `cache_salt`) plus a deny-list. Add this to the radix skill.

### B15. Bookkeeping contradictions — **Low**

- The DSA shared-indexer number is −22.2% (98.47→76.56 ms) in one document and −22.7% (799→618 ms) in another. These are different measurements: cite both with their scope, or pick one.
- Line budgets disagree: 90–320 in the validator vs about 200–350 in the blueprint.
- The engine count says 10, but 14 engines are covered.

---

## 2. Attention & KV Management Deep Comparison Matrix (14 runtimes)

### 2a. Attention and KV storage

| Runtime | Attention paradigms (first-class) | KV layout / paging | KV quant | Prefix reuse / eviction | Elasticity / offload |
|---|---|---|---|---|---|
| **TRT-Edge-LLM** | XQA JIT decode with M-tile 8 (decode) / 32 (spec) / 16 (SM80 spec, D=512) [V `decoderXQAJitCompiler.h:96–107`]; CTM decode GQA admission 8/16 with per-launch split-K [A]; skip-softmax r<0.3 [F] | Paged; bounded SWA page manager rounds the retained range to pages [A] | n/s | n/s | Static engine pools |
| **TensorFold** | DSA with **shared indexer across layers** (−22%) [F]; hy4 cooperative 48-CTA prefill with grid.sync [A] | Arena; 64-bit tree mask [F] | n/s | n/s | VMM arena [F] |
| **llama.cpp** | FA vec vs MMA vs WMMA/MFMA per vendor; vec when GQA>4, excluded at D≥256 or KV≥8192 (`fattn.cu:802`); AMD cutoffs (`:835`) [A]; Vulkan vendor-tuned FA [V] | **Unified, non-paged cell array** with seq-id sets; transactional slot rollback (`llama-kv-cache.cpp:793`) [A]; iSWA dual cache | q8_0/q4_0/q4_1/iq4_nl/q5 K and V, **read in place** on the vec path (`fattn.cu:780`) [A]; WHT KV `#21038` [C] | Slot prompt reuse; host-RAM prompt cache | Fixed `n_ctx`; CUDA VMM pools [F] |
| **mlx** | `sdpa_vector` 1-pass/2-pass (BN=BD=32, function constants) [A]; steel attention; NAX gates [V `quantized.cpp:640–709`] | Framework; KV is the caller's | Quantized matmul primitives | — | Residency sets, `MLX_RESIDENCY_SET_MAX_PCT` [A] |
| **mlx-lm** | Uses mlx SDPA; prefill step 2048 with cache clear between chunks [A] | `KVCache` grows in steps of 256 (concat); `RotatingKVCache` (sinks + ring) | `QuantizedKVCache` group 64 / 8 bits [A] | Server prompt cache; **all-or-nothing trim** [A] | Step growth |
| **LiteRT-LM** | Compiled-model executor (GPU/NPU delegates); dynamic decode mask shape (`:3115`) [A] | Static buffers + `kv_increment_size` growth (`:3108,3180`) [A] | n/s | Prefix cache with **media-hash spans** (`cached_session.cc:389`, `prefix_cache.cc:17–47`) [A] | Dynamic KV growth; 16 MiB streamed weight load (`model_resources_streaming.cc:313–363`) [A] |
| **SGLang** | Backend zoo (FlashInfer/FA3/Triton/TRT-LLM MLA/NSA for DSA) | Token-granular pool + **radix tree**; HiCache L1/L2/L3 [F] | FP8 KV | **LRU/LFU/priority/TLRU/SLRU/state-cost** [V `evict_policy.py`]; leaf-first locked eviction (`radix_cache.py:650–699`) [A] | Retraction with `new_token_ratio` decay [A]; HiCache host/storage tiers |
| **vLLM** | Many backends; FA `num_splits` rules 1/32/≤2 with a D=512 branch (`flash_attn.py:262–393`) [A] | Paged blocks; **hybrid groups with page-size unification** — pad Mamba pages, scale non-MLA attention block size, MLA row-aligned only (`kv_cache_planning.py:214–290`) [V] | FP8 KV | Block-hash prefix cache; O(1) LRU free queue; hash granularity finer than a block [A] | **`ExtensibleKVCache`**: reserve, commit, defragment or shrink; graphs stay valid at fixed offsets [V]; KV connectors |
| **FlashInfer** | Paged/ragged prefill and decode, **cascade** (shared prefix), **POD**, MLA (2-CTA on Blackwell), block-sparse [F]; base-2 state with empty-safe merge (`state.cuh:28–85`) [A] | Caller-owned page tables | FP8 `prmt` fast dequant (`vec_dtypes.cuh:223–450`) [A] | Cascade = structural prefix sharing | — (library) |
| **ExecuTorch** [F] | Exported SDPA with delegates (XNNPACK/CoreML/QNN/Vulkan) | Static-shape KV updated in place via `index_put` | **TQ4 codebook** `#19866` [C] | n/s | QNN multi-graph shared weights |
| **uzu** | SWA ring, **sinks**, softcap, **gated attention**, V RMS-norm, **KV sharing**, **log-scaling {alpha, position_floor}**, conv taps, L2Clip; **QSA indexer with budget gate** [V]; two-pass merge with sinks/gates, D 64–512 [A] | **MxuTiled** (32/16/16) layout; 4096-row **suffix region** for speculation [V] | int8 + bf16 per-key scales + **random-sign rotation** [V] | n/s | **Metal sparse buffers** (elastic) [V] |
| **Basalt** | DSV4.1 **MLA+DSA**; ERNIE 64-head indexer; **Hy4 FP8 two-pass top-K** [C `394f9e5`]; Gemma4 SWA ring 1024; `mqa_chunk` with sink | Contiguous; conversation cache aligned to 4 KB pages; **no paged/radix** | **FP8/INT8/NVFP4** [C `31fb746`, `cc48d62`] | Conversation park/spill [C `c706c1a`, `a01019b`]; fork adds cache_scope/TTL/no_store | **Elastic KV ↔ experts** [C] |
| **Strata** (Niko + Rusting) | Vulkan decode splits: ≥16 positions per split, 32 splits, merge cap 256 (`attn_decode.comp:27`, `backend.rs:9–19`) [A]; Rusting: QSA pool 4, **MLA absorbed**, **TurboQuant WHT-128 rotated-domain attention** (`src/kv_turbo.rs`) [A] | Streaming window (32K resident) | **int8 / q4_0+Hadamard / k8v4** | Rusting: prefix cache only *planned* | **`--kv-grow` (HIP VMM)**, **`--kv-streaming` to RAM** (13.7 KB per token), never under WSL |
| **Magnitude** | Decode/prefill merge with shared-weight cutoff at 256 partitions (`decode_merge.cuh:10–29`) [A]; tuned partitions `SEISMIC_TUNE_PARTS`; **Inkling 2 looped core** [C `eae8827`] | **Flexing KV** | n/s | Prefix cache | KV flexes against 3-tier experts |

### 2b. Hybrid state, speculation, MoE and determinism

| Runtime | Hybrid / recurrent state | Spec-verify state handling | Drafters | MoE tiering | Determinism |
|---|---|---|---|---|---|
| TRT-Edge-LLM | GDN | GDN **64-node tree** [F] | EAGLE-4, DFlash2+DDTree, Domino; low-rank candidate head with exact 256-bin radix select (`lowRankCandidateHeadKernels.cu:639–658`) [A] | Marlin MoE | n/s |
| TensorFold | Hybrid | 64-bit tree mask; **single-launch MoE verify** (`fitq_mix.cu`) [V] | Tree | **Union CLOCK leases**, router forecast, io_uring O_DIRECT [F] | **int32 split-K ⇒ order-independent; RNE no-FMA epilogue ⇒ bit-exact CPU mirror** [V] |
| llama.cpp | `llama-memory-hybrid` | Transactional rollback [A] | Draft model, n-gram | **In-graph ClassLRU** `#31233/#33963` [C]; `--cpu-moe`/`-ot` | Not by default |
| mlx-lm | ArraysCache/Mamba | All-or-nothing trim | Draft model, `num_draft_tokens=2` | `gather_qmm` with argsort (`moe.py:18–27`) [A] | — |
| LiteRT-LM | n/s | n/s | n/s | — | — |
| SGLang | Mamba radix with checkpoints; **state-cost eviction** [V] | Overlap scheduler with conditional barriers (`scheduler.py:2482–2600`) [A] | EAGLE/EAGLE3/MTP/n-gram | elastic_ep (not inspected) | **batch_invariant_ops**: batch-major tile order, scoped DeepGEMM deterministic toggle [A] |
| vLLM | Mamba in pages (padded) [V] | Fused rewind `#51674`; tree budget `#47808`; −1 spec placeholders in `AsyncScheduler` [A] | EAGLE/MTP/n-gram/suffix/**DFlash/DSpark** (draft-only SWA buckets excluded from group sizing, `kv_cache_planning.py:377`) [A] | EP | Batch-invariant mode |
| FlashInfer | — | — | Sampling kernels (two-pivot rejection, min-p) [A] | — | **`fixed_split_size`** (`scheduler.cuh:651–674`) [V] |
| ExecuTorch | n/s | n/s | n/s | — | — |
| uzu | GDN | **Fused GDN tree verify** [C]; accept with dead-copy elision; **accept behind the next draft** (`stream.rs ~575–720`) [V] | **DFlash with confidence head** [C `d756743`], DFlare, **DSpark (low-rank Markov)**, Weaver | megamoe MiraiM/MiraiS(QTIP)/NVFP4, **in-memory only** | — |
| Basalt | — | Batched DFlash2 graphs [C `cc674b3`] | **MTP→DFlash2** [C `129329f`], DSpark ≤5 [C `0a8fc0c`]: 90→262 tok/s conversation, 776 structured (RTX 5090) | **VRAM/RAM/SSD** (DeepSeek at 2.8 tok/s) [C `623c464`, `64ac202`, `80b9e53`]; **no io_uring** | — |
| Strata | — | MTP | MTP (Niko RTX 5070: 93.0/73.7/60.3 tok/s at 4K/128K/262K) | **RAM-pinned experts + GPU hot cache from a routing profile; CPU computes misses**; `--pcie-frac`; Rusting slot cache with decay (`src/expert_cache.rs`) | `--calibrate` >3% rule |
| Magnitude | Looped core | — | **MTP→DFlash→DSpark→DFlash2→LiLiCorr** [C `482e6ab`: 28.7→38.8% acceptance] | **GPU/RAM/NVMe; BankPool horizon heap; overlap-priced DMA; UMA conveyor**; io_uring [C `df6e671`]; Windows overlapped reads [C `0644a6c`] | **Row-class tuning units, never split** [C] |

### 2c. Paradigms that MUST be first-class in the skills

Each is a distinct decision axis, and an agent must be able to pick a branch from a regime check.

| # | Paradigm | Branches | Owning skill |
|---|---|---|---|
| 1 | KV physical model | unified cells (llama.cpp) ∣ paged blocks (vLLM) ∣ token pool + radix (SGLang) ∣ static ring (ExecuTorch/LiteRT) ∣ contiguous + park/spill (Basalt) ∣ sparse-buffer elastic (uzu) | radix-kv (split from KV quant) |
| 2 | KV elasticity | fixed ∣ step-growth ∣ VMM commit/shrink ∣ RAM streaming window | **NEW** memory-arbitration |
| 3 | KV precision | FP8 ∣ int8+scales ∣ rotated (WHT / random-sign) low-bit ∣ asymmetric K/V ∣ codebook (TQ4) ∣ NVFP4 | **NEW** kv-quantization |
| 4 | Attention sparsity | dense ∣ SWA ring with sinks ∣ trained indexer (DSA/QSA, shared across layers) ∣ budget-gated ∣ cascade/shared-prefix | hybrid + attention-kernel |
| 5 | Attention modifiers | sinks, softcap, output gates, log-scaling with position floor, KV sharing, MLA absorption | attention-kernel (**NEW**) |
| 6 | Split-KV scheduling | binary-search chunk vs graph-padded grid (FlashInfer) ∣ fixed split (invariance) ∣ vendor-tuned FA (llama.cpp) ∣ tuned partitions (Magnitude) | attention-kernel (**NEW**) |
| 7 | Verify-state handling | trim/rollback ∣ suffix region + dead-copy accept ∣ fused rewind ∣ hybrid state tree ∣ accept-behind-draft | adaptive-spec |
| 8 | Eviction objective | LRU ∣ SLRU ∣ TLRU (tail budget) ∣ state restore-cost | radix-kv |
| 9 | Expert tiering | in-memory ∣ GPU slot cache over RAM ∣ CPU-computes-misses ∣ NVMe 3-tier with horizon heap | moe-routing + **NEW** arbitration |
| 10 | Determinism | none ∣ fixed split ∣ batch-major order ∣ integer accumulation ∣ tuning-unit invariance | **NEW** determinism-autotune |

---

## 3. Skill Suite Architecture & Agent-Ergonomics Audit

### 3-A. Concrete defects (snapshot: `e037661` + untracked `skills/platforms/`; 18 skills)

| # | Sev. | Defect | Evidence | Fix |
|---|---|---|---|---|
| D1 | High | 4 new engines are absent from skills, AGENTS and README | 0 grep hits; `README.md:3,21,36,57` say 10 engines | Integrate §2 rows; README → 14 |
| D2 | High | 4 inconsistent accuracy gates | `AGENTS.md:40`; `dual_accuracy_gate.py:14–16`; `m-regime:100`, `hybrid:92`, `blackwell:86`, `radix:94` | Single TIERS source; skills cite tier names |
| D3 | High | Vulkan spec-constant ban and "100% register-promoted" claim are false at llama.cpp tip | `vulkan-coopmat…/SKILL.md:36–38,60` vs `flash_attn.comp:30–34,152,280` and `ggml-vulkan.cpp:1319,1344,1400` | Replace with a measure-and-clamp-per-vendor rule |
| D4 | Med | Validator fails (2 files); the floor rewards padding | Validator run on a temp copy: 86 and 89 lines vs MIN 90 | Replace MIN lines with a **≤3.5K-token ceiling** plus required-section checks |
| D5 | Med | Zero-fill rule contradicts LiteRT and vLLM | `hybrid…:48` | The single consumer-mask predicate (B7) |
| D6 | Med | KV-quant gate too weak | `radix…:15,33` | §3-G3 |
| D7 | Med | Think-strip parity hard-codes template semantics | `radix…:12,94` | Template-diff-derived spans |
| D8 | Med | No cost-aware eviction | `radix…` mentions only trie and LRU | Add TLRU, SLRU and state-cost |
| D9 | Med | No dense attention kernel and scheduling skill | No skill covers split-KV sizing, vec-vs-MMA, merge math or head-dim branches | New skill N3 |
| D10 | Med | Determinism not first-class | `five-gate…:23` "where deterministic" | New skill N4 |
| D11 | Med | Spec skill constants are Thor-specific; no MoE union, hybrid-state or KV-dequant terms in m* | `adaptive-spec…:21–24,56`; advisor defaults `--draft-ms-onepass 9.75` | Tag constants by hardware; add the B1 and B11 terms |
| D12 | Low | AGENTS.md is 13.9 KB (~3.5K tokens) and always loaded | File size | Cut to a ≤4 KB router plus a regime table |
| D13 | Low | No programmatic router | No route/detect script exists | `scripts/route.py` emitting skill IDs from detected `(vendor, driver, UMA, arch, model features, workload)` |
| D14 | Low | DSA −22.2% vs −22.7%; budget 90–320 vs 200–350 | docs | Reconcile |

### 3-B. Missing skills (minimum set)

| ID | Proposed path | Scope | Why it can't be folded in |
|---|---|---|---|
| N1 | `common/memory-arbitration-elastic-kv-and-expert-tiering` | Value-density arbiter across KV, experts, draft weights and staging; VMM commit/shrink; hysteresis; WSL pin caps | It cuts across radix-kv and moe; neither owns the trade between them |
| N2 | `common/kv-quantization-and-tail-accuracy` | Rotation choice (WHT vs random-sign), K/V asymmetry, per-layer bits, scales layout, in-place dequant on decode, tail gates | Precision is orthogonal to prefix reuse; today it is buried in radix |
| N3 | `common/attention-kernel-scheduling-and-split-kv` | Split-KV chunk search, graph-padded grids, base-2 merge, GQA packing, vec vs MMA per vendor, sinks/softcap/gates/log-scaling | No skill owns the single hottest kernel |
| N4 | `common/determinism-batch-invariance-and-install-time-autotune` | Integer-accumulation invariance, fixed split, row-class tuning units, deadline-bounded calibration cache | It turns every gate from statistical into bit-exact wherever possible |
| N5 | `platforms/host-os-storage-io` | io_uring O_DIRECT, Windows overlapped NO_BUFFERING, macOS F_NOCACHE, WSL constraints, Android UFS | The I/O path is OS-specific; it lives in moe today but serves KV streaming, weight load and n-gram embeddings too |

**Extend rather than create:**
- adaptive-spec: add DSpark, DFly2, LiLiCorr, the confidence head, accept-behind-draft, the suffix region with dead-copy accept, and the MoE union term.
- moe: add BW_shared and BankPool horizon-heap eviction.
- vulkan: add a vendor table.

### 3-C. Agent-ergonomics: shape every SKILL.md for zero wrong-regime edits

Required section order. The validator should enforce it.

1. **`Applies-When` (≤8 lines, machine-checkable predicates)**, for example `vendor in {AMD} and deviceType==discrete and arch>=RDNA3`.
2. **`Do-Not-Apply-When`**: the negative regimes. An agent stops here if any line matches.
3. **`Laws`**: each with symbols, a units line and a `calibrate:` block when any constant is hardware-derived.
4. **`Recipe`**: steps, each naming the file pattern it edits in the 3 most common runtimes.
5. **`Gate`**: one command, its pass threshold **by tier name**, and the expected failure signature.
6. **`Evidence`**: ≤12 rows, with the long tail moved to `references/`.

**Budgets**
- SKILL.md ≤3.5K tokens.
- `references/*.md` loaded only on demand.
- AGENTS.md ≤4 KB.
- An agent working a typical task should load **≤3 skills** (router + 1 common + 1 platform), about 10K tokens.

### 3-D. Sharper falsifiable gates (proposed replacements)

| Gate | Metric | Threshold | Catches |
|---|---|---|---|
| G1 Bit-exact | `token_sha256` across batch sizes {1,3,8,max} and split configs | Equal (integer-accumulation and fixed-split paths) | Batch-variance, split-K races, MoE router 1-ULP flips |
| G2 Logit tail | Teacher-forced top-k (k=20) KL per token, p99 | `lossless` ≤1e-4; `quantized` ≤5e-3 | Tail flips invisible to cosine |
| G3 KV-quant tail | Long-doc (≥32K) per-token KL p99 + RULER multi-hop + tool-JSON exact match + code pass@1 | All within 1 pt of the BF16 KV baseline | Strata-style "needle passes, PPL +8–12%" |
| G4 Regime sweep | tok/s at M∈{1,2,4,8,16,32,64,128} and ctx∈{4K,32K,128K} | No cell below 0.98× baseline | Wins in one regime that regress another |
| G5 Arbitration | 3-phase trace (chat → 128K doc → tool loop) vs 5 static splits | ≥ best static −2% in every phase; ≤1 migration per 256 steps | Oscillation and wrong static splits |
| G6 Spec MoE | Speculative vs plain at 3 miss rates (warm, 50%, cold) | Breaker trips before a −2% loss | The B1 union blowup |
| G7 Vendor spill | Pipeline-executable stats (Vulkan), `-Xptxas -v` (CUDA), Metal compiler stats | 0 scratch bytes on each listed vendor | The D3 false claim |
| G8 Cold start | Peak RSS ≤1.05× (weights + arena); TTFT p99 | — | Load-time regressions |
| G9 Multi-tenant & version isolation | Identical prompt probes across distinct `cache_salt` tenants, reused `lora_id` slots, and post-wake `reload_weights()` | `0` cross-tenant/adapter/version hits across KV, `mm_hash` encoder cache, coalescer & drafter; salted hit/miss TTFT indistinguishable under timing pad | Unsalted side caches (`B22`), mutable `lora_id` KV poisoning (`B23`, `vLLM #59335`), post-wake stale KV |
| G10 Agentic tool-loop goodput & fairness | 64-workflow multi-turn DAG trace (1–30s tool waits, 4-way fan-out, 10% cold prefixes, 12 Zipf LoRAs, 32 JSON schemas) at 92% HBM | `0` thrash collapse ($\rho_{\text{eff}} < 0.95$); cold-prefix & minority-LoRA p99 TTFT $\le 2.5\times$ median; decode p99 TPOT $\le 1.05\times$ SLO; grammar RSS $\le 1.1\times$ cap | `14×` recompute thrash (`B16`), greedy LPM `7×` starvation (`B17`), `max_loras` starvation (`B25`), grammar RSS leak (`B24`) |
| G11 Multi-model sleep/wake & bridge | 20 cycles of VMM sleep(L1/L2)$\to$wake+reload+graph+TP+drafter; plus `>=32K` Scout$\to$Reasoner `Cache Bridge` handoff | Sleeping HBM residual $\le 64\text{ MiB}$; `0` NCCL/HIP/drafter errors; bridged top-20 KL p99 $\le 0.02$, RULER within `1 pt`, `0` unhealed 2-hop bridges | Graph scratch leak (`#59909`), NCCL unmap crash (`#54108`), stale FP8 scales (`#61240`), drafter NaNs (`#62405`), bridge drift (`B27–B31`) |

> **Wave-4 Multi-Agent & Multi-Model Extension**: Full blind-spot derivations (`B16–B31`), Laws `1–9`, Gates `G9–G11`, and Chimera architectures `D6` (`ShadowPriced-Residency-Ladder`) & `D7` (`CriticalPath-Agent-Fabric`) are detailed in [`multi-agent-and-multi-model-serving.md`](../docs/cross-pollination/multi-agent-and-multi-model-serving.md).

---

## 4. Second-Opinion Beyond-SOTA Designs

None of these duplicates the blueprint's five (zero-recompute reasoning KV, entropy/context-priced speculation, VMM hybrid arena + TQ4, predictive in-graph out-of-core MoE, self-proving kernel loop). No single engine among the 14 implements any of them completely.

### D1. [Common] Value-Density Memory Arbiter (KV ↔ experts ↔ draft ↔ staging)

**Model.** Every resident unit u (KV page, expert slot, draft weight shard, I/O staging buffer) has a value density in seconds saved per step per byte:

| Unit | v(u) |
|---|---|
| Expert e on tier t | f_e·(τ_miss,t − τ_hit)/S_e, with f_e the per-step use probability from a decayed routing histogram (as in the Rusting slot cache) |
| Retained prefix node n | P_reuse(n,H)·R(n)/(bytes_n·H), with R from the SGLang restore-cost fit d·Δn + e·(end² − start²)/2·s and P_reuse from SLRU hit counts |
| Live KV | ∞ (a hard constraint); KV *headroom* for admission is valued at λ_admit = Δgoodput/bytes_req |
| Draft weights | (S_spec − 1)·T_step/bytes_draft, with S_spec read from the spec controller's EMA |

**Policy.**
- Keep a min-heap of resident v and a max-heap of non-resident v.
- Swap only if (v_in − v_out)·Δ·H > C_mig(Δ), where C_mig is refetch time plus map/unmap cost.
- That hysteresis prevents thrash; each swap costs O(log n).
- At equilibrium all classes share one shadow price λ, the KKT condition of max goodput subject to Σ bytes ≤ B.

**Platform-specific**

| Platform | How the arbiter maps onto it |
|---|---|
| CUDA | `cuMemMap`/`cuMemUnmap` at 2 MiB granularity; vLLM-style commit/shrink that keeps graph-captured offsets valid; cap torch growth via `torch_memory_limit` |
| ROCm | HIP VMM (Strata `--kv-grow`) |
| Metal | Sparse buffers (uzu) plus residency-set sharding (skill rule: ≤32 sets, ≤5% each); count the wired limit as B |
| UMA in general | B includes the OS page cache; expert prefetch also debits BW_shared (B12) |
| WSL | Pinned-memory caps forbid RAM KV streaming (Strata) |
| Mobile | LiteRT `kv_increment_size` step growth; experts n/a |

**Gate:** G5.

### D2. [Common] Union-Aware Speculative Verify with Draft-Guided Expert Prefetch

**Tree scoring.** Score each candidate node j by

$$\text{score}(j)=\prod_{i\le j}c_i\;-\;\lambda\,\Delta U(j)\,\mu\,\tau\,L,$$

where c are draft confidences (uzu's DFlash confidence head [C `d756743`]) and ΔU(j) is the set of experts node j adds that aren't already in the union.

**Steps**
1. Estimate ΔU(j) cheaply by running the **target router**, a GEMV of about d×E per layer, on the draft's hidden state where it lives in the target space (MTP or EAGLE features). Otherwise use the n-gram expert co-occurrence of the draft tokens.
2. Build the tree greedily by score until the marginal score is ≤0.
3. **Prefetch** the experts in ∪ΔU during drafting. This is uzu's draft-guess prefetch for n-gram embeddings (`stream.rs:207–248`) applied to experts. Price the overlap as Magnitude does.

**Why it beats each engine**
- Strata gates on `--spec-min-p` but is union-blind.
- Magnitude prices DMA but doesn't shape the tree by it.
- uzu prefetches embeddings, not experts.

**Expected regime:** out-of-core MoE at μ≥0.1, where B1 shows the break-even AL rising from about 1.5 (in-memory: (T_draft+T_c(8))/T_c(1) = 23/15) to about 4.5.

**Gate:** G6.

### D3. [Common] Rotated-Domain Two-Tier KV that Doubles as the Sparse Indexer

**Construction.**
- Store K as Hk in b_lo bits plus per-token norms (H = WHT-128 or random-sign, as in RustingStrata `kv_turbo.rs` and uzu).
- Store a residual at b_res bits so that b_lo + b_res ≈ 8.
- Because H is orthogonal, q·k = (Hq)·(Hk), so attention scores are computed on rotated codes.
- Use the b_lo codes **as the indexer** for top-k selection, so no separate indexer cache is needed. Then read the residual only for the selected k_sel tokens.

**Bytes per decode step per KV head** (L=128K, d=128): B_dense = L·d·b_hi/8 versus

$$B=L\left(\tfrac{d\,b_{lo}}{8}+s\right)+k_{sel}\tfrac{d\,b_{res}}{8}.$$

Example: b_hi=8, b_lo=2, b_res=6, k_sel=2048 and s=4 B of norm per token gives **4.9 MB vs 16.8 MB (3.4× less)**.

**Error bound.** With a logit perturbation Δ=‖δ‖_∞, ‖p′−p‖₁ ≤ e^{2Δ}−1. This holds because p′_i/p_i ∈ [e^{−2Δ}, e^{2Δ}]. It ties the code precision directly to the error in the attention distribution.

**Per-layer bits** by reverse water-filling on measured sensitivity w_l (layer KL per unit of score noise):

$$b_l=\bar b+\tfrac12\log_2\!\big(w_l/\textstyle\prod_{l'}w_{l'}^{1/L}\big),$$

clipped to {2,3,4,8}.

**Scope**
- Post-hoc for dense-trained models.
- For DSA-trained models, keep the trained indexer, quantize the indexer keys in the rotated domain (Basalt Hy4 FP8 two-pass), and leave the main KV unchanged.

**Gates:** indexer recall@k against exact top-k ≥0.98, plus G3.

### D4. [Common] Integer-Invariant Kernels + Deadline-Bounded Install-Time Autotuning

**Invariance.**
- For integer MMA, the accumulation Σ a_i w_i is exact and associative while K·A_max·W_max < 2^31, so **every split-K or stream-K order yields identical bits**.
- Limits: s8×s8 allows K<131,072; u8×s8 allows K<65,793; s4×s8 allows K<2.1M.
- Finish the epilogue in fixed IEEE round-to-nearest-even order with no FMA contraction (TensorFold `fitq_common.cuh:1–16`, `__fmul_rn`/`__fadd_rn` [V]) to get a **bit-exact CPU mirror**.
- Where integer MMA is unavailable, use a fixed split (FlashInfer `fixed_split_size`) with batch-major tile order (SGLang).

**Autotune.**
- Search space per op class: the M-ladder boundaries, split count and tile shape.
- Objective: Magnitude's service cost Σ_p weight(p)·median_time, with weight(p) = Σ_t term_weight(t)·launches(t,p)/time_default(t), using the model's real launch mix.
- Search by successive halving under a deadline T_budget (about 60–120 s at download or install).
- Adopt a config only if it beats the default by more than max(3%, 2·CI half-width). The 3% matches Strata's rule.
- **Tune per row class and never split a class.** Class boundaries are exactly the batch-invariance boundaries.
- Cache key: (device UUID, driver version, arch, power/clock policy, model hash). Invalidate on any change.

**Platform-specific targets**

| Platform | What to tune |
|---|---|
| CUDA | IMMA/wgmma int8 tiles; single-kernel last-arriver split-K via `atom.add.acq_rel.gpu` (`fitq_gemv.cuh:20–22` [V]) |
| Metal | Replace the static table in `get_qmv_batch_limit` (`quantized.cpp:89–146` [V]) with tuned values; NAX thresholds |
| Vulkan | Coopmat tier, dummy-shmem occupancy, block_rows per vendor (B5) |

**Gates:** G1 + G4.

### D5. [Platform-Specific] Tier-Aware NVMe → RAM → VRAM Streaming Pipelines

**Geometric chunk ramp.** To overlap the I/O of chunk i+1 with compute on chunk i, the chunk must satisfy c_{i+1}/BW_io ≤ c_i·t_c, so

$$c_{i+1}=r\,c_i,\quad r=BW_{io}\,t_c\;(=T_{comp}/T_{io}\text{ per byte}).$$

Start small, because the TTFT bubble is c₀/BW_io, and ramp until the remaining bytes are covered: c₀(r^N−1)/(r−1)=S. uzu's ramp 256 ×11/5 (r=2.2) with MIN_SPLIT 512 and TWO_CHUNK_MAX 1600 [V] is an instance of this law.

| Platform | Pipeline | Must-know constraint |
|---|---|---|
| Linux | io_uring + O_DIRECT, registered buffers, QD≥32, 1–8 MiB coalesced reads (Magnitude `df6e671`) | Logical-block alignment; avoid mmap when model >1.2× free RAM |
| Windows | `FILE_FLAG_NO_BUFFERING` + `FILE_FLAG_OVERLAPPED` + IOCP (Magnitude `0644a6c`) | Sector-aligned buffers and offsets |
| WSL2 | Model on the ext4 VHD, not `/mnt/c` | Pinned-memory caps; no RAM KV streaming (Strata) |
| macOS / UMA | `F_NOCACHE` + `F_RDADVISE` reading straight into wired buffers (UMA conveyor, Magnitude `4f8fc0c`) | No PCIe stage, but debits BW_shared; shard residency sets |
| Discrete GPU | Pinned staging ring → H2D on a copy stream; CPU computes misses when PCIe is saturated (`--pcie-frac`) | CPU GEMV and DMA share host DRAM bandwidth (B12) |
| Android | UFS reads with 16 MiB streamed load (LiteRT) | Thermal and big.LITTLE affinity (`cpu_affinity_utils.cc:50–117` [A]) |

**Gates:** I/O-overlap ≥90% (GPU idle-gap union < 10% of wall time), flat RSS within the ring budget, and G8.

---

## 5. Overlooked Tip-of-`main` Architectural Optimizations

These are "silent baseline" optimizations found in foundational kernel headers, initial drops and planners, mostly without standalone `perf:` commits. None is in a skill today.

### 5a. Cross-cutting patterns

1. **Determinism by construction.** Four distinct mechanisms:
   - TensorFold int32 split-K with a last-arriver A8 epilogue (`fitq_gemv.cuh:1,20–22`), and prompt rows identical to decode rows via `epi_a8` (`fitq_gpre.cuh:1`) [V];
   - FlashInfer `fixed_split_size` (`scheduler.cuh:651–674`) [V];
   - SGLang batch-major tile order with a scoped DeepGEMM deterministic toggle (`batch_invariant_ops.py:489–504,964–980`) [A];
   - Magnitude row-class tuning units.
2. **Vendor and driver occupancy throttling** with dummy shared memory, plus spill caps. llama.cpp Vulkan (`ggml-vulkan.cpp:1318–1445`) [V].
3. **M-regime ladders are per-chip tables**, never constants:
   - mlx 6–33 by gen/size/band (`quantized.cpp:89–146`) [V];
   - TensorFold 1 / ≤16 / 33–64 (each weight tile read once, `D64_BUDGET 49152`, `fitq_dec64.cuh:1–16`) / 65–128 stream-K [V];
   - TRT IQ2_XXS M≤8 no-workspace path [A];
   - llama.cpp Metal min rows 2–6 by dtype [A].
4. **Single-kernel split-K reduction** with `atom.add.acq_rel.gpu` and last-arriver epilogue; no second launch, no workspace zeroing [V].
5. **Cost-aware eviction** (SGLang six policies) [V].
6. **Elastic KV with graph-stable offsets** (vLLM reserve, commit, shrink) [V].
7. **Page-size unification for hybrid pools.** Pad Mamba pages to the max, scale non-MLA block size by integer ratios, pad MLA only by row alignment, and fall back to full allocation (`kv_cache_planning.py:214–290`) [V].
8. **Sampling baselines nobody cites:**
   - exact 256-bin radix select (TRT);
   - two-pivot rejection top-k/top-p with explicit IEEE math to dodge FTZ (FlashInfer `sampling.cuh:932–2067`);
   - one-pass fused Gumbel+argmax+entropy (TRT DiffusionGemma);
   - 8-way block-partitioned top-K (TRT `sampling.cu:137`) [A].
9. **Zero-work placeholder rows:** TensorFold's `fq_zero_x[32768]` zero activation row for empty token slots [V]; vLLM's −1 spec placeholders [A]. Graph padding without branching.
10. **Prefill chunk defaults are architecture:** mlx-lm 2048 with cache clear [A], LiteRT CPU chunking [A], uzu geometric ramp [V].
11. **Rotation folded into the kernel:** TensorFold fuses an in-SMEM rot_2048 with stream-K M=1, so the rotated activations never round-trip through global memory (`fitq_dec_rot.cuh:1–7`) [V]; output-side inverse FWHT (`fitq_gemv.cuh`) [V].
12. **Dequant via byte-permute and LOP3:**
    - `lop3` INT4 (TRT `dequantize.cuh:81–93`);
    - `prmt` selector LUT for IQ2 codes {8,25,43} (`w2a16SelectorTable.cu:29–30`);
    - FP8 `prmt` (FlashInfer);
    - Marlin AWQ zero-point folded into magic constants (`dequant.h:171–188`) [A].
13. **Graph-mode split planning.** FlashInfer keeps split-KV on under CUDA graphs with a padded grid of max(max_batch_size_if_split, total_tiles_q). With a fixed uniform q_len past the split budget it proves no request is split and skips the merge (`scheduler.cuh:590–700`) [V].
14. **Hazard tracking off by default.** mlx untracked hazard mode with intersection-based barriers (`allocator.cpp:17`, `device.cpp:405–468`) [A], mirroring Vulkan's barrier-only-when-needed rule.

### 5b. Per-engine catalog

| Engine | Overlooked optimization | Location | Target skill |
|---|---|---|---|
| TensorFold | IEEE RNE no-FMA epilogue gives a bit-exact CPU mirror | `zig/kernels/cuda/fitq_common.cuh:1–16` [V] | N4 |
| TensorFold | SegTab: many projections in one launch; MoE mixed-code planner with single-launch verify | `fitq_mix.cu`, `fitq_mix_plan.cuh:261` [V] | m-regime, moe |
| TensorFold | Stream-K boundaries rounded to multiples of 4 | `fitq_dec_rot.cuh` [V] | m-regime |
| TensorFold | Load-time deterministic repack; cooperative 48-CTA prefill with grid.sync | `fitq_load.cu`; `hy4_flash/ihc_fused_coop_prefill.cuh:6` [A] | liveness, N3 |
| TRT-Edge | XQA M-tile chosen per mode (8/32/16) | `decoderXQAJitCompiler.h:96–107` [V] | N3 |
| TRT-Edge | CTM decode GQA admission with per-launch split-K | `ctmDecodeAttentionRunner.h:90–108` [A] | N3 |
| TRT-Edge | Low-rank candidate head: exact radix select, row buckets {8,16,32,64}, K1 cap 512 | `lowRankCandidateHeadKernels.cu:639–658,796,1223` [A] | adaptive-spec |
| TRT-Edge | SWA retained range rounded to pages | `boundedSwaKVPageManager.cpp:45–63` [A] | radix-kv |
| llama.cpp | FA kernel choice by GQA, D and KV length; quantized KV read in place | `ggml-cuda/fattn.cu:780,802,835` [A] | N3, N2 |
| llama.cpp | Metal fusion groups ≤16 nodes; ≤8 command buffers; thread-group regime by row count | `ggml-metal-fusion.h:35`; `ggml-metal-device.cpp:866` [A] | metal platform |
| llama.cpp | Vulkan: per-vendor FA block rows and occupancy; pipeline-statistics capture | `ggml-vulkan.cpp:817–870,1318–1445` [V] | vulkan platform |
| llama.cpp | CPU chunking 16/64 elements with fallback when chunks < 4×threads or on NUMA | `ggml-cpu.c:1518` [A] | arm/x86 CPU |
| mlx | QMV batch-limit table; QVM split-K 8→32 at K>8192; qmv_quad for K=64/128 | `quantized.cpp:89–146` [V], `:812–830`, `:2387–2430` [A] | metal, m-regime |
| mlx | Steel swizzle_log by device class; `MLX_BFS_MAX_WIDTH=20` | `matmul.cpp:292–320`; `transforms.cpp:253` [A] | metal, liveness |
| mlx-lm | `async_eval` of the next step before `.item()`; KV step 256 | `generate.py` [A] | zero-bubble |
| LiteRT-LM | Media-hash spans in the prefix cache (multimodal reuse) | `prefix_cache.cc:17–47` [A] | radix-kv |
| LiteRT-LM | Pixel Tensor G3–G6 core affinity tables | `cpu_affinity_utils.cc:50–117` [A] | arm/big.LITTLE |
| SGLang | Overlap loop with **conditional** barriers (grammar or custom logit processors force a sync) | `managers/scheduler.py:2482–2600` [A] | zero-bubble |
| SGLang | TLRU / SLRU / state-cost eviction | `mem_cache/evict_policy.py:50–140` [V] | radix-kv |
| SGLang | CUDA-graph backend tiers full/breakable/disabled with prefill bucket padding | `cuda_graph_config.py:44–75` [A] | cuda-graphs |
| vLLM | ExtensibleKVCache: reserve address space, graph-stable offsets, torch-reserve-growth tracking | `v1/worker/extensible_kv_cache.py:89–146` [V] | N1, cuda-graphs |
| vLLM | Hybrid page-size unification; draft-only SWA buckets excluded | `v1/core/kv_cache_planning.py:214–290,377` [V/A] | hybrid, N1 |
| vLLM | `decode_stagger` = PP size for PP microbatching; −1 spec placeholders | `v1/core/sched/async_scheduler.py` [A] | zero-bubble |
| vLLM | Custom allreduce only for world≤4 and <512 KiB | `csrc/custom_all_reduce.cuh:303` [A] | collectives |
| FlashInfer | Binary-search KV chunk vs `max_batch_size_if_split`; min chunk max(128/page_size,1) pages; window-aware work estimate | `scheduler.cuh:94–127,590,637` [V/A] | N3 |
| FlashInfer | Fused add+RMSNorm+FP8 1×128 block quant | `norm.cuh:560–833` [A] | liveness/fusion |
| FlashInfer | sm_scale·log2e folded into exp2 softmax | `decode.cuh:942` [A] | N3 |
| uzu | Vulkan GEMV 256 threads × 8 outputs, row tiles 1/2/4/8; attention tile 32×32 at 30,336 B shared memory | `gemv.slang`, `generated/constants.slang` [A] | vulkan |
| uzu | radix_top_k_small: 6 passes, K≤512 | backends/vulkan [A] | sampling |
| Basalt | Dense batch cap 128 with a 32-row decode window | `include/basalt/dense/model.hpp:27–33` [A] | m-regime |
| Strata | Two-token wide-load path: +18% at 32K but −4–11% for one-token calls (regime-split it) | `attn_decode.comp:27` [A] | N3 |
| Magnitude | Merge shared-weight cutoff at 256 partitions; tuned partition count | `attention/decode_merge.cuh:10–29`, `prefill.cuh:2399` [A] | N3, N4 |

---

## 6. New-Engine Spot-Check Appendix

### uzu (trymirai/uzu)
- **Verified:**
  - The full attention-config surface (§2).
  - QSA budget gate [C `b226cca`, `00c6bb7`, `068b881`]; bitonic merge 22.2→7.5 µs [C `858e82a`].
  - int8 KV with bf16 scales and random-sign rotation; MxuTiled layout.
  - Metal sparse buffers.
  - Suffix region plus dead-copy accept; `skip()`.
  - Drafters DFlash+confidence head [C `d756743`], DFlare, DSpark, Weaver.
  - GDN fused tree verify [C `653f788`, `8f474f1`].
  - Accept behind the next draft.
  - NVMe n-gram embeddings: 125 vs 55 µs/tok, ramp 256 ×11/5.
  - megamoe MiraiM/MiraiS(QTIP)/NVFP4 [C `7c084b0`, `3decce6`].
  - BlockAttnRes [C `fc42edd`]; int8 GEMM [C `41d61a0`].
- **Not found:** out-of-core MoE (megamoe is in-memory only) and paged or radix KV.

### Basalt (jesdga95 + aesoteric-labs fork)
- **Verified:**
  - MLA+DSA and Hy4 FP8 two-pass top-K.
  - Elastic KV↔experts [C `8de238b`, `3dd9e13`, `9bbe52c`, `614e305`, `98c954d`].
  - FP8/INT8/NVFP4 KV.
  - Conversation park/spill.
  - MTP→DFlash2 and DSpark.
  - VRAM/RAM/SSD experts [C `623c464`, `64ac202`, `80b9e53`].
  - The fork adds cache_scope/TTL/no_store [C `43e47bd`, `db78f25`].
- **Not found:** io_uring and paged/radix KV. The fork does not mitigate the timing side channel.

### Strata (Niko1221 + RustingStudio)
- **Verified:**
  - RAM-pinned experts with a GPU hot cache built from a routing profile; CPU computes misses; `--pcie-frac`.
  - KV int8/q4_0/k8v4/streaming/grow.
  - `--calibrate` >3% rule.
  - Rusting: QSA pool 4, MLA absorbed, TurboQuant WHT-128, slot cache with decay, first-run compile cache, `CALIBRATION.md`.
  - MTP on RTX 3060: 80.5 vs 64.4, 113.4 vs 66.5, 108 vs 83.0.
- **Not found:** Rusting's prefix cache is only planned.

### Magnitude (magnitudedev/magnitude)
- **Verified:**
  - 3-tier experts; BankPool horizon heap; overlap-priced DMA; UMA conveyor [C `4f8fc0c`].
  - io_uring [C `df6e671`]; Windows overlapped reads [C `0644a6c`].
  - Flexing KV and prefix cache.
  - Drafter chain [C `482e6ab`, `79f9cc4`, `07dac3c`].
  - Inkling 2 looped core [C `eae8827`].
  - Download-time tuning; ZLUDA probe → Vulkan fallback.
  - Step-time model: per-step cost + entry_calls·cost + bytes/BW_weight + history_bytes/BW_attn, using measured topology paths only.

---

## 7. Limits of This Review

- The vLLM tip survey is partial. Not read: `gpu/model_runner.py`, `cudagraph_utils.py`, `spec_decode/dflash/speculator.py`, `rejection_sampler_utils.py`, `mamba_utils.py`, `dp_prefill_hold.py`.
- SGLang `monokernels/`, `weight_cache/`, `kv_canary/` and `elastic_ep/` were not inspected. They are likely sources of further silent baselines.
- ExecuTorch was not surveyed at tip.
- TRT-Edge and TensorFold KV-quant cells are n/s.
- [A] items were reported with path:line by read-only agents and spot-verified where marked [V]; the rest should be re-read before being cited in a SKILL.md.
- The skills repo changed during review. Line counts and gate inconsistencies reflect a final snapshot taken minutes before this report was written.
- All worked numbers in §1 and §4 are illustrative instantiations of the stated formulas, not measurements.
