# SOTA Inference Ecosystem Deep-Dive: `sglang`, `vllm`, `flashinfer`, and `executorch`

**Scope:** Phase 1 Independent Research via GitHub GraphQL/REST API (`sgl-project/sglang`, `vllm-project/vllm`, `flashinfer-ai/flashinfer`, `pytorch/executorch` through v0.7.8 / late-2026 commits).  
**Goal:** Distill commit- and PR-verified architectural mechanisms, quantitative benchmark speedups, subtle engineering pitfalls, and cross-pollination recipes that push local, edge, and server LLM/VLM runtimes to state-of-the-art and beyond.

---

## Executive Quantitative Summary Table

| Pillar | Technique | Repo & Primary PR / Commit | Measured Delta / Throughput | Key Mechanism |
|---|---|---|---|---|
| **1. Overlap & SpecDecode** | Zero-overhead CUDA stream overlap scheduler (`FutureMap` GPU slot relay) | `sglang` `#1677` (`9116b2896f`), `#1738` (`7ce3606891`), `#11210` (`1519a89cfd`), `#14096` (`45cf575852`) | **+10% to +30% throughput** (up to ~2x CPU-bound step reduction) | Separate `schedule_stream` & `forward_stream`; host prepares step $N+1$ with placeholder tokens resolved on GPU via `FutureMap` without D2H sync |
| **1. Overlap & SpecDecode** | GPU Model Runner V2 (NumPy vector state + GPU-persistent block tables + Triton sampler) | `vllm` `#25266` (`30b44a1598`), `#53183` (`4aab2b0ebe`) | Eliminates CPU persistent-batch & full-vocab logprob bottlenecks | CPU sends only per-step block-table **diffs**; Triton updates GPU-resident block tables & samples with per-request device RNG seeds |
| **1. Overlap & SpecDecode** | Multi-Token Prediction (MTP) + CUDA Graph + `torch.compile` | `sglang` `#3582` (`862dd76c76`), `#6081` (`10d60cd41b`), `#6985` (`886d344964`) | **1.76x BS=1 decode** on DeepSeek-V3/R1 (`38.2 -> 77 tok/s`); **1.34x** on Llama-4 Maverick | Multi-step draft/verify/extend CUDA graphs with parent-pointer tree linear attention (`#11133`, +6%) and in-graph metadata updates (`#32219`, `#56601`) |
| **1. Overlap & SpecDecode** | Parallel Block Drafting (**DFlash / DFlash2**) + Spec-V2 Overlap | `sglang` `#23000` (`588d1f7bc9`); `vllm` `#36847` (`494636b29d`), `#52816` (`b389ac2946`); `executorch` `#25336`, `#25843` | **+37.3% BS=1** (`846 -> 1,162 tok/s`) & **+34.4% @ c=32** (`11.4k -> 15.3k tok/s`) on B200 | Bidirectional block draft + grouped dynamic depthwise conv + low-rank bilinear Candidate Selector (`edge(p->c)`) walked in registers |
| **1. Overlap & SpecDecode** | Confidence-Scheduled Adaptive Speculative Verification | `vllm` `#47808` (`7f7a32cfec`), `#52228` (`3bb0a03f35`) | Prevents **-33% high-concurrency collapse** at $c=256$ while keeping $\pm 3\%$ of peak low-$c$ | Triton survival-product ($\prod \text{conf}_i$) intersected with profiled CUDA-graph step-cost curves + double-buffered EMA ($\alpha=0.8$) zero-sync budget |
| **1. Overlap & SpecDecode** | Parallel C++ Threadpool + Zero-Copy UVA Grammar Bitmasks (`XGrammar` / `llguidance`) | `vllm` `#21862` (`7e6544c797`), `#71717` (`49042f1d19`); `sglang` `#1752`, `#3298` | **1.5x–1.8x JSON throughput** (`#21862`); saves **80–300 µs/step** host overhead (`#71717`) | GIL-free C++ threadpool bitmask fill (`BS > 128`) + GPU kernel reading pinned host UVA bitmask directly over PCIe/C2C (read-once words, zero H2D copy) |
| **2. Radix & Hybrid KV** | Hierarchical RadixCache (`HiRadixCache`: VRAM -> NUMA Pinned DRAM -> Mooncake/NIXL/NVMe) | `sglang` `#2693` (`6c7a152c5a`), `#7211` (`d904959233`), `#10127` (`948b01a04c`), `#18113` (`36dc973cbf`) | **~50% TTFT reduction** on 4K shared prefixes; zero-thread DMA overlap | Event-driven stream sync (no OS threads), direct-pointer `cudaMemcpyAsync` faster than PCIe DMA, NUMA-bound host pools (`#11028`), draft-cache co-restore (`#30393`) |
| **2. Radix & Hybrid KV** | Decode-Side RadixCache in Disaggregated P/D + Reasoning Decode-Block Skip | `sglang` `#19746` (`5b7ce417d0`); `vllm` `#43797` (`d63108fb18`) | Transfers only **delta KV** over RDMA; prevents `<think>` trace cache pollution | NIXL decode-worker prefix tree + skipping decode-phase KV offload for reasoning models whose `<think>` tokens shift positions next turn |
| **2. Radix & Hybrid KV** | Unified Byte-Arena Hybrid KV + GDN `[N, HV, V, K]` Transpose + Packed Decode | `sglang` `#14792` (`e61dabf5e4`), `#20283` (`649d6f2bc8`), `#20627` (`9c87e137ee`); `vllm` `#37853` (`7cc302dd87`), `#56492` (`860da3dafd`) | **32x wider coalesced GDN state loads** (`K=256` vs `V=8`); collapses 6 kernels -> 1 | `CanonicalKVCaches` / `ChainAllocator` single byte arena, `cuMemMap` extensible KV cache after graph capture, pre-zeroing recycled Mamba->Attention blocks (`#35219`) |
| **3. FlashInfer Kernels** | Cascade Attention, POD-Attention, & Radix `top_k_first` Sampling | `flashinfer` `#858` (`39dc66d8d7`), `#2079` (`636a3abbb9`), `#3461` (`49cb250fa0`) | **2x–4x faster large-vocab sampling**; fused prefill+decode SM co-scheduling | Online LSE tree state merging (`merge_states`), persistent SM tile co-scheduling of TensorCore prefill + HBM decode, radix top-k before softmax |
| **3. FlashInfer Kernels** | MLA Matrix-Absorption Decode + 2-CTA Cluster + Asymmetric Warp Specialization | `flashinfer` `#551` (`5d454edc21`), `#804` (`106e6fc24a`), `#844` (`88e3dee17c`), `#952` (`60d37b741f`) | **2,821 GB/s HBM BW & 358.5 TFLOPs** on H100 | Absorbs $W_{UK}$ into $W_{UQ}$ and $W_{UV}$ into $W_O$ for decode -> MQA over 576-dim compressed latent KV; 4/4/2/8 warp split fits 512-dim accumulators in 64K regs |
| **3. FlashInfer Kernels** | Blackwell CuTe-DSL `rmsnorm_fp4quant`, `nvfp4_quantize` (3D TMA), Fused RoPE+FP8 | `flashinfer` `#2233` (`07d8568688`), `#2838` (`d426b1831e`), `#1924` (`8a88b0e31a`) | **1.74x** norm+FP4; **6.7 TB/s (84% B200 peak BW)**; **up to 5.7x** RoPE+FP8 | Dual-threshold vector/3D-TMA `SWIZZLE_128B` dispatch, TVM-FFI + `JITLink` `.o` caching (**3–30 ms** reload, `#1641`, `#3874`), whole-sublayer GDN/Attention megakernels |
| **4. MoE & Comm Overlap** | Single-Batch Overlap (SBO) & Persistent MegaMoE (GPU-Initiated RDMA / NVLS) | `sglang` `#9660` (`20aad5b5ab`); `flashinfer` `#6346` (`399b6c1d31`), `#7961` (`74c8d6bd09`), `#10075` (`1c4f529440`); `vllm` `#62603` (`94febce756`) | **+11–18% decode tput**, **+23% prefill tput**, **-48% MoE layer latency** (`#62603`); **-24.2%** B200 MegaMoE (`#10075`) | Per-`block_m` atomic signal pipelining (`Down GEMM` -> `Combine`), persistent cooperative kernel with NCCL GIN RDMA + LSA + NVLS `multimem.red` barrier + N72/N80 tiles |
| **5. ExecuTorch Edge** | AOT Liveness Arena Packing + SpinQuant/QAT `8da4w` KleidiAI + MLX TurboQuant TQ4 & Vulkan CoopMat | `executorch` `exir/memory_planning.py`, `#8345`, `#19866` (`5395f2084e`), `#24000` (`6840285327`), `#26183` (`220c642427`) | **2.6x decode (`50.2 tok/s`) & 4.3x prefill (`260.5 tok/s`)**, **-60% PTE / -50% RSS** on Android; **+31.6%** M2 Ultra INT4 decode | Greedy-by-size `SharedObject` arena packing, nop view erasure (`#22651`), zero-malloc `Method::execute()`, integer FHT (`408/577`), 4-bit codebook KV cache |

---

## Pillar 1: Zero-Overhead CPU Overlap Scheduling, Speculative Verification & Structured Output Bitmasks

### 1.1 Stream-Based Zero-Overhead CPU Overlap Scheduling (`sglang` & `vllm` MRV2)

#### Architectural Evolution: From Overlap Threads to Pure Dual-Stream GPU Relay
1. **Early Overlap (`sglang` PR `#1677` `9116b2896f`, PR `#1738` `7ce3606891`, PR `#2051` `edad373135`, PR `#2067` `7d671e4ad2`)**:
   - Observed that Python scheduling, RadixCache matching, paged metadata preparation, and sampling consumed 30–50% of per-step wall-clock time while the GPU sat idle.
   - Overlapped step $N+1$ CPU scheduling and Triton metadata preparation (`#2051`) with step $N$'s GPU forward pass, immediately delivering **+10% throughput** with RadixCache off and substantially higher gains with RadixCache on.
2. **Threadless Pure CUDA Stream Overlap (`sglang` PR `#11210` `1519a89cfd`, PR `#54508` `abffdc41f4`, PR `#54834` `e9fe51cf4b`)**:
   - Deleted the Python overlap worker thread (`tp_worker_overlap_thread.py`) and replaced it with two explicit CUDA streams in a single process: `schedule_stream` (H2D metadata copies, `FutureMap` token/seq_len resolution) and `forward_stream` (model compute + sampling).
   - **`FutureMap` GPU-Resident Slot Relay**: Because batch $N+1$ is scheduled on the CPU *before* batch $N$'s output token IDs exist, the CPU assigns negative placeholder indices (`-slot_idx`) into `input_ids`. Once batch $N$ finishes sampling on `forward_stream`, it writes sampled token IDs, updated `seq_lens`, and speculative RNG seeds into pre-allocated GPU `FutureMap` slots; `schedule_stream` waits on a CUDA event and runs a tiny gather kernel to materialize real `input_ids` right before batch $N+1$'s forward pass—zero D2H synchronization on the critical path.
   - PR `#54508` (`abffdc41f4`) cleanly factored overlap into two orthogonal invariants: `launches_before_result` (can step $N+1$ launch before step $N$'s host result arrives?) and `runs_ahead_of_forwards` (does metadata preparation run ahead of in-flight forwards?).
3. **vLLM GPU Model Runner V2 (`vllm` PR `#25266` `30b44a1598`, PR `#53183` `4aab2b0ebe`, PR `#29311` `f242cfcdd5`, PR `#40848` `f2ace1d57d`)**:
   - **GPU-Persistent Block Tables via Delta Diffs**: Instead of reconstructing and H2D-copying full `[batch_size, max_blocks_per_req]` block tables every step, CPU maintains zero full block tables—it transmits only **incremental block diffs** per step. A Triton kernel updates persistent GPU block tables and constructs ephemeral contiguous forward block tables on device.
   - **Contiguous NumPy Vectorization & Triton Sampler**: Replaced Python object dictionaries and "persistent batch" index shuffling with flat NumPy arrays on CPU; moved Gumbel-max / top-k / top-p sampling and per-request RNG seed management into Triton kernels that materialize **only top-$k$ logprobs** rather than `[B, V]` full-vocab logprob tensors.
   - **CPU All-Reduce for Async DP Scheduling (`#29311`)**: When `async_scheduling=True` with Data Parallelism (`DP > 1`), running `torch.distributed.all_reduce` on GPU tensors stalled the GPU compute stream; moving DP token-count coordination to a **CPU process-group all-reduce** preserved uninterrupted GPU overlap.
   - **Rust Frontend (`#40848`, `vllm-frontend-rs`)**: Offloaded HTTP/OpenAI request parsing, detokenization streaming, and tokenization out of Python to eliminate GIL contention altogether.

#### Subtle Overlap Pitfalls & Battle-Tested Fixes
- **Back-to-Back Prefill (`EXTEND`) TTFT Inflation (`sglang` PR `#11856`, `8f01a12d43`)**: Under aggressive overlap, launching `curr_batch` (prefill $B_2$) before processing outputs of `last_batch` (prefill $B_1$) delays $B_1$'s first-token emission by the entire duration of $B_2$'s compute-heavy prefill! **Rule:** Only launch ahead unconditionally for decode; when `last_batch` and `curr_batch` are both prefill/extend, drain `last_batch` result emission first.
- **Silent Overlap Deactivation on Logprobs (`sglang` PR `#14096`, `45cf575852`)**: Returning logprobs inadvertently triggered an eager `.cpu()` sync inside the forward path, silently serializing the overlap scheduler; deferring D2H logprob copy to the result handler recovered **+30% throughput**.
- **WAR (Write-After-Read) Hazard on Shared Pool Tables (`sglang` PR `#27967`, `949326d922`)**: `schedule_stream` writing next-step token-to-KV mappings into `req_to_token_pool` can overwrite slots still being read by an in-flight `forward_stream` attention kernel (exposed on ROCm). Requires a bidirectional event fence (`schedule_stream.wait_event(last_forward_done_event)`).
- **Cross-Stream Caching Allocator Use-After-Free (`sglang` PR `#34076`, `393eaed509`)**: Temporary index tensors (`mix_running_indices`) allocated on `schedule_stream` and consumed on `forward_stream` will be recycled prematurely by the caching allocator unless `tensor.record_stream(forward_stream)` is called.
- **Python Cyclic GC Stalls & Frozen-Heap Graph Leaks (`sglang` PR `#49263` `e9fd9efea4`, PR `#50982` `c67db7c762`)**: Pause `gc.disable()` during CUDA graph capture and freeze long-lived objects (`gc.freeze()`), *but* explicitly break cyclic references (`runner <-> attn_backend`) before recapturing graphs, because objects referenced from the frozen permanent generation leak gigabytes of VRAM.

---

### 1.2 Multi-Step Speculative Verification: EAGLE-3, MTP, DFlash2 & Confidence-Scheduled Adaptive Budgets

#### Three-Graph Zero-Sync Speculative Pipeline
- **SGLang Spec-V2 (`PR #3582` `862dd76c76`, `PR #8490` `fa3202b824`, `PR #23000` `588d1f7bc9`, `PR #32219` `d9cf7b0a8b`, `PR #56601` `886c17fe24`)**:
  - Executes `[Draft Graph] -> [Target Verify Graph] -> [Draft Extend Graph]` back-to-back in a single overlapped step.
  - **DeepSeek-V3/R1 MTP (`#3582`)**: Achieved **1.76x BS=1 decode speedup** (`38.19 -> 77 tok/s`), mean accept length `~1.9` (2 draft steps) and `2.5–3.0` (4 draft steps).
  - **Critical Seam Fix (`#32219` `d9cf7b0a8b` & `#56601` `886c17fe24`)**: Originally, `needs_cpu_seq_lens=True` between `[Verify Graph]` and `[Extend Graph]` forced `fwd_prepare_d2h_stream.synchronize()`, burning **~0.5 ms per step** on D2H sync and stalling host run-ahead. Moving `seq_lens` increments, KV slot remapping, FlashMLA block-table updates (`init_forward_metadata_in_graph`, `#56601`), and Mamba/GDN state-index fixups into **in-graph Triton hooks** restored full asynchronous GPU execution.

#### Parallel Block Drafting: DFlash, DFlash2 & DSpark
- **DFlash (`vllm` PR `#36847` `494636b29d`; `sglang` PR `#23000` `588d1f7bc9`)**:
  - Instead of running $k$ sequential autoregressive draft forward passes, DFlash appends $k$ placeholder mask tokens and drafts the entire block in **one parallel bidirectional pass** conditioned on concatenated multi-layer target hidden states.
  - On NVIDIA B200 (`Qwen3-8B`, Spec-V2 `#23000`, mean accept length **6.48**): BS=1 jumped **845.98 -> 1,161.88 tok/s (+37.3%)**; Concurrency=32 jumped **11,405.85 -> 15,326.81 tok/s (+34.4%)**.
- **DFlash2 (`vllm` PR `#52816` `b389ac2946`; `executorch` PR `#25336` `549a38451e` MLX & PR `#25843` `7452b18a36` CUDA)**:
  - Solves parallel drafting's conditional independence problem ("mode mixing" across simultaneous draft positions) *without* adding sequential passes:
    1. **Grouped Dynamic Depthwise Local Convolution** inside each draft layer lets adjacent draft positions exchange local features in parallel.
    2. **Low-Rank Bilinear Candidate Selector**: After FlashInfer radix top-$k$ shortlists candidate tokens per position, a single Triton program walks the chain in registers scoring pairwise transitions:
       $$\text{score}(p \to c) = \langle A[p] \odot \text{proj}(h), B[c] \rangle + \text{unary}[c]$$
       selecting a coherent multi-token path before target verification.
- **Hybrid Linear-Attention Speculative State Management**:
  - **Tree Parent-Pointer Delta Rule (`sglang` PR `#11133`, `3451fc3280`)**: For MTP `topk > 1` tree verification on Gated DeltaNet / linear attention, computes $\mathbf{S}_{[\text{curr}]} = \mathbf{S}_{[\text{parent}]} + \mathbf{V}_{[\text{curr}]}\mathbf{K}_{[\text{curr}]}^\top$ via parent indices (+6% e2e speedup).
  - **Fused Speculative GDN State Rewind (`vllm` PR `#51674` `1be3628367`, PR `#52539` `cdb8545a91`)**: `fused_gdn_decode_post_conv_mtp` fuses SiLU, softplus/sigmoid decay gating, recurrence across up to 8 speculative tokens, **automatic state rewind** to `num_accepted_tokens`, in-place BF16/FP32 state writeback, and gated RMSNorm into **1 CUDA kernel**.

#### Confidence-Scheduled Adaptive Speculative Verification (`vllm` PR `#47808` `7f7a32cfec`, PR `#52228` `3bb0a03f35`)
- **Problem**: Fixed-$k$ speculative decoding turns **strongly negative** at high batch sizes because failed draft tokens push verification into compute-bound TensorCore tiles. On B300 at $c=256$, fixed 7-token speculation drops **33% below non-speculative baseline**.
- **Mechanism**:
  1. At engine startup, profile verification CUDA-graph latency $T(\text{total\_tokens})$ across token-grid sizes.
  2. Each step, a Triton kernel computes per-position survival probabilities $P_m = \prod_{i=1}^m c_i$ (from a lightweight confidence head `#47808` or draft top-1 probability `#52228`) and chooses per-request draft depth $m^*$ maximizing **expected accepted tokens per millisecond**: $\max_m \frac{1 + \sum_{i=1}^m P_i}{T_{\text{draft}} + T_{\text{verify}}(B + \sum m)}$.
  3. To avoid a GPU->CPU sync before launching the next CUDA graph, the CPU predicts the batch token budget using a **double-buffered EMA ($\alpha = 0.8$)** of previous steps' survival rates and dispatches into variable-length token-grid CUDA graphs.
- **Result**: Eliminates the -33% collapse at $c=256$ while staying within $\pm 3\%$ of fixed-$k$ at $c \le 64$.

---

### 1.3 Zero-Overhead Grammar & Structured Output Bitmasks (`XGrammar` & `llguidance`)

- **Core Architecture (`sglang` `#1752` `b77a02cdfd`, `#3298` `7551498a69`, `#25676` `79c844527c`; `vllm` `#10785` `9323a3153b`, `#17085` `f8acd01ff7`)**:
  - Pushdown-automaton / context-free grammar compilers pre-Partition vocabulary tokens into context-independent adaptive token bitmasks (`int32` words packing 32 vocab logits per word) + small context-dependent dynamic subsets, plus `structural_tag` triggers that activate grammar constraints *only* upon emitting `<tool_call>` or closing `</think>`.
- **Parallel C++ Threadpool Bitmask Fill (`vllm` PR `#21862`, `7e6544c797`)**:
  - At high concurrency (`BS > 128` constrained requests), sequential `fill_bitmask` calls became CPU-bound. Dispatching `fill_bitmask` across a GIL-releasing C++ threadpool + caching `matcher.is_terminated()` delivered **1.5x–1.8x end-to-end throughput** on `Qwen3-1.7B` JSON generation.
- **Zero-Copy UVA Grammar Bitmasks (`vllm` PR `#71717`, `49042f1d19`)**:
  - **Key Insight**: Every `int32` word of the vocabulary bitmask (`vocab_size / 32` words, e.g., 16 KB for 128K vocab) is read **exactly once** by a single GPU thread during logit masking!
  - Previously, staging into pinned host memory + launching an async H2D copy on a side stream + recording/waiting on 2 cross-stream CUDA events burned **80–300 µs of host launch overhead** every decode step.
  - Replacing the GPU tensor + side stream with `UvaBufferPool` (host pinned Unified Virtual Addressing memory read directly by the GPU masking kernel over PCIe / NVLink-C2C) added only 10–50 µs of overlapped PCIe read latency while **eliminating 80–300 µs of CPU overhead and 100% of GPU bitmask VRAM**.
- **Critical Structured-Output Pitfalls**:
  1. **Stale Bitmask Leakage (`sglang` `#23653`, `8a9f2aa116`)**: Reusing a pre-allocated bitmask buffer across steps with mixed constrained/unconstrained requests leaks `-inf` masks onto unconstrained rows unless unconstrained rows are explicitly cleared (`0xFFFFFFFF`) or skipped via index indirection.
  2. **Speculative Rejection Sticky Error State (`sglang` `#49655`, `10163c2811`)**: Feeding unverified speculative draft tokens directly into `consume_token()` mutates parser state irreversibly on invalid tokens; must validate prefix length first (`validate_tokens`) or snapshot/rollback parser stack to `accepted_len`.
  3. **Grammar Cache OOM (`vllm` `#16283`, `cb84e45ac7`)**: Unique dynamic JSON schemas per request cause unbounded compiled-FSM memory growth; enforce an explicit byte-sized LRU eviction cap (e.g., 512 MB).

---

## Pillar 2: RadixAttention, Prefix-Tree KV Management & Disaggregated / Hybrid Memory

### 2.1 Hierarchical RadixCache (`HiRadixCache`: L1 VRAM -> L2 NUMA Pinned DRAM -> L3 NVMe/RDMA)

- **Three-Tier Architecture (`sglang` PR `#2693` `6c7a152c5a`, PR `#7211` `d904959233`, PR `#10127` `948b01a04c`, PR `#18113` `36dc973cbf`, PR `#13453` `b51f9bbee7`)**:
  - Extends RadixAttention's compressed prefix tree across **L1 GPU Paged KV**, **L2 Pinned Host DRAM** (write-through / write-back LRU), and **L3 External/NVMe Storage** (`Mooncake`, `HF3FS`, `NIXL`, local NVMe files), cutting 4K-prefix TTFT by **~50%** (`#7211`).
  - **Zero-Thread CUDA-Event DMA Engine (`#10127` & `#18113`)**: Replaced OS background copy threads and Python `.select()/.slice()/.item()` loops with `sgl-kernel/csrc/kvcacheio/transfer.cu` (`transfer_kv_page_first_direct_impl`) and TVM-FFI JIT-unrolled copy kernels (`#13453`) synchronized purely via `cudaEvent`s. Host DMA submission completes faster than PCIe transfer time, completely hiding L2->L1 KV prefetch underneath active forward layers.
  - **Topology-Aware NUMA Binding (`sglang` PR `#11028`, `72e2f70ef7`)**: `--hicache-numa-detect` inspects GPU PCIe bus <-> CPU socket affinity and binds each TP worker + its pinned host KV pool to the local NUMA node, preventing cross-socket UPI/QPI congestion and p99 TTFT spikes.
- **Workload-Specialized KV Caching Policies**:
  - **Skip Decode-Phase KV Offload for Reasoning Models (`vllm` PR `#43797`, `d63108fb18`)**: Chain-of-thought models (`DeepSeek-R1`, `Qwen3`, `GPT-OSS`) strip `<think>...</think>` blocks from subsequent multi-turn prompts. Every token generated during decode (and any assistant response after `<think>`) changes absolute RoPE position on turn $T+1$ and **will have 0% prefix-cache hit rate**! Skipping decode-phase block offloading saves 50–80% of PCIe write bandwidth and stops dead `<think>` traces from evicting high-value system/user prefill prefixes.
  - **Session-Pinned Append Fast-Path (`sglang` PR `#19171`, `c6cb0c9649`)**: `SessionAwareCache` pins KV blocks to active multi-turn session IDs, bypassing RadixTree traversal/splitting overhead on turns $2 \dots K$.
  - **Co-Restoring Speculative Sidecar Caches (`sglang` PR `#30393`, `8e11feb68e`)**: Restoring only target-model KV from L2/L3 leaves EAGLE/MTP/DSA draft caches cold, collapsing speculative acceptance rate on the first turns after a cache hit; packing and restoring draft KV/indexer sidecars alongside target KV preserves full speculative speedup immediately.
  - **HiSparse Decode Offloading (`sglang` PR `#20343`, `13f4f010d8`)**: For sparse-attention models (`DeepSeek-V3.2` NSA, `GLM-5`), offloads cold non-selected KV pages to host DRAM during decode while keeping the lightweight indexer in VRAM.

---

### 2.2 Cache-Aware Routing & Disaggregated Prefill/Decode (P/D & E/P/D)

- **Approximate Radix Tree Router (`sglang` PR `#1790` `3839be2913`, PR `#1934` `f9633fa9b9`, PR `#14108` `5938c3b06a`)**:
  - Reimplemented the router in **Rust (`sgl-router`, 2x throughput over Python `#1790`)** maintaining an **in-router Approximate Radix Tree (`#1934`)** inferred purely from tokenized ingress requests and worker completion events—zero RPC polling of worker KV trees—with CRDT gRPC mesh gossip (`#14108`) across HA router replicas. Balances `(prefix_match_ratio * cache_weight) - (queue_load * load_weight)`.
- **Layer-Wise RDMA P/D & E/P/D Disaggregation (`sglang` `#4654`, `#4880` `4c31ae9f6d`, `#12263` `9acb21ae27`, `#19746` `5b7ce417d0`; `vllm` `#15960` `3408e47159`, `#17751`)**:
  - Prefill workers stream each layer's newly computed KV pages via zero-copy RDMA (`Mooncake` / `NIXL`) *as soon as that layer finishes*, overlapping network transfer with subsequent prefill layers.
  - **Decode-Side RadixCache (`sglang` `#19746`, `5b7ce417d0`)**: Decode workers maintain their own local RadixCache; during P/D handshake, decode tells prefill which prefix blocks it already holds in VRAM so RDMA transfers **only the uncached delta suffix**!
  - **EPD Disaggregation (`sglang` `#12263`, `9acb21ae27`)**: Splits multimodal serving into independent **Vision Encoder (E)**, **Prefill (P)**, and **Decode (D)** pools so bursty image/video ViT compute never perturbs LLM decode TPOT.

---

### 2.3 Hybrid KV Memory Managers (PagedAttention + SWA + Mamba/GDN Linear State) & CUDA Virtual Memory

- **Extensible KV Cache via `cuMemAddressReserve` / `cuMemMap` (`vllm` PR `#56492`, `860da3dafd`)**:
  - **Classic Chicken-and-Egg Problem**: CUDA Graph capture requires fixed KV cache base pointers *before* capture, forcing runtimes to guess graph workspace overhead upfront and strand gigabytes of unused VRAM.
  - **VMM Solution**: Reserve a large virtual address range via `cuMemAddressReserve` upfront (zero physical VRAM cost), bind KV tensors to that virtual base pointer, capture all CUDA graphs, measure exact remaining free physical VRAM, and map physical `cuMemCreate` pages into the virtual range via `cuMemMap`—zero fragmentation, zero estimation waste, and runtime-growable/shrinkable KV capacity!
- **Unified Physical Byte Arena Without Fragmentation**:
  - **vLLM Hybrid Memory Allocator (`vllm/v1/core/kv_cache_coordinator.py`, PR `#37853` `7cc302dd87`, PR `#41445` `2fa1f8ec00`)**: Abstracts heterogeneous caches (`FullAttentionManager`, `SlidingWindowManager`, `MambaManager`) over `CanonicalKVCaches` raw `int8` byte-page tensors backed by a **single `BlockPool`** where `page_bytes = LCM(group_page_bytes)`.
  - **SGLang Unified Memory Arena (`python/sglang/srt/mem_cache/README.md`, `--enable-unified-memory`, PR `#14792` `e61dabf5e4`)**: `ChainAllocator` + `KVStorage` carves full-attention pages, SWA ring pages, and Mamba/GDN recurrent state slots from one arena under **two deterministic invariants**:
    1. *Logical free is immediate; physical reuse waits on an in-flight forward ledger.*
    2. *Allocator decisions inspect only logical counters—never `cudaEventQuery`—guaranteeing bit-identical allocations across TP/PP ranks with zero cross-rank sync!*
  - **Branching Copy-on-Write for Mamba RadixCache (`sglang` `#14792` `e61dabf5e4`, `#24954` `862d39e06c`)**: Unlike attention KV (append-only per token), Mamba/GDN recurrent state overwrites in-place. SGLang snapshots recurrent states at RadixTree branch points (`extra_buffer` ping-pong slots) and donates finished request slots directly into the tree (`#24954`) to avoid copy-stream races.
- **GDN State Layout Transpose (`[N, HV, K, V]` -> `[N, HV, V, K]`) & Packed Decode (`sglang` PR `#20283` `649d6f2bc8`, PR `#20627` `9c87e137ee`)**:
  - In Qwen3.5 / KimiLinear / MiniMax Gated DeltaNet, $K = 128\text{ or }256$ while per-thread/tile $V = 8$. Storing `[N, HV, K, V]` made inner-dimension memory transactions only 8 elements wide; transposing to **`[N, HV, V, K]`** made $K=256$ contiguous (**16x–32x wider coalesced vector loads**). PR `#20627` then fused 6 separate split/contiguous/gating ops into a single zero-copy `fused_recurrent_gated_delta_rule_packed_decode` kernel.
- **LETHAL HYBRID PITFALL — Stale Mamba FP32 Bits Causing Attention NaNs (`vllm` PR `#35219`, `4ff8c3c8f9`)**:
  - When a unified block pool recycles a physical block from Mamba (`fp32` state) to Attention (`fp8` / `fp16` KV), arbitrary valid `fp32` bit patterns reinterpret in `fp8_e4m3` / `fp16` as **`NaN` or `Inf`**. Because FlashAttention/FlashInfer mask padded block slots by multiplying attention scores/values by `0.0`—and IEEE-754 **`0.0 * NaN = NaN`**—unwritten tail slots in newly allocated attention blocks poison the entire sequence output! **Mandatory Fix**: Pre-zero newly allocated attention blocks (via a single precomputed-byte-pointer Triton kernel `_zero_kv_blocks_kernel`) whenever sharing physical memory with recurrent/stateful layers.

---

## Pillar 3: FlashInfer Kernel Innovations (`flashinfer-ai/flashinfer`)

### 3.1 Cascade Attention, POD-Attention & Radix Top-K Sampling

1. **Multi-Level Cascade Attention (`flashinfer/cascade.py`, `MultiLevelCascadeAttentionWrapper`, `merge_states`)**:
   - Exploits exact associativity of online softmax rescaling: given partial attention outputs $(O_a, \text{LSE}_a)$ over shared prefix KV and $(O_b, \text{LSE}_b)$ over unique suffix KV (where $\text{LSE} = \log \sum \exp(s_i)$ in base-2):
     $$m = \max(\text{LSE}_a, \text{LSE}_b), \quad O_{\text{merged}} = \frac{2^{\text{LSE}_a - m} O_a + 2^{\text{LSE}_b - m} O_b}{2^{\text{LSE}_a - m} + 2^{\text{LSE}_b - m}}, \quad \text{LSE}_{\text{merged}} = m + \log_2(2^{\text{LSE}_a - m} + 2^{\text{LSE}_b - m})$$
   - Shared system/RAG/few-shot prefixes execute as **compute-dense multi-query batched GEMMs** reading shared KV once into SMEM/L2, while unique per-request suffixes execute decode tiles, merged across arbitrary tree depths in a single pass.
2. **POD-Attention (`flashinfer/pod.py`, PR `#858` `39dc66d8d7`, PR `#2079` `636a3abbb9`, arXiv:2410.18038)**:
   - Standard chunked prefill runs prefill attention (TensorCore-bound, low HBM BW utilization) and decode attention (HBM-BW-bound, low TensorCore utilization) in sequential kernels or naive concurrent streams (where scheduler wave quantization starves one kernel).
   - POD-Attention fuses both into **one persistent SM-scheduled kernel** with virtualized `blockIdx`, co-assigning compute-heavy prefill tiles and memory-heavy decode tiles onto SMs simultaneously to saturate *both* TensorCores and HBM bandwidth in the same cycle.
3. **Skip-Softmax Attention Sparsity & `top_k_first` Radix Sampling**:
   - **Blackwell Skip-Softmax (`PR #2477`, `09b38254d9`)**: Dynamically skips loading $V$-tiles and executing $P \times V$ MMA whenever a tile's online max score falls below `exp(m_tile - m_running) < threshold` (BLASST).
   - **`top_k_first` Radix Top-K Sampling (`PR #3461` `49cb250fa0`, `PR #4442` `286eee4e29`)**: For $k \ll V$ (`vocab_size = 128K–256K`), computing full-vocab softmax + rejection sampling reads/writes $V$ floats multiple times. Running radix-select top-$k$ (`top_k_cub` supporting device-side variable per-row $k$ inside CUDA graphs, `#4442`) *before* computing softmax over just the $k$ survivors delivers **2x–4x faster sampling**.

---

### 3.2 JIT Specialization, CuTe-DSL Modularity & Apache TVM-FFI

- **Zero-Overhead Bindings via Apache TVM-FFI (`PR #1641`, `86d3e1360d`)**:
  - Replaced PyBind11 + `libtorch` C++ ABI coupling with **Apache TVM-FFI** (`DLPack` C ABI). Result: single wheel works across PyTorch versions, dramatic reduction in host call dispatch latency (~1–2 µs vs ~6–10 µs), and faster JIT C++ compilation because headers no longer pull in 100K+ lines of `torch/extension.h` (adopted by SGLang in `#13453`).
- **CuTe-DSL AOT/JIT Object Persistence (`PR #3874` `07d9b92d0d`, `PR #2805` `00ac5053db`)**:
  - Refactored 9,700 lines of monolithic CUDA templates into composable warp-specialized **CuTe-DSL** roles (`Loader`, `MMA`, `Softmax`, `Correction`, `Epilogue`, `#2805`).
  - `JitSpecCuteDsl` (`#3874`) compiles Python CuTe-DSL kernels via `cute.compile(..., export_to_c())` into persistent `.o` object files on disk, reloading them across processes via `JITLink` in **3–30 ms** instead of 2–10 s Python JIT warmups.

---

### 3.3 MLA Matrix-Absorption Decode Kernels (`DeepSeek-V2/V3/R1/V4`)

- **Decode-Only Weight Absorption (`PR #551`, `5d454edc21`)**:
  - Uncompressed MLA expands latent $c_t^{KV} \in \mathbb{R}^{512}$ into 128 KV heads (`128 * 128 = 16,384` elements/token), blowing up decode memory traffic by **28.4x**.
  - Offline (or once at load), absorb $W_{UK}$ into $W_{UQ}$ and $W_{UV}$ into $W_O$:
    $$W_{UQ\_UK} = \text{einsum}(\text{'qnd,lnd->qnl'}, W_{UQ}, W_{UK}), \qquad W_{UV\_O} = \text{einsum}(\text{'lnd,hnd->nlh'}, W_{UV}, W_O)$$
  - Transforms 128-head MHA decode into **128-query-head MQA over 1 shared latent KV head** (`head_dim_qk = 512 + 64 = 576`, `head_dim_vo = 512`). *(Never apply to long prefill where materializing uncompressed KV amortizes across sequence length and avoids $576$-dim QK FLOP inflation.)*
- **Hardware-Matched Warp & Cluster Specialization**:
  - **SM80/Ampere Asymmetric Warp Split (`PR #844`, `88e3dee17c`)**: Accumulating `head_dim_vo = 512` in FP32 exceeds the 255-register/thread ceiling under standard 4-warp layouts. Allocating **18 warps asymmetrically** (`4 load + 4 QK-MMA + 2 softmax + 8 PV-MMA`) keeps every thread $\le 255$ registers while utilizing nearly 100% of the 64K SM register file.
  - **SM90/Hopper 2-CTA Cluster & Ping-Pong Warpgroups (`PR #804` `106e6fc24a`, `PR #952` `60d37b741f`)**: Splits 128 query heads across a 2-CTA cluster (64 heads/SM, sharing compressed KV via DSMEM) with 2 ping-pong warpgroups overlapping TMA KV loads with `wgmma`, achieving **2,821 GB/s HBM bandwidth (84% of H100 peak) and 358.5 TFLOPs**.

---

### 3.4 Blackwell (SM100 / SM103 / SM120) FP8/NVFP4 Kernels, PDL, Green Contexts & Sublayer Megakernels

- **Blackwell Block-Scaled Quantization & Fused Pre-Op Kernels**:
  - **CuTe-DSL `rmsnorm_fp4quant` & `add_rmsnorm_fp4quant` (`PR #2233`, `07d8568688`)**: Single-pass residual add + RMSNorm + block-scaled FP4 quantization supporting both **NVFP4** (`block_size=16`, FP8 `E4M3` scale) and **MXFP4** (`block_size=32`, `UE8M0` power-of-two scale) -> **1.74x speedup** on B200 (`4.4 µs` vs `7.6 µs`, ~900 GB/s).
  - **Dual-Variant `nvfp4_quantize` (`PR #2838`, `d426b1831e`)**: Auto-dispatches vectorized `ld.global.v4.u32` for $M \times K < 2^{25}$ (low launch latency) and warp-specialized 1-producer + 8-consumer **3D TMA `SWIZZLE_128B`** for $\ge 2^{25}$, reaching **6.7 TB/s (84% of B200 peak HBM BW)**.
  - **Fused RoPE + FP8 Quantization (`PR #1924`, `8a88b0e31a`)**: Eliminates intermediate global-memory write/read between rotary embeddings and KV/Q FP8 quantization across MLA/GQA/MHA -> **up to 5.7x speedup** on GB300 (`0.031 ms` vs `0.178 ms`).
  - **Zero-Pass Padding in `mxfp8_quantize` (`PR #9429`, `e19164cba5`)**: Fuses out-of-bounds zero-padding into the quantization kernel to eliminate 2 extra HBM passes (`memset` + `copy`) on unaligned hidden dims.
  - **Hopper Native-Free `MXFP4xFP8` via Exponent Folding (`PR #3738`, `5823159c3b`)**: Runs MXFP4 weights on SM90 Hopper without hardware FP4 TensorCores by folding the `UE8M0` weight block scale into a bounded exponent bit-shift during fast register conversion to FP8 before `wgmma`.
- **Programmatic Dependent Launch (PDL) & Its Silent NaN Pitfall**:
  - **Mechanism (`PR #1086` `4d92f00883`, `PR #1102` `976cfb4514`, `PR #1117` `2f01a9a35d`)**: Producer kernel executes `cudaTriggerProgrammaticLaunchCompletion()` (`griddepcontrol.launch_dependents`) as soon as its last output math completes (before L2 flush/CTA teardown), allowing the consumer kernel's preamble, descriptor setup, and independent loads (e.g., RoPE/cos-sin tables) to overlap on vacant SMs before hitting `cudaGridDependencySynchronize()` (`griddepcontrol.wait`).
  - **LETHAL PDL PITFALL (`PR #2716` `4c4013be05` & `PR #2780` `8e1642a4ca`)**: Enabling `cudaLaunchAttributeProgrammaticStreamSerialization` on the host **without** passing `-DCUTLASS_ENABLE_GDC_FOR_SM100=1` to `nvcc` compiles CUTLASS's `wait_on_dependent_grids()` into a **silent no-op**! Consumer GEMMs launch concurrently and read unwritten tiles from the producer GEMM, causing non-deterministic NaNs that *disappear* under `CUDA_LAUNCH_BLOCKING=1` or `compute-sanitizer`! Always verify PTX contains `griddepcontrol.wait` when enabling host PDL attributes.
- **CUDA Green Contexts (`flashinfer/green_ctx.py`, PR `#1163` `27060628c3`)**:
  - Uses CUDA Driver API `cuDevSmResourceSplitByCount` + `cuGreenCtxCreate` (aligned to 8-SM clusters on SM90+) to bind separate CUDA streams to **disjoint hardware SM partitions**, guaranteeing deterministic co-execution (e.g., 16 SMs dedicated to RDMA/NVSHMEM communication while 116 SMs run GEMM without CTA preemption deadlock).
- **Whole-Sublayer Persistent Megakernels (`flashinfer/qwen_3_5_gdn_block.py`, `qwen_3_5_block.py`, `qwen_3_8_block.py`)**:
  - **`qwen_3_5_gdn_block` ("frost" SM100 CuTe-DSL)**: Fuses the *entire* Gated DeltaNet sublayer—`in_proj_ba` GEMM -> causal depthwise conv1d + SiLU -> recurrent gated delta rule over paged SSM state pool -> gated RMSNorm -> static FP8 output quantization—into **1 persistent kernel launch** for both decode and MTP verification.
  - **`qwen_3_8_block` (SM107 CuTe-DSL)**: Fuses the *entire* sparse-attention sublayer—`QKV + gate + indexer` projection -> QK-RMSNorm + partial RoPE -> paged KV write-through -> in-block raw-key ring + paged compressed-key top-$k$ block selector -> block-sparse GQA -> sigmoid gate -> output projection—into **1 kernel call**, eliminating 9+ intermediate HBM round-trips and kernel launch gaps!

---

## Pillar 4: MoE & Communication-Compute Overlap (`sglang`, `vllm`, `flashinfer`)

### 4.1 Two-Batch Overlap (TBO / DBO) vs. Single-Batch Overlap (SBO)

- **Two-Batch / Dual-Batch Overlap (`sglang` `#4068` `0d47788025`, `#7225` `41650b0d70`; `vllm` `#23693` `567939953b`)**:
  - Splits an incoming batch into two ping-pong microbatches ($A, B$) across two CPU worker threads / green-context streams (`UBatchContext`). While microbatch $A$ executes DeepEP RDMA `All-to-All` dispatch/combine on communication SMs/RDMA engines, microbatch $B$ executes Attention or Expert Grouped GEMM on TensorCores—fully captured inside multi-stream CUDA graphs (`#23693`, `#7225`).
- **Why TBO Fails at Low-Latency Decode & How Single-Batch Overlap (SBO) Solves It (`sglang` PR `#9660`, `20aad5b5ab`)**:
  - **Root Cause**: Hopper `wgmma` requires `block_m = 64` per expert tile. Splitting small latency-sensitive decode batches in half starves `block_m`, wasting TensorCore FLOPs on zero-padding, while doubling batch size breaches TPOT SLAs.
  - **SBO Architecture**: Overlaps communication and compute *within a single batch*:
    1. Overlaps **Shared Expert MLP** compute (+ routing/gate prep) with **`Dispatch Recv`** RDMA completion.
    2. Overlaps **Routed `Down GEMM`** with **`Combine Send`** via **fine-grained per-`block_m` tile atomic signaling**: as soon as DeepGEMM finishes writing one `64`-row `block_m` tile of `Down GEMM`, it atomically increments a tile-ready flag in GPU memory, and DeepEP's `Combine` warp immediately RDMA-sends those rows without waiting for the GEMM kernel to finish!

### 4.2 DeepEP & Persistent Cooperative MegaMoE Kernels

- **DeepEP Dual-Mode Switching (`sglang` `#4232` `f44db16c8e`, `#4767` `23c764b18a`; `vllm` `#41183` `e2f993dc41`)**:
  - `--deepep-mode auto` dynamically dispatches:
    - **Normal high-throughput intranode NVLink + internode RDMA forwarders** during prefill/chunked-prefill.
    - **Pure-RDMA NVSHMEM IBGDA `low_latency` mode** (CUDA-graph capturable via hook-based background recv) during decode.
- **Persistent MegaMoE (`flashinfer` `#3066` `eb52e19ec8`, `#6346` `399b6c1d31`, `#7961` `74c8d6bd09`, `#8806` `82866b5b00`, `#9389` `d6dc1bec61`, `#10075` `1c4f529440`; `vllm` `#62603` `94febce756`)**:
  - Collapses `Router TopK -> Dispatch -> Permute/Quant -> GateUp Grouped GEMM -> SwiGLU -> Quant -> Down Grouped GEMM -> Combine Scatter-Add` into **one persistent cooperative megakernel**:
    - **GPU-Initiated Communication (`#6346` `sm120_mxfp4_mxfp8_bf16_cake`)**: Issues intra-node **LSA peer loads/stores** and inter-node **NCCL Device API GIN RDMA puts + signals** directly from inside the persistent MoE kernel—zero host involvement, zero separate dispatch/combine launches!
    - **Single-Instruction NVSwitch Barrier (`#9389`, `d6dc1bec61`)**: Replaces $O(R)$ peer-to-peer atomic release/acquire barrier loops with a single NVLink SHARP **`multimem.red` NVLS hardware barrier** across EP ranks.
    - **Non-Power-of-Two N72 / N80 Token Tiles (`#7961`, `74c8d6bd09`)**: In decode EP, when an expert receives 65–80 routed tokens, standard `N=64` tiling must execute **two waves**—streaming the entire multi-megabyte expert weight matrix from HBM **twice**! Adding `N=72` and `N=80` MMA tile specializations finishes in a single weight-streaming wave.
    - **Measured Impact**: **-24.2% B200 EP16 MoE latency** (`608.7 µs -> 461.4 µs`, `#10075`); in end-to-end vLLM 8xH200 serving (`#62603`), **+11% to +18% decode throughput**, **+23% prefill throughput**, **-14% to -54% TTFT p50**, and **up to -48% single-layer MoE latency**.

### 4.3 Expert Parallelism Load Balancing (`EPLB`: `vllm` `#18343` `e9fd658a73`, `#28369` `798c7bebca`)
- Tracks sliding-window per-expert token counts on GPU, replicates hot experts into `--num-redundant-experts` slots, and periodically reshuffles expert weights in-place.
- **Rebalance Pause Optimization (`#28369`, `798c7bebca`)**: Rewriting `balance_packing` from scalar PyTorch tensor ops to vectorized **NumPy** cut CPU solver latency **8x (`80 ms -> 10 ms`)**, and hoisting D2H expert-stat copies outside the 61-layer loop saved `1.5 ms/layer`, slashing periodic rebalance stalls from **420 ms -> 260 ms**.

---

## Pillar 5: ExecuTorch Portable Edge Runtime (`pytorch/executorch`)

### 5.1 Ahead-of-Time (AOT) Static Memory Planning & Zero-Copy Graph Erasure

1. **Greedy-by-Size Liveness Arena Packing (`exir/memory_planning.py`, `pick_shared_obj`)**:
   - At export time (`.pte` compilation), every activation and scratch tensor (`TensorSpec`, including delegate scratch buffers via `delegate_scratch_specs`) is assigned a topological instruction lifetime interval $[t_{\text{first}}, t_{\text{last}}]$ across `mem_id` hierarchy levels (e.g., `mem_id=1` fast SRAM/DTCM vs `mem_id=0` DRAM).
   - **Algorithm (`greedy` / `SharedObject` buckets)**:
     - Sorts all `TensorSpec`s in **descending order of byte size** (`allocated_memory`, padded to hardware alignment, e.g., 16B or 64B).
     - Places each tensor into an existing `SharedObject` bucket at `offset = 0` if lifetimes are disjoint, or at `max_overlapping_offset` if `max_offset + size <= bucket.size` (with inductive non-overlap proof verified by `Verifier`), allocating a new bucket only when no existing bucket fits.
     - Extends `storage_base` lifetimes transitively across views and `storage_base_offset` slices (`PR #21840`, `51fa9416ce`).
2. **Post-Planning Zero-Copy View/Concat Erasure (`PR #22651`, `338ac76122`)**:
   - `_cat_nop`, `_slice_copy_nop`, and `_select_copy_nop` act purely as *compile-time placement constraints* forcing memory planning to place `cat` inputs at contiguous offsets inside the output buffer (or `slice`/`select` outputs inside their input buffer). Once memory planning succeeds, `#22651` **erases those instructions completely** from the emitted execution chain so zero dispatch overhead remains at runtime!
3. **Eliminating View Chains Blocking Kernel Fusion (`PR #25695`, `2bc12d17ef`)**:
   - Discovered on Gemma-4 31B (`Q4_K_M`): `ggml-cuda` fuses `RMS_NORM -> MUL -> ROPE` into one kernel *only* when no permute/reshape view nodes sit between `MUL` and `ROPE`. Eliding identity-order view chains collapsed **120 `rms_norm` + 120 `rope_neox` launches per token into 120 fused `rms_norm_mul_rope` kernels**, saving `0.19 ms`/token.
4. **Weight Separation & Multi-Graph Sharing (`.pte` + `.ptd`, `PR #24563` `b550f79222`, `PR #23351` `bb8af93043`, `PR #25413` `66534dba39`)**:
   - Multi-method/multi-graph `.pte` files (`prefill` + `decode` + `vision_encoder` + `dflash_draft`) share one external `.ptd` flat-tensor weight archive mapped via page-aligned `MmapDataLoader` (`O_CLOEXEC` + full-page `mlock` bounds fixed in `#25413`).

---

### 5.2 SpinQuant, QAT+LoRA & 4-Bit Edge Delegates (KleidiAI / XNNPACK, Metal/MLX, Vulkan, Qualcomm QNN)

1. **SpinQuant & QAT+LoRA `8da4w` Recipe (`examples/models/llama/README.md`, `extension/llm/custom_ops/spinquant/fast_hadamard_transform.cpp`)**:
   - **Mixed-Precision Recipe**: Transformer linear weights -> **4-bit symmetric groupwise (`group_size=32`)** with **8-bit per-token dynamic activation quantization (`8da4w`)**; `lm_head` -> `8da8w` per-channel; token embeddings -> `8w` per-channel (or `4w` group-32 on 128K-vocab 8B models).
   - **SpinQuant Rotation**: Offline learned orthogonal Cayley rotations $R_1, R_2$ fused into adjacent linear weights at zero runtime cost (optimized in ~100 iterations on 1xA100 without weight finetuning), plus online **Fast Hadamard Transform (`R3` / `R4`)** in `fast_hadamard_transform.cpp` (`dd34e8da`).
   - **Integer FHT Numerical Insight (`fast_hadamard_transform.cpp`)**: Accumulates $\log_2 N$ butterfly stages in `int32_t` and normalizes by $1/\sqrt{N}$ via exact shift `>> (log2_N / 2)` for even $\log_2 N$ and rational `(x * 408 / 577) >> (log2_N / 2)` for odd $\log_2 N$ (`408/577 ≈ 1/√2` within `1.06e-6`). Folding $1/\sqrt{2}$ into quantization scale was explicitly rejected because it inflates activation magnitudes and causes compounded clipping across 30+ layers!
   - **OnePlus 12 (Snapdragon 8 Gen 3 ARM CPU, XNNPACK + KleidiAI `i8mm`/`dotprod`) Verified Benchmarks**:
     - **Llama 3.2 1B**: BF16 `19.2 tok/s` decode / `60.3 tok/s` prefill / `1.0s` TTFT / `3,185 MiB` RSS -> **SpinQuant `50.2 tok/s` decode (2.6x) / `260.5 tok/s` prefill (4.3x) / `0.3s` TTFT (-76.9%) / `1,921 MiB` RSS (-39.7%)** (QAT+LoRA: `45.8 tok/s` decode, `252.0 tok/s` prefill).
     - **Llama 3.2 3B**: BF16 `7.6 tok/s` decode / `21.2 tok/s` prefill / `3.0s` TTFT / `7,419 MiB` RSS -> **SpinQuant `19.7 tok/s` decode (2.6x) / `89.7 tok/s` prefill (4.2x) / `0.7s` TTFT (-76.4%) / `3,726 MiB` RSS (-49.8%)**.
2. **Apple Silicon MLX / Metal Delegate Innovations**:
   - **TurboQuant TQ4 4-Bit Codebook KV Cache (`PR #19866`, `5395f2084e`)**: Compresses full-attention KV cache (leaving SWA layers in BF16) into a **4-bit vector codebook + per-vector FP16/BF16 L2 norms** via 3 custom Metal kernels (`mlx::tq4_compress` nibble-pack, `mlx::tq_norm` `simd_sum` L2 norm, `mlx::tq_dequant` centroid gather + norm scale), scaling Gemma-4 31B to **64K context** on a 64 GB MacBook Pro with `<3%` prefill/2K-decode overhead (`17.4 -> 16.9 tok/s` at 2K).
   - **Short-Row INT4 Affine Matmul Scaling (`PR #26183`, `220c6427`)**: On Apple GPUs without NAX, routing $M \in [1, 15]$ rows (decode + speculative verify!) through affine `QuantizedMatmulNode` by pre-dividing INT8 activation codes by a per-projection power-of-two $C$ in FP16 and rescaling by $C \cdot s$ in FP32 boosted `Muse-Glimmer-30B` decode on M2 Ultra by **+26.3% to +31.6%** (`17.97 -> 23.64 tok/s`).
   - **Apple SME2 + KleidiAI Shared XCFramework (`PR #22996`, `c5d07e498f`)**: Enables ARMv9 **SME2 matrix-tile instructions** on M4/A18 Apple Silicon CPUs across XNNPACK, TorchAO, and ExecuTorch optimized CPU kernels.
3. **Vulkan (`ET-VK`) & Qualcomm QNN Delegates**:
   - **Cross-Vendor Vulkan `KHR_cooperative_matrix` `4w` / `8da4w` Kernels (`PR #24000`, `6840285327`)**: Dispatches SPIR-V cooperative-matrix (`TensorCore`/`XMX`) `q4gsw` and `dq8ca_q4gsw` GEMMs by capability tuple `(vendor_id, driver_id, coopmat_shapes, subgroup_sizes)` with `REQUIRE_FULL_SUBGROUPS` and `VK_KHR_vulkan_memory_model` across AMD RDNA, Samsung Xclipse, Intel Xe2 (`subgroup=16`), and NVIDIA RTX/Jetson Orin (`subgroup=32`).
   - **Zero-Copy GPU External Resource Registration (`PR #24866`, `7c6a1a2b02`)**: Eliminates host staging copies when inputs/outputs originate in an app's Vulkan/GLES render/camera pipeline.
   - **Qualcomm QNN HTP (`PR #19220` `f3d20771bb`, `PR #20587` `17e61487f54`, `PR #26400` `a5ab897ead`)**: `16a8w` / `8a8w` / `LPBQ` 4-bit HTP NPU execution with SpinQuant R1/R3 (`254 tok/s` SmolLM2-135M, `130 tok/s` Qwen2.5-0.5B, `70 tok/s` Qwen3-0.6B on Snapdragon 8 Elite `SM8750`), **4.1x–7.8x faster PTQ calibration** by calibrating decoder observers with prefill chunks instead of autoregressive loops (`#19220`), and automatic `HybridCache` selection whenever any layer exports a sliding window (`#26400`).

---

### 5.3 Zero-Allocation C++ Runtime Invariants (`runtime/core` & `runtime/executor`)

- **Strict Three-Arena `MemoryManager` (`runtime/executor/memory_manager.h`, `method.cpp`)**:
  1. `method_allocator` (`MemoryAllocator` linear bump pointer): Used **exclusively during `Program::load_method()`** to pre-resolve every operator function pointer (`chain_instruction_kernels`) and pre-build flat `Span<EValue*>` argument pointer arrays (`chain_instruction_arg_lists`, `method.cpp:1185-1255`). **Never touched during `execute()`.**
  2. `planned_memory` (`HierarchicalAllocator`): Pre-allocated spans (SRAM/DRAM/VRAM) indexed by `(mem_id, byte_offset)` assigned by AOT `MemoryPlanningPass`.
  3. `temp_allocator` (`MemoryAllocator`): Ephemeral scratch bump allocator passed to `KernelRuntimeContext` and **unconditionally `reset()` after every single instruction** (`method.cpp:1727`).
- **32-Bit Compact `TensorImpl` & Bounded Shape Dynamism (`tensor_impl.h`, `method.cpp:1645`)**:
  - Uses `int32_t` for `SizesType`/`StridesType` and `uint8_t` for `DimOrderType` (halving metadata footprint vs `at::Tensor`'s `int64_t`), non-owning `data` pointers, and `TensorShapeDynamism::DYNAMIC_BOUND` so variable prompt/token lengths resize `TensorImpl` metadata in-place inside upper-bound AOT-planned arenas with **zero `malloc`/`new`/`free` during `Method::execute()`** (even linking with bare-metal `nano.specs`, `PR #21587` `b21661fd1a`).
- **Off-Graph KV Cache Registry (`PR #21383`, `739fe55e5d`)**: Decouples persistent/paged/ring KV cache ownership (`CacheRegistry` RAII session handles) from stateless shared `.pte` execution graphs so multiple concurrent sessions share one loaded `.pte` + `.ptd` weight image.

---

## Cross-Pollination Matrix: Server <-> Kernel <-> Edge Runtime Skills

| Server / Kernel Breakthrough | Target Edge / Local Runtime (`llama.cpp`, `mlx-lm`, `TensorRT-Edge-LLM`, `LiteRT-LM`, `TensorFold`) | Concrete Implementation Skill |
|---|---|---|
| **Pure Dual-Stream `FutureMap` Overlap (`sglang #11210`) & Diff-Only Block Tables (`vllm #25266`)** | `llama.cpp`, `mlx-lm`, `TensorRT-Edge-LLM` | Eliminate host `cudaStreamSynchronize` / `mlx::core::eval` stalls between token $t$ and $t+1$ by keeping token ID + RoPE `pos` in a 1-slot device buffer (`FutureMap`) so CPU/Metal encodes step $t+1$ command buffers before step $t$ finishes sampling; stream token text asynchronously from a copy event. |
| **DFlash2 Parallel Block Drafting + Confidence-Adaptive Depth (`vllm #52816, #47808`)** | `mlx-lm`, `llama.cpp`, `TensorRT-Edge-LLM`, `LiteRT-LM` | Replace sequential $k$-step EAGLE/draft loops (which suffer $k \times$ memory-bandwidth weight reads on edge DRAM!) with a **1-pass parallel DFlash2 block drafter** (`k=8..15` tokens in one weight read) + dynamic depth truncation based on survival product $\prod p_i$ vs edge NPU/GPU tile boundaries (`M=4, 8, 16`). |
| **Zero-Copy UVA Read-Once Grammar Bitmasks (`vllm #71717`)** | `llama.cpp`, `mlx-lm`, `TensorRT-Edge-LLM` | On unified-memory SoCs (Apple Silicon, Jetson Orin/Thor, Snapdragon) *and* discrete PCIe GPUs, never copy structured-output `XGrammar`/`llguidance` bitmasks to device buffers—have the logit-masking/radix-topk kernel read host-pinned/unified `int32` mask words directly once. |
| **Reasoning `<think>` Decode-KV Eviction / Skip (`vllm #43797`) + TurboQuant TQ4 (`executorch #19866`)** | `mlx-lm`, `llama.cpp`, `LiteRT-LM` | Immediately reclaim or compress KV blocks belonging to closed `<think>...</think>` spans at turn boundaries (since chat templates strip them next turn, invalidating subsequent RoPE positions), and apply 4-bit codebook + L2-norm `TQ4` compression to full-attention layers while leaving SWA ring caches in FP16/BF16. |
| **Unified Byte-Arena Hybrid Allocator + GDN `[N, HV, V, K]` Transpose (`sglang #20283`, `vllm #35219`)** | `llama.cpp`, `mlx-lm`, `TensorRT-Edge-LLM`, `TensorFold` | Back Attention KV, SWA rings, and Mamba/GDN recurrent state from one unified arena; transpose recurrent state so `head_k_dim` (`128/256`) is contiguous; **always zero recycled recurrent->attention blocks** to prevent `0.0 * NaN = NaN` attention corruption. |
| **MLA Decode Weight Absorption (`flashinfer #551`) & Non-PoT MoE Tiles (`flashinfer #7961`)** | `llama.cpp`, `mlx-lm`, `TensorRT-Edge-LLM` | Pre-absorb $W_{UK}$ into $W_{UQ}$ and $W_{UV}$ into $W_O$ for `M <= 16` decode/spec-verify while keeping unabsorbed weights (or on-the-fly LoRA projection) for large chunked prefill; add `N=12, 24, 48, 72` non-power-of-two MoE matmul tiles so small batch/speculative verify steps never stream expert weights twice. |
| **AOT Liveness Packing + Nop View Erasure (`executorch #22651`) + `cuMemMap` Virtual KV (`vllm #56492`)** | `TensorFold`, `LiteRT-LM`, `TensorRT-Edge-LLM`, `llama.cpp` | Treat `cat`/`slice`/`permute` as compile-time offset constraints inside greedy-by-size liveness arenas and erase them post-planning (removing view barriers that block `RMSNorm+Mul+RoPE` fusion, `#25695`); reserve virtual address space (`cuMemAddressReserve` / `mach_vm_allocate`) so static graphs keep fixed pointers while physical KV pages grow/shrink dynamically on memory-pressured edge devices. |
| **Whole-Sublayer Persistent Megakernels (`flashinfer qwen_3_5_gdn_block`, `qwen_3_8_block`) & PDL (`#1117`, `#2716`)** | `TensorRT-Edge-LLM`, `TensorFold`, `mlx-lm` | Fuse linear/attention block tails (`Conv1D + SiLU + GatedDeltaRule + GatedRMSNorm + Quant` or `RMSNorm + RoPE + KV-Write + Attention`) into persistent kernels or PDL-chained launches (`griddepcontrol.wait` verified in PTX!) to eliminate launch bubbles at `BS=1`. |
