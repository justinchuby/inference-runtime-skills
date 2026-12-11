# Visual Decision Routers (`docs/diagrams/`)

Compact Mermaid decision diagrams (~12–15 nodes each) summarizing how bottleneck classes, speculative control planes, unified-memory quadrants, and $M$-regime / MoE kernels route across `skills/common/` and `skills/platforms/`.

## 1. End-to-End Bottleneck & Platform Skill Router ([`inference-optimization-router.mmd`](inference-optimization-router.mmd))

```mermaid
flowchart TD
    Start["Profile Served Runtime<br/>(Roofline + Stream Union)"] --> Bound{"Bottleneck Regime (A–F)?"}

    Bound -->|"A: Memory-BW / Decode"| Matmul["Common: M-Regime Matmul,<br/>KV Quant & Spec Decode"]
    Bound -->|"B/E: Launch & Cold-Start"| Graph["Common: Zero-Bubble Loop,<br/>Liveness Fusion & Arenas"]
    Bound -->|"C: Compute / Long Context"| KV["Common: Split-KV, Radix<br/>& Hybrid Recurrent State"]
    Bound -->|"D: Capacity / MoE > VRAM"| Stream["Common: s/B Arbiter &<br/>Out-of-Core MoE Streaming"]
    Bound -->|"F: Multi-Agent / Model"| Agent["Common: Tool-Wait KV,<br/>Multi-LoRA & VMM Sleep"]
    Bound -->|"VLM / Audio / Omni / PLE"| MM["Common: Multimodal Disagg,<br/>3D-mRoPE DART & Host PLE"]

    Matmul & Graph & KV & Stream & Agent & MM --> Plat{"Target Platform Track (7)"}

    Plat -->|"NVIDIA GPU"| CUDA["platforms/cuda-nvidia<br/>SM100 UMMA vs SM120 MMA, PDL, cuMemMap"]
    Plat -->|"Apple Silicon"| Metal["platforms/apple-silicon-metal<br/>NAX/qmv_mma, <=32 Residency Sets, TB5"]
    Plat -->|"AMD Instinct / Radeon"| ROCm["platforms/amd-rocm-hip<br/>0-Bit INT8 WMMA, Multi-Row KV, VGPR Gate"]
    Plat -->|"Vulkan / Xe2 / Browser"| VK["platforms/vulkan-intel-xpu-webgpu<br/>128-Op Batch, Xe2 L2 Grid, 4MiB Stream"]
    Plat -->|"Phone / SoC / ARM"| Edge["platforms/mobile-npu-arm-cpu<br/>NPU Disagg, KleidiAI/SME Cap, DMA-BUF"]
    Plat -->|"x86-64 / Hybrid MoE"| X86["platforms/x86-cpu<br/>AVX-512/AMX, CCD/NUMA, M_e* Hybrid MoE"]
    Plat -->|"NVMe / OS VM / UMA"| HostIO["platforms/host-os-storage-io<br/>Direct I/O, WDDM/UMA Clamps, 100ms Renew"]

    CUDA & Metal & ROCm & VK & Edge & X86 & HostIO --> Verify["Common: 5-Gate Contract (G1–G21)<br/>+ Dual Cosine/Norm + Fuzz + Cold ABBA"]
```

## 2. Speculative Decoding & Hybrid State Decision Tree ([`speculative-and-hybrid-decision-tree.mmd`](speculative-and-hybrid-decision-tree.mmd))

```mermaid
flowchart TD
    In["Autoregressive Decode<br/>Target"] --> Gate{"EMA Cost/Token Gate<br/>C_spec <= 1.05 * C_plain?"}

    Gate -->|"No (Low Acceptance)"| Plain["Fallback: Zero-Bubble<br/>Async Plain Decode + Probe/64"]
    Gate -->|"Yes"| Ctx{"Context > 32K?"}

    Ctx -->|"Yes"| Shrink["Shrink Tree Width by Context<br/>+ (rows, heads, slices) L2 KV Grid"]
    Ctx -->|"No"| Ent{"Output Predictability?"}
    Shrink --> Ent

    Ent -->|"Code / Structured / Tool"| Eagle["Sequential EAGLE-4<br/>(FP16 fc+head, 64K Draft Vocab)"]
    Ent -->|"Chat / Open Reasoning"| DFlash["1-Pass Block Diffusion<br/>(DFlash2 / Domino, 1x Weight Read)"]

    Eagle & DFlash --> DDTree["GPU DDTree Online-LSE<br/>Cumulative Log-Prob Pruning"]
    DDTree --> Arch{"Hybrid Recurrent / SWA?"}

    Arch -->|"Pure Attention"| Rewind["O(1) KV Offset Rewind<br/>(Target - Draft - 1 Asymmetric)"]
    Arch -->|"GDN / Mamba2 / SWA Ring"| Replay["Read-Only Ancestor Verify<br/>+ Accepted-Path / Ring Snapshot"]
```

## 3. 4-Quadrant Unified Memory & Hybrid KV/Recurrent Arena Router ([`memory-and-uma-quadrant-router.mmd`](memory-and-uma-quadrant-router.mmd))

```mermaid
flowchart TD
    Start([Model Weights & State Arena]) --> MemArch{Memory Topology?}

    MemArch -->|Apple Silicon UMA| Q1[Q1: 16KB mmap + MADV_DONTNEED\n<=32 Sharded MTLResidencySets\nExclude mmap from residency]
    MemArch -->|Linux/Win iGPU / Strix Halo / Spark| Q2[Q2: Disable mmap Weights\nPrevent 2x PageCache + GTT OOM\nStream-Repack-Evict 1.02x RSS]
    MemArch -->|Non-Coherent Orin / Thor| Q3[Q3: L2-Cached cudaMalloc\nChunked fread < free_ram\ncuMemMap Elastic Virtual KV]
    MemArch -->|Mobile NPU / ARM CPU| Q4[Q4: AOT 3-Arena View Erasure\nAHardwareBuffer Zero-Copy\nNever MADV_DONTNEED COW Pages]

    Q1 --> Hybrid{State Algebra?}
    Q2 --> Hybrid
    Q3 --> Hybrid
    Q4 --> Hybrid

    Hybrid -->|Global / MLA KV| GlobalKV[Bidirectional Radix Superset Trim\nHadamard + TQ4 4-bit Codebook\nUnwrap Capacity Views]
    Hybrid -->|Sliding Window SWA| SWARing[W + DraftSlack Ring Buffer\nSave/Restore Overwritten Slots\nReclaim Shared Prefix Pages]
    Hybrid -->|GDN / Mamba Recurrent| Recurrent[Transposed Pool x HV x V x K\nRead-Only Tree + rs_replay\nMandatory memset 0 on Recycle]

    GlobalKV --> ThinkGate[3-Phase <think> Compaction:\nPre-Think Snapshot + No-Offload\nAsync Visible-Reply Refill]
    SWARing --> ThinkGate
    Recurrent --> ThinkGate
```

## 4. 4-Regime $M$-Dispatch & Skew-Safe MoE Router ([`matmul-and-moe-regime-router.mmd`](matmul-and-moe-regime-router.mmd))

```mermaid
flowchart TD
    In([Linear / MoE Layer Call]) --> LayerKind{Dense or MoE?}

    LayerKind -->|Dense Linear| MCheck{Batch Tokens M?}
    MCheck -->|M = 1| R1[Regime I: Streamed Vector QMV\nW4A16 + bsums Zero-Point Hoist\n16-bit Scale-Bias Palette]
    MCheck -->|M in 2..24| R2[Regime II: Speculative / MTP Valley\nqmv_mma / qmv_nax / MMQ-few\nFuse Act-Quant into RMSNorm]
    MCheck -->|M in 17..256| R3{Grid CTAs <= 2x CUs?}
    R3 -->|Yes: SM-Starved| R3A[Step Down Tile: 16x128 or 32x32\nOr Deterministic Split-K\nCold Multi-Layer Calibrated]
    R3 -->|No: Saturated| R4[Regime IV: Compute-Bound GEMM\nShared-Weight W4A4 / FP8 / IU8\nTMA / NAX / CoopMat1]
    MCheck -->|M > 256| R4

    LayerKind -->|MoE Layer| SkewGate{Actual Routed N_r = B*L*k?}
    SkewGate -->|N_r <= 16| MoEUnsorted[Skip Sort & Skip Act-Quant\nDirect W4A16 / W2A16 Gather\nParallel Router + Dedup]
    SkewGate -->|N_r > 16| MoESorted[Quantize x Once -> Top-k Scatter\nNon-PoT N24/48/72/80 Wave Tiles\n0..topK-1 Deterministic FP32 Sum]

    MoEUnsorted --> DistGate{Multi-Device / Offload?}
    MoESorted --> DistGate
    DistGate -->|TP / EP| SBO[Symmetric T_wire Pre-Rounding\nPrompt Row Reduce-Scatter -41%\nPer-Tile Atomic SBO Overlap]
    DistGate -->|VRAM < Model| Offload[In-Graph CLOCK / ClassLRU Slots\nNext-Layer Router Forecast\n8 MiB O_DIRECT / io_uring]
```

## 5. Platform Hardware ISA & Driver Router ([`platform-hardware-isa-router.mmd`](platform-hardware-isa-router.mmd))

```mermaid
flowchart TD
    HW([Target Hardware & Backend]) --> Vendor{Platform Family?}

    Vendor -->|NVIDIA CUDA| CudaArch{Compute Capability?}
    CudaArch -->|SM100 / SM110 B200 / Thor| SM100[tcgen05 UMMA + TMEM\n>=2KB Coalesced TMA Rows\nGDC_FOR_SM100=1 Required]
    CudaArch -->|SM120 / SM121 RTX50 / Spark| SM120[No TMEM: Register mma.sync\nNVML GeForce FP32-Acc Gate\n512-Node Dummy-Root Graphs]
    SM100 --> CudaSys[Strip __restrict__ on PDL Loads\ncuMemMap Virtual KV Arena\nPCIe 64B Tokens / NVLS multimem]
    SM120 --> CudaSys

    Vendor -->|Apple Silicon Metal| MetalGen{GPU Generation?}
    MetalGen -->|M1 / M2 g13-g14| MetalOld[Fixed Regs: UNROLL=1 NR0=2\nqmv_mma M=3..16 Bridge]
    MetalGen -->|M3 / M4 / M5 g15-g17| MetalNew[Dynamic Caching + M5 NAX\nMetal 4 512B LUT F8_E4M3]
    MetalOld --> MetalSys[<=32 Sharded MTLResidencySets\nUntracked Encoders + WFE\nTB5 jaccl UC RDMA + QoS]
    MetalNew --> MetalSys

    Vendor -->|AMD ROCm / HIP| Rocm[0-Bit-Exact IU8 WMMA Prefill\ngfx1201 BF16 1-ULP Drift Guard\n8KB LDS Tile + 0-Spill CI Gate]

    Vendor -->|Vulkan / Xe2 / WebGPU| VkXpu[32-Col Q4 Repack + 128-Dispatch\nNo SPIR-V SpecConst Array Bounds\nXe2 rows-heads-slices L2 Grid]

    Vendor -->|Mobile NPU / ARM CPU| Mobile[Role-Keyed NPU Cache 30x\nsmidr_el1 Physical SME SMCU Cap\nSpinQuant 408/577 + Prime Pinning]
```

## 6. Elastic KV vs. Multi-Tier MoE Streaming Router ([`tiered-moe-and-elastic-kv-router.mmd`](tiered-moe-and-elastic-kv-router.mmd))

```mermaid
flowchart TD
    Model([Model + Active Concurrent Agents]) --> FitCheck{Weights + Active KV\nFit in Device VRAM?}

    FitCheck -->|Yes: In-VRAM| InVram[Static Capacity-Keyed Graphs\nFlex Remaining VRAM into Prefix/KV Pool\nZero-D2H Speculative Loop]

    FitCheck -->|No: Exceeds VRAM| ArchCheck{Dense vs Ultra-Sparse MoE?}

    ArchCheck -->|Dense > VRAM| LayerPipe[Double-Buffered Pinned Layer Stream\nOr TP / Peer-GPU Sharding\nAvoid Per-Token NVMe Reads]

    ArchCheck -->|Sparse MoE > VRAM| TierAlloc[Elastic Memory Arbitrator\nShared + Router + KV Pool in VRAM\nHot Experts: VRAM / Peer GPU\nWarm: Pinned RAM | Cold: NVMe SSD]

    TierAlloc --> FlexKV{KV Demand Growing\nAcross Turns / Agents?}
    FlexKV -->|Yes: Pressure High| DemoteExp[Flex Boundary: Demote Warmest-Tail\nVRAM Experts -> Pinned RAM\nPreserve Shared Prefix + SWA/MLA KV]
    FlexKV -->|No: Idle KV Headroom| PromoteExp[Promote High-Frequency Experts\nRAM -> VRAM ClassLRU Slots]

    DemoteExp --> Prefetch[Per-Token Hidden-State Router Forecast\nOverlap NVMe->RAM O_DIRECT + RAM->VRAM DMA\nGuard PCIe Bandwidth vs KV Offload]
    PromoteExp --> Prefetch

    InVram --> Drafter{Speculative Drafter Class}
    Prefetch --> Drafter
    Drafter -->|Code / Low Entropy| EagleMtp[EAGLE-4 / MTP / Assistant\nSurvival x Context Step Pricing]
    Drafter -->|Chat / Hybrid / 1M Ctx| DiffDraft[1-Pass DFlash2 / DSpark / DFly2\nRead-Only Recurrent + DDTree Verify]
```

## 7. Tip-of-`main` Hidden Invariants & Silent Baselines Router ([`tip-of-main-hidden-invariants-router.mmd`](tip-of-main-hidden-invariants-router.mmd))

```mermaid
flowchart TD
    Root["Tip-of-Main Hidden Invariants<br/>(Silent HEAD Architecture Patterns)"] --> Spec["Speculative Tree &<br/>Constraint Pruning"]
    Root --> KV["Virtual KV Layout &<br/>Asymmetric Quant"]
    Root --> Tier["Elastic VRAM Lending &<br/>Solver Arbitration"]
    Root --> Det["Batch Invariance &<br/>Preemption Guarantees"]

    Spec --> Weaver["uzu Weaver Multi-Round Tree:<br/>Split PreparedPrefixAttention (query_codes)<br/>+ SRAM AncestorAttentionKernel<br/>+ Gumbel-Noise T*G ConfidenceHead"]
    Spec --> Trie["uzu GPU Trie DFS Bitmask:<br/>Incremental grammar.rollback() +<br/>O(1) dead_until = trie_end + 1<br/>subtree skip on invalid node"]

    KV --> Pooled["Basalt PooledKv Side-by-Side Cells:<br/>1 VMM granule maps ALL layers per pos;<br/>add_fixed / set_unmapped => 0 idle VRAM"]
    KV --> K8V4["Strata Asymmetric K8V4 KV:<br/>INT8 Keys + Hadamard-Rotated INT4 Values<br/>(-23% VRAM vs INT8, avoids q4_0 PPL cliff)<br/>+ Hybrid 32K VRAM + RAM Tail Streaming"]

    Tier --> Lend["Strata Elastic KV VMM & Stage Lend:<br/>Loan unused KV VMM to GPU MoE cache;<br/>reclaim as context grows + CPU AVX-512<br/>in-place miss compute + pair profiles"]
    Tier --> Mag["Magnitude Seismic + Solver:<br/>Capability where-clauses (never PCI-ID)<br/>+ Combinatorial neighborhood solver<br/>arbitrating flexing KV vs 3-tier MoE"]

    Det --> BInv["Basalt Row-Class Invariance:<br/>Canonical prompt grid => bitwise identical<br/>solo vs batch vs draft (until KV growth<br/>evicts GPU expert copy to CPU RAM)"]
    Det --> BYield["Basalt Swap + BYIELD:<br/>Newest-slot RAM swap (0 recompute) +<br/>chunk-boundary BYIELD for short turns"]
```

## 8. Multi-Agent Workflow & Multi-Model Multiplexing Router ([`multi-agent-and-multi-model-router.mmd`](multi-agent-and-multi-model-router.mmd))

```mermaid
flowchart TD
    Start["Multi-Agent / Multi-Model<br/>Serving Bottleneck"] --> Axis{"Primary Bottleneck<br/>Regime?"}

    Axis -->|"Idle KV During Tool Wait"| Wait{"Hold vs Offload<br/>T_tool < T* and rho < 1?"}
    Wait -->|"Short Wait (T < T*)"| Hold["Soft-Hold Unpinned LRU<br/>+ Async L2 Host Write-Through"]
    Wait -->|"Long Wait (T >= T*)"| Offload["Tiered Host/NVMe Offload<br/>+ Delta* Hybrid Checkpoints"]

    Axis -->|"Multi-Agent Queue / Fan-Out"| Sched{"Scheduling or<br/>Shared-Prefix Fan-Out?"}
    Sched -->|"Queue Starvation / Thrash"| PLAS["Critical-Path MLFQ (PLAS)<br/>+ W=64 LPM + C* TPOT Chunking"]
    Sched -->|"K Branches / Mid-Prompt RAG"| Fanout["Refcounted CoW + Cascade (P > P*)<br/>+ CacheBlend Top-15% Recompute"]

    Axis -->|"Many Models / Adapters"| Model{"Shared Base Model<br/>or Distinct Weights?"}
    Model -->|"Same Base + Adapters"| LoRA["Rank-Bucketed Batched Multi-LoRA<br/>+ LoRADrainer + Cake (a,e) MoE"]
    Model -->|"Distinct Weights"| CoRes{"Complementarity<br/>G > 1.12 & Fits HBM?"}
    CoRes -->|"Yes (Compute + BW Pair)"| Green["8-SM Green Context Partition<br/>+ Shared Encoder Cache + GDSF"]
    CoRes -->|"No (BW + BW or > HBM)"| Sleep["VA-Preserving VMM Sleep/Wake<br/>+ Ski-Rental tau + Bridge-then-Heal"]

    Hold & Offload & PLAS & Fanout & LoRA & Green & Sleep --> Gate["Enforce Gates G9-G11:<br/>Chained Salt/Version Keys,<br/>No Thrash & 0-Leak Sleep/Wake"]
```

## 9. Beyond-SOTA Chimera Composite Architectures (`D1–D10`, [`chimera-beyond-sota-architectures.mmd`](chimera-beyond-sota-architectures.mmd))

```mermaid
flowchart TD
    Start["Beyond-SOTA Chimera<br/>Composite Blueprints (D1-D10)"] --> Cat{"Target System<br/>Bottleneck?"}

    Cat -->|"Memory Pool Contention"| D1["D1: Value-Density s/B Arbiter<br/>PooledKv 16B Cells + 2MiB/64MiB VMM<br/>Observed-Turn KKT Shadow Price"]
    Cat -->|"Out-of-Core MoE Speculation"| D2["D2: Union-Aware Speculative MoE<br/>Confidence Tree - lambda*U(m) Penalty<br/>+ Mixed(1+K+F) Non-Stalling Foresight"]
    Cat -->|"Long-Context KV & Sparse Index"| D3["D3: Rotated 2-Tier KV + Indexer<br/>WHT b_lo Codes Double as Top-k Scorer<br/>+ log2(v_scale) Integer PV + SealKV"]
    Cat -->|"Batch Variance & Cold Tuning"| D4["D4: Integer-Invariant Autotuner<br/>Exact int32 Split-K + RNE Epilogue<br/>+ ROTATION_LAYERS=4 & alpha=8 Gate"]
    Cat -->|"NVMe / RAM / UMA Streaming"| D5["D5: Geometric Direct-IO Pipeline<br/>r = BW_io*t_c Ramp + io_uring/IOCP<br/>+ 100ms Residency Renewal & WDDM Clamp"]
    Cat -->|"Multi-Model & LoRA Multiplex"| D6["D6: ShadowPriced-Residency-Ladder<br/>VA-Preserving VMM Sleep + Ski-Rental tau<br/>+ Cake (a,e) LoRA + G>1.12 GreenCtx"]
    Cat -->|"Multi-Agent Tool DAG & Handoff"| D7["D7: CriticalPath-Agent-Fabric<br/>Offload-First Tool-Wait + PLAS MLFQ<br/>+ P* Cascade + A*S*B Bridge-then-Heal"]
    Cat -->|"x86-64 / Hybrid GPU+CPU MoE"| D8["D8: CCD-Tiled-Hybrid-Expert-Fabric<br/>M_e* + L/(L+kR) Split + WC MOVNTDQA<br/>+ L2 [BLOCK_M,I_t] AMX + 1.5us Barrier"]
    Cat -->|"Apple Silicon UMA / Metal NAX"| D9["D9: ZeroCopy-UMA-NAX-Engine<br/>qmv_nax/qmm_int_nax + MoeMega >=64B<br/>+ log2(v_scale) PV + F_NOCACHE pread"]
    Cat -->|"VLM / Audio / Omni / PLE"| D10["D10: Disaggregated-ZeroCopy-Omni-PLE<br/>Salted ViT Lease + 3D-mRoPE DART<br/>+ Streaming Codec-AR + SSD PLE Gather"]

    D1 & D2 & D3 & D4 & D5 & D6 & D7 & D8 & D9 & D10 --> Verify["Gates G1-G21:<br/>SASS ACQBULK + Dual KL/Noise Tier<br/>+ Cold ABBA + Lifecycle/Serving Gates"]
```

## 10. x86-64 CPU, CCD/NUMA & Hybrid GPU+x86 MoE Router ([`x86-cpu-moe-and-hybrid-router.mmd`](x86-cpu-moe-and-hybrid-router.mmd))

```mermaid
flowchart TD
    In(["x86-64 CPU / Hybrid GPU+x86 Workload"]) --> Mode{"Execution Topology?"}

    Mode -->|"Pure x86-64 CPU"| MRegime{"Active Rows M (or M_e)?"}
    MRegime -->|"M = 1 (Memory-Bound Floor)"| Gemv["Stream Packed Weights Across >= ceil(BW_DDR/BW_GMI) CCDs\nAVX512-VNNI / AVX-VNNI (u8+128 Compensation)\nZen 4: EVEX-256 (YMM) Default; ZMM Only for VPERMB"]
    MRegime -->|"M >= M*_AMX (2..4) & AMX Enabled"| Amx["arch_prctl(ARCH_REQ_XCOMP_PERM) Once\nThread-Local LDTILECFG + End-of-Op TILERELEASE\nFused Per-Thread [BLOCK_M, I_t] MoE Loop in L2"]
    MRegime -->|"M > 1 Without AMX"| Brgemm["Zen 5 / ICX Full-ZMM or AVX2 Safe Sign-Trick\nGuard VPMADDUBSW <= 32767 & w=-128 Wrap\n64x64 Tiled CPU FlashAttention"]

    Mode -->|"Discrete PCIe GPU + x86 Host"| MissGate{"Cold Expert Misses M_e vs M_e*?"}
    MissGate -->|"Decode (M_e = 1) & Hit Rate < 90%"| TwoSrv["Concurrent Two-Server Split: f_PCIe = L / (L + k*R)\nPrice max(T_GPU, T_CPU) + T_join vs Pure GPU\nCUDA Cached Pinned Push or Vulkan WC BAR MOVNTDQA"]
    MissGate -->|"Prefill / Verify: M_e <= M_e*"| CpuMiss["Compute Cold Experts In-Place on x86\nM_e* = b_w / (2*BW_PCIe*(1/F_CPU - 1/F_GPU))"]
    MissGate -->|"M_e > M_e* or High Hit Rate"| PcieDma["Async O_DIRECT -> 2 MiB Pinned Ring -> PCIe DMA\nPromote Hot Experts via ClassLRU"]

    Mode -->|"Multimodal (ViT / Audio / PLE)"| MmKind{"Modality Stage?"}
    MmKind -->|"ViT / SigLIP (I ≈ N_patches >> 130)"| Vit["Compute-Bound at BS=1: AMX-BF16 (3.75x AVX-512, 15x AVX2)\nPad Patch K to Multiple of 32 + Mix mm_hash in KV Key"]
    MmKind -->|"PLE / N-Gram Table (28+ GB)"| Ple["Host/NVMe Co-Located Row Gather (Not MoE!)\nDedup Prompt IDs + Depth>=10 Async Read + Sample-Time Prefetch"]

    Gemv & Amx & Brgemm & TwoSrv & CpuMiss & PcieDma & Vit & Ple --> Topo["Topology & Gate G12 Contract:\nPhysical P-Cores Only (Zero SMT) + Reserve GPU-Submit Cores\n2-Level CCD Barrier (<=2 us) + 2-Socket TP shm_allreduce > EP"]
```

## 11. Apple Silicon, Metal 3/4 (`NAX`), MLX & UMA MoE/Multimodal Router ([`apple-silicon-mlx-metal-router.mmd`](apple-silicon-mlx-metal-router.mmd))

```mermaid
flowchart TD
    In(["Apple Silicon Metal / MLX Workload"]) --> Fit{"Weights + KV Fit in\nWired Budget (<=85% RAM)?"}

    Fit -->|"No (Out-of-Core MoE / PLE)"| OOC["Ban mmap Cold Faults & CPU UMA Misses (<=1.0x)\nF_NOCACHE=1 + F_RDAHEAD=0 pread Pool (QD>=8, 1MiB)\nCLOCK / FSR Pre-Wired MTLBuffer Slots (5.07-7.43x)"]
    Fit -->|"Yes (In-Memory UMA)"| Res["<=32 First-Fit MTLResidencySets (Exclude mmap)\nDefault-On 5-100ms Idle Keepalive (>50% RAM: 15x TTFT)"]

    OOC & Res --> Stage{"Execution Stage?"}

    Stage -->|"Dense Linear (g13..g18)"| MGate{"Active Rows M?"}
    MGate -->|"M = 1..2 (or < min_rows)"| QMV["Streamed qmv / qmv_wide (g13-14 NR0=2; g15+ NR0=4)\n512B Threadgroup F8_E4M3 LUT (+30.8% M2U / +5.2% M5M)"]
    MGate -->|"M in [min_rows..16] (K%128==0)"| QmvMma["qmv_mma (g13-16) / qmv_nax (g17+): 2.0-2.89x\nmin_rows = 3 (g13-14), 4 (Ultra/g15+/NAX4b), 6 (FP)"]
    MGate -->|"M in 17..31 (NAX) or M >= limit"| QMM["splitk_nax -> qmm_int_nax (M>=32) / Steel NAX\nM3+ BypassL1L2=3 Only If >=64B Sector & >=320KiB"]

    Stage -->|"MoE Layer (R = B*L*k)"| MoeGate{"Routed Pairs R vs 4*E?"}
    MoeGate -->|"B <= 32 & R < 4*E (Dead Zone!)"| MoeSmall["Never Sort Into Vector gather_qmv!\nSingle-Launch MoeMega (Apple9+) or Unsorted Gather"]
    MoeGate -->|"R >= max(64, 4*E)"| MoeBig["Sort Once + GPU Expert Offsets\ngather_qmm_rhs_nax_32_64_64 (1.17-1.46x)"]

    Stage -->|"Attention / Multi-Request / Multi-Mac"| Attn["Fused 2-Pass FlashDecode + MLA L==1 Absorption (2.57x)\nQuant KV: Fuse RHT-INT8 + log2(v_scale) UINT8 PV (No TF32 Bias)\nPacked Varlen Ragged Batch (3.02x) | TB5 jaccl TP iff alpha < alpha*"]

    Stage -->|"Multimodal (ViT / Audio / PLE)"| MM["Phone (A17/A18): CoreML ANE ViT (8x) + LDAXR/WFE (+15-25%)\nMac: Metal Patchify-GEMM + VisionFeatureCache (6.1x); ANE Only [75,1205) or Async\nPLE / N-Gram: Dedup IDs + SSD Batch Read or 256*(11/5)^n Token Ramp"]

    QMV & QmvMma & QMM & MoeSmall & MoeBig & Attn & MM --> Gate13["Enforce Gate G13:\nNo [64,4E) Sort Waste, No Unfused Quant-KV SDPA,\nActive Idle Keepalive & Dual Accuracy Tier"]
```

## 12. 36-Skill Expected-vs-Surprising Distribution Dashboard ([`skill-surprise-distribution.svg`](skill-surprise-distribution.svg))

Visualizes the independent 36-skill surprise evaluation ([`../cross-pollination/skill-surprise-analysis.md`](../cross-pollination/skill-surprise-analysis.md), [`../../skills/surprise_scores.json`](../../skills/surprise_scores.json)): histogram + tier breakdown (**Panel A**), all 36 skills ranked `1.0–9.8/10` (mean `7.89`, median `8.15`) with flagship callouts (**Panel B**), and `S1` conventional-wisdom reversal vs `S2` undocumented silicon/compiler/OS behavior (**Panel C**).

![36-Skill Surprise Distribution](skill-surprise-distribution.svg)

## 13. 36-Skill Surprise × Measured Effectiveness Quadrant Dashboard ([`skill-surprise-vs-effectiveness.svg`](skill-surprise-vs-effectiveness.svg))

Visualizes the joint 36-skill **Surprise × Effectiveness** portfolio ([`../cross-pollination/skill-effectiveness-and-quadrant-analysis.md`](../cross-pollination/skill-effectiveness-and-quadrant-analysis.md), [`../../skills/surprise_scores.json`](../../skills/surprise_scores.json)): 4-quadrant scatter plot (`S >= 7.5`, `E >= 7.5` cutoffs; `24` Hidden Goldmines, `2` Core Pillars, `6` Subtle Traps & Guards, `4` Foundations & Plumbing; `r = +0.657` overall vs `r = -0.296` inside `S >= 7.5`) plus ranked effectiveness bars (`2.3–9.1/10`, mean `7.56`).

![36-Skill Surprise vs Effectiveness Quadrant Dashboard](skill-surprise-vs-effectiveness.svg)

