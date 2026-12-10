# Visual Decision Routers (`docs/diagrams/`)

Compact Mermaid decision diagrams (~12–15 nodes each) summarizing how bottleneck classes, speculative control planes, unified-memory quadrants, and $M$-regime / MoE kernels route across `skills/common/` and `skills/platforms/`.

## 1. End-to-End Bottleneck & Platform Skill Router ([`inference-optimization-router.mmd`](inference-optimization-router.mmd))

```mermaid
flowchart TD
    Start["Profile Served Runtime<br/>(Roofline + Stream Union)"] --> Bound{"Primary Bottleneck?"}

    Bound -->|"DRAM / SRAM BW"| Matmul["Common: M-Regime Matmul<br/>& Quant Ladders"]
    Bound -->|"Decode Latency / Low Batch"| Spec["Common: Adaptive Speculative<br/>Decoding + Async Pipeline"]
    Bound -->|"Long Context / KV RAM"| KV["Common: Radix KV, SWA<br/>& Hybrid Recurrent State"]
    Bound -->|"MoE / Model > VRAM"| Stream["Common: MoE Sort Gate<br/>& Direct-IO Slot Cache"]
    Bound -->|"Launch / Cold Start"| Graph["Common: Liveness Fusion<br/>& Zero-Copy Arena Repack"]

    Matmul --> Plat{"Target Platform Path"}
    Spec --> Plat
    KV --> Plat
    Stream --> Plat
    Graph --> Plat

    Plat -->|"NVIDIA GPU"| CUDA["platforms/cuda-nvidia<br/>SM100 UMMA vs SM120 MMA, PDL, cuMemMap"]
    Plat -->|"Apple Silicon"| Metal["platforms/apple-silicon-metal<br/>NAX/qmv_mma, <=32 Residency Sets, TB5"]
    Plat -->|"AMD Instinct / Radeon"| ROCm["platforms/amd-rocm-hip<br/>0-Bit INT8 WMMA, Multi-Row KV, VGPR Gate"]
    Plat -->|"Vulkan / Xe2 / Browser"| VK["platforms/vulkan-intel-xpu-webgpu<br/>128-Op Batch, 27b DPAS, 4MiB Stream"]
    Plat -->|"Phone / SoC / CPU"| Edge["platforms/mobile-npu-arm-cpu<br/>NPU Disagg, KleidiAI/SME Cap, DMA-BUF"]

    CUDA & Metal & ROCm & VK & Edge --> Verify["Common: 5-Gate Contract<br/>+ Dual Cosine/Norm + Cold ABBA"]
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
