---
name: x86-avx512-amx-numa-and-hybrid-moe
description: Optimize x86-64 CPU, NUMA/CCD, hybrid GPU+CPU MoE, and VLM/PLE inference via M-gated VNNI/AMX dispatch, VPMADDUBSW saturation guards, P-core/CCD barrier pinning, M_e* makespan crossover, WC BAR MOVNTDQA, and AMX-BF16 ViT tiling.
surprise_score: 8.8
surprise_tier: 4
effectiveness_score: 7.8
effectiveness_tier: 3
---

# x86-64 CPU inference: byte dots, matrix tiles, locality, and routed experts

## When to Use

### Mental Model (First Principles)

A central processing unit (CPU) core multiplies several numbers at once with single-instruction, multiple-data (SIMD) lanes; some Intel chips also multiply rectangles of numbers with Advanced Matrix Extensions (AMX) tiles.
Both are fed by a stack of memories: registers inside the core, small fast caches beside the core, and much slower double-data-rate (DDR) main memory.
Generating one token usually reads a big set of weights once, so faster multiplication cannot help if the core is waiting for bytes; processing a prompt lets many tokens share each read.
In a mixture-of-experts (MoE) layer the router chooses small networks called experts, so only the tokens sent to the *same* expert can share that expert's weights.
On AMD, cores in one Core Complex Die (CCD) share a cache and a finite link to memory; on a multi-socket system with non-uniform memory access (NUMA), memory attached to another socket is slower.
When a discrete graphics processing unit (GPU) runs out of room for experts, the CPU can process scarce misses where their weights already live instead of shipping every weight over Peripheral Component Interconnect Express (PCIe).

Use this for packed x86 matrix kernels, expert routing, socket placement, CPU/GPU expert splits or CPU vision.
Log routed rows, cold weight bytes, cache residency and worker placement before tuning.
See the [reference cookbook](references/x86-isa-numa-and-hybrid-moe-matrix.md) and run [scripts/x86_cpu_moe_and_numa_advisor.py](scripts/x86_cpu_moe_and_numa_advisor.py) (`--self-test`) for exact crossovers and topology plans.
On [Granite Rapids with MRDIMM and SNC-3](references/x86-isa-numa-and-hybrid-moe-matrix.md#d1a-granite-rapids-mrdimm-and-amx-fp16), remeasure local expert bandwidth and AMX row knees; FP8 weight storage does not imply native AMX-FP8.

## Quantitative Crossovers & Equations

### 1. Find the slow resource before choosing an instruction

For `Y[M,N] = A[M,K] * W[N,K]^T`, `M` is input rows, `N` output columns, and `K` products summed per output.
Four-bit quantized weights (`Q4_K`) use `144 B / 256 = 0.5625 B/weight` including scales (`B` = bytes), giving weight-only reuse intensity `2*M/0.5625 = 3.56*M` operations/byte.
A cold `7168 x 2048` panel (`8.26 MB`) at `230 GB/s` takes `~35.8 us` at `M=1` on modeled Sapphire Rapids: Advanced Vector Extensions (AVX2), vector neural-network instructions (VNNI), AVX-512 VNNI and AMX share that bandwidth floor until `M >= 32` shifts to compute.

### 2. Prove the integer range; benchmark the AMX setup

`VPMADDUBSW` multiplies unsigned bytes (`u8`) by signed bytes (`s8`) into signed 16-bit saturating sums (`-32768..32767`): `2*255*127 = 64770` clips before `VPMADDWD` (`s16 -> s32`) can recover it.
`VPSIGNB` negates `-128` back to `-128` (wrap!); restricting both inputs to `[-127,127]` bounds adjacent pairs at `32258`.
`VPDPBUSD` sums four `u8*s8` products directly into `s32`: shift activation `a+128` and subtract `128*sum(w)` **once** per group before scaling.
`VPDPBSSD` provides native `s8*s8` dots on AVX-VNNI-INT8 clients (Arrow/Lunar Lake); 256-bit AVX-VNNI runs on hybrid performance/efficiency-core clients without AVX-512.
`Q8_K` companion quantization stores `bsums[16]` (sums of 16 codes across 256 weights), saving `16*15 = 240` adds per output row.
For AMX, `M* = (tile_setup + pack_cost + tile_dot_cost) / vector_row_cost` starts around `2-4` rows when prepacked (`4-8` online); always evaluate per-expert `M_e` (`128 * top-8 / 256 = 4` mean, never global `M`).

### 3. Price bandwidth, synchronization and host/GPU overlap together

Span `ceil(BW_DDR / BW_GMI)` CCDs (`ceil(345.6/60)=6` of 12 on EPYC Genoa via Global Memory Interconnect, GMI); a 2-level per-CCD leader barrier cuts sync from `7.5 us` to `1.5 us` at 94 threads.
Tensor parallelism (TP) splits every expert across sockets while expert parallelism (EP) skews on sparse decode.
For an uncached expert (`3*H*I*b` weight bytes, `6*M_e*H*I` ops), compare GPU link+compute against CPU `max(bytes/BW_DDR, ops/F_cpu)` plus handoff/join.
On the CPU-compute branch, `M_e* = b / (2*BW_link*(1/F_cpu - 1/F_gpu))` (`~235` rows at `b=0.5625`, `25.2 GB/s` PCIe, `20 TOP/s` CPU, `400 TOP/s` GPU). At `M_e=1`, equal-sized misses send fraction `L/(L+R)` to GPU (`L,R` = link+GPU and CPU experts/s).

## Step-by-Step Optimization Recipe

### 1. Pick leaf geometry and preserve feature fallbacks

- Probe `CPUID` and `XGETBV` (OS extended-register state) per ISA. `VDPBF16PS` (BF16 dot to FP32) does **not** require AMX (`vLLM #49640`).
- On Linux call `arch_prctl(ARCH_REQ_XCOMP_PERM, 18)` before any tile op. Execute `LDTILECFG` once per phase, and call `_tile_release()` on every exit so dirty tiles never add `8 KiB` (`~10 KiB` total) to OS `XSAVE` context switches.
- Prepack integer tiles as `16N x 64K` (`[K/4][N][4]`) for transpose-free `TDPBSSD`; gate `amx_fp8` on `CPUID 0x1E.1` + OS tile state.
- Zen 4 double-pumps `ZMM`, so `EVEX-256` keeps 32 regs/masks at `1.0x` dot rate; Zen 5 reaches `2.0x` full `ZMM`, while Skylake-X heavy `ZMM` downclocks to `0.8x`.
- Use 16-entry `VPSHUFB` (`IQ4_NL`/`MXFP4`), 64-entry `VPERMB` (VBMI), and `VPMULTISHIFTQB` for sub-byte unpack (`Q2_0`, `#27851`).
- Match layout to `M`: compact GEMV at `M=1`, 8-col `CPU_REPACK` interleave, transient `256x256` L2-tiled int GEMM (`M>=8` gate, `M=32..64` crossover), and tinyBLAS `4x6` accumulators with masked `K` tails (`#29806`).

### 2. Keep the expert activation tile near the core

SGLang's stage-1 `SiLU(gate)*up` fusion (`moe.cpp:875-942`) still materializes invocation-wide `ic1`/`ic2`: at `4096*8` routed rows and `I=2048` BF16, that allocates `384 MiB` (`768 MiB` round-trip, `+90%` DDR5 traffic in the Qwen3-30B-A3B model).
Tile inner `I_tile=256` with `BLOCK_M=16..32` (`32*256*2 = 16 KiB` in L1d/L2), consuming `SiLU(gate)*up` immediately into a private `[BLOCK_M, H_slice]` FP32 accumulator.

**Naive (Slow/Broken) vs. Optimized (Fast/Safe):**

```text
# Naive: invocation-wide gate/up and activation buffers spill to DDR5
ic1 = gate_up(all_routed_rows, all_I)
ic2 = silu(ic1.gate) * ic1.up
Y   = down(ic2)

# Optimized: L1d/L2 [BLOCK_M, I_tile=256] inner tile, deterministic slot order
for expert, routes in stable_counting_sort(router_results):
    for rows in chunks(routes, BLOCK_M):
        Y_acc = zeros_fp32(rows, hidden_output_slice)
        for i in chunks(range(I), 256):
            g, u = project_gate_up(rows, i)
            a = silu(g) * u                    # stays in registers/L1d
            Y_acc += down_accumulate(a, i)     # native group scale contract
        scatter_by_route_slot(Y_acc)
combine_in_topk_order()
```

Close both audited `ggml-cpu` graph-fusion gaps: **(a)** fuse `ADD + BF16/F32 RMSNorm + MUL + Q8_K+bsums` in one SIMD pass (preserving exact residual rounding), and **(b)** fuse `Router GEMV + AVX-512 Softmax/SigmoidGroupTopK + per-worker Counting-Sort Histogram`.

### 3. Put work, weights and mailboxes on the right cores

- Pin one worker per physical P-core (excluding SMT siblings, Intel E-cores, and Zen-c cores), group experts per CCD with 2-level barriers, and isolate GPU-submit and vision pools on disjoint physical cores.
- Bind NUMA pages via `mbind(MPOL_BIND)` + owner first-touch (`numa_balancing=0`); use 2-socket `TP` via SGLang `shm_allreduce` (`<1 MiB` direct sum, `>=1 MiB` slice-reduce/gather; `1.38x` modeled over `EP`).
- Co-schedule CPU cold misses and GPU hot/DMA work by `max(branch_times) + T_join`, pricing lost cache promotions. Prefer GPU-pushed cached pinned host mailboxes; read Vulkan write-combining (WC) PCIe BAR spans only via 64-byte-aligned `MOVNTDQA` streaming loads.
- Separate signal and payload cache lines, fence host WC reads, and issue **device-scope acquire on every consuming GPU lane** (`e61d71b`), never lane 0 alone.
- Run compute-bound batch-1 ViT on BF16 AMX or `64x64` `simd_gemm` attention (`#29423`); keep multi-GB per-layer embedding (PLE) tables in host RAM with deduplicated IDs and post-sampling row prefetch.

## Cross-Engine Evidence

| Evidence | What transfers | Result and boundary |
| --- | --- | --- |
| llama.cpp `#27851`, `#26348`, `#10714`, `#29806` | L2 panels, Q2 byte dot, tinyBLAS blocking and tail | Tiled `3.55-7.04x` at large shapes, `0.8x` at one row; Q2_0 `3.00-3.64x` includes unpack and dot; BF16 tinyBLAS `2.64x` prompt, unchanged decode. |
| llama.cpp `#19925`, `#24806`; SGLang `#11425` | Dense AMX versus per-expert packs | Xeon `1.23x` and `1.12-1.47x` prefill, little decode change; external expert path `3.98x` over a PyTorch CPU kernel. |
| llama.cpp `#30966`; Magnitude `expert_lines.rs`, `prices.rs` | Fractional miss scheduling versus explicit counterfactual pricing | At 6464 MiB cache `24.2 -> 47.6 tokens/s` (`1.97x`); at 19392 MiB `65.5 -> 54.1` (`-17.4%`). Compare with an unsplit GPU step every time. |
| RustingStrata `e61d71b`, `069dec6`; llama.cpp Vulkan WC path | Ordered lane-scope mailbox and streaming loads | `117 -> 70 us/token` post-forward on the former; `7.8x` WC read reported separately, not end-to-end. |
| llama.cpp `#29423`; x86 multimodal synthesis | 64-by-64 tiled attention versus BF16 AMX encoder costing | `12.4-27.9x` measured operator gain at head dimensions 40/72; SigLIP `15x` AMX vs AVX2 FP32 is a separate modeled projection. |

## Anti-Patterns & Reverted Traps

- **Treating hardware availability as eligibility.** The audited llama.cpp AMX buffer rejects `MUL_MAT_ID` (routed matmul) and its existing phase caches the palette without releasing tiles; a new routed leaf needs its own gather/scatter and release contract.
- **Assuming 512 bits always win.** Zen 4 `EVEX-256` keeps masks and register count; use wide byte tables where they pay. Heavy `ZMM` instructions can clock-throttle Skylake-X while decode remains memory-bound.
- **Assuming pinning automatically places RAM.** Bad page placement turns a local shard into cross-socket traffic, and a vision pool sharing submit cores produced a `10.1 s -> 74-193 s` Strata pin collision. Input/output memory management unit (IOMMU) pass-through was a measured `7.7 -> 12.3 GB/s` host-specific comparison, not a default to apply without platform approval.
- **Building a static CPU/GPU split or unbounded cache copy.** Reprice on cache/residency change, and separate warm resident expert compute from cold direct storage reads. Basalt has EXL3 (ExLlamaV3) and STQ PAIR1 (variable-rate trellis quantization, two weights per codeword) CPU kernels for small pinned-RAM expert batches; do not copy its separate GPU tile threshold.
- **Reading a WC mailbox like normal RAM.** Ordinary load/copy can turn each scalar access into a non-posted PCIe read. Neither a CPU fence alone nor a lane-zero device acquire repairs a missing producer/consumer contract.

## Verification Contract

1. Record processor model, feature bits, OS state, compiler, clocks, quantization, shape, worker mask and cold/warm state. Force every dispatch branch and compare against wide scalar dots, including `-128`, byte saturation, odd `K`, stray route IDs and empty experts.
2. Sweep `M={1,2,4,8,16,32,64,256}` and expert-bin skew. Report cold bytes, operations, sustained bandwidth and cache misses; prove no expanded global expert activation spills in the tiled path. Verify norm rounding, route ties, masks and deterministic accumulation.
3. Check permission refusal fallback, one palette load per phase and release on error/early return. Benchmark baseline versus pinned NUMA teams, ≥ required CCD span, ≥75% of comparable STREAM memory-bandwidth baseline, barrier tail and GPU launch gaps under load.
4. Sweep tight/ample GPU cache and link contention. Compare pure GPU, pure CPU, measured hybrid and small exhaustive schedules; reject negative splits. Stress mailbox generations, partial lines, producer delays and weak visibility against the blocking reference.
5. Measure time to first token and decode latency separately during concurrent media. Sweep head widths 40/72 and attention masks, validate position/PLE paths, and require two different images with the same placeholder tokens to share no media-dependent key/value cache blocks.
