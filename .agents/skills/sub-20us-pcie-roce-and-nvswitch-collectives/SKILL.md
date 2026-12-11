---
name: sub-20us-pcie-roce-and-nvswitch-collectives
description: Replace 40-150 us NCCL small-payload latency in Tensor/Expert Parallelism using 64B PCIe cache-line arrival tokens, 4-chunk Copy-Engine DMA rings, NVSwitch multimem.red + Lamport clear, ConnectX-7 RoCE fused NVFP4+AllReduce, and symmetric T_wire rounding.
surprise_score: 9.4
surprise_tier: 4
effectiveness_score: 6.9
effectiveness_tier: 3
---

# Low-latency PCIe, RoCE, and NVSwitch collectives

## When to Use

### Mental Model (First Principles)

Tensor parallelism (TP) splits one layer's math across graphics processing units (GPUs), each called a rank.
An AllReduce sums partial answers and gives the same answer to every rank; many decoder stacks call it twice per layer, so 40–80 layers can require 80–160 collectives for just one token.
For tiny messages the time to tell peers that data is ready matters more than the time to copy it: 160 calls at 100 microseconds (µs) each cost 16 milliseconds before paying for any model computation.
Peripheral Component Interconnect Express (PCIe) links workstation devices, NVSwitch joins GPUs over NVLink, and Remote Direct Memory Access (RDMA) over Converged Ethernet (RoCE) can move buffers between hosts without staging through the application CPU.
Fast protocols must still prove that every rank reads the right generation of memory and makes the same downstream routing decision.

Use for small `TP=2..8` messages that dominate a trace, large prefill exchanges that steal math resources, or hanging mixture-of-experts (MoE) routers.
Compare peer-to-peer (P2P) capability and system-scope signaling behavior separately; a successful topology lookup is not a memory-ordering proof.
Use the [transport matrix and cookbook](references/collective-transport-matrix.md) for protocol and edge-case details.

## Quantitative Crossovers & Equations

For $M$ token rows and hidden width $H$, a bfloat16 (BF16) payload is $2 M H$ bytes. At $M=2$, $H=8192$, that's 32 KiB.
Fit $T(B)=\alpha+B/\beta$, where $\alpha$ is fixed time in seconds and $\beta$ is effective bandwidth in bytes/second, separately for each direction, fabric, and rank count.
NVIDIA Collective Communications Library (NCCL) can pay 40–150 µs for small PCIe messages on affected systems; verify before replacing it.

| Path | Starting point; not a universal cutoff |
|---|---|
| Switch-local NVLink | One-shot NVLink Scalable Hierarchical Aggregation and Reduction Protocol (NVLS), `multimem.ld_reduce` (load/reduce mapped replicas) and `multimem.st` (store to replicas), around 4–8 µs; compare two-shot at 256–512 KiB. |
| PCIe with P2P | Persistent small decode exchange around 8–18 µs where direct peer accesses and acknowledgments are supported. Retest near 512 KiB. |
| PCIe without P2P | Pinned, host-mapped BF16 buffers with system-scope sequencing for small payloads; four-stage copy chunks for bandwidth. Prove platform support before using mapped polling. |
| ConnectX-7 at 200/400 gigabits/s | 25/50 GB/s raw link ceiling before overhead. Target tile-ready overlap; do not assume one fused wrapper is one network kernel. |

For all ranks, compute $\sum_{r=0}^{R-1} \mathrm{FP32}(\mathrm{cast}_{T_\mathrm{wire}}(x_r))$ in the same order, including each rank's own partial.
FP32 is 32-bit floating point. At 1, BF16's next representable number is 1.0078125; keeping only the local `1.001` unrounded gives different sums on different ranks.

## Step-by-Step Optimization Recipe

1. **Qualify transport.** Probe topology, `cudaDeviceCanAccessPeer`, and access/synchronization attributes. A Base Address Register (BAR) aperture can expose peer memory, but Input/Output Memory Management Unit (IOMMU) settings and topology may prevent peer access.
2. **Keep decode messages short.** llama.cpp `#22299` uses eight cooperative thread arrays (CTAs, or thread blocks), BF16 wire data and a monotonic step word on a separate 64-byte-aligned line. `st.release.sys.global.u32` publishes the 32-bit epoch system-wide; `ld.acquire.sys.global.u32` waits for it before payload loads. `__nanosleep(100)` hints at about 100 ns backoff; it is not a timeout.
3. **Move large data on copy engines.** Pipeline four chunks with `cudaMemcpyAsync` device-to-host and host-to-device via pinned near-socket buffers; use events to prevent early slot reuse. Direct Memory Access (DMA) copy engines free streaming multiprocessors (SMs) for General Matrix Multiply (GEMM). Tune chunk size and retain CPU or driver recovery on peer errors.
4. **Use integer arrival tests.** Institute of Electrical and Electronics Engineers (IEEE) 754 floating `-0.0` and `+0.0` compare equal, and Flush-to-Zero (FTZ) can make a negative subnormal compare as zero. For legacy Lamport payload polling, compare raw `uint32_t` `0x80000000` or 16-bit `0x8000` and canonicalize incoming negative zero if the numerical contract permits. Prefer a separate integer epoch when every payload bit is legal.
5. **Fuse where the fabric supports it.** NVLS, InfiniBand GPU Direct Async (IBGDA), and the NCCL GPU-Initiated Networking (GIN) device API can avoid host handoffs on qualified kernels. Signal completed `block_m` (row tiles) in Single-Batch Overlap (SBO) while the remaining tiles compute. TensorRT-Edge's fused NVFP4 (NVIDIA four-bit floating point) projection/AllReduce plugin still enqueues NCCL on its stream; don't conflate it with FlashInfer's device-initiated MegaMoE.
6. **Eliminate communication before tuning it.** Sum shared- and routed-expert partials locally when semantics align (three to two AllReduces). On prefill, keep row shards across downstream local operations using ReduceScatter. For greedy selection only, merge shard-local `(max, global_index)` with an explicit tie policy rather than all-gathering the vocabulary.

### Naive (Slow/Broken) vs. Optimized (Fast/Safe)

```cpp
// Naive: comparing a float sentinel and keeping the local partial in FP32 both fail.
while (peer_value == -0.0f) {}
return local_fp32 + float(peer_bf16);

// Optimized protocol pseudocode; slot lifetime is protected by acknowledgments.
store_wire_bf16(slot[rank], local_fp32);
publish_epoch_release_system(ready[rank], step);
for (int r = 0; r < ranks; ++r)
    wait_epoch_acquire_system_with_deadline(ready[r], step);
float acc = 0;
for (int r = 0; r < ranks; ++r)
    acc += float(load_wire_bf16(slot[r]));
return acc;
```

For epoch waits, fail fast with rank, step, and transport on timeout; never treat an unreadied slot as zero.
Release/acquire only works on a supported visibility domain; don't substitute an unscoped volatile load or assume correctness of unsynchronized coalesced packets.

## Cross-Engine Evidence

| Source | What was measured |
|---|---|
| llama.cpp `#22299`, `#26490` | PCIe size-switched BF16 protocol, +13.5–17.5% in cited prefill microbatches, no rank router splits under the tested wire contract, and 3→2 reductions for shared experts. |
| vLLM `mnnvl_lamport.cuh`; FlashInfer `#1749` | Bit-exact sentinel/clear discipline for small multicast-based reductions. |
| FlashInfer `#6346`; vLLM `#62603`; SGLang `#9660` | GPU-initiated MegaMoE, −48% layer latency in the cited vLLM 8×B200 configuration; per-tile SBO is a separate mechanism. |
| TensorRT-Edge `2add2e29`, `f98267ff`; TensorFold `#2977`, `b00f466b` | Dual-Spark ConnectX-7 plugin; row ReduceScatter −41% bytes/+33.9% prefill; sharded vocab-half argmax +5.22%. |

## Anti-Patterns & Reverted Traps

- Don't assume P2P or hardware multicast merely because two GPUs can be enumerated or because both advertise the same architecture.
- Don't use float equality for sentinels. An IEEE negative-zero sentinel is **not** a NaN (not-a-number) encoding; any reserved NaN also needs an explicit collision policy.
- Don't vary the sum order by rank or cast only remote values. Identical logits check a stronger invariant than merely seeing the same emitted token once.
- Don't replace general sampling with an argmax reduction or distribute an unreduced residual as if it were a complete row.

## Verification Contract

1. Measure median and tail latency with CUDA Graph replay at 32 KiB and sweep neighboring payloads, with and without direct peer access. Validate 20 µs PCIe / 10 µs NVSwitch as topology-specific goals, not assertions about all hosts.
2. Test negative zero, positive zero, subnormals, reserved patterns, wraparound, delayed consumers, and peer disappearance. Verify tagged payloads and teardown across 10,000 steps.
3. Check per-rank partial and router hashes under the same wire contract. Compare to a single-rank high-precision reference using the selected tolerance; BF16 communication need not be bit-identical to it.
4. Measure total fabric traffic and SM/copy-engine overlap; compare prefill and decode separately, including the cost of required downstream AllGather operations.
