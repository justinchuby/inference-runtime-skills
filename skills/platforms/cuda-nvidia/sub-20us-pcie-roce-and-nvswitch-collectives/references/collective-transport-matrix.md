# Collective transport, ordering, and bandwidth cookbook

The [skill](../SKILL.md) routes by payload, topology, numerical semantics, and progress guarantees.
Tensor parallelism (TP) splits model tensors; expert parallelism (EP) moves work to the ranks owning selected mixture-of-experts (MoE) weights.
AllReduce returns the complete sum everywhere. ReduceScatter returns distinct pieces of the sum; AllGather replicates pieces without adding.
Context in every benchmark matters: rank count, hardware topology, payload size, completion scope, and which baseline was timed.

## 1. Transport and launch matrix

| Transport | Small decode or verify | Large prefill | Requalify when |
|---|---|---|---|
| NVSwitch, Hopper/Blackwell where available | Multicast memory, one-shot NVLink Scalable Hierarchical Aggregation and Reduction Protocol (NVLS); 4–8 µs case | Two-shot ReduceScatter/AllGather; compare library ring/tree | Mapping/access requirements, peer count, driver, overlap |
| PCI Express (PCIe) with peer-to-peer (P2P) | Tagged cache-line publication with peer-mapped buffers, 8–18 µs cases | Copy-engine pipeline or native P2P ring | Interconnect generation, peer routes, bridge and device ordering |
| PCIe without P2P | Host-mapped pinned staging, system-scoped tokens (`#22299`) | Four chunks with device-to-host and host-to-device asynchronous copy | Host atomics/mapping support, memory locality, cross-socket traffic |
| ConnectX-7, 200 or 400 GbE | Fused projection + communication or registered device-initiated signaling | NCCL ring/tree or tiled Single-Batch Overlap (SBO) | Link count, queue depth, network configuration, rank agreement |

CUDA streams order operations within a rank, not between ranks. Device reachability doesn't imply CPU/GPU atomics on a mapped page are supported.
Check the full distance matrix and `cudaDeviceCanAccessPeer`; validate actual mapped buffers for remote access. The Base Address Register (BAR) aperture is not always available for arbitrary P2P.
If an Input/Output Memory Management Unit (IOMMU) or the device prevents P2P, keep host-staged fallback. Do not require an OS security policy change.

### Fit a crossover

At BF16 (bfloat16: 16 bits), bytes are $2MH$ for rows $M$ and hidden width $H$. At $M=8,H=8192$, that's 128 KiB.
For transport A and B fit $T_A=\alpha_A+b/\beta_A$ and $T_B=\alpha_B+b/\beta_B$ using a warmed sweep.
The predicted crossover is $(\alpha_B-\alpha_A)/(1/\beta_A-1/\beta_B)$ where the estimate is positive and the linear model fits.
Latency example: at 160 collectives, reducing 100 µs to 14 µs cuts 13.76 ms of communication if there is no overlap.
Throughput example: a 200 gigabit/s Ethernet link is 25 GB/s line rate; 2 MiB already takes at least 84 µs of pure serialization on one such link.
Begin comparing one-shot vs two-shot around 256 KiB (TP4) or 512 KiB (TP8) on the cited NVSwitch paths, not as hardware limits.
Include downlink and uplink bytes and actual phase barriers in traces; message bytes alone are not bus traffic.

## 2. Two-tier PCIe implementation

### Small decode: persistent data path and a separate epoch

In llama.cpp `#22299` (`f3c3e0e9a`), eight resident cooperative thread arrays (CTAs) amortize launches and handle low payloads, including pinned host staging without P2P.
Choose the number of blocks with occupancy and lane partitioning; don't let persistent polling starve producers or other local streams.
Convert partials to a common wire type, pad to the required vectorization, and place a naturally aligned 32-bit step token on a 64-byte cache-line-aligned slot.
Do not treat “64 bytes” as proof of atomic whole-line publication. If combining payload and tag in a packet (e.g. 60+4 bytes), prove visibility independently.
One publisher must observe completion of **all** the writes it is publishing. Per-thread store order alone cannot release-publish other blocks' unfinished payloads.

```text
select a ring slot whose prior epoch has been acknowledged by all readers
write BF16 payload shards; join writers for that slot
publisher: st.release.sys.global.u32(epoch, step)
receiver:  repeat ld.acquire.sys.global.u32(epoch) until matches step or timeout
            back off with __nanosleep(100), then load payload
sum all ranks in fixed rank order in FP32, including own BF16 partial
publish receiver acknowledgment before slot reuse
```

`.sys` scopes synchronization to the system; `.u32` denotes an unsigned 32-bit value. `__nanosleep(100)` requests short 100-ns-scale backoff, not exact delay.
Make data/epoch scopes match memory kind and fabric; a pinned host page is not necessarily a coherent multicast buffer.
Compare expected step modulo the declared sequence space; maintain finite in-flight depth and handle wrap/teardown without mistaking a stale generation for a new one.
Bound timeouts, publish rank/epoch context, and abort on peer failure rather than reading a stale payload or leaving a graph hung.

### Large prefill: four-chunk copy-engine ring

Prepare four bounded staging regions with host memory pinned on the non-uniform memory access (NUMA) node closest to the sending/receiving GPUs.
Use copy-engine `cudaMemcpyAsync` rather than occupying streaming multiprocessors (SMs) with PCIe loads for large copies.
After the device-to-host completion, submit the host-to-device copy; reduce only after receiver completion. Protect reuse through an event/acknowledgment.
Overlap chunk $i+1$ transfer with chunk $i$ reduce and later local General Matrix Multiply (GEMM), with explicit lifetime edges.
Sweep payload and chunk sizes, including 1–4 MiB chunks where applicable. Too-small chunks introduce more launches, and too-large chunks delay the first ready tile.
`#22299` reports up to +15.6% overall and +13.5–17.5% at prefill microbatches 64–256 in its tests; TensorFold `#2279/#3125` documents tagged lines and staged transport separately.
Graph-capture all stages only when peer pointers, queues, and buffer lifetimes meet the graph contract.

## 3. NVSwitch and the Lamport poll

`multimem.ld_reduce` loads/reduces multicast-mapped replicas; `multimem.st` replicates stores; `multimem.red` can reduce into linked locations for collective signaling.
These operations require compatible architectures, mappings, ordering and registration. Pick one-shot for small messages, two-shot for bandwidth and larger ranks.
FlashInfer `#9389` used NVLS `multimem.red` for a barrier instead of an $O(R)$ per-peer atomic loop.
The small-payload vLLM Lamport path (`mnnvl_lamport.cuh`) rotates three workspaces: write one stage, read it when ready, clear a retired stage in parallel.
The initial `-0.0` empty encoding is `0x80000000` in FP32 and `0x8000` in FP16/BF16; those are not NaN (not-a-number) values.
Institute of Electrical and Electronics Engineers (IEEE) 754 defines `-0.0 == +0.0` as true. Flush-to-Zero (FTZ) can make a negative subnormal appear as `-0.0` to float comparison.
Exact integer equality distinguishes positive zero and subnormals from the sentinel; legitimate negative zero is still a collision unless encoded specially.

```text
encode_word(x):
  bits = bitcast_unsigned(x)
  return +zero_bits if bits == minus_zero_bits else bits
is_empty(word):
  return integer_bits(word) == minus_zero_bits
```

Canonicalize signed zero only where the consuming numerical code doesn't depend on its sign; otherwise keep a sidecar epoch.
A reserved NaN payload works only if every producer/consumer honors a collision policy and preserves its bits. A sidecar epoch has no float-payload collision at all.
Test positive zero, legitimate negative zero, minimum subnormals of both signs, NaNs, exactly equal logits, ring wrap, and FTZ-on fast code.
Always validate read-after-write/reuse ordering in addition to the comparison. Bitwise equality is not a fence.

## 4. RoCE, rank-to-rank overlap, and persistent execution

Remote Direct Memory Access (RDMA) over Converged Ethernet (RoCE) lets the network adapter move registered buffers.
ConnectX-7 receipts include 200 GbE dual Spark; qualify 400 GbE separately. Distinguish link bandwidth from PCIe and peer registration bandwidth.
TensorRT-Edge `2add2e29` / `f98267ff` packages row-sharded NVFP4 output/down projections with stream-ordered NCCL `AllReduce` in `FusedNvfp4GemmAllReducePlugin`.
Use capture-assigned workspace, rank-neutral weight-layout recipes, and an inline identity path for TP=1. A graph-capturable plugin is not proof of device-issued RDMA.
InfiniBand GPU Direct Async (IBGDA) and NCCL GPU-Initiated Networking (GIN) are alternative device-driven transport layers; verify registered buffers and network support.
FlashInfer `#6346`: same-node Load/Store Accessible (LSA) peer operations and cross-node GIN put+signal in one persistent MegaMoE kernel.
The 48% MoE layer latency reduction is vLLM `#62603`'s 8×B200 receipt for the persistent design; not a universal uplift for a 200 GbE link.
SGLang `#9660` delivers Single-Batch Overlap via per-`block_m` (row-tile) atomics: signal a finished down-projection tile, then combine it while later GEMM work remains.
Make tile signals epoch-scoped, memory ordered, and tied to the exact buffers registered to the network.
Guard bounded progress and compare against a conventional communication stream at every crossover; more persistent work can hurt if blocking prevents producers from launching.

## 5. Reduce count and preserve deterministic routing

For each token, round local partial via the same BF16/FP16 `T_wire` as remote values and sum in the same fixed rank order in FP32.
For BF16 near 1.0, `1.001` rounds to `1.0`. Naively keeping `1.001` on its originating rank and sending `1.0` to peers creates asymmetric router logits.
The router must agree across **all** ranks for the combination of tie-breaks, expert IDs and token offsets. “Same token emitted” is not a full agreement diagnostic.
Check shared expert placement: local routed and local shared contributions may combine into one all-reduction only if they have matching shard semantics (`llama.cpp #26490`: 3→2).
Row ReduceScatter retains only this rank's rows so normalization/router/shared-expert work can consume them locally. Measure any later re-gather.
TensorFold `#2977`: 5.81→3.43 MiB/token (−41% traffic), +26.5–33.9% cold prefill on TP=2.
For a pure greedy vocabulary head, compute shard-local `(max, global_token_id)`, then reduce that pair using stable ties; don't gather an entire `[batch,vocab]` matrix.
TensorFold `b00f466b1`: two vocab halves, pair reduced remotely, +5.22% decode in the cited model. General sampling needs more than a local maximum.

## 6. Implementation worksheet

### Message contracts and accounting

| Field | Example | Review question |
|---|---|---|
| Participation | Participants `0..R-1` | Are initialization, timeout, and collective order identical everywhere? |
| Logical length | $M H$ elements | Is the padding zeroed or ignored identically? |
| Wire representation | BF16 rounded to nearest, ties to even | Is the local partial passed through exactly the same conversion? |
| Epoch slot | `step` plus slot owner and ack generation | Is every receiving rank finished before clear/reuse? |
| Reduction order | Ranks `0..R-1` | Do ties, NaNs, signed zeros and casts obey the consumer contract? |
| Topology signature | GPU identities, link, peer mapping, NUMA node | Could a launch choose a different route from the one measured? |

At $R=4$ and 128 KiB/rank, a conventional ring sends roughly $2 (R-1) B/R = 192$ KiB per rank, receives the same, and incurs $2(R-1)$ phases.
A replicated one-shot path trades additional bytes for fewer phases; use it for latency, not automatically for throughput.
A 32 KiB BF16 payload plus an independent tag cache line is not “32 KiB total” on the wire. Include headers, cache traffic, clears and acknowledgments when possible.
Two copy engines do not guarantee simultaneous opposite-direction copies, especially on shared bridges. Use completion timestamps on staged chunks.
An internal host-polled transport can use spin-then-block when the system supports it; it does not change collective correctness.
TensorFold `#2971`: 50 µs polling intervals for 50 ms then blocking improved four-stream decode +3.7–4.7% in one control-socket scenario.
In a separate Vulkan receipt, a 200 µs bounded spin before `SYNC_FD` (sync-file descriptor) sleep raised throughput +54% (`llama.cpp #34027`); not a GPU polling recipe.

### Black-box and component tests

1. Hold tensor elements fixed; compare one-shot and two-shot with the same warm destination and synchronization contract.
2. Verify all branches select the same protocol; avoid one rank entering a fallback while others still enter the fast path.
3. Delay the sender between writes and signaling, and separately delay the receiver after reading the signal. The first exposes missing release; the second exposes premature reuse.
4. Put `-0.0` and subnormals in every vector lane, including any last partial cache line. Check both raw outputs and normal consumer behavior.
5. Test varying `M` and hidden width so the last shard is partial, including noncontiguous output strides at the fused epilogue.
6. Drop one worker mid-step in a test harness; require bounded failure reporting on every rank instead of infinite polling.
7. Compare router masks and sorted `(token, expert)` assignment pairs using adversarial tied logits before testing long decode.
8. Time communication both isolated and under GEMM. Cheaper isolated latency can slow the real graph when persistent blocks compete for SMs.
9. Exercise the TP=1 fast path as a true identity: no network registration or extra collective launches.
10. Rotate physically independent payload buffers and test steady cache behavior instead of repeatedly copying the same small address.

### Choosing between fewer phases and less traffic

If layers can preserve a row shard across normalization, router, and expert work, compare ReduceScatter plus the eventual re-gather against one early AllReduce.
At small decode batch, splitting rows can strand most ranks; the geometry and following dependency graph matter more than the isolated byte saving.
For expert overlap, expose tile-ready and combine completion times per layer. Shared-expert local combination must not add its contribution twice when a branch is replicated.
For vocabulary readout, test negative values, ties across shards, and inactive vocabulary padding; global IDs, not local offsets, decide ties.
When timings disagree, inspect queue/copy occupancy, graph replay boundaries and host scheduling first. Don't justify an alternate transport only by its advertised peak.

## 7. Bring-up checklist and source map

1. Establish eager and graph-captured latency surfaces per topology/rank count; compare at 32 KiB and at the real decode and prefill sizes.
2. Verify monotonic step agreement and fallback before reporting a performance number.
3. Use a stress run with randomized arrival order, delayed acknowledgments, non-finite sentinels, and timeout injection.
4. Report end-to-end speed, total fabric bytes, per-message median/tail and actual overlap, not just ideal `α` or raw link bandwidth.
5. Sources: [llama.cpp](../../../../../docs/forensics/llama-cpp.md), [TensorFold](../../../../../docs/forensics/tensorfold.md), [TensorRT-Edge](../../../../../docs/forensics/tensorrt-edge-llm.md), [ecosystem](../../../../../docs/forensics/sota-ecosystem.md), [collectives synthesis](../../../../../docs/cross-pollination/quantization-graph-fusion-and-collectives.md), and [Lamport source baseline](../../../../../docs/forensics/tip-of-main-silent-baselines.md).
