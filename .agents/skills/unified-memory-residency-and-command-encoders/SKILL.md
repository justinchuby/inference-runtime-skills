---
name: unified-memory-residency-and-command-encoders
description: Prevent 56x macOS Metal residency thrashing on 100-400+ GB models via <=32 sharded MTLResidencySets, run persistent untracked concurrent command encoders under the 500K descriptor cap, wake host threads with ARM64 LDAXR/WFE, and scale multi-Mac clusters over Thunderbolt 5 RDMA (jaccl).
surprise_score: 9.2
surprise_tier: 4
effectiveness_score: 8.4
effectiveness_tier: 4
---

# Apple Unified Memory Residency, Command Encoders & Thunderbolt 5 RDMA

## When to Use

Load this skill whenever optimizing memory residency, Metal command encoding, host wakeup latency, or multi-Mac distributed inference on macOS / iOS (`M1–M5`, `Mac Studio` clusters; complements [liveness-safe-graph-fusion-and-arenas](../../../skills/common/liveness-safe-graph-fusion-and-arenas/SKILL.md) and [zero-bubble-async-pipeline-and-sampling](../../../skills/common/zero-bubble-async-pipeline-and-sampling/SKILL.md)):

- **Catastrophic `-98%` throughput collapse (`21.96 -> 0.39 tok/s`)** when a large MoE/dense model (`100–400+ GB`) approaches `iogpu.wired_limit_mb`.
- **CPU encoding overhead or `MTLCommandBuffer` gaps** across 60–100 transformer layers, or crashes hitting Metal's `500,000` resource-descriptor limit.
- **`150–400 µs` XNU thread wakeup latency** per decode step on iPhone / iPad / Mac.
- **Multi-Mac Tensor/Expert Parallelism over Thunderbolt 5 (`80 Gb/s`)** stalls on TCP/IP sockets (`> 250 µs`) or QoS scheduling jitter.

Deep-dive reference: [references/metal-residency-encoder-and-tb5-matrix.md](references/metal-residency-encoder-and-tb5-matrix.md), [docs/forensics/mlx-core.md](../../../docs/forensics/mlx-core.md), and [docs/cross-pollination/attention-uma-and-register-diet.md](../../../docs/cross-pollination/attention-uma-and-register-diet.md).

## Quantitative Crossovers & Equations

1. **The Sharded `MTLResidencySet` Law (`mlx-core #4211, #4883`)**:
   macOS evicts `MTLResidencySet`s **all-or-nothing**. Putting `305 GB` into **1 monolithic residency set** on a `512 GB` Mac (`wired_limit ~ 384 GB`) triggers whole-set paging storms (`0.39 tok/s`). Sharding dynamic allocations across $S$ sets obeys:
   $$S \le 32 \quad \text{and} \quad \text{Bytes}(\text{Set}_i) \le 0.05 \cdot \text{RecommendedMaxWorkingSetSize}$$
   - Restores **`0.39 -> 21.96 tok/s` (`56.3×` speedup!)** while staying under macOS's `32`-residency-set per-command-queue hardware cap.
   - **Strict exclusion**: **NEVER add `mmap` (`newBufferWithBytesNoCopy`) read-only weight buffers to `MTLResidencySet`s** (`#4883`).

2. **Persistent `MTLComputeCommandEncoder` Hazard & Descriptor Caps (`mlx-core #3381`, `llama.cpp`)**:
   - Keeping **one persistent `MTLDispatchTypeConcurrent` encoder** open across an entire forward pass avoids `100+` encoder start/end boundaries per token.
   - Flush/split command buffers cleanly before cumulative bound buffer descriptors reach **`450,000` (hard Metal driver ceiling: `500,000`)**.

3. **Thunderbolt 5 RDMA (`jaccl`) vs TCP Crossover (`mlx-core #3927, #4824`)**:
   Direct TB5 Unconnected (`UC`) Queue-Pair RDMA (`ibv_post_send` ring over 1–2 cables/peer) cuts `AllReduce`/`AllToAll` latency from `~300 µs` (TCP) to **`~10–25 µs`**, unlocking **linear 2–4 Mac Studio TP/EP decode scaling**.

## Step-by-Step Optimization Recipe

1. **Shard Dynamic Metal Allocations (`<= 32` Sets) + 100 ms Renewal Thread + Metal 4 Sparse Heaps**:
   - Hash/round-robin dynamic KV & scratch buffers across `N_sets <= 32` (`<= 4–5%` working set each, `mlx-core #4211`), **exclude `mmap` (`bytesNoCopy`) weights** (`#4883`), and synchronize all queues before `set_wired_limit(0)` (`mlx-lm a72e31d`).
   - **100 ms Idle-Unwire Renewal (`Magnitude`)**: Spawn a lightweight background thread calling `requestResidency()` every **`100 ms`** — macOS silently unwires idle residency sets after `~1 s` between chat turns, causing a catastrophic multi-second page-in stall on the next prompt!
   - **Metal 4 Sparse KV & `COMPRESSION_LZMESH` (`uzu`)**: Sub-allocate KV from `MTLHeapType::Placement` sparse pages (`updateMappings`), and serialize compiled `.metallib` archives with Apple's native **`COMPRESSION_LZMESH` (`0x804`)** (`~40%` smaller than LZ4 + hardware-accelerated decode).
2. **Untracked Single-Encoder Forward Pass (`RangeSet<u64>`) + 64-Node Barrier Reorder (`uzu`, `llama.cpp`)**:
   - Allocate tensors with `MTLHazardTrackingModeUntracked`; on Metal 4 (`MTL4ComputeCommandEncoder`), track exact byte intervals via **`RangeSet<u64>`** (`intraPassBarrier(Stages::DISPATCH, Stages::DISPATCH)`) to record the **entire forward pass in 1 encoder** (`uzu`).
   - Perform a **64-node bounded greedy topological lookahead** (`llama.cpp ggml-metal-ops.cpp:5879`) pulling barrier-free independent ops forward before emitting a `memoryBarrier` (**cuts barriers per token by `30–50%`**!).
3. **Avoid `waitUntilCompleted` P$\to$E Core Demotion via ARM64 `LDAXR` / `WFE` (`LiteRT-LM 39889f6f`)**:
   - Blocking in `[cmdBuf waitUntilCompleted]` puts the thread to sleep in XNU, causing iOS/macOS **CLPC scheduler to demote the decode thread from P-cores to E-cores** on wakeup (`150–400 µs` penalty)! Instead, signal an atomic flag + `__sev()` inside `addCompletedHandler:` and wait via userspace `LDAXR` + `WFE` + `CLREX` (**+15–25%** decode tok/s).
4. **Configure Multi-Mac Thunderbolt 5 `jaccl` RDMA (`mlx-core #3927, #4824`)**:
   - Pin communication and coordinator threads to **`QOS_CLASS_USER_INTERACTIVE`** (`pthread_set_qos_class_self_np`) so macOS never demotes RDMA pollers to E-cores (`#4824`).
   - Pre-register pinned symmetric ring buffers (`ibv_reg_mr`), stripe across dual TB5 cables where cabled, and enforce symmetric `T_wire` rounding before MoE routers.

### Reference Sharded Residency Allocator & Untracked Barrier Tracker

```cpp
// 1. Shard dynamic Metal buffers across <= 32 residency sets (exclude mmap bytesNoCopy!)
size_t pick_residency_shard(size_t alloc_index, size_t max_sets = 32) {
  return alloc_index % max_sets; // Each shard <= 4-5% of device.recommendedMaxWorkingSetSize
}

// 2. Minimal-barrier untracked concurrent MTLComputeCommandEncoder state machine
void bind_and_barrier_if_hazard(id<MTLComputeCommandEncoder> enc,
                                const std::span<void*> inputs, const std::span<void*> outputs,
                                std::unordered_set<void*>& reads, std::unordered_set<void*>& writes) {
  bool hazard = false;
  for (void* r : inputs)  if (writes.count(r)) hazard = true;
  for (void* w : outputs) if (writes.count(w) || reads.count(w)) hazard = true;
  if (hazard) {
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    reads.clear();
    writes.clear();
  }
  reads.insert(inputs.begin(), inputs.end());
  writes.insert(outputs.begin(), outputs.end());
}
```

## Cross-Engine Evidence

| Runtime | Commit / PR | Mechanism | Measured Result |
| :--- | :--- | :--- | :--- |
| `mlx-core` | `#4211`, `#4883` | `<=32`-shard `MTLResidencySet` + `mmap` exclusion | **56.3×** recovery (`0.39 -> 21.96 tok/s`) on 305 GB model |
| `mlx-core` & `llama.cpp` | `#3381`, `ggml-metal` | Untracked buffers + persistent concurrent encoder + `memoryBarrier` | Eliminates `100+` encoder transitions & CPU driver mutexes/tok |
| `LiteRT-LM` | `39889f6f` | `addCompletedHandler` + `__sev()` + ARM64 `LDAXR/WFE` wait | **+15–25%** decode tok/s on iPhone/Mac |
| `mlx-core` & `mlx-lm` | `#3927`, `#4824`, `a72e31d` | TB5 `jaccl` UC RDMA + `USER_INTERACTIVE` QoS + wired teardown sync | Sub-25 µs multi-Mac collectives + zero exit hangs |

## Anti-Patterns & Reverted Traps

- **Putting all buffers into a single `MTLResidencySet` (`mlx-core #4211`)**: One byte over `iogpu.wired_limit_mb` triggers catastrophic whole-model page-out/page-in thrashing.
- **Adding `mmap` (`bytesNoCopy`) weight buffers into `MTLResidencySet` (`mlx-core #4883`)**: Fights the macOS unified buffer cache and degrades multi-hundred-GB model throughput.
- **Shrinking or zeroing the Metal wired-memory limit while async `MTLCommandBuffer`s are still in flight (`mlx-lm a72e31d`)**: Triggers IOGPU driver stalls or crashes; always synchronize command queues before releasing residency sets or lowering wired caps.
- **Unbounded dispatches in a single `MTLCommandBuffer` on giant prefill graphs**: Exceeding `500,000` resource bindings aborts command submission; flush at `~450,000`.

## Verification Contract

1. Test a model consuming `75–85%` of physical Mac RAM across 64 decode steps and verify `vm_stat` `pageins == 0` after warmup and steady tok/s within `5%` of peak memory bandwidth.
2. Run `MTL_DEBUG_LAYER=1` on a 16-step decode and prefill pass confirming `0` untracked hazard violations and `< 450,000` descriptors per `MTLCommandBuffer`.
