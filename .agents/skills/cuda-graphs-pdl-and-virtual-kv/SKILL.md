---
name: cuda-graphs-pdl-and-virtual-kv
description: Eliminate CUDA launch latency, PDL memory-ordering races, graph-instantiation stalls, and KV fragmentation via 512-node chunked CUDA Graphs, PTX/SASS __restrict__ + SM100 GDC audits, cuMemMap virtual KV pools, and <16KB host-pinned metadata isolation.
surprise_score: 9.6
surprise_tier: 4
effectiveness_score: 7.1
effectiveness_tier: 3
---

# CUDA Graphs, Programmatic Dependent Launch (PDL) & Virtual KV Pools

## When to Use

Load this skill whenever capturing CUDA Graphs, enabling Hopper/Blackwell Programmatic Dependent Launch (`PDL` / `griddepcontrol`), managing paged/contiguous KV pools, or debugging intermittent GPU silent data corruption / faults (complements [liveness-safe-graph-fusion-and-arenas](../../../skills/common/liveness-safe-graph-fusion-and-arenas/SKILL.md)):

- **Intermittent `NaN`s or stale activations under PDL (`cudaLaunchAttributeProgrammaticStreamSerialization`)** on `SM90`/`SM100`/`SM120`.
- **`cudaGraphInstantiate` takes seconds or adds `170+ µs` host launch overhead** on deep MoE / hybrid graphs (`> 1,000` nodes).
- **Growing KV caches invalidate captured CUDA Graph pointers** or OOM due to physical fragmentation across variable-length layers.
- **`cudaMallocAsync` slows down small host/device metadata updates** or `cudaErrorIllegalAddress` hides the true faulting kernel behind CUDA Graph launch frames.

Deep-dive reference: [references/pdl-graphs-and-vmm-patterns.md](references/pdl-graphs-and-vmm-patterns.md), [docs/forensics/tensorfold.md](../../../docs/forensics/tensorfold.md), and [docs/forensics/sota-ecosystem.md](../../../docs/forensics/sota-ecosystem.md).

## Quantitative Crossovers & Equations

1. **Chunked CUDA Graph Node Sweet Spot (`TensorFold #3335`)**:
   $$\text{Optimal Nodes per } \texttt{cudaGraphExec\_t} \approx 512 \quad (\text{linked from a dummy empty-kernel root node}).$$
   Monolithic multi-thousand-node graphs suffer quadratic driver topological validation and `~173 µs` launch serialization; `512`-node sub-graphs cut host launch wall time by **`-173 µs/step` (`+11.1%` 2-stream tok/s)**.

2. **PDL Tail-FlushOverlap Gain vs The Two Silent Ordering Traps**:
   Overlapping producer kernel $K_1$'s epilogue (`cudaTriggerProgrammaticLaunchCompletion` / `griddepcontrol.launch_dependents`) with consumer $K_2$'s prologue (`griddepcontrol.wait`) saves `2–6 µs` per kernel boundary (**+8–18% small-batch decode**), **ONLY IF BOTH** invariants hold:
   - **Trap A (`__restrict__` Constant-Cache Hoisting, `TensorFold #3652`)**: Marking a PDL-waited global input pointer `const T* __restrict__` causes `ptxas` to emit `ld.global.nc` (`LDG.E.CONSTANT`), which hardware **hoists above `griddepcontrol.wait`**, reading stale L1/constant data before $K_1$ writes!
   - **Trap B (`SM100` Silent No-Op Macro, `FlashInfer #2716, #2780`)**: Calling `cutlass::arch::wait_on_dependent_grids()` without `-DCUTLASS_ENABLE_GDC_FOR_SM100=1` compiles to **zero PTX instructions** on Blackwell!

3. **Small-Allocation `cudaMallocAsync` Threshold (`llama.cpp #2725` / `TRT-Edge`)**:
   Use `cudaMallocAsync` for dynamic workspace tensors `>= 16 KB` (**7.9×** faster on `GB10`), but isolate `< 16 KB` metadata (`seq_lens`, RoPE cos/sin offsets, routing counters) into a **persistent pre-allocated pinned/device slab**.

## Step-by-Step Optimization Recipe

1. **Audit every PDL-enabled kernel at BOTH PTX and final `cuobjdump` SASS (`Basalt check_pdl_order.py` / `Opus G4`)**:
   ```bash
   python skills/platforms/cuda-nvidia/cuda-graphs-pdl-and-virtual-kv/scripts/audit_ptx_pdl_and_spills.py \
     --input build/fused_norm_gemv.sass --require-pdl-wait
   ```
   - PTX-only inspection is **insufficient**: `ptxas` instruction scheduling can still hoist parameter-bank pointer loads (`c[0x0][0x160]`) and dependent `LDG.E` / `LDG.E.CONSTANT` reads **above** `ACQBULK` (`griddepcontrol.wait`)! Strip `__restrict__` / `__ldg()` from PDL-waited buffers, pass `-DCUTLASS_ENABLE_GDC_FOR_SM100=1` on Blackwell, and run `audit_ptx_pdl_and_spills.py` on `cuobjdump --dump-sass` output (`--allow-param-offset` for static weight pointers only).
2. **Capture Leak-Free, Pointer-Stable, 512-Node Chunked CUDA Graphs**:
   - **Always run 1 eager warmup pass before `cudaStreamBeginCapture`** (`TRT-Edge 471d34d6`, `vLLM`) so cuBLAS/TRT/JIT lazy workspace allocations never get trapped inside the graph.
   - Key the graph cache on `(bucket_M, tensor_base_ptrs_hash, tp_rank)` and update scalar/pointer launch tables via mapped device buffers (`SGLang #32219`).
   - Partition graphs exceeding `512` kernels into `512`-node `cudaGraphExec_t` chunks, each anchored by a 0-work dummy root node (`TensorFold #3335`) to bypass driver multi-root topological sort stalls.
   - Share **one** activation scratch arena across dual prefill + decode execution contexts (`TRT-Edge 0ce6ce25`: `-35–45%` runtime scratch VRAM).
3. **Eliminate KV Pointer Invalidation via `cuMemMap` Virtual Memory (`vLLM #56492`, `llama.cpp VMM`)**:
   - Reserve a contiguous virtual address range (`cuMemAddressReserve`) at max context / max batch capacity **once before graph capture** so captured KV base pointers never change.
   - Map/unmap `2 MiB` physical granules (`cuMemCreate` + `cuMemMap` + `cuMemSetAccess`) dynamically as sequences grow, compact `<think>` blocks, or flex VRAM toward MoE expert slots!
4. **Diagnose Graph Faults Deterministically (`TensorFold` `LD_PRELOAD` Interposer)**:
   - When debugging `cudaErrorIllegalAddress` inside CUDA Graphs, intercept `cuLaunchKernel` / `cudaGraphLaunch` to inject a post-node device latch counter writing the exact `node_idx` before faulting.

### Reference PDL-Safe Kernel Signature & `cuMemMap` Elastic KV

```cpp
// CORRECT PDL consumer: NO `__restrict__` on `producer_out`, explicit GDC wait BEFORE first load!
__global__ void pdl_consumer_gemv(
    const half* producer_out,            // NEVER `const half* __restrict__` -> prevents ld.global.nc hoist!
    const uint4* __restrict__ weights,   // Read-only static weights ARE safe for __restrict__ / LDG.CONSTANT
    half* out, int K) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  cudaGridDependencySynchronize();       // Emits `griddepcontrol.wait;` — verify via audit_ptx_pdl_and_spills.py
#endif
  float acc = 0.0f;
  for (int k = threadIdx.x; k < K; k += blockDim.x) acc += __half2float(producer_out[k]);
  if (threadIdx.x == 0) out[blockIdx.x] = __float2half(acc);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}
```

## Cross-Engine Evidence

| Runtime | Commit / PR | Mechanism | Measured Result |
| :--- | :--- | :--- | :--- |
| `TensorFold` | `#3652`, `#3335` | Strip `__restrict__` SASS PDL gate + `512`-node dummy-root graphs | Zero silent PDL races; **-173 µs/step (`+11.1%` 2-stream tok/s)** |
| `FlashInfer` | `#2716`, `#2780` | `-DCUTLASS_ENABLE_GDC_FOR_SM100=1` PTX audit across Blackwell ops | Restores true `griddepcontrol.wait` synchronization on `B200`/`GB300` |
| `vLLM` | `#56492`, `#25266` | `cuMemMap` virtual KV pool + persistent NumPy block-table diffs | Elastic pause/resume/offload with **zero CUDA Graph recapture** |
| `TensorRT-Edge-LLM` | `471d34d6`, `0ce6ce25` | Pre-capture eager warmup + `(shape, ptr)` key + shared dual-context scratch | Zero-malloc decode + **-35–45%** runtime workspace VRAM |
| `llama.cpp` | `#2725` (`mlx-core`), VMM | `cudaMallocAsync` pool (`>=16 KB`) + virtual memory KV growth | **7.9×** faster unified/C2C stepping on `DGX Spark GB10` |

## Anti-Patterns & Reverted Traps

- **`const half* __restrict__` or `__ldg()` on PDL-synchronized buffers (`TensorFold #3652`)**: Hardware constant-cache prefetcher bypasses `griddepcontrol.wait` and silently reads previous-step activations.
- **Capturing `cudaMalloc` / cuBLAS lazy workspace init inside `cudaStreamBeginCapture` (`TRT-Edge`)**: Pins transient multi-hundred-MB workspaces forever or fails graph capture.
- **Re-capturing CUDA Graphs when KV cache grows or defragments (`vLLM #56492`)**: Stalls serving by hundreds of milliseconds; reserve VA space once with `cuMemAddressReserve`.

## Verification Contract

1. Run `python skills/platforms/cuda-nvidia/cuda-graphs-pdl-and-virtual-kv/scripts/audit_ptx_pdl_and_spills.py --self-test`.
2. Audit every compiled PTX/SASS artifact for `0` spill bytes, presence of `griddepcontrol.wait` on PDL consumers, and `0` `ld.global.nc` / `LDG.E.CONSTANT` instructions preceding `griddepcontrol.wait`.
3. Stress-test 10,000 back-to-back PDL graph replays Poison-filling scratch buffers between rounds and asserting bit-identical outputs (`token_sha256`).
