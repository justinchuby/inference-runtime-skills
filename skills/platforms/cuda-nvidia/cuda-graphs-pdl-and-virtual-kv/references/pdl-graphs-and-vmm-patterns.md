# CUDA Graph Chunking, PDL Memory-Ordering & `cuMemMap` Reference

Distilled from [docs/forensics/tensorfold.md](../../../../../docs/forensics/tensorfold.md), [docs/forensics/sota-ecosystem.md](../../../../../docs/forensics/sota-ecosystem.md), and [docs/forensics/tensorrt-edge-llm.md](../../../../../docs/forensics/tensorrt-edge-llm.md).

## 1. PDL (`griddepcontrol`) Audit Rules

| Pattern | PTX / SASS Signature | Status | Fix |
| :--- | :--- | :--- | :--- |
| Missing `CUTLASS_ENABLE_GDC_FOR_SM100=1` | Zero `griddepcontrol.wait` in PTX despite C++ call | **FATAL RACE** | Define `-DCUTLASS_ENABLE_GDC_FOR_SM100=1` in NVCC flags |
| `const T* __restrict__` on producer output | `ld.global.nc.*` (PTX) or `LDG.E.CONSTANT` (SASS) before `griddepcontrol.wait` | **FATAL RACE** | Remove `__restrict__` / `__ldg` on cross-kernel mutable buffers |
| Read-only model weights | `ld.global.nc.*` on immutable weight pointer | **SAFE** | Weights never mutate between launches; keep `__restrict__` on weights only |
| Consumer reads producerSMEM/global after `wait` | `griddepcontrol.wait;` precedes all `ld.global` on mutable params | **SAFE** | Verified by `audit_ptx_pdl_and_spills.py` |

## 2. Elastic `cuMemMap` Virtual KV Lifecycle (`vLLM #56492`)

1. **Init (Once before CUDA Graph Capture)**: `cuMemAddressReserve(&kv_va_base, max_virtual_bytes, 2ULL << 20, 0, 0)`. Capture all decode/verify CUDA Graphs against `kv_va_base`!
2. **Grow on Demand**: Allocate `2 MiB` physical chunk `cuMemCreate(&handle, 2ULL << 20, &prop, 0)` $\to$ `cuMemMap(kv_va_base + offset, 2ULL << 20, 0, handle, 0)` $\to$ `cuMemSetAccess(...)`.
3. **Shrink / `<think>` Drop / MoE Flex**: `cuMemUnmap(kv_va_base + offset, 2ULL << 20)` $\to$ `cuMemRelease(handle)` — zero pointer changes, zero graph re-instantiation!
