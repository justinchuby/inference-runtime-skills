# Elastic VMM Layouts & Marginal `s/B` Shadow-Pricing Matrix (14 Runtimes)

## 1. Cross-Engine Memory Arbitration Comparison

| Engine | Physical Granule | Competing Consumers | Virtual-Memory Primitive | Key Invariant |
| :--- | :--- | :--- | :--- | :--- |
| `Magnitude` | `64 MiB` slab | `ExpertBank`, `ActiveKV`, `PrefixCache`, `Staging` | `ServingHeap` unified slab broker | KKT marginal `s/B` shadow price + observed-turn KV reserve (`#389`) |
| `Strata` | `2 MiB` page | `ActiveKV` <-> cold GPU MoE expert slots | CUDA `cuMemMap` / HIP `hipMemMap` (`KvElastic`) | Loan unused KV VMM to MoE cache; reclaim `2 MiB` pages as context grows (`5.27–6.78×`) |
| `Basalt` | `2 MiB` granule (`16 B` cells) | Multi-slot `PooledKv` + 3-tier VRAM/RAM/NVMe MoE | Side-by-side all-layer `cuMemMap` + `WorkingSetLedger` | `1` granule backs ~`1,365–2,048` positions across all layers; `0 B` unmapped idle slots |
| `vLLM` | Block-aligned VMM chunk | `ExtensibleKVCache` vs graph workspace | `cuMemAddressReserve` + post-capture `cuMemMap` (`#56492`) | Preserves static KV base pointer across CUDA Graph replays |
| `uzu` | `16 KiB` / `64 KiB` sparse page | Sparse KV + Metal 4 placement buffers | `MTLHeapType::Placement` sparse page mappings | Eliminates physical UMA commitment for unvisited context capacity |
| `SGLang` | Page-aligned token block | `HiRadixCache` (VRAM <-> NUMA DRAM <-> NVMe/NIXL) | Cost-aware `TLRU` + quadratic `StateCost` | Prices linear-attention / hybrid checkpoints by $O(\text{gap}^2)$ replay cost |

## 2. Why Per-Layer VMM Fails (The `PooledKv` Granule Law)

CUDA and HIP VMM APIs enforce a minimum `2 MiB` physical allocation granule (`CU_MEM_ALLOC_GRANULARITY_MINIMUM`).
- **Naive per-layer VMM**: $L_{\text{attn}} = 60$ layers $\times 2$ (`K`, `V`) $\times 2\text{ MiB} = 240\text{ MiB}$ physical floor *per sequence slot*, wasting `40×–64×` memory on short prompts or `NVFP4`/`K8V4` (`920 B/tok` across all layers in `Basalt`).
- **Side-by-side `PooledKv` (`Basalt kv_pool.cu`)**: Store position $p$'s cells for all layers contiguously or in layer-striped rows inside a single pooled `2 MiB` granule. Growing context by `+1,024` tokens maps `1` shared `2 MiB` granule instead of `120` separate granules.

## 3. Marginal `s/B` Derivation for Elastic Consumers

For a request horizon of $H$ decode steps and turn rate $\rho$ turns/sec:
1. **Expert Slot $e$ (`B_exp` bytes)**:
   $$\mu_{\text{expert}}(e) = \frac{H \cdot p_{\text{route}}(e) \cdot (\tau_{\text{pcie\_or\_cpu}} - \tau_{\text{hbm}})}{B_{\text{exp}}}$$
2. **Prefix Block $c$ (`B_pref` bytes, length $L_c$ tokens)**:
   $$\mu_{\text{prefix}}(c) = \frac{p_{\text{hit}}(c \mid \text{horizon}) \cdot T_{\text{prefill}}(L_c)}{B_{\text{pref}}}$$
3. **Speculative Draft Workspace (`B_draft` bytes)**:
   $$\mu_{\text{draft}} = \frac{H \cdot \max(0,\ T_{\text{target\_1tok}} - T_{\text{spec\_step}} / \text{AL})}{B_{\text{draft}}}$$
