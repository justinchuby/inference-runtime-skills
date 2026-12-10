# Multi-GPU Collective Transport & Symmetric Wire Reference Matrix

Distilled from [docs/cross-pollination/quantization-graph-fusion-and-collectives.md](../../../../../docs/cross-pollination/quantization-graph-fusion-and-collectives.md) and [docs/forensics/tensorfold.md](../../../../../docs/forensics/tensorfold.md).

## 1. Transport Selection by Interconnect & Message Size

| Interconnect | Small Decode (`<= 256 KB`) | Medium Verify (`256 KB – 2 MB`) | Large Prefill (`> 2 MB`) |
| :--- | :--- | :--- | :--- |
| **NVSwitch (`H100/B200/GB200`)** | 1-shot `multimem.ld_reduce` + `multimem.st` + Lamport sentinel (`4–8 µs`) | 2-shot `multimem` Reduce-Scatter + AllGather | NCCL NVLS Tree / MoE Row Reduce-Scatter (`-41%` bytes) |
| **PCIe Gen4/5 with P2P BAR1** | 64B cache-line sequence-tagged BAR1 puts (`8–18 µs`) | 2-stage P2P Reduce-Scatter + AllGather | 4-chunk Copy-Engine DMA ring + Row Reduce-Scatter |
| **PCIe without P2P (IOMMU on)** | Pinned NUMA-local 64B tagged host ring + `200 µs` spin | 4-chunk overlapped `DtoH` + `HtoD` Copy-Engine ring (`#3125`) | 4-chunk `1–4 MiB` Copy-Engine ring |
| **200/400 GbE RoCE (`ConnectX-7`)** | Fused GEMM-epilogue IBGDA/UCX per-tile RDMA `put_nbi` (`TRT-Edge 5136119f`) | Per-`block_m` atomic SBO tile streaming (`SGLang #9660`) |NCCL IB Ring/Tree + SBO overlap |
