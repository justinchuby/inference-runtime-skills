# Mobile & PC NPU Disaggregation & Zero-Copy Buffer Matrix

Distilled from [docs/forensics/litert-lm.md](../../../../../docs/forensics/litert-lm.md), [docs/forensics/sota-ecosystem.md](../../../../../docs/forensics/sota-ecosystem.md), and [docs/cross-pollination/cold-start-npu-disaggregation-and-sampling.md](../../../../../docs/cross-pollination/cold-start-npu-disaggregation-and-sampling.md).

## 1. Vendor NPU Hardware & Zero-Copy Integration Table

| NPU Target | SDK / Delegate | Preferred Quant Format | Weight Sharing API | Zero-Copy KV / Embedding Handle |
| :--- | :--- | :--- | :--- | :--- |
| **Qualcomm Hexagon HTP** (`SD 8 Gen 3 / Elite`) | QNN HTP (`LiteRT` / `ExecuTorch`) | `SpinQuant 8da4w` / `LPBQ` / `W4A16` | QNN Multi-Graph Context Weight Sharing | Android `AHardwareBuffer` $\leftrightarrow$ `rpcmem` `dmabuf_fd` |
| **MediaTek APU** (`Dimensity 9300/9400`) | NeuroPilot (`Neuron`) | Asymmetric `W4A8` / `W4A16` | Shared compiled `dla` weight buffer | `AHardwareBuffer` / `DMA-BUF` |
| **Intel Core Ultra (`Xe2` Lunar Lake / Arrow Lake)** | OpenVINO NPU (`NPUW`) | Channelwise/Groupwise `INT4` (`i4`) | `ov::intel_npu::NPUW_WEIGHTS_BANK` | Level-Zero / OpenCL USM shared host/device handle |
| **Apple Neural Engine (`ANE`)** | CoreML / BNNS | `palettized 4-bit` / `W8A8` | Multi-function `.mlmodelc` (`macOS 15+` / `iOS 18+`) | `IOSurfaceRef` $\leftrightarrow$ `[MTLDevice newBufferWithIOSurface:]` (Use for ViT/Audio/Prefill; **NOT column-split decode!**) |
