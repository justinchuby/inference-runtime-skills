# Host OS Direct I/O, Residency Renewal & WDDM/WSL2/UMA Reference Matrix

## 1. Per-OS Streaming & Virtual-Memory Contract

| OS / Environment | Unbuffered NVMe Primitive | Residency / Pinning Primitive | Critical Budget & Anti-Stall Guard |
| :--- | :--- | :--- | :--- |
| **Linux (Native)** | `open(..., O_DIRECT)` + `io_uring` (`>= 1–8 MiB` aligned) | `cuMemHostAlloc` / `madvise(MADV_DONTNEED)` after repack | Poll `/proc/zoneinfo` `high` watermark; cap RADV Vulkan local heap at `75%` (`TtmSpill`) |
| **Windows (WDDM)** | `FILE_FLAG_NO_BUFFERING \| FILE_FLAG_OVERLAPPED` + `IOCP` | `VirtualAlloc` + `512 MiB` `WorkingSetLedger` (`Basalt #2115`) | Live `nvml` / `IDXGIAdapter3::QueryVideoMemoryInfo` clamp (`Magnitude 1e5c83d5`); **never** pair `BELOW_NORMAL` priority + `VirtualLock` |
| **WSL2 (Hyper-V)** | `O_DIRECT` + `io_uring` on **native `ext4.vhdx` only** | Keep hot KV quantized in VRAM (`k8v4`/`seal4`) | Ban `/mnt/c` `9P` weight streaming; disable host-RAM KV streaming (`Strata`) |
| **macOS (Apple Silicon)** | `fcntl(fd, F_NOCACHE, 1)` + `F_RDAHEAD=0` + `QD>=8` `pread` pool (`5.07–7.43×` `#34226`, `2.37×` `Strata`; avoid `MTLIO` `2–5×` slower on small random reads) | First-fit `<= 32` `MTLResidencySet` + default-on keepalive (`Magnitude d21dd16` `100 ms`, `llama.cpp` `5 ms`, `TensorFold` `15×`) + CLOCK/`FSR` slots (`+84.8%`) | Exclude cache dirs from Time Machine (`com_apple_backup_excludeItem`), monitor `sysctl vm.swapusage`, & use `256 * 11/5` token-chunk ramp (`uzu stream.rs`) |

## 2. UMA Shared-Bus Accounting (`Opus B12, B58`)

On discrete PCIe systems (`RTX 5090 + Dual-Channel DDR5`), GPU HBM (`1,792 GB/s`) and CPU DDR5 (`90 GB/s`) are physically disjoint buses: running cold MoE experts on CPU adds `+90 GB/s` of parallel weight bandwidth (`Strata`, `llama.cpp` hybrid CPU+GPU expert cache split).
On **UMA systems** (`Apple M4 Max 546 GB/s`, `AMD Strix Halo 256 GB/s`, `DGX Spark GB10 273 GB/s`), CPU cores, GPU SMs/CUs, and NVMe DMA engines share **one memory controller**:
- Moving memory-bound MoE experts onto UMA CPU cores yields **$\le 1.0\times$ speedup** (`0.99×` measured on M4 Pro, `Strata`) because $\text{BW}_{\text{CPU}} \le \text{BW}_{\text{shared}}$; CPU execution helps **only** when compute-bound or overlapping pure SSD latency.
