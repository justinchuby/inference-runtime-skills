---
name: tiered-nvme-uma-and-os-vm-streaming
description: Maximize out-of-core NVMe/RAM/VRAM streaming and eliminate OS virtual-memory stalls via geometric chunk ramps, io_uring/IOCP direct I/O, APST keepalives, WDDM/RADV/WSL2 budget clamps, macOS 100ms residency renewal, and UMA BW_shared pricing.
surprise_score: 8.9
surprise_tier: 4
effectiveness_score: 8.5
effectiveness_tier: 4
---

# Host OS, Storage I/O, UMA Contention & Virtual-Memory Streaming

## When to Use

Load this skill whenever weights, KV caches, persistent prefix super-blocks (`.stratapc` / scoped disk KV), or MoE experts stream across **NVMe SSD $\leftrightarrow$ Host DRAM $\leftrightarrow$ GPU/UMA** on Linux, Windows (WDDM & WSL2), or macOS:

- **First-token cold load or out-of-core MoE stalls** on small `4–8 KiB` reads, OS page-cache double-buffering (`kswapd` / Windows Standby thrash), or `15–50 ms` NVMe APST sleep wakeups between chat turns.
- **Windows WDDM silently pages CUDA allocations over PCIe (`10×` cliff)** when Windows DWM/browser claims `10–15%` of physical VRAM, or `BELOW_NORMAL_PRIORITY_CLASS` + `VirtualLock` triggers a `30×` kernel stall (`Basalt #2115`, `Magnitude 1e5c83d5`).
- **macOS Apple Silicon suffers `~1 s` latency spikes after short idle pauses** because XNU unwires idle `MTLResidencySet` pages (`Magnitude`), or multi-GB cache files trigger Time Machine / APFS swap amplification.
- **UMA / APU hybrid CPU+GPU+NVMe execution (`Strix Halo`, `M-Max/Ultra`, `DGX Spark`) misses additive `tok/s` targets** because all engines contend for a single physical memory bus $\text{BW}_{\text{shared}}$.

Deep-dive reference: [`references/os-io-vmm-and-residency-matrix.md`](references/os-io-vmm-and-residency-matrix.md), [`docs/cross-pollination/wave3-14-runtime-synthesis.md`](../../../docs/cross-pollination/wave3-14-runtime-synthesis.md), and [`beyond-sota-composites.md`](../../../skills/router/references/beyond-sota-composites.md).

## Quantitative Crossovers & Equations

1. **Geometric NVMe Chunk Ramp for Pipelined Cold Start (`uzu 256 KiB × 11/5`)**:
   Fixed small chunks (`64 KiB`) starve NVMe queue depth; fixed huge chunks (`64 MiB`) delay layer-0 compute start. Schedule read $i$ with geometric growth:
   $$c_0 = 256\text{ KiB}, \qquad c_{i+1} = \min\!\left(C_{\max},\ \left\lfloor \frac{11}{5} \, c_i \right\rfloor_{\text{4K}}\right), \quad C_{\max} \in [8\text{ MiB},\ 32\text{ MiB}]$$
   Layer 0 begins compute in `< 0.5 ms` while NVMe reaches peak `7+ GB/s` sequential bandwidth by read `4`.

2. **Shared-DRAM Bus Contention Law on UMA / APUs (`Opus B12`)**:
   On unified memory, GPU kernels, CPU SIMD miss-experts, and NVMe DMA share **one physical bus** $\text{BW}_{\text{shared}}$ (and buffered OS reads traverse DRAM `3×` vs `1×` DMA write + `1×` compute read for Direct I/O):
   $$T_{\text{step}}^{\text{UMA}} \ge \frac{B_{\text{GPU}} + B_{\text{KV}} + B_{\text{CPU\_miss}} + 2 \cdot B_{\text{NVMe\_direct}}}{\text{BW}_{\text{shared}}}$$
   Offloading experts to CPU on UMA **only wins when GPU compute/dispatch (not memory bandwidth!) is the bottleneck** or when it overlaps pure NVMe latency—never sum `BW_CPU + BW_GPU > BW_shared`!

3. **OS Page-Cache Drop Crossover (`RustingStrata Pages::Drop` × `llama.cpp #33698`)**:
   $$\text{Enable Direct / Uncached I/O } (\texttt{O\_DIRECT},\ \texttt{F\_NOCACHE},\ \texttt{FILE\_FLAG\_NO\_BUFFERING}) \iff B_{\text{model}} > \frac{2}{3} \, M_{\text{free\_ram}}$$
   Above $\frac{2}{3} M_{\text{free\_ram}}$, OS page cache cannot hold a full pass without evicting its own prefix (`0%` hit rate + `kswapd` CPU thrash).

## Step-by-Step Optimization Recipe

1. **Linux (`io_uring + O_DIRECT` + Zone Watermark + RADV Spill Guard)**:
   - Open shards with `O_DIRECT` (`4 KiB`-aligned offsets & pinned buffers) and submit `>= 1–8 MiB` coalesced reads via `io_uring` (`TensorFold #3667`: **7.4×** faster than strided `pread`).
   - Poll `/proc/zoneinfo` (`NR_FREE_PAGES` vs `high` watermark) before growing host pinned caches so Linux never enters synchronous `kswapd` direct reclaim.
   - On Linux AMD RADV (`Vulkan`), cap persistent VRAM pools at **`75%` of `VK_MEMORY_HEAP_DEVICE_LOCAL_BIT`** (`RADV TtmSpill` ramp guard) so TTM never silently migrates hot command-buffer BOs into system GTT.
2. **Windows Native & WSL2 (`IOCP` + WDDM `nvml` Clamp + Hysteresis)**:
   - Use `CreateFileW(..., FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED)` + `IOCP` completion rings for NVMe streaming (`Basalt`, `Magnitude`).
   - Query live free VRAM via **`nvmlDeviceGetMemoryInfo_v2` / `IDXGIAdapter3::QueryVideoMemoryInfo`** before every slab expansion (`Magnitude 1e5c83d5`) and maintain a `512 MiB` `WorkingSetLedger` safety margin (`Basalt #2115`) so WDDM never demotes CUDA pages to shared PCIe RAM.
   - **Under WSL2**: Store all GGUF/safetensors/prefix caches inside the native Linux `ext4.vhdx` filesystem (never `/mnt/c` `9P`/`drvfs`!), and **disable host-RAM KV streaming under WSL2** (`Strata`) where Hyper-V dynamic memory adds multi-ms page-pin stalls.
3. **macOS Apple Silicon (`F_NOCACHE` + 100 ms Residency Keepalive + Xattr)**:
   - Set `fcntl(fd, F_NOCACHE, 1)` when streaming out-of-core models > `2/3` RAM so Unified Memory isn't split 50/50 with dead Unified Buffer Cache copies.
   - Spawn a lightweight background thread calling `MTLResidencySet` commit/request every **`100 ms`** while a session is warm (`Magnitude`): XNU aggressively unwires idle GPU residency pages after `~1 s` of inter-turn user pause, causing `500–1,200 ms` re-fault spikes on the next keystroke!
   - Stamp generated `.stratapc` / NPU / KV cache directories with `setxattr(..., "com.apple.metadata:com_apple_backup_excludeItem", ...)` so `backupd` (Time Machine) and Spotlight (`mds`) never steal SSD bandwidth during inference.
4. **NVMe APST Autonomous Sleep Keepalive (`Basalt`)**:
   - Consumer PCIe Gen4/Gen5 SSDs drop into `APST PS3/PS4` deep sleep after `50–200 ms` idle, adding `15–50 ms` wake latency on the first out-of-core expert miss of a new turn. Issue one `4 KiB` direct read every `100 ms` while an interactive out-of-core session is active (stop immediately on session idle timeout).

### Reference Geometric Chunk Schedule, WDDM Budget Clamp & Keepalive Guards

```python
def geometric_nvme_chunks(total_bytes: int, c0: int = 262144, num: int = 11, den: int = 5, cmax: int = 16777216) -> list[int]:
    chunks, rem, cur = [], total_bytes, c0
    while rem > 0:
        step = min(rem, max(4096, (min(cur, cmax) // 4096) * 4096))
        chunks.append(step)
        rem -= step
        cur = (cur * num) // den
    return chunks


def wddm_safe_grow_bytes(nvml_free_bytes: int, safety_hysteresis_bytes: int = 512 * 1024 * 1024) -> int:
    """Magnitude 1e5c83d5 + Basalt #2115: never trust startup VRAM; clamp live WDDM budget."""
    return max(0, nvml_free_bytes - safety_hysteresis_bytes)
```

## Cross-Engine Evidence

| Runtime | Commit / PR | Mechanism | Measured Result |
| :--- | :--- | :--- | :--- |
| `Magnitude` & `RustingStrata` | `1e5c83d5`, macOS keepalive, `.stratapc` | WDDM `nvml` lazy budget clamp + `100 ms` Metal residency renewal + geometry-checked NVMe KV | Eliminates WDDM `10×` cliff & macOS `1 s` unwire spike; **59.4×** warm prefix TTFT |
| `Basalt` | `#2115`, `nvme_keepalive` | Windows `WorkingSetLedger` (`512 MiB` hysteresis) + APST keepalive + `IOCP` | Zero `VirtualLock` `30×` stalls; sub-ms Turn-N NVMe expert wake |
| `uzu` | `loader/geometric_ramp` | `256 KiB × (11/5)` geometric NVMe chunk ramp | Sub-ms layer-0 compute start + full sequential NVMe saturation |
| `TensorFold` & `llama.cpp` | `#3667`, `#33698` | `8 MiB` `io_uring` `O_DIRECT` + `>1.2×`/`>0.67×` RAM bypass | **7.4×** faster NVMe reads (`7.8 GB/s`); **+84.8%** SSD PLE decode |
| `Strata` & `RustingStrata` | `Pages::Drop`, WSL2 guard | `2/3` free-RAM page-cache drop + WSL2 RAM-KV stream disable | Prevents Linux `kswapd` OOM killer & WSL2 Hyper-V balloon thrash |

## Anti-Patterns & Reverted Traps

- **Never combine Windows `BELOW_NORMAL_PRIORITY_CLASS` with heavy `VirtualLock` / `cuMemHostAlloc` pinning (`Basalt #2115`)**: Windows memory-manager priority inversion stalls page-locking threads by **`30×`**.
- **Never trust startup `cudaMemGetInfo` for the lifetime of a Windows WDDM process**: Desktop apps dynamically steal local VRAM; without live `nvml` / `QueryVideoMemoryInfo` clamping, WDDM silently pages hot weights across PCIe (`Magnitude 1e5c83d5`).
- **Never budget CPU + GPU bandwidth additively on UMA (`M-Ultra`, `Strix Halo`, `Spark`)**: Running `AVX-512`/`NEON` cold experts concurrently with bandwidth-saturated GPU decode slows GPU kernels 1-for-1 (`Opus B12`).
- **Never stream weights from `/mnt/c/...` inside WSL2**: `9P` filesystem translation caps throughput at `< 200–400 MB/s` with high host CPU overhead vs `5–12 GB/s` on native `ext4.vhdx`.

## Verification Contract

1. **Cold-Cache & Idle-Pause Turn Gate**: Benchmark Turn 1 after explicit OS page-cache flush *and* Turn 2 after a `3.0 s` idle sleep; assert `< 5%` TTFT/decode degradation after the `3.0 s` pause (validates macOS `100 ms` residency renewal & NVMe APST keepalive).
2. **Zero-Page-Fault / Zero-WDDM-Spill Telemetry Gate**: Assert `0` major OS page faults (`getrusage` / `WorkingSet`), `0` WDDM shared-VRAM demotions (`DXGI LocalUsage <= Budget`), and `>= 75%` raw `fio` sequential NVMe bandwidth during out-of-core streaming.
3. **Accuracy Gate**: Pass `lossless` tier in [`dual_accuracy_gate.py`](../../../skills/common/five-gate-verification-and-negative-results/scripts/dual_accuracy_gate.py) comparing out-of-core streamed weights/prefixes against fully resident in-VRAM execution.
