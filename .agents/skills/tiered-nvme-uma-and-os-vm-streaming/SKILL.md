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

1. **Geometric Cold-Start Byte Ramp & `uzu` N-Gram Token-Chunk Ramp (`uzu stream.rs:207–246`)**:
   Fixed small reads (`16–64 KiB`) starve NVMe queue depth; fixed huge chunks (`64 MiB`) stall layer-0 / token-0 overlap. Grow transfer granularity geometrically by `11/5` (`2.2×`):
   $$c_0 = 256\text{ KiB}, \quad c_{i+1} = \min\!\left(C_{\max},\ \left\lfloor \frac{11}{5} \, c_i \right\rfloor_{\text{4K}}\right); \qquad \text{N-gram SSD lookup}: n_0 = 256\text{ tok},\ n_{i+1} = \left\lfloor \frac{11}{5} \, n_i \right\rfloor$$
   Cold-start byte ramps saturate `7+ GB/s` sequential NVMe by read `4`, while `uzu`'s `256, 563, 1239...` **token-chunk** ramp overlaps `55 µs/tok` QD64 SSD lookup (`F_NOCACHE=1, F_RDAHEAD=0`) behind `125 µs/tok` GPU prefill.

2. **Apple/APU UMA `<= 1.0×` CPU-Miss Law (`Opus B12, B58` — Verified `0.99×` on M4 Pro)**:
   On unified memory, GPU kernels, CPU SIMD miss-experts, and NVMe DMA share **one physical fabric** $\text{BW}_{\text{shared}}$ (with $\text{BW}_{\text{CPU}} \le \text{BW}_{\text{shared}}$):
   $$T_{\text{UMA}}(f_{\text{CPU}}) = \max\!\left(\frac{B_{\text{step}}}{\text{BW}_{\text{shared}}},\ \frac{f_{\text{CPU}} B_{\text{step}}}{\text{BW}_{\text{CPU}}},\ \frac{(1 - f_{\text{CPU}}) B_{\text{step}}}{\text{BW}_{\text{shared}}}\right) + t_{\text{sync}} \ge \frac{B_{\text{step}}}{\text{BW}_{\text{shared}}} \implies \text{Speedup} \le 1.0\times$$
   Moving memory-bound MoE decode experts onto UMA CPU cores **never beats `1.0×`** (`0.99×` measured on M4 Pro, vs `+90 GB/s` additive DDR5 on discrete PCIe x86)! Offload to CPU on UMA **only** when compute-bound or overlapping pure SSD latency.

3. **OS Page-Cache Bypass & macOS `F_NOCACHE` `pread` vs `mmap` Faults (`llama.cpp #34226`, `Strata`)**:
   $$\text{Enable Uncached Direct Pool } (\texttt{O\_DIRECT},\ \texttt{F\_NOCACHE} + \texttt{F\_RDAHEAD=0},\ \texttt{FILE\_FLAG\_NO\_BUFFERING}) \iff B_{\text{model}} > \frac{2}{3} \, M_{\text{free\_ram}}$$
   On macOS, `mmap` cold faults serialize at `QD=1` (`16 KiB` pages $\approx 0.25\text{ GB/s}$), and `MTLIOCommandQueue` is **`2–5×` slower** on small random expert reads (`uzu`); an 8-thread `pread` pool (`~1 MiB` chunks, `F_NOCACHE=1`) hits `~5.1 GB/s` (**`21×`** faster miss bandwidth, **`5.07×–7.43×`** decode in `llama.cpp #34226` `4f70dda5` and **`2.37×`** decode / **`3.5×`** PP in `Strata`).

## Step-by-Step Optimization Recipe

1. **Linux (`io_uring + O_DIRECT` + Zone Watermark + RADV Spill Guard)**:
   - Open shards with `O_DIRECT` (`4 KiB`-aligned offsets & pinned buffers) and submit `>= 1–8 MiB` coalesced reads via `io_uring` (`TensorFold #3667`: **7.4×** faster than strided `pread`).
   - Poll `/proc/zoneinfo` (`NR_FREE_PAGES` vs `high` watermark) before growing host pinned caches so Linux never enters synchronous `kswapd` direct reclaim.
   - On Linux AMD RADV (`Vulkan`), cap persistent VRAM pools at **`75%` of `VK_MEMORY_HEAP_DEVICE_LOCAL_BIT`** (`RADV TtmSpill` ramp guard) so TTM never silently migrates hot command-buffer BOs into system GTT.
2. **Windows Native & WSL2 (`IOCP` + WDDM `nvml` Clamp + Hysteresis)**:
   - Use `CreateFileW(..., FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED)` + `IOCP` completion rings for NVMe streaming (`Basalt`, `Magnitude`).
   - Query live free VRAM via **`nvmlDeviceGetMemoryInfo_v2` / `IDXGIAdapter3::QueryVideoMemoryInfo`** before every slab expansion (`Magnitude 1e5c83d5`) and maintain a `512 MiB` `WorkingSetLedger` safety margin (`Basalt #2115`) so WDDM never demotes CUDA pages to shared PCIe RAM.
   - **Under WSL2**: Store all GGUF/safetensors/prefix caches inside the native Linux `ext4.vhdx` filesystem (never `/mnt/c` `9P`/`drvfs`!), and **disable host-RAM KV streaming under WSL2** (`Strata`) where Hyper-V dynamic memory adds multi-ms page-pin stalls.
3. **macOS Apple Silicon (`F_NOCACHE` `pread` Pool + CLOCK/`FSR` Slots + Idle Keepalive + Xattr)**:
   - When `model > wired_budget`, **ban `mmap` expert faults and `MTLIOCommandQueue` random reads**: set `fcntl(fd, F_NOCACHE, 1)` and `fcntl(fd, F_RDAHEAD, 0)` and stream `~1 MiB` expert/PLE slices via a `QD >= 8` `pread` thread pool into pre-wired `MTLStorageModeShared` CLOCK / `FSR` ring slots (`llama.cpp #34226` **`5.07–7.43×`**, `Strata` **`2.37×`**, `TensorFold #3667` **`+84.8%` M6 FSR** & `#1462` **`+38.7%` M5 Max batched SSD PLE**).
   - Enable default-on idle residency keepalive (`Magnitude d21dd16` `100 ms` `MTLResidencySet` worker, `llama.cpp` `5 ms` tick + dummy blit, `TensorFold` **`15×` post-idle TTFT**) whenever resident Metal buffers exceed `50%` of RAM.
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
| `Magnitude` & `RustingStrata` | `1e5c83d5`, `d21dd16`, `.stratapc` | WDDM `nvml` lazy budget clamp + `100 ms` Metal residency worker + geometry-checked NVMe KV | Eliminates WDDM `10×` cliff & `78.9%` paused-decode drop; **59.4×** warm prefix TTFT |
| `Basalt` | `#2115`, `nvme_keepalive` | Windows `WorkingSetLedger` (`512 MiB` hysteresis) + APST keepalive + `IOCP` | Zero `VirtualLock` `30×` stalls; sub-ms Turn-N NVMe expert wake |
| `uzu` | `stream.rs:207–246` | `256 * 11/5` n-gram token-chunk SSD ramp (`F_NOCACHE=1, F_RDAHEAD=0`) + cold byte ramp | Overlaps `55 µs/tok` QD64 NVMe lookup behind `125 µs/tok` GPU prefill |
| `llama.cpp` & `TensorFold` | `#34226`, `#3667`, `#1462` | macOS `F_NOCACHE` `pread` MoE spill (`4f70dda5`) + `8 MiB` `io_uring` + `FSR`/SSD PLE | **5.07–7.43×** macOS MoE decode; **7.4×** Linux NVMe; **+84.8%** M6 FSR / **+38.7%** M5 PLE |
| `Strata` & `RustingStrata` | `F_NOCACHE` arena, `Pages::Drop` | macOS `pread` MoE arena (`0.99×` CPU-miss proof) + `2/3` RAM drop + WSL2 guard | **2.37×** M4 Pro MoE decode (`3.5×` PP); zero `kswapd` OOM / WSL2 balloon thrash |

## Anti-Patterns & Reverted Traps

- **Never combine Windows `BELOW_NORMAL_PRIORITY_CLASS` with heavy `VirtualLock` / `cuMemHostAlloc` pinning (`Basalt #2115`)**: Windows memory-manager priority inversion stalls page-locking threads by **`30×`**.
- **Never trust startup `cudaMemGetInfo` for the lifetime of a Windows WDDM process**: Desktop apps dynamically steal local VRAM; without live `nvml` / `QueryVideoMemoryInfo` clamping, WDDM silently pages hot weights across PCIe (`Magnitude 1e5c83d5`).
- **Never budget CPU + GPU bandwidth additively on UMA (`M-Ultra`, `Strix Halo`, `Spark`)**: Running `AVX-512`/`NEON` cold experts concurrently with bandwidth-saturated GPU decode slows GPU kernels 1-for-1 (`Opus B12`).
- **Never stream weights from `/mnt/c/...` inside WSL2**: `9P` filesystem translation caps throughput at `< 200–400 MB/s` with high host CPU overhead vs `5–12 GB/s` on native `ext4.vhdx`.

## Verification Contract

1. **Cold-Cache & Idle-Pause Turn Gate**: Benchmark Turn 1 after explicit OS page-cache flush *and* Turn 2 after a `3.0 s` idle sleep; assert `< 5%` TTFT/decode degradation after the `3.0 s` pause (validates macOS `100 ms` residency renewal & NVMe APST keepalive).
2. **Zero-Page-Fault / Zero-WDDM-Spill Telemetry Gate**: Assert `0` major OS page faults (`getrusage` / `WorkingSet`), `0` WDDM shared-VRAM demotions (`DXGI LocalUsage <= Budget`), and `>= 75%` raw `fio` sequential NVMe bandwidth during out-of-core streaming.
3. **Accuracy Gate**: Pass `lossless` tier in [`dual_accuracy_gate.py`](../../../skills/common/five-gate-verification-and-negative-results/scripts/dual_accuracy_gate.py) comparing out-of-core streamed weights/prefixes against fully resident in-VRAM execution.
