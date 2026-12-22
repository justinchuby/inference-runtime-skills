# Reliable GenAI profiling, timing & benchmarking pitfalls playbook

Benchmarking LLM, VLM, and audio runtimes is uniquely treacherous. Asynchronous GPU/NPU command queues, `32–128 MiB` last-level caches (`L2`/`L3`/`SLC`), overlapping multi-stream graphs, boost-clock thermal decay, OS page caches, and closed-loop speculative controllers routinely manufacture **2×–1,000× phantom speedups** — or hide real wins behind **-6.7% serving regressions**.

Pair this playbook with [Inference runtime engineering checklists](README.md), [Novice GenAI Performance Primer](../../skills/router/references/genai-perf-primer-for-novices.md), [Hardware caching & alignment](hardware-caching-and-alignment.md), [Compiler & shader flags](compiler-and-shader-flags.md), and [Five-gate verification](../../skills/common/five-gate-verification-and-negative-results/SKILL.md).

---

## First principles: why naive timers lie in GenAI runtimes

```text
Host Thread:   [submit k0][submit k1][submit k2] ---> returns in ~12 us! (Pitfall 2a: timing host enqueue)
GPU Stream 0:        [====== k0 (60 us) ======]      [==== k2 (40 us) ====]
GPU Stream 1:                  [====== k1 (50 us) ======]                  (Pitfall 3: sum=150 us, union=125 us!)
Hardware LLC:  Iter 1..100 of 16 MiB weight stays in 64 MiB L2 -> 5 TB/s!  (Pitfall 1: cold 32-layer model gets 800 GB/s!)
```

Before trusting any speedup $> 1.015\times$, audit your harness against all **eight production pitfalls** below.

---

## Pitfall 1 · The warm-L2 / warm-SLC microbenchmark mirage (`TensorFold #1741`: `+35%` micro -> `-6.7%` serve!)

**What goes wrong:** A single transformer linear projection (`4096 × 4096` in `W4` or `FP16`) occupies `8–32 MiB`. Modern GPUs (`H100`/`B200`/`RTX 5090`) pack `50–128 MiB` of L2 cache, and Apple M-series SoCs pack `24–96 MiB` of System Level Cache (`SLC`). Timing one layer in a tight `for (int i = 0; i < 200; ++i)` loop pins 100% of the weight matrix inside L2/SLC at **`3–7 TB/s`**, whereas real decode streams `4–140 GiB` of distinct layers from cold DRAM at **`200–3,000 GB/s`**!
- **Real production reversal (`TensorFold #1741`):** Changing a tile cutoff at `M=64` won **2.6× (`+35%+`)** in a warm single-layer microbenchmark, but lost **-6.7%** in 16-stream end-to-end serving once 32+ layers evicted L2 every step.

**How to measure reliably:**
- [ ] **P1.1 · Enforce Cold Weight Rotation (`ROTATION_LAYERS`)** across $R$ distinct allocated weight buffers so total cycled bytes exceed **twice** the largest on-die cache (`L2` + `L3` + `SLC`):

```text
R >= max(4, ceil(2 * Bytes_LLC / Bytes_Operator_Weights))
```

  Example: on an `RTX 5090` (`96 MiB` L2) benchmarking an `8 MiB` `W4` projection, allocate $R = \lceil 192 / 8 \rceil = 24$ distinct weight buffers and index `weights[iter % R]`!
- [ ] **P1.2 · Separate cold-streaming vs. intentionally-hot benchmarks:** Only use warm-cache numbers for weights that stay physically pinned across steps in production (e.g., a tiny `4 MiB` router or explicitly L2-pinned shared expert).

---

## Pitfall 2 · Asynchronous queue timing illusions (enqueue-only vs. sync-in-loop poison)

GPU (`CUDA`, `HIP`, `Metal`, `Vulkan`, `WebGPU`) and NPU APIs are **asynchronous**: calling a kernel or `mx` op merely appends a descriptor to a host ring buffer. Novices fall into two opposite traps:

1. **Trap 2A — Under-synchronizing (measuring `~5 µs` host enqueue):** Wrapping `my_kernel<<<grid, block, 0, stream>>>()` or `out = model(x)` (in lazy `MLX`) with `std::chrono::steady_clock` / `time.perf_counter()` without awaiting device completion measures **CPU queue submission**, making a `15 ms` prefill look `3,000×` faster!
2. **Trap 2B — Over-synchronizing inside the token loop (`-10%` to `-30%` serving poison):** Putting `cudaDeviceSynchronize()`, `tensor.item()`, `MTLCommandBuffer.waitUntilCompleted()`, or `vkQueueWaitIdle()` **after every kernel or every decode step** destroys `1`-step-ahead async pipelining (`FutureMap`, `mx.async_eval`, `HandlesInput`, CUDA `PDL` tail/head overlap), injecting `10–40 µs` host wake-up bubbles that never exist in production!

```cpp
// CORRECT isolated GPU kernel timing (zero host sync inside the timed loop):
cudaEventRecord(start_evt, stream);
for (int i = 0; i < N_ITERS; ++i) {
    launch_kernel(weights[i % R], stream);   // cold-rotated, pipelined back-to-back!
}
cudaEventRecord(stop_evt, stream);
cudaEventSynchronize(stop_evt);              // ONE sync after all iterations finish!
cudaEventElapsedTime(&total_ms, start_evt, stop_evt);
```

- [ ] **P2.1 · Use hardware device timestamps for isolated kernels:** `cudaEventElapsedTime` / `hipEventElapsedTime`, Apple Metal `cmdBuf.GPUEndTime - cmdBuf.GPUStartTime` (available inside `addCompletedHandler`), and Vulkan `vkCmdWriteTimestamp`.
- [ ] **P2.2 · Keep async pipelining intact for E2E decode:** Synchronize once after warmup (`step 0..1`), then record wall-clock timestamps **only** as each committed token ID crosses the real streaming callback boundary.

---

## Pitfall 3 · Summing stream durations instead of taking the interval union (`AGENTS.md` Law 1)

**What goes wrong:** Modern runtimes overlap work across hardware queues: shared expert $\parallel$ routed MoE, GPU hits $\parallel$ CPU `AVX-512` MoE misses, H2D KV/expert prefetch $\parallel$ compute, and CUDA Programmatic Dependent Launch (`PDL`) overlapping Kernel $A$'s tail flush with Kernel $B$'s prologue.
- If Kernel $A$ runs on `[0, 6] µs` and Kernel $B$ runs on `[4, 8] µs` within a `10 µs` step, **summing durations gives `6 + 4 = 10 µs` (`100%` fake utilization)** — hiding the real `2 µs` (`20%`) idle gap on `[8, 10] µs` (or reporting `140%` utilization across 3 streams!).

- [ ] **P3.1 · Compute true device busy time via interval union:** Merge all overlapping `[t_start, t_end]` spans across compute streams first:

```text
T_busy        = length( union_i [t_start_i, t_end_i] )
Bubble_Share  = (T_wall - T_busy) / T_wall
```

- [ ] **P3.2 · Trace inside CUDA Graphs (`--cuda-graph-trace=node`):** Default `nsys` collapses an entire 500-node CUDA Graph into one opaque `cudaGraphLaunch` bar; pass `--cuda-graph-trace=node` so fork/join stream intervals inside the graph are visible.

---

## Pitfall 4 · Live multi-pass `ncu` replay OOM, hang & recurrent state corruption on UMA (`Thor`, `Spark`)

**What goes wrong:** To collect dozens of PMU hardware counters (`DRAM` sectors, `SM` pipe utilization, `L1`/`L2` hit rates, bank conflicts), NVIDIA Nsight Compute (`ncu --set full` / `--set detailed`) **snapshots writable device memory before a kernel and replays the kernel 10–40 times**, restoring memory before each pass.
- **UMA OOM / multi-hour hang:** On Unified Memory (`UMA`) systems (`Jetson Thor SM110`, `DGX Spark GB10 SM121`, `Jetson Orin`) holding a `30–90 GiB` model + KV cache in shared LPDDR5X, `ncu`'s memory backup **doubles physical RAM allocation**, triggering the Linux OOM-killer or swapping for hours!
- **In-place state corruption:** If replay mode fails to restore aliased views (`--replay-mode application` or custom VMM arenas), replaying an in-place **hybrid `GDN` / `Mamba2` recurrent state update** 20 times mutates the state into `NaN`s and alters every downstream router/speculative branch!

- [ ] **P4.1 · Never attach multi-pass `ncu` to a live full-model UMA engine:** Run **`nsys profile`** on full models to identify the top 3 bottleneck kernels and exact `(M, N, K, seq_len)` shapes, then profile those kernels under **`ncu` inside a standalone 1-layer C++/Python harness** (`< 2 GiB` footprint).

---

## Pitfall 5 · Thermal drift, boost-clock decay & one-way `A -> B` ordering bias

**What goes wrong:** Running `50` prompts on Baseline `A` starting from an idle `35 °C` GPU/CPU/SoC enjoys peak turbo clocks (`+15–25%` MHz) and `1×` DRAM refresh rate (`tREFI`). Immediately running `50` prompts on Candidate `B` at `82 °C` hits thermal/power throttling **and** `2×–4×` high-temperature HBM/LPDDR5X refresh stalls (`> 75–85 °C`), manufacturing a **`5–15%` fake regression**! Conversely, running `A` then `B` without cold-flushing OS caches gives `B` a warm page/shader cache advantage.

- [ ] **P5.1 · Lock clocks & power state on dedicated benchmark rigs** (and always log realized MHz + temperature in the Gate 5 receipt):
  - **NVIDIA GPU:** `sudo nvidia-smi -pm 1 && sudo nvidia-smi -lgc <base_clock>,<base_clock>` (reset afterward via `sudo nvidia-smi -rgc`).
  - **Linux x86/ARM CPU:** `sudo cpupower frequency-set -g performance` + pin physical cores (`taskset -c` / `numactl --cpunodebind=0 --membind=0`).
- [ ] **P5.2 · Run thermal pre-soak + interleaved `ABBA` (`A -> B -> B -> A`) subprocess rounds:** Warm the silicon for `15–30 s`, then run `>= 4–8` paired **`A1, B1, B2, A2`** rounds in fresh subprocesses. Linear thermal drift (`T(t) = T_0 + c*t`) cancels out identically between `mean(A1, A2)` and `mean(B1, B2)`! Require `speedup - 1.0 > alpha * sigma_paired` (`alpha = 8` in `TensorFold` or `95%` paired bootstrap CI `> 1.015x`).

---

## Pitfall 6 · Speculative controller & adaptive router coupling (`TensorFold #3305`: `+5.9%` verify -> `-3.2%` E2E!)

**What goes wrong:** Modern engines run closed-loop controllers: EMA survival gates (`spec_ema`) adjust speculative draft depth $m^*$, `DDTree` prunes trees by log-prob, and MoE `ClassLRU` / `s/B` arbiters resize caches based on miss latency.
- **Real production reversal (`TensorFold #3305`):** Speeding up the target verification kernel by **`+5.9%`** lowered the measured verify-to-draft cost ratio, causing the adaptive speculative controller to pick a wider/deeper draft tree whose lower marginal acceptance rate (`AL`) **reduced end-to-end committed `tok/s` by `-3.2%`!** Similarly, a `1-ULP` FP reorder can flip a near-tie MoE router token onto a cold NVMe expert.

- [ ] **P6.1 · Benchmark BOTH fixed-policy and closed-loop serving:** Run `(1)` fixed draft depth $m$ / deterministic routing to verify the raw kernel win, **and** `(2)` the live adaptive controller to verify end-to-end goodput (re-tuning controller cost constants if kernel ratios changed!).
- [ ] **P6.2 · Report ONLY committed target tokens per wall second (`goodput`):** Never report raw forward passes/s, drafted tokens/s, or padded batch rows/s (`M=16` padded with `15` dummy rows looks `10×` higher `FLOP/s` while delivering `1` useful token!).

---

## Pitfall 7 · Conflating `TTFT`, `TPOT` (`p50` vs `p99`), throughput & OS page-cache state (`llama.cpp #33490`)

Never collapse an inference run into a single "tokens/sec" number. Report five distinct numbers and lock OS cache state:

| Metric | Exact Start -> Stop Boundary | Classic Mistake to Avoid |
|---|---|---|
| **1. Cold Load / Init (`s`)** | Process start $\to$ model ready (first request accepted) | Hiding `40 s` NPU/CUDA/NIR shader compile or weight repack inside "warmup" |
| **2. `TTFT` (`ms`, `p50`/`p99`)** | Request arrival $\to$ **1st output token** emitted | Failing to state prefix-cache hit `%` (`0%` vs `95%`) or omitting image/audio encode |
| **3. `TPOT` / `ITL` (`ms/tok`, `p50`/`p99`)** | Token `1` $\to$ Token `N` divided by `N - 1` (`step >= 2`) | Averaging `TTFT` or step-0 CUDA-Graph capture into `TPOT`; hiding `p99` stalls behind mean |
| **4. SLO Goodput (`tok/s`)** | Committed output `tok/s` satisfying `TTFT` & `TPOT p99` SLOs | Reporting unconstrained `c=256` batch throughput where `TPOT` degrades to `500 ms/tok` |
| **5. Peak / Backed Memory (`GiB`)** | Peak physical RSS + device HBM/UMA + DMA-BUF high-water | Measuring steady-state VRAM while ignoring a `2.5×` startup repack spike that OOMs edge devices |

- [ ] **P7.1 · Explicitly control and label Cold vs. Warm OS Page Cache (`llama.cpp #33490`):** Running an `mmap` or NVMe MoE benchmark twice in a row serves Run 2 from **RAM page cache (`50–200 GB/s`)** instead of NVMe (`3–7 GB/s`)! In `llama.cpp #33490`, switching load/I/O paths delivered a **2.69× cold-cache speedup** alongside a **0.52× warm-cache regression**. Flush caches before every cold trial (`sync && echo 3 | sudo tee /proc/sys/vm/drop_caches` on Linux; `sudo purge` on macOS) and record **both** cohorts.
- [ ] **P7.2 · Label the source and denominator of streamed throughput:** Prefer engine timings and committed token counts. Final usage can correct client token estimates, but not the timing of individual tokens in coalesced chunks. State the prefix-cache hit count, keep aggregate throughput over one wall interval separate from per-request decode and peak-window rate, and label request-to-first-output estimates as client-side. See the [Nibbler App benchmark audit](../forensics/nibbler-app.md#separate-engine-timings-from-client-estimates).

---

## Pitfall 8 · Lazy evaluation, hidden compile caches, spin-wait CPU% & `smaps` stalls

- [ ] **P8.1 · Force evaluation at outer benchmark boundaries in lazy frameworks (`MLX`):** In `MLX`, `y = mx.matmul(a, b)` only builds a graph node; always call `mx.eval(y)` before starting **and** before stopping the outer wall timer (never inside inner layer loops where `mx.async_eval` overlaps steps).
- [ ] **P8.2 · Isolate persistent shader/graph caches (`CUDA_CACHE_PATH`, Metal/QNN/OpenVINO caches):** Point compiler cache env vars to a fresh `mktemp -d` directory when measuring cold-start compilation, and a pre-populated directory when measuring warm restart.
- [ ] **P8.3 · Never confuse spin-wait polling (`200 µs` Vulkan/OpenMP/NCCL spin) with CPU compute saturation (`llama.cpp #32378`):** `top` reporting `1,600%` CPU during GPU decode often reflects worker threads spinning in `PAUSE`/`YIELD` barriers (`#32378`). Check `perf stat -e cycles,instructions` (`IPC < 0.15` = spin wait, not SIMD math!).
- [ ] **P8.4 · Never poll `/proc/<pid>/smaps` inside timed loops on Linux/Android:** Reading `smaps` acquires `mmap_lock` across tens of thousands of VMAs (`20–100 ms` jitter!) and still misses `PFNMAP` NPU / DMA-BUF memory (`LiteRT-LM`). Sample `/proc/<pid>/statm` + `/sys/kernel/dmabuf/buffers` **before and after** timed runs.

---

## Copy-paste interval-union, Metal GPU timestamp & `ABBA` harness snippets

```python
# 1. Interval-Union Device Busy Time (AGENTS.md Law 1 — never sum overlapping streams!):
def interval_union_us(spans_us: list[tuple[float, float]]) -> float:
    if not spans_us:
        return 0.0
    ordered = sorted((min(s, e), max(s, e)) for s, e in spans_us if e > s)
    cur_s, cur_e = ordered[0]
    busy = 0.0
    for s, e in ordered[1:]:
        if s <= cur_e:
            cur_e = max(cur_e, e)
        else:
            busy += cur_e - cur_s
            cur_s, cur_e = s, e
    return busy + (cur_e - cur_s)

# 2. Drift-Canceling Interleaved ABBA Evaluator (Pitfall 5):
def abba_verdict(rounds: list[tuple[float, float, float, float]], alpha: float = 8.0) -> dict:
    """Each item is (A1_ms, B1_ms, B2_ms, A2_ms) from fresh subprocesses."""
    a_means = [0.5 * (a1 + a2) for a1, _, _, a2 in rounds]
    b_means = [0.5 * (b1 + b2) for _, b1, b2, _ in rounds]
    ratios = [a / b for a, b in zip(a_means, b_means)]
    mean_speedup = sum(ratios) / len(ratios)
    variance = sum((r - mean_speedup) ** 2 for r in ratios) / max(1, len(ratios) - 1)
    sigma_mean = (variance ** 0.5) / (len(ratios) ** 0.5)
    return {
        "speedup_x": round(mean_speedup, 4),
        "noise_floor_x": round(alpha * sigma_mean, 4),
        "pass": (mean_speedup - 1.0) > max(0.015, alpha * sigma_mean),
    }
```

```objc
// 3. Apple Metal Zero-Bubble Hardware Timestamp Recording (Pitfall 2 — no waitUntilCompleted in loop!):
id<MTLCommandBuffer> cmd = [queue commandBuffer];
[cmd addCompletedHandler:^(id<MTLCommandBuffer> cb) {
    double gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;  // pure hardware execution span
    record_gpu_span_ms(gpu_ms);
}];
// Encode cold-rotated kernels, then [cmd commit]; keep CPU queuing step t+1!
```

---

## Copy-paste 10-step reliable benchmarking protocol

1. **Quiesce & lock hardware:** Stop background browsers/containers, lock GPU/CPU clocks (`nvidia-smi -lgc`, `cpupower -g performance`), verify starting die/DRAM temp `< 50 °C`, and pin NUMA/CCD affinity.
2. **Verify Gate 1 binary contract first:** Confirm expected ISA/SASS (`sm_100a`/`sm_120a`, `EVEX`, `NAX`, `0` register spills, `ACQBULK` PDL order, and fused op counts) — never benchmark a silent fallback!
3. **Verify Gate 3 numerical parity first:** Run teacher-forced cosine, norm-ratio, and `p99` KL (`dual_accuracy_gate.py`) — skipped/NaN work is infinitely fast and 100% invalid.
4. **Set cold vs. warm OS & LLC state explicitly:** Flush `/proc/sys/vm/drop_caches` / `purge` for cold I/O tests; allocate $R \ge \max(4, \lceil 2 C_{\text{LLC}}/B_{\text{op}}\rceil)$ weight replicas for isolated microbenchmarks.
5. **Warm up steady-state pipelines (`2–5` untimed steps) + thermal pre-soak (`15 s`):** Let JIT, CUDA Graph capture, and `MTLResidencySet` wiring finish before starting `TPOT` timers (time them separately under Cold Init!).
6. **Capture E2E timeline with low-overhead system tracers (NOT multi-pass `ncu`):**

```bash
# NVIDIA CUDA (expands CUDA Graph nodes for true stream interval union):
nsys profile --trace=cuda,nvtx,osrt --cuda-graph-trace=node -o trace_b1 ./run_bench

# Apple Silicon Metal (hardware timeline + SLC/DRAM counters):
xcrun xctrace record --template 'Metal System Trace' --launch -- ./run_bench

# Linux x86-64 / ARM64 CPU (IPC spin check + cache/TLB miss rates):
perf stat -e cycles,instructions,L1-dcache-load-misses,LLC-load-misses,dTLB-load-misses ./run_bench

# AMD ROCm (HIP + HSA hardware dispatch intervals in Perfetto .pftrace):
rocprofv3 --hip-trace --kernel-trace --output-format pftrace -d ./roc_out -- ./run_bench
```

7. **Compute interval-union busy time & bottleneck class:** Measure $\|\bigcup_i [t_{s,i}, t_{e,i}]\|$ vs. `T_wall` (`python scripts/route.py`).
8. **Deep-dive top-1 kernel in an isolated 1-layer fixture (UMA-safe `< 2 GiB`):**

```bash
ncu --set full --target-processes all -k regex:my_kernel -o kernel_audit ./one_layer_fixture
```

9. **Run `>= 4–8` interleaved `ABBA` subprocess rounds:** Measure both fixed-controller and live adaptive-controller goodput (`committed target tok/s`, `TTFT p50/p99`, `TPOT p50/p99`, peak physical memory).
10. **Archive the Gate 5 receipt:** Record commit SHA, compiler flags, driver, device clocks/temps, prompt/seed hashes, cold/warm `ABBA` medians + paired variance, and accuracy metrics.

---

## Pre-publish benchmark sanity checklist

- [ ] Did `ROTATION_LAYERS` exceed `2 × Bytes_LLC` (`L2` / `L3` / `SLC`), or was single-layer L2 warmth intentional and labeled?
- [ ] Were zero `cudaDeviceSynchronize()` / `.item()` / `waitUntilCompleted()` calls added inside the timed decode loop?
- [ ] Was multi-stream busy time computed via **interval union** rather than summed kernel durations?
- [ ] Were clocks locked (or logged alongside start/end die & DRAM temperatures) across `>= 4` **`ABBA`** rounds?
- [ ] Were both fixed-depth and closed-loop speculative/router modes checked, reporting **committed target `tok/s`**?
- [ ] Were `Cold Init`, `TTFT`, `TPOT (step >= 2, p50 & p99)`, `SLO Goodput`, and `Cold vs Warm OS Page Cache` reported separately?
