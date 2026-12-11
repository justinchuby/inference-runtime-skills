# Hardware-aware caching, alignment & memory-layout playbook

Two kernels can execute the **exact same math (`FLOPs`)** on the **exact same logical weight bytes** and still differ by **2× to 32×** in wall-clock speed. When an algorithm or quantization format ports cleanly on paper yet underperforms on real silicon, the culprit is almost always **physical memory geometry**: sector coalescing, plane alignment, SRAM bank swizzling, cache set-associativity, TLB page granules, or coherence-line false sharing.

Pair this playbook with [Inference runtime engineering checklists](README.md), [Novice GenAI Performance Primer](../../skills/router/references/genai-perf-primer-for-novices.md), [Compiler & shader flags](compiler-and-shader-flags.md), and [Profiling & timing pitfalls](profiling-and-timing-pitfalls.md).

---

## First principles: memory moves in fixed-size bricks, never bytes

Hardware memory controllers, caches, and DMA engines never transfer arbitrary byte slices. Every read or write snaps to a power-of-two physical brick:

```text
Physical Bytes Transferred = (Unique Hardware Sectors Touched) * Sector_Size
Read Amplification Factor  = Physical Bytes Transferred / Useful Logical Bytes  (ideal = 1.0x)
```

| Hierarchy Level | NVIDIA Hopper / Blackwell | Apple Silicon (`M1–M5`) | x86-64 (`SPR`/`Zen 4–5`) | AMD `RDNA3.5/4` & `CDNA3/4` |
|---|---|---|---|---|
| **Vector load instruction** | `16 B` (`ld.global.v4` / `LDG.E.128`) | `16 B` (`ulong2` / `float4`) | `64 B` (`VMOVDQA64` `ZMM` / `AMX` row) | `16 B` (`buffer_load_dwordx4`) |
| **DRAM / L1 sector** | **`32 B`** sector (`128 B` 4-sector L1 line) | **`64 B`** L1 line (`>=64 B` bypass unit) | **`64 B`** L1D / L2 / L3 cache line | **`64 B`** L1 / GL2 sector (`128 B` line) |
| **Coherence / atomics granule** | `128 B` L2 line (`64 B` PCIe token) | **`128 B`** fabric / L2 coherence line | **`64 B`** (`128 B` adjacent-line prefetcher) | **`64 B`–`128 B`** GL2 coherence granule |
| **Shared SRAM banks** | `32` banks × `4 B` (`128 B` stripe) | `32` banks × `4 B` (`128 B` threadgroup) | N/A (`32–48 KiB` 8/12-way L1D) | `32` banks × `4 B` (`LDS` `128 B` stripe) |
| **Async bulk tensor DMA** | **`>= 2,048 B`** inner `TMA` box (`128 B` base) | Metal 4 `MPP` tensor / `16 B` plane | `AMX` `TILELOADDT1` (`64 B` stride) | `CDNA` async LDS (`16 B`–`128 B`) |
| **VM / TLB / Direct-I/O page** | `2 MiB` VMM (`cuMemCreate`); `4 KiB` `O_DIRECT` | **`16 KiB`** OS VM page; `256 KiB` Metal heap | `4 KiB` base / **`2 MiB`** hugepage; `4 KiB` I/O | `2 MiB` HIP VMM; `4 KiB` `O_DIRECT` |

**Worked amplification example:** Suppose 32 threads in a CUDA warp each need one `4 B` (`FP32`) value (`32 × 4 B = 128 B` logical).
- **Contiguous (`thread i` reads `base + 4*i`):** touches `4` adjacent `32 B` sectors = **`128 B` physical (`1.0×` ideal)**.
- **Strided (`thread i` reads `base + 1024*i`):** touches `32` separate `32 B` sectors = **`1,024 B` physical (`8.0×` wasted bandwidth)** — or **`4,096 B` (`32×`)** if L1 fetches full `128 B` lines!

---

## Law 1 · Split odd-byte quantized structs into aligned payload + scale planes

Serialized quantization blocks pack scales inline with weights for disk compactness, producing **odd byte sizes** that destroy hardware alignment:
- **`Q4_0` (`18 B` / 32 weights):** `2 B` `FP16` scale + `16 B` 4-bit nibbles. Block `0` starts at byte `0`, Block `1` starts at byte **`18`** (`18 mod 16 = 2`), Block `2` at **`36`** (`36 mod 16 = 4`).
- **`MXFP4` (`17 B` / 32 weights):** `1 B` `E8M0` exponent + `16 B` nibbles (`17 mod 16 = 1` — every single block after `0` is unaligned!).
- **`IQ2_XXS` (`66 B` / 256 weights):** `2 B` super-block scale + `64 B` codebook/sign payload (`66 mod 64 = 2`).

```text
# Interleaved on-disk layout (BROKEN for 16B / 128B vector & TMA loads):
[ s0 (2B) | qs0 (16B) ][ s1 (2B) | qs1 (16B) ][ s2 (2B) | qs2 (16B) ] ...
 ^0        ^2           ^18       ^20          ^36       ^38   <-- unaligned!

# Disaggregated planar runtime layout (FAST — identical 2,304 B for K=4096):
payload_plane (alignas(128)): [ qs0 (16B) | qs1 (16B) | ... | qs127 (16B) ]  (2,048 B)
scale_plane   (alignas(128)): [ s0  (2B)  | s1  (2B)  | ... | s127  (2B)  ]  (  256 B)
```

**Why perf collapses:** GPU compilers (`ptxas`, `metal`, `aco`) cannot emit `LDG.E.128` (`16 B`) or `TMA` tensor maps when `stride % 16 != 0` (or `stride % 128 != 0`), silently downgrading to `LDG.E.U8`/`U16` byte loads (4–8× more load instructions and scoreboard stalls).

**What to implement (`M`-regime & loader repack):**
- [ ] **L1.1 · Disaggregate weights at load/convert time into planar `payload[]` + `scales[]` (+ `zero_points[]`) buffers** (`TensorRT-Edge-LLM`, `MLX`, `FlashInfer`, `TensorFold`):
  - **Worked byte math (`K = 4,096` row in `Q4_0`, `128` blocks):** Instead of `128 × 18 B = 2,304 B` interleaved structs, store `payload[2,048 B]` (`128 B`-aligned) + `scales[256 B]` (`128 B`-aligned). Total bytes stay **identical (`2,304 B`)**, while 100% of `16 B` vector loads and `128 B` cache lines align cleanly.
- [ ] **L1.2 · Enforce backend plane-alignment contracts:**
  - **NVIDIA CUDA & x86-64 (`AVX-512` / `AMX`):** align every weight/scale plane base and row stride to **`128 B`** (`64 B` minimum for `ZMM`/`AMX`).
  - **Apple Silicon Metal (`g13–g18`):** enforce **`16 B` base alignment**, **`K % 128 == 0`** reduction blocking, and **`8`-element activation alignment** so `qmv_mma` and Metal 4 `NAX` (`qmm_int_nax`) never drop into scalar tail loops.

---

## Law 2 · Hardware sector coalescing & cache-bypass streaming thresholds

- [ ] **L2.1 · Make the thread/lane index walk the innermost contiguous tensor axis (`32 B` NVIDIA / `64 B` Apple-AMD-x86 sectors)** — **Gain:** **2.6×** kernel speed / **32×** fewer global memory sectors (`vLLM #20283`, `FlashInfer`). **Worked example (Hybrid `GDN` / `Mamba2` recurrent state):** Updating state `S` via outer product `S[h, v, k] = decay * S[h, v, k] + delta_v[v] * k_vec[k]`:

```text
# Map warp lane (0..31) -> k (0..31), loop/tile over v:
Layout A [Pool, HV, K, V] (k strided by V*4B = 512B): 32 lanes hit 32 sectors = 1,024 B (8x-32x waste!)
Layout B [Pool, HV, V, K] (k contiguous, stride = 4B): 32 lanes hit  4 sectors =   128 B (1.0x ideal!)
```

  `vLLM #20283` standardized **`[Pool, HV, V, K]`** matched to the kernel's contiguous lane axis (`K` inner across lanes) to eliminate a **32×** strided sector penalty. Always verify `stride(lane_dim) == 1`!
- [ ] **L2.2 · Gate cache-bypass streaming (`BypassL1L2` / `ld.global.cs` / `NT` loads) on sector width AND bytes-in-flight** [Trap/Surprising] — **Mechanism:** Cache-bypass hints prevent single-use decode weights from evicting hot KV/activations from L1/L2/SLC, **but bypass transactions skip cache coalescing buffers!**
  - On **Apple Metal (`M3–M5` `.ll` AIR `BypassL1L2 = 3`)**, bypass wins **only** when each simdgroup issues **`>= 64 B` contiguous** loads (`1` full Apple sector, e.g., `32` lanes × `2 B` or `4` lanes × `16 B`) **and** at least **`>= 320 KiB`** of streaming weight data is in flight (`TensorFold` / `MLX`). Sub-`64 B` strided bypass loads suffer **2–4× DRAM read amplification**; tiny projections (`< 320 KiB`) lose because L2/SLC would have absorbed them without DRAM stalls.

---

## Law 3 · Hopper/Blackwell `TMA` inner-box width & shared-memory (`SRAM`) bank swizzling

- [ ] **L3.1 · Keep Hopper/Blackwell `TMA` inner contiguous box width `>= 2 KiB` (`2,048 B`)** — **Gain:** **2.25×** achieved memory bandwidth (`109 GB/s -> 245 GB/s` on Jetson Thor `SM110`, `TensorRT-Edge-LLM`). **Mechanism:** `cp.async.bulk.tensor` (`TMA`) requires `16 B` (`128 B` optimal) base/row alignment, and its hardware burst engine underutilizes DRAM/L2 return queues when the innermost contiguous transfer box is `<= 1 KiB`. When `K_tile * elem_bytes < 2048` (e.g., `NVFP4` `K_tile = 1024` is only `512 B`, or `FP8` `K_tile = 1024` is `1,024 B`), reshape the tensor descriptor to fold `2–4` consecutive rows into a **`>= 2,048 B` inner contiguous `TMA` box**.
- [ ] **L3.2 · Eliminate `32`-bank shared-memory conflicts via `SWIZZLE_128B` (`col ^ (row & 7)`) or `+16 B` row padding** — **Gain:** sustains **`6.7 TB/s`** SRAM bandwidth on Blackwell/Hopper vs `1/4–1/16` serialized bank throughput. **Worked bank math:** GPU shared memory has `32` banks × `4 B` = `128 B` per cycle (`bank = (byte_addr / 4) mod 32`). If a matrix tile has row stride `128 B` (`64` `FP16` cols), column `0` of every row (`byte 0, 128, 256, ...`) maps to **Bank `0`**, causing an **8-way or 32-way bank conflict** on transposed/MMA column reads!

```c
// Zero-waste XOR swizzle on 16-byte (8x FP16) chunks inside a 128-byte SRAM line:
int phys_chunk_16B = logical_chunk_16B ^ (row & 7);   // SWIZZLE_128B: 8 rows hit chunks 0..7!

// Simple SIMT fallback when hardware swizzle descriptors are unavailable (+16B / +8 FP16 pad):
__shared__ half smem_tile[BM][BK + 8];                // shifts each row by +4 banks (check occupancy!)
```

- [ ] **L3.3 · Declare Vulkan workgroup shared arrays as 1D `shared T s[A * B]`, never 2D `shared T s[A][B]`** [Trap/Surprising] — **Gain:** **2–3×** kernel speedup on AMD `RADV` (`llama.cpp #33937`). **Mechanism:** Mesa `RADV`/`NIR` lowers multi-dimensional SPIR-V `OpAccessChain` arrays into uncoalesced per-dimension multiply-add chains that defeat `ds_read2_b32` / `ds_read_b128` vectorization; manual `s[row * B + col]` 1D indexing restores wide LDS instructions.

---

## Law 4 · CPU/GPU set-associative cache thrashing (`4,096 B` stride trap & 4K aliasing)

Modern CPU L1D caches (`32 KiB`, `8-way`, `64 B` line on `Zen 4`; `48 KiB`, `12-way`, `64 B` line on `Sapphire Rapids` / `Raptor Lake` / `Zen 5`) have **`64` cache sets**:

```text
Cache_Set_Index = (Byte_Address >> 6) & 63      --> repeats every 64 * 64 B = 4,096 B (4 KiB)!

Unpadded K_bytes = 4096:  Row 0 -> Set 0 | Row 1 -> Set 0 | ... | Row 15 -> Set 0  (16 rows fight for 8 ways!)
Padded   LD      = 4160:  Row 0 -> Set 0 | Row 1 -> Set 1 | ... | Row 15 -> Set 15 (0 conflict misses!)
```

**Why identical FLOPs run 2–4× slower at `K = 4,096` or `8,192`:** When an `AVX-512` or `AMX` microkernel processes `16` output rows simultaneously (`row 0..15`) and `K_bytes = 4,096 B` (`INT8` `K=4096` or `FP16` `K=2048`), addresses `base + 0`, `base + 4096`, ..., `base + 61440` **all hash to Set `0`!** Because L1D only has `8` or `12` ways per set, `16` active rows continuously evict each other from Set `0` while Sets `1..63` (`98.4%` of L1D!) sit idle — and x86 load/store queues suffer **4K partial-address-aliasing stalls (`5–12` cycles/load)** whenever `(load_addr - store_addr) & 0xFFF == 0`.

- [ ] **L4.1 · Repack static weights into `8`-row / `16`-row interleaved `VNNI` / `AMX` / `KleidiAI` panels (`CPU_REPACK`)** — **Gain:** **1.4–2.8×** CPU GEMV/GEMM (`llama.cpp`, `SGLang`, `KleidiAI`). Sequential panel streams step by `+64 B` per instruction, cycling cleanly across Sets `0, 1, 2, ..., 63` with hardware L1/L2 spatial prefetchers locked on.
- [ ] **L4.2 · Pad dynamic row-major scratch/activation leading dimensions by `+64 B` (`LD_bytes = K_bytes + 64`)** — When `K_bytes` is a multiple of `2,048 B` or `4,096 B` (`ic0`, `ic1` MoE buffers, `Q8_K` quantized activations, attention scratch), adding **one `64 B` cache line** per row shifts row `r` to `Set r`, eliminating both conflict misses and x86 4K store-to-load aliasing for `< 1.6%` extra RAM.

---

## Law 5 · Threadblock grid-launch order for L2 KV & weight pinning

- [ ] **L5.1 · Order multi-dimensional grids so L2-sharing blocks are adjacent in the fastest-varying launch coordinate** — **Gain:** **+23–33%** decode/prefill attention throughput (`Intel Xe2 SYCL`, `SGLang`, `FlashInfer #2595`). **Mechanism:** GPU work distributors (`GigaThread`, `Xe2` dispatcher, `AMD` SPI) dispatch workgroups sequentially along `x`, then `y`, then `z`:

```text
# BAD  grid(kv_slices=64, gqa_heads=8, query_rows=4) -> x-fastest sweeps 64 KV chunks first (FIFO L2 thrash!)
# GOOD grid(query_rows=4, gqa_heads=8, kv_slices=64) -> 32 Q/head blocks share kv_slice=0 hot in L2!
```

  - **Slow (`(kv_slices, gqa_heads, query_rows)`):** `80` concurrent SMs launch `kv_slice = 0..79` for a single head, streaming `80` distinct KV chunks that exceed L2 capacity and evict before `gqa_head = 1` can reuse them.
  - **Fast (`(query_rows, gqa_heads, kv_slices)`):** all query rows and GQA sibling heads (`4–16` Q heads sharing `1` KV head) run **simultaneously** on the same `kv_slice`, hitting L2 at `>85%` before advancing to `kv_slice + 1`.
  - For large 2D GEMMs (`M × N`), apply **L2 swizzle grouping (`GROUP_SIZE_M = 8`)** so `8` `M`-tiles sweep `N` together, cutting L2 weight reloads by up to **4×**.

---

## Law 6 · Virtual memory (`VMM`), TLB hugepages & `<16 KiB` metadata slabs

- [ ] **L6.1 · Interleave cross-layer KV cells at `16 B` offsets inside shared `2 MiB` (`256 KiB` Metal) VMM physical pages (`PooledKv::add_cells`)** — **Gain:** eliminates **40–64×** small-sequence VMM page waste (`TensorFold`, `vLLM`, `SGLang`). **Worked math:** `cuMemCreate` / `hipMemCreate` allocate in **`2 MiB`** physical granules. Giving each of `64` layers its own K and V VMM pool burns `64 × 2 × 2 MiB = 256 MiB` minimum even when a short request needs `4 MiB` total!

```text
# Naive per-layer VMM:  Layer 0 K [2 MiB] + Layer 0 V [2 MiB] + ... (128 * 2 MiB = 256 MiB min!)
# PooledKv 2 MiB page:  [ L0.K (16KB) | L0.V (16KB) | L1.K | L1.V | ... | L63.V ] -> 1 shared 2 MiB page!
```

  Packing all layers' K/V page cells side-by-side (`16 B`-aligned offsets) inside shared `2 MiB` blocks yields **`0 B` idle granule waste** and allows instant `2 MiB` physical page donation between `ExpertBank` and `KV` (`KvElastic`).
- [ ] **L6.2 · Sub-allocate weights from `64 MiB` `WeightArena` blocks (`256 B` alignment) + `2 MiB` hugepages (`MADV_HUGEPAGE`)** — **Mechanism:** `4 KiB` OS pages require **`16,384,000` PTEs** for a `64 GiB` model; random MoE expert routing overflows the CPU `dTLB` (`~1,536–3,072` entries) and GPU GMMU TLB, adding `30–100 ns` page-table walks per miss. `2 MiB` hugepages (`32,768` entries for `64 GiB`) cut TLB entries by **512×**; `64 MiB` `WeightArena` chunks (`RDNA/CDNA` & `CUDA`) eliminate driver BO-list validation overhead.
- [ ] **L6.3 · Isolate dynamic per-step metadata (`seq_lens`, `page_table`, `rope_pos`) into a `< 16 KiB` pinned/constant slab** — **Gain:** **7.9×** faster metadata H2D update (`FlashInfer #2725`) and zero L2 cache pollution. Keeping per-step control structs `< 16,384 B` (`256 B`-aligned) lets CUDA push them via inline constant-bank / single low-latency DMA descriptors instead of page-faulting `4 MiB` sparse buffers.

---

## Law 7 · Coherence lines (`64 B` vs Apple `128 B`), `MOVNTDQA` WC bursts, Direct-I/O & PoT keys

- [ ] **L7.1 · Pad multi-thread / multi-GPU atomic flags to `alignas(64)` on x86/ARM and `alignas(128)` on Apple Silicon** [Trap/Surprising] — **Mechanism:** Putting `8` worker threads' progress counters into `std::atomic<int> step[8]` (`32 B` total) causes all cores to fight for exclusive ownership (`MESI` invalidation ping-pong, adding `1–4 µs`/barrier). On **Apple M-series (`M1–M5`)**, the L2/fabric coherence line is **`128 B`** (and x86's spatial prefetcher pairs `2 × 64 B = 128 B` lines):

```cpp
// Portable zero-false-sharing worker / PCIe arrival slot across x86, ARM64, and Apple M-series:
struct alignas(128) WorkerSyncSlot {
    std::atomic<uint64_t> generation{0};
    uint8_t pad[128 - sizeof(std::atomic<uint64_t>)];
};
```

- [ ] **L7.2 · Issue full `64 B`-aligned bursts (`MOVNTDQA` / `_mm512_stream_si512`) on PCIe BAR / Write-Combining (`WC`) memory** — **Gain:** **7.8×** higher throughput vs scalar/unaligned reads on WC-mapped host/BAR buffers (`llama.cpp`, `vLLM`). Partial writes or unaligned loads flush WC fill buffers early into `4–8 B` PCIe TLPs.
- [ ] **L7.3 · Enforce OS page & block alignment for zero-copy and Direct-I/O (`4 KiB` NVMe, `16 KiB` Apple/Android, `1–8 MiB` spans)** [Trap/Surprising]:
  - **Linux `O_DIRECT` / Windows `FILE_FLAG_NO_BUFFERING`:** buffer address, file offset, **and** byte count must all be multiples of **`4,096 B` (`4 KiB`)** (`EINVAL` or silent buffered fallback otherwise). Coalesce cold MoE expert reads into **`1–8 MiB`** contiguous spans (**7.4×** faster NVMe throughput vs `16 KiB` scattered IOPS).
  - **macOS `makeBuffer(bytesNoCopy:)` & Android 15+ ARM64 `mmap`:** both virtual address and byte length must be multiples of **`16,384 B` (`16 KiB`)** (`vm_page_size` on Apple Silicon & Android 15 `16 KB` kernels); `4 KiB`-aligned GGUF/safetensors tensor offsets fail `bytesNoCopy` and silently trigger a **2× RAM memcpy**!
- [ ] **L7.4 · Key scratch allocators and graph caches by power-of-2 capacity (`next_pow2`), never exact token count** — **Gain:** **106×** fewer allocator/graph-cache misses on variable-length prompts (`MLX #5061`: `4,096` distinct prompt lengths collapse into `<= 12` bucketed capacities `[16, 32, ..., 32768]`).

---

## Copy-paste alignment & burst-copy reference snippets

```cpp
// 1. Power-of-two byte & capacity alignment helpers (Laws 1, 6, 7):
constexpr size_t align_up(size_t n, size_t align) noexcept {
    return (n + align - 1) & ~(align - 1);   // align = 16, 64, 128, 4096, 16384, or 2097152
}
inline size_t bucket_capacity_pow2(size_t tokens, size_t min_cap = 16) noexcept {
    size_t cap = min_cap;
    while (cap < tokens) cap <<= 1;          // MLX #5061: <=12 buckets instead of 4096 shapes
    return cap;
}

// 2. Apple Silicon / Android-15 zero-copy mmap & Metal bytesNoCopy guard (Law 7.3):
bool can_zero_copy_map(const void* ptr, size_t byte_len, size_t os_page = 16384) noexcept {
    return (reinterpret_cast<uintptr_t>(ptr) % os_page == 0) && (byte_len % os_page == 0);
}

// 3. Full 64-byte Write-Combining (WC) / PCIe BAR streaming copy on x86-64 AVX-512 (Law 7.2):
void copy_from_wc_bar_64B(void* __restrict dst, const void* __restrict wc_src, size_t n_bytes) {
    auto* d = static_cast<__m512i*>(dst);
    const auto* s = static_cast<const __m512i*>(wc_src);  // must be 64B-aligned!
    for (size_t i = 0; i < n_bytes / 64; ++i) {
        __m512i line = _mm512_stream_load_si512(s + i);   // Veloce MOVNTDQA 64B burst (7.8x)
        _mm512_store_si512(d + i, line);
    }
    _mm_sfence();
}
```

---

## Quick pre-flight alignment audit before blaming the math kernel

1. **Plane check:** `(uintptr_t)plane_ptr % 128 == 0` (`% 16 == 0` min on Metal) and `row_stride_bytes % 128 == 0` (`K % 128 == 0`).
2. **Inner-lane stride check:** `stride(thread_lane_dim) == 1` (`32 B` NVIDIA / `64 B` Apple-AMD-x86 coalesced sectors).
3. **`TMA` & SRAM check:** Hopper/Blackwell `TMA` inner box `>= 2,048 B`; shared memory uses `SWIZZLE_128B` or `+16 B` pad (and 1D `s[A*B]` on Vulkan).
4. **Set-index check:** dynamic CPU/GPU row strides avoid exact multiples of `4,096 B` (`LD_bytes = K_bytes + 64` if unpacked).
5. **OS/VMM page check:** `PooledKv` `16 B` cells in `2 MiB` VMM pages; `< 16 KiB` metadata slab; `4 KiB` Direct-I/O; `16 KiB` `bytesNoCopy` / Android-15 `mmap`; `alignas(128)` atomics.

---

## "Why didn't my optimization speed up?" — Diagnostic counter table

When a technique from a skill lands with `< 1.02×` speedup, check these hardware counters **before** rewriting math:

| Suspect / Symptom | Platform Counter / Command | Healthy Target | Pathological Signal & Root Fix |
|---|---|---|---|
| **Unaligned / strided global loads** (Laws 1 & 2) | `ncu`: `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum` & `cuobjdump --dump-sass` | `sectors * 32 B <= 1.05 * logical_bytes`; SASS shows `LDG.E.128` | `2×–32×` excess sectors or `LDG.E.U8`/`U16` in SASS $\to$ split odd-byte (`17B`/`18B`) planes (`128 B` align) & make lane walk inner contiguous dim |
| **Sub-optimal `TMA` box** (Law 3) | `ncu`: `dram__bytes_read.sum.per_second` on `cp.async.bulk.tensor` | `>= 80%` stream Triad / peak BW (`~245 GB/s` Thor) | `40–50%` peak BW (`~109 GB/s`) $\to$ inner `TMA` box `< 2 KiB`; fold rows so inner box `>= 2,048 B` |
| **Shared-memory / LDS bank conflicts** (Law 3) | `ncu`: `l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum` vs ideal; `rocprofv3`: `SQ_INSTS_LDS` stall | `< 1.05` wavefronts per instruction (`0` bank conflicts) | `2×–16×` wavefront serialization $\to$ add `SWIZZLE_128B` (`col ^ (row & 7)`), `+16 B` row pad, or 1D `s[A*B]` on Vulkan RADV |
| **CPU `4 KiB` set-conflict / 4K aliasing** (Law 4) | `perf stat -e L1-dcache-load-misses,ld_blocks_partial.address_alias` | `< 3%` L1D miss on packed panels; `address_alias ~ 0` | High L1D misses despite `< 32 KiB` footprint or alias spikes at `K=4096` $\to$ `CPU_REPACK` 8/16-row panels + `LD = K_bytes + 64` |
| **L2 KV/weight thrashing across SMs** (Law 5) | `ncu`: `lts__t_sector_hit_rate.pct`; `rocprofv3`: `GL2C_HIT` | `> 75%` L2 hit on GQA / Split-KV / `GROUP_M` tiles | `< 30%` L2 hit with identical bytes $\to$ swap grid from `(kv_slices, ...)` to `(query_rows, gqa_heads, kv_slices)` |
| **TLB page walks / VMM bloat** (Law 6) | `perf stat -e dTLB-load-misses`; GPU GMMU stall counters | `< 0.1%` dTLB miss rate; `0 B` idle VMM tail | High dTLB misses on `30+ GB` MoE or `40×` KV RAM $\to$ enable `2 MiB` hugepages + `PooledKv` `16 B` cross-layer VMM cells |
| **Apple Metal bypass / `bytesNoCopy` fallback** (Laws 2 & 7) | Xcode Metal System Trace: `DRAM Read BW` vs logical bytes; VM Tracker dirty RSS | `DRAM BW ~ 1.0×` weight bytes; `0` dirty copy on load | `2–4×` DRAM read bytes (`BypassL1L2` `< 64 B` or `< 320 KiB`) or `2×` RSS (`bytesNoCopy` not `16 KiB` aligned) |
| **Silent compiler / fusion fallback** (Gate 1) | `test-fusion.cpp` / `DualGemm` op-count assert; `objdump -d` / `.hsaco` scratch | Expected fused op count; `EVEX`/`NAX`/`tcgen05` present; `0` spill | Output still passes cosine check, but MSVC missed `/D__AVX512VNNI__`, `nvcc` lacked `sm_100a`, or reshape broke `Gate+Up` fusion! |
