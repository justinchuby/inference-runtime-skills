# Cross-backend compiler, shader & toolchain flags playbook

 Compiler, assembler, and shader-driver flags silently govern **2–10×** kernel throughput, `SIGILL` startup crashes, subnormal flush-to-zero (`FTZ`) corruption, `-INFINITY` attention-mask erasure, and register-spill lotteries across inference engines (`llama.cpp`, `TensorFold`, `MLX`, `SGLang`, `vLLM`, `TensorRT-Edge-LLM`, `FlashInfer`, `Strata`, `RustingStrata`, `LiteRT-LM`, `ExecuTorch`, `uzu`).

Pair this checklist with [Inference runtime engineering checklists](README.md), [Hardware caching & alignment](hardware-caching-and-alignment.md), [Profiling & timing pitfalls](profiling-and-timing-pitfalls.md), [Determinism, cold calibration & bit-unpacking](../../skills/common/determinism-batch-invariance-and-autotuning/SKILL.md), and [Five-gate verification](../../skills/common/five-gate-verification-and-negative-results/SKILL.md) (Gate 1 binary/ISA/spill inspection).

---

## Quick matrix by backend

| Backend / Toolchain | Production Throughput Flags | Mandatory Safety / Correctness Flags | Silent Trap to Ban in CI |
|---|---|---|---|
| **x86-64 CPU** (`GCC` / `Clang` / `MSVC` / `icpx`) | `-O3 -march=x86-64-v3` base + per-TU `-mavxvnni` / `-mavx512vnni -mavx512bf16 -mavx512vbmi` / `-mamx-tile -mamx-int8 -mamx-bf16` (**3–10×** vs scalar; **1.4–3.6×** prefill; **15×** modeled ViT) | `-fno-finite-math-only -fno-associative-math`; `-fno-lto` on CPUID probe TUs; explicit `-D__AVX512VNNI__` etc. on MSVC `/arch:AVX512`; `-fp-model=precise` / `-fno-associative-math` on `icpx` | Bare `-ffast-math` (strips `-INFINITY` masks & breaks online softmax); LTO inlining `AVX-512`/`AMX` into startup probe (`SIGILL`) |
| **ARM64 CPU** (`GCC` / `Clang` / `NDK`) | Per-TU `-march=armv8.2-a+dotprod+fp16+i8mm`, `+sve2`, `+sme` + `-mfp16-format=ieee` (32-bit ARM) | `-O3 -fno-finite-math-only -fno-associative-math`; `-fno-lto` on `HWCAP`/`smidr_el1` probe TUs | Relying on `-mcpu=native` alone (older GCC/Clang omit `+i8mm` and `+sme` on physical `X4`/`X925`/`Oryon`/`M4`) |
| **NVIDIA CUDA** (`nvcc` / `ptxas` / `NVRTC`) | **`sm_90a`, `sm_100a`, `sm_110a`, `sm_120a`, `sm_121a`** (**2–4×** vs non-`a`); `-use_fast_math` (**+5–12%** SFU) or deterministic `--fmad=false --ftz=false` | **`-DCUTLASS_ENABLE_GDC_FOR_SM100=1`**; `setarch $(uname -m) -R nvcc` on ARM64 Linux; `-Xptxas -v,-warn-lmem-usage` | Omitting **`a`** suffix (disables `wgmma`/`tcgen05`/`TMEM`/`NVFP4`); FTZ=1 flushing `0x0200` `E2M1` subnormals or `-0.0f` Lamport sentinels |
| **Apple Metal** (`xcrun metal`) | `-std=metal4.0` (`macOS >= 26.2`) / `-std=metal4.1` (`>= 27`) for `MPP` `NAX`; `xcrun metal --emit-static-lib -x ir` for `.ll` AIR (`igemm8x16x16`) | **`-fmetal-math-mode=safe -fmetal-math-fp32-functions=fast`** (`MLX` & `TensorFold` default) | Metal `-ffast-math` (`-fmetal-math-mode=fast`), which strips `-INFINITY`/`NaN` causal masks and breaks ordered reductions |
| **Intel `Xe2`** (`icpx` SYCL / `ocloc`) | `-cl-std=CL3.0 -cl-intel-256-GRF-per-thread` on compute-dense XMX/DPAS GEMM kernels | `-cl-intel-128-GRF-per-thread` on memory-bound Decode / Split-KV Attention (**2×** resident threads/Xe-core) | Global `256-GRF` across all kernels (halves resident attention threads and stalls memory hiding) |
| **AMD ROCm** (`hipcc` / `amdclang++`) | `hipcc --genco --offload-arch=<exact_gfx> -O2` (`gfx942`, `gfx950`, `gfx1151`, `gfx1201`) | `-ffp-contract=off` on deterministic paths; `.hsaco` `.amdhsa_private_segment_fixed_size == 0` CI check | `-O3` aggressive unrolling inflating VGPRs past `64`/`96` and spilling to scratch VRAM (`5–10×` cliff) |
| **Vulkan & OpenCL** (`glslc` / `RADV` / `Adreno`) | Compile-time `#if` variant stripping per quant/coopmat shader (**19.6×** faster RADV NIR compile: `9.8 s / 1.96 GB -> 0.5 s / 213 MB`) | `-FLT_MAX` (`-3.402823466e+38f`) masks whenever OpenCL `-cl-finite-math-only` is active; omit `-cl-finite-math-only` on `top_k_mask.cl` | Monolithic specialization-constant ubershaders (2 GB RADV RAM spike); `-INFINITY` sentinels under `-cl-finite-math-only` |

---

## 1. x86-64 & ARM64 CPU compilers (`GCC`, `Clang`, `MSVC`, `icpx`)

- [ ] **C1.1 · P0 · Ship `-march=x86-64-v3` minimum baseline + per-TU ISA multi-versioning** — **Gain:** **3–10×** over scalar `-O3` (`x86-64` SSE2 baseline), **1.4–3.6×** prefill from `AVX-512 VNNI/BF16/VBMI` + `AMX` (`llama.cpp #10714, #24806, #26348`), and **15×** modeled BF16 `AMX` ViT over `AVX2` FP32. **Mechanism:** compile separate translation units per ISA tier (`avx2`, `avx_vnni`, `avx512_vnni_bf16_vbmi`, `amx_int8_bf16`) selected once at startup via `CPUID + XGETBV (+ ARCH_REQ_XCOMP_PERM)`.
- [ ] **C1.2 · P0 · Manually define missing sub-ISA macros under MSVC `/arch:AVX512`** [Trap/Surprising] — **Mechanism:** MSVC `/arch:AVX512` enables code generation but **does not define `__AVX512VNNI__`, `__AVX512BF16__`, `__AVX512VBMI__`, or `__BMI2__`** (`llama.cpp` Windows CMake). Without explicit `/D__AVX512VNNI__ /D__AVX512BF16__ /D__AVX512VBMI__ /D__BMI2__` on the gated TU, `#ifdef __AVX512VNNI__` silently falls back to slow `AVX2` `VPMADDUBSW` paths on Windows Xeon/Zen 4/5!
- [ ] **C1.3 · P0 · Enforce `-O3 -fno-finite-math-only -fno-associative-math` (especially on `icpx`)** [Trap/Surprising] — **Mechanism:** bare `-ffast-math` turns `-INFINITY` attention masks and `NaN` state poison guards into undefined behavior and reassociates online-softmax `(m, l)` recurrences so `exp(x - m)` overflows to `NaN`. **Intel `icpx` (`IntelLLVM`) enables `-ffast-math` (`fp-model=fast`) by default at `-O2`/`-O3`** — always pass explicit `-fp-model=precise` or `-fno-finite-math-only -fno-associative-math` (`llama.cpp`, `vLLM`, `SGLang`).
- [ ] **C1.4 · P0 · Isolate `CPUID` / `HWCAP` dispatcher TUs with `-fno-lto`** [Trap/Surprising] — **Mechanism:** under whole-program LTO (`-flto`), the linker can inline functions from an `-mavx512vnni` / `-mamx-tile` TU or hoist `VZEROUPPER` / `EVEX` constant initialization ahead of the runtime `CPUID` branch in `main()`, triggering an immediate **`SIGILL`** on `AVX2`-only CPUs. Compile dispatchers and `CPUID` probes with `-fno-lto` (`fno-tree-vectorize` if needed) and verify `objdump -d` of `init_cpu_backend` contains zero `EVEX`/`AMX` opcodes.
- [ ] **C1.5 · P0 · Spell out ARMv8/v9 feature extensions explicitly (`+dotprod+fp16+i8mm+sve2+sme`)** [Trap/Surprising] — **Mechanism:** on Linux/Android/macOS ARM64, `-mcpu=native` on older GCC/Clang toolchains **omits `+i8mm` (`SMMLA`) and `+sme` (`FMOPA`/`SMOPA`)** even when running on `Cortex-X4`/`X925`, `Snapdragon Oryon`, or `Apple M4`! Pass explicit `-march=armv8.2-a+dotprod+fp16+i8mm`, `-march=armv9-a+i8mm+sve2`, and `-march=armv9.2-a+sme+sme-i16i64+sme-f64f64` per multi-versioned TU (plus `-mfp16-format=ieee` on `arm-linux-gnueabihf`), gated at runtime via `getauxval(AT_HWCAP/AT_HWCAP2)` + `smidr_el1` (`llama.cpp`, `ExecuTorch`, `KleidiAI`).

---

## 2. NVIDIA CUDA (`nvcc`, `ptxas`, `NVRTC`, `CUTLASS`)

- [ ] **C2.1 · P0 · Always compile Hopper/Blackwell kernels with the architecture-accelerated `a` suffix (`sm_90a`, `sm_100a`, `sm_110a`, `sm_120a`, `sm_121a`)** [Trap/Surprising] — **Gain:** **2–4×** GEMM/attention throughput. **Mechanism:** `sm_90`, `sm_100`, and `sm_120` (without **`a`**) target forward-compatible virtual PTX and **refuse to assemble** `wgmma.mma_async` (Hopper), `tcgen05.mma` + `TMEM` + 2-CTA multicast TMA (`SM100a` B200 / `SM110a` Thor), and register `mma.sync.aligned.block_scale` `NVFP4`/`MXFP8` (`SM120a` RTX 5090 / `SM121a` DGX Spark), silently falling back to slow `F16`/`F32` SIMT/HMMA paths!
- [ ] **C2.2 · P0 · Separate `-use_fast_math` (`FTZ=1`) throughput builds from bit-exact deterministic builds** [Trap/Surprising] — **Gain:** **+5–12%** SFU-heavy attention/SwiGLU speed from `-use_fast_math`, vs exact `0`-ULP `solo == batched` invariance under `--fmad=false --ftz=false`. **Mechanism:**
  - **When `-use_fast_math` (`--ftz=true`) is enabled:** `0.5` in `NVFP4` (`E2M1`) bit-shifts to binary16 subnormal `0x0200`; under `FTZ=1` on FP16/FP32 inputs, subnormals flush to `0.0` unless lifted into normal exponent range first (`* 4096.0h` / `16384.0h`, `Basalt` / `TRT-Edge`). Likewise, **never use `-0.0f` (`0x80000000`) as a Lamport buffer-clear sentinel** because `+0.0f == -0.0f` and `FTZ` flushes subnormal payload words to zero (`vLLM` / `SGLang` — use `NaN` bit pattern `0x7fffffff` or integer generation tags).
  - **When bit-exact batch/TP determinism is contracted (`TensorFold`):** compile deterministic reduction/combine TUs with `-O3 --fmad=false --ftz=false --prec-div=true --prec-sqrt=true` and use `__fadd_rn` / `__fmul_rn` so `ptxas` never contracts `a * b + c` differently across tile widths.
- [ ] **C2.3 · P0 · Pass `-DCUTLASS_ENABLE_GDC_FOR_SM100=1` whenever Programmatic Dependent Launch (`PDL`) is enabled on Blackwell** [Trap/Surprising] — **Mechanism:** without `-DCUTLASS_ENABLE_GDC_FOR_SM100=1` (`FlashInfer #2716`), CUTLASS's `cutlass::arch::wait_on_dependent_grids()` compiles to an **empty no-op** on `SM100`, while the host still launches the consumer with `cudaLaunchAttributeProgrammaticStreamSerialization` — starting the consumer CTA before producer HBM writes complete! Verify `GRIDDEPCONTROL.WAIT` / `ACQBULK` in `cuobjdump --dump-sass` via `audit_ptx_pdl_and_spills.py`.
- [ ] **C2.4 · P1 · Run `setarch $(uname -m) -R nvcc` on ARM64 Linux (`Grace`, `DGX Spark`, `Thor`)** [Trap/Surprising] — **Mechanism:** on `aarch64-linux-gnu`, `ptxas` exhibited non-deterministic register allocation driven by ASLR heap addresses (`TensorFold fad7e142`), causing identical builds of fused MLA/MoE kernels to jump from **`182` to `193–238` registers/thread** and spill to local memory. Disabling ASLR around `nvcc` (`setarch $(uname -m) -R`) makes PTX/SASS output 100% reproducible.
- [ ] **C2.5 · P0 · Enforce `-Xptxas -v,-warn-lmem-usage` zero-spill CI gates** — **Mechanism:** parse `ptxas info` across all `sm_*a` targets in CI and fail any hot GEMM/GEMV/Attention/MoE kernel with `spill stores > 0` or `spill loads > 0` or unexpected stack frames.

---

## 3. Apple Metal, Intel `Xe2`, AMD `hipcc`, Vulkan & OpenCL

- [ ] **C3.1 · P0 · Apple Metal (`xcrun metal`): pair `-std=metal4.0`/`4.1` with `-fmetal-math-mode=safe -fmetal-math-fp32-functions=fast`** [Trap/Surprising] — **Mechanism:**
  - Compile `NAX` (`M5` / `Apple10` `g18+`) kernels with `-std=metal4.0` (`macOS >= 26.2`) or `-std=metal4.1` (`macOS >= 27`) while retaining runtime fallback to `metal3.1`/`3.2` `simdgroup_matrix` on `M1–M4`.
  - Use **`-fmetal-math-mode=safe -fmetal-math-fp32-functions=fast`** (`MLX` & `TensorFold` default): `safe` preserves IEEE `-INFINITY` attention masks, `NaN` propagation, and non-reassociated online-softmax reductions, while `fp32-functions=fast` keeps hardware SFU speed for `exp2`/`log2`/`rsqrt`.
  - For intrinsics missing from public MSL headers (`air.simdgroup_matrix_8x8_multiply_accumulate` `igemm8x16x16` + `BypassL1L2=3` `volatile` streaming loads), assemble LLVM AIR directly via **`xcrun metal --emit-static-lib -x ir`** (`uzu`).
- [ ] **C3.2 · P0 · Intel `Xe2` (`icpx` SYCL / `ocloc`): split `-cl-intel-256-GRF-per-thread` vs `-cl-intel-128-GRF-per-thread` by regime** [Trap/Surprising] — **Gain:** **2×** resident attention threads in `128-GRF` mode, zero XMX register spills in `256-GRF` mode. **Mechanism:** pass `-cl-std=CL3.0 -cl-intel-256-GRF-per-thread` **only** to compute-bound `ESIMD`/`SYCL` XMX `DPAS` prefill GEMM kernels; compile memory-bound Decode GEMV and Split-KV Attention kernels with **`-cl-intel-128-GRF-per-thread`** so `Xe2` schedules `8` threads/EU instead of `4`.
- [ ] **C3.3 · P0 · AMD ROCm (`hipcc`): target exact `--offload-arch=<gfx>` with `-O2 -ffp-contract=off` & `0`-scratch `.hsaco` verification** [Trap/Surprising] — **Mechanism:** compile `--genco --offload-arch=gfx942` / `gfx950` / `gfx1151` / `gfx1201` with **`-O2`** (preventing `amdclang++ -O3` loop unrolling from blowing past the `64`/`96` VGPR occupancy cliff into `5–10×` slower VRAM scratch spills), add `-ffp-contract=off` where deterministic parity is required, and assert `.amdhsa_private_segment_fixed_size: 0` in `llvm-readobj --notes` / `rocobj` CI checks.
- [ ] **C3.4 · P0 · Vulkan (`glslc` / `RADV`) & Mobile OpenCL (`Adreno` / `Mali`): strip dead variants via `#if` and replace `-INFINITY` under `-cl-finite-math-only`** [Trap/Surprising] — **Gain:** **19.6×** faster Mesa `RADV` shader compilation (`9.8 s -> 0.5 s`) and **−89% compile RAM** (`1.96 GB -> 213 MB`, `llama.cpp` Vulkan). **Mechanism:**
  - Strip unused quant/coopmat branches at preprocess time with `#if` per shader binary rather than relying on driver specialization-constant dead-code elimination on giant ubershaders.
  - On Adreno/Mali OpenCL where `-cl-finite-math-only -cl-mad-enable` is used for ALU speed (`LiteRT-LM`, `llama.cpp`), **never write `-INFINITY` masks** (use **`-FLT_MAX`** = `-3.402823466e+38f`), and compile `top_k_mask.cl` / NaN-check kernels **without** `-cl-finite-math-only`.

---

## Reference build-audit commands (Gate 1)

```bash
# 1. x86-64: verify zero leaked AVX-512 (zmm/evex) or AMX (ldtilecfg/tdpb) ops in CPUID probe TU
objdump -d build/cpu_features.cpp.o | grep -E 'zmm|ldtilecfg|tdpb|tilerelease' && exit 1

# 2. CUDA: reproducible ARM64 nvcc + SM100 GDC + zero-spill check
setarch "$(uname -m)" -R nvcc -O3 -gencode arch=compute_100a,code=sm_100a \
  -DCUTLASS_ENABLE_GDC_FOR_SM100=1 -Xptxas -v,-warn-lmem-usage -c kernel.cu -o kernel.o
python skills/platforms/cuda-nvidia/cuda-graphs-pdl-and-virtual-kv/scripts/audit_ptx_pdl_and_spills.py --help

# 3. Apple Metal: safe math mode + fast FP32 transcendentals on Metal 4.0 NAX
xcrun -sdk macosx metal -O3 -std=metal4.0 \
  -fmetal-math-mode=safe -fmetal-math-fp32-functions=fast -c kernels.metal -o kernels.air

# 4. AMD ROCm: exact offload-arch + zero scratch spill check
hipcc --genco --offload-arch=gfx1151 -O2 -ffp-contract=off kernel.hip -o kernel.hsaco
llvm-objdump --arch-name=amdgcn --mcpu=gfx1151 -d kernel.hsaco | grep -E 'buffer_store_dword.*off.*s32|scratch_store' && exit 1
```
