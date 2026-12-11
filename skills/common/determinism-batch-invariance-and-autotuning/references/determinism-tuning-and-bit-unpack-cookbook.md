# Batch invariance, cold calibration and register-only decoding

Bitwise repeatability is about the schedule, representation and arithmetic together. Distinguish deterministic output for a fixed execution from invariance across changing batch peers.
The examples below name the format, the operand width, the allowed range and the reference. Never use a magic bit pattern with a different floating-point encoding.

## Keep reductions and dispatch invariant

- Partition the reduction dimension `K` by absolute split boundaries, not by thread arrival or the number of unrelated rows.
- Signed 32-bit integer summation is order-independent if no implemented intermediate, including scratch reduction, overflows.
- Prove `K*max_abs_q*max_abs_w` fits. With two unrestricted signed-byte magnitudes 128, `K=131072` can reach 2,147,483,648, one beyond the signed limit.
- Combine independently scaled integer groups using a fixed floating-point epilogue, not one integer sum with a single scale.
- For floating partials, use fixed rank order and exact round-to-nearest-even (RNE) addition and multiplication. Do not contract into fused multiply-add (FMA) unless the reference does.
- In cluster-order Split-K (TensorFold `4df765a`), neighboring blocks expose disjoint partials via cluster shared storage, synchronize, then one owner sums ranks ascending.
- For last-arriver reductions, prefer a device-scope acquire/release atomic counter (`atom.add.acq_rel.gpu`), one slot per split and per-dispatch generation.

```text
each_block:
    partial[epoch, tile, split] = fixed_chunk_dot(...)
    barrier_all_writers_before_publication()
    old = atomic_fetch_add_device_acq_rel(arrived[epoch, tile], 1)
    if old == num_splits - 1:
        for s in ascending_splits:
            out = add_rn(out, partial[epoch, tile, s])
        publish_output_release(epoch, tile)
```

The barrier and memory model must cover all actual writers, not just lane 0. Host/consumer reuse follows a separate completion fence.
Don't zero an arrival counter while old readers or sibling dispatches can still see the epoch.
FlashInfer's `fixed_split_size` holds attention key ranges fixed. Merge `(max,denominator,numerator)` in increasing split order for the same online softmax.
Basalt/Magnitude canonical row classes bind logical prompt chunks and decode rows independently of peer batch shape and physical launch placement.
Routing a cold expert from GPU to CPU can switch approximation or accumulator order. Align arithmetic contracts or declare an invariance boundary; a matching quant file alone is insufficient.

## Cold-LLC (last-level cache) subprocess tuner

1. Build a capability fingerprint: active features, driver/compiler, compute units, shared memory, register limits, clocks/power and dtype/shape.
2. Rotate at least `max(4, ceil(2*cache_bytes/weight_bytes))` independent layers or representative replicas in a child benchmark.
3. Mix candidate/default phases and record median plus spread. Clear environment/code-cache effects that do not reflect production, not production contention.
4. Persist a scoped winner only if faster by more than 3%, passes all accuracy rows and does not regress application boundaries.

Example: 16 MiB matrix and 48 MiB LLC need six rotations, exceeding Magnitude's `ROTATION_LAYERS=4` floor.
Persist applicability by row class, `K`, output width, alignment, format and capacity limits, like capability predicates in Magnitude `.seismic`.
Subprocess isolation prevents transient allocations, compiler state and memory from leaking into startup; log child exit and error diagnostics.
One-step storage perturbation: with independent random sign step, use `p=1/24` for up and for down, else unchanged.
Measure baseline output change `b` on perturbed inputs and candidate RMS delta `e` on original inputs. Require `r=e/b<=8`, and fail nonzero `e` when `b=0`.
For one uniform step `s`, variance is `p*s^2+p*s^2=s^2/12`; nonuniform codebook edges need the actual adjacent value.
An affected Arm64 `nvcc` compiler varied PTX and SASS with address-space layout randomization (ASLR), e.g. 182 vs 193/199/200 registers.
TensorFold `fad7e142`: repeat controlled builds under `setarch -R` on affected toolchains and compare final scheduling/instructions; scope this build-only workaround narrowly.

## Four-bit float and two-half signed/unsigned codes

NVFP4 and MXFP4 E2M1 use magnitudes `[0,0.5,1,1.5,2,3,4,6]`.
Construct the exact binary16 representation of the value times `2^-14` and restore with `16384.0h` (or its compatible scale).
The one energy-lattice step of `0.5` appears as binary16 subnormal `0x0200`, so don't apply this transformation using a path that silently flushes subnormal **inputs**.

```cuda
uint16_t e2m1_raw(unsigned c) {
    return uint16_t(((c & 8u) << 12) | ((c & 7u) << 9));
}
half unpack_e2m1(unsigned c) {
    return __hmul(__ushort_as_half(e2m1_raw(c)), __float2half(16384.0f));
}
half2 stq_pair1_lift(half2 raw) {
    half x = __ushort_as_half(0x6c00u);
    return __hmul2(raw, __halves2half2(x, x)); // restore with 2^-12 in FP32 scale
}
```

PAIR1 is a paired trellis, not the E2M1 format. Basalt's raw codebook was ~25% subnormal; verify that the scaled nonzero domain is normal.
On the `pair_bits_rot3` path, fold the rotate-by-19 variant into rotate-by-3 by swapping the two 16-bit halves of its second mask at compile time. The later half-lane sum is insensitive to exchanging those halves; confirm the bit/or and byte-shuffle order before replacing it.
The Marlin half magic base `0x6400` is 1024. Use Boolean table `0xEA` for `(word & mask) | base`.
The following step decodes the low nibble of each halfword in an offset-binary format; for signed two's-complement first convert with xor 8.

```cuda
uint32_t pair_bits;
asm("lop3.b32 %0,%1,%2,%3,0xea;"
    : "=r"(pair_bits) : "r"(packed), "n"(0x000f000fu), "n"(0x64006400u));
half2 u = __hsub2(bitcast_half2(pair_bits), bitcast_half2(0x64006400u));
half2 centered = __hsub2(u, broadcast_half2(8.0f));
```

The equivalent centered subtraction uses half base 1032 (`0x6408`), not 1024.
For BF16 (not FP16), `(b & 0x00ff00ffu) | 0x43004300u` constructs two lanes with base 128; BF16 spacing above 256 is two, so this OR is **not** a generic conversion of all uint8 codes.
Use seven-bit biased fields or a split high-bit correction according to the codec. Compare every input against a reference.

## Crossbar, ternary and vector table paths

CUDA `prmt.b32` / `__byte_perm(a,b,sel)` selects four bytes from `[a0,a1,a2,a3,b0,b1,b2,b3]`.
Example: `0x5410` selects `[a0,a1,b0,b1]`; avoid selectors with sign-replication bits unless intended.
For AMD `v_perm_b32`, selectors 0..3 index the second source and 4..7 the first. For `[a0,a1,b0,b1]`, use byte selectors `0x05040100` and sources `(b,a)` (or the matching `__builtin_amdgcn_perm(b,a,0x05040100u)`).
For six-bit block weights, produce low nibbles and high two-bit fields in matching lanes, then combine `lo | (hi<<4)` using shifts or Boolean instructions.

```c
uint32_t perm4(uint32_t a, uint32_t b, uint16_t sel) {
    uint64_t src = (uint64_t)b << 32 | a;
    uint32_t out = 0;
    for (unsigned lane = 0; lane < 4; ++lane)
        out |= (uint32_t)((src >> (8*((sel >> (4*lane)) & 7))) & 255) << (8*lane);
    return out; // plain selectors 0..7 only
}
int tq1_digit(uint8_t fixed_point_byte, unsigned position) {
    static const unsigned power3[5] = {1, 3, 9, 27, 81};
    uint8_t x = (uint8_t)(fixed_point_byte * power3[position]);
    return (int)((3u * x) >> 8) - 1;
}
```

The ternary `TQ1_0` idiom is `(b*3)>>8` on fractional base-3 bytes, not on ordinary base-3 integer rank. Validate actual format-order and padding; the scalar function assumes position 0–4.
`TQ2_0` already packs two bits per trit; extract, map representation to signed codes, and use AVX2 `_mm256_sign_epi8(ones, signed_trits)` for sign/zero.
For sign transfer on 8-bit dot input, negating `-128` in an 8-bit lane yields `-128`, not +128. Exclude it by format or widen/fallback.
With unsigned-biased `255` and signed `127`, an AVX2 saturating pair can reach `2*255*127=64770` versus 32767 representable; prove the pair range or use non-saturating widening.
Intel AVX512-VBMI+VL `VPMULTISHIFTQB` uses byte-specific right shifts inside each 64-bit lane; `Q2_0` masks the results to two bits.

```c
// For each 64-bit lane, source low 16 bits hold 8 adjacent 2-bit codes.
__m256i ctrl = _mm256_set1_epi64x(0x0e0c0a0806040200ULL);
__m256i codes = _mm256_and_si256(_mm256_multishift_epi64_epi8(ctrl, packed),
                               _mm256_set1_epi8(3));
// AArch64 NEON: each unsigned nibble is a 16-entry table index.
int8x16_t w = vqtbl1q_s8(signed_table, vandq_u8(bytes, vdupq_n_u8(15)));
```

Mask/shift fallback must preserve lane order before dot, including the upper nibbles and tails. ARM register table lookup does not need a memory lookup for every code.

## Reversed tape and procedural TFQ6

uzu's Metal `matmul/gemm/common/quantized/trellis.h` uses a backward LSB-first tape. The generator and decoder agree on transition width per expert and restart intervals 0/40/48/64/128.
For `C` columns of vector width `V` and `T` transition bits, each block uses `B=16+(C/V-1)*T` bits. For state `i` of block `b`, read the 16-bit little-endian field at `b*B+B-16-i*T`.
Connected rows round to bytes; independently restarted rows round their total byte length to 16. The audited loader uses two or three words per vectorized window, with a safe partial loader at unpadded ends.
This scalar reference consumes three or fewer bytes per state and implements the exact lane map. The caller validates row size, the bit extent and the existence of a second state for vector width two.

```c
uint32_t reversed_state16(const uint8_t *row, size_t bit) {
    size_t i = bit >> 3;
    unsigned s = bit & 7;
    uint32_t x = row[i] | ((uint32_t)row[i + 1] << 8);
    if (s != 0) x |= (uint32_t)row[i + 2] << 16;
    return (x >> s) & 0xffffu;
}
uint32_t folded_trellis_hash(uint32_t state) {
    uint32_t h = state * 0xcfccb83fu + 0x584b4aa3u;
    h = (h ^ (h >> 16)) * 0x85ebca6bu;
    return h ^ (h >> 16);
}
uint32_t trellis_biased4(uint32_t state0, uint32_t state1, bool pairs) {
    uint32_t h = folded_trellis_hash(state0);
    if (pairs) h = (h & 0xffffu) | (folded_trellis_hash(state1) << 16);
    uint32_t out = 0;
    for (unsigned j = 0; j < 4; ++j) {
        unsigned b = (h >> (8u*j)) & 255u;
        unsigned sum = 0;
        for (unsigned i = 0; i < 8; i += 2) sum += (b >> i) & 3u;
        out |= (8u*sum + ((3u*(b & 15u)) & 15u)) << (8u*j);
    }
    return out;
}
```

The four independent two-bit uniforms sum to an Irwin–Hall-like discrete shape, plus low-nibble dither. On device, collapse the scalar digit loop into byte lanes: use `x-3*((x>>2)&0x33333333)` for pair sums, combine nibbles, then add dither masked by `0x0f0f0f0f`.
For width four use all hash bytes of one state; for width two combine low folded halves of consecutive states. Dot biased bytes and subtract `54*activation_sum` in the same scale domain.
Keep this path distinct from uzu's other procedural Gaussian variants; file compatibility depends on encoder version and tape order.
This trades a divergent lookup table (LUT) and shared memory bank conflicts for fixed packed word reads and multiply/bit arithmetic.

TensorFold Vulkan TFQ6 synthesizes four int8 weights in one word using SIMD-within-a-register (SWAR) and SHA-256 initialization constants as multipliers, not a cryptographic digest.
Inputs are a sliding 18-bit state and four exact byte-separated corrections from the fine planes. Rates `r=7..12` encode `r/2` bits per weight.
The following is the format-compatible state/fine-to-word stage. All operations on words use unsigned modulo 2^32 arithmetic.

```c
uint32_t tfq6_mix(unsigned r, unsigned step, uint32_t state, uint32_t fine) {
    const uint32_t A[4] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef373u, 0xa54ff53bu};
    const uint32_t B[4] = {0x510e527fu, 0x9b05688du, 0x1f83d9abu, 0x5be0cd19u};
    const unsigned ma[6] = {1,2,3,3,3,3}, mb[6] = {3,5,5,5,2,2}, bias[6] = {89,53,3,3,8,8};
    const uint32_t nib = 0x0f0f0f0fu, byte_ones = 0x01010101u;
    uint32_t rot = ((state >> 7) | (state << 11)) & 0x3ffffu;
    uint32_t x = state*A[step%4], y = rot*B[step%4];
    uint32_t c = (x & nib) + ((x >> 4) & nib) + (y & nib) + ((y >> 4) & nib);
    unsigned t = r - 7;
    return (c*ma[t] + fine*(2*mb[t]) + bias[t]*byte_ones) ^ 0x80808080u;
}
```

Use `coarse_bits = (r&1)?6:8`, `coarse_words=2*coarse_bits`, `fine_bits=(r-3)/2`.
Read state at coarse stream bit `14+(step+1)*coarse_bits`: combine previous word left-shifted by the remainder (seed `0x9e375a5a` if none) and current word right-shifted by its complement, then shift the window right 14.
At zero remainder only use the previous word. Treat confirmed out-of-range final current word as zero.
For `fine_bits=3`, combine bitplanes at `step/8`, `step/8+8`, `step/8+16`, shifted by `step%8` and masked with `0x01010101` each.
Otherwise `per=8/fine_bits`; take `fine[step/per] >> (fine_bits*(step%per))`, then mask each byte by `(1<<fine_bits)-1`.
Use an integer signed-byte dot with 128-wide quantized activation panels; the producer rotates with a Hadamard butterfly, computes max/127 and rounds even. Apply per-block scale in a stable FP32 epilogue.
Verify all rates and lane mapping against encoded fixtures and use precise arithmetic on Vulkan if contraction or reassociation would change the intended result.

## Qualification

- Inspect all target binaries for spills and unexpected table loads; check throughput cold and warm before replacing an established LUT, and audit exact per-backend compiler/shader build flags (`-fno-finite-math-only -fno-associative-math`, `-fno-lto` on CPUID probes, CUDA `sm_*a` + `-DCUTLASS_ENABLE_GDC_FOR_SM100=1` + ARM64 `setarch -R nvcc`, Metal `-fmetal-math-mode=safe -fmetal-math-fp32-functions=fast`, Xe2 `128-GRF` vs `256-GRF`, Vulkan `#if` stripping) against the [compiler and shader flags checklist](../../../../docs/checklists/compiler-and-shader-flags.md).
- Compare all legal codes, adversarial signs, machine words across boundaries, odd tails and format exception policy.
- Match solo, padded batch and speculative answers, then compare fixed logical shapes as hardware-specific kernel families change.
- Reject a layout where unsupported instructions, fixed split sizes or bias cancellation alter accuracy rather than failing gracefully.
