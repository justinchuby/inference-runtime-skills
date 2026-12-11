# Kernel engineering 101: from one dot to tiled attention

Keep one reference and one fixture across central processing unit (CPU),
CUDA and Metal. First learn who may read each byte and who owns each output.
Then optimize the measured resource. Start with the
[performance primer](genai-perf-primer-for-novices.md) and current
[compiler and shader checklist](../../../../docs/checklists/compiler-and-shader-flags.md).

## 1. Write a scalar strided GEMV oracle

General matrix-vector multiplication (GEMV) here computes
`y[n] = sum_k W[n,k] * x[k]`. `N` is output rows and `K` is reduction extent.
Logical axes differ from physical strides. A slice can be misaligned,
and padding bytes are not math inputs. Define `K=0` as zero without
dereferencing inputs for this fixture; check the runtime API before using it.
Pick an accumulator and final cast explicitly. The following CPU-only lab
uses Python float64 products and `math.fsum`; exact small integer fixtures
also make it a usable witness for a float32 leaf.

```python
import math


def oracle(x, w, n, k, row_stride, x_stride, w_stride, x_base, w_base):
    return [
        math.fsum(
            x[x_base + j * x_stride] * w[w_base + i * row_stride + j * w_stride]
            for j in range(k)
        )
        for i in range(n)
    ]


def fixture(k):
    x = [float("nan")] * (2 * k + 1)
    pitch = 3 * k + 5
    w = [float("nan")] * (2 * pitch)
    for j in range(k):
        x[1 + 2*j] = 1.0
        w[2 + 3*j] = float(j + 1)
        w[2 + pitch + 3*j] = -2.0
    return x, w, pitch


for k in (0, 1, 7, 31, 32, 33):
    x, w, pitch = fixture(k)
    expected = [k * (k + 1) / 2, -2 * k]
    assert oracle(x, w, 2, k, pitch, 2, 3, 1, 2) == expected

x, w, pitch = fixture(33)
assert oracle(x, w, 2, 32, pitch, 2, 3, 1, 2) != [561, -66]  # lost tail
assert math.isnan(oracle(x, w, 2, 33, pitch, 1, 3, 1, 2)[0])  # wrong stride
```

Save that block as a local lab file or run in a Python interpreter.
`K=33` gives `[561,-66]`; truncation at 32 gives `[528,-64]`.
Track input and output bounds and guard bytes separately; poisoning padding
checks numerical use but is not a sanitizer. To isolate model-specific errors,
reuse the [op conformance harness](../../../../skills/common/new-model-bring-up-and-golden-parity/references/op-conformance-harness.md).

## 2. Parallelize the same dot without changing eligibility

**CPU:** single instruction, multiple data (SIMD) evaluates several products
per vector. Use a scalar reference for unsupported strides or unsupported
CPU/OS features. For contiguous full vectors, try compiler autovectorization
of a product loop before writing intrinsics. Handle the last partial tile
with a scalar remainder or correctly masked loads. Vectorizing reduction
changes addition order; compare to the authorized accuracy contract.

```text
for each output row n:
    if strides or feature bits disallow vector path: call scalar row; continue
    for j in full_width_chunks(K):
        lanes += load_x(j) * load_w(n,j)
    out[n] = horizontal_sum(lanes) + scalar_tail(n)
```

The same layout translated to a graphics processing unit (GPU) maps one
subgroup to one output. Neighboring lanes read neighboring channels for
coalescing; a contiguous per-lane vector is only worthwhile if peer lane
addresses and alignment still make efficient transactions. A `float4`
load needs an eligible base plus offset, suitable row pitch and a complete
four-value extent. Start with scalar lane loads.

**CUDA teaching leaf:** launch `N` blocks of **exactly 32 threads**, one
complete warp per output. Pass offsets in elements; no lane exits early.

```cuda
__global__ void dot_rows(const float* x, const float* w, float* out,
                         int k, int row, int xs, int ws, int xb, int wb) {
    const int lane = threadIdx.x;
    const int n = blockIdx.x;
    float sum = 0.0f;
    for (int j = lane; j < k; j += 32)
        sum += x[xb + j*xs] * w[wb + n*row + j*ws];
    for (int bit = 16; bit > 0; bit /= 2)
        sum += __shfl_xor_sync(0xffffffffu, sum, bit);
    if (lane == 0) out[n] = sum;
}
```

**Metal teaching leaf:** dispatch one full simdgroup per output row.
Query `threadExecutionWidth` and match `threadsPerThreadgroup` to it;
this exercise requires a power-of-two width and no extra groups. The
Metal Shading Language keyword `device` denotes device-visible memory.

```metal
#include <metal_stdlib>
using namespace metal;
struct Params { uint k, row, xs, ws, xb, wb; };
kernel void dot_rows(device const float* x [[buffer(0)]],
                     device const float* w [[buffer(1)]],
                     device float* out [[buffer(2)]],
                     constant Params& p [[buffer(3)]],
                     uint n [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]],
                     uint width [[threads_per_simdgroup]]) {
    float sum = 0.0f;
    for (uint j = lane; j < p.k; j += width)
        sum += x[p.xb + j*p.xs] * w[p.wb + n*p.row + j*p.ws];
    for (uint bit = width/2; bit > 0; bit /= 2)
        sum += simd_shuffle_xor(sum, ushort(bit));
    if (lane == 0) out[n] = sum;
}
```

Upload the same `fixture(33)` buffers and parameters as the CPU oracle;
read back two outputs only after completion. For `K=1` or `0`, lanes
without data contribute zero **and still participate**. Never use a full
participation mask on a partial CUDA warp or shuffle from an inactive
partner. If using a partial subgroup, use a reduction designed for its
actual participation domain. Inspect the selected leaf and measure the
fallback separately rather than trusting a kernel name.

**Integer trap:** `VPMADDUBSW` performs unsigned-byte × signed-byte
products and saturates each adjacent pair into signed 16 bits.
`2 * 255 * 127 = 64,770 > 32,767`; widening the saturated result later
cannot recover the lost `32,003`. The nearby negative case with `-128`
is `-65,280 < -32,768`. Use a proved input range, widen before the pair
sum, or dispatch a wide-dot instruction with the correct zero-point
contract. See the [x86 CPU skill](../../../../skills/platforms/x86-cpu/x86-avx512-amx-numa-and-hybrid-moe/SKILL.md).

## 3. Tile, then decide whether to double buffer

For several rows sharing data, load a useful tile into shared or
threadgroup static RAM (SRAM). One buffer needs a producer-ready barrier,
and a reader-retired barrier before reuse. Count padded bytes and bank
mapping, not just the mathematical tile size.
With a second buffer, a producer can stage tile `j+1` while consumers use
tile `j`, but only after its old readers and before its new readers.
Name these events explicitly. If no producer stall is visible, the extra
buffer and barriers can reduce performance.

Model active blocks as the minimum of register, shared-memory, warp/thread
slot, and architectural limits. On a device with 65,536 32-bit registers,
256 threads at 128 registers/thread consume `32,768` registers, permitting
two blocks by that constraint. At 129, each needs `33,024`, and two need
`66,048`; at most one fits before any allocation rounding. Real rounding
can impose the cliff earlier. Independently, with a hypothetical `96 KiB`
shared-memory budget and `28 KiB` per stage, one stage allows at most three
blocks; two stages at `56 KiB` allow at most one.

Check rounded allocation, achieved occupancy, spills into local memory,
bank conflicts, instruction count and bytes per wave. Higher occupancy
alone does not prove a faster leaf. Compare a synchronous tiled baseline
with the double-buffered candidate before moving to asynchronous copies.

## 4. Derive and implement stable online softmax

Attention averages values with normalized exponentials of scores. A tile
stores a maximum `m`, mass `l = sum(exp(score-m))`, and numerator
`o = sum(exp(score-m)*value)`. When the maximum increases, each old
weight must shrink by the same factor. For eligible tiles A and B:

```text
m = max(ma, mb)
wa, wb = exp(ma - m), exp(mb - m)
l = wa*la + wb*lb
o = wa*oa + wb*ob
y = o/l  # once after merging the final tile
```

Each singleton starts with mass `1` and numerator equal to its value.
For `(score,value)=(0,3),(ln 2,9)`, the common max is `ln 2`.
Mass is `0.5+1=1.5`; numerator is `0.5*3+9=10.5`; output is `7`.
With the second entry causally masked in the earlier query row,
that row must output `3`, not `7`.
Skip empty/all-masked tiles before subtracting `-Inf - -Inf`.
For an entirely masked row follow the declared policy (e.g. zero output
for this lab), not a spontaneous `0/0`. Use an FP32 (float32) accumulator
unless the contract explicitly requires another type. Algebraic equivalence
does not imply bitwise equality across merge orders.

Compare streamed to materialized softmax with ragged rows, a causal mask,
and at least two split counts. Plant a dropped rescaling factor; the two-score
fixture should fail. Next run the same learned scale, bias and output
casts as the real operator.

## 5. Measure the right cache regime before changing instruction sets

1. Capture actual dispatch, tensor layouts, useful bytes/op, compiler flags and launch completion timing.
2. Warm one stable fixture for steady hot-cache measurements.
3. Rotate at least four weight replicas totaling at least twice the relevant last-level cache (LLC) capacity for the cold comparison.
4. Interleave baseline and candidate in A/B/B/A order; record temperature, clocks and shape neighbors.
5. Inspect hardware counters, output guard bytes and dispatch proof, then run serving and quality receipts.

For this FP32 GEMV the unique weight reads are `4*N*K` useful bytes before
padding. `x` may be reused across rows, so measure actual traffic at the
limiting level. A tiny resident fixture is for correctness, not a cold
model proxy. Increase fixture size or rotated replicas until counters
support the claim; do not copy cold working sets into cache just before timing.
If vector/warp leaves already hit sustainable bandwidth, cutting arithmetic
instructions without changing bytes cannot deliver a large fixed-traffic gain.

Advance only after the [five gates](../../../../skills/common/five-gate-verification-and-negative-results/SKILL.md).
Then select the relevant [CUDA architecture](../../../../skills/platforms/cuda-nvidia/blackwell-sm100-vs-sm120-kernels/SKILL.md)
or [Metal architecture](../../../../skills/platforms/apple-silicon-metal/metal-simdgroup-nax-and-quant-kernels/SKILL.md).
Advanced matrix instructions, swizzled shared memory and cache bypasses
are conditional optimizations, not prerequisites for a correct portable leaf.
