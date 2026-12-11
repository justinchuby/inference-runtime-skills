# RISC-V CPU inference: RVV 1.0 and SpacemiT IME1/IME2

Build a scalar oracle and dispatcher first; keep standardized RISC-V Vector
(RVV) and vendor matrix leaves separate. An IME2-aware repack does not imply
an IME2 kernel supports every operator or weight format.
This checklist is a bring-up path, not a claim of a measured silicon win.

## Discover usable ISA without taking SIGILL

- [ ] Record SoC, core mask, silicon stepping, kernel, firmware, toolchain,
      enabled vector userspace state, and memory channels/bandwidth.
- [ ] Build launcher, fallback and feature detection at the baseline ISA.
      Keep RVV/IME in separately targeted functions or objects; prevent LTO
      or auto-vectorization from moving extensions into startup paths.
- [ ] On Linux use the [RISC-V hardware probing interface](https://docs.kernel.org/arch/riscv/hwprobe.html)
      against the actual allowed worker CPUs. `RISCV_HWPROBE_KEY_IMA_EXT_0`
      with `RISCV_HWPROBE_IMA_V` denotes standard V support.
- [ ] Check the syscall/wrapper result and returned key. Unknown keys are
      returned as `key=-1`; syscall unavailable/denied is not vendor support.
      Check OS vector-state policy before creating or dispatching workers.
- [ ] Intersect capabilities across eligible CPUs, or pin to a proven subset.
      Boolean bits returned by `riscv_hwprobe` are ANDed across that set;
      vendor/architecture/implementation values need a consistent set.
- [ ] Require a kernel/vendor-supported discovery contract for IME1 and IME2.
      Generic V and vendor ID alone do not prove a specific vendor extension
      or userspace context support. Unknown combinations fall back to RVV
      when attested, otherwise scalar. Don't execute a probe opcode to trap.
- [ ] Check the selected native binary and fallback disassembly. On a
      baseline host all non-specialized startup and error paths must run
      without reaching a vector or vendor instruction.

Avoid inferring V from `rv64g` or a board name. A kernel that can schedule
the required vector state matters just as much as an instruction decoder.
If the affinity contract changes, reevaluate before executing tuned leaves.
Only read `vlenb` after the V path is legal; use it for tuning, not correctness.

## Build a vector-length-agnostic baseline

`VLEN` is bits per vector register, `SEW` is selected element width, `LMUL`
is the register grouping multiplier, and `vl` is the actual active length.
`VLMAX = LMUL*VLEN/SEW` when the selected vtype is legal.

| VLEN | `e8,m1` VLMAX | `e16,m1` VLMAX | First tail sizes to test for `e8,m1` |
| --- | ---: | ---: | --- |
| 128 bits | 16 | 8 | 15, 16, 17, 31, 32, 33 |
| 256 bits | 32 | 16 | 31, 32, 33, 63, 64, 65 |
| 512 bits | 64 | 32 | 63, 64, 65, 127, 128, 129 |

```text
remaining = logical_count
while remaining != 0:
    vl = vsetvli(remaining, chosen_SEW, chosen_LMUL, tail_policy, mask_policy)
    load_and_process_exactly(vl)
    advance_input_and_output(vl)
    remaining -= vl
```

Advance by the returned `vl`, not by a fixed vector width or presumed
`min(remaining,VLMAX)` split. Keep format groups separate from hardware
vector chunks: one block's scale must never cross into the next block.
Use undisturbed tail/mask policy if inactive lanes are live on the next
iteration, or reduce/reinitialize only the active lanes.
Changing vtype mid-iteration can change available lanes; preserve an explicit
element-count invariant through widening and narrowing.

- [ ] Implement a `vwmacc` widening multiply-accumulate with the correct
      signed/signed, unsigned/unsigned, or mixed signedness variant.
      At `SEW=8` the widened result is 16-bit, not 32-bit.
- [ ] For full-range byte dots, widen byte products and reduce promptly into
      32-bit or sign/zero-extend inputs and use `e16 -> e32` `vwmacc`.
      Calculate the maximum unreduced lane sum; two `(-128)*(-128)` terms
      already exceed signed INT16 max. Account for zero-point corrections.
- [ ] Keep accumulators in range and pin horizontal reduction order where
      exact replay is required. Compare integer dots before scaled FP32 output.
- [ ] Sweep legal `LMUL` values, including fractional groupings where useful.
      A widened accumulator has destination effective LMUL of `2*LMUL`;
      starting at `m4` can use eight registers per destination group.
- [ ] Inspect spill/reload instructions and stack bytes around the hot loop.
      Extra rows, masks and scales share 32 architectural vector registers;
      more LMUL can lose after widening, quant unpack or compiler unrolling.
- [ ] Test misaligned logical rows (within platform alignment policy), guard
      pages, odd block boundaries, zero length and distinct per-block scales.

For quantized decode, compare grouped RVV dot to a cold scalar reference
with identical inputs. A wider strip does not guarantee more useful
operations per cycle or more DRAM bandwidth.

## Add vendor matrix tiles behind format-specific gates

Treat SpacemiT IME1 and IME2 as distinct instruction/layout contracts.
Query feature, kernel build, operand types, tile extents, K multiples,
accumulator type and supported operations before initializing a repack.
An optimized dense path does not automatically implement routed experts.

| Source encoding | What to preserve through tile pack |
| --- | --- |
| `Q4_0` | Per-block FP16 scale and 32 offset-coded four-bit weights with signed dequantization; test nibble placement and encoded zero |
| `Q8_0` | Per-block FP16 scale and 32 signed byte codes; preserve code signedness and activation/weight role |
| `MXFP4` | Block shared scale and nonlinear four-bit codes (e.g. E8M0/E2M1 for OCP MXFP4); preserve exact dialect and rounding |
| `Q4_1` | Scale and minimum/offset; a supported HP tile path here does not establish support for all four-bit formats |

1. Build a byte-exact decoder for the original serialized blocks.
2. Define the packed descriptor: tile order, lane order, input stride,
   per-group scale/offset order, alignment and reduction dimension.
3. Write row and K tails with format-correct zeros and mask logical stores.
4. Verify each supported layout against the descriptor and a reference;
   don't use the ISA leaf's own unpack as the only oracle.
5. Cache immutable repacks by weight identity, quant format, tile-ABI version
   and eligible ISA. Never load an IME1 pack under an IME2 descriptor.
6. Measure repack peak and startup time including simultaneous source bytes.
7. Keep scalar/RVV selection callable if a tile, dtype, mask or memory budget
   is unsupported; confirm the selected leaf is actually entered.

Use a diagnostic block with distinct nibbles/bytes and scales, an odd K
group, all-lowest signed codes and a poisoned unused output tail.
Check a partial tile against the same baseline on every supported ISA tier.
Check runtime route and repack counts independently from numerical parity.

## Qualify the cold crossover on real hardware

| Sweep | Capture |
| --- | --- |
| `M=1,2,4,8,16,32,64`, production prefill and ragged tails | Scalar/RVV/IME separately; runtime active leaf; pack, kernel and end-to-end ms |
| Warm vs. cold | Four or more weight replicas with total footprint at least twice relevant LLC, plus warm repeated-weight controls |
| Worker count and placement | Pinning, first touch, CPU frequency, temperature, local/remote traffic, spills |
| Startup vs. reused | Repack wall time, bytes and peak RSS; separate on-disk cache hits when supported |
| Serving | Paired A/B/B/A TTFT, TPOT and useful tokens/s with concurrent load and quantization parity |

Fit the dispatch knee where IME tile setup, pack and idle rows are repaid
by the measured compute gain versus RVV. Amortize one-time repack only
over an observed reuse window; include extra bytes moved per step.
For illustration, a 6 ms repack and 0.2 ms saved per reused invocation take
30 invocations to break even before resident-memory costs.
Keep `M=1` on RVV if the matrix path is faster only on warm repeated weights.

With the same worker mask, compare local sustained bandwidth against the
matrix path's measured traffic, including any full-size expanded tiles.
If the expanded pack raises traffic or evicts KV, repeat the comparison
with a realistic populated context instead of an empty attention cache.
Run a separate comparison with a cache-hot model sized below LLC so the
receipt makes clear which benefit comes from compute rather than DRAM.
Report a supported-but-slower result as such instead of changing the fixture.

Under the repository's [five-gate checks](../../skills/common/five-gate-verification-and-negative-results/SKILL.md),
look for at least 1.015x serving gain above paired noise in required cells,
with no contract regressions. Use emulation for correctness, not promotion.

## Provenance and release receipt

- [llama.cpp `a8575a3`](https://github.com/ggml-org/llama.cpp/commit/a8575a3ef4e2631d0540b2879fff86ad8411dbf6)
  restores SpacemiT RVV Gated Delta Net dispatch with a reference path.
- [llama.cpp `81f21f4`](https://github.com/ggml-org/llama.cpp/commit/81f21f4b27fc8252f11404a006744045aac5ea6e)
  routes the Q4_1 32x256 case through the HP kernel.
- [llama.cpp `b65bf69`](https://github.com/ggml-org/llama.cpp/commit/b65bf69213d72a1bb0c9648fad26ac7adf9e73ea)
  enables IME2 dense MXFP4 repack. These code receipts establish mechanisms,
  not a matched cross-device speedup.

Record which exact board, ABI, VLEN, firmware and layouts passed each row
of the dispatch matrix. Force unknown-probe, unsupported-pack and short-tail
red controls before enabling vendor defaults. Promote to a standalone platform
playbook only after parity and a cold serving crossover are reproducible.
