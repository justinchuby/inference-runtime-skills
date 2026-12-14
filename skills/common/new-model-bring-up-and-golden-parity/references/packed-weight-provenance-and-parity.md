# Packed-weight provenance and engine parity

Use this playbook when two runtimes load the same checkpoint family through
different conversion paths, or when introducing a packed-weight importer or
backend-specific repack. Run it before attributing logits or speed differences
to execution. For the source case study, see the
[BaseRT public-source audit](../../../../docs/forensics/basert.md).

## 1. Separate the two comparisons

- The **transport comparison** checks whether source and destination represent
  the same checkpoint after declared layout transforms.
- The **execution comparison** gives both kernels matching weights, inputs,
  positions, attention masks, and initial state, then compares their outputs.
- If conversion changes quantization, qualify it against the source checkpoint
  as a separate model-quality experiment. A good operator comparison against
  the new quantization does not establish the original checkpoint's quality.
- If weights cannot be matched, label the result as an end-to-end comparison of
  two artifacts. Common repository IDs and equal nominal bit widths are
  insufficient to isolate a kernel improvement.

## 2. Inventory at the tensor boundary

Record the following fields for each imported tensor. Keep the inventory and any
selected examples with the comparison receipt.

| Field | Why it matters |
| --- | --- |
| Source artifact revision, shard and payload digest | Keeps the experiment independent of moving tags and cache paths |
| Source and destination tensor identities and logical axes | Disambiguates transpose, expert axis, fused projections, and Q/K reorder |
| Logical shape and valid tail | Prevents padded channels from becoming model inputs |
| Codec, quantization axis, group size, code order and padding | Defines how to interpret packed bytes |
| Scale and offset/bias type, order, and digest | Captures precision and group mapping beyond nominal code width |
| Transform and payload mode | Distinguishes direct transplant, row permutation, split/stack, dense carry and requantization |
| Sharing and alias map | Separates tied output weights, storage reuse and deliberate extra copies |
| Target layout identifier and kernel admission | Records the device contract for any hardware repack |

Resolve overrides before any benchmark or numerical probe. Mixed-precision
profiles often match by role or tensor name. If rules are ordered, report which
rule won and verify that newly introduced roles were not silently captured by
a broad earlier rule. Include source tensors intentionally skipped or shared in
the inventory.

## 3. Verify each transform with a matching oracle

### Verbatim transfer

- Compare raw packed bytes and quantization metadata bytes.
- Validate group span, padding, and metadata offsets before decoding.
- Check logical values in an independent unpacker. Equal byte payloads can still
  decode differently if the destination records the wrong scale type or axis.
- Include a group whose codes do not span the full numerical range. This catches
  accidental dequantization and recalibration that can produce identical
  results on uniform or full-range fixtures.

### Packed permutation or layout repack

- Compute the expected logical mapping first. For whole-row permutations,
  move the row's packed codes and its scale and bias records together.
- If the transform changes grouping or requires a destination-specific layout,
  check unpacked values after applying the inverse layout mapping.
- Do not expect raw byte identity across different representations of the same
  values. For alignment or padded tiles, check only the logical coordinates,
  and check padding independently against the kernel contract.
- Include boundary rows, final partial tiles, independent experts and
  nonuniform scale/bias patterns. A single expert or repetitive data can hide
  axis and order mistakes.

### Dense carry

- Use the source codec to decode an independent reference tensor.
- Apply the specified cast once at the declared boundary and compare the
  emitted values. Include a value that changes at the target precision.
- Inspect the recorded output dtype and any layout transform. Avoid calling
  dense carry lossless unless the resulting values are identical under the
  defined arithmetic semantics.
- For mixed MoE, check small router/shared gates separately from the expert
  banks. A valid change to these tensors can still change expert IDs and
  therefore invalidate a kernel-only throughput comparison.

### Requantization

- Treat an intentional new grid, scale dtype, or group partition as a new
  quantized artifact with separate accuracy results.
- Refitting an affine range from already quantized values does not generally
  recover the original codes or scales. The original group may use only a
  subset of available codes.
- Re-open the emitted artifact and record the transform actually applied.
  Conversion flags and manifests describe intent and are not readback evidence.

## 4. Execute a first-divergence comparison

1. Run a small synthetic mixed-format fixture that exercises the enabled
   routes in one artifact. Include a negative test with mismatched group
   metadata or a tensor role the profile does not cover.
2. In the real model, inspect one tensor of each storage/role class and capture
   an embedding gather, a dense projection, router scores and selected expert
   IDs, plus a routed projection/merge where applicable.
3. Teacher-force the same tokens and positions through both runtimes from
   matching fresh state. Compare shaped taps and logits with the predeclared
   tolerance policy. If the router diverges first, replay its saved input
   before investigating downstream expert kernels.
4. If the execution path is quantization-dependent, compare the same-format
   scalar kernel against the optimized kernel. Compare the resulting model to
   the source precision separately.
5. Track distinct unsupported combinations. A converter that can produce a
   layout does not show that a particular backend supports it.

## 5. Report speed with a controlled identity

- Write down storage policy, actual selected path and backend target with each
  timed arm. Match prompt length, starting KV offset, batch and sampling.
- Split load, prompt processing, and generation. Avoid using unchanged model
  weight provenance to imply identical device representations.
- Keep outputs or selected shaped taps from the timed configuration. If
  verification used a debug build or altered kernel dispatch, identify which
  claims it can cover.
- Quantization changes can change router decisions, generated tokens, and the
  amount of work. Use the same teacher-forced stream for controlled kernel
  performance, then report a separately scoped free-run result if needed.

## Receipt example

| Item | Verification |
| --- | --- |
| Four-bit expert banks | Exact codes, F16 scales and biases after canonical row mapping |
| Eight-bit router stored dense | Values match independent source decode rounded to the declared output dtype |
| Repacked backend tile | Inverse-layout values match the canonical packed tensor |
| Runtime | Identical input IDs and positions, router IDs captured, logits within the recorded policy |
| Limits | Unsupported mixed groups and target layouts listed independently of measured throughput |

BaseRT's public mixed-MLX test demonstrates checking both verbatim packed
experts and dense gate outputs in the same bundle. Its converter rules and
tests support this method without requiring the proprietary engine's internal
kernel source. [Mixed fixture](https://github.com/basecompute/baseRT/blob/028bff9b5ae2737841dd03aa91eccca1825eb4b9/base-convert/crates/base-convert/tests/mlx_passthrough.rs#L150-L295) · [Profile resolver](https://github.com/basecompute/baseRT/blob/028bff9b5ae2737841dd03aa91eccca1825eb4b9/base-convert/crates/base-quant/src/profile.rs#L168-L187)

## Additional checks from import history

- Cover codes that straddle a storage word using an independently generated
  tiny fixture. Assert the logical unpacked shape, then compare reconstructed
  values using the rounding policy of the reference dtype. Include an expert
  batch dimension when the format packs a leading expert axis.
  [MLX odd-bit fixtures](https://github.com/basecompute/baseRT/commit/a48581a)
- Exercise catalog selection through fetch and loader admission on the actual
  target. Compare the parsed requested precision and the backend layout
  separately. Include a short precision request whose native variant has a
  qualified tag such as `q4mix`, plus a similarly named variant for another
  backend with incompatible scale layout.
  [CUDA native bundle fallback fix](https://github.com/basecompute/baseRT/commit/666a81a)
- For a mixed-precision exception tied to one tensor role, pin the resolved
  precision for each supported source naming convention and keep a small
  held-out prompt that reproduces the behavior that justified the exception.
  The Gemma 4 q4mix change used an identifier-copying observation to motivate
  an eight-bit K projection in the HF and GGUF rules.
  [Gemma 4 K projection rule](https://github.com/basecompute/baseRT/commit/9094677)
