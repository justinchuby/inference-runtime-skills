# On-device LoRA, test-time adaptation and looped depth

The [multi-model skill](../SKILL.md) deals with serving already-trained
adapters. This guide adds a local optimizer and the publication boundary
for mutable weights, then a separate inference case where the same base
layers execute at multiple depths. Treat those as distinct features.

## 1. Train a small, well-defined update

For row input `X`, use `Y = X*W0 + s*(X*A)*B` with frozen base `W0`,
`A[in,rank]`, `B[rank,out]`, and the declared scale `s` (often `alpha/rank`).
Train only the selected factors and any explicitly enabled small parameters.
Freeze base storage, quantizer/scales and any tied aliases. The backward pass
still needs the base operator for input gradients: freezing does not remove
those math or activation costs.

1. Keep the base weights in the inference quantization format.
2. Dequantize individual tiles for the forward and required input gradients,
   or use a backend with correct frozen-weight gradient support.
3. Use FP16 or FP32 factors for forward compute; maintain FP32 masters,
   accumulated gradients and optimizer state by default.
4. With FP16 compute, scale loss if needed, unscale before clipping, and
   reject nonfinite gradients before updating anything.
5. Match dropout/RNG, masking, scaling and weight-decay settings between
   checkpointed and reference runs. Do not apply inference-time dropout.

Trainable low-rank increments can be small relative to existing factors.
Direct low-bit rounding of `A`/`B` can erase successive updates or destroy
directions that cancel or interact at expansion. Quantized Adam moments can
also zero gradients' history, distort variance/epsilon scaling, or underflow
early. These failures are possible, not proof all designed low-bit optimizers
are unusable. Qualify any alternate separately against update-norm,
direction, held-out loss and output parity. A small adapter gives little
memory reason to quantize these arrays before measuring the real peak.

With one `4096 x 4096` projection and rank 16 there are 131,072 trainable
values. FP16 forward copy (256 KiB), FP32 masters (512 KiB), two FP32 Adam
moments (1 MiB) and FP32 gradients (512 KiB) total 2.25 MiB, before temporary
optimizer/activation bytes. Count trainable modules and simultaneous
training/serving copies, not just the adapter file size.

## 2. Make backward fit in unified memory

Use layerwise or segment activation checkpointing: retain boundary tensors
and replay interiors during backward. A quantized, frozen base can still
produce large training activations, attention masks and dequant scratch.
Unified memory architecture (UMA) does not make scratch free or remove
the need for explicit process/device lease limits.

```text
for segment in model_order:
    save_boundary(segment.input, rng_snapshot, mask_and_position_ids)
    carry = forward_segment(segment, carry, pinned_training_generation)
for segment in reverse_model_order:
    restore_rng_and_replay(segment, saved_boundary, pinned_training_generation)
    accumulate_fp32_adapter_grads(segment)
validate_then_optimize()
```

Budget base storage, optimizer, training checkpoint and replay peak,
transient dequant buffers, OS/display reserve, live serving KV and both
adapter generations during swap. Record high water at forward, backward,
optimizer and publication. Track memory pressure/page stalls, not
only GPU allocator statistics. Use exact shapes or bucket with masks.
Detach inference cache from the training tape; recompute rather than using
stale K/V under a different adapter or loss path.

Reduce sequence length or microbatch before dropping accuracy precision.
Use gradient accumulation for a fixed total effective batch, normalizing
over valid examples/tokens consistently. Check gradient parity under
checkpointing including dropout and the final ragged microbatch.
Measure replay overhead against memory saved. Yield to serving or
abort training before a device-pressure cliff, and discard working state
after an interrupted or skipped step.

## 3. Treat test-time adaptation (TTA) as a bounded experiment

Choose authorized local learning data, the loss and a fixed optimization
budget. Use a held-out check or a known acceptance policy; falling training
loss alone does not justify replacing the serving adapter.
Never train on evaluation labels or leak adapted parameters or examples
across tenants. Define what persists vs. resets on request/session end.
Keep adaptation opt-in and maintain rollback to the last verified snapshot.

| Limit | Record |
| --- | --- |
| Time and work | Max tokens, microbatches, steps, time and thermal budget |
| Stability | Finite loss/gradients, clipping bounds and update norm relative to baseline |
| Quality | Held-out evidence, base/no-adapter comparison and drift guard |
| Storage | Owner/tenant, base digest, factor format/shape, policy, training revision |

Use private mutable training buffers. On a successful optimizer step and
any subsequent publish, weights and KV identity must change together:

1. Stop reading any training KV produced with pre-step values, even if an
   optimizer step moved only a few factors.
2. Build an immutable serving generation from completed weights; retain the
   previous generation for in-flight requests or refuse a mid-stream swap.
3. Key prefix/KV and derived cached state on tenant, base identity, adapter
   digest/generation and layout/policy. Invalidate or salt caches at the
   step boundary; an adapter name, rank or slot number is insufficient.
4. If a conversation opts into the new adapter, replay committed context
   under it before decoding; never append new-version KV to old pages.
5. Publish the new weights plus generation only after producer fences.
   Release old weight and KV pools after their last consumer; on rollback
   use only a verified exact matching snapshot and scoped state.

For training abort and skipped nonfinite steps, preserve the old serving
generation unchanged. Plant stale cached logits under a recycled adapter
slot, and require a cache miss after a private or public generation advance
where that cache is consumed. Inactive generations may remain leased,
not silently reinterpreted as current ones.

## 4. Model looped depth as distinct visits

Executing a base layer multiple times can share immutable base weights.
Sharing the **adapter parameters** across visits is a separate choice;
checkpoint/export metadata must specify whether factors are shared,
iteration-specific, pass-gated or apply to a final coda.
Shared parameters do not imply shared activation, KV, recurrent state,
cross-visit mixer or scratch where liveness overlaps.

| Choice | Layout and behavior |
| --- | --- |
| Shared adapter | One factor tensor per adapted module; validate intentionally shared math and accumulate gradients from every visit if training is supported |
| Distinct per iteration | Key factors by `(layer, visit, projection)`; account for extra memory and validate each visit's scale and dimensions |
| Pass-gated/mixed | Apply only to the declared visits; isolate state for each execution and bind mixers/anchor policy into identity |

For a loop adapter, attest base shape, layer range, requested pass count,
factor widths and adapter digest; include visit index in diagnostics and
execution state. Bind reusable bundles to schedule/depth, adapter digest,
model/dtype and arithmetic version. An ordinary depth-one configuration
must preserve the base behavior when specified; never silently skip a
failed adapter load or substitute a nearby supported depth.

[TensorFold `f796b9ac5`](https://github.com/ashhart/TensorFold/commit/f796b9ac52ffc9aeb4a0e01edbc1383f5be171ee)
shows one inference-only `--loop-adapter` with explicit depth, pass-gated
LoRA and per-execution state for looped dense BF16 Qwen. It refuses training
and other unsupported modes in that path. [MLX-LM LoRA](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/lora.py)
is a separate training entry point, not evidence that that loop path trains.

## 5. Release gates

- Compare initial zero-update output, one optimizer step and a brief
  multi-step local run with a high-precision reference on identical examples.
- Compare checkpointed vs. uncheckpointed gradients and outputs;
  include tiny updates, rejected nonfinite steps and microbatch tails.
- Measure cold/warm training wall time and peak UMA with concurrent
  serving. Record slowdown and before/after adaptation task quality.
- Verify paused requests remain on their old version; new requests and
  resumed context cannot hit old KV under the new version or another tenant.
- Compare depth-one, shared and distinct visit policies against a serial
  oracle; deliberately swap visit weights and load wrong-depth saved state.
- Preserve the receipt with model/adapter identity, training budget,
  precision, convergence, serving regression and state-invalidation evidence.
