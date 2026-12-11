# Generative output heads: flow matching, guidance and streaming decode

Use this alongside the [multimodal skill](../SKILL.md) and its
[media engineering playbook](vision-audio-tts-and-ple-playbook.md).
An encoder makes inputs to the language model; these output heads make
latents, images or audio from conditioning. Time-to-first-token does not
measure when the resulting media is first usable.

## 1. Pin scheduler arithmetic

A flow-matching model predicts a velocity or another parameterization
defined at training time. In the simple velocity convention an Euler
update is `x_next = x + (t_next - t)*v(x,t,condition)`. Time may descend;
the sign belongs to the scheduler. Do not silently substitute a diffusion
epsilon-to-velocity conversion or another sampler's timestep/sigma mapping.
Record the trained parameterization, table values and endpoint convention.

1. Generate and store the timestep/sigma grid in FP32 or better.
2. Compute `dt`, sigma/log-sigma differences, ratios and UniPC solver
   coefficients in FP32 or better, including tiny-step guards from the
   intended reference scheduler. Do not subtract after a BF16 cast.
3. Keep the master latent and the scheduler-side predicted/noise conversion,
   multistep history and update in FP32. Cast a view for the model forward
   only where the network contract permits low precision.
4. Start UniPC at the available history order and handle terminal/zero-sigma
   branches explicitly. Do not construct `log(0)` or invert a zero interval.
5. Publish only completed steps and bind saved history to that request,
   schedule, timestep index and latent generation.

Example: `t=1` and `t_next=0.999` both round to `1` in BF16;
the correct Euler `dt=-0.001` becomes `0` if the conversion happens first.
Casting that result back to FP32 cannot recover the step. Keeping `dt` in
FP32 but rounding the updated master latent every step can still erase
small updates. The network's time embedding interface is a separate
numerical contract: check that its quantization does not alias trained
timesteps before treating a low-precision time input as interchangeable.

Test a constant velocity with a known endpoint, tiny steps near 1,
descending/increasing order as supported, schedule restarts and UniPC order
changes. Compare intermediate FP32 coefficients and final model outputs,
not only image thumbnails. Report per-step errors with fixed input/seed.

## 2. Batch classifier-free guidance (CFG) without mixing lanes

CFG evaluates the same latent and time against unconditional and conditional
inputs. Use the intended unconditional encoding (e.g. empty or negative
conditioning), not an arbitrary zeros tensor.
One forward can pack `[2*B,...]` as `[uncond batch; cond batch]`:

```text
xs = concat(x, x, batch_axis)
ts = duplicate_time_for_both_halves(t)
cs = concat(uncond, cond, batch_axis)
ys = denoiser(xs, ts, cs, matching_masks_and_positions)
y_uncond, y_cond = split_at(ys, B)
y_cfg = fp32(y_uncond) + s * (fp32(y_cond) - fp32(y_uncond))
x = scheduler_step_fp32(x, y_cfg)
```

`s` is guidance scale. `s=0` gives unconditional, `s=1` conditional in
this parameterization; other conventions name a strength offset differently.
Combine the model outputs before a single scheduler update. Account for
additional guided/unguided head fields (such as variance) according to
the checkpoint; don't blend every output field by habit.
Preserve lane-local masks and positions, cache identity, and latent/RNG
pairing. Adjacent requests may differ in conditioning length and scale.

| Choice | Measure before promotion |
| --- | --- |
| Sequential conditional/unconditional passes | Reference parity, lighter peak workspace; extra submissions and possibly repeated weight reads |
| One doubled-batch forward | Saved launch/weight traffic vs. workspace, tensor padding, graph bucket and KV/condition memory |
| Skip one branch | Only for a proven formula endpoint with no side effects; don't skip just because the negative text is empty |

On a 2x batch shape, peak intermediate activations are not free even when
weights are shared. If the binned path exceeds the live budget or hurts
concurrent text latency, fall back to sequential guidance with the same
numerical contract. Compare outputs before the scheduler update to localize
pairing errors; use deliberately different conditions and a permuted lane
negative control. A wider batch can change reduction order, not the intended
guidance formula.

## 3. Emit complete audio windows, not raw chunk ends

Treat codec/codebook prediction, vocoder and audio output as separate stages
with explicit sample indices and bounded queues. A causal vocoder carries
its convolution/recurrent state and transposed-convolution phase across
chunks; this includes stride and exact padding. A noncausal HiFi-GAN path
needs enough left context and right lookahead to cover the actual receptive
field, not an arbitrary short fade. Drop invalid halo samples after compute.

For inverse short-time Fourier transform (ISTFT), retain overlap sums and
normalization weights across frame batches. Honor window, hop, center
padding and actual analysis/synthesis window product. Emit a sample only
when no future frame can contribute; divide by the matching accumulated
weight where nonzero and handle boundaries as the offline reference does.
A waveform crossfade can hide a seam but does not restore missing context
or correct amplitude. Verify with a fixed impulse across the overlap.

```text
codec_frames = acquire_contiguous_sequence(expected_frame)
usable_audio, next_state = vocoder(codec_frames, left_history, right_lookahead)
publish_only_final_samples(usable_audio, next_sample_index)
retain_history_and_unfinished_overlap(next_state)
```

Keep overlap leases until the last consumer fence. EOS flush follows the
trained padding rule and produces exactly the expected sample count; do not
repeat the overlap twice or omit the last hop. Underflow is a reported event,
not extra generated silence counted toward first audio. Drop drains and
invalidate callbacks on cancellation or generation change.

### Image/video VAE decode

A variational autoencoder (VAE) can decode latent tiles when the architecture
allows finite spatial/temporal context. Align latent tiles to output strides,
include both halos, and retain only valid centers or use a specified overlap
blend. Normalize blend weights where tiles overlap and check colors at seams.
Treat global attention or spatial normalization as nonlocal; tiling such a
decoder changes the result unless the global computation is preserved.
Video chunks also retain temporal receptive field and timestamp order.
Report first complete displayable output separately from partial preview.

## 4. Price time to first audio (TTFA)

Measure request arrival to first **playable, committed audio** at the chosen
endpoint, and state whether device/network playback buffering is included.
Price queue/prefill, required codebook frames, lookahead, vocoder, transfer
and playout fill on the critical path. A sub-100 ms TTFA target is a workload
budget, not a feature guarantee.
At 24 kHz with hop 240 samples, one hop is 10 ms. Three required hops and
two future lookahead hops take 50 ms at real-time acquisition; illustrative
remaining costs of 28 ms model/queue plus 13 ms vocoder/transfer/planning
give 91 ms before extra playback buffering. Measure wall time directly when
the model produces frame batches faster than real time or stages overlap.

Track inter-chunk p99, underruns, sustained real-time factor and wasted halo
work. Validate with mixed text/audio/image arrivals and throttled devices
rather than optimizing TTFA at the expense of audible gaps later.

Record the absolute sample index and wall timestamp of first valid audio
plus subsequent chunks; keep codec-frame clocks separate from sample clocks.
An earlier packet that contains only context or provisional audio is not a
valid latency win. At short and ragged endings, verify that remaining queued
lookahead is drained once and held out of the measured payload when padded.

## 5. Evidence and release gates

- [TensorFold `0d7534b74` / #6719](https://github.com/ashhart/TensorFold/commit/0d7534b742d83d32ac73fc64b81b14af3b15c389)
  documents FP32 noise/FlowMatch/UniPC and CFG changes;
  [`439ddd9e3`](https://github.com/ashhart/TensorFold/commit/439ddd9e3fcbebc544acede7c06b6ab474e51c17)
  retains image LoRA A factors, a separate precision boundary.
- [llama.cpp `8a1d206f1`](https://github.com/ggml-org/llama.cpp/commit/8a1d206f1d2b4e45918b589f3165b4be232f7ba8)
  makes WavTokenizer cache-less; that does not attest a streaming equivalence or TTFA result.
- Plant BF16 time collapse, swapped CFG lanes and a missing overlap window.
  Require each to fail at its own boundary. Compare offline/streaming with the
  same inputs: sample count, discontinuities near joins, amplitude and quality.
- Record model and scheduler identity, seed, guidance, precision, frame/hop
  and lookahead, endpoint definition, cold/warm TTFA, p99 and peak memory.
