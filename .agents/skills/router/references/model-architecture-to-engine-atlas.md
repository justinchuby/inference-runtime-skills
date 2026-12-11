# Model architecture to engine block atlas

The model family name is not an application binary interface (ABI).
Read a pinned revision of `config.json`, generation config, tokenizer, tensor
manifest, converter and reference forward. Record the fields actually
consumed, including defaults and missing fields. Do not copy dimensions or a
layer schedule from another variant. The
[Day-0 checklist](../../../../docs/checklists/new-model-bring-up.md) supplies
the proof order; the [capacity worksheet](capacity-and-roofline-feasibility-worksheet.md)
prices the resulting layout and liveness.

## Decode a checkpoint into a block contract

Use `[B,T,D]` for batch, token rows and hidden width. `Hq/Hkv` count query
and key/value heads; `Dk/Dv` are their channel widths. These are logical
axes, not physical strides. A packed row can contain alignment bytes,
group-scale sidecars or padding beyond its logical last channel.

```text
config layer schedule + checked tensor manifest
  -> block (physical layer, visit, variant, required features)
  -> contract (logical axes, byte strides, storage and accumulator types,
               transforms, absolute positions, mask and ties)
  -> allocation (unique owner, alias/readers, layout, physical capacity)
  -> execution (ready event, live range, staged writes, commit/rollback)
  -> reference taps and parity receipt
```

| What the checkpoint describes | What the engine must resolve |
|---|---|
| `model_type`, architecture and layer types | Distinct plan class per block, order, enabled features, and repeated visits. |
| Head counts, widths, projection sizes | Q/K/V shapes, effective KV head map, split tails, multiply/add/scale order. |
| Rope and sliding fields | Pairing, absolute/key positions, frequency source, window/sinks, crossings and scaling policy. |
| Expert count/top-k/intermediate widths | Router precision, top-k ties, combine order, shared vs routed weights and placement. |
| Shared layers, tied projections or PLE | Which tensors are aliases, which cache pages actually share storage and who fences them. |
| Media configs and codebook durations | Frame/patch geometry, projector mapping, output codebook order and lifetime. |

When storage order differs from math order, document the index map.
For `[T,H,D]` compact FP32 the byte strides are `[4*H*D,4*D,4]`;
a `[T,H,Dpad]` backing tensor retaining only `D` logical channels uses
`[4*H*Dpad,4*Dpad,4]`. The physical span and alignment travel with the view.
For every allocation distinguish persistent bytes from per-step reads.
For every speculative branch record which writes may affect the parent.

## 1. Dense feed-forward and grouped-query attention (GQA)

**Signals:** attention/Q/K/V projections and dense feed-forward blocks.
Read `num_attention_heads`, `num_key_value_heads`, projection weights and
any `head_dim`/rotary settings; infer nothing solely from a model suffix.

- Residuals are `[B,T,D]`. Logical Q is `[B,T,Hq,Dk]`, K `[B,T,Hkv,Dk]`,
  V `[B,T,Hkv,Dv]`. Projections may be separate or slices of a fused tensor.
- Preserve contiguity/stride for channel vectors; record paged KV block stride,
  page-table indexing and the actual query-to-KV head map. Strides for an
  expanded broadcast view are not those of a physically repeated cache.
- Accumulate dots and online softmax in the precision required by the
  reference (often float32); pin norm epsilon, scale, RoPE pairing and casts.
- Layer KV rows live while visible or leased; candidates append provisionally.
  Promote only accepted positions and retire discarded pages after their readers.
- Tap raw Q/K/V, rotated Q/K and visible keys, then output and the first cached step.
  With four queries and two KV heads, distinct constant values expose grouped
  `[0,0,1,1]` versus tiled `[0,1,0,1]` mapping.

**Routes:** [attention tiling](../../../../skills/common/attention-kernel-scheduling-and-split-kv/SKILL.md),
[prefix and local KV](../../../../skills/common/radix-kv-prefix-and-swa-caching/SKILL.md),
and [matmul by row regime](../../../../skills/common/m-regime-matmul-and-quant-ladders/SKILL.md).

## 2. MLA + DSA + mixture of experts (MoE)

**Signals:** latent rank, a rotary segment per key row, sparse index tensors,
and shared/routed expert projections; a bank of experts alone does not
imply sparse token attention. MLA = multi-head latent attention;
DSA = DeepSeek Sparse Attention for this route.

- Budget `[B,T,R]` compressed latents and `[B,T,Drope]` rotary key rows, plus
  sparse index sidecars. `R=512,Drope=64` is a fixture, not a family constant.
- Specify page stride and format metadata for each sidecar. Do not assign
  expanded K/V strides to an absorbed latent readout.
- Tap raw index scores, selected IDs/ties, visible-key intersection, absorbed
  output versus explicit K/V expansion, and accumulation/scale order.
- MoE router logits are `[rows,E]`; selected IDs and weights are `[rows,k]`.
  Record precise score type, per-expert row strides and combine precision/order.
  Dense weights and shared experts are independent of the routed union.
- Latents and authoritative index entries live together by absolute position,
  even if stored on different tiers. Stage both under one commit generation.
  Do not publish a rejected branch's index row or expert policy history.

**Routes:** [hybrid and sparse attention](../../../../skills/common/hybrid-recurrent-and-sparse-attention/SKILL.md),
[KV precision](../../../../skills/common/kv-quantization-and-tail-accuracy/SKILL.md),
and [expert routing](../../../../skills/common/moe-routing-and-out-of-core-streaming/SKILL.md).

## 3. Hybrid GDN, KDA or Mamba2 with local attention

**Signals:** a layer schedule combining sliding-window attention (SWA) and
state-space or delta-rule blocks. GDN is Gated DeltaNet; KDA here means Kimi
Delta Attention. Do not infer the recurrent update from the attention span.

- GDN/KDA matrix state may be `[B,Hv,Dv,Dk]`. With contiguous FP32 state,
  each `Dv` row advances `4*Dk` bytes; a transposed representation instead
  puts key channels on the row axis and must move decay/update accordingly.
- GDN decay can be scalar per value head, KDA per key channel. Record gate,
  normalization, convolution and cast ordering separately from byte layout.
- Mamba2 needs its configured head, channel and state axes and convolution
  history; the GDN matrix dimensions are not an initializer for Mamba2.
- SWA rows retain absolute positions in a bounded ring; recurrent matrices and
  convolution taps persist across steps regardless of window length.
- For verification, record state banks and ancestry; evaluate siblings from
  the honest parent. Discard provisional banks or replay a committed path.
  A rolled-back KV offset does not restore recurrent state. Poison and truly
  fill invalid slots to detect stale-state reuse.
- Tap input gates, actual head mapping, convolution history, matrix state and
  accepted-branch writeback against a serial reference.

**Routes:** [hybrid recurrence](../../../../skills/common/hybrid-recurrent-and-sparse-attention/SKILL.md),
[local KV](../../../../skills/common/radix-kv-prefix-and-swa-caching/SKILL.md),
and [adaptive speculation](../../../../skills/common/adaptive-speculative-decoding/SKILL.md).

## 4. Looped visits, Sinkhorn mHC and Qwen four-stream GR

These are three different mechanisms. A looped model reuses physical layer
weights at multiple visits; keep cached state keyed by `(layer,visit)` unless
the checkpoint specifies an alias. Inkling 2 Mini's cited runtime maps 24
physical layers into 48 visits. Its block attention residuals read over depth;
token attention still has its own visibility and state.

Manifold-constrained hyper-connections (mHC) mix residual streams.
For `n` streams use `[B,T,n,D]` and, for matrix variants, `[B,T,n,n]`
coefficients. In a Sinkhorn variant apply the specified alternating row and
column normalization to a positive matrix using FP32 (float32) reductions,
with exact iteration count and epsilon. Do not assume every mHC variant uses
this procedure. Qwen's four-stream gated residual (GR) instead takes a
gated mean and injects output back into individual streams; read gates can
be `[B,T,n,D]`. A config name containing `hc` is not a matrix contract.

Keep stream stride and lifetime explicit: four wide streams can be live
even though a `[4,4]` mix matrix is tiny. Keep trial streams private to the
current forward; only selected per-visit KV or recurrent state becomes
committed. Tap per-visit inputs, gates/matrix, and each stream's output before
an aggregate can hide an axis swap. Pin the real checkpoint schedule.

**Routes:** [liveness and arenas](../../../../skills/common/liveness-safe-graph-fusion-and-arenas/SKILL.md),
[memory arbitration](../../../../skills/common/memory-arbitration-elastic-kv-and-expert-tiering/SKILL.md),
and the [modern attention checklist](../../../../docs/checklists/modern-attentions-and-sparse-indexers.md).

## 5. Gemma 4 SWA, K==V, shared anchors and PLE

Enumerate actual full/local layers, per-class head widths and window sizes,
which full layers share a projection, and any cross-layer KV consumers.
The `K==V` projection need not mean identical effective K and V:
K can use a learned norm gain and rotary transform while V uses neither gain
nor rotation. A one-row physical representation must prove that replaying
key transforms with the prescribed precision yields the same effective K.
Keep separate caches until that proof passes.

Cross-layer sharing is independent: consumers may borrow the corresponding
full/local anchor; they own Q/output but must not append a second KV page.
Record packed row codec and strides at the anchor, and let the owner control
visibility, rollback and retirement after all borrowers finish.
Use the [Gemma worked recipe](../../../../docs/checklists/end-to-end-worked-recipes.md)
to price a one-row representation conservatively.

Per-layer embeddings (PLE) read logical `[vocab,row_width]` tables with
explicit byte strides and scale metadata. Keep row order, including duplicates,
when gathering unique IDs and scattering back. Host/SSD placement replaces
whole-table device residency with bounded ready/last-use leases, not with
untracked buffers. PLE row requests for rejected tokens never become output.
Tap SWA wrap, shared owner+offset, effective K and V, and streamed versus
resident PLE rows under a delayed-consumer fixture.

**Routes:** [radix and SWA](../../../../skills/common/radix-kv-prefix-and-swa-caching/SKILL.md),
[KV precision](../../../../skills/common/kv-quantization-and-tail-accuracy/SKILL.md),
and [media/PLE](../../../../skills/common/multimodal-vision-audio-and-ple-disaggregation/SKILL.md).

## 6. Omni ViT, Conformer and codebook talker

- Vision transformer (ViT) patches `[B,Npatch,Dpatch]` can carry original
  `[B,Npatch,3]` time/height/width positions. Track patch stride and projector
  form; sorted or pruned patches must retain original logical coordinates.
- Conformer audio inputs `[B,Nframe,Cfeat]` carry frame stride, valid lengths,
  feature scaling and any streamed convolution history. Pin preprocessing and
  reduction precision before comparing projected embeddings.
- Talker symbols can be `[B,Nout_frame,Ccodebook]`; record codebook order,
  processor, frame timing, end rules and the cast to vocoder input.
- Track encoder outputs and stage buffers until projector/decoder ready and
  last-use events; preserve tenant/media identity. Only accepted text and
  codec frames enter durable stream state. Rejected frames may have occupied
  scratch but must never become playable audio.
- Tap patch/frame geometry, projected embeddings, committed positions,
  emitted codes and timestamped first valid audio.

**Routes:** [multimodal pipeline](../../../../skills/common/multimodal-vision-audio-and-ple-disaggregation/SKILL.md)
and [async pipeline](../../../../skills/common/zero-bubble-async-pipeline-and-sampling/SKILL.md).

## Close one pinned fixture before adding variants

```text
fixture dense-gqa-v1: B=1,T=3,Hq=4,Hkv=2,Dk=Dv=8; FP32 throughout
Q logical [1,3,4,8]; compact byte strides [384,128,32,4]
K and V each [1,3,2,8]; each compact byte strides [192,64,32,4]
grouped head map [0,0,1,1]; cache owner (request,layer,visit)
KV charged 3*2*8*4*2 = 384 B before pages
test q=k=0, V heads filled with 10 and 20 -> outputs [10,10,20,20] by head
append a fourth token provisionally; reject it and check no visible change
```

This toy manifest teaches indexing, not checkpoint parity. Replace it with
a verified local checkpoint manifest before port sign-off and run at real
widths and long-context boundaries.
Record allocation owners, bytes touched and backed, reference tap results,
selected skills and unresolved required fields. Only then route to a platform
specialization. Unsupported metadata stays unsupported instead of becoming a guess.
