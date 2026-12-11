# Rotary position encoding: layouts, scaling and cache identity

Use this matrix to translate from a checkpoint's representation to an engine's, not to infer a checkpoint's semantics from its family name.
Start from the [skill](../SKILL.md); use the [numerics cookbook](numerics-overflow-and-precision-cookbook.md) for phase and finite-value policy.

## Architecture lookup

`NORM` means adjacent-pair rotary channels; `NEOX` means split halves of the rotary slice.
The GGUF column refers to llama.cpp's `llama_model_rope_type()` and, where noted, to the architecture's graph instead of that dispatch enum.
Checkpoint exports can change layout without changing the model.
The key question for every row is: which exact bytes are rotated by which kernel, at what position, and with what score scale?

| Model / block | Checkpoint semantic to resolve | llama.cpp or equivalent engine path | Porting witness |
|---|---|---|---|
| Llama 1/2, Mistral text | Plain rotary or configured interpolation; sliding-window attention (SWA) does not reset positions | Converted Llama/Mistral-style weights use adjacent `NORM` in `LLM_ARCH_LLAMA` | Check `rotate_half` import, then chunk past SWA wrap |
| Llama 3 / 3.1+ | Llama 3 naming does not imply scaled RoPE; use `llama3` bands only when configured | `NORM` after matching import; mlx-lm `Llama3RoPE` is a split-half example | Distinguish the three wavelength bands using a real checkpoint width |
| Llama 4 iRoPE | Layer schedule interleaves position-encoded and NoPE attention, with checkpoint-defined chunk visibility and query scaling | `NORM` describes rotary layers only; inspect the layer graph | At a chunk boundary independently validate rotary enablement and visible keys |
| GPT-NeoX / StableLM | Split-half rotary, often partial | `NEOX` | Use distinct sentinels in the untouched tail |
| GPT-J | Adjacent pairs inside its rotary slice | Model graph applies RoPE even though the generic llama.cpp shift enum returns `NONE` | Do not infer ordinary KV rerotation from a graph-specific implementation |
| Phi-2 | Check rotary fraction and per-head split halves | `NEOX` | Rank/shape parity can miss a partially rotated tail |
| Phi-3 / Phi-MoE | Plain/LongRoPE depending on checkpoint; short/long tables and possibly partial width | `NEOX`; mlx-lm `SuScaledRoPE` installs long factors | Cross original length with a nonempty KV cache |
| Qwen 2/3 text | Split halves; YaRN only when configured, not a family default | `NEOX` | Test fractional ramp and whether amplitude is folded elsewhere |
| Qwen2-VL | 3D multimodal rotary (M-RoPE): time, height, width mapped by sections | `MROPE` | Use unequal coordinates and nonconsecutive time IDs |
| Qwen3-VL / Qwen3.5 | Interleaved M-RoPE on applicable attention blocks; recurrent blocks are separate | `IMROPE` | Sentinel the exact per-pair axis map, not just section counts |
| DeepSeek-V2/V3 and descendants with MLA | Multi-head latent attention (MLA): only the explicit positional slice rotates, latent/NoPE content does not | `NORM` for the rotary slice; inspect conversion and permutations | Compare expanded and absorbed QK dots with distinct positional and content widths |
| Gemma 1/2/3 | Split halves; when present, local and full layers can have different theta and mask policies | `NEOX` | Compare one local and one global layer independently |
| Gemma 4 / assistant | Per-layer `theta_local` vs `theta_global`, proportional partial rotary, head width and shared-KV topology | `NEOX`; see TRT-Edge `cpp/common/ropeUtils.h` and per-layer config | With head width 512 and rotary width 128, test which exponent denominator and indices are used |
| Falcon | Rotary or ALiBi depending on model settings; inspect parallel attention graph | `NEOX` is the generic rotary case, not evidence that ALiBi is inactive | Compare score bias and positioned Q/K separately |
| BLOOM / MPT | ALiBi adds head-dependent linear distance bias; no rotary transform | `NONE` | Zero Q/K and compare scores at several distances and non-power-of-two head counts |
| GPT-2 / StarCoder | Learned absolute positions in supported original variants, not ALiBi | `NONE` | Check embedding-sum parity and out-of-range behavior |
| T5 / encoder variants | Learned relative-position bucket bias, not ALiBi | `NONE` | Validate signed/unsigned bucket mapping and saturation |
| Vision towers with 2D RoPE | Patch row/column axes and class-token policy; not the text model's 3D scheme | Graph-specific vision path; the enum also has `VISION` | Test rectangular patches, gaps and special tokens |
| True NoPE / recurrent blocks | No positional transform; any causal/window bias still applies | Identity/`NONE` where appropriate | Verify Q/K bitwise unchanged at arbitrary logical positions |

ALiBi is `score_h(q,k) += -slope[h]*(q_pos-k_pos)` for allowed causal keys with positive slopes.
Some implementations add only `slope[h]*k_pos`, omitting the constant per-row query term; that is equivalent for ordinary softmax, not for nonlinear softcap after the bias.
Import the slope schedule exactly, including order and the tail rule for non-power-of-two head counts.
`NONE` is a runtime enum, not proof of no position dependence: learned embeddings, relative buckets, masks and graph-local RoPE can still matter.

## Layout conversion with proofs

Let a head have width `D`, ordered rotary slice of width `d=2m`, starting at `r`; tail indices are not rotary.
Use vectors as columns and weights `[outputs,inputs]` in `y = W x + b`.
In NeoX coordinates write the rotary slice as `[a0,a1,...,a(m-1),b0,b1,...,b(m-1)]`.
HF `rotate_half` maps this to `[-b0,-b1,...,a0,a1,...]`.
The adjacent layout represents the same vector as `[a0,b0,a1,b1,...]`.
For every head `h` and pair `i`:

```text
j = h*D + r
W_norm[j+2*i,   :] = W_neox[j+i,   :]
W_norm[j+2*i+1, :] = W_neox[j+m+i, :]
b_norm[j+2*i]     = b_neox[j+i]
b_norm[j+2*i+1]   = b_neox[j+m+i]
```

Reverse the assignments for `NORM -> NEOX`: read adjacent rows and scatter into the two halves.
With `[inputs,outputs]` storage, permute columns instead; operate on logical coordinates before packing.
For `[nope|rope]`, `r` is the content width; for `[rope|nope]`, `r=0`.
Proportional RoPE may interleave active and zero-frequency channels via a full-head split: convert the declared pair list, not a guessed contiguous slice.
For fused QKV, use the independent logical head counts/order of Q and K, not the query-head count for K.
Leave V and the attention-output basis unchanged.
Permute elementwise Q/K gains, bias and metadata that are defined in the same basis.
If source weights are already packed, unambiguously decode and repack with verified scales rather than reindexing bits blindly.

`R(a,b) = (a*c-b*s, a*s+b*c)` with `c=cos(p*f_i)` and `s=sin(p*f_i)`.
The permutation `P` is orthogonal (`P^T P = I`), so `R_norm P = P R_neox` and `(P q_rot)^T(P k_rot) = q_rot^T k_rot`.
Direct summation in a different order can change low bits; use the same summation order or an accurate scalar reduction to isolate layout.
For `d=8`, `[1,2,3,4,5,6,7,8]` becomes `[1,5,2,6,3,7,4,8]`.
Compare two unequal positions: at equal positions ordinary rotation cancels from the dot, so the wrong pairing can go undetected.

## Frequency recipes and boundaries

Use inverse frequency `f_i = theta^(-2i/d_base)` and angle `p*f_i` throughout.
Some APIs expect the **reciprocal** frequency (a divisor), so the direction of any factor flip matters.
`L0` is original context length, `L` is the reference's controlling sequence length, and `s` is an extension factor.

| Recipe | Frequency rule | Required metadata / test |
|---|---|---|
| Plain | `f_i` | `rope_theta`, layout, rotary width and exponent width |
| Linear | `f_i/s` | `factor`; equivalent to scaling positions before phase, but not both |
| Dynamic NTK (common HF form) | For `L>L0`, `theta' = theta*(s*L/L0-(s-1))^(d/(d-2))`, then recompute `f_i` | Require `d>2`, know the trigger, and pin or rebase the cache on change |
| Llama 3 | By wavelength `lambda=2*pi/f_i`: no change at `lambda<=L0/high`, `f_i/s` at `lambda>=L0/low`; blend in between | `factor`, `low_freq_factor`, `high_freq_factor`, original length |
| YaRN | Blend unscaled high frequencies with interpolated low frequencies; score amplitude is separate | `factor`, `beta_fast`, `beta_slow`, original length, ramp rounding and scale coefficients |
| LongRoPE | `f_i/short_factor[i]` or `f_i/long_factor[i]` | `original_max_position_embeddings`, both factor tables, length policy and amplitude |
| Proportional | First `rotary_dim/2` pair rates based on full `d_base=D`, remaining rates zero (identity) | Width rounding and pair indices; separate local/full layer parameters |
| 3D `MROPE`/`IMROPE` | `pos[axis(i)]*f_i` with reference section mapping | Sections in documented units, explicit positions, axis/section order; distinguish interleaved assignment |

For Llama 3, put `t=clamp((L0/lambda-low)/(high-low),0,1)` and use `(1-t)*f_i/s+t*f_i`.
At `lambda=L0/2`, with `low=1`, `high=4` and `s=8`, `t=1/3` and the rate is `5*f_i/12`.

For YaRN, solve `L0*f_i/(2*pi)=beta`, giving `i(beta)=d*ln(L0/(2*pi*beta))/(2*ln(theta))`.
Set `lo=i(beta_fast)`, `hi=i(beta_slow)` with `beta_fast>beta_slow`.
The common truncated recipe uses `floor(lo)`/`ceil(hi)` before clamping; a `truncate=false` checkpoint preserves fractional limits.
Mirror the reference's endpoint clamp (mlx-lm clamps `lo>=0`, `hi<=d-1`) and its degeneracy rule before division.
With `u=clamp((i-lo)/(hi-lo),0,1)`, use `(1-u)*f_i+u*f_i/s`.
If supplied, multiply extrapolation weight as the runtime defines it; do not silently substitute a different ramp.
Usual amplitude for the active slice is `g(s,c)=1+0.1*c*ln(s)` for `s>1`, otherwise 1, with `c=1` in the basic form.
Some checkpoints use `g(s,mscale)/g(s,mscale_all_dim)`.
Applying amplitude `a` to both fully rotated heads scales their raw dot by `a^2`. With a NoPE tail this applies to the rotary term only.
Do not double-apply temperature in the score kernel.
llama.cpp `1fa7f1c48` (#30206) added `truncate=false`; compare exact endpoints and one pair inside the ramp.

LongRoPE short factors apply under the short policy and long factors under the long policy.
For whole-request selection, `L <= L0` is short and `L > L0` is long: check lengths `L0-1,L0,L0+1`, not just table position IDs.
TRT-Edge `ropeCache.cpp` selects by **allocated maximum sequence length**; a request shorter than `L0` can therefore run on a preselected long table.
Current mlx-lm `SuScaledRoPE` builds with configured long factors and long amplitude up front; `36ecb26` changed how it scales the input tensor without in-place mutation, not how it chooses a table.
The common Su amplitude default is `sqrt(1+ln(L_max/L0)/ln(L0))` for `L_max>L0`, else 1; honor checkpoint overrides and don't recompute it per token unless specified.
When a policy truly migrates at a dynamic boundary, all old keys must remain in the basis used for new scoring, not just keys above that position.

## Positions and cache lifetime

For left-padded rows, `p = row_cache_start + column - left_pad` on valid columns (`mlx-lm 72be8c9`, AFM7 #1990).
For width 5, cache start 8 and left pad 2 the row positions are `[invalid,invalid,8,9,10]`.
Handle masked columns without reading a junk position or KV row; do not encode `invalid` as a valid position.
For multimodal positions, cache the actual position sequence or a lossless reconstruction of it.
Do not reconstruct a contiguous sequence from retained token count after pruning.

TRT-Edge `RopeCache::configsMatch` compares type, `rotaryDim`, and `maxSeqLen` first.
NoPE entries return equal after those fields match.
Other entries compare `rotaryScale`, `rotaryTheta`, `partialRotaryFactor`, and `maxPositionEmbeddings`.
The applicable optional record must agree in presence:

- LongRoPE: original length and **both** ordered factor vectors.
- YaRN: original length, factor, `betaFast`, `betaSlow`, `mscale`.
- Llama 3: original length, factor, `lowFreqFactor`, `highFreqFactor`.

If engines support multiple table dtypes, contraction policies, layouts, axis maps, ramp flags or devices, include those that alter stored data or its interpretation in the table key/namespace.
Rotated-K and prefix keys have extra identity: model/layer/adapter, actual positions, slicing/format, and KV ownership.
Publish new tables after the generating stream completes and hold them until the last consumer retires.
Reuse pages by logical identity, not just address or current table pointer.

## KV shift, Vulkan fusion and refusal rules

If only position storage moves (ring wrap), retain absolute positions and do not rerotate.
For a semantic rebase with old/new phase `a_old/a_new` and per-pair amplitudes `g_old/g_new`, use `k_new=(g_new/g_old)*R(a_new-a_old)*k_old` on the same pair basis.
This assumes an invertible old transform and no incompatible operation between raw K and stored K; otherwise replay from an appropriate checkpoint or recompute.
Prefer raw-K regeneration when repeated low-bit rerotation/requantization accumulates error.
Keep V and unrotated K channels untouched; shift only eligible layers and positions with the originating model's recipe.
llama.cpp `6023692b1` (#31683) added model-specific `build_rope` and shift coverage; compare to the correct shifted reference, not a slice with reset positions.
Vulkan `60caf033b` handled misaligned RoPE/fused views, and `0379ee269` bounded reads in `rms_norm_mul_rope`.
Check actual source/dest base plus view offset and stride alignment; prove a full vector read is in bounds or use predicated scalar tails.
Poison guard bytes and test the final short vector, misaligned views, non-default strides and proven fused dispatch.

Refuse `BadRopeConfig` before graph/table allocation for unsupported type or unknown semantic fields, conflicting legacy/nested values, non-finite numeric values, and missing required keys.
Canonicalize only known aliases (`rope_type`/`type`, per-layer `rope_parameters`, vetted legacy scalar fields); treat null as absent only where the schema defines it.
Check finite positive theta/rates/factors and positive lengths, valid bounds and checked allocation products, even rotary widths within each head, supported rotary tails, and nonoverlapping in-range axis sections in the right units.
Require exact `d/2` LongRoPE factor entries unless an explicit schema defines scalar expansion; validate scale positivity and ordered YaRN/Llama 3 limits.
Log tensor/layer, offending field and relevant bounds plus the supported representation; never silently fall back to default RoPE.
For G17, prove refusal and numerical red controls separately, then test the largest supported case and its nearest legal neighbors.

The scalar `scripts/rope_layout_probe.py` supports this normalized JSON schema (not raw HF configs):

```json
{
  "rotary_dim": 64, "theta": 10000, "original_max_position_embeddings": 8192,
  "yarn": {"factor": 8, "beta_fast": 32, "beta_slow": 1, "truncate": false},
  "llama3": {"factor": 8, "low_freq_factor": 1, "high_freq_factor": 4},
  "longrope": {"short_factor": 1, "long_factor": 8}
}
```

Scalar long/short factors here expand across the pairs; arrays let you test a real table.
The JSON report includes each pair's rates, YaRN amplitude, an illustrative whole-request switch, and two left-pad rows. It does not import a checkpoint or choose an engine's policy.

## Debug a port in operator order

| First mismatch | Next discriminating comparison |
|---|---|
| At position zero before Q/K norm | Verify projection transpose, packed rows and bias; RoPE cannot explain the difference. |
| Only the nominally untouched tail | Check rotary start, partial-width rounding and the exponent denominator independently. |
| Same shape, only unequal Q/K positions fail | Dump the resolved pairing and converter row map; compare reordered coefficients before inspecting attention. |
| Only past original context | Force the short and long table separately and log the selected policy key. |
| Only one padded row | Compare its valid logical positions and starting cache offset to solo replay. |
| Only retained media patches | Dump original and retained `(t,h,w)` coordinates and assign distinct values for each axis. |
| Only after cache wrap or shift | Check whether a physical relocation erroneously modified logical positions or rerotated keys. |
| Only the fused shader | Check the exact kernel selected; compare alignment, tail guards and non-aliasing against the unfused path. |

Use distinct input values and nonzero biases: repeating channels can make two pair orders look identical.
Start with one head and a few explicit pairs, then repeat at the checkpoint's full widths and mixed batch offsets.
Record the resolved config alongside the tensor dumps so later regression tests do not depend on defaults in an updated importer.
