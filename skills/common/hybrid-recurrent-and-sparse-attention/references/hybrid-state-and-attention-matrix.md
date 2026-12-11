# Hybrid recurrent state, absorbed MLA, and sparse attention implementation matrix

Start with a sequential one-token oracle and classify each layer by **what it stores and overwrites** (see [Modern attention and sparse indexers](../../../../docs/checklists/modern-attentions-and-sparse-indexers.md) for family-by-family `GDN`/`KDA`/`MLA`/`DSA`/`CSA2`/`QSA`/`HCA` checkpoint geometries and `GR` vs Sinkhorn `mHC` residual laws). A correct attention mask alone does not make speculative recurrence correct.
All throughput, precision and capacity deltas below are fixtures; cutoffs are starting points for sweeps. State ownership and algebraic identities are separate invariants.

### Bring-up order

1. Check one token and one layer against the imported model before enabling graph capture.
2. Add a two-sibling tree and confirm both siblings match separate sequential continuations from the same base.
3. Integrate the accepted-path commit with the KV sidecars. Restore a checkpoint after partial acceptance and compare against a cold run.
4. Introduce the shared byte pool only when the ownership ledger and non-finite negative controls are in place.
5. Sweep the chunk crossover and sparse-density thresholds separately; optimize the stage that accounts for most observed wall time.

## 1. Define the layer and ownership contracts

KV means attention keys and values. The per-tensor layout `[L,H,D]` has token rows `L`, heads `H`, and channels `D`; keys and values may have different head widths.
Use row counts for cache lengths, absolute token positions for rotary and causal masks, and explicit physical page/ring locations for addressing. Do not mix them.

| Layer | Persistent state | Speculative verification | Prefix checkpoint and eviction |
|---|---|---|---|
| Full attention | Append-only `[L,H,D]` key and value pages | Shared prefix + causal ancestor-only suffix | Trim length/page table at any still-covered interior prefix. A Radix tree shares prefix pages by reference; quantized KV (e.g. Hadamard TQ4 or FP8) still obeys this ownership. |
| Multi-Head Latent Attention (MLA) | Compressed latent plus rotary key; 512+64 channels in DeepSeek fixture | Absorbed multi-query projection for one-row decode; benchmark small verify vs expanded per-chunk attention | Trim latent rows like regular KV; never need a second persistent expanded history. |
| Sliding-window attention (SWA) | Ring over latest `W` token rows plus optional sinks | Reserve `W + F` slots for up to `F` provisional rows or back up overwritten rows | A pointer is insufficient after overwrite. Evict old pages only after all readers/branches release them. |
| Gated DeltaNet (GDN) / Kimi Delta Attention (KDA) | Fixed logical `[HV,V,K]`, value heads × value channels × key channels; KDA has channelwise gates | Immutable committed matrix plus ancestor-restricted evaluation; commit accepted inputs only | Endpoint only or replay from an earlier checkpoint; snapshot only the live bank. |
| Mamba2 and ShortConv | State-space matrix per head/group plus finite causal convolution tap history; axes and gate conventions are model-specific | Save model-specific forward inputs/innovations and replay; never treat convolution tail as branch-agnostic | Restore both matrix and tap state at exact endpoints. A ShortConv tail can alternatively be rebuilt from the required source inputs. |

- Keep `(owner, epoch, logical_pos, layout, dtype, live_bank, bytes, ready_event)` per physical slot. Bind append/commit ownership before launch; publish a ready event only after actual state stores.
- Per sequence, also keep live KV lengths/page references, draft-cache positions, indexer sidecars, and recurrent endpoint. Publish or evict this tuple atomically (`SGLang #30393`); a KV hit with stale auxiliary state is not a valid hit.
- `forkable_at(pos)` for pure causal KV can be true inside still-covered rows. Hybrid and drafter-coupled state is endpoint-only unless explicitly reconstructed (Magnitude `PrefixState::forkable_at`); do not relabel a drafter endpoint as `Plain`.
- Prefix keys include model/adapter version, token IDs, parent hash, position encoding, span/media identity and isolation domain as appropriate. TensorRT-Edge folds media content and multimodal rotary coordinates into `block_extras`; matching placeholders alone are unsafe.
- `ChainAllocator`/`CanonicalKVCaches` share byte pages across layer types. Least-common-multiple page sizing can stabilize shape; verify fragmentation and alignment. `cuMemAddressReserve`/`cuMemMap` (`vLLM #56492`) preserve graph addresses while physical capacity changes.
- On a logical free, wait for the in-flight forward ledger before physical reuse; do not make distributed allocation depend on timing-sensitive host event queries. SGLang finished-slot donation (`#24954`) gives the completed state slot directly to the prefix tree rather than racing an asynchronous copy; detach its request ownership first.
- For SWA, example `W=4096, F=64`: use 4160 rolling rows (plus any retained sinks) or snapshot overwritten rows. Store positions for each phase; if two accepted copies alias a destination, discard the older dead copy before parallel stores (uzu compaction).
- TensorRT-Edge `bb8a1d18`: 32,768 KV capacity for an 8,192-token input cap kept multi-turn prefix leases; one turn-boundary recurrent snapshot was ~160 MB. The 6.4× Thor agentic result stacked quantization, prefix headroom and tree verify, not a recurrent microbenchmark.
- MLX `#1077`: materialize `contiguous(conv[:, -3:])` so 3 saved taps do not pin a 2,048-row prefill allocation. `mx.depends` (`#1790`) keeps side-effect state writes live. LiteRT-LM `920b8452`/`ff537252f4`: rewind full KV by pointer and snapshot only overwritten SWA ring/recurrent state as needed.

## 2. Establish the exact recurrent oracle

- For one GDN head, `S` is a `[V,K]` state matrix, key `k` has `K` channels, value `v` has `V`, and query `q` has `K`. `g` (unitless) is decay and `beta` (unitless) is update strength. One common convention is `X=g*S`, `u=beta*(v-X@k)`, `S_new=X+outer(u,k)`, output `S_new@q`.
- Port the model's actual gate placement, causal convolution, normalization, precision and output timing; some kernels store preprocessed innovations or transposed state. A shorthand in a receipt is not a replacement for the model rule.
- Example at one channel: `S=2`, `g=.5`, `beta=.5`, `v=3`, `k=1` gives `X=1`, `u=1`, `S_new=2`. A step consumes fixed storage and generally cannot be undone by subtraction of a row count.
- With FP32 (32-bit floating-point) storage, one `64×128×128` head stack is 4 MiB/layer; 30 such layers are 120 MiB. Cloning that base at 64 candidates would allocate 7.5 GiB. “Zero clone” is constant *matrix storage per request with respect to tree size*, not zero scratch or constant work.
- Use `[Pool,HV,V,K]`; `Pool` is physical slots, `HV` number of value heads, `V` value channels and `K` key channels. Given indices `(pool,vh,v,k)`, the contiguous element offset is `((pool*HV+vh)*V+v)*K+k`.
- SGLang `#20283` (`649d6f2bc8`): 128/256 contiguous key channels versus an 8-element value tile, 16–32× wider transactions. That is not 32× bandwidth delivered; reported kernel bandwidth uplift is shape-dependent. Align 16-byte vector loads and handle tails; keep vendor-specific `[HV,K,V]` formats explicitly typed, not reinterpreted.
- `#20627` fuses six split, contiguity and gating operations into packed decode. MLX `#1559` test: eight value rows per warp and shuffle reductions, no shared memory, 1.88× versus its prior decode.
- Distinguish `GdnHeadPairing::Tiled` (`qh=vh % HK`) from `Grouped` (`qh=vh / VPK`, integer division), where `HK` is query/key head count and `VPK=HV/HK`. With `HK=16, HV=48`, head 0 gets values 0,16,32 tiled or 0,1,2 grouped.
- Strata's converted GGUF fixture was Tiled, Hugging Face/native `.strata` Grouped. Import/export metadata and explicit tensor permutation decide, not the model family name or shape. Wrong pairing gave finite outputs yet cosine similarity `.41→.008` down the stack.
- Round in-round ShortConv taps to cached BF16 (brain floating point, 16-bit) before the dot product, including TensorFold `liquid_conv.cuh`'s rounded projected `B*x` tap (`B` projection coefficient, `x` convolution input). Test the negative control that omits rounding; matching only the stored tail will not make `cold == resumed`.

## 3. Implement read-only verification and transactional replay

### Derive the ancestor-restricted solve

- Linearize parent-before-child; a depth-first traversal gives each node an inclusive subtree interval. In the interaction matrix `A`, `A[i,j]` is zero unless node `j` is a **strict** ancestor of `i`. Padding is not an ancestor of any valid node.
- For scalar decay, `G_i` is product of unitless decays from base through node `i`, and `G_ji` the product *after* ancestor `j` through `i`. Compute via path sums of log decay where valid or explicitly multiply; never divide cumulative products at zero/underflow.
- Let `i,j` be node indices, and `k_i,v_i,beta_i` the head key, value and bound update gate at node `i`. Expanding prior updates gives `u_i = beta_i*(v_i - G_i*S0@k_i) - sum_j A[i,j]*u_j`, with `A[i,j]=beta_i*G_ji*dot(k_j,k_i)` on strict ancestors. `S0` is committed state; each `u_i` has `V` channels.
- Solve `(I+A)u = rhs` using triangular forward substitution first (`I` identity). Reconstruct query outputs using the same path contractions and each node's own innovation; blocked implementation need not materialize `[nodes,HV,V,K]`.
- Example tree: nodes 0→1 and 0→2. With `A[1,0]=.25`, `A[2,0]=.5` and scalar right-hand side `[2,3,5]`, innovations are `[2,2.5,4]`; there is no `A[2,1]` term.
- The compact WY triangular method factors this into a small inverse plus products with the base state. Use channelwise/group-specific algebra for KDA or Mamba2; the scalar GDN Gram factor is not a general state-space formula.
- A causal ShortConv with current tap plus three prior taps gathers three parent hops, not previous packed siblings. When a hop steps before the first tree node, fetch the correct committed tail entry for the remaining depth.

### Scalar reference for the masked solve

This one-key, one-value-channel Python oracle checks mask construction and path decays independently of tiled GPU code. Use several heads/channels and the real dtype for production qualification.

```python
def verify_scalar(parent, g, beta, key, value, base):
    rows = len(parent)          # Parent -1 marks the first node after the base.
    prefix_decay, past, u = [0.0]*rows, [{} for _ in parent], [0.0]*rows
    for i, par in enumerate(parent):
        assert -1 <= par < i
        prefix_decay[i] = g[i] * (1.0 if par < 0 else prefix_decay[par])
        if par >= 0:
            past[i] = {j: g[i]*between for j, between in past[par].items()}
            past[i][par] = g[i]
        prior = prefix_decay[i]*base + sum(
            between*u[j]*key[j] for j, between in past[i].items()
        )
        u[i] = beta[i] * (value[i] - prior*key[i])
    return [
        prefix_decay[i]*base + u[i]*key[i] +
        sum(between*u[j]*key[j] for j, between in past[i].items())
        for i in range(rows)
    ]
```

- `past[i]` maps strict ancestor indices to decay products from immediately after the ancestor through node `i`. The simple oracle computes scalar states for checking only; the optimized matrix kernel must not store full states per node.
- With parent indices `[-1,0,0]`, perturbing the value at node 1 must not change state at node 2, even if nodes 1 and 2 have equal depth or map to one execution tile.
- Walk each leaf path independently using the canonical step rule. Check the leaf query output and committed state, using the same conversion points as the production kernel.

### Four implementation choices and two complementary mechanisms

| Pattern | Where base can change | Porting details |
|---|---|---|
| uzu `TreeVerify` (`ef6b7412`, `3ee8782d`, `#1389`) | Neither state-space matrix nor conv state changes in verify; `StateAdvance` writes the winner | 8/16-node Euler masks. Warp 0 uses single instruction, multiple data (SIMD) shuffles for Gram/inverse of a 16×16 tile; warps 1–16 prefetch eight value channels each and run matrix multiply-accumulates (MMAs), meet at a barrier. Three `simd_shuffle` parent gathers for four-tap conv1d. |
| TensorRT-Edge `bb8a1d18` | Commit kernel after sampling | 919-line `gdnTreeChunkKernels.cu`, up to 64 ancestor-masked nodes with read-only base, stash `(k_norm, log_decay, beta, v)`; replay chosen chain up to 16 tokens in the cited fixture. Gather parent/accepted indices before rank-one writes. |
| llama.cpp `rs_replay` (`#31669`, `d35dc4d9e`) | Replay prior accepted inputs first inside the next graph's prologue | One base plus `n_pend` pending accepted rows in a bounded compact-input ring. Graph stays fixed; apply each pending row once, then evaluate new provisional rows ephemerally. Flush before exporting/checkpointing if the next round never happens. |
| vLLM `#51674`, `#52539` | Only accepted state is written back in the fused kernel | `fused_gdn_decode_post_conv_mtp` applies activation/gates, runs up to eight linear MTP steps (Multi-Token Prediction), selects/rewinds to the `num_accepted_tokens` boundary, writes BF16/FP32 state and gated normalization. Logical read-only base during provisional math; not a general branched-tree solver. |
| Magnitude `DeltaTape` / `SsmTape` | Advance accepted prefix using a tape and base; do not invert state | Store FP32 forward innovations/keys/decays for delta layers, `(x,B,dt)` for SSM (state-space model input vector, input projection, and time discretization), plus `ConvWindow`. Price tape bytes and replay latency. |
| SGLang `#11133`, `#24954` | Parent-indexed state update; transfer only completed slot on finish | Parent-pointer delta evaluation avoids sibling bleed (+6% fixture); finished-slot donation is an ownership optimization, not a verifier substitute. |

- uzu attributed up to 41% slowdown to using matrix units for the tiny inverse; its single-dispatch winning-path `StateAdvance` (`#1387`) cut state commit time ~50%. Fused gated root-mean-square normalization, rotated Hadamard transform and INT8 output (`#1388`) can remove a second activation pass where supported.
- TensorRT-Edge's `mamba2CommitPolicy` chooses compact replay inputs such as `(dA/dt,u,B)` rather than branch clones (`dA/dt` is the transition/time input name in the receipt, `u` input activation, `B` model input coefficient). Tie the record to the exact backend discretization, conv ordering and dtype.

```text
snapshot_ready_base_and_tail()
for node in parent_first_order:
    verify_position[node] = anchor_position + depth[node]
    verify_edges[node]   = ancestors_of(node)    # include self only where consumer expects it
scores, tape = verify(base_const, tail_const, verify_edges, staged_steps)
path = sampler_pick_prefix(scores)               # ordered accepted INPUT rows only
if immediate:
    apply_exact_steps_in_order(base, tail, tape, path)
else:
    publish_pending_tape_before_next_round(tape, path)
commit_kv_sidecars_and_state_at_same_endpoint()
```

- Store length, positions and generation with the tape; protect the buffer from reuse until copied or replayed. A bonus/correction generally remains a pending input, not a verified recurrent update to commit.
- Example `rs_replay`: a base covers positions `<100`. With `n_pend=2`, the ring holds inputs for 100 and 101 in that order. The next prologue replays both, advances the base cursor to 102, and consumes/clears the old pending count before it handles the next speculative batch.
- Store normalized keys, values and gates or exact replayable inputs, not per-token full matrices. The ring is sized against the maximum pending accept length; if the next accept would overflow, flush first or fall back.
- Check empty/full and irregular branches, owner cancellation, eviction, and graph replay across different accepted lengths. Never read a deferred base as if it represented the logical endpoint when `n_pend>0`.
- Bounded caches may stage attention/conv writes separately; validate dummies use finite inputs and have no persistent destination. Where an attention mask includes a self bit, do not treat it as a recurrent strict ancestor.

## 4. Zero the memory that the consumer can read

1. Use one Boolean for whether upstream projection and normalization produce a row. Define the downstream contract from the exact same predicate; all readers must either bypass or read actual initialized zeros. Disable side effects for dummy/inactive rows.
2. Cross-type reuse can reinterpret finite FP32 bits as FP16 or FP8 NaNs (not-a-number values). After the previous owner releases, `memset(0)` or `fill(0)` reused readable bytes, including unread-by-writer tails, before publishing. Multiplication by a zero mask is not initialization.
3. Use finite, in-range self-attending dummies for padded tree slots; prevent valid rows from seeing them. For all-masked/zero-history rows avoid evaluating `exp(-inf - -inf)`.
4. Skip eager whole-arena zeroing only when bytes are proven inaccessible or explicitly overwritten before read. LiteRT-LM `987620d48a` avoided writes to unreachable masked KV pages to prevent copy-on-write page faults; this does not contradict clearing a recycled block that attention can load.
5. Prefix snapshot a ping-pong state by storing `cur` and the live matrix, never `1-cur` unless a future read can observe it. Verify the destination bank is completely overwritten on first use; save bank parity and tap history. TensorFold `d3e06e76`: `34×32×128×128×4 B=68 MiB/rank/turn` omitted, ~22% total cache savings (not half of all cache bytes).

### Consumer-mask truth table

| Producer / owner state | Required consumer behavior |
|---|---|
| Active and owned; producer event ready | Consume valid row; write only to its own logical output/state destination. |
| Active; cross-type bytes freshly reused | Wait for old readers and ordered zeroing/padding init, then produce and consume. |
| Inactive and kernel might load | Zero the *actual* readable scratch or route to a finite dummy; do not write persistent state. |
| Inactive and all loads provably predicated off | No initialization is needed for unreachable bytes. Include vectorized tails and speculative prefetch in that proof. |
| Committed endpoint being donated | Publish ownership only after matrix, conv tail, parity and associated metadata are visible. |

| Receipt | What failed | Required regression fixture |
|---|---|---|
| vLLM `#35219` (`4ff8c3c8f9`) | Mamba FP32 → attention FP8/FP16 physical reuse left non-finite padding | Pre-poison, cross-type transition, finite results on valid rows; `_zero_kv_blocks_kernel` is one implementation |
| llama.cpp `#31913` | `state *= 0` kept an old NaN | Reset poisoned recurrence using stores, then compare to fresh state |
| TensorRT-Edge `23aa9e4d` | Unused 60/64-capacity verify rows had garbage tokens/positions | Mixed packed sizes; assert finite self-dummies and zero real-slot writes |
| LiteRT-LM `4d4fd6e5` | Disabled low-rank adapter with rank 0 read uninitialized weights (`0 * NaN`) | Fully bypass reads or zero-initialize optional GPU buffers once; test with nonzero poison |

## 5. Reduce math and bytes in recurrent kernels

- Prefill consumes many prompt rows; decode consumes one or a few. Keep a direct serial path for small rows and dispatch masked chunks when saved launches/traffic pay for Gram math.
- `A` is strict lower triangular over `C` chunk rows; `A^C=0`. For `C=32`, the finite inverse equals `(I−A)(I+A²)(I+A⁴)(I+A⁸)(I+A¹⁶)`, because multiplying by `I+A` leaves `I−A³²=I`.
- The factorization is an identity, not the literal six matrix multiply schedule. MLX `#5074` uses a six-multiply masked Neumann path with residual correction and evaluates the large-state contraction first, then applies smaller gated products. Preserve triangular masks after intermediate products and compare against forward substitution.
- Measure registers/thread, spills to local memory/cache, number of fused multiply-adds, and external state bytes. MLX M5 `gated_delta_fused_nax`: 64→8 live intermediate floats/thread, −44% fused multiply-adds, −59% last-level cache writes, 1.99→1.32 ms (1.51×).
- llama.cpp `#33868` (`eb9ac7fc6`): for FP32 operand `a`, `a_hi=bf16(a)`, `a_lo=bf16(a−fp32(a_hi))`; same split for operand `b`. MMA accumulates `a_hi*b_hi + a_hi*b_lo + a_lo*b_hi` into FP32. The omitted `a_lo*b_lo` and rounding mean parity is measured, not implied.
- The llama.cpp kernel keeps the FP32 state fragments in registers and fuses causal convolution, SiLU (sigmoid linear unit), Euclidean normalization and gates in the prologue. A reported ~22-bit effective precision is a fixture, not an error bound on recurrent accumulation.
- FlashInfer `"frost"` (`qwen_3_5_gdn_block.py`, NVIDIA SM100) persists projection → causal convolution + SiLU → paged GDN → gated root-mean-square normalization → FP8 quantization in one launch for decode and MTP. Profile occupancy, spills, and exact token/state parity before enabling.
- uzu M5 chunked matrix-unit prefill used 64-row chunks with a 96-row threshold; 96 rows 349→260 μs, 128 rows 464→261 μs. Strata's CUDA tiers separately used a ≥128-row tensor-core path, 32-row chunks, and short decode kernels. Do not transfer the thresholds.
- RDNA4 `57805d5f`: BF16 wave matrix verify and one-row dot order differed by one unit in the last place and shifted greedy trajectories (−6.2% code throughput). Test near ties; use common accumulator/order or separate accuracy qualification. Check input infinities before zero gating rather than masking them with multiplication.

## 6. Use latent and sparse attention without changing retrieval silently

### MLA crossover and dataflow

1. Cache latent vector `c` (`D_c` channels) and rotary key `kr` (`D_r` channels) once per token. For DeepSeek, `D_c=512`, `D_r=64`; at FP16/BF16 that is `(512+64)*2=1152` bytes per token per layer before paging.
2. Let `q_n` be the non-rotary query, and `W_K` the key expansion matrix with `K_n` rows (expanded key channels) and `D_c` columns. Then `q_nᵀ(W_K c)=(W_Kᵀ q_n)ᵀc`. Add the rotary score using `kr` separately; do not absorb a position-dependent rotation as a fixed weight.
3. Let `W_V` be value expansion and `W_O` the output projection. Apply the attention weights to the latent first, then combine `W_O W_V` with the correct head/block structure. Keep per-head softmax scale and finite accumulation unchanged.
4. At one query row (`L_q=1`, often called `L==1`) prefer absorbed decode. Test up to four verify rows if grouped-query attention (GQA) amortizes latent reads. At larger query lengths, expanded per-chunk fused FlashAttention can have lower compute despite higher temporary bandwidth; do not save expanded keys/values in the persistent cache.
5. mlx-lm `#758/#839` fixture: 6.52→16.77 tokens/s (2.57×) at 16K DeepSeek, reported memory 469.9→398.6 GB (−71.3 GB); 8K 9.75→18.85 tokens/s (1.93×). FlashInfer absorption reached 2,821 GB/s on H100 in its own fixture, not the MLX benchmark.
6. If staging compressed or quantized KV, score fresh intra-batch rows through the same encoding and reduction order as history (Magnitude `held_encoding`/`KeyCursor`). Lossy FP16 matrix staging can break wide latent parity independently of caching.

### Mass-guarded cascade: index → compact → gather

1. Dynamic Sparse Attention (DSA) and Qwen Sparse Attention (QSA) score blocks with a lightweight indexer. A typical QSA selection uses 512 four-token cells (~2,048 tokens plus a causal tail); block budget and tail are model contracts, not tuning knobs to change silently.
2. Group lanes by identical cached prefix of `P` tokens, indexer inputs/query, position, visibility, model and adapter; score `[0,P)` once **only if the resulting scores are reusable**. Shared KV alone is insufficient if queries differ. Reuse key preprocessing across differing queries instead; merge per-lane suffix `[P,L_b)` for lane length `L_b` tokens with deterministic top-k ties.
3. TensorFold `1ed0204b`/`a87ad93698` shared DSA prefix scoring on a 1,040,384-token fixture and four GB10 devices: 4 streams 61.17→51.88 ms (−15.3%); 8 streams 98.47→76.56 ms (~−22.2%, also reported −22.7% in the receipt series); bit-identical. Use the paired raw times for reproducible comparisons.
4. Warp ballot (`__ballot_sync`) and population count (`__popc`) compact selected blocks in stable order. Initial gate from llama.cpp `#33682`: for live context ≤2,048 or >25% selected blocks, try the dense implementation instead. Retain the trained selected-set mask on any dense-*kernel* fallback unless all rows are selected or dense model semantics are separately qualified.
5. Share selected `[32,576]` latent tiles (32 rows × 576 channels) across folded GQA heads and verify rows in on-chip shared/tensor memory. MLX `#2013/#2027/#2046`: 16-head gather 3.69× on a 128K fixture. Serialize `blocked_topk(4096)` chunks using a dependency on the merged result; materializing all score blocks at once added 19.8 GB on one fixture.
6. Use optional Skip-Softmax only after per-layer calibration. For one offline normalized scale, `m` is non-sink exponential weight sum, `s` is total (both unitless), and `r=m/s`. The starting `median(r)<.30` gate selects spiky layers; examine tail prompts, not just the median.
7. Runtime coarse test: `exp2(a-b)<τ(L_kv)`, with tile and running max `a,b` in base-2 logit units, `L_kv` live tokens, `τ` unitless threshold. At `r=.20`, `a-b=-8`, `τ=.005`, the exponent `.003906` passes. Sum tile-size-weighted upper bounds on removed mass (or sample exact attention); many small tiles may still drop large total mass.
8. Use separate prefill/decode calibration by context bucket (Edge used 2K-step tables and dense/skip binaries). Uniformly enabling it on hybrid global layers lost up to 18.2% LongBench retrieval despite potential +15–25% speed on spiky layers. Keep runtime/dataset fallback dense on diffuse retrieval layers.
9. CUDA programmatic dependent launch can chain indexer→gather if the consumer waits before dependent loads; audit machine code as well as source. Other hardware: Intel oneMKL for strided value MLA (`#29171`, 2.99× fixture), Vulkan shared sinks and limited KV splits for wide values, Metal on-chip gather, mobile external device tensors to avoid per-step texture/linear conversions.

### Extra platform routes to measure, not assume

| Route | Instrumentation and guard |
|---|---|
| NVIDIA persistent sparse layer | FlashInfer `qwen_3_8_block` combines projection, rotary encoding, top-k and sparse grouped-query attention; count eliminated intermediate writes and compare the selected IDs to the unfused path. |
| NVIDIA launch overlap | `llama.cpp #33682`: overlap index compaction with dependent attention startup but verify `griddepcontrol.wait` exists and no producer-written global load crosses it. TensorFold `#3652` found incorrect load hoisting on mutable inputs. |
| Apple chunk/register tuning | Inspect spills before moving the small inverse to a matrix unit; the small solve can be slower than SIMD. Chunk indexer scoring with `mx.depends`; check peak allocations as well as device time. |
| AMD state transpose | Map contiguous key chunks to the hardware wave width; compare wave32 and wave64 paths on their supported devices. Guard the mixed arithmetic path with byte/teacher-forced tests, not occupancy alone. |
| Sliding-window on mobile | Bind a host-updated ring via supported zero-copy device buffers and explicit ownership events when accelerator shape constraints warrant it. A two-segment wrap update should not write into a still-visible row. |

### Optional cross-model reuse is not an exact checkpoint

Strata `3b4c803c4` `Cache Bridge`: undo rotary position encoding in FP64 (64-bit floating point), apply fitted ridge projections and target token-embedding residuals, map learned recurrent state as `A S B` (`A,B` learned left/right maps, `S` source state), then replay the final 12 tokens natively. Cost of mapping the fixed state is independent of context length; any KV transformation and replay still have costs. Compare with a target cold prefill and qualify it as approximate, not a continuation guarantee.

## 7. Release gates and negative controls

- Run finite-class checks (NaN, infinities, signed zero, subnormals), guard-band and alias tests, repeated deterministic runs, ragged shape/tile boundaries, and high-cancellation numeric cases. Compare same-shape exact replacements byte-for-byte; for reordered arithmetic choose explicit absolute/relative tolerances against a high-precision reference.
- Compare teacher-forced per-layer outputs for at least four layers, matrix state and convolution tails across every accepted length, sibling fork, round finish, and cache restore. A tolerance such as `1e-5` absolute difference is not bit identity; separately require greedy token parity where promised.
- Check no `O(tree_nodes × matrix_bytes)` device allocations or copies and no graph reallocations across pending counts. Record stage timings and peak scratch instead of quoting “zero VRAM”.
- Test mixed resident/recycled page types, zero-live history, cross-stream proof of ownership, and stale sidecar restoration. Reject shape-correct code if a head-pair permutation or cached tap negative control slips past.
- Measure warmed prefill and decode by context, query rows, sparse density, and batch; check long retrieval on LongBench and RULER with the reference model policy. Keep failed dispatch/precision decisions in the tuning record; promote only after correctness and end-to-end benefit.
