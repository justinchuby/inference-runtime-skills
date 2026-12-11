# Pooling, padding, Matryoshka embeddings and reranker contracts

Treat embedding and reranking as model roles with their own input and output contracts.
They often use the same transformer blocks as generation but stop after one prefill.
Load the model's tokenization, attention, position and pooling configuration explicitly.
Do not silently substitute the chat role when a model config is incomplete.

## Input preparation and bounds

Tokenize the reference instruction prefix, user text and any required separators/suffix in one compatible pipeline.
Query and document embeddings may have different trained formatting.
A reranker can consume a query/document pair in a single packed model sequence, not two independent examples.
Reserve tokens for the instruction, boundaries and terminal special token before truncating content.
An explicit ID list is already tokenized: validate its range, roles, length and mandatory terminal token rather than re-encoding it.

Use the model's declared `<|endoftext|>` or `EOS` ID only when the model expects it.
Do not add a duplicate marker when the template already supplies it.
Do not quietly truncate a request to zero content if the API requires some valid text.
Apply `max_input_length` to final token count, not Unicode character count or generation length.
LiteRT-LM `22fbf148` enforces this for `EmbeddingEngine`.
Record whether each over-limit request is truncated on a declared side or rejected.

## Pooling formulas and row selection

Let `h_i` be the final designated hidden vector at physical row `i`, before pooled-vector normalization.
Let `I` be the ordered set of valid model rows for one sequence, and `J` the subset eligible for the selected pooling policy.
Keep pad layout, logical positions and pooling eligibility as distinct metadata.
For example a special token can take part in attention but be excluded from a mean if the checkpoint says so.

| Mode | Output | Boundary condition |
|---|---|---|
| `NONE` | Sequence `(h_i : i in I)` in logical order | Return lengths/offsets if concatenated, not the padded rows |
| `MEAN` | `sum(h_i : i in J) / len(J)` with declared reduction order | Refuse an empty pooling set |
| `CLS` | `h_c` at declared classification token index `c` | Do not assume physical row zero under left padding |
| `LAST` | `h_max(J)` | Select the required terminal token when included by the checkpoint |
| `RANK` | `ranking_head(h, I, J)` according to checkpoint head/readout | Rank output is not necessarily a unit embedding or single scalar |

llama.cpp exposes these names as pooling enums.
The checkpoint determines whether a specialized ranker consumes a selected row, its own pooling, or a head with multiple output classes.
For a width `W`, true length `n` and left-pad count `p=W-n`, valid rows are `[p,p+n)`.
The first valid row is `p`, and the last is `p+n-1`.
For right padding those indices are `0` and `n-1`.
For ragged flattened storage the indices are `row_offset` and `row_offset+n-1`.
For a discontinuous mask find the last eligible index directly; `sum(mask)-1` is wrong.

| View of a valid pair | Valid mask | `LAST` row | Logical position IDs on selected rows |
|---|---|---:|---|
| `[pad,pad,a,b]` | `[0,0,1,1]` | 3 | `[0,1]` |
| `[a,b,pad,pad]` | `[1,1,0,0]` | 1 | `[0,1]` |
| packed at offset `s` | two valid rows | `s+1` | `[0,1]` |
| `[a,pad,b,pad]` | `[1,0,1,0]` | 2 | contract-specific, often `[0,1]` |

Load valid rows rather than multiplying padded rows by zero: `0*NaN` is `NaN`.
Use an identical reduction and accumulator convention wherever bit parity is advertised.
Changing reduction trees or FMA contraction can change output even if the mask is correct.
When changing dtype or kernel arithmetic intentionally, compare against tolerances plus retrieval quality rather than promising bit parity.

## Attention and position dispatch

Let `s(i)` identify a sequence and `pos(i)` the logical position for a valid row.
Bidirectional attention enables `(i,j)` when both are valid and `s(i)==s(j)`.
Causal attention adds `pos(j)<=pos(i)`.
Apply any checkpoint-specific local masks on top of that visibility.
Do not use the causal flag to emulate padding or packed-sequence isolation.

Choose the bidirectional or causal FlashAttention kernel from the model descriptor.
For ragged attention, pass validated cumulative sequence offsets and the actual maximum lengths.
Avoid a global flat causal triangle: it allows an earlier sequence to affect a later request.
For a padded path, mask keys and exclude invalid query outputs from pooling.
If the kernel requires physically contiguous valid intervals, compact first or select an equivalent supported fallback.
Use the same position IDs as unpadded inference even when physical indices differ.
Keep interleaved or relative position schemes checkpoint-specific rather than merely rebasing every layout.

### Worked ragged attention map

Pack sequences of lengths two and three with cumulative offsets `[0,2,5]`.
Logical position IDs on the five packed rows are `[0,1,0,1,2]` under a zero-based contract.
For packed row 3, the bidirectional visible keys are rows `[2,3,4]`; the causal keys are `[2,3]`.
Rows 0 and 1 belong to the previous sequence and are invalid in either kernel.
`LAST` pooling selects packed rows 1 and 4, not the last query of whichever kernel tile processed the data.
Store the scatter index alongside each sequence descriptor so length sorting never changes response order.
The red control changes row 4 while holding earlier positions fixed: the causal output at row 3 must not change.
Separately change row 1 and check that all outputs of the second sequence remain unchanged.

## Normalization and MRL widths

Distinguish a transformer layer's feature normalization from a final pooled-vector `Normalize` module.
TensorFold `qwen3-embedding-metal.md` takes the final normalized hidden row for `LAST`.
The recipe leaves pooled L2 normalization to the checkpoint module, and shorter MRL widths crop then normalize.
The cited Metal recipe requires terminal IDs for explicit ID inputs and allows up to 128 inputs per pass.

For an allowed MRL width `d`, choose `c = v[0:d]` and compute `q = c / sqrt(sum(c_i*c_i))`.
With `v=(3,4,12)` the entire norm is 13; the two-coordinate cropped norm is 5.
Cropping only after full normalization leaves norm `5/13` until the crop is renormalized.
Cropping and renormalizing a previously normalized vector is mathematically equivalent in exact arithmetic, not necessarily bitwise equivalent.
Use the reference's phase of rounding and normalize the crop before any precision-reducing export when that is the model contract.

Accumulate the norm in at least FP32, using a stable scaled norm when values can overflow or underflow a naive sum of squares.
Apply an explicit zero and nonfinite-vector policy; do not silently return NaNs or a unit vector invented by a fallback.
Reject unsupported dimensions: an ordinary embedding model's arbitrary prefix is not an MRL representation by default.
Shape and dtype belong in the index/embedding-space identity.
Do not compare vectors from different dimensions or checkpoint revisions as if they shared a space.
Measure recall, NDCG or another retrieval metric at every shipped width, not just cosine on a toy vector.

## Reranker head architectures and arithmetic

| Model role | Computation | Readout |
|---|---|---|
| Cross-encoder classifier | Encode query and document with shared cross-attention | Apply trained linear/MLP head to its declared pooled representation |
| Decoder yes/no reranker | Prefill the serialized pair and score the next token at the trained answer seam | Evaluate selected yes/no `lm_head` rows plus any biases |
| Independent embeddings | Encode items separately, then index or compare vectors | Cosine, dot or distance according to retriever contract |

A class head is not a slice of the language-model vocabulary unless the model defines it that way.
For a yes/no model verify the two IDs in context, ordering, output-weight orientation, weight tying/quantization and bias.
With a multi-token label, two isolated rows are not equivalent to sequence scoring; implement the actual label contract or refuse it.
Apply normalization and any logits scaling that the full projection would apply.
Use FP32 accumulation/processing where the checkpoint recipe requires it.
TensorFold `qwen3-reranker-hip.md` extracts the rows at load, has a length cutoff and pinned FP32/BF16 oracles, and refuses its unsupported FP16 build.

For finite yes/no scores `y,n`, the two-class log-odds are `y-n`.
The normalized log scores are `y-logsumexp(y,n)` and `n-logsumexp(y,n)`.
Compute `logsumexp` stably by subtracting `max(y,n)`, or compute log probabilities with a stable softplus of the difference.
Do not compute `log(prob_yes/prob_no)` from rounded probabilities; the denominator may have underflowed to zero.
For `y=1000,n=999`, log-odds are 1 and yes probability is about 0.731 despite both raw exponentials overflowing.
For large positive differences probability may round to one; log-odds still preserve rank information.
Widen before subtracting and preserve the original head precision; casting after two logits have already rounded together recovers nothing.
Two-row normalization gives probability conditional on the yes/no label set, not probability over the entire vocabulary.
Record if the endpoint publishes log-odds, conditional probability, logits or a classifier score.

### Verify the sliced head before timing it

Construct a reference using the full vocabulary projection at the answer seam and gather the two declared rows.
Run the optimized projection on exactly those weights, hidden vectors and biases.
Check both logits, their difference and pairwise rankings; a shared offset can conceal a bias error if only the difference is compared.
The full FP32 score row of a 151,936-token vocabulary is 607,744 bytes; two FP32 scores are 8 bytes.
This is an output-size ratio, not a measured traffic or latency ratio.
Quantized heads may need to load adjacent weights or unpack during initialization even when only two scores are retained.
Test a near tie where an FP16 conversion collapses distinguishable logits and an extreme pair where probability-space arithmetic underflows.
Do not treat matching top-1 labels alone as score parity for ranking.

## Batching and memory arithmetic

Persistent generation KV is not needed for a one-pass request unless the API explicitly retains reusable state.
The attention kernel still creates key and value projections or transient equivalent tiles for the forward pass.
Use length buckets with bounded queue delay and bucket-specific token caps.
Keep scratch leasing and in-flight capacity distinct from padded shapes; reclaim only after last-use fences.
Avoid allocating candidate-sampler buffers or full-vocabulary logits for embedding or two-row reranking.

If padding to width `W` across `B` requests, feed `B*W` dense rows versus `sum(n_i)` real rows in a ragged engine.
For full bidirectional dot products, the dense comparison is `B*W^2` versus `sum(n_i^2)`, ignoring kernel tiles and mask skips.
With `[64,64,256,256]`, these are 262,144 versus 139,264 query/key pairs.
For causal masks, compare triangular counts `n_i*(n_i+1)/2` instead.
Tile rounding, activation movement and gather/scatter work can reduce the benefit; measure actual utilization and latency.
Enforce fairness: do not wait indefinitely to fill a cold length bucket.

For a uniform 32-layer model with 8 KV heads, head width 128, FP16 K/V and 4096 retained tokens, the logical KV payload is `2*32*8*128*2*4096 = 536,870,912` bytes.
Do not infer peak allocation savings from this alone: shared K/V, unequal layer dimensions, page rounding and preexisting reserved arenas change the baseline.
Measure reserved and used persistent bytes separately from transient high water.
If comparing service goodput, hold model, output contract, and retrieval-quality gate fixed.

## Verification grid

| Case | Expected discriminator |
|---|---|
| Solo / left-pad / right-pad / ragged | Equal logical row selections, output values within the declared numeric contract, original request order |
| Poisoned pads and neighboring packed inputs | No effect on valid outputs; pad-only requests fail explicitly |
| Exact limit and over-limit with suffix | Same mandatory terminal ID, explicit overflow policy |
| Causal vs bidirectional red control | Future token affects only the bidirectional readout where visible |
| Full / shortened / zero MRL crop | Normalization ownership, per-width norm and explicit zero policy |
| Yes/no near tie and extreme scores | Correct sign, stable finite log values where representable, no FP16 silent fallback |
| Mixed lengths under load | Measured queue p99 and token utilization, no persistent decode cache on the one-pass path |

Pin baseline embeddings/ranks from the checkpoint runtime, not a new implementation agreeing with itself.
Capture selected row indices, mask modes, logits and vector norms at the first discrepancy.
Test score ordering and ties with the intended ranking sort and tie policy.
Use the [bundled probe](../scripts/embedding_and_rerank_probe.py) for numerical smoke tests; it does not qualify backend kernels.
