# Generative inference performance: a first-principles primer

Start here if you've never profiled a model. The job is to make the same useful output take less time and memory, not to maximize a single profiler counter.
1 GB is one billion bytes; 1 GiB is 1,073,741,824 bytes. A microsecond is one millionth of a second.
Numbers below are illustrative unless associated with a measurement and workload.

## What goes into one step

**Text:** A tokenizer maps text to integer IDs. An embedding lookup turns each ID into a row of numbers.
A large language model (LLM) passes rows through layers of normalization, token mixing (attention or recurrence), and channel mixing (a feed-forward network).
Residual connections add a layer's result to the earlier row. The final projection yields logits, the unnormalized scores for the next token.
Greedy decoding picks the greatest logit. Sampling instead draws from a probability distribution derived from logits.

```text
ids = tokenize(text)
rows = embedding[ids]
for layer in model:
    rows = rows + layer.token_mixer(layer.norm(rows), state)
    rows = rows + layer.channel_mixer(layer.norm(rows))
next_id = choose(model.readout(rows[-1]))
```

**Prefill** reads a prompt, generally many rows per model step, and builds reusable state.
**Decode** produces one new token per sequence per step; each next token depends on the previous choice.
At batch size one there is usually one input row at decode. At batch size 16 there can be 16 independent rows.
Speculative verification evaluates several suggested next-token positions at once, but only an accepted prefix or verified tree path becomes committed state.
Goodput is useful completed work per second; drafted or discarded tokens are workload, not goodput.

**Vision:** Pixels are decoded, resized and normalized, then split into patches.
A vision transformer (ViT) treats patches as rows; its projector aligns them to the language model's representation.
A vision-language model (VLM) places them at media positions in the prompt; position handling must preserve image or video coordinates.
Image preprocessing, encoder compute, projector transfer and language prefill can be timed separately.

**Audio:** Window waveform samples, transform to frequency bins and project into perceptual mel bands.
An audio encoder converts time frames to input vectors. A talker can consume text/hidden states and predict several discrete codebook symbols per audio frame.
The vocoder turns symbols back into waveform samples. Time to first audio is the critical path to the first playable frame, not full-utterance throughput.
Media may share memory with text operators without being executable on the same core or stream.

**Experts:** A mixture-of-experts (MoE) layer scores experts in a router and picks a small number per token.
Rows are grouped by expert; the expert result is weighted and combined into each original row.
If 32 rows each pick 4 experts, 128 row/expert pairs run, but their distribution can be highly skewed.
Cold experts can wait for storage or transfers; hot experts may share physical cache.
Per-layer embeddings (PLE) are different: row IDs select data directly, without running a bank of large matrix operators.

## Why 1,024 prefill rows and one decode row obey different laws

Use output `Y[M,N] = X[M,K] @ W[K,N]`.
`M` is token rows, `K` inputs per row and `N` outputs per row. A dot product sums `K` products.
The conventional operation count is `F = 2*M*K*N` floating-point operations (FLOPs), counting multiply and add separately.
One row is general matrix-vector multiplication (GEMV). Many rows use general matrix-matrix multiplication (GEMM).

For `K=N=4096`, weights in 16-bit floating point (FP16) occupy 32 MiB.
At `M=1`, weights alone cost 32 MiB to fetch for 33.6 million operations: about 1 operation/byte.
At `M=1024`, the same weights feed 34.36 billion operations; two half-precision activation matrices add 16 MiB.
If the kernel transfers each tensor once, that is about 683 operations/byte rather than the weight-only 1,024.
Large rows do not automatically win: poor tiling, small experts, or repeated loads may lower effective reuse.

Quantization stores codes and scale metadata to reduce transfer bytes. Four-bit weights need about one quarter of FP16 payload.
At `M=1`, that raises ideal weight-only intensity from 1 to 4 operations/byte.
At `M=1024`, converting activations once may unlock a faster matrix instruction; at `M=1`, the same conversion may add more time than it saves.
`W4A16` means four-bit weights and 16-bit activations. `W4A4` also uses four-bit activations; it adds a distinct numerical risk.
Choose kernel tiles by row count, width, occupancy and representation, not by whether the call site name says "prefill."

## Roofline: compare operations and bytes before coding

`I = F/B` is arithmetic intensity in operations per byte, with `B` measured at the memory level of interest.
`P` is sustained compute rate (operations/s); `W` is sustained bandwidth (bytes/s).
Ridge point `I_r=P/W`, attainable rate at most `min(P,I*W)`, and runtime at least `max(F/P, B/W)`.
This lower bound assumes ideal overlap and excludes launch latency, synchronization, divergence and queueing.

### Worked CPU example

Suppose the measured matrix compute ceiling is 1 trillion operations/s and memory bandwidth is 100 GB/s.
The ridge is 10 operations/byte.
The single-row FP16 projection above takes at least `33.55 MB / 100 GB/s = 336 us` for memory.
Its compute time bound is `33.55 million / 1 trillion = 33.6 us`.
The 1,024-row projection with 48 MiB traffic costs at least about 0.50 ms for memory and 34.36 ms for computation.
CPU vector bandwidth, tile compute and threaded barriers are independent limits; a slow host thread can dominate below those roofs.

### Worked GPU example

Suppose a graphics processing unit (GPU) sustains 120 trillion operations/s and 800 GB/s in the applicable format.
The ridge is 150 operations/byte.
The single-row four-bit projection (8 MiB payload) requires more than 10.48 us to fetch, vs about 0.28 us of ideal arithmetic.
The broad FP16 prefill example, assuming that same applicable compute roof, costs 0.286 ms in math and 0.063 ms in bytes.
Real service may be launch-bound instead: ten kernels separated by 5 us cost 50 us of idle time even if their math improves.
Do not compare integer matrix operations with a floating-point roof that the chosen instructions cannot reach.

### Classify a trace by intervals

```text
busy = union_length(sorted(execution_intervals_by_device))
bubbles = (wall_time - busy) / wall_time
traffic_rate = measured_device_bytes / max(active_time, timer_resolution)
```

Two concurrent kernels lasting 6 and 4 us can overlap for 2 us, so they contribute 8 us of busy time, not 10.
If memory is near the sustained roof and compute idle, reduce bytes moved, improve reuse, or shrink representations.
If math is saturated, use higher-throughput instructions, skip provably unnecessary work or improve operator mix.
If grid occupancy is low, inspect tiles and available parallel work before assuming the system is genuinely compute-bound.
When both counters are low, distinguish host gaps, dependencies, small grids, serial page faults and mismeasured bytes.
For a kernel taking fraction `f` of wall time, making it `s` times faster gives total speedup `1/(1-f+f/s)`.
Example: 2x on 20% of the step gives about 1.11x overall if everything else is unchanged.

## Memory hierarchy: capacity, latency and bandwidth are different

The ranges below are orders of magnitude, not dispatch constants. Measure your architecture and access pattern.

| Level | Approximate cost or bandwidth | What the engine controls |
|---|---|---|
| Registers | About one to several cycles for straightforward operations | Accumulators and packed operands; register spills turn into memory traffic |
| Warp or SIMD lanes | Tens of cycles for some lane exchanges; not a storage tier | A warp executes lanes together; SIMD means single instruction, multiple data |
| Shared static RAM (SRAM) | Typically tens of cycles; many TB/s aggregate on GPUs | Tile staging, bank mapping and synchronization |
| L1 / level-two cache (L2) | Tens to a few hundred cycles, hardware dependent | Coalesced loads, output tile order and useful reuse |
| Last-level cache (LLC) | Tens or hundreds of ns on hosts | Cross-core sharing, per-socket placement and cold rotation |
| High-bandwidth memory (HBM) / low-power DDR (LPDDR) | Hundreds of ns; roughly tens of GB/s to several TB/s | Packed weights, reuse and working set |
| Peripheral Component Interconnect Express (PCIe) | Microseconds of setup; often tens of GB/s with large copies | Pinned slabs, coalescing, asynchronous transfer and queue depth |
| Non-Volatile Memory Express (NVMe) drive | Often tens to hundreds of us per access; several GB/s sequential | Aligned batches and predictable I/O; no dependency on page-fault order |

Latency asks how soon one result arrives; bandwidth asks how much data many overlapping requests can move.
A 4 KiB storage read taking 80 us gives just 51.2 MB/s if issued serially. Concurrency helps only while the device and memory budget sustain it.
Coalesced device loads let adjacent lanes fetch adjacent words; a strided gather may consume a cache line per lane.
Shared-memory banks let multiple lanes access different partitions at once. Bank conflicts serialize accesses to the same bank.
Unifying physical memory doesn't prove shared pointers, cache coherency or page residency. Record operating-system and driver behavior.
An asynchronous copy does not imply useful overlap: the consumer still needs an event indicating data is ready.

## Attention, KV cache, and alternatives

Each query scores keys and normalizes scores with softmax; attention returns a weighted sum of values.
Without a key/value (KV) cache, a decoder would repeatedly recompute prompt key and value vectors.
The basic payload per token is `2 * layers * kv_heads * head_dim * bytes_per_element`.
For 32 layers, 8 KV heads, width 128 and 2 bytes/element, that is 131,072 B (128 KiB) per token or 4 GiB at 32,768 tokens.
Budget extra space for metadata, allocator slack and speculative state.

**Multi-head attention:** each query head has its own KV head.
**Grouped-query attention (GQA):** several query heads share each KV head. For 32 queries and 8 KV heads, the sharing factor is four and the cache is four times smaller than 32 KV heads.
**Multi-query attention (MQA):** all queries share a KV head.
**Multi-head latent attention (MLA):** store a compressed latent instead of the full expanded keys and values. A readout may algebraically absorb projection weights to avoid expansion at decode.
**Sliding-window attention (SWA):** read only the most recent window. A modulo ring stores those positions while preserving absolute position information.
**Recurrent token mixer:** update a bounded internal state each token instead of scanning all prior KV. Gated DeltaNet (GDN) and Mamba are examples.
Stopping, rolling back or branching a recurrent state is not equivalent to truncating KV; checkpoint or replay an explicitly valid path.
Many models mix these layouts. Count actual layer classes rather than multiplying a single estimate across every layer.

Rotary position embedding (RoPE) rotates query/key pairs according to position. Multimodal RoPE can use time, height and width coordinates.
Pruning visual tokens is not permission to renumber positions; prefix reuse is not permission to share untrusted tenant artifacts.
Streaming or FlashAttention implementations keep only a running maximum, denominator and weighted value numerator while consuming tiles.
For two equally scored values `[2,8]` it outputs their average, `5`; if one score increases by `ln(3)`, its weight is three times as large, giving `6.5` if the higher-scored value is 8.
Splitting keys across blocks can improve occupancy, but partial softmax states need a common exponent and fixed merge order for repeatability.

## Data to capture on the first attempt

- **TTFT (time to first token):** queue, input staging, prefill and first decode/readout from request arrival.
- **TPOT (time per output token):** time between generated tokens after the first; record tail percentiles and jitter.
- **TTFA (time to first audio):** arrival to first playable audio; don't count mute or invalid frames.
- **Batch and distribution:** independent sequence count, actual row count, context distribution, padding, experts per token and speculative acceptance.
- **Memory:** allocated versus resident, hot vs cold, cache hits, bytes moved, faults and high-water mark by phase.
- **Quality:** reference output distribution, tolerances, fixed-token traces, worst-case correctness and exact guarantees.
- **Hardware:** clocks, temperature, process affinity, software versions, memory channels and enabled instruction capabilities.

Example: a 50 ms first-token latency plus ten successive tokens spaced 10 ms apart is about 150 ms for 11 output tokens, not 110 ms.
Use cold and warm runs; alternate baseline and candidate in A/B/B/A order to reduce drift.
For reproducibility use a fixed input set, seed where relevant, and record artifact hashes plus outliers, not only mean values.

## Six beginner traps

### 1. Timing only a warm layer

A repeated 32 MiB layer can fit within a 64 MiB cache while the full model streams cold weights.
Rotate independent weights totaling roughly twice the last-level cache and also measure real request traces.
Report which measurements are hot, cold, or a mixture.

### 2. Calling higher occupancy higher throughput

Occupancy describes resident parallel work, not useful output.
Padding 15 empty matrix rows can keep a device busy with mostly unused math.
Use shape-specific vector and matrix implementations and measure bytes per useful token.

### 3. Treating every memory saving as a speedup

A more compact cache can add unpack instructions and slower irregular loads.
Time unpack, transfers and math on each backend and credit capacity gains separately.
Do not confuse an application's total memory graph with the device's active resident working set.

### 4. Losing correctness in a graph rewrite

A view is an alias, not a copy. Another graph branch may still need its source bytes.
Prove lifetimes with fork/join and asynchronous readers; use poisoned arenas and noncontiguous shapes.
Check both the fused node inventory and outputs, because a safe fallback can hide a performance regression.

### 5. Evaluating only easy tokens

Cosine similarity does not observe an overall scale error; one strong retrieval needle ignores close choices.
Use norm ratio, teacher-forced output probabilities and downstream long-context, tool and code tasks as appropriate.
Always run deliberate broken-code controls to demonstrate the gates detect errors.

### 6. Ignoring the serving scheduler

Faster verification may change an adaptive controller's depth. Faster media encoding can also starve accelerator submission if it steals threads.
Measure end-to-end goodput and tail latency under realistic queues; compare fixed and active controllers to identify shifts.
Add only one change at a time until you know which interactions are real.

## What to read next

### A first profiling exercise

1. Pick one short text prompt, one long prompt and one image or audio prompt of known size.
2. Record expected prompt and generated token counts so repetitions are comparable.
3. Run solo, then with seven unrelated peers, keeping the model and generation length fixed.
4. Time initialization, media stages, prompt processing and the next-token loop as separate spans.
5. Estimate the bytes and operations of the slowest linear or attention operator.
6. Compare interval union, memory traffic and computed useful rows; classify one dominant limit.
7. Change only one proposed mechanism, repeat the trace, and inspect numerical and user-visible outcomes.

Picture a 10 ms token step in which the device executes 6 ms and an avoidable host synchronization burns 4 ms.
A 2x faster arithmetic kernel taking 2 of those 6 ms can remove no more than 1 ms from the 10 ms step.
Removing 3 ms of measured host gaps can do more; double-check that waiting has not simply moved into prefill or another stream.

If weights occupy 3 GiB and the cache grows by 128 KiB per token, 32K tokens bring the sum to about 7 GiB before scratch.
That is a capacity problem on a device with a 6 GiB working budget even if the steady-state decoder would be fast enough.
Options include reducing bytes per cache entry, using a local attention model, or moving an appropriate subsystem out of the constrained tier.
Check the numerical contract before selecting any of them.

Return to the [router](../SKILL.md) with one suspected bottleneck and an observed profiler signal.
Check [hardware caching and alignment](../../../../docs/checklists/hardware-caching-and-alignment.md) when physical memory layout limits bandwidth, and [profiling and timing pitfalls](../../../../docs/checklists/profiling-and-timing-pitfalls.md) before trusting microbenchmarks or async GPU timers.
Use the [composite playbook](beyond-sota-composites.md) only after measuring the component changes independently.
