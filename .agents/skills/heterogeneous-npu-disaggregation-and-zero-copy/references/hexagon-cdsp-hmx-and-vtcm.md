# Snapdragon crossover: QNN HTP, Adreno, or direct Hexagon CDSP

Use this D7 dispatch card with the [mobile NPU skill](../SKILL.md) and its
[backend and buffer cookbook](npu-backends-and-zero-copy-matrix.md).
Compare complete, equivalent phases on the target firmware; these are three
software paths, not necessarily three independent engines.

## 1. Route the phase, not the SoC name

| Candidate | Good first case | Costs that can reverse the decision |
| --- | --- | --- |
| QNN HTP ahead-of-time (AOT) graph | Static, mostly covered prefill or encoder, repeatable shapes | Compile/import, padded rows, graph cuts, retained CPU fallbacks |
| Adreno OpenCL/Vulkan | Dynamic shapes, GPU-resident KV, sampling or vision | Kernel/submit time, shader spills, graphics contention, conversions |
| Direct Hexagon compute DSP (CDSP) | Supported HMX tile, regular DMA, large contiguous region per FastRPC | RPC latency, HVX packing, VTCM fit, unsupported firmware/permissions |

HTP is the Hexagon Tensor Processor; its QNN compiler owns scheduling and
formats. A compiled QNN graph accepting a quantized tensor does not attest
a handset's direct HMX instruction support or expose QNN's tile layout.
Adreno should get the baseline with KV and readout already resident there.
Do not charge a copy on the baseline only if the direct path needs it too.

At each prompt/decode shape, compare exposed time:

```text
QNN    = graph_exec + graph_cuts + import_or_repack + amortized_compile
Adreno = kernel_critical_path + submission + exposed_state_moves
CDSP   = batched_RPC + tiled_compute_critical_path + exposed_state_moves
```

Measure cold and warm separately before modeling amortization. Include layout,
cache coherency, generation dispatch, and padding in the same measured request.
Example (illustrative): 0.6 ms CDSP math beats 1.0 ms GPU math, but three 0.2 ms
RPCs plus 0.15 ms boundary make it 1.35 ms. One RPC makes it 0.95 ms only if the
same batching remains legal and no other work or staging grows.

## 2. Establish the FastRPC memory contract

FastRPC is the host-to-DSP call transport. `rpcmem`, legacy ION and DMA-BUF
are not interchangeable allocator flags. Query the actual allocator, import API,
firmware domain and protection rules; use a supported shared buffer when possible.
Pass the backing FD through the supported import/mapping mechanism and pass a
checked byte offset and length in the request, never a host virtual address.

1. Choose CDSP domain, DSP session generation and intended permissions.
2. Allocate or import the DMA-BUF (ION-exported FD on applicable older stacks).
3. Check heap/protection and CPU/device mapping support independently.
4. Validate `offset <= size` and `length <= size - offset`, with aligned view
   and descriptor lengths checked before narrowing or arithmetic.
5. Register/map with the target session; track the allocation and remote view,
   not a reusable integer FD alone. Pay mapping outside the hot path if valid.
6. Publish only after producer completion and required device visibility;
   bracket CPU access with the allocator/driver's CPU access protocol.
7. Release after the last remote consumer and DMA completion, then unmap
   with the same domain and close only references you own.

A fence signals completion; it does not by itself repair noncoherent cached
aliases. For CPU-mapped DMA-BUFs, use the driver's documented begin/end CPU
access semantics (such as `DMA_BUF_IOCTL_SYNC` where applicable) in addition
to exclusion and producer/consumer synchronization.
Verify both host-to-DSP and DSP-to-host visibility with independently changing
sentinels at odd offsets near page/tile boundaries. Distinguish shared physical
storage from a wrapper that silently bounce-copies on RPC.

After session loss, discard remote maps, mark outputs uncommitted and reopen
the transport before reimport. Never reuse an address from a previous CDSP
session. If import fails, choose an explicit copy with measured cost or a
validated alternate backend; don't report zero-copy in either case.

## 3. Budget and schedule VTCM

HVX prepares byte/vector blocks (128 bytes per vector in the relevant mode);
HMX consumes matrix tiles. VTCM is tightly coupled scratch, not system RAM.
Probe the mode, supported HMX types and the acquired VTCM size at runtime.
Do not assume 128-byte HVX is the DMA or HMX alignment requirement: check each.

Keep a live scratch ledger for the admitted tile and worker count:

| Live allocation | Include |
| --- | --- |
| DMA source staging | Both banks, rounded rows and metadata at actual stride |
| HVX expanded input | Reordered activation/weight tiles, scales, optional rotation scratch |
| HMX working set | Both inputs, accumulator/epilogue tile and padding |
| Control reserve | DMA descriptors/ring if local, stack, guard, private worker scratch |

Two 32-by-32 byte weight banks cost 2 KiB. For an illustrative ledger, add
two 1 KiB activation staging banks, two 2 KiB expanded weight banks, one 4 KiB
INT32 accumulator and 2 KiB control reserve: 14 KiB before alignment and any
extra consumer scratch. Size from peak overlapping lifetimes, not from
input bytes or the advertised maximum. Shrink tiles, reduce workers or
disable ping-pong if the allocation cannot be obtained.

```text
submit_user_dma(tile[0], bank[0])
for i in tiles:
    current, next = bank[i % 2], bank[(i + 1) % 2]
    wait_dma_complete(current)
    if i + 1 < count:
        wait_last_reader(next)
        submit_user_dma(tile[i + 1], next)
    prepare_hvx(current)
    submit_or_run_hmx(current, accumulator)
    record_last_reader(current)
drain_before_publishing(accumulator)
```

Apply the implementation's explicit VTCM ordering/visibility rules on DMA
completion and before an asynchronous HMX consumer. On cancel or failure,
retire both tickets and leases; a timed-out request does not free a live bank.
Validate pipeline fill/drain and one-tile execution. For `n` uniform tiles with
copy `C` and math (including HVX) `A`, ideal overlapped time is
`C + A + (n-1)*max(C,A)` rather than `n*(C+A)`. The ceiling approaches 2x only
when the stages are equal and fully overlap. DMA and GPU/CPU memory traffic
can also compete for the same shared bandwidth.

## 4. Prove packed quantized tiles

Describe tile order and leading dimensions for each operand, sign of each
code, nibble order, zero encoding, scale order and accumulator width.
For affine activation `a = sa*(u-za)` and symmetric weight `w = sw*q`,
compute `(sum(u*q) - za*sum(q))*sa*sw` per scale group.
If the kernel instead uses both operands unsigned, apply both zero-point
cross terms and the `K*za*zw` term, using the same logical/padded count in all
four terms. Signed-to-unsigned bias is not a new calibration.
Floating staging and offset-coded integer paths require different tail fills.
Fill padded inputs with their storage-domain zero and mask output stores.

Check `-128`, `127`, nonzero zero-point, isolated first/last nibbles, odd K,
partial rows/columns, and scales spanning different groups.
Derive worst-case INT32 dot plus compensation bounds for actual tile K;
split or use a wider epilogue if the chosen representation can overflow.
Separate scalar dequant parity, integer accumulation parity, and epilogue
error. Never diagnose a packed scale-stride bug as normal quantization error.
Vectorizing HVX dequant scale loads helps only the measured staging part;
record stalls or repeated unpack on decode versus resident prepacked weights.

## 5. Evidence and release gates

- [llama.cpp `e0f884d` / #32582](https://github.com/ggml-org/llama.cpp/commit/e0f884d4058d7acc117eb768a0a1c5290d0a8b94) adds integer HMX, generic DMA pipelines and VTCM ordering.
- [llama.cpp `39e0748`](https://github.com/ggml-org/llama.cpp/commit/39e0748777b8a47d1cf513f5f094fe7fc27f62df) vectorizes flat dequant scale loads; it is not an end-to-end QoS result.
- [TensorFold `1cd1f9e`](https://github.com/ashhart/TensorFold/commit/1cd1f9e6d621fdf80a7a2113c1f5de9a907c4c4d) checks a Gemma 4 layer-0 query projection on Hexagon, not a full HMX/DMA serving path.

| Gate | Keep the result only if |
| --- | --- |
| Binary and mapping | Actual DSP target, tile type, vector mode, import, and effective VTCM are recorded |
| Operator | Cold/warm plus neighboring shapes; compare single-bank and ping-pong and record RPC/pack time |
| Quality | Reference logits and state within declared tier; stale-bank and swapped-scale controls go red |
| Serving | Paired cold/warm runs across short/long prefill, decode, and display load; record p99 and joules/token |
| Receipt | Model/quant, firmware, driver, worker count, bytes and pad/coverage ratios tied to the measured build |

Keep an explicit QNN/GPU/CPU fallback for unsupported shapes and memory
imports. A favorable isolated HMX result alone is not a route promotion.
Compare fallback across cold context creation and warm session reuse; record
which firmware and allocator combinations supported direct dispatch.
On the crossover boundaries, force a small VTCM allocation or an unsupported
HMX tile and verify the alternate path preserves exact logical row counts.
