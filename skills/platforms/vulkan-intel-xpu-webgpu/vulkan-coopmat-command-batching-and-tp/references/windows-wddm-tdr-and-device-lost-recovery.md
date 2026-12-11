# Windows WDDM: tile long work and recover a lost device

Keep the desktop responsive without registry changes. Pair this playbook with
the [Vulkan skill](../SKILL.md) and its
[shader and batching reference](vulkan-spirv-and-batching-rules.md).
The timeout and working set belong to the shipping driver/system, not the
hardware spec or an application-configured memory pool.

## 1. Understand the deadline

Windows Display Driver Model (WDDM) asks the scheduler to preempt long GPU work.
The [default TDR preemption wait](https://learn.microsoft.com/en-us/windows-hardware/drivers/display/timeout-detection-and-recovery)
is 2 seconds (`TdrDelay`); timeout detection and recovery (TDR) can reset a
GPU engine or adapter. It is not a two-second allocation for each submit.
Actual preemption granularity is driver, engine and workload dependent.
A high-priority queue does not interrupt an effectively non-preemptible shader.
A submit cap cannot shorten a single bad dispatch either.

Start with a **50 ms maximum measured work quantum per submit**, with up to
100 ms only where compositor and workload receipts permit. Treat these as
engineering ceilings, not guarantees; shared displays may require far less.
60 Hz gives 16.67 ms/frame and 120 Hz gives 8.33 ms/frame. Even a legal 50 ms
submit must consist of interruptible work or measured yield opportunities.
Check displayed frames and queue delay, not just application kernel p50.
Do not ship [TDR registry overrides](https://learn.microsoft.com/en-us/windows-hardware/drivers/display/tdr-registry-keys);
Microsoft documents them for driver testing/debugging.

## 2. Split the work before submitting

1. Capture GPU timestamp intervals per dispatch and per queue submission.
   Record host enqueue separately from actual GPU work and queue wait.
2. Tune by driver, shape, dtype, preemption and clocks. Find the longest
   cold or contended dispatch, not the kernel with the largest warm average.
3. If one prefill GEMM overruns, first tile independent output rows/chunks.
   Use base offsets for activation/output and predicated final rows.
4. If one row chunk still fails, consider column tiles or an explicit
   Split-K with bounded FP32 partials, deterministic merge and one epilogue.
   Don't run bias, activation or scaling once per partial unless valid.
5. Apply row/workgroup selection separately for scalar and cooperative-matrix
   FlashAttention. More workgroups or fewer queries per group can reduce
   spills; more queries per group is not always more efficient.
6. If one attention row still overruns for large K/V, split KV with a
   stable online-softmax merge, preserving positions, masks and row validity.
7. Cap both dispatch time and cumulative time per submit. A single submit
   with many short kernels can still starve competing work; bound queued
   submissions so already-recorded work cannot monopolize the device.

For split KV, each nonempty slice exports max `m`, mass `l=sum(exp(s-m))`,
and numerator `u=sum(exp(s-m)*V)`. With joint `M=max(m)` use
`sum(exp(m-M)*u) / sum(exp(m-M)*l)` per row. Skip empty/masked slices in
this arithmetic and explicitly handle the model's fully masked row policy.
Apply masks before partial max and keep cache positions stable across splits.
For independent query slices the outputs need no partial merge.

```text
for kernel in dependency_order:
    for slice in tile_until_bounded(kernel, device_shape_history):
        if budget_would_overrun(slice) or fairness_boundary_near():
            submit_ready_dependencies_and_yield()
        record(slice, explicit_barriers_and_base_offsets)
submit_remaining_and_track_completion()
```

Budget measured worst relevant cold/contended cells, add slack for clock
changes, gate a new largest shape to a conservative route until calibrated,
and record CPU overhead of extra submits. Preserve storage visibility across
command buffers and queue ownership across queue families.
Use bounded in-flight resources and admission/backpressure, not one queue
with steadily increasing latency. Explicitly exercise copies and graph warmup.

### Adreno scalar attention receipt

[llama.cpp `78ffbaa` / #30829](https://github.com/ggml-org/llama.cpp/commit/78ffbaa18533c2ed51eab2ef5ae0702330efc3e9)
caps large-head Qualcomm scalar attention at eight rows per workgroup.
At 16 rows the Adreno X1-85 fixture spilled 264 scratch bytes per invocation;
eight rows eliminated reported scratch. At head width 256 and KV length
4096, `nb=64` dropped from 711 ms to 17 ms and `nb=512` changed from no
result to 125 ms. The latter is not below a 100 ms submit target.
Smaller heads retained 16 rows in that fix. This establishes a spill cliff,
not a universal row limit, cooperative-matrix result, or TDR-free guarantee.

## 3. Admit against live budgets

- D3D12/DXGI: use [`IDXGIAdapter3::QueryVideoMemoryInfo`](https://learn.microsoft.com/en-us/windows/win32/api/dxgi1_4/nf-dxgi1_4-idxgiadapter3-queryvideomemoryinfo)
  for the correct adapter, node and local/non-local segments. Track `Budget`
  and `CurrentUsage`; use budget-change notifications where appropriate.
- Vulkan: if [`VK_EXT_memory_budget`](https://registry.khronos.org/vulkan/specs/latest/man/html/VK_EXT_memory_budget.html)
  is available, chain `VkPhysicalDeviceMemoryBudgetPropertiesEXT` to
  `vkGetPhysicalDeviceMemoryProperties2`, recording per-heap `heapBudget`
  and `heapUsage`. Report unavailable estimates explicitly.
- Both are operating estimates, not guaranteed capacity. Different heap
  types can share backing, especially on UMA; don't sum mirrored budgets.
  Leave reserve for display, driver, overlap, readback and allocator peaks.

Sample on admission, resize/eviction and budget-change events; keep polling
off the critical path. Require `usage + incremental_peak + reserve <= budget`
in each relevant segment. Count active KV plus transient repack/shader
scratch and overlapping old/new allocations. If the check fails, reduce
prefill, evict only fenced inactive buffers, choose host placement or reject
admission. Correlate state with paging/fault and tail-latency events rather
than treating allocation success as proof of residency.

## 4. Tear down by generation; then rebuild

1. At the first `VK_ERROR_DEVICE_LOST` or `DXGI_ERROR_DEVICE_REMOVED` (including
   reset/hung reason codes), atomically poison that worker generation and
   stop admission. Record the first error, device/driver, shape and last good
   completion. Query D3D12 `GetDeviceRemovedReason` and DRED diagnostics or
   Vulkan device-fault data if enabled/supported; bound diagnostic latency.
2. Fail pending submissions through one coordinator, cancel stale tasks and
   make every wait observe poison or a bounded timeout. A signal after loss
   is not a proof of valid output. Follow API destruction rules; do not loop
   on device-idle waits to obtain successful completion from a lost device.
3. Keep CPU-owned request metadata, committed token/sample cursor, immutable
   model assets and validated host checkpoints. Treat device KV/recurrent
   state, readbacks, descriptors and mapped outputs as unknown after loss.
   Publish nothing from a partially completed submission.
4. Destroy old queues and dependent resources in API order, then recreate
   device, pipeline cache as compatible, allocators, descriptors, queues,
   graphs and synchronization objects. Process-isolated workers can also
   be replaced if teardown itself fails to return within the host deadline.
5. Reprobe capabilities and budget, stage weights, rebuild request state by
   cold replay of committed history (or restore an independently verified
   host snapshot), warm a small parity fixture, then publish the new epoch.
   Give retries an attempt/deadline budget or fall back to another adapter/CPU.

Check generation on every completion and callback. Keep external emission
transactional: a committed token is never sampled/emitted twice on replay;
an uncommitted response is not described as successful. Compare with a
fresh deterministic run after a reset at each commit boundary.

## 5. Release gate

Run a bounded stress matrix on a test worker, not by forcing system-wide
resets on a live desktop. Start with mocked result codes and generation
invalidation; reserve driver recovery trials for a suitable test host.

| Test cell | Evidence to save |
| --- | --- |
| One dispatch vs. many small dispatches | Longest uninterrupted GPU span, queue delay and frame misses; distinguish spill from backlog |
| Cold/warm and largest valid shape | Exact query rows, K/V extent, split geometry, cold compilation and short tail coverage |
| Display + near budget | Budget/usage deltas by segment, paging stalls, presentation p99 and admission behavior |
| Loss during asynchronous readback | Last valid commit, poisoned old epoch, deterministic replay and recovery time |
| Repeated loss on the same shape | Bounded retry followed by observable alternate path or explicit failure |

Check at least one integrated and one discrete configuration when both are
supported; don't translate an Adreno row cap to another vendor's scheduler.

Record driver, queue/engine, clocks, kernel variant, per-dispatch/submit
max/p99, frame misses, live budget and last committed request boundary.
Compare cold/warm prefill and long attention at display load on each tested
driver and adapter. Verify scalar/coopmat tails, empty KV and Split-K parity.
Inject loss before submit, before completion, and during resize and recovery;
verify no stale callback, double emission, surviving old epoch or endless
wait. Retain the conservative path when the desktop budget or quality
contract fails, even if throughput is higher in isolated runs.
