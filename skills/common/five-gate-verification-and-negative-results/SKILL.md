---
name: five-gate-verification-and-negative-results
description: Qualify inference changes with binary, microbench, quality, serving and receipt gates backed by cross-engine negative results.
surprise_score: 4.0
surprise_tier: 1
effectiveness_score: 2.9
effectiveness_tier: 1
---

# Five gates for inference optimization

## When to Use
### Mental Model (First Principles)

An optimization can make one operation faster and still make the inference engine slower or return different tokens. A 5-microsecond gain per layer across 32 layers saves at most 160 microseconds per step if nothing else moves. Token choices can flip on tiny numerical differences, while an output scaled by two can still look identical to a direction-only metric. Tests with freshly zeroed memory also miss errors that appear when the engine reuses old buffers. Look for changes in busy time, bytes, dispatch, token or state metrics, and end-to-end latency rather than trusting one average.

Read [the negative-result ledger](references/master-negative-result-ledger.md) before choosing a hypothesis, and pair Gates 1, 2 and 4 with [profiling and timing pitfalls](../../../docs/checklists/profiling-and-timing-pitfalls.md) and [hardware caching and alignment](../../../docs/checklists/hardware-caching-and-alignment.md).

## Quantitative Crossovers & Equations

Cosine similarity compares output direction: `cos(y,r) = dot(y,r)/(norm(y)*norm(r))`, where `y` is a candidate tensor, `r` the reference and `norm` Euclidean length.
Require norm ratio `norm(y)/norm(r)` too. Example: `r=[3,4]`, `y=[6,8]` gives cosine 1 and norm ratio 2, which must fail.
Teacher forcing sends the same known token IDs through both candidates, localizing errors instead of comparing different generated prompts.
Kullback–Leibler divergence (KL) measures how probability distributions differ; `p99` is its 99th percentile across fixed tokens.

| Tier | Minimum cosine | Norm ratio | Maximum KL p99 |
|---|---:|---|---:|
| Lossless | 0.9995 | 0.995–1.005 | 0.0001, plus exact token-hash policy |
| Quantized | 0.995 | 0.980–1.020 | 0.005 |
| Aggressive low-bit | 0.990 | 0.950–1.050 | 0.02 |

Handle zero reference tensors explicitly, assert finite values where required, and report worst layers as well as a summary.
Serving speedup is median baseline latency divided by median candidate latency. Example: `10.2 ms / 10.0 ms = 1.02x`, above the 1.015x minimum if paired noise and required cells also pass.

## Step-by-Step Optimization Recipe

### Naive (Slow/Broken) vs. Optimized (Fast/Exact)

```text
# Naive: a single warm timing and cosmetic aggregate accuracy.
ship_if(benchmark_one_layer(candidate) < baseline and cosine > 0.99)

# Optimized: fail closed and keep enough evidence to reproduce.
require(binary_and_memory_contract())
require(cold_rotation_microbench_with_boundary_shapes())
require(teacher_forced_accuracy_and_red_controls())
require(locked_clock_cold_and_warm_serving("ABBA"))
write_receipt(commit, compiler, hardware, thresholds, traces, failures)
```

1. **Binary contract:** inspect the actual instruction set architecture (ISA), register spills and programmatic dependent launch (PDL) waits; never stop at source assembly if final code can move loads.
2. **Isolated performance:** bench at least four rotating weights and at least twice last-level cache capacity; include warm controls and neighboring shapes.
3. **Accuracy and memory:** run four-layer teacher-forced fake-quant in under 60 seconds where fixture size permits, plus applicable full-model checks. A fake-quant reference simulates quantization before high-precision computation.
4. **Serve:** interleave baseline A, candidate B, B, A; pin clocks where supported and record temperature and workload. Measure first token and per-output-token delay, concurrent request fairness, and prefill work actually executed.
5. **Receipt:** bind device, driver, compiler, model, input hashes, shape, clock, binary findings, numerical metrics and negative controls to the measured revision.

Extended gates `G1..G21` are named fixtures, not a second run order.
For a mixture-of-experts (MoE) route swap, inspect the top expert-score margin and key/value (KV) or recurrent state cosine. `>0.991` with a measured one-unit-in-last-place tie supports a routing hypothesis, not a blanket exemption.
G14 requires media hash isolation, three-axis multimodal rotary position embedding (3D-mRoPE) pruning fidelity, and per-layer embedding (PLE) / vision transformer (ViT) lease safety.
Lifecycle and serving gates cover the full boundary around the forward pass: G15 checks pretokenizer regex identity, split-UTF-8 and stop-string streaming frontiers, control-token isolation, and multi-turn template prefix stability; G16 requires zero unconsumed checkpoint tensors and layer-by-layer teacher-forced parity past base context before kernel tuning; G17 verifies high-precision rotary angle reduction, pair-layout parity, attention scaling, and finite softcap/masked-row bounds; G18 checks templated multilingual/code calibration, rare-expert quotas, and non-dominated target-bits-per-weight Pareto selection; G19 enforces multi-resource credit admission and device-fence-gated slot reclamation under burst, slow-reader, and mid-flight disconnect load; G20 requires pre-allocation checked-integer rejection across all 40 malformed-container classes and zero arbitrary code deserialization in serving workers; and G21 requires disaggregated prefill/decode open-loop goodput to beat tuned chunked prefill with versioned wire contracts and bounded peer-loss lease recovery.

## Cross-Engine Evidence

- TensorFold planted 17 faults in an Intel matrix arithmetic model; a harness must reject broken arithmetic, poisoned state, and corrupted guard bytes.
- TensorRT-Edge-LLM uses `edgellm_cuda_check` to inject a failure at a deterministic CUDA call and reject continued non-diagnostic work.
- llama.cpp and vLLM caught recurrent/attention reuse errors with poison; `0.0 * NaN` stays NaN (not-a-number).
- FlashInfer found a compiler configuration that removed a required dependent-grid wait; TensorFold found a load hoisted in final assembly.
- ExecuTorch proves arena non-overlap; fusion inventory tests such as `test-fusion.cpp` and `DualGemm` catch silent fallback even when outputs still match.

## Anti-Patterns & Reverted Traps

- Never count skipped work as a numerical match unless both sides executed equivalent inputs and outputs.
- Never use warm one-layer loops to change cold serving cutoffs.
- Never require only that positive tests pass: deliberately broken scale, tail and accumulator fixtures must go red.
- Do not call a faster kernel a service win if an adaptive draft controller shifts depth and lowers accepted tokens per second.

## Verification Contract

Use the ledger's strengthened gates for changed subsystems and report both red-control detection and passing baseline controls.
For deterministic replacements compare run-to-run, solo-to-concurrent, fresh-to-resumed, tensor-parallel partitioning where contracted, and drafted-to-undrafted greedy outputs.
Require zero new spills, guard corruption, error swallowing and cross-tenant hits; preserve failure logs even when a candidate is discarded.
