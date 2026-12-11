# Sustained edge performance, energy and foreground responsiveness

Optimize useful generation under a thermal and foreground latency budget, not the fastest first turn.
This checklist covers mobile, laptop and embedded sessions with mixed prefill/decode, idle gaps and UI activity.
See [by device](by-device.md) for platform dispatch and [timing pitfalls](profiling-and-timing-pitfalls.md) for clock, order and interval accounting.

## Define the useful work and observation window

- [ ] Fix model, quantization, prompt/media lengths, output quality, turn schedule and displayed content.
- [ ] Count committed useful output tokens; do not count rejected drafts, padded rows, replayed prompt rows or hidden warmup.
- [ ] State how early stops, failed turns and aborted outputs enter the denominator.
- [ ] Record cold init/first turn, warm burst, active plateau and post-work idle/tail separately.
- [ ] Compare equal useful work over the same wall window, or label open-loop offered-load goodput and missed work explicitly.
- [ ] Include the full inter-turn idle and a consistent tail long enough to expose power retention.
- [ ] Use paired A/B/B/A blocks with comparable power mode, initial conditions, ambient and process state.

TTFT is time to first client-visible token.
ITL is the client inter-token gap; TPOT is time per output token, one mean per request after first output.
Report p50 and p99 separately for burst and steady windows.
Use fixed offered turn times even when one candidate delays or drops work.
If output counts differ, show served turns and completion/quality outcomes alongside energy.
For thermal trials keep the production governor enabled; clock locks belong in separate diagnostic runs.

## Whole-window energy, not active-only power

Integrate energy over a shared window `E = integral(P(t) dt)` in joules.
For sampled watts and monotone timestamps in seconds, trapezoids give `E ≈ sum((P_i + P_next) * dt / 2)`.
Use an energy counter directly when available, detecting wrap, resolution, mode changes and reset.
Compute `J/tok = E / N_committed` and `tok/J = N_committed / E` for the same cohort.
If no useful tokens complete, report energy and failure; do not treat efficiency as zero measured cost.

| Measurement | Includes | Avoid |
|---|---|---|
| Whole device upstream of rails | Compute, DRAM, NPU tail, wakeups, display and other loads | Adding rail measurements already included in the total |
| Selected accelerator rail | Only the labeled rail, not necessarily its memory | Calling it whole-device energy |
| Platform battery counter | Battery-side energy with measurement cadence/quantization | Comparing charging and discharge as identical budgets |
| Differential matched idle | Incremental workload cost relative to like UI/display baseline | Subtracting a mismatched screen, radio or brightness state |

Log start/end device state, screen refresh and brightness, battery state/power source, meter and sample cadence.
Time-align rail and event clocks and include uncertainty for short peaks.
Use energy counters or a measured interval appropriate to sensor resolution; don't multiply one peak sensor reading by the run length.
If overhead from telemetry is material, move it off the inference submitter and measure its own cost.
Report gross and incremental energy separately when baseline subtraction is possible.
Measure post-inference DRAM/NPU rail tails and wake energy; neither is necessarily accounted by process CPU time.

Example: 600 output tokens at 8 W for 10 s followed by 2 W for 5 s use 90 J over 15 s, or 0.150 J/tok.
At 5 W for all 15 s, the same work uses 75 J, or 0.125 J/tok.
Active-only reporting would give the first policy 80 J and obscure its 10 J tail/idle cost.
If the slower policy violates TTFT or frame SLO, it is still not the shipping choice.

## Diagnose the plateau and the voltage knee

Dynamic voltage/frequency scaling (DVFS) changes the power/performance point as demand, thermal and power limits change.
Dynamic switching power roughly follows `P_dynamic = alpha * C * V² * f`.
`alpha` measures switching activity, `C` effective capacitance, `V` voltage, and `f` clock frequency.
Leakage, memory refresh/traffic, regulators and wake costs are separate terms.
Near a higher-voltage knee, an extra clock step may cost much more power than it saves in runtime.
At a memory bandwidth ceiling, raising a compute clock might buy little speed.

| Trace symptom | First diagnostic contrast | Likely intervention if confirmed |
|---|---|---|
| Clocks and tok/s fall with headroom near throttling | Same workload with lower sustained compute policy | Less heat per turn; shorten quanta or move phase |
| Power rises but tok/s barely changes | Sweep compute clock/effective core count and measure bandwidth | Tune to the lower-voltage knee |
| Clock steady but later turns slow | Control context growth, prefix hits and media mix | Measure context or queue effects rather than assume thermal |
| Fast bursts but large tails between turns | Measure idle rails and interrupt/fence cadence | Batch safely, park workers or reduce wake churn |
| Foreground misses worsen with low average occupancy | Trace maximum GPU command/wait interval | Shorten nonpreemptible dispatches |

On the cited [20-iteration edge study](https://arxiv.org/html/2603.23640), iPhone 16 Pro decode on Qwen2.5-1.5B 4-bit fell from **40.49 to 23.67 tok/s**, about **41.5%** from peak to hot plateau.
That is a workload/device receipt, not a universal throttle timer or throughput loss.
LiteRT-LM `e5da87e` introduces cooldown between benchmark runs; use such a harness to isolate controlled bursts, not to measure sustained production policy.
Record per-phase throughput and accepted draft ratio along with frequency, headroom and temperature traces.
Define a plateau before looking at results: for example, require device temperature/headroom trend and median turn rate to stabilize across successive windows.
If no plateau is reached within the test time, state that rather than declaring a stable result.
Test ambient, battery/charging, fan and enclosure permutations that represent the product.
Do not cool between turns in the sustained cohort.

## Hysteretic thermal controller

Use the OS thermal status and a smoothed pressure signal plus observed UI frame pressure.
Define pressure orientation first: larger means closer to the limit in the controller, converting the platform metric accordingly.
On [Android ADPF](https://developer.android.com/games/optimize/adpf/thermal), `getThermalHeadroom` is a forecast/indicator toward throttling (around 1.0 at the severe threshold on supported devices), not a portable raw temperature.
Respect platform polling limits, unsupported or `NaN` values and vendor-specific thresholds.
On Apple, use [`ProcessInfo.thermalState`](https://developer.apple.com/documentation/foundation/processinfo/thermalstate-swift.property) (`nominal`, `fair`, `serious`, `critical`) and thermal state notifications, not a guessed mapping to degrees.
Feed observations from a control thread, not from every generation step.

### State table

| State | Example controls | Exit condition |
|---|---|---|
| Cool | Normal safe ceiling, tuned CPU thread count, measured draft depth `m` | Sustained high thermal or frame pressure |
| Guarded | Clamp prefill chunks and outstanding commands, reduce thread count and unprofitable draft depth | Sustained lower pressure and minimum dwell, or escalation |
| Hot | Small safe work quanta, least-cost qualified placement, generation/admission limits | Cooldown below lower threshold for a longer dwell |
| Critical | Stop or shed work safely per OS policy, drain active leases | OS reports recovery and restart correctly |

Pick `hot_threshold > cool_threshold` in a common normalized pressure metric; time-filter recovery more strongly than escalation.
For example only, enter guarded after three higher-pressure samples; exit after a 20 s minimum dwell and 10 s continuously below a lower threshold.
Choose sample spacing compatible with platform guidance; do not count stale readings as multiple samples.
React immediately to mandatory OS safety signals or a severe foreground condition without a performance dwell delay.
Never require an emergency path to make accelerator memory abruptly reusable.
Use a conservative supported policy when sensors are unavailable or stale; expose telemetry for that decision.

```text
observe(platform_status, thermal_pressure, frame_miss_rate)
if os_requires_shed: transition(CRITICAL)
elif high_pressure_sustained: step_down_at_safe_boundary()
elif dwell_elapsed and low_pressure_sustained and foreground_ok:
    step_up_one_level_at_safe_boundary()
else: retain_current_policy()
```

Rate-limit reconfiguration and tie it to committed prefill/page or decode boundaries.
Reduce prefill chunk size to bound contention; too-small chunks can raise submission power.
Adjust CPU thread count and affinity using throughput, bandwidth, completion latency and UI-core isolation.
Reduce speculative draft depth `m` when marginal accepted output no longer pays its energy and latency cost.
Reprice batch caps and draft depth jointly rather than assuming a smaller value is always more efficient.
Change NPU/GPU placement only at a compatible state checkpoint, with conversion and transfer/visibility costs included.
Keep a minimum placement dwell and prevalidate graph/profile compatibility before moving any live state.
If migration cannot preserve state exactly under the advertised contract, apply a changed placement only to new requests.

## Keep the compositor responsive

A 60 Hz display has about **16.7 ms** per frame and a 120 Hz display about **8.3 ms**.
Those are full-frame intervals, not inference budgets.
The foreground CPU, GPU and display compositor already consume some of that interval, including synchronization slack.
If a 120 Hz workload needs 5.5 ms for foreground and 1 ms for jitter, only about 1.8 ms remains as a testable interference budget.
Measure per-dispatch nonpreemptible time and in-flight depth, not just average occupancy or power.

- [ ] Trace real foreground transitions, gestures/scrolling, compositor presentation timestamps and input latency.
- [ ] Compare dropped, delayed and duplicate frames with a foreground-only baseline.
- [ ] Bound prefill/kernel dispatch quanta and command-buffer size; split heavy phases at legal checkpoints.
- [ ] Reserve headroom for compositor work; limit queued GPU commands during a burst.
- [ ] On supported OpenCL paths, try `CL_QUEUE_PRIORITY_LOW_KHR` from [`cl_khr_priority_hints`](https://github.com/KhronosGroup/OpenCL-Docs/blob/main/api/cl_khr_priority_hints.asciidoc) and verify effect under real contention.
- [ ] On Metal, measure command-buffer/tile contention; do not assume app priority preempts running compute.
- [ ] Keep CPU media workers, polling and telemetry off critical UI and submission paths.
- [ ] Treat watchdogs as reliability failures, not latency tuning knobs.

Priority hints can change which queued work wins; they do not guarantee a deadline or cancel a running long kernel.
llama.cpp `1f3ea67` fixes an iPhone Metal GPU watchdog timeout; it is not evidence that the underlying workload was thermally throttled.
Try budget-based chunking before changing affinity or increasing queue depth.
On devices without effective GPU priority, smaller nonpreemptible units plus fewer outstanding units can reduce foreground stalls.
Verify that UI improvement does not come solely from starving admitted user requests.

## Sustained Edge Release Gate

| Cell | Report | Reject if |
|---|---|---|
| Cold run and cooled burst | Init, client TTFT, active tok/s, energy by phase | An init or quality regression exceeds the product budget |
| Repeated turns to plateau | Plateau drops, whole-window J/tok, thermal trend, p99 TTFT/ITL | The controller misses latency/SLO or saves energy by dropping work |
| 60/120 Hz with active gestures | Frame miss delta, frame-time p99, input latency, max GPU quantum | Foreground SLO fails despite good inference averages |
| Sensor loss or critical signal | Safe mode, dwell transitions, cancel-to-reclaim | Unsafe continuing work, ping-pong or leaked state |
| Low battery, plugged, warm ambient | Per-mode figures and hardware/OS settings | A shipping configuration cannot meet its minimum target |

1. Define numeric product budgets before running: energy, sustained throughput, TTFT/ITL and missed-frame rate relative to baseline.
2. Run comparable foreground-only, fixed-policy inference and closed-loop inference cohorts.
3. Require output/position parity for placement changes under the stated numerical contract.
4. Confirm the optimized policy meets every applicable hard cap; then choose lowest J/tok among those policies.
5. Publish timelines, selected thresholds, actual dwell distribution, rejected policies and device/configuration coverage.

Accept no result based solely on a single cool burst, synthetic background UI, or best run from a throttled series.
If thermal or power accounting is unsupported, report the missing coverage explicitly rather than estimating a release pass.

### Example receipt fields

| Category | Record |
|---|---|
| Revision | Model and runtime hashes, driver/OS, compiler and placement profile |
| Device | Chip, memory, enclosure, power mode, battery or charger, ambient |
| Load | Prompt/output lengths, media sizes, inter-turn idle and real display interaction |
| Window | Burst, plateau criterion, observation duration and tail boundary |
| Controls | Policy transitions, pressure thresholds, dwell, inference and UI caps |
| Energy | Meter scope and uncertainty, integrated gross joules, useful tokens and optional idle subtraction |
| Latency | Burst and plateau TTFT, ITL and TPOT, frame misses and input delay |
| Failure | Unsupported signals, thermal stop, checksum/quality mismatches, and any watchdog |

### Interpret failures before changing the controller

If both fixed policies miss the same dispatch ceiling, fix the dispatch shape rather than adding another thermal state.
If the adaptive mode flaps while both fixed policies are stable, inspect sample timestamps, hysteresis and measured switching cost.
If after a downshift the device again accelerates into throttling, measure lead time and require sustained low pressure before promotion.
If the GPU is cool but the NPU or memory rail retains power, keep the full-system receipt and test alternate placements with the same workload.
If two policies are statistically indistinguishable, prefer the simpler stable policy rather than tuning to sensor noise.
Preserve separate receipts for different batteries, chargers or display modes rather than averaging configurations with different constraints.

Re-run the release matrix after changing the speculative verifier, graph capture, placement or power-state defaults.
Report UI and generation failures separately: a lost terminal event is not a completed turn even if the device counted tokens.
Keep decisions in the generation receipt with observed ceilings so a new OS governor can be qualified without guessing.
Treat these limits as product-specific; portable predictions need multiple device families and matched workloads.
