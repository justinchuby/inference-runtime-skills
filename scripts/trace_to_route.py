#!/usr/bin/env python3
"""Classify one profiled step and optionally pass measured evidence to route.py."""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import subprocess
import sys
import tempfile
from collections import defaultdict
from typing import Any, TypedDict

if __package__:
    from .route import VALID_VENDORS, route_skills
else:
    from route import VALID_VENDORS, route_skills


SCHEMA = """\
Compact JSON example (all times and interval endpoints in microseconds):
  {"wall_us": 100, "streams": {"main": [[0, 60]], "copy": [[40, 100]]},
   "counters": {"dram_bytes": 7500000, "dram_sustained_bytes_per_s": 100000000000,
                "math_utilization": 0.2},
   "hardware": {"vendor": "nvidia", "driver": "cuda", "arch": "sm100",
                "uma": false, "os": "linux"},
   "model": {"features": ["moe"]}}

Alternatively, streams is a list of {"id": "main", "intervals": [[0, 60]],
"clock_domain": "gpu0"} objects. Default domain is "device" for compact JSON.
Chrome JSON uses {"traceEvents": [...]} with ph="X" GPU execution events,
ts and dur in microseconds, and cat containing kernel, gpu_kernel, gpu_memcpy,
gpu_memset, memcpy, memset, cuda_gpu, hip_gpu or gpu. Do not tag host calls as
GPU execution. The stream may be in stream or args.stream; otherwise pid/tid
identify the track. Chrome timestamps share "trace" unless clock_domain
or args.clock_domain says otherwise. Declare domains if clocks are not synced.

Top-level wall_us and optional wall_start_us describe the primary domain.
Set primary_clock_domain to classify one of several independent clocks.
Optional clock_domains maps names to {"wall_us": ..., "wall_start_us": ...}.
Explicit compact windows start at 0 by default; Chrome windows without a
start begin at the first device event. Without wall_us, the event envelope
measures interior gaps only; it cannot measure first/last idle or DRAM rate.

Counters describe the same explicit step window and primary device. Export
physical DRAM bytes (not requested bytes), a measured sustained bandwidth
reference for this device/shape, and math utilization as a fraction in [0,1].
Optional pairs: working_set_bytes/budget_bytes for capacity and
init_us/sequential_read_us for cold start. Omit unavailable measurements.

Routing priority: capacity (>90% of budget), cold-start (init >2x sequential
read), launch (>10% time outside the GPU interval union), then bw (>65% of
sustained DRAM and <25% math) or compute (>=80% math and <65% DRAM). These are
triage thresholds, not hardware limits. Verify the cause of GPU gaps against
host, queue and synchronization events before changing a launch path.
"""

GPU_CATEGORIES = {
    "kernel", "gpu_kernel", "gpu_memcpy", "gpu_memset", "memcpy", "memset",
    "cuda_gpu", "hip_gpu", "gpu",
}

COUNTER_FIELDS = (
    "dram_bytes", "dram_sustained_bytes_per_s", "math_utilization",
    "working_set_bytes", "budget_bytes", "init_us", "sequential_read_us",
)

Span = tuple[float, float]
Streams = dict[tuple[str, ...], list[Span]]


class TraceError(ValueError):
    """A malformed or ambiguous trace input."""


class RoutePayload(TypedDict):
    vendor: str
    driver: str
    uma: bool
    arch: str
    os_name: str
    model_features: list[str]
    symptom: str


def object_at(value: object, path: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TraceError(f"{path} must be a JSON object.")
    return value


def array_at(value: object, path: str) -> list[Any]:
    if not isinstance(value, list):
        raise TraceError(f"{path} must be a JSON array.")
    return value


def text_at(value: object, path: str, *, empty: bool = False) -> str:
    if not isinstance(value, str) or (not empty and not value.strip()):
        raise TraceError(f"{path} must be a {'string' if empty else 'nonempty string'}.")
    return value.strip()


def number_at(value: object, path: str, *, minimum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        raise TraceError(f"{path} must be a finite JSON number.")
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite:
        raise TraceError(f"{path} must be a finite JSON number.")
    if minimum is not None and value < minimum:
        raise TraceError(f"{path} must be at least {minimum:g}.")
    return float(value)


def interval_union(spans: list[Span]) -> float:
    busy = 0.0
    end = -math.inf
    for start, stop in sorted(spans):
        busy += max(0.0, stop - max(start, end))
        end = max(end, stop)
    return busy


def trace_tracks(trace: dict[str, Any]) -> tuple[str, dict[str, Streams]]:
    tracks: dict[str, Streams] = defaultdict(lambda: defaultdict(list))
    if "traceEvents" in trace:
        if "streams" in trace:
            raise TraceError("Provide either traceEvents or streams, not both.")
        for i, raw in enumerate(array_at(trace["traceEvents"], "traceEvents")):
            path = f"traceEvents[{i}]"
            event = object_at(raw, path)
            if event.get("ph") != "X":
                continue
            category = text_at(event.get("cat", ""), f"{path}.cat", empty=True)
            if not GPU_CATEGORIES.intersection(part.strip().lower() for part in category.split(",")):
                continue
            args = object_at(event.get("args", {}), f"{path}.args")
            domain = text_at(event.get("clock_domain", args.get("clock_domain", "trace")),
                             f"{path}.clock_domain")
            start = number_at(event.get("ts"), f"{path}.ts")
            duration = number_at(event.get("dur"), f"{path}.dur", minimum=0)
            end = start + duration
            if not math.isfinite(end) or (duration and end == start):
                raise TraceError(f"{path} duration loses precision or overflows; rebase timestamps.")
            if duration:
                stream = event.get("stream", args.get("stream"))
                pid = str(event.get("pid", ""))
                key = (pid, "stream", str(stream)) if stream is not None else (
                    pid, "thread", str(event.get("tid", "")))
                tracks[domain][key].append((start, end))
        return "chrome", tracks

    raw_streams = trace.get("streams")
    if isinstance(raw_streams, dict):
        streams = [{"id": key, "intervals": spans} for key, spans in raw_streams.items()]
    else:
        streams = array_at(raw_streams, "streams")
    for i, raw in enumerate(streams):
        path = f"streams[{i}]"
        stream = object_at(raw, path)
        name = text_at(stream.get("id"), f"{path}.id")
        domain = text_at(stream.get("clock_domain", "device"), f"{path}.clock_domain")
        group = tracks[domain][(name,)]
        for j, raw_span in enumerate(array_at(stream.get("intervals"), f"{path}.intervals")):
            span_path = f"{path}.intervals[{j}]"
            span = array_at(raw_span, span_path)
            if len(span) != 2:
                raise TraceError(f"{span_path} must contain exactly [start_us, end_us].")
            start, end = (number_at(value, f"{span_path}[{k}]") for k, value in enumerate(span))
            if end < start:
                raise TraceError(f"{span_path} ends before it starts; check time units and ordering.")
            if end > start:
                group.append((start, end))
    return "compact", tracks


def summarize_clock(name: str, streams: Streams, window: dict[str, Any], source: str) -> dict[str, Any]:
    spans = [span for stream in streams.values() for span in stream]
    first = min((span[0] for span in spans), default=0.0)
    last = max((span[1] for span in spans), default=0.0)
    start = first if source == "chrome" else 0.0
    explicit = "wall_us" in window
    path = f"clock {name!r}"
    if explicit:
        start = number_at(window.get("wall_start_us", start), f"{path}.wall_start_us")
        wall = number_at(window["wall_us"], f"{path}.wall_us", minimum=0)
        stop = start + wall
        if wall <= 0 or stop <= start or not math.isfinite(stop):
            raise TraceError(f"{path} needs a positive representable wall_us; rebase timestamps if needed.")
        # Tolerate one rounding step in timestamps exported as start plus duration.
        if spans and (first < start or last > math.nextafter(stop, math.inf)):
            raise TraceError(f"{path} has GPU intervals outside its wall window; crop the trace or fix the window.")
    elif "wall_start_us" in window:
        raise TraceError(f"{path}.wall_start_us requires wall_us.")
    else:
        wall = last - first
        start = first
        if not math.isfinite(wall):
            raise TraceError(f"{path} timestamp envelope overflows; rebase timestamps.")
    busy = interval_union(spans)
    stream_sum = sum(interval_union(stream) for stream in streams.values())
    raw_sum = sum(end - begin for begin, end in spans)
    if not all(map(math.isfinite, (busy, stream_sum, raw_sum))):
        raise TraceError(f"{path} durations overflow; check units and crop the trace.")
    return {
        "wall_us": wall if wall else None,
        "wall_start_us": start if wall else None,
        "wall_source": "explicit" if explicit else "event_envelope" if spans else "unmeasured",
        "busy_us": busy,
        "raw_duration_sum_us": raw_sum,
        "busy_fraction": min(busy, wall) / wall if spans and wall else None,
        "gap_fraction": max(0.0, wall - busy) / wall if spans and wall else None,
        "overlapped_streams": stream_sum > busy and not math.isclose(stream_sum, busy, rel_tol=1e-12),
        "naive_sum_exceeds_wall": raw_sum > wall and not math.isclose(raw_sum, wall, rel_tol=1e-12),
    }


def measurement_commands(vendor: str, driver: str) -> list[str]:
    if vendor == "nvidia" or driver == "cuda":
        return [
            "nsys profile --trace=cuda,nvtx,osrt --cuda-graph-trace=node -o step ./run_bench",
            "ncu --query-metrics",
            "ncu --section SpeedOfLight_RooflineChart --metrics dram__bytes.sum ./one_layer_fixture",
        ]
    if vendor == "amd" or driver in ("hip", "rocm"):
        return [
            "rocprofv3 --hip-trace --kernel-trace --output-format json -- ./run_bench",
            "rocprofv3 --list-avail",
            "rocprofv3 --pmc DRAM_COUNTER MATH_COUNTER -- ./one_layer_fixture",
        ]
    if vendor == "intel":
        return ["vtune -collect gpu-hotspots -r gpu-step -- ./one_layer_fixture"]
    return [
        "nsys profile --trace=cuda,nvtx,osrt -o step ./run_bench  # NVIDIA CUDA",
        "ncu --section SpeedOfLight_RooflineChart --metrics dram__bytes.sum ./one_layer_fixture  # NVIDIA CUDA",
        "rocprofv3 --list-avail  # AMD ROCm: identify device-specific DRAM and math counters",
    ]


def analyze(raw: object, *, invoke_router: bool = False) -> dict[str, Any]:
    trace = object_at(raw, "trace")
    source, tracks = trace_tracks(trace)
    windows = {name: object_at(window, f"clock_domains[{name!r}]") for name, window in
               object_at(trace.get("clock_domains", {}), "clock_domains").items()}
    domains = tracks.keys() | windows.keys()
    primary = None
    if "primary_clock_domain" in trace:
        primary = text_at(trace["primary_clock_domain"], "primary_clock_domain")
    elif len(domains) == 1:
        primary = next(iter(domains))
    elif not domains:
        primary = "trace" if source == "chrome" else "device"
    if "wall_us" in trace or "wall_start_us" in trace:
        if primary is None:
            raise TraceError("Multiple clocks: set primary_clock_domain before supplying a top-level wall window.")
        if primary in windows:
            raise TraceError(f"Specify the wall window for {primary!r} once, not also under clock_domains.")
        windows[primary] = {k: trace[k] for k in ("wall_us", "wall_start_us") if k in trace}
        domains.add(primary)
    if not domains and primary is not None:
        domains.add(primary)
    if primary is not None and primary not in domains:
        raise TraceError(f"primary_clock_domain {primary!r} is absent; choose from {', '.join(sorted(domains))}.")
    stats = {name: summarize_clock(name, tracks.get(name, {}), windows.get(name, {}), source)
             for name in sorted(domains)}
    timing = stats.get(primary, {}) if primary is not None else {}

    hardware = object_at(trace.get("hardware", {}), "hardware")
    vendor = text_at(hardware.get("vendor", "auto"), "hardware.vendor").lower()
    if vendor not in VALID_VENDORS:
        raise TraceError(f"Unknown hardware.vendor {vendor!r}; use one of {', '.join(VALID_VENDORS)}.")
    driver = text_at(hardware.get("driver", "auto"), "hardware.driver").lower()
    arch = text_at(hardware.get("arch", ""), "hardware.arch", empty=True)
    os_name = text_at(hardware.get("os", "unknown"), "hardware.os")
    uma = hardware.get("uma", False)
    if not isinstance(uma, bool):
        raise TraceError("hardware.uma must be true or false.")
    model = object_at(trace.get("model", {}), "model")
    features = [text_at(f, f"model.features[{i}]") for i, f in
                enumerate(array_at(model.get("features", []), "model.features"))]

    counter_input = object_at(trace.get("counters", {}), "counters")
    counters = {field: number_at(counter_input[field], f"counters.{field}", minimum=0)
                for field in COUNTER_FIELDS if field in counter_input}
    for field in ("dram_sustained_bytes_per_s", "budget_bytes", "sequential_read_us"):
        if field in counters and counters[field] <= 0:
            raise TraceError(f"counters.{field} must be greater than zero; omit unmeasured counters.")
    if counters.get("math_utilization", 0) > 1:
        raise TraceError("counters.math_utilization must be a fraction in [0,1], not a percentage.")

    missing = [field for field in COUNTER_FIELDS[:3] if field not in counters]
    if timing.get("wall_source") != "explicit":
        missing.append("explicit_wall_us_for_primary_clock")
    counter_status = "unverified" if missing else "measured"
    working_set = counters.get("working_set_bytes")
    budget = counters.get("budget_bytes")
    capacity = None if working_set is None or budget is None else working_set / budget
    init = counters.get("init_us")
    read = counters.get("sequential_read_us")
    startup = None if init is None or read is None else init / read
    gap = timing.get("gap_fraction")
    math_util = counters.get("math_utilization")
    dram_util = None
    if not missing:
        dram_util = counters["dram_bytes"] / counters["dram_sustained_bytes_per_s"] * (1e6 / timing["wall_us"])
    if any(v is not None and not math.isfinite(v) for v in (capacity, startup, dram_util)):
        raise TraceError("A counter ratio overflowed; verify counter values and units.")

    # Order diagnoses that can make downstream tuning irrelevant before resource utilization.
    signals = []
    if capacity is not None and capacity > 0.90:
        signals.append("capacity")
    if startup is not None and startup > 2.0:
        signals.append("cold-start")
    if gap is not None and gap > 0.10:
        signals.append("launch")
    if dram_util is not None and math_util is not None:
        if dram_util > 0.65 and math_util < 0.25:
            signals.append("bw")
        elif math_util >= 0.80 and dram_util < 0.65:
            signals.append("compute")
    symptom = signals[0] if signals else None
    payload: RoutePayload | None = None
    if symptom is not None:
        payload = RoutePayload(vendor=vendor, driver=driver, uma=uma, arch=arch, os_name=os_name,
                               model_features=features, symptom=symptom)
    return {
        "source": source,
        "clock_domains": stats,
        "primary_clock_domain": primary,
        "counter_status": counter_status,
        "missing_counters": missing,
        "measurement_commands": measurement_commands(vendor, driver) if missing else [],
        "measurement_note": (
            "Profile a matched isolated one-layer fixture for hardware counters, not a live UMA model. "
            "Use the affected math pipe and elapsed-window utilization; replace AMD metric placeholders "
            "with device counters from --list-avail. For other drivers use the vendor profiler to export "
            "physical DRAM bytes and math utilization, plus a matched sustained DRAM calibration."
            if missing else None
        ),
        "evidence": {"gap_fraction": gap, "dram_utilization": dram_util, "math_utilization": math_util,
                     "working_set_fraction": capacity, "init_to_sequential_read_ratio": startup},
        "symptom": symptom,
        "measured_signals": signals,
        "classification_status": "measured" if signals else "unmeasured" if missing or gap is None else "inconclusive",
        "route_payload": payload,
        "router_status": ("invoked" if payload else "skipped-no-measured-symptom") if invoke_router else "not-requested",
        "route": route_skills(**payload) if invoke_router and payload else None,
    }


class Parser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        self.exit(2, f"[FAIL:arguments] {message} Run {self.prog} --help for the trace schema.\n")


def run_self_test() -> int:
    def expect(condition: bool, message: str) -> None:
        if not condition:
            raise TraceError(message)

    dense = {"wall_us": 100, "streams": {"a": [[0, 75]], "b": [[30, 100], [35, 40]]}}
    parsed = analyze(dense, invoke_router=True)
    metrics = parsed["clock_domains"]["device"]
    expect(metrics["busy_us"] == 100 and metrics["raw_duration_sum_us"] == 150
           and metrics["overlapped_streams"] and metrics["naive_sum_exceeds_wall"], "Overlapping streams must be unioned.")
    expect(parsed["counter_status"] == "unverified" and parsed["symptom"] is None
           and parsed["route"] is None and bool(parsed["measurement_commands"]),
           "Missing counters must never trigger route.py's bandwidth default.")
    same = analyze({"wall_us": 100, "streams": {"a": [[0, 100], [25, 50]]}})["clock_domains"]["device"]
    expect(not same["overlapped_streams"] and same["naive_sum_exceeds_wall"], "Duplicate track time is not cross-stream overlap.")
    for active, expected in ((90, None), (89, "launch")):
        result = analyze({"wall_us": 100, "streams": {"a": [[0, active]]}})
        expect(result["symptom"] == expected, "Launch gap threshold is strictly greater than 10%.")
    chrome = {"primary_clock_domain": "gpu0", "wall_us": 100, "wall_start_us": 0, "traceEvents": [
        {"ph": "X", "cat": "kernel", "pid": 7, "tid": 3, "ts": 0, "dur": 40, "clock_domain": "gpu0"},
        {"ph": "X", "cat": "kernel", "pid": 7, "tid": 4, "ts": 30, "dur": 50, "args": {"clock_domain": "gpu0", "stream": 2}},
        {"ph": "X", "cat": "gpu", "ts": 0, "dur": 100, "clock_domain": "gpu1"},
        {"ph": "X", "cat": "cuda_runtime", "ts": 0, "dur": 100, "args": {"stream": 2}},
    ], "hardware": {"vendor": "nvidia", "arch": "sm100", "driver": "cuda", "os": "linux"},
        "model": {"features": ["moe"]}}
    result = analyze(chrome)
    expect(result["evidence"]["gap_fraction"] == 0.2 and result["clock_domains"]["gpu0"]["busy_us"] == 80
           and len(result["clock_domains"]) == 2, "Filter out host calls and never union distinct clocks.")
    ambiguous = analyze({"traceEvents": chrome["traceEvents"]}, invoke_router=True)
    expect(ambiguous["primary_clock_domain"] is None and ambiguous["route"] is None,
           "A trace with unrelated clocks must not guess which clock to route on.")
    partial = analyze({**dense, "counters": {"math_utilization": 0.1, "dram_sustained_bytes_per_s": 1e11}})
    expect(partial["symptom"] is None and partial["missing_counters"] == ["dram_bytes"],
           "Low math without a measured DRAM numerator is not bandwidth evidence.")
    for util, dram, expected in ((0.2, 7500000, "bw"), (0.9, 2500000, "compute"), (0.9, 7500000, None)):
        result = analyze({**dense, "counters": {"math_utilization": util, "dram_bytes": dram,
                          "dram_sustained_bytes_per_s": 1e11}})
        expect(result["symptom"] == expected and result["counter_status"] == "measured", "Measured math/DRAM routing mismatch.")
    for counters, expected in (({"working_set_bytes": 91, "budget_bytes": 100}, "capacity"),
                               ({"init_us": 201, "sequential_read_us": 100}, "cold-start")):
        result = analyze({**dense, "counters": counters})
        expect(result["symptom"] == expected and result["counter_status"] == "unverified",
               "Independent measured evidence must not imply that hardware counters were measured.")
    for invalid in (
        {**dense, "wall_us": 99},
        {**dense, "counters": {"math_utilization": True}},
        {**dense, "counters": {"dram_sustained_bytes_per_s": 0}},
        {**chrome, "primary_clock_domain": "other", "wall_us": 0},
    ):
        try:
            analyze(invalid)
        except TraceError:
            continue
        raise TraceError(f"Invalid trace accepted: {invalid!r}")

    with tempfile.TemporaryDirectory() as tmp:
        trace_file = pathlib.Path(tmp) / "step.json"
        trace_file.write_text(json.dumps(chrome), encoding="utf-8")
        proc = subprocess.run([sys.executable, __file__, "--trace", str(trace_file), "--json", "--invoke-router"],
                              capture_output=True, text=True, check=False)
        expect(proc.returncode == 0, f"Adapter subprocess failed: {proc.stderr}")
        report = json.loads(proc.stdout)
        expect(report["route_payload"] == {
            "symptom": "launch", "vendor": "nvidia", "driver": "cuda", "arch": "sm100",
            "uma": False, "os_name": "linux", "model_features": ["moe"],
        }, "Adapter did not emit the established route.py payload.")
        direct = subprocess.run(
            [sys.executable, str(pathlib.Path(__file__).with_name("route.py")), "--json",
             "--vendor", "nvidia", "--driver", "cuda", "--arch", "sm100", "--os", "linux",
             "--model-features", "moe", "--symptom", "launch"], capture_output=True, text=True, check=False)
        expect(direct.returncode == 0, f"Router subprocess failed: {direct.stderr}")
        expect(report["route"] == json.loads(direct.stdout), "Adapter route differs from the direct CLI.")
    print("OK: trace_to_route.py --self-test passed.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = Parser(description=__doc__, epilog=SCHEMA, formatter_class=argparse.RawDescriptionHelpFormatter)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--trace", type=pathlib.Path, help="Read a Chrome Trace Event or compact step-profile JSON file.")
    inputs.add_argument("--self-test", action="store_true", help="Run interval, classification and router integration checks.")
    parser.add_argument("--json", action="store_true", help="Emit the full analysis report as JSON.")
    parser.add_argument("--invoke-router", action="store_true", help="Call route.py only if at least one symptom is measured.")
    args = parser.parse_args(argv)
    if args.self_test:
        try:
            return run_self_test()
        except (TraceError, OSError, json.JSONDecodeError) as exc:
            print(f"[FAIL:self-test] {exc} Check the trace adapter and sibling route.py checkout.", file=sys.stderr)
            return 1
    try:
        report = analyze(json.loads(args.trace.read_text(encoding="utf-8-sig")), invoke_router=args.invoke_router)
    except (OSError, UnicodeError, json.JSONDecodeError, TraceError) as exc:
        print(f"[FAIL:trace] {args.trace}: {exc} See --help for the trace schema.", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        print(f"Symptom: {report['symptom'] or report['classification_status']}; counters: {report['counter_status']}.")
        for name, stats in report["clock_domains"].items():
            flags = []
            if stats["overlapped_streams"]:
                flags.append("overlapping streams")
            if stats["naive_sum_exceeds_wall"]:
                flags.append("naive duration sum exceeds wall")
            warning = f" ({'; '.join(flags)})" if flags else ""
            print(f"  {name}: {stats['busy_us']:g} us busy / {stats['wall_us']} us wall{warning}")
        if report["missing_counters"]:
            print("Missing evidence: " + ", ".join(report["missing_counters"]))
            print(report["measurement_note"])
            for command in report["measurement_commands"]:
                print(f"  {command}")
        if report["route"] is not None:
            for key in ("common_skills", "platform_skills", "guardrails"):
                for item in report["route"][key]:
                    print(f"  {item}")
        elif args.invoke_router:
            print("Router not invoked: collect evidence for a supported symptom; no defaults were used.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
