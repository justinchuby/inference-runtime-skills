#!/usr/bin/env python3
"""Model media placement, embedding staging and stream admission (Python 3.10+)."""

import argparse
import json
import math
import sys
import unittest


MIB = 1 << 20
HOST_IO_CAP_MIB = 64
DEVICE_NAMES = ("gpu", "ane", "amx")


def bounded_number(value, name, minimum=0.0, maximum=1e15):
    try:
        number = float(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number; got {value!r}.") from exc
    if not math.isfinite(number) or not minimum <= number <= maximum:
        raise ValueError(f"{name} must be finite and in [{minimum:g}, {maximum:g}]; got {value!r}.")
    return number


def real_arg(name, minimum=0.0, maximum=1e15):
    def parse(value):
        try:
            return bounded_number(value, name, minimum, maximum)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(str(exc)) from exc

    return parse


def int_arg(name, minimum=0, maximum=10**12):
    def parse(value):
        try:
            number = int(value)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"{name} must be an integer; got {value!r}.") from exc
        if not minimum <= number <= maximum:
            raise argparse.ArgumentTypeError(
                f"{name} must be in [{minimum}, {maximum}]; got {number}."
            )
        return number

    return parse


def device_arg(value):
    parts = value.split(",")
    if len(parts) != 4 or parts[0] not in DEVICE_NAMES:
        raise argparse.ArgumentTypeError(
            "use NAME,TFLOPS,GBPS,OVERHEAD_MS; NAME must be gpu, ane or amx."
        )
    name, compute, bandwidth, overhead = parts
    try:
        return (
            name,
            bounded_number(compute, f"{name} sustained TFLOP/s", 1e-9),
            bounded_number(bandwidth, f"{name} sustained GB/s", 1e-9),
            bounded_number(overhead, f"{name} overhead in ms"),
        )
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def encoder_plan(args):
    if len({device[0] for device in args.device}) != len(args.device):
        raise ValueError("Supply each --device only once, using its measured shape-specific rate.")
    intensity = args.gflop / args.traffic_gb
    candidates = []
    for name, tflops, gbps, overhead_ms in args.device:
        compute_ms = args.gflop / tflops
        memory_ms = 1000 * args.traffic_gb / gbps
        candidates.append(
            {
                "device": name,
                "ridge_flop_per_byte": 1000 * tflops / gbps,
                "bound": "compute" if compute_ms >= memory_ms else "bandwidth",
                "compute_ms": compute_ms,
                "memory_ms": memory_ms,
                "placement_overhead_ms": overhead_ms,
                "estimated_ms": max(compute_ms, memory_ms) + overhead_ms,
            }
        )
    candidates.sort(key=lambda candidate: (candidate["estimated_ms"], candidate["device"]))
    result = {
        "kind": args.kind,
        "rows": args.rows,
        "arithmetic_intensity_flop_per_byte": intensity,
        "fastest_estimated_device": candidates[0]["device"],
        "placements": candidates,
        "placement_note": "Only supplied, qualified devices are compared; include copy and fence costs.",
    }

    traffic = (args.fixed_ms, args.visual_linear_ms, args.visual_attention_ms)
    if args.prune_percent > 0 or any(traffic) or args.prune_cost_ms:
        if args.kind != "vision":
            raise ValueError("DART models visual-token pruning; use --kind vision or omit DART inputs.")
        if args.visual_linear_ms + args.visual_attention_ms <= 0:
            raise ValueError(
                "For a DART estimate supply measured --visual-linear-ms or --visual-attention-ms."
            )
        removed = math.floor(args.rows * args.prune_percent / 100)
        retained = args.rows - removed
        keep = retained / args.rows
        baseline_ms = sum(traffic)
        candidate_ms = (
            args.fixed_ms
            + keep * args.visual_linear_ms
            + keep**2 * args.visual_attention_ms
            + (args.prune_cost_ms if removed else 0)
        )
        if candidate_ms == 0:
            raise ValueError("Pruned latency underflowed; supply measured stage times in milliseconds.")
        result["dart_prefill"] = {
            "removed_rows": removed,
            "retained_rows": retained,
            "actual_pruned_fraction": 1 - keep,
            "baseline_ms": baseline_ms,
            "estimated_pruned_ms": candidate_ms,
            "estimated_speedup": baseline_ms / candidate_ms,
            "qualification": "Keep original t/h/w coordinates and measure task fidelity; encoder time is unchanged.",
        }
    return result


def ceil_div(n, d):
    return (n + d - 1) // d


def chunk_plan(total, max_chunk, gpu_us, io_us, io_startup_us):
    """Return a bounded preview and a worst-case startup/throughput check."""
    first = min(256, total, max_chunk)
    chunks = [first]
    remaining = total - first
    while remaining and len(chunks) < 12:
        previous = chunks[-1]
        hidden = math.floor(max(0, previous * gpu_us - io_startup_us) / io_us)
        desired = min(max_chunk, previous * 11 // 5, remaining)
        # If no whole token fits, issue the next chunk without promising overlap.
        following = min(desired, hidden) if hidden else desired
        chunks.append(following)
        remaining -= following
    not_hidden = [
        index + 2
        for index, (current, following) in enumerate(zip(chunks, chunks[1:]))
        if io_startup_us + following * io_us > current * gpu_us
    ]
    return {
        "chunk_preview_tokens": chunks,
        "tokens_not_in_preview": remaining,
        "chunks_not_hidden_in_preview": not_hidden,
        "cap_tokens": max_chunk,
    }


def ple_plan(args):
    if not args.hits <= args.unique_rows <= args.requested_rows:
        raise ValueError("Require --hits <= --unique-rows <= --requested-rows for the same step.")
    if args.table_mib * MIB < args.unique_rows * args.row_bytes:
        raise ValueError("Unique rows exceed --table-mib; check table size and --row-bytes.")
    aligned = args.alignment_bytes
    if aligned & (aligned - 1):
        raise ValueError("--alignment-bytes must be a power of two matching the direct-I/O backend.")
    slots = math.floor(args.slot_mib * MIB) // args.row_bytes
    if args.hits > slots:
        raise ValueError("Reported --hits exceed slot capacity; check --slot-mib and --row-bytes.")

    ram = args.table_mib <= args.ram_budget_mib
    if ram:
        policy = "resident host RAM"
        # RAM staging does not require file-block padding.
        staged_row = args.row_bytes
    else:
        policies = {
            "macos": "bounded pread with F_NOCACHE",
            "linux": "aligned io_uring with O_DIRECT",
            "windows": "aligned overlapped unbuffered reads",
        }
        policy = policies[args.os]
        # A row may begin anywhere within an aligned block.
        staged_row = ceil_div(args.row_bytes + aligned - 1, aligned) * aligned
    staging_bytes = math.floor(args.host_io_mib * MIB)
    inflight_rows = min(args.queue_depth, staging_bytes // staged_row)
    if inflight_rows == 0:
        raise ValueError("One staged row does not fit --host-io-mib; shrink the row or use bounded sub-row reads.")
    max_chunk = min(args.max_chunk, staging_bytes // (staged_row * args.rows_per_token))
    if max_chunk == 0:
        raise ValueError("One token's staged rows exceed the host cap; reduce --rows-per-token or stage in phases.")

    return {
        "tier": "ram" if ram else "ssd",
        "read_policy": policy,
        "logical_requested_bytes": args.requested_rows * args.row_bytes,
        "logical_unique_bytes": args.unique_rows * args.row_bytes,
        "logical_miss_bytes": (args.unique_rows - args.hits) * args.row_bytes,
        "clock": {
            "row_slots_before_metadata": slots,
            "policy": "second chance; skip pinned generations; backpressure if all slots are pinned"
            if slots else "no whole row fits; use an explicitly bounded uncached staging path",
        },
        "staging": {
            "host_cap_bytes": staging_bytes,
            "guarded_bytes_per_row": staged_row,
            "max_inflight_rows": inflight_rows,
        },
        "ramp": chunk_plan(args.tokens, max_chunk, args.gpu_us, args.io_us, args.io_startup_us),
        "note": "Probe file/device alignment and short reads; reserve metadata and concurrent DMA separately.",
    }


def omni_plan(args):
    if args.encoder_pinned and not args.encoder_resident:
        raise ValueError("--encoder-pinned requires --encoder-resident; check in-flight ownership.")
    if args.pinned_expert_mib > args.expert_mib:
        raise ValueError("--pinned-expert-mib cannot exceed --expert-mib.")
    # MiB arguments are fractions; use integer bytes for all budget decisions.
    budget = math.floor(args.vram_mib * MIB)
    fixed = sum(math.ceil(x * MIB) for x in (args.base_mib, args.reserve_mib, args.ple_slots_mib))
    encoder = math.ceil(args.encoder_mib * MIB)
    experts = math.ceil(args.expert_mib * MIB)
    pinned = math.ceil(args.pinned_expert_mib * MIB)
    flexible = budget - fixed
    if flexible < 0:
        raise ValueError("Base + reserve + PLE slots exceed VRAM; reduce resident bytes or raise --vram-mib.")
    if experts + (encoder if args.encoder_resident else 0) > flexible:
        raise ValueError("Current expert and resident encoder leases exceed the flexible VRAM budget.")
    reclaim = max(0, experts + encoder - flexible)
    admissible = encoder <= flexible and reclaim <= experts - pinned
    lease_state = "not_resident"
    if args.encoder_resident:
        lease_state = "keep_until_fence" if args.encoder_pinned else (
            "eligible_for_idle_eviction" if args.idle_seconds >= args.idle_timeout_seconds
            else "keep_warm"
        )
    deadlines = {
        "vit_or_audio_encoder": args.encoder_budget_ms,
        "llm_decode": args.decode_budget_ms,
        "talker_codebooks": args.talker_budget_ms,
    }
    dependencies = {
        "vit_or_audio_encoder": "preprocess/import fence",
        "llm_decode": "model and PLE ready; feature fence when media is required",
        "talker_codebooks": "accepted language conditioning event",
    }
    order = sorted(deadlines, key=lambda stage: (deadlines[stage], stage))
    classes = {deadline: priority for priority, deadline in enumerate(sorted(set(deadlines.values())))}
    if args.encoder_resident:
        admission = "already resident; reuse with generation and last-use tracking"
    elif not admissible:
        admission = "defer; complete pinned work or reduce residency"
    elif reclaim:
        admission = "reserve after eligible expert fences retire"
    else:
        admission = "reserve from available capacity"
    return {
        "encoder_lease_state": lease_state,
        "can_admit_encoder": admissible,
        "flexible_bytes": flexible,
        "encoder_bytes": encoder,
        "expert_reclaim_required_bytes": reclaim,
        "expert_reclaimable_bytes_after_fences": experts - pinned,
        "current_expert_capacity_bytes": flexible - (encoder if args.encoder_resident else 0),
        "expert_capacity_after_idle_eviction_bytes": (
            flexible if not args.encoder_pinned else flexible - encoder
        ),
        "admission": admission,
        "streams_when_ready": [
            {"stage": stage, "budget_ms": deadlines[stage],
             "relative_priority": min(classes[deadlines[stage]], args.priority_levels - 1),
             "wait_for": dependencies[stage]}
            for stage in order
        ],
        "note": "Priority 0 is highest in this plan; map to supported device priorities. Running work is not preempted.",
    }


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="run deterministic offline checks")
    sub = parser.add_subparsers(dest="command")
    positive = real_arg("rate or duration", 1e-9)
    nonnegative = real_arg("size or duration")
    count = int_arg("count", 1)

    encoder = sub.add_parser("encoder-place", help="compare measured GPU, ANE and AMX rates")
    encoder.set_defaults(plan=encoder_plan)
    encoder.add_argument("--kind", choices=("vision", "audio"), required=True)
    encoder.add_argument("--rows", type=count, required=True, help="patch or frame rows (before pruning)")
    encoder.add_argument("--gflop", type=positive, required=True, help="encoder operations in billions")
    encoder.add_argument("--traffic-gb", type=positive, required=True, help="GB of traffic at the limiting tier")
    encoder.add_argument("--device", type=device_arg, action="append", required=True,
                         metavar="NAME,TFLOPS,GBPS,OVERHEAD_MS",
                         help="repeat for each compatible gpu, ane or amx; overhead includes transfer and fences")
    encoder.add_argument("--prune-percent", type=real_arg("prune percentage", 0, 99.999999), default=0.0)
    encoder.add_argument("--fixed-ms", type=nonnegative, default=0.0, help="prefill time unaffected by pruning")
    encoder.add_argument("--visual-linear-ms", type=nonnegative, default=0.0,
                         help="prefill cost that scales linearly with retained visual rows")
    encoder.add_argument("--visual-attention-ms", type=nonnegative, default=0.0,
                         help="prefill cost that scales quadratically with visual rows")
    encoder.add_argument("--prune-cost-ms", type=nonnegative, default=0.0, help="cost of selecting/gathering rows")

    ple = sub.add_parser("ple-tier", help="plan RAM/SSD reads, CLOCK slots and prompt chunks")
    ple.set_defaults(plan=ple_plan)
    ple.add_argument("--os", choices=("linux", "macos", "windows"), required=True)
    ple.add_argument("--table-mib", type=positive, required=True)
    ple.add_argument("--ram-budget-mib", type=nonnegative, required=True, help="RAM budget available to this table")
    ple.add_argument("--slot-mib", type=nonnegative, required=True, help="GPU row-cache budget before metadata")
    ple.add_argument("--row-bytes", type=count, required=True)
    ple.add_argument("--requested-rows", type=count, required=True)
    ple.add_argument("--unique-rows", type=count, required=True)
    ple.add_argument("--hits", type=int_arg("known cache hits"), default=0)
    ple.add_argument("--alignment-bytes", type=count, default=4096)
    ple.add_argument("--host-io-mib", type=real_arg("host staging MiB", 1e-9, HOST_IO_CAP_MIB),
                     default=HOST_IO_CAP_MIB, help="hard host I/O staging cap, at most 64 MiB")
    ple.add_argument("--queue-depth", type=count, default=64)
    ple.add_argument("--tokens", type=count, required=True, help="total prompt tokens to plan")
    ple.add_argument("--max-chunk", type=count, required=True, help="largest supported token chunk")
    ple.add_argument("--rows-per-token", type=count, default=1, help="guarded worst-case staged rows per token")
    ple.add_argument("--gpu-us", type=positive, required=True, help="GPU prefill microseconds per token")
    ple.add_argument("--io-us", type=positive, required=True, help="lookup I/O microseconds per token")
    ple.add_argument("--io-startup-us", type=nonnegative, default=0.0, help="fixed I/O cost per chunk")

    omni = sub.add_parser("omni-stream", help="plan stage priorities and fence-safe VRAM leases")
    omni.set_defaults(plan=omni_plan)
    for option in ("vram", "base", "encoder"):
        omni.add_argument(f"--{option}-mib", type=positive, required=True)
    for option in ("reserve", "ple-slots", "expert", "pinned-expert"):
        omni.add_argument(f"--{option}-mib", type=nonnegative, default=0.0)
    omni.add_argument("--encoder-resident", action="store_true")
    omni.add_argument("--encoder-pinned", action="store_true", help="resident encoder still has in-flight readers")
    omni.add_argument("--idle-seconds", type=nonnegative, default=0.0)
    omni.add_argument("--idle-timeout-seconds", type=positive, default=120.0)
    for stage in ("encoder", "decode", "talker"):
        omni.add_argument(f"--{stage}-budget-ms", type=positive, required=True)
    omni.add_argument("--priority-levels", type=int_arg("available priority levels", 1, 128), default=2)
    return parser


class AdvisorTests(unittest.TestCase):
    def plan(self, *arguments):
        args = make_parser().parse_args(arguments)
        return args.plan(args)

    def test_placement_and_pruning(self):
        plan = self.plan(
            "encoder-place", "--kind", "vision", "--rows", "100", "--gflop", "120",
            "--traffic-gb", "0.12", "--device", "gpu,30,800,0.2",
            "--device", "ane,40,400,2", "--device", "amx,20,100,0",
            "--prune-percent", "50", "--fixed-ms", "4", "--visual-linear-ms", "4",
            "--visual-attention-ms", "8", "--prune-cost-ms", "1",
        )
        self.assertEqual(plan["fastest_estimated_device"], "gpu")
        self.assertAlmostEqual(plan["arithmetic_intensity_flop_per_byte"], 1000)
        self.assertEqual(plan["dart_prefill"]["retained_rows"], 50)
        self.assertAlmostEqual(plan["dart_prefill"]["estimated_speedup"], 16 / 9)

    def test_storage_and_chunk_ramp(self):
        common = ("--table-mib", "512", "--slot-mib", "1", "--row-bytes", "4096",
                  "--requested-rows", "64", "--unique-rows", "16", "--hits", "4",
                  "--tokens", "2500", "--max-chunk", "1500", "--gpu-us", "125", "--io-us", "55")
        ssd = self.plan("ple-tier", "--os", "macos", "--ram-budget-mib", "32", *common)
        self.assertEqual(ssd["read_policy"], "bounded pread with F_NOCACHE")
        self.assertEqual(ssd["logical_miss_bytes"], 12 * 4096)
        self.assertEqual(ssd["ramp"]["chunk_preview_tokens"], [256, 563, 1238, 443])
        self.assertFalse(ssd["ramp"]["chunks_not_hidden_in_preview"])
        ram = self.plan("ple-tier", "--os", "linux", "--ram-budget-mib", "512", *common)
        self.assertEqual(ram["tier"], "ram")
        self.assertEqual(ram["staging"]["guarded_bytes_per_row"], 4096)

    def test_storage_startup_exceeds_overlap(self):
        self.assertEqual(chunk_plan(300, 512, 1, 1, 1000)["chunks_not_hidden_in_preview"], [2])

    def test_direct_io_cap_limits_queue_and_chunk(self):
        args = (
            "ple-tier", "--os", "linux", "--ram-budget-mib", "32", "--table-mib", "512",
            "--slot-mib", "1", "--row-bytes", "4096", "--requested-rows", "32",
            "--unique-rows", "8", "--tokens", "600", "--max-chunk", "512",
            "--gpu-us", "125", "--io-us", "55",
        )
        plan = self.plan(*args, "--host-io-mib", "0.125")
        self.assertIn("O_DIRECT", plan["read_policy"])
        self.assertEqual(plan["staging"]["max_inflight_rows"], 16)
        self.assertEqual(plan["ramp"]["chunk_preview_tokens"], [16] * 12)
        with self.assertRaisesRegex(ValueError, "One staged row does not fit"):
            self.plan(*args, "--host-io-mib", "0.001")

    def test_lease_pinned_and_priority(self):
        flags = ("--vram-mib", "8192", "--base-mib", "5000", "--reserve-mib", "500",
                 "--ple-slots-mib", "192", "--encoder-mib", "1300", "--expert-mib", "1800",
                 "--encoder-budget-ms", "50", "--decode-budget-ms", "14",
                 "--talker-budget-ms", "8")
        blocked = self.plan("omni-stream", *flags, "--pinned-expert-mib", "1500")
        self.assertFalse(blocked["can_admit_encoder"])
        self.assertEqual(blocked["expert_reclaim_required_bytes"], 600 * MIB)
        ready = self.plan("omni-stream", *flags, "--pinned-expert-mib", "1000")
        self.assertTrue(ready["can_admit_encoder"])
        self.assertEqual(ready["streams_when_ready"][0]["stage"], "talker_codebooks")

    def test_idle_lease_respects_pins(self):
        flags = ("omni-stream", "--vram-mib", "4096", "--base-mib", "1024", "--encoder-mib", "1300",
                 "--encoder-budget-ms", "50", "--decode-budget-ms", "14", "--talker-budget-ms", "8",
                 "--encoder-resident", "--idle-seconds", "120")
        self.assertEqual(self.plan(*flags)["encoder_lease_state"], "eligible_for_idle_eviction")
        self.assertEqual(self.plan(*flags, "--encoder-pinned")["encoder_lease_state"], "keep_until_fence")

    def test_reject_invalid_placement(self):
        with self.assertRaises(argparse.ArgumentTypeError):
            device_arg("gpu,nan,800,1")
        with self.assertRaisesRegex(ValueError, "only once"):
            self.plan(
                "encoder-place", "--kind", "audio", "--rows", "100", "--gflop", "2",
                "--traffic-gb", "0.1", "--device", "gpu,2,500,0", "--device", "gpu,2,500,0",
            )


def main(argv=None):
    parser = make_parser()
    args = parser.parse_args(argv)
    if args.self_test:
        if args.command:
            parser.error("Use --self-test on its own, without a planning subcommand.")
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(AdvisorTests)
        return 0 if unittest.TextTestRunner(verbosity=1).run(suite).wasSuccessful() else 1
    if not args.command:
        parser.error("Choose encoder-place, ple-tier or omni-stream, or run --help for examples of inputs.")
    try:
        result = args.plan(args)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
