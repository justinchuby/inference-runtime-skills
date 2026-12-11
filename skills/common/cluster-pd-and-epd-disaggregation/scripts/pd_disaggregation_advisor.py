#!/usr/bin/env python3
"""Price KV wire transfers and compare measured colocated, P/D and E/P/D inputs."""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass


@dataclass(frozen=True)
class Cohort:
    gpus: int
    phase_capacity_rps: float
    joint_attainment: float
    ttft_p99_ms: float
    tpot_p99_ms: float


def cohort(text: str) -> Cohort:
    try:
        gpus, capacity, attainment, ttft, tpot = text.split(",")
        return Cohort(int(gpus), float(capacity), float(attainment), float(ttft), float(tpot))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected GPUs,capacity_rps,joint_attainment,TTFT_p99_ms,TPOT_p99_ms") from exc


def check(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def replica_factor(heads: int, tp: int) -> int:
    if heads % tp == 0:
        return 1
    check(tp % heads == 0, f"{heads} KV heads cannot be uniformly mapped over TP={tp}; use divisible TP or explicit range mapping")
    return tp // heads


def price_layers(args: argparse.Namespace) -> dict:
    missing = args.tokens - args.prefix_tokens
    dense_per_layer = args.heads * args.width * 2 * args.element_bytes
    mla_per_layer = (args.latent + args.rotary) * args.element_bytes
    sw_missing = min(missing, args.window)

    dense = [dense_per_layer * missing] * args.layers
    recurrent_layers = args.recurrent_layers if args.recurrent_layers is not None else min(8, args.layers)
    recurrent = [args.state_bytes if args.tokens else 0] * recurrent_layers
    hybrid = [dense_per_layer * sw_missing] * (args.layers - recurrent_layers) + recurrent
    mla = [mla_per_layer * missing] * args.layers
    name = args.layout
    logical_by_layout = {"gqa": dense, "mla": mla, "hybrid": hybrid}
    if name == "mla":
        if args.mla_sharding == "split":
            check(args.latent % args.tp_p == 0 and args.latent % args.tp_d == 0,
                  "MLA split latent is not divisible by both TP widths; select compatible TP or replicated layout")
            source_copies = 1
            wire_per_layer = (args.latent + args.rotary * args.tp_d) * args.element_bytes * missing
            mapping = "Gather/split latent ranges; rotary replicated per D rank"
        else:
            source_copies = args.tp_p
            wire_per_layer = mla[0] * args.tp_d
            mapping = "Canonical source latent+rotary replica; unicast per D rank"
        wire = [wire_per_layer] * args.layers
    else:
        source_copies = replica_factor(args.heads, args.tp_p)
        destination_copies = replica_factor(args.heads, args.tp_d)
        wire = [n * destination_copies for n in logical_by_layout[name]]
        if name == "hybrid":
            # This profile supports replicated, complete recurrent endpoints only.
            wire[args.layers - recurrent_layers:] = [n * args.tp_d for n in recurrent]
        mapping = "Canonical source KV heads; gather/split across D owners"

    serialized_ms = sum(wire) / (args.kv_gbps * 1e6)
    completion = args.setup_ms if any(wire) else 0.0
    for index, n_bytes in enumerate(wire, start=1):
        if n_bytes:
            ready = args.prefill_ms * index / args.layers
            completion = max(ready, completion) + args.layer_overhead_ms + n_bytes / (args.kv_gbps * 1e6)
    kv_ms = completion + (args.visibility_ms if any(wire) else 0.0)
    return {
        "layout": name,
        "logical_bytes_by_layout": {key: sum(value) for key, value in logical_by_layout.items()},
        "wire_bytes": sum(wire),
        "tp_p": args.tp_p,
        "tp_d": args.tp_d,
        "source_replica_factor": source_copies,
        "tp_mapping": mapping,
        "missing_tokens": missing,
        "swa_missing_tokens": sw_missing,
        "payload_serialization_ms": serialized_ms,
        "wire_complete_from_prefill_start_ms": kv_ms,
        "wire_exposed_after_prefill_ms": max(0.0, kv_ms - args.prefill_ms),
    }


def evaluate(c: Cohort, offered: float, wire_cap: float, ttft_slo: float, tpot_slo: float) -> dict:
    expected_good = offered * c.joint_attainment
    rate_cap = min(offered, c.phase_capacity_rps, wire_cap)
    compatible = expected_good <= rate_cap + 1e-9
    qualified = c.ttft_p99_ms <= ttft_slo and c.tpot_p99_ms <= tpot_slo and compatible
    return {
        "gpus": c.gpus,
        "phase_capacity_rps": c.phase_capacity_rps,
        "wire_capacity_rps": wire_cap if math.isfinite(wire_cap) else None,
        "modeled_rate_ceiling_rps": rate_cap,
        "supplied_joint_attainment": c.joint_attainment,
        "supplied_ttft_p99_ms": c.ttft_p99_ms,
        "supplied_tpot_p99_ms": c.tpot_p99_ms,
        "attainment_consistent_with_capacity": compatible,
        "qualified": qualified,
        "joint_goodput_rps_per_gpu": expected_good / c.gpus if qualified else None,
    }


def report(args: argparse.Namespace) -> dict:
    kv = price_layers(args)
    embeddings = args.media_rows * args.media_width * args.media_element_bytes + args.media_metadata_bytes
    media_fraction = args.media_fraction
    embedding_ms = args.setup_ms + embeddings / (args.embedding_gbps * 1e6) + args.visibility_ms if embeddings else 0.0
    kv_time = kv["wire_bytes"] / (args.kv_gbps * 1e9)
    media_time = media_fraction * embeddings / (args.embedding_gbps * 1e9)
    pd_link_cap = 1 / kv_time if kv_time else math.inf
    media_link_cap = 1 / media_time if media_time else math.inf
    epd_link_cap = min(pd_link_cap, media_link_cap)
    if args.shared_link and kv_time + media_time:
        epd_link_cap = 1 / (kv_time + media_time)
    scenarios = {
        name: evaluate(c, args.offered_rps, max_rate, args.ttft_slo_ms, args.tpot_slo_ms)
        for name, c, max_rate in (
            ("colocated_chunked", args.colocated, math.inf),
            ("pd", args.pd, pd_link_cap),
            ("epd", args.epd, epd_link_cap),
        )
    }
    base = scenarios["colocated_chunked"]["joint_goodput_rps_per_gpu"]
    wins = [
        name for name in ("pd", "epd")
        if base is not None
        and (candidate := scenarios[name]["joint_goodput_rps_per_gpu"]) is not None
        and candidate > base
    ]
    return {
        "model": "One serialized KV lane; uniform layer readiness; payload-only NIC rate ceiling; use measured cohort tails",
        "cohort_note": "Built-in cohorts are illustrative; replace all cohorts with matched measurements.",
        "kv": kv,
        "embeddings": {"wire_bytes_per_media_request": embeddings, "wire_ms": embedding_ms, "media_fraction": media_fraction},
        "offered_rps": args.offered_rps,
        "ttft_slo_ms": args.ttft_slo_ms,
        "tpot_slo_ms": args.tpot_slo_ms,
        "cohorts": scenarios,
        "beats_qualified_colocated": wins,
    }


class Parser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        self.exit(2, f"[FAIL:ARGUMENT] {message}; use --help for ranges and units.\n")


def parser_for_cli() -> Parser:
    parser = Parser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="Run worked arithmetic and incompatibility controls.")
    parser.add_argument("--json", action="store_true", help="Emit the structured receipt.")
    parser.add_argument("--layout", choices=("gqa", "mla", "hybrid"), default="gqa")
    parser.add_argument("--mla-sharding", choices=("replicated", "split"), default="replicated")
    for name, default, help_text in (
        ("tokens", 4096, "Committed prompt tokens."),
        ("prefix-tokens", 0, "Exact destination prefix-hit tokens."),
        ("layers", 32, "Model layer count."),
        ("heads", 8, "Logical KV heads."),
        ("width", 128, "Elements per KV head."),
        ("element-bytes", 2, "Bytes per KV element."),
        ("latent", 512, "MLA latent width."),
        ("rotary", 64, "MLA rotary key width."),
        ("window", 512, "Hybrid sliding-window tokens."),
        ("recurrent-layers", None, "Hybrid recurrent layer count (default: min(8, layers))."),
        ("state-bytes", 262_144, "Hybrid terminal state bytes per recurrent layer."),
        ("tp-p", 1, "Prefill tensor-parallel width."),
        ("tp-d", 1, "Decode tensor-parallel width."),
        ("media-rows", 576, "Kept projected rows per media request."),
        ("media-width", 4096, "Embedding projection width."),
        ("media-element-bytes", 2, "Bytes per projected element."),
        ("media-metadata-bytes", 8192, "Position, mask and manifest bytes per media request."),
    ):
        parser.add_argument(f"--{name}", type=int, default=default, help=help_text)
    for name, default, help_text in (
        ("kv-gbps", 20, "Sustained KV bandwidth in decimal GB/s (bytes, not bits)."),
        ("embedding-gbps", 20, "Sustained E/P bandwidth in decimal GB/s."),
        ("prefill-ms", 35, "Prefill duration in ms for the modeled request."),
        ("setup-ms", 0.2, "Transfer setup in ms, overlapped for KV."),
        ("layer-overhead-ms", 0.02, "Fixed serialized overhead per nonempty KV layer transfer."),
        ("visibility-ms", 0.1, "Final device visibility cost in ms."),
        ("media-fraction", 0.25, "Fraction of offered requests with media."),
        ("offered-rps", 25, "Identical open-loop rate for all three cohorts."),
        ("ttft-slo-ms", 150, "Client TTFT p99 budget in ms."),
        ("tpot-slo-ms", 20, "Client TPOT p99 budget in ms."),
    ):
        parser.add_argument(f"--{name}", type=float, default=default, help=help_text)
    parser.add_argument("--shared-link", action="store_true", help="Charge E/P and P/D payloads to one NIC.")
    for name, default in (
        ("colocated", "8,34,0.84,142,19"),
        ("pd", "8,31,0.95,132,14"),
        ("epd", "10,33,0.96,120,14"),
    ):
        parser.add_argument(
            f"--{name}", type=cohort, default=default,
            help="Measured budget, phase ceiling and load result: GPUs,capacity_rps,joint_attainment,TTFT_p99_ms,TPOT_p99_ms.",
        )
    return parser


def validate(a: argparse.Namespace) -> None:
    for name in ("layers", "heads", "width", "element_bytes", "latent", "window", "tp_p", "tp_d",
                 "media_width", "media_element_bytes", "state_bytes"):
        check(1 <= getattr(a, name) <= 1_000_000, f"{name} must be in [1, 1000000]")
    check(a.layers <= 1024, "--layers must not exceed 1024")
    check(0 <= a.prefix_tokens <= a.tokens <= 100_000_000, "require 0 <= prefix-tokens <= tokens <= 100000000")
    if a.recurrent_layers is not None:
        check(1 <= a.recurrent_layers <= a.layers, "hybrid recurrent layers must be in [1, layers]")
    for name in ("rotary", "media_rows", "media_metadata_bytes"):
        check(0 <= getattr(a, name) <= 100_000_000, f"{name} must be in [0, 100000000]")
    for name in ("kv_gbps", "embedding_gbps", "offered_rps", "ttft_slo_ms", "tpot_slo_ms"):
        check(1e-9 <= getattr(a, name) <= 1e9, f"{name} must be finite and in [1e-9, 1e9]")
    for name in ("prefill_ms", "setup_ms", "layer_overhead_ms", "visibility_ms"):
        check(0 <= getattr(a, name) <= 1e9, f"{name} must be finite and in [0, 1e9]")
    check(0 <= a.media_fraction <= 1, "media-fraction must be in [0, 1]")
    for name, c in (("colocated", a.colocated), ("pd", a.pd), ("epd", a.epd)):
        check(c.gpus > 0 and 0 <= c.joint_attainment <= 1
              and all(math.isfinite(x) and x >= 0 for x in (c.phase_capacity_rps, c.ttft_p99_ms, c.tpot_p99_ms)),
              f"{name}: supply positive GPUs, attainment in [0, 1] and finite nonnegative capacity/tails")


def self_test(parser: Parser) -> None:
    def sample(*argv: str) -> dict:
        a = parser.parse_args(argv)
        validate(a)
        return report(a)

    default = sample()
    check(default["kv"]["wire_bytes"] == 512 << 20, "4K dense GQA should equal 512 MiB")
    check(math.isclose(default["kv"]["payload_serialization_ms"], 26.8435456), "incorrect link bandwidth units")
    check(default["kv"]["wire_exposed_after_prefill_ms"] < 2, "layer fixture failed to hide bulk copy")
    check(sample("--layout", "mla")["kv"]["wire_bytes"] == 144 << 20, "MLA storage must count all 32 layers")
    check(sample("--tp-d", "16")["kv"]["wire_bytes"] == 1024 << 20, "destination GQA replicas not counted")
    check(sample("--layout", "hybrid")["kv"]["wire_bytes"] == 50 << 20, "hybrid should count only live tail and terminal state")
    check(sample("--prefix-tokens", "4096")["kv"]["wire_bytes"] == 0, "exact destination prefix should avoid dense KV transfer")
    check(default["embeddings"]["wire_bytes_per_media_request"] == (9 << 19) + 8192, "embedding metadata incorrectly charged")
    check(default["beats_qualified_colocated"] == ["pd"], "per-GPU cohort selection ignored allocated budget")
    check(not sample("--tpot-slo-ms", "12")["beats_qualified_colocated"], "bad p99 candidate qualified")
    try:
        sample("--tp-d", "3")
    except ValueError as exc:
        check("uniformly mapped" in str(exc), "incompatible TP returned wrong diagnostic")
    else:
        raise ValueError("unsupported TP width qualified")


def main() -> int:
    parser = parser_for_cli()
    args = parser.parse_args()
    try:
        if args.self_test:
            self_test(parser)
            print(json.dumps({"self_test": "passed"}) if args.json else "Self-test passed.")
            return 0
        validate(args)
        result = report(args)
    except ValueError as exc:
        code = "SELF_TEST" if args.self_test else "INPUT"
        print(f"[FAIL:{code}] {exc}; check the layer, TP and cohort inputs against --help.", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        kv = result["kv"]
        print(f"{kv['layout']}: {kv['wire_bytes']:,} wire bytes, "
              f"{kv['payload_serialization_ms']:.2f} ms serialization, {kv['wire_exposed_after_prefill_ms']:.2f} ms exposed.")
        for name, row in result["cohorts"].items():
            goodput = row["joint_goodput_rps_per_gpu"]
            outcome = f"{goodput:.2f} req/s/GPU" if goodput is not None else "not qualified"
            print(f"{name}: {outcome}")
        print("Defaults are illustrative; replace cohort inputs with matched traces.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
