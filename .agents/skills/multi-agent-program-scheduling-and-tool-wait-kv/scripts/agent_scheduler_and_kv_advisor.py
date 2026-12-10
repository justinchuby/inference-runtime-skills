#!/usr/bin/env python3
"""Multi-Agent Program Scheduling & Tool-Wait KV Advisor (Python 3.10+ stdlib only).

Computes quantitative crossovers for engine builders and framework tuners:
  - tool-wait : 4-regime KV retention ladder (Hold / Soft-Hold / Offload / Recompute),
                rho, T*, survival probability P_surv, and hybrid checkpoint spacing Delta*.
  - chunk     : TPOT-safe prefill chunk size C* snapped to canonical batch-invariance grids.
  - fanout    : K-way sub-agent Cascade Attention shared-prefix crossover P* and savings.
  - schedule  : PLAS/ATLAS critical-path MLFQ bucket assignment, W=64 bounded-LPM tie-break,
                monotone t0 swap ordering, and rho_eff thrash-collapse check.
  - keycheck  : Gate G9 multi-tenant & post-reload cache-key completeness audit.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from typing import Any

MODEL_PRESETS: dict[str, dict[str, float]] = {
    "dense-70b-gqa8-fp16": {
        "kv_bytes_per_tok": 327680.0,
        "layers": 80.0,
        "active_params_b": 70.0,
        "recurrent_state_mib": 0.0,
    },
    "hybrid-35b-a3b-k8v4-gdn": {
        "kv_bytes_per_tok": 49152.0,
        "layers": 48.0,
        "active_params_b": 3.2,
        "recurrent_state_mib": 24.0,
    },
    "deepseek-mla-fp8": {
        "kv_bytes_per_tok": 35136.0,
        "layers": 61.0,
        "active_params_b": 37.0,
        "recurrent_state_mib": 0.0,
    },
}

REQUIRED_ISOLATION_FIELDS: tuple[str, ...] = (
    "tenant_cache_salt",
    "model_weights_digest",
    "weight_reload_epoch",
    "canonical_adapter_uid",
    "adapter_version",
    "numerics_id",
    "parent_block_hash",
    "positioned_mm_hashes",
)


def fail(code: str, problem: str, context: str, fix: str) -> int:
    sys.stderr.write(
        f"[FAIL:{code}]\n"
        f"  What went wrong: {problem}\n"
        f"  Context:         {context}\n"
        f"  How to fix:      {fix}\n"
    )
    return 2


def cmd_tool_wait(args: argparse.Namespace) -> dict[str, Any]:
    preset = MODEL_PRESETS.get(args.preset, {}) if getattr(args, "preset", None) else {}
    kv_b = args.kv_bytes_per_tok if args.kv_bytes_per_tok is not None else preset.get("kv_bytes_per_tok", 131072.0)
    rec_mib = (
        args.recurrent_state_mib
        if args.recurrent_state_mib is not None
        else preset.get("recurrent_state_mib", 0.0)
    )
    if args.tokens <= 0 or kv_b <= 0 or args.link_bw_gbps <= 0 or args.prefill_tps <= 0:
        raise ValueError(
            f"tokens={args.tokens}, kv_bytes_per_tok={kv_b}, link_bw_gbps={args.link_bw_gbps}, "
            f"prefill_tps={args.prefill_tps} must all be > 0."
        )
    bw = args.link_bw_gbps * 1e9
    total_bytes = args.tokens * kv_b + rec_mib * (1024.0**2)
    rho_roundtrip = (2.0 * total_bytes / bw) / (args.tokens / args.prefill_tps)
    rho_writethrough = (total_bytes / bw) / (args.tokens / args.prefill_tps)
    t_star_prefetch = 2.0 * total_bytes / bw
    decode_term = (args.remaining_decode_gib * (1024.0**3)) / max(args.mem_bw_gbps * 1e9 * 0.65, 1.0)
    t_star_reactive = t_star_prefetch + decode_term
    p_surv = (
        math.exp(-args.wait_s * args.alloc_rate_gib_s / max(args.evictable_ahead_gib, 1e-6))
        if args.evictable_ahead_gib > 0 and args.alloc_rate_gib_s > 0
        else 1.0
    )

    if rho_roundtrip >= 1.0 and rho_writethrough >= 1.0:
        regime = "recompute"
    elif args.wait_s < 0.25 * t_star_reactive and p_surv > 0.90:
        regime = "active_hold"
    elif p_surv >= 0.35 and rho_writethrough < 1.0:
        regime = "soft_hold_with_async_host_writethrough"
    else:
        regime = "proactive_host_or_nvme_offload"

    delta_star = None
    if rec_mib > 0:
        s_rec = rec_mib * (1024.0**2)
        delta_star = int(
            max(
                64.0,
                round(
                    math.sqrt(
                        (2.0 * args.tokens * s_rec * max(args.wait_s, 0.1) * 1e-9 * args.prefill_tps)
                        / max(args.branch_div_prob, 1e-4)
                    )
                ),
            )
        )

    return {
        "regime": regime,
        "state_mib": round(total_bytes / (1024.0**2), 3),
        "rho_roundtrip": round(rho_roundtrip, 5),
        "rho_writethrough_load": round(rho_writethrough, 5),
        "offload_beats_recompute": rho_writethrough < 1.0,
        "t_star_reactive_s": round(t_star_reactive, 4),
        "t_star_with_prefetch_notice_s": round(t_star_prefetch, 4),
        "soft_hold_survival_prob": round(p_surv, 4),
        "hybrid_checkpoint_interval_tokens": delta_star,
    }


def cmd_chunk(args: argparse.Namespace) -> dict[str, Any]:
    if args.peak_tflops <= 0 or args.tpot_slo_ms <= 0 or args.active_params_b <= 0 or args.grid_multiple <= 0:
        raise ValueError(
            f"peak_tflops={args.peak_tflops}, tpot_slo_ms={args.tpot_slo_ms}, "
            f"active_params_b={args.active_params_b}, grid_multiple={args.grid_multiple} must all be > 0."
        )
    slo_s = args.tpot_slo_ms / 1000.0
    decode_time_s = (args.decode_bytes_gib * (1024.0**3)) / max(args.mem_bw_gbps * 1e9, 1.0)
    headroom_s = slo_s - decode_time_s
    if headroom_s <= 0:
        return {
            "tpot_feasible": False,
            "raw_chunk_tokens": 0,
            "snapped_chunk_tokens": 0,
            "reason": "Active decode bandwidth time already exceeds TPOT SLO; drain or disaggregate prefill.",
        }
    flops_avail = headroom_s * args.peak_tflops * 1e12 * args.mfu
    raw_c = int(flops_avail // (2.0 * args.active_params_b * 1e9))
    snapped = (raw_c // args.grid_multiple) * args.grid_multiple
    if raw_c >= 64 and snapped == 0:
        snapped = 64
    return {
        "tpot_feasible": snapped > 0,
        "decode_budget_ms": round(decode_time_s * 1000.0, 3),
        "prefill_headroom_ms": round(headroom_s * 1000.0, 3),
        "raw_chunk_tokens": raw_c,
        "snapped_chunk_tokens": snapped,
        "canonical_grid_multiple": args.grid_multiple,
    }


def cmd_fanout(args: argparse.Namespace) -> dict[str, Any]:
    if args.branches < 1 or args.kv_bytes_per_tok <= 0 or args.mem_bw_gbps <= 0 or args.layers <= 0:
        raise ValueError(
            f"branches={args.branches}, kv_bytes_per_tok={args.kv_bytes_per_tok}, "
            f"mem_bw_gbps={args.mem_bw_gbps}, layers={args.layers} must be positive."
        )
    if args.branches == 1:
        return {
            "use_cascade_attention": False,
            "p_star_tokens": None,
            "reason": "K=1 has zero shared-prefix fan-out redundancy; use standard paged attention.",
        }
    ovh_s = args.merge_overhead_us_per_layer * 1e-6
    bw = args.mem_bw_gbps * 1e9
    p_star = (args.layers * ovh_s * bw) / ((args.branches - 1) * args.kv_bytes_per_tok)
    saved_bytes = (args.branches - 1) * args.shared_prefix_tokens * args.kv_bytes_per_tok
    net_saved_us = (saved_bytes / bw - args.layers * ovh_s) * 1e6
    return {
        "use_cascade_attention": args.shared_prefix_tokens > p_star,
        "p_star_tokens": int(math.ceil(p_star)),
        "shared_prefix_tokens": args.shared_prefix_tokens,
        "net_step_time_saved_us": round(net_saved_us, 2),
    }


def cmd_schedule(args: argparse.Namespace) -> dict[str, Any]:
    if not (0.0 < args.base_rho < 1.5) or args.miss_rate < 0.0 or args.miss_penalty_kappa < 0.0:
        raise ValueError(
            f"Invalid rho/miss inputs: base_rho={args.base_rho}, miss_rate={args.miss_rate}, "
            f"miss_penalty_kappa={args.miss_penalty_kappa}."
        )
    rho_eff = args.base_rho * (1.0 + args.miss_rate * args.miss_penalty_kappa)
    quanta_ms = [250.0, 1000.0, 4000.0]
    bucket = sum(1 for q in quanta_ms if args.critical_path_ms >= q)
    aged = args.wait_s >= args.aging_threshold_s
    return {
        "rho_eff": round(rho_eff, 4),
        "thrash_stable": rho_eff < 1.0,
        "recommendation": (
            "STABLE: enable PLAS critical-path MLFQ + W=64 bounded-LPM + newest-out/oldest-in swap."
            if rho_eff < 1.0
            else "UNSTABLE (rho_eff >= 1): enable async L2 host KV write-through BEFORE fair interleaving!"
        ),
        "aging_promoted": aged,
        "mlfq_quantum_bucket": 0 if aged else bucket,
        "bounded_lpm_window": 64,
        "swap_evict_order": "max_t0_newest_first",
        "swap_restore_order": "min_t0_oldest_first",
    }


def cmd_keycheck(args: argparse.Namespace) -> dict[str, Any]:
    present = {f.strip() for f in args.fields.split(",") if f.strip()}
    missing = [f for f in REQUIRED_ISOLATION_FIELDS if f not in present]
    side_caches_ok = args.salted_encoder_cache and args.salted_coalescer and args.salted_drafter
    passed = (len(missing) == 0) and side_caches_ok and (not args.uses_mutable_lora_slot_int)
    issues: list[str] = []
    if missing:
        issues.append(f"Missing root/block hash fields: {', '.join(missing)}")
    if args.uses_mutable_lora_slot_int:
        issues.append("Uses mutable integer lora_slot_id instead of immutable canonical_adapter_uid + version")
    if not side_caches_ok:
        issues.append("Side caches (encoder mm_hash, in-flight coalescer, or drafter) omit tenant_cache_salt")
    return {"gate_g9_pass": passed, "missing_fields": missing, "issues": issues}


def run_self_test() -> int:
    tw = cmd_tool_wait(
        argparse.Namespace(
            preset="hybrid-35b-a3b-k8v4-gdn",
            tokens=32768,
            kv_bytes_per_tok=None,
            recurrent_state_mib=None,
            link_bw_gbps=56.0,
            mem_bw_gbps=1800.0,
            prefill_tps=18000.0,
            wait_s=8.0,
            remaining_decode_gib=4.0,
            alloc_rate_gib_s=2.0,
            evictable_ahead_gib=24.0,
            branch_div_prob=0.1,
        )
    )
    assert tw["offload_beats_recompute"] is True and tw["hybrid_checkpoint_interval_tokens"] >= 64

    ch = cmd_chunk(
        argparse.Namespace(
            peak_tflops=900.0,
            mfu=0.55,
            tpot_slo_ms=25.0,
            decode_bytes_gib=18.0,
            mem_bw_gbps=1800.0,
            active_params_b=8.0,
            grid_multiple=256,
        )
    )
    assert ch["tpot_feasible"] is True and ch["snapped_chunk_tokens"] % 256 == 0

    fo = cmd_fanout(
        argparse.Namespace(
            branches=4,
            shared_prefix_tokens=8192,
            kv_bytes_per_tok=131072.0,
            layers=64,
            merge_overhead_us_per_layer=3.5,
            mem_bw_gbps=3000.0,
        )
    )
    assert fo["use_cascade_attention"] is True and fo["p_star_tokens"] < 8192

    sc_bad = cmd_schedule(
        argparse.Namespace(
            base_rho=0.75,
            miss_rate=0.6,
            miss_penalty_kappa=3.0,
            critical_path_ms=1500.0,
            wait_s=5.0,
            aging_threshold_s=25.0,
        )
    )
    assert sc_bad["thrash_stable"] is False

    kc_ok = cmd_keycheck(
        argparse.Namespace(
            fields=",".join(REQUIRED_ISOLATION_FIELDS),
            salted_encoder_cache=True,
            salted_coalescer=True,
            salted_drafter=True,
            uses_mutable_lora_slot_int=False,
        )
    )
    assert kc_ok["gate_g9_pass"] is True
    print("OK: agent_scheduler_and_kv_advisor self-test passed (5 subcommands verified).")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Multi-Agent Program Scheduling & Tool-Wait KV Advisor (stdlib only)."
    )
    p.add_argument("--self-test", action="store_true", help="Run built-in unit checks and exit.")
    p.add_argument("--json-in", type=str, help="Optional JSON string payload overriding CLI flags.")
    sub = p.add_subparsers(dest="subcommand")

    p_tw = sub.add_parser("tool-wait", help="Price Hold vs Soft-Hold vs Host/NVMe Offload vs Recompute.")
    p_tw.add_argument("--preset", choices=sorted(MODEL_PRESETS.keys()))
    p_tw.add_argument("--tokens", type=int, default=32768)
    p_tw.add_argument("--kv-bytes-per-tok", type=float, default=None)
    p_tw.add_argument("--recurrent-state-mib", type=float, default=None)
    p_tw.add_argument("--link-bw-gbps", type=float, default=56.0)
    p_tw.add_argument("--mem-bw-gbps", type=float, default=1800.0)
    p_tw.add_argument("--prefill-tps", type=float, default=12000.0)
    p_tw.add_argument("--wait-s", type=float, default=10.0)
    p_tw.add_argument("--remaining-decode-gib", type=float, default=4.0)
    p_tw.add_argument("--alloc-rate-gib-s", type=float, default=1.5)
    p_tw.add_argument("--evictable-ahead-gib", type=float, default=16.0)
    p_tw.add_argument("--branch-div-prob", type=float, default=0.10)

    p_ch = sub.add_parser("chunk", help="Compute TPOT-safe prefill chunk size C*.")
    p_ch.add_argument("--peak-tflops", type=float, default=989.0)
    p_ch.add_argument("--mfu", type=float, default=0.55)
    p_ch.add_argument("--tpot-slo-ms", type=float, default=25.0)
    p_ch.add_argument("--decode-bytes-gib", type=float, default=16.0)
    p_ch.add_argument("--mem-bw-gbps", type=float, default=3000.0)
    p_ch.add_argument("--active-params-b", type=float, default=8.0)
    p_ch.add_argument("--grid-multiple", type=int, default=256)

    p_fo = sub.add_parser("fanout", help="Compute Cascade Attention shared-prefix crossover P*.")
    p_fo.add_argument("--branches", type=int, default=4)
    p_fo.add_argument("--shared-prefix-tokens", type=int, default=8192)
    p_fo.add_argument("--kv-bytes-per-tok", type=float, default=131072.0)
    p_fo.add_argument("--layers", type=int, default=64)
    p_fo.add_argument("--merge-overhead-us-per-layer", type=float, default=3.5)
    p_fo.add_argument("--mem-bw-gbps", type=float, default=3000.0)

    p_sc = sub.add_parser("schedule", help="Evaluate PLAS MLFQ bucket and rho_eff thrash stability.")
    p_sc.add_argument("--base-rho", type=float, default=0.70)
    p_sc.add_argument("--miss-rate", type=float, default=0.15)
    p_sc.add_argument("--miss-penalty-kappa", type=float, default=0.20)
    p_sc.add_argument("--critical-path-ms", type=float, default=850.0)
    p_sc.add_argument("--wait-s", type=float, default=4.0)
    p_sc.add_argument("--aging-threshold-s", type=float, default=25.0)

    p_kc = sub.add_parser("keycheck", help="Audit Gate G9 cache-key isolation completeness.")
    p_kc.add_argument("--fields", type=str, default=",".join(REQUIRED_ISOLATION_FIELDS))
    p_kc.add_argument("--salted-encoder-cache", action=argparse.BooleanOptionalAction, default=True)
    p_kc.add_argument("--salted-coalescer", action=argparse.BooleanOptionalAction, default=True)
    p_kc.add_argument("--salted-drafter", action=argparse.BooleanOptionalAction, default=True)
    p_kc.add_argument("--uses-mutable-lora-slot-int", action="store_true", default=False)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.self_test:
        return run_self_test()
    if args.json_in:
        try:
            overrides = json.loads(args.json_in)
            for k, v in overrides.items():
                setattr(args, k, v)
        except json.JSONDecodeError as exc:
            return fail(
                "JSON_INPUT",
                "Failed to parse --json-in payload.",
                f"Input={args.json_in!r}, parser_error={exc}",
                "Pass valid JSON object syntax, e.g. --json-in '{\"tokens\": 16384}'.",
            )
    dispatch = {
        "tool-wait": cmd_tool_wait,
        "chunk": cmd_chunk,
        "fanout": cmd_fanout,
        "schedule": cmd_schedule,
        "keycheck": cmd_keycheck,
    }
    if args.subcommand not in dispatch:
        return fail(
            "MISSING_SUBCOMMAND",
            "No advisor subcommand specified.",
            f"Valid subcommands: {', '.join(dispatch.keys())} (or --self-test).",
            "Run with one of the subcommands above, e.g. `tool-wait --tokens 32768`, or `--help`.",
        )
    try:
        result = dispatch[args.subcommand](args)
    except ValueError as exc:
        return fail(
            "INVALID_PARAMETER",
            str(exc),
            f"subcommand={args.subcommand}",
            "Supply positive physical dimensions, bandwidths, and rates; inspect `--help` for units.",
        )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
