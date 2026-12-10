#!/usr/bin/env python3
"""Multi-Model Residency, Multi-LoRA & Multi-Agent Serving Advisor (Python 3.10+ stdlib only).

8-subcommand engineering calculator implementing Laws 1-9 and Gates G9-G11:
  1. tool-wait : 4-regime KV retention ladder (Hold / Soft-Hold / Offload / Recompute) + Delta*.
  2. chunk     : TPOT-safe prefill chunk size C* snapped to canonical batch-invariance grids.
  3. fanout    : Cascade Attention shared-prefix crossover P* for K-way sub-agent branches.
  4. schedule  : PLAS critical-path MLFQ bucket, W=64 LPM, monotone swap, and rho_eff stability.
  5. lora      : Batched Multi-LoRA overhead psi, rank-bucketing waste, Cake MoE binning & hot split.
  6. sleep     : VA-preserving VMM sleep/wake ski-rental timeout tau_sleep & L1 host-RAM knapsack.
  7. coreside  : Roofline complementarity gain G, 8-SM Green Context split & GDSF eviction priority.
  8. keycheck  : Gate G9 salted multi-tenant, adapter-uid, and reload-epoch cache-key audit.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from typing import Any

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
    if args.tokens <= 0 or args.kv_bytes_per_tok <= 0 or args.link_bw_gbps <= 0 or args.prefill_tps <= 0:
        raise ValueError(
            f"tokens={args.tokens}, kv_bytes_per_tok={args.kv_bytes_per_tok}, "
            f"link_bw_gbps={args.link_bw_gbps}, prefill_tps={args.prefill_tps} must all be > 0."
        )
    bw = args.link_bw_gbps * 1e9
    total_b = args.tokens * args.kv_bytes_per_tok + args.recurrent_state_mib * (1024.0**2)
    rho_rt = (2.0 * total_b / bw) / (args.tokens / args.prefill_tps)
    rho_wt = (total_b / bw) / (args.tokens / args.prefill_tps)
    t_star_pref = 2.0 * total_b / bw
    t_star_reac = t_star_pref + (args.remaining_decode_gib * (1024.0**3)) / max(args.mem_bw_gbps * 1e9 * 0.65, 1.0)
    p_surv = (
        math.exp(-args.wait_s * args.alloc_rate_gib_s / max(args.evictable_ahead_gib, 1e-6))
        if args.evictable_ahead_gib > 0 and args.alloc_rate_gib_s > 0
        else 1.0
    )
    if rho_wt >= 1.0:
        regime = "recompute"
    elif args.wait_s < 0.25 * t_star_reac and p_surv > 0.90:
        regime = "active_hold"
    elif p_surv >= 0.35:
        regime = "soft_hold_with_async_host_writethrough"
    else:
        regime = "proactive_host_or_nvme_offload"
    return {
        "regime": regime,
        "rho_roundtrip": round(rho_rt, 5),
        "rho_writethrough_load": round(rho_wt, 5),
        "t_star_reactive_s": round(t_star_reac, 4),
        "t_star_prefetch_s": round(t_star_pref, 4),
        "soft_hold_survival_prob": round(p_surv, 4),
    }


def cmd_chunk(args: argparse.Namespace) -> dict[str, Any]:
    if args.peak_tflops <= 0 or args.tpot_slo_ms <= 0 or args.active_params_b <= 0 or args.grid_multiple <= 0:
        raise ValueError("peak_tflops, tpot_slo_ms, active_params_b, and grid_multiple must all be > 0.")
    decode_s = (args.decode_bytes_gib * (1024.0**3)) / max(args.mem_bw_gbps * 1e9, 1.0)
    headroom_s = (args.tpot_slo_ms / 1000.0) - decode_s
    if headroom_s <= 0:
        return {"tpot_feasible": False, "snapped_chunk_tokens": 0}
    raw_c = int((headroom_s * args.peak_tflops * 1e12 * args.mfu) // (2.0 * args.active_params_b * 1e9))
    snapped = (raw_c // args.grid_multiple) * args.grid_multiple
    return {"tpot_feasible": snapped > 0, "raw_chunk_tokens": raw_c, "snapped_chunk_tokens": snapped}


def cmd_fanout(args: argparse.Namespace) -> dict[str, Any]:
    if args.branches < 1 or args.kv_bytes_per_tok <= 0 or args.mem_bw_gbps <= 0 or args.layers <= 0:
        raise ValueError("branches >= 1 and kv_bytes_per_tok, mem_bw_gbps, layers > 0 are required.")
    if args.branches == 1:
        return {"use_cascade_attention": False, "p_star_tokens": None}
    p_star = (args.layers * args.merge_overhead_us_per_layer * 1e-6 * args.mem_bw_gbps * 1e9) / (
        (args.branches - 1) * args.kv_bytes_per_tok
    )
    return {
        "use_cascade_attention": args.shared_prefix_tokens > p_star,
        "p_star_tokens": int(math.ceil(p_star)),
    }


def cmd_schedule(args: argparse.Namespace) -> dict[str, Any]:
    if args.base_rho <= 0 or args.miss_rate < 0 or args.miss_penalty_kappa < 0:
        raise ValueError("base_rho > 0 and non-negative miss_rate, miss_penalty_kappa are required.")
    rho_eff = args.base_rho * (1.0 + args.miss_rate * args.miss_penalty_kappa)
    bucket = 0 if args.wait_s >= args.aging_threshold_s else sum(
        1 for q in (250.0, 1000.0, 4000.0) if args.critical_path_ms >= q
    )
    return {
        "rho_eff": round(rho_eff, 4),
        "thrash_stable": rho_eff < 1.0,
        "mlfq_quantum_bucket": bucket,
        "bounded_lpm_window": 64,
        "swap_policy": "evict_newest_t0_restore_oldest_t0",
    }


def cmd_lora(args: argparse.Namespace) -> dict[str, Any]:
    ranks = [int(x.strip()) for x in args.ranks.split(",") if x.strip()]
    if not ranks or any(r <= 0 for r in ranks) or args.base_weights_gib <= 0 or args.beta_mib_per_rank <= 0:
        raise ValueError(
            f"ranks={args.ranks!r} must be positive integers and base_weights_gib={args.base_weights_gib}, "
            f"beta_mib_per_rank={args.beta_mib_per_rank} must be > 0."
        )
    w_mib = args.base_weights_gib * 1024.0
    sum_ranks = sum(ranks)
    psi = (sum_ranks * args.beta_mib_per_rank) / w_mib
    max_r = max(ranks)
    uniform_padded_mib = len(ranks) * max_r * args.beta_mib_per_rank
    buckets = (8, 16, 32, 64, 128, 256)
    bucketed_mib = sum(next((b for b in buckets if b >= r), max_r) for r in ranks) * args.beta_mib_per_rank
    padding_saved_pct = (
        100.0 * (1.0 - bucketed_mib / uniform_padded_mib) if uniform_padded_mib > 0 else 0.0
    )
    split_hot = args.hot_adapter_share >= 0.65 and args.batch_tokens >= 16
    moe_kernel = "cake_tma_gemm" if args.routes_per_adapter_expert_bin >= 4 else "cake_bgmv"
    return {
        "active_adapters": len(ranks),
        "sum_ranks": sum_ranks,
        "lora_bw_overhead_psi": round(psi, 4),
        "breakeven_rank_sum": int(w_mib // args.beta_mib_per_rank),
        "uniform_max_rank_mib": round(uniform_padded_mib, 2),
        "rank_bucketed_mib": round(bucketed_mib, 2),
        "rank_bucketing_hbm_saved_pct": round(padding_saved_pct, 2),
        "routed_moe_lora_kernel": moe_kernel,
        "split_hot_adapter_to_merged_worker": split_hot,
        "fairness_guard": "bounded_wait_lora_drainer_with_async_overlap_loader",
    }


def cmd_sleep(args: argparse.Namespace) -> dict[str, Any]:
    if args.weights_gib <= 0 or args.link_bw_gbps <= 0 or args.hbm_rent_per_gib_s <= 0 or args.arrival_rate_per_min < 0:
        raise ValueError(
            f"weights_gib={args.weights_gib}, link_bw_gbps={args.link_bw_gbps}, "
            f"hbm_rent_per_gib_s={args.hbm_rent_per_gib_s} must be > 0 and arrival_rate_per_min >= 0."
        )
    t_wake_l1 = (args.weights_gib * (1024.0**3)) / (args.link_bw_gbps * 1e9) + 0.05
    t_wake_l2 = (args.weights_gib * (1024.0**3)) / max(args.nvme_bw_gbps * 1e9, 1e6) + args.repack_s
    tau_sleep_s = (args.wake_penalty_weight * t_wake_l1) / (args.weights_gib * args.hbm_rent_per_gib_s)
    mean_interarrival_s = (60.0 / args.arrival_rate_per_min) if args.arrival_rate_per_min > 0 else float("inf")
    lam_s = args.arrival_rate_per_min / 60.0
    v_pin = (lam_s * max(t_wake_l2 - t_wake_l1, 0.0)) / args.weights_gib
    if mean_interarrival_s < tau_sleep_s:
        policy = "keep_hbm_resident"
    elif v_pin > 0.001:
        policy = "vmm_sleep_level1_pinned_ram_backup"
    else:
        policy = "vmm_sleep_level2_nvme_reload_with_repack"
    return {
        "recommended_policy": policy,
        "t_wake_level1_s": round(t_wake_l1, 3),
        "t_wake_level2_s": round(t_wake_l2, 3),
        "ski_rental_timeout_tau_s": round(tau_sleep_s, 2),
        "mean_interarrival_s": round(mean_interarrival_s, 2) if math.isfinite(mean_interarrival_s) else None,
        "l1_pinned_ram_value_density_s_per_gib_s": round(v_pin, 6),
        "mandatory_unmap_tags": ["weights", "kv_cache", "cudagraph_scratch"],
    }


def cmd_coreside(args: argparse.Namespace) -> dict[str, Any]:
    vals = (args.c1, args.m1, args.c2, args.m2)
    if any(v < 0.0 or v > 1.0 for v in vals) or (max(vals) == 0.0) or args.total_sms <= 0:
        raise ValueError(
            f"c1,m1,c2,m2={vals} must be in [0, 1] with at least one > 0, and total_sms={args.total_sms} > 0."
        )
    numer = max(args.c1, args.m1) + max(args.c2, args.m2)
    denom = max(args.c1 + args.c2, args.m1 + args.m2)
    g = numer / max(denom, 1e-9)
    co_locate = g > 1.12
    raw_sm1 = int(round(args.total_sms * (args.c1 / max(args.c1 + args.c2, 1e-6))))
    sm1_8 = max(8, min(args.total_sms - 8, (raw_sm1 // 8) * 8)) if args.total_sms >= 16 else args.total_sms
    sm2_8 = max(0, args.total_sms - sm1_8)
    gdsf_h = args.clock_l + args.freq * (args.load_time_s / max(args.weights_gib, 1e-6))
    return {
        "complementarity_gain_G": round(g, 4),
        "spatial_coresidency_recommended": co_locate,
        "mode": "green_context_spatial_partition" if co_locate else "time_sliced_vmm_sleep_wake_or_multi_lora",
        "green_context_8sm_split": [sm1_8, sm2_8] if co_locate else None,
        "gdsf_priority_H": round(gdsf_h, 4),
    }


def cmd_keycheck(args: argparse.Namespace) -> dict[str, Any]:
    present = {f.strip() for f in args.fields.split(",") if f.strip()}
    missing = [f for f in REQUIRED_ISOLATION_FIELDS if f not in present]
    side_ok = args.salted_encoder_cache and args.salted_coalescer and args.salted_drafter
    passed = (len(missing) == 0) and side_ok and (not args.uses_mutable_lora_slot_int)
    return {
        "gate_g9_pass": passed,
        "missing_fields": missing,
        "salted_side_caches": side_ok,
        "mutable_lora_slot_bug": args.uses_mutable_lora_slot_int,
    }


def run_self_test() -> int:
    lo = cmd_lora(
        argparse.Namespace(
            ranks="8,8,8,64",
            base_weights_gib=16.0,
            beta_mib_per_rank=4.0,
            hot_adapter_share=0.80,
            batch_tokens=32,
            routes_per_adapter_expert_bin=6,
        )
    )
    assert lo["rank_bucketing_hbm_saved_pct"] > 40.0
    assert lo["routed_moe_lora_kernel"] == "cake_tma_gemm"
    assert lo["split_hot_adapter_to_merged_worker"] is True

    sl = cmd_sleep(
        argparse.Namespace(
            weights_gib=16.0,
            link_bw_gbps=56.0,
            nvme_bw_gbps=6.5,
            repack_s=0.6,
            wake_penalty_weight=2.0,
            hbm_rent_per_gib_s=0.002,
            arrival_rate_per_min=0.2,
        )
    )
    assert sl["recommended_policy"].startswith("vmm_sleep_level")
    assert "cudagraph_scratch" in sl["mandatory_unmap_tags"]

    co_bad = cmd_coreside(
        argparse.Namespace(
            c1=0.10, m1=0.85, c2=0.12, m2=0.80, total_sms=132, clock_l=0.0, freq=5.0, load_time_s=14.0, weights_gib=70.0
        )
    )
    co_good = cmd_coreside(
        argparse.Namespace(
            c1=0.82, m1=0.25, c2=0.12, m2=0.80, total_sms=132, clock_l=0.0, freq=5.0, load_time_s=14.0, weights_gib=70.0
        )
    )
    assert co_bad["spatial_coresidency_recommended"] is False
    assert co_good["spatial_coresidency_recommended"] is True
    assert co_good["green_context_8sm_split"][0] % 8 == 0

    tw = cmd_tool_wait(
        argparse.Namespace(
            tokens=32768,
            kv_bytes_per_tok=131072.0,
            recurrent_state_mib=0.0,
            link_bw_gbps=56.0,
            mem_bw_gbps=3000.0,
            prefill_tps=15000.0,
            wait_s=12.0,
            remaining_decode_gib=4.0,
            alloc_rate_gib_s=2.0,
            evictable_ahead_gib=12.0,
        )
    )
    assert tw["rho_writethrough_load"] < 1.0

    ch = cmd_chunk(
        argparse.Namespace(
            peak_tflops=989.0, mfu=0.55, tpot_slo_ms=25.0, decode_bytes_gib=16.0, mem_bw_gbps=3000.0, active_params_b=8.0, grid_multiple=256
        )
    )
    assert ch["tpot_feasible"] is True

    fo = cmd_fanout(
        argparse.Namespace(
            branches=4, shared_prefix_tokens=8192, kv_bytes_per_tok=131072.0, layers=64, merge_overhead_us_per_layer=3.5, mem_bw_gbps=3000.0
        )
    )
    assert fo["use_cascade_attention"] is True

    sc = cmd_schedule(
        argparse.Namespace(base_rho=0.70, miss_rate=0.10, miss_penalty_kappa=0.20, critical_path_ms=600.0, wait_s=3.0, aging_threshold_s=25.0)
    )
    assert sc["thrash_stable"] is True

    kc = cmd_keycheck(
        argparse.Namespace(
            fields=",".join(REQUIRED_ISOLATION_FIELDS),
            salted_encoder_cache=True,
            salted_coalescer=True,
            salted_drafter=True,
            uses_mutable_lora_slot_int=False,
        )
    )
    assert kc["gate_g9_pass"] is True
    print("OK: multi_model_agent_advisor self-test passed (all 8 subcommands verified).")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="8-Subcommand Multi-Model, Multi-LoRA & Multi-Agent Runtime Advisor (stdlib only)."
    )
    p.add_argument("--self-test", action="store_true", help="Run built-in unit checks across all 8 subcommands.")
    p.add_argument("--json-in", type=str, help="Optional JSON object overriding CLI arguments.")
    sub = p.add_subparsers(dest="subcommand")

    p_tw = sub.add_parser("tool-wait", help="Price tool-wait KV Hold vs Soft-Hold vs Offload vs Recompute.")
    p_tw.add_argument("--tokens", type=int, default=32768)
    p_tw.add_argument("--kv-bytes-per-tok", type=float, default=131072.0)
    p_tw.add_argument("--recurrent-state-mib", type=float, default=0.0)
    p_tw.add_argument("--link-bw-gbps", type=float, default=56.0)
    p_tw.add_argument("--mem-bw-gbps", type=float, default=3000.0)
    p_tw.add_argument("--prefill-tps", type=float, default=15000.0)
    p_tw.add_argument("--wait-s", type=float, default=10.0)
    p_tw.add_argument("--remaining-decode-gib", type=float, default=4.0)
    p_tw.add_argument("--alloc-rate-gib-s", type=float, default=1.5)
    p_tw.add_argument("--evictable-ahead-gib", type=float, default=16.0)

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

    p_lo = sub.add_parser("lora", help="Compute Multi-LoRA overhead psi, rank-bucketing & Cake MoE kernel.")
    p_lo.add_argument("--ranks", type=str, default="8,8,16,64")
    p_lo.add_argument("--base-weights-gib", type=float, default=16.0)
    p_lo.add_argument("--beta-mib-per-rank", type=float, default=4.0)
    p_lo.add_argument("--hot-adapter-share", type=float, default=0.35)
    p_lo.add_argument("--batch-tokens", type=int, default=32)
    p_lo.add_argument("--routes-per-adapter-expert-bin", type=int, default=4)

    p_sl = sub.add_parser("sleep", help="Compute VA-preserving VMM sleep ski-rental timeout tau & L1 knapsack.")
    p_sl.add_argument("--weights-gib", type=float, default=16.0)
    p_sl.add_argument("--link-bw-gbps", type=float, default=56.0)
    p_sl.add_argument("--nvme-bw-gbps", type=float, default=6.5)
    p_sl.add_argument("--repack-s", type=float, default=0.5)
    p_sl.add_argument("--wake-penalty-weight", type=float, default=2.0)
    p_sl.add_argument("--hbm-rent-per-gib-s", type=float, default=0.002)
    p_sl.add_argument("--arrival-rate-per-min", type=float, default=0.5)

    p_co = sub.add_parser("coreside", help="Compute roofline complementarity G, 8-SM Green Contexts & GDSF.")
    p_co.add_argument("--c1", type=float, default=0.80)
    p_co.add_argument("--m1", type=float, default=0.25)
    p_co.add_argument("--c2", type=float, default=0.12)
    p_co.add_argument("--m2", type=float, default=0.80)
    p_co.add_argument("--total-sms", type=int, default=132)
    p_co.add_argument("--clock-l", type=float, default=0.0)
    p_co.add_argument("--freq", type=float, default=4.0)
    p_co.add_argument("--load-time-s", type=float, default=12.0)
    p_co.add_argument("--weights-gib", type=float, default=70.0)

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
                "Pass valid JSON object syntax, e.g. --json-in '{\"weights_gib\": 32.0}'.",
            )
    dispatch = {
        "tool-wait": cmd_tool_wait,
        "chunk": cmd_chunk,
        "fanout": cmd_fanout,
        "schedule": cmd_schedule,
        "lora": cmd_lora,
        "sleep": cmd_sleep,
        "coreside": cmd_coreside,
        "keycheck": cmd_keycheck,
    }
    if args.subcommand not in dispatch:
        return fail(
            "MISSING_SUBCOMMAND",
            "No advisor subcommand specified.",
            f"Valid subcommands: {', '.join(dispatch.keys())} (or --self-test).",
            "Run with one of the 8 subcommands, e.g. `sleep --weights-gib 16`, or `--help`.",
        )
    try:
        result = dispatch[args.subcommand](args)
    except ValueError as exc:
        return fail(
            "INVALID_PARAMETER",
            str(exc),
            f"subcommand={args.subcommand}",
            "Provide valid positive dimensions/rates and normalized [0,1] utilizations; check `--help`.",
        )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
