#!/usr/bin/env python3
"""Compute optimal speculative drafter choice, context/batch-priced tree width, and EMA circuit-breaker state."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Sequence

CANDIDATE_WIDTHS: tuple[int, ...] = (0, 2, 4, 8, 12, 16, 32, 48)


def expected_accepted_tokens(width: int, alpha: float) -> float:
    """Expected emitted tokens (including 1 target bonus token) for effective tree depth/width."""
    if width <= 0:
        return 1.0
    # Sublinear branching gain over linear chain of depth ~ log2(width) + 2
    eff_depth = min(width, max(1, int(round(1.8 * (width ** 0.55)))))
    total = 1.0
    surv = 1.0
    for _ in range(eff_depth):
        surv *= alpha
        total += surv
    return total


def advise_spec_decode(
    batch_size: int,
    kv_len: int,
    mean_accept_rate: float,
    draft_ms_serial: float,
    draft_ms_onepass: float,
    verify_base_ms: float,
    ema_spec_ms_per_tok: float | None = None,
    ema_plain_ms_per_tok: float | None = None,
) -> dict[str, Any]:
    if batch_size <= 0 or kv_len <= 0 or verify_base_ms <= 0:
        raise ValueError(
            f"[FAIL:invalid-inputs] batch_size={batch_size}, kv_len={kv_len}, verify_base_ms={verify_base_ms}\n"
            "  What went wrong: batch_size, kv_len, and verify_base_ms must all be > 0.\n"
            "  How to fix:      Supply positive values (e.g. --batch-size 1 --kv-len 16384 --verify-base-ms 14.0)."
        )
    if not (0.0 <= mean_accept_rate <= 1.0):
        raise ValueError(
            f"[FAIL:invalid-accept-rate] mean_accept_rate={mean_accept_rate}\n"
            "  What went wrong: --mean-accept-rate must be a probability in [0.0, 1.0].\n"
            "  How to fix:      Pass empirical per-step acceptance rate alpha in [0.0, 1.0]."
        )

    # Closed-loop EMA circuit breaker check (LiteRT-LM MtpGatingPolicy 5% deadband)
    if ema_spec_ms_per_tok is not None and ema_plain_ms_per_tok is not None and ema_plain_ms_per_tok > 0:
        if ema_spec_ms_per_tok > 1.05 * ema_plain_ms_per_tok:
            return {
                "recommended_drafter": "plain_decode_circuit_broken",
                "optimal_tree_width": 0,
                "circuit_breaker_tripped": True,
                "reason": (
                    f"EMA spec cost ({ema_spec_ms_per_tok:.3f} ms/tok) > 1.05 * plain ({ema_plain_ms_per_tok:.3f} ms/tok); "
                    "disable drafting and probe 4 rounds after 64..512 steps."
                ),
            }

    best_mode = "plain_decode"
    best_width = 0
    best_ms_per_tok = verify_base_ms

    for mode, base_draft_ms, alpha_boost in (
        ("onepass_dflash2_ddtree", draft_ms_onepass, 1.00),
        ("serial_eagle4_ddtree", draft_ms_serial, min(1.0, mean_accept_rate * 1.07) / max(1e-6, mean_accept_rate) if mean_accept_rate > 0 else 1.0),
    ):
        eff_alpha = min(0.98, mean_accept_rate * alpha_boost)
        for w in CANDIDATE_WIDTHS:
            if w == 0:
                continue
            eff_depth = min(w, max(1, int(round(1.8 * (w ** 0.55)))))
            total_verify_tokens = batch_size * (1 + w)
            # Compute cliff when total_verify_tokens crosses tile saturation (>64)
            linear_penalty = verify_base_ms * max(0.0, (total_verify_tokens - 16) / 128.0) * 0.35
            # Unshared long-context KV read penalty (TensorFold 121K cliff)
            kv_penalty = verify_base_ms * (kv_len / 32768.0) * (w / 16.0) * 0.22
            # 1-pass DFlash2 pays constant 1-forward draft cost; serial EAGLE-4 scales linearly with tree depth (calibrated at depth=8)
            draft_cost = base_draft_ms if mode.startswith("onepass") else base_draft_ms * (eff_depth / 8.0)
            round_ms = draft_cost + verify_base_ms + linear_penalty + kv_penalty
            emitted = expected_accepted_tokens(w, eff_alpha)
            ms_per_tok = round_ms / emitted
            if ms_per_tok < best_ms_per_tok:
                best_ms_per_tok = ms_per_tok
                best_mode = mode
                best_width = w

    # Require at least a 5% projected speedup over plain decode before enabling speculation
    if best_ms_per_tok > verify_base_ms / 1.05:
        best_mode = "plain_decode"
        best_width = 0
        best_ms_per_tok = verify_base_ms

    return {
        "recommended_drafter": best_mode,
        "optimal_tree_width": best_width,
        "circuit_breaker_tripped": False,
        "plain_ms_per_tok": round(verify_base_ms, 3),
        "projected_ms_per_tok": round(best_ms_per_tok, 3),
        "projected_speedup": round(verify_base_ms / best_ms_per_tok, 2),
        "draft_head_recipe": "affine4 group-32 lm_head + 64K d2t vocab floor + FP16 fc/final-layer escape",
    }


def run_self_test() -> int:
    # Moderate entropy chat (e.g. 27B target ~55 ms/tok on edge GPU) -> 1-pass DFlash2 (9.75 ms) beats serial EAGLE-4 (23.8 ms @ depth 8)
    chat = advise_spec_decode(1, 8192, 0.68, draft_ms_serial=23.8, draft_ms_onepass=9.75, verify_base_ms=55.0)
    assert chat["recommended_drafter"] == "onepass_dflash2_ddtree" and chat["optimal_tree_width"] >= 8

    # Long context (131K) -> shrinks tree width compared to 4K context
    short_ctx = advise_spec_decode(1, 4096, 0.78, 16.0, 8.0, 45.0)
    long_ctx = advise_spec_decode(1, 131072, 0.78, 16.0, 8.0, 45.0)
    assert long_ctx["optimal_tree_width"] < short_ctx["optimal_tree_width"]

    # High batch (c=128) or low acceptance -> disables speculation cleanly
    high_batch = advise_spec_decode(128, 16384, 0.45, 20.0, 9.0, 25.0)
    assert high_batch["optimal_tree_width"] == 0

    # Circuit breaker trips when empirical EMA loses by >5%
    tripped = advise_spec_decode(1, 4096, 0.8, 10.0, 6.0, 14.0, ema_spec_ms_per_tok=16.0, ema_plain_ms_per_tok=14.0)
    assert tripped["circuit_breaker_tripped"] is True and tripped["optimal_tree_width"] == 0

    print("OK: spec_decode_advisor.py --self-test passed.")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="spec_decode_advisor.py",
        description="Recommend speculative drafter family, context/batch-priced tree width, and EMA circuit-breaker action.",
    )
    parser.add_argument("--batch-size", type=int, default=1, help="Active concurrent sequences B.")
    parser.add_argument("--kv-len", type=int, default=16384, help="Live KV cache length per sequence.")
    parser.add_argument("--mean-accept-rate", type=float, default=0.72, help="Per-token acceptance rate alpha in [0,1].")
    parser.add_argument("--draft-ms-serial", type=float, default=23.8, help="Serial multi-step EAGLE-4 draft latency (ms).")
    parser.add_argument("--draft-ms-onepass", type=float, default=9.75, help="1-pass DFlash2/Domino draft latency (ms).")
    parser.add_argument("--verify-base-ms", type=float, default=15.0, help="Plain BS=B 1-token target forward latency (ms).")
    parser.add_argument("--ema-spec-ms-per-tok", type=float, default=None, help="Optional live EMA ms/emitted_token.")
    parser.add_argument("--ema-plain-ms-per-tok", type=float, default=None, help="Optional baseline plain EMA ms/tok.")
    parser.add_argument("--self-test", action="store_true", help="Run built-in unit assertions and exit.")
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    try:
        out = advise_spec_decode(
            batch_size=args.batch_size,
            kv_len=args.kv_len,
            mean_accept_rate=args.mean_accept_rate,
            draft_ms_serial=args.draft_ms_serial,
            draft_ms_onepass=args.draft_ms_onepass,
            verify_base_ms=args.verify_base_ms,
            ema_spec_ms_per_tok=args.ema_spec_ms_per_tok,
            ema_plain_ms_per_tok=args.ema_plain_ms_per_tok,
        )
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
