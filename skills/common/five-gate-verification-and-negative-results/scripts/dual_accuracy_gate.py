#!/usr/bin/env python3
"""Gate 3 Dual Accuracy & Router-Flip Diagnostic Validator (Cosine Similarity + L2 Norm Ratio)."""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
from typing import Any, Sequence

PRESETS: dict[str, tuple[float, float]] = {
    "lossless": (0.9995, 0.005),
    "quantized": (0.9950, 0.020),
    "aggressive_lowbit": (0.9900, 0.035),
}


def flatten_floats(data: Any) -> list[float]:
    out: list[float] = []
    if isinstance(data, (int, float)):
        out.append(float(data))
    elif isinstance(data, list):
        for item in data:
            out.extend(flatten_floats(item))
    elif isinstance(data, dict) and "values" in data:
        out.extend(flatten_floats(data["values"]))
    else:
        raise ValueError(
            f"[FAIL:invalid-tensor-json] Unsupported JSON element type: {type(data).__name__}\n"
            "  What went wrong: Expected nested numeric lists or {'values': [...]}.\n"
            "  How to fix:      Export reference and candidate tensors as JSON float arrays."
        )
    return out


def evaluate_dual_gate(
    ref: Sequence[float],
    cand: Sequence[float],
    min_cosine: float = 0.9950,
    max_norm_dev: float = 0.020,
) -> dict[str, Any]:
    if len(ref) != len(cand) or len(ref) == 0:
        raise ValueError(
            f"[FAIL:shape-mismatch] len(ref)={len(ref)}, len(cand)={len(cand)}\n"
            "  What went wrong: Reference and candidate vectors must be non-empty and have identical element counts.\n"
            "  How to fix:      Dump hidden states at the exact same token slice and shape before running dual_accuracy_gate.py."
        )

    has_nan_inf = any(not math.isfinite(x) for x in cand) or any(not math.isfinite(x) for x in ref)
    if has_nan_inf:
        return {
            "passed": False,
            "reason": "Non-finite (NaN/Inf) value detected (check GDN/Mamba fill(0) reset, padded verify tree mask, or FP16 65504 overflow).",
            "cosine_similarity": None,
            "norm_ratio": None,
            "max_abs_diff": None,
        }

    dot = sum(a * b for a, b in zip(ref, cand))
    norm_ref = math.sqrt(sum(a * a for a in ref))
    norm_cand = math.sqrt(sum(b * b for b in cand))
    max_abs = max(abs(a - b) for a, b in zip(ref, cand))

    if norm_ref == 0.0 or norm_cand == 0.0:
        passed = norm_ref == norm_cand
        return {
            "passed": passed,
            "cosine_similarity": 1.0 if passed else 0.0,
            "norm_ratio": 1.0 if passed else 0.0,
            "max_abs_diff": max_abs,
            "reason": "Zero-norm vector match." if passed else "One vector collapsed to all-zeros.",
        }

    cosine = dot / (norm_ref * norm_cand)
    norm_ratio = norm_cand / norm_ref
    cos_ok = cosine >= min_cosine
    norm_ok = (1.0 - max_norm_dev) <= norm_ratio <= (1.0 + max_norm_dev)
    passed = cos_ok and norm_ok

    diagnosis = "PASS: Both directional cosine and scale norm-ratio gates satisfied."
    if cos_ok and not norm_ok:
        diagnosis = (
            f"FAIL (scale drift invisible to cosine!): cosine={cosine:.6f} >= {min_cosine}, "
            f"but norm_ratio={norm_ratio:.6f} outside [{1.0 - max_norm_dev:.4f}, {1.0 + max_norm_dev:.4f}]. "
            "Check post-MMA scale factor, Hadamard 1/sqrt(2) folding, or missing RMSNorm weight."
        )
    elif not cos_ok:
        diagnosis = (
            f"FAIL (directional divergence): cosine={cosine:.6f} < {min_cosine} (norm_ratio={norm_ratio:.6f}). "
            "If KV/state cosine > 0.991 before MoE, inspect MoE router boundary flips or non-deterministic FP16 atomicAdd."
        )

    return {
        "passed": passed,
        "cosine_similarity": round(cosine, 7),
        "norm_ratio": round(norm_ratio, 7),
        "max_abs_diff": round(max_abs, 7),
        "thresholds": {"min_cosine": min_cosine, "norm_ratio_range": [round(1.0 - max_norm_dev, 5), round(1.0 + max_norm_dev, 5)]},
        "diagnosis": diagnosis,
    }


def run_self_test() -> int:
    ref = [0.5, -1.2, 2.3, 0.8, -0.4, 1.7]
    cand_ok = [x * 1.002 for x in ref]
    res_ok = evaluate_dual_gate(ref, cand_ok, *PRESETS["lossless"])
    assert res_ok["passed"] is True

    # Crucial test: pure 2.0x scaling has cosine == 1.0000000, MUST fail norm_ratio!
    cand_scaled = [x * 2.0 for x in ref]
    res_scaled = evaluate_dual_gate(ref, cand_scaled, *PRESETS["quantized"])
    assert res_scaled["cosine_similarity"] > 0.999999 and res_scaled["passed"] is False
    assert "scale drift" in res_scaled["diagnosis"]

    # NaN detection
    res_nan = evaluate_dual_gate(ref, [0.5, float("nan"), 2.3, 0.8, -0.4, 1.7])
    assert res_nan["passed"] is False

    print("OK: dual_accuracy_gate.py --self-test passed.")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="dual_accuracy_gate.py",
        description="Run Gate 3 Dual Accuracy Verification (Cosine Similarity + L2 Norm Ratio) on JSON tensor dumps.",
    )
    parser.add_argument("--ref-json", type=pathlib.Path, default=None, help="Path to reference tensor JSON file.")
    parser.add_argument("--cand-json", type=pathlib.Path, default=None, help="Path to candidate tensor JSON file.")
    parser.add_argument(
        "--mode",
        choices=tuple(PRESETS.keys()),
        default="quantized",
        help="Preset accuracy thresholds (lossless, quantized, aggressive_lowbit).",
    )
    parser.add_argument("--min-cosine", type=float, default=None, help="Override minimum cosine similarity.")
    parser.add_argument("--max-norm-dev", type=float, default=None, help="Override max |norm_ratio - 1.0|.")
    parser.add_argument("--self-test", action="store_true", help="Run built-in unit assertions and exit.")
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    if args.ref_json is None or args.cand_json is None:
        print(
            "[FAIL:missing-inputs] dual_accuracy_gate.py\n"
            "  What went wrong: Both --ref-json and --cand-json are required unless --self-test is passed.\n"
            "  Context:         ref_json=%r, cand_json=%r\n"
            "  How to fix:      Pass '--ref-json ref.json --cand-json cand.json' or '--self-test'."
            % (str(args.ref_json), str(args.cand_json)),
            file=sys.stderr,
        )
        return 2

    try:
        ref_vals = flatten_floats(json.loads(args.ref_json.read_text(encoding="utf-8")))
        cand_vals = flatten_floats(json.loads(args.cand_json.read_text(encoding="utf-8")))
        default_cos, default_norm = PRESETS[args.mode]
        report = evaluate_dual_gate(
            ref_vals,
            cand_vals,
            min_cosine=args.min_cosine if args.min_cosine is not None else default_cos,
            max_norm_dev=args.max_norm_dev if args.max_norm_dev is not None else default_norm,
        )
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2

    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
