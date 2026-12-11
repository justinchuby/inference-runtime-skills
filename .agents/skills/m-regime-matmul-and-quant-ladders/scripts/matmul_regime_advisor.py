#!/usr/bin/env python3
"""Recommend optimal M-regime kernel family, tile geometry, and activation quant path."""

from __future__ import annotations

import argparse
import json
import math
import sys
from typing import Any, Sequence


def recommend_matmul_regime(
    m: int,
    n: int,
    k: int,
    num_cus: int,
    weight_bits: float = 4.0,
    fused_act_quant: bool = False,
    eta: float = 0.5,
) -> dict[str, Any]:
    if m <= 0 or n <= 0 or k <= 0 or num_cus <= 0:
        raise ValueError(
            f"[FAIL:invalid-dimensions] m={m}, n={n}, k={k}, num_cus={num_cus}\n"
            "  What went wrong: Matrix dimensions and compute-unit count must all be positive integers.\n"
            "  How to fix:      Pass --m >= 1, --n >= 1, --k >= 1, and --num-cus >= 1."
        )
    if weight_bits <= 0 or weight_bits > 16:
        raise ValueError(
            f"[FAIL:invalid-weight-bits] weight_bits={weight_bits}\n"
            "  What went wrong: --weight-bits must lie in (0, 16].\n"
            "  How to fix:      Pass a valid bit-width such as 2, 3, 4, 6, 8, or 16."
        )

    act_crossover = 1 if fused_act_quant else 6
    w_bits_int = int(round(weight_bits))
    if weight_bits <= 4.0 and m >= 1024:
        act_path = f"W{w_bits_int}A4/A8 (compute-bound prefill M>=1024 dynamic FP4/INT8 companion quant + bsums)"
    elif weight_bits <= 8.0 and m > act_crossover:
        act_path = f"W{w_bits_int}A8 (dynamic INT8/FP8 companion quant + bsums; W4A4 banned for M<1024)"
    else:
        act_path = f"W{w_bits_int}A16 (register/SRAM weight dequant, skip act-quant launch)"

    large_bm, large_bn = 128, 128
    grid_128 = math.ceil(m / large_bm) * math.ceil(n / large_bn)
    occupancy_threshold = eta * num_cus

    if m == 1 or (m == 2 and n * k < (1 << 18)):
        regime = "Regime I: Bandwidth-Floor Vector GEMV"
        kernel_family = "qmv_fast / MMVQ / 32-col uvec4 GEMV"
        tile = (1, 64)
        split_k = 1
    elif m <= 24 and (n * k >= (1 << 18)):
        regime = "Regime II: Weight-Streaming Narrow MMA"
        kernel_family = "qmv_mma (8x8) / qmv_nax (16x16) / MMQ-few (16x8) / ESIMD DPAS"
        tile = (8 if m <= 8 else 16, 64 if n % 128 == 64 else 128)
        split_k = 1
    elif m <= 256 and grid_128 <= occupancy_threshold:
        regime = "Regime III: Tile-Starved Medium-M (Aspect Tile + Split-K)"
        bm = 16 if m <= 32 else 32
        bn = 64 if n % 128 == 64 else 128
        base_blocks = math.ceil(m / bm) * math.ceil(n / bn)
        max_sk_by_k = max(1, k // 256)
        needed_sk = max(1, math.ceil((2.0 * num_cus) / max(1, base_blocks)))
        split_k = min(4, max_sk_by_k, needed_sk)
        kernel_family = "16x128 aspect MMA / 32x32 Steel Split-K / coopmat Stream-K"
        tile = (bm, bn)
    else:
        regime = "Regime IV: Compute-Bound Large-Tile GEMM"
        bn = 64 if n % 128 == 64 else 128
        tile = (128, bn)
        split_k = 1
        kernel_family = "tcgen05 UMMA / mma.sync.block_scale / NAX matmul2d / IU8 WMMA / L2-panel GEMM"

    weight_bytes = int(k * n * (weight_bits / 8.0))
    act_bytes = m * k * 2 + m * n * 2
    arith_intensity = (2.0 * m * n * k) / max(1, weight_bytes + act_bytes)

    return {
        "m": m,
        "n": n,
        "k": k,
        "num_cus": num_cus,
        "regime": regime,
        "kernel_family": kernel_family,
        "recommended_tile_bm_bn": list(tile),
        "split_k": split_k,
        "activation_path": act_path,
        "grid_blocks_at_128x128": grid_128,
        "arithmetic_intensity_flops_per_byte": round(arith_intensity, 2),
        "calibration_note": "Verify crossover on cold-L2 multi-layer forward passes, never warm 1-layer loops.",
    }


def run_self_test() -> int:
    r1 = recommend_matmul_regime(m=1, n=4096, k=4096, num_cus=128, weight_bits=4)
    assert r1["regime"].startswith("Regime I") and "A16" in r1["activation_path"]

    r2 = recommend_matmul_regime(m=8, n=4096, k=4096, num_cus=128, weight_bits=4, fused_act_quant=False)
    assert r2["regime"].startswith("Regime II") and "A8" in r2["activation_path"]

    r3 = recommend_matmul_regime(m=32, n=4096, k=4096, num_cus=148, weight_bits=4, fused_act_quant=True)
    assert r3["regime"].startswith("Regime III") and r3["recommended_tile_bm_bn"][0] in (16, 32)

    r4 = recommend_matmul_regime(m=1024, n=4096, k=4096, num_cus=128, weight_bits=4, fused_act_quant=True)
    assert r4["regime"].startswith("Regime IV") and r4["split_k"] == 1 and "A4/A8" in r4["activation_path"]

    narrow = recommend_matmul_regime(m=64, n=192, k=4096, num_cus=64, weight_bits=4)
    assert narrow["recommended_tile_bm_bn"][1] == 64

    print("OK: matmul_regime_advisor.py --self-test passed.")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="matmul_regime_advisor.py",
        description="Recommend M-regime matmul kernel family, tile (BM, BN), Split-K, and W4A16 vs W4A4 path.",
    )
    parser.add_argument("--m", type=int, default=8, help="Token row count M (batch * seq_len).")
    parser.add_argument("--n", type=int, default=4096, help="Output column dimension N.")
    parser.add_argument("--k", type=int, default=4096, help="Reduction dimension K.")
    parser.add_argument("--num-cus", type=int, default=128, help="Physical SMs / GPU cores / Xe-cores.")
    parser.add_argument("--weight-bits", type=float, default=4.0, help="Quantized bits per weight (e.g. 2, 4, 8).")
    parser.add_argument(
        "--fused-act-quant",
        action="store_true",
        help="Set when dynamic activation quantization is fused into RMSNorm or broadcast pre-scatter.",
    )
    parser.add_argument("--self-test", action="store_true", help="Run built-in unit assertions and exit.")
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    try:
        plan = recommend_matmul_regime(
            m=args.m,
            n=args.n,
            k=args.k,
            num_cus=args.num_cus,
            weight_bits=args.weight_bits,
            fused_act_quant=args.fused_act_quant,
        )
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    print(json.dumps(plan, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
