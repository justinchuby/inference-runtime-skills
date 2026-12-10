#!/usr/bin/env python3
"""Marginal s/B KKT memory arbiter & hysteresis advisor (stdlib-only CLI).

Computes optimal physical VRAM/UMA granule allocation across ActiveKV, ExpertBank,
PrefixCache, and DraftVerify pools using diminishing marginal seconds-saved-per-byte
(s/B) curves and checks anti-thrash migration hysteresis.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys


@dataclasses.dataclass(frozen=True)
class PoolCurve:
    name: str
    max_mib: int
    base_mu_ms_per_mib: float
    decay: float  # exponential diminishing-return decay per GiB allocated

    def marginal_s_per_byte(self, allocated_mib: int) -> float:
        if allocated_mib >= self.max_mib:
            return 0.0
        gib = allocated_mib / 1024.0
        ms_per_mib = self.base_mu_ms_per_mib * math.exp(-self.decay * gib)
        return (ms_per_mib * 1e-3) / float(1024 * 1024)


def allocate_granules(
    vram_mib: int,
    active_kv_mib: int,
    granule_mib: int,
    curves: list[PoolCurve],
) -> tuple[dict[str, int], float]:
    if vram_mib <= 0:
        raise ValueError(
            f"[FAIL:invalid-vram] --vram-mib must be > 0 (got {vram_mib}). "
            "Pass physical device budget in MiB, e.g. '--vram-mib 24576'."
        )
    if granule_mib <= 0 or granule_mib > vram_mib:
        raise ValueError(
            f"[FAIL:invalid-granule] --granule-mib must be in 1..{vram_mib} (got {granule_mib}). "
            "Use 2 for CUDA/HIP VMM pages or 64 for ServingHeap slabs."
        )
    if active_kv_mib < 0 or active_kv_mib > vram_mib:
        raise ValueError(
            f"[FAIL:kv-exceeds-vram] --active-kv-mib ({active_kv_mib} MiB) exceeds --vram-mib ({vram_mib} MiB) "
            "or is negative. Reduce batch/context, enable KV quantization (k8v4/seal4), or stream cold KV tail."
        )

    alloc: dict[str, int] = {"active_kv": active_kv_mib}
    for c in curves:
        alloc[c.name] = 0

    remaining = vram_mib - active_kv_mib
    shadow_price = 0.0

    while remaining >= granule_mib:
        step = granule_mib
        best_curve: PoolCurve | None = None
        best_mu = 0.0
        for c in curves:
            if alloc[c.name] + step <= c.max_mib:
                mu = c.marginal_s_per_byte(alloc[c.name])
                if mu > best_mu:
                    best_mu = mu
                    best_curve = c
        if best_curve is None or best_mu <= 0.0:
            break
        alloc[best_curve.name] += step
        remaining -= step
        shadow_price = best_mu

    alloc["unallocated_headroom"] = remaining
    return alloc, shadow_price


def check_hysteresis(
    mu_in_s_per_b: float,
    mu_out_s_per_b: float,
    granule_mib: int,
    horizon_steps: int,
    pcie_gbps: float,
    remap_us: float = 35.0,
) -> tuple[bool, float, float]:
    granule_bytes = granule_mib * 1024 * 1024
    mig_cost_s = (remap_us * 1e-6) + (granule_bytes / (pcie_gbps * 1e9))
    net_gain_s = (mu_in_s_per_b - mu_out_s_per_b) * granule_bytes * horizon_steps
    return net_gain_s > mig_cost_s, net_gain_s, mig_cost_s


def run_self_test() -> int:
    curves = [
        PoolCurve("expert_bank", max_mib=16384, base_mu_ms_per_mib=0.85, decay=0.14),
        PoolCurve("prefix_cache", max_mib=8192, base_mu_ms_per_mib=0.55, decay=0.22),
        PoolCurve("draft_verify", max_mib=1024, base_mu_ms_per_mib=1.10, decay=0.60),
    ]
    short_alloc, _ = allocate_granules(24576, active_kv_mib=2048, granule_mib=64, curves=curves)
    long_alloc, _ = allocate_granules(24576, active_kv_mib=12288, granule_mib=64, curves=curves)
    assert sum(short_alloc.values()) == 24576
    assert sum(long_alloc.values()) == 24576
    assert short_alloc["expert_bank"] > long_alloc["expert_bank"], "Growing KV must reclaim cold expert slabs"
    assert short_alloc["draft_verify"] > 0

    should_mig, gain_s, cost_s = check_hysteresis(
        mu_in_s_per_b=8e-10, mu_out_s_per_b=1e-10, granule_mib=2, horizon_steps=32, pcie_gbps=32.0
    )
    assert should_mig and gain_s > cost_s
    no_mig, _, _ = check_hysteresis(
        mu_in_s_per_b=1.01e-10, mu_out_s_per_b=1.00e-10, granule_mib=64, horizon_steps=2, pcie_gbps=16.0
    )
    assert not no_mig, "Hysteresis gate must block tiny 2-step thrash migrations"
    print("OK: memory_arbiter_advisor.py --self-test passed.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="memory_arbiter_advisor.py",
        description="Compute KKT marginal s/B VRAM slab splits and migration hysteresis across KV, MoE, and Prefix pools.",
    )
    p.add_argument("--vram-mib", type=int, default=24576, help="Total physical VRAM/UMA budget in MiB (default: 24576).")
    p.add_argument("--active-kv-mib", type=int, default=4096, help="Observed live + turn-reserve KV demand in MiB.")
    p.add_argument("--granule-mib", type=int, default=64, help="Physical remap granule in MiB (2 for VMM, 64 for Heap).")
    p.add_argument("--expert-max-mib", type=int, default=16384, help="Cold/warm MoE expert bank capacity in MiB.")
    p.add_argument("--prefix-max-mib", type=int, default=8192, help="Max useful prefix-cache footprint in MiB.")
    p.add_argument("--draft-max-mib", type=int, default=1024, help="Speculative drafter + tree buffer footprint in MiB.")
    p.add_argument("--horizon-steps", type=int, default=32, help="Hysteresis amortization horizon H in decode steps.")
    p.add_argument("--pcie-gbps", type=float, default=32.0, help="Host-to-device fill bandwidth in GB/s.")
    p.add_argument("--json", action="store_true", help="Emit machine-readable JSON allocation report.")
    p.add_argument("--self-test", action="store_true", help="Run built-in KKT & hysteresis unit checks.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.self_test:
        return run_self_test()

    curves = [
        PoolCurve("expert_bank", max_mib=args.expert_max_mib, base_mu_ms_per_mib=0.85, decay=0.14),
        PoolCurve("prefix_cache", max_mib=args.prefix_max_mib, base_mu_ms_per_mib=0.55, decay=0.22),
        PoolCurve("draft_verify", max_mib=args.draft_max_mib, base_mu_ms_per_mib=1.10, decay=0.60),
    ]
    try:
        alloc, shadow_lambda = allocate_granules(
            vram_mib=args.vram_mib,
            active_kv_mib=args.active_kv_mib,
            granule_mib=args.granule_mib,
            curves=curves,
        )
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    mig_ok, gain_s, cost_s = check_hysteresis(
        mu_in_s_per_b=shadow_lambda * 2.0,
        mu_out_s_per_b=shadow_lambda,
        granule_mib=args.granule_mib,
        horizon_steps=args.horizon_steps,
        pcie_gbps=args.pcie_gbps,
    )
    report = {
        "vram_mib": args.vram_mib,
        "granule_mib": args.granule_mib,
        "allocation_mib": alloc,
        "equilibrium_shadow_price_s_per_byte": shadow_lambda,
        "hysteresis_2x_spike_migrates": mig_ok,
        "migration_cost_ms": round(cost_s * 1e3, 3),
        "sample_2x_gain_ms": round(gain_s * 1e3, 3),
    }
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"KKT Memory Arbiter Split ({args.vram_mib} MiB total, {args.granule_mib} MiB granules):")
        for k, v in alloc.items():
            print(f"  - {k:22s}: {v:6d} MiB")
        print(f"  Equilibrium shadow price lambda*: {shadow_lambda:.3e} s/B")
        print(
            f"  Hysteresis (H={args.horizon_steps} steps, {args.pcie_gbps} GB/s): "
            f"cost={cost_s*1e3:.2f} ms, 2x-bid gain={gain_s*1e3:.2f} ms -> migrate={mig_ok}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
