#!/usr/bin/env python3
"""Size a version-1 inference workload ledger and bound useful tokens per second."""

import argparse
import copy
import json
import math
import sys
from pathlib import Path


PHASES = ("startup_repack", "chunked_prefill", "tree_decode", "multimodal_encode")
EXTRAS = ("repack_bytes", "activation_bytes", "workspace_bytes", "staging_bytes", "reserve_bytes")
STATE_KINDS = ("global", "swa", "mla", "shared_kv", "gdn")
SOURCES = ("assumed", "measured", "mixed")
MAX_INPUT = 2**63 - 1


class BudgetError(ValueError):
    pass


def fail(path, problem, remedy):
    raise BudgetError(f"{path}: {problem}; {remedy}")


def at(obj, key, path):
    if key not in obj:
        fail(f"{path}.{key}", "missing input", "measure or explicitly estimate it; use 0 only for known absence")
    return obj[key]


def mapping(value, path):
    if not isinstance(value, dict):
        fail(path, "expected an object", "supply named JSON fields")
    return value


def sequence(obj, key, path):
    value = at(obj, key, path)
    if not isinstance(value, list):
        fail(f"{path}.{key}", "expected an array", "use [] only when the component is absent")
    return value


def integer(obj, key, path, minimum=0):
    value = at(obj, key, path)
    if type(value) is not int or not minimum <= value <= MAX_INPUT:
        fail(f"{path}.{key}", f"expected integer {minimum}..{MAX_INPUT}", "use raw bytes/counts, not GB or strings")
    return value


def real(obj, key, path, zero=False):
    value = at(obj, key, path)
    if type(value) not in (int, float) or not (value == 0 and zero or 1e-100 <= value <= MAX_INPUT):
        allowed = "a finite positive number (0 for absent serial time)" if zero else "a finite positive number"
        fail(f"{path}.{key}", "out of range", f"use {allowed} in the named units")
    return value


def choice(obj, key, path, choices):
    value = at(obj, key, path)
    if value not in choices:
        fail(f"{path}.{key}", f"unsupported value {value!r}", f"choose {', '.join(choices)}")
    return value


def unique_name(obj, key, path, seen):
    value = at(obj, key, path)
    if not isinstance(value, str) or not value.strip() or value in seen:
        fail(f"{path}.{key}", f"invalid or duplicate name {value!r}", "name each physical allocation or tier once")
    seen.add(value)
    return value


def round_up(n, multiple):
    return ((n + multiple - 1) // multiple) * multiple


def units(n):
    return {"bytes": n, "GB": n / 10**9, "GiB": n / 2**30}


def resident_weights(tier, path):
    allocations, seen = {}, set()
    for i, entry in enumerate(sequence(tier, "weights", path)):
        here = f"{path}.weights[{i}]"
        weight = mapping(entry, here)
        name = unique_name(weight, "id", here, seen)
        cols = integer(weight, "cols", here, 1)
        block = integer(weight, "block_elements", here, 1)
        packed = integer(weight, "block_bytes", here, 1)
        alignment = integer(weight, "row_alignment_bytes", here, 1)
        row_bytes = round_up(round_up(cols, block) // block * packed, alignment)
        size = row_bytes * integer(weight, "rows", here, 1) + integer(weight, "metadata_bytes", here)
        allocations[name] = size * integer(weight, "copies", here, 1)
    return allocations


def state_bytes(entries, path):
    totals = dict.fromkeys(STATE_KINDS, 0)
    seen = set()
    for i, entry in enumerate(entries):
        here = f"{path}.state[{i}]"
        state = mapping(entry, here)
        unique_name(state, "id", here, seen)
        kind = choice(state, "kind", here, STATE_KINDS)
        layers = integer(state, "allocations", here, 1)
        aux = integer(state, "aux_bytes_per_allocation", here)
        if kind == "gdn":
            size = (
                (integer(state, "matrix_bytes", here) + integer(state, "tap_bytes", here))
                * integer(state, "banks", here, 1) * integer(state, "live_sequences", here)
            )
        else:
            row_bytes = integer(state, "row_bytes", here, 1)
            page_rows = integer(state, "page_rows", here, 1)
            rows = 0
            for j, entry in enumerate(sequence(state, "ranges", here)):
                loc = f"{here}.ranges[{j}]"
                span = mapping(entry, loc)
                committed = integer(span, "committed_rows", loc)
                provisional = integer(span, "provisional_rows", loc)
                if kind == "swa":
                    sinks = integer(span, "sink_rows", loc)
                    if sinks > committed:
                        fail(loc, "sink_rows exceeds committed_rows", "count sinks as a subset of committed rows")
                    committed = sinks + min(committed - sinks, integer(state, "window_rows", here, 1))
                rows += round_up(committed + provisional, page_rows) * integer(span, "copies", loc, 1)
            size = rows * row_bytes
        totals[kind] += layers * (size + aux)
    return totals


def expert_traffic(entry, path):
    bank = mapping(entry, path)
    experts = integer(bank, "experts", path, 1)
    k = integer(bank, "top_k", path, 1)
    m = integer(bank, "rows", path, 1)
    if k > experts:
        fail(path, "top_k exceeds expert count", "use the routed expert count, excluding shared experts")
    mode = choice(bank, "mode", path, ("observed", "uniform"))
    expected = experts if k == experts else -experts * math.expm1(m * math.log1p(-k / experts))
    expected = min(experts, max(k, expected))
    if mode == "observed":
        unique = integer(bank, "unique_experts", path, k)
        if unique > min(experts, k * m):
            fail(path, "unique_experts exceeds possible routes", "count distinct IDs for this bank and step")
    else:
        unique = expected
    byte_count = unique * integer(bank, "bytes_per_expert", path, 1) * integer(bank, "bank_copies", path, 1)
    return {"mode": mode, "uniform_expected_unique": expected, "unique_used": unique, "traffic": units(byte_count)}


def roofline(spec, path):
    source = choice(spec, "source", path, SOURCES)
    banks = [expert_traffic(entry, f"{path}.expert_banks[{i}]")
             for i, entry in enumerate(sequence(spec, "expert_banks", path))]
    if source == "measured" and any(bank["mode"] == "uniform" for bank in banks):
        fail(path, "uniform union is not measured", "label source assumed or mixed, or provide observed unions")
    active = integer(spec, "base_weight_read_bytes", path) + sum(bank["traffic"]["bytes"] for bank in banks)
    traffic = active + integer(spec, "other_read_write_bytes", path)
    ops = integer(spec, "ops", path)
    if not traffic and not ops:
        fail(path, "both traffic and operations are zero", "supply the cost of the same step as useful_tokens")
    bandwidth = real(spec, "bandwidth_bytes_s", path)
    compute = real(spec, "compute_ops_s", path)
    tokens = real(spec, "useful_tokens", path)
    serial = real(spec, "serial_seconds", path, zero=True)
    baseline = real(spec, "baseline_tok_s", path)
    target = real(spec, "target_speedup", path)
    memory_time, math_time = traffic / bandwidth, ops / compute
    floor = max(memory_time, math_time) + serial
    ceiling = tokens / floor
    target_rate = baseline * target
    return {
        "source": source, "expert_banks": banks, "active_weight_traffic": units(active),
        "total_step_traffic": units(traffic), "ops": ops, "useful_tokens": tokens,
        "memory_seconds": memory_time, "compute_seconds": math_time, "serial_seconds": serial,
        "step_floor_seconds": floor, "tok_s_ceiling": ceiling, "speedup_ceiling": ceiling / baseline,
        "target_tok_s": target_rate, "verdict": "target_exceeds_roof" if ceiling < target_rate else "target_not_ruled_out",
        "limiter": "bandwidth" if memory_time > math_time else ("compute" if math_time > memory_time else "tie"),
    }


def budget(spec):
    spec = mapping(spec, "input")
    if integer(spec, "version", "input", 1) != 1:
        fail("input.version", "unsupported version", "export a version-1 workload ledger")
    container = integer(spec, "container_bytes", "input")
    tiers = {}
    seen = set()
    for i, entry in enumerate(sequence(spec, "tiers", "input")):
        path = f"input.tiers[{i}]"
        tier = mapping(entry, path)
        name = unique_name(tier, "name", path, seen)
        cap = integer(tier, "budget_bytes", path, 1)
        weights = resident_weights(tier, path)
        phase_specs = mapping(at(tier, "phases", path), f"{path}.phases")
        if set(phase_specs) != set(PHASES):
            fail(f"{path}.phases", "missing or unknown phase", f"provide exactly {', '.join(PHASES)}")
        phases = {}
        for phase in PHASES:
            loc = f"{path}.phases.{phase}"
            data = mapping(phase_specs[phase], loc)
            source = choice(data, "source", loc, SOURCES)
            ids = sequence(data, "resident_ids", loc)
            if any(not isinstance(ident, str) or ident not in weights for ident in ids) or len(set(ids)) != len(ids):
                fail(f"{loc}.resident_ids", "unknown or duplicate allocation ID", "list each overlapping resident weight allocation once")
            resident = sum(weights[ident] for ident in ids)
            state = state_bytes(sequence(data, "state", loc), loc)
            extras = {key: integer(data, key, loc) for key in EXTRAS}
            total = resident + sum(state.values()) + sum(extras.values())
            roof = at(data, "roofline", loc)
            phases[phase] = {
                "source": source, "resident_weights": units(resident),
                "state": {key: units(n) for key, n in state.items()},
                "extras": {key: units(n) for key, n in extras.items()},
                "total": units(total), "headroom": units(cap - total),
                "roofline": None if roof is None else roofline(mapping(roof, f"{loc}.roofline"), f"{loc}.roofline"),
            }
        peak = max(phases, key=lambda phase: phases[phase]["total"]["bytes"])
        headroom = phases[peak]["headroom"]["bytes"]
        tiers[name] = {
            "budget": units(cap), "weight_allocations": {key: units(n) for key, n in weights.items()},
            "peak_phase": peak, "phases": phases,
            "capacity_verdict": "over_budget" if headroom < 0 else ("at_budget" if headroom == 0 else "within_budget"),
        }
    if not tiers:
        fail("input.tiers", "no memory tiers", "declare at least one usable physical budget")
    return {"version": 1, "container": units(container), "tiers": tiers}


def reject_constant(value):
    fail("input JSON", f"nonfinite number {value}", "replace it with a measured or labeled finite estimate")


def unique_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            fail("input JSON", f"duplicate key {key!r}", "export each field exactly once")
        result[key] = value
    return result


def self_test():
    empty = dict(source="assumed", resident_ids=["tied"], state=[], roofline=None, **dict.fromkeys(EXTRAS, 0))
    phases = {name: copy.deepcopy(empty) for name in PHASES}
    phases["startup_repack"]["repack_bytes"] = 512
    tree = phases["tree_decode"]
    span = dict(committed_rows=9, provisional_rows=1, copies=1)
    common = dict(allocations=1, aux_bytes_per_allocation=0, row_bytes=4, page_rows=4, ranges=[span])
    tree["state"] = [
        dict(id="global", kind="global", **common),
        dict(id="swa", kind="swa", window_rows=4, **{**common, "ranges": [{**span, "sink_rows": 1}]}),
        dict(id="mla", kind="mla", **{**common, "row_bytes": 2}),
        dict(id="shared", kind="shared_kv", **common),
        dict(id="delta", kind="gdn", allocations=2, aux_bytes_per_allocation=4, live_sequences=1,
             matrix_bytes=64, tap_bytes=8, banks=2),
    ]
    bank = dict(mode="observed", experts=8, top_k=2, rows=2, unique_experts=3, bytes_per_expert=50, bank_copies=1)
    tree["roofline"] = dict(source="assumed", base_weight_read_bytes=100, other_read_write_bytes=50,
                            expert_banks=[bank], ops=30, bandwidth_bytes_s=300, compute_ops_s=60,
                            serial_seconds=0, useful_tokens=2, baseline_tok_s=1, target_speedup=3)
    manifest = dict(version=1, container_bytes=1024, tiers=[
        dict(name="uma", budget_bytes=512, phases=phases, weights=[
            dict(id="tied", rows=2, cols=9, block_elements=8, block_bytes=5, row_alignment_bytes=8,
                 metadata_bytes=4, copies=1),
        ]),
    ])
    outcome = budget(manifest)
    tier = outcome["tiers"]["uma"]
    assert outcome["container"]["bytes"] == 1024 and tier["weight_allocations"]["tied"]["bytes"] == 36
    peak = tier["phases"]["startup_repack"]
    assert tier["peak_phase"] == "startup_repack" and peak["headroom"]["bytes"] == -36
    assert tier["capacity_verdict"] == "over_budget" and peak["total"]["GiB"] == 548 / 2**30
    result = tier["phases"]["tree_decode"]
    assert [result["state"][k]["bytes"] for k in STATE_KINDS] == [48, 32, 24, 48, 296]
    assert result["total"]["bytes"] == 484
    roof = result["roofline"]
    assert roof["active_weight_traffic"]["bytes"] == 250 and roof["tok_s_ceiling"] == 2
    assert roof["verdict"] == "target_exceeds_roof"
    assert math.isclose(expert_traffic({**bank, "mode": "uniform"}, "fixture")["unique_used"], 3.5)
    tree["roofline"].update(ops=120, serial_seconds=0.5, target_speedup=0.8)
    compute = budget(manifest)["tiers"]["uma"]["phases"]["tree_decode"]["roofline"]
    assert compute["limiter"] == "compute" and compute["tok_s_ceiling"] == 0.8
    assert compute["verdict"] == "target_not_ruled_out"
    del phases["startup_repack"]["reserve_bytes"]
    try:
        budget(manifest)
    except BudgetError as error:
        assert "startup_repack.reserve_bytes" in str(error)
    else:
        raise AssertionError("unknown runtime reserve was treated as zero")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", nargs="?", type=Path, help="Version-1 JSON ledger (raw bytes, counts and seconds).")
    parser.add_argument("--json", action="store_true", help="Emit the full machine-readable tier and phase receipt.")
    parser.add_argument("--self-test", action="store_true", help="Run deterministic CPU-only sizing checks.")
    args = parser.parse_args(argv)
    if args.self_test:
        self_test()
        print("PASS: weight and page rounding, state kinds, phase peak, union and both roofline branches")
        return 0
    if args.manifest is None:
        parser.error("[FAIL:usage] supply a manifest or use --self-test")
    try:
        spec = json.loads(args.manifest.read_text(encoding="utf-8"), object_pairs_hook=unique_fields,
                          parse_constant=reject_constant)
        result = budget(spec)
    except (OSError, ValueError, RecursionError) as error:
        print(f"[FAIL:invalid-ledger] {args.manifest}: {error}. Check the version-1 schema and raw units.", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        print(f"Container: {result['container']['bytes']:,} B")
        for name, tier in result["tiers"].items():
            peak = tier["phases"][tier["peak_phase"]]["total"]
            print(f"{name}: {tier['capacity_verdict']} at {tier['peak_phase']} "
                  f"({peak['GB']:.6g} GB / {peak['GiB']:.6g} GiB)")
            for phase, receipt in tier["phases"].items():
                roof = receipt["roofline"]
                if roof:
                    print(f"  {phase}: {roof['tok_s_ceiling']:.6g} tok/s ceiling ({roof['limiter']}, "
                          f"{roof['source']}), {roof['verdict']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
