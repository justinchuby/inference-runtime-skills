#!/usr/bin/env python3
"""Choose an exact minimum-loss mixed checkpoint under a byte cap and advise MoE coverage."""

import argparse
import csv
import itertools
import json
import math
import re
import sys
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

GIB = 2**30
DECIMAL = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE]([+-]?[0-9]+))?")


@dataclass(frozen=True)
class Option:
    format: str
    size: int
    loss: Fraction


@dataclass(frozen=True)
class State:
    loss: Fraction
    option: Option | None = None
    previous: "State | None" = None


class ArgumentParser(argparse.ArgumentParser):
    def error(self, message):
        self.print_usage(sys.stderr)
        self.exit(2, f"[FAIL:bpw-arguments] {message}. See --help for valid arguments.\n")


def decimal_value(text, field):
    match = DECIMAL.fullmatch(text)
    if not match or len(text) > 80 or abs(int(match[1] or "0")) > 100:
        raise ValueError(f"{field} must be a finite decimal with at most 80 characters and exponent magnitude <= 100")
    return Fraction(text)


def integer(text, field, minimum):
    if len(text) > 30 or not text.isascii() or not text.isdecimal() or int(text) < minimum:
        raise ValueError(f"{field} must be a decimal integer >= {minimum}")
    return int(text)


def csv_rows(path, fields, optional=frozenset()):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        header = reader.fieldnames or []
        if len(set(header)) != len(header) or not fields <= set(header) <= fields | optional:
            raise ValueError(f"{path}: expected CSV columns {', '.join(sorted(fields))}"
                             + (f"; optional: {', '.join(sorted(optional))}" if optional else ""))
        for row in reader:
            where = f"{path}:{reader.line_num}"
            if None in row or None in row.values():
                raise ValueError(f"{where}: row field count does not match the header")
            yield where, {key: value.strip() for key, value in row.items()}


def load_catalog(path):
    tensors = {}
    seen = set()
    for where, row in csv_rows(path, {"tensor", "weights", "format", "bytes", "loss"}):
        tensor, fmt = row["tensor"], row["format"]
        if not tensor or not fmt or (tensor, fmt) in seen:
            raise ValueError(f"{where}: tensor and format must be nonempty; provide one row per (tensor, format)")
        seen.add((tensor, fmt))
        count = integer(row["weights"], f"{where} weights", 1)
        size = integer(row["bytes"], f"{where} bytes", 1)
        loss = decimal_value(row["loss"], f"{where} loss")
        if loss < 0:
            raise ValueError(f"{where}: loss must be nonnegative and comparable across tensors")
        weights, options = tensors.setdefault(tensor, (count, []))
        if count != weights:
            raise ValueError(f"{where}: inconsistent logical weight count for {tensor!r}")
        options.append(Option(fmt, size, loss))
    if not tensors:
        raise ValueError(f"{path}: catalog is empty; provide at least one tensor with a supported format")
    return dict(sorted(tensors.items()))


def pareto_options(options):
    frontier = []
    for item in sorted(options, key=lambda x: (x.size, x.loss, x.format)):
        if not frontier or item.loss < frontier[-1].loss:
            frontier.append(item)
    return frontier


def lagrange_bound(frontiers, capacity):
    """Return a certified lower loss bound for the discrete cap, not a discrete optimum."""
    def at(price):
        chosen = [min(opts, key=lambda o: (o.loss + price * o.size, o.size)) for opts in frontiers]
        size, loss = sum(o.size for o in chosen), sum(o.loss for o in chosen)
        return size, loss + price * (size - capacity)

    lo = Fraction(0)
    size, best = at(lo)
    if size <= capacity:
        return best
    # At this price every strictly larger option loses to the smallest byte option.
    hi = 1 + max(opts[0].loss for opts in frontiers)
    for _ in range(32):
        price = (lo + hi) / 2
        size, bound = at(price)
        best = max(best, bound)
        if size <= capacity:
            hi = price
        else:
            lo = price
    return best


def exact_mix(frontiers, capacity, max_states):
    minimum_remaining = sum(options[0].size for options in frontiers)
    states = {0: State(Fraction(0))}
    for group, options in enumerate(frontiers, 1):
        minimum_remaining -= options[0].size
        candidates = {}
        for size, state in states.items():
            for option in options:
                used = size + option.size
                if used + minimum_remaining > capacity:
                    break
                loss = state.loss + option.loss
                if used not in candidates or loss < candidates[used].loss:
                    candidates[used] = State(loss, option, state)
                if len(candidates) > max_states:
                    raise ValueError(f"exact search exceeded {max_states} candidate states at tensor {group}; "
                                     "increase --max-states or reduce the catalog; no heuristic result was returned")
        states = {}
        for used, state in sorted(candidates.items()):
            if not states or state.loss < next(reversed(states.values())).loss:
                states[used] = state
    used, state = min(states.items(), key=lambda pair: (pair[1].loss, pair[0]))
    loss = state.loss
    selected = []
    while state.option is not None:
        selected.append(state.option)
        state = state.previous
    return used, loss, list(reversed(selected))


def best_uniform(groups, capacity):
    indexes = [{o.format: o for o in opts} for opts in groups]
    best = None
    for fmt in sorted(set.intersection(*(set(index) for index in indexes))):
        picks = [index[fmt] for index in indexes]
        size = sum(o.size for o in picks)
        if size <= capacity:
            result = sum(o.loss for o in picks), size, fmt
            if best is None or result < best:
                best = result
    return best


def plan(tensors, capacity, fixed, max_states):
    groups = [options for _, options in tensors.values()]
    frontiers = [pareto_options(options) for options in groups]
    minimum = fixed + sum(opts[0].size for opts in frontiers)
    if capacity < minimum:
        raise ValueError(f"cap is {capacity} bytes, but the minimum packed size is {minimum} bytes; "
                         "raise the cap or supply smaller supported formats")
    bound = lagrange_bound(frontiers, capacity - fixed)
    used, loss, picks = exact_mix(frontiers, capacity - fixed, max_states)
    uniform = best_uniform(groups, capacity - fixed)
    weights = sum(weights for weights, _ in tensors.values())
    return {
        "budget_bytes": capacity, "fixed_bytes": fixed, "packed_bytes": used + fixed,
        "slack_bytes": capacity - used - fixed, "logical_weights": weights,
        "actual_bpw_exact": str(Fraction(8 * (used + fixed), weights)),
        "loss_exact": str(loss), "lagrange_lower_bound_exact": str(bound),
        "best_uniform": ({"format": uniform[2], "bytes": uniform[1] + fixed, "loss_exact": str(uniform[0]),
                          "loss_saved_by_mix_exact": str(uniform[0] - loss)} if uniform else None),
        "assignments": [{"tensor": name, "format": option.format, "bytes": option.size,
                         "loss_exact": str(option.loss)} for name, option in zip(tensors, picks)],
    }


def expert_advice(name, width, observed, probability, quota_multiplier, confidence):
    target = math.ceil(quota_multiplier * width)
    if observed == 0:
        action = "collect natural routes; until then retain a protected format or independently validate a fallback"
    elif observed < width:
        action = "rank-deficient by count: collect routes; sweep positive diagonal damping or protect the tensor"
    else:
        action = "check empirical rank and conditioning; sweep positive diagonal damping and qualify on holdout"
    if probability is not None and not 0 <= probability <= 1:
        raise ValueError(f"{name}: route_probability must be in [0, 1]")
    first_hit = expected_quota = None
    if probability:
        if probability == 1:
            first_hit = 1
        else:
            log_miss = (math.log1p(-float(probability)) if probability <= Fraction(1, 2)
                        else math.log(float(1 - probability)))
            log_target = (math.log1p(-float(confidence)) if confidence <= Fraction(1, 2)
                          else math.log(float(1 - confidence)))
            first_hit = math.ceil(log_target / log_miss)
        expected_quota = math.ceil(Fraction(target, 1) / probability)
    return {
        "expert": name, "d_in": width, "observed_tokens": observed,
        "rank_upper_bound": min(width, observed), "target_routed_tokens": target,
        "token_deficit": max(0, target - observed), "action": action,
        "route_probability_exact": str(probability) if probability is not None else None,
        "input_tokens_for_one_hit_approx": first_hit, "input_tokens_for_quota_in_expectation": expected_quota,
    }


def load_experts(path, multiplier, confidence):
    result = []
    names = set()
    for where, row in csv_rows(path, {"expert", "d_in", "observed_tokens"}, {"route_probability"}):
        name = row["expert"]
        if not name or name in names:
            raise ValueError(f"{where}: provide a nonempty, unique expert ID (include layer in the ID)")
        names.add(name)
        probability = row.get("route_probability", "")
        result.append(expert_advice(name, integer(row["d_in"], f"{where} d_in", 1),
                                    integer(row["observed_tokens"], f"{where} observed_tokens", 0),
                                    decimal_value(probability, f"{where} route_probability") if probability else None,
                                    multiplier, confidence))
    if not result:
        raise ValueError(f"{path}: expert CSV is empty; add per-layer expert counts")
    return result


def budget_bytes(bpw, max_gib, weights):
    target = decimal_value(bpw if bpw is not None else max_gib, "budget")
    if target <= 0:
        raise ValueError("budget must be positive; supply --bpw or --max-gib in the correct units")
    return math.floor(target * weights / 8 if bpw is not None else target * GIB)


def self_test():
    def sample_options(cheap, expensive, size):
        return [Option("low", 3, Fraction(cheap)), Option("high", size, Fraction(expensive))]

    tensors = {"a": (8, sample_options(7, 0, 6)), "b": (8, sample_options(4, 0, 5))}
    # B-only is optimal at 9 bytes but is not selected by any Lagrange price.
    for cap in range(7, 13):
        result = plan(tensors, cap, 1, 100)
        allowed = [(sum(o.loss for o in picks), 1 + sum(o.size for o in picks))
                   for picks in itertools.product(*(opts for _, opts in tensors.values()))
                   if 1 + sum(o.size for o in picks) <= cap]
        if (Fraction(result["loss_exact"]), result["packed_bytes"]) != min(allowed):
            raise ValueError(f"DP differed from exhaustive search at cap {cap}")
        if not 0 <= Fraction(result["lagrange_lower_bound_exact"]) <= min(allowed)[0]:
            raise ValueError("Lagrange bound exceeded the exact optimum")
    result = plan(tensors, 9, 1, 100)
    if [row["format"] for row in result["assignments"]] != ["low", "high"] or result["best_uniform"]["loss_exact"] != "11":
        raise ValueError("mixed assignment must beat the best feasible uniform format")
    if pareto_options([Option("dominated", 4, Fraction(2)), Option("keep", 3, Fraction(2))])[0].format != "keep":
        raise ValueError("dominated format survived Pareto filtering")
    for cap, limit in ((6, 100), (12, 1)):
        try:
            plan(tensors, cap, 1, limit)
        except ValueError as exc:
            expected = "minimum packed size" if cap == 6 else "candidate states"
            if expected not in str(exc):
                raise
        else:
            raise ValueError("infeasible or exhausted search returned a plan")
    if budget_bytes("4.1", None, 17) != 8 or budget_bytes(None, "0.5", 17) != 536870912:
        raise ValueError("budget conversion must floor once and use binary GiB")
    rare = expert_advice("L0.E0", 4096, 24, Fraction("0.001"), Fraction(2), Fraction("0.95"))
    if (rare["rank_upper_bound"], rare["token_deficit"], rare["input_tokens_for_one_hit_approx"],
        rare["input_tokens_for_quota_in_expectation"]) != (24, 8168, 2995, 8192000):
        raise ValueError("expert quota, rank upper bound or first-hit probability is incorrect")


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, help="CSV: tensor,weights,format,bytes,loss")
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--bpw", help="maximum stored bits per unique logical weight")
    budget.add_argument("--max-gib", help="maximum packed size in binary GiB")
    parser.add_argument("--fixed-bytes", default="0", help="packed overhead outside catalog rows (default: 0)")
    parser.add_argument("--max-states", default="200000", help="abort beyond this many DP candidate states (default: 200000)")
    parser.add_argument("--experts", type=Path, help="CSV: expert,d_in,observed_tokens[,route_probability]")
    parser.add_argument("--quota-multiplier", default="2", help="routed-token target as a multiple of expert d_in")
    parser.add_argument("--confidence", default="0.95", help="confidence for at least one hit under independent routing")
    parser.add_argument("--self-test", action="store_true", help="run the built-in planner and advisor fixtures")
    parser.add_argument("--json", action="store_true", help="emit exact fractions and assignment rows as JSON")
    args = parser.parse_args(argv)
    try:
        if not (args.catalog or args.experts or args.self_test):
            raise ValueError("supply --catalog with a budget, --experts, or --self-test")
        if bool(args.catalog) != bool(args.bpw is not None or args.max_gib is not None):
            raise ValueError("--catalog and exactly one of --bpw or --max-gib must be supplied together")
        result = {}
        if args.catalog:
            tensors = load_catalog(args.catalog)
            cap = budget_bytes(args.bpw, args.max_gib, sum(weights for weights, _ in tensors.values()))
            result["plan"] = plan(tensors, cap, integer(args.fixed_bytes, "fixed-bytes", 0),
                                  integer(args.max_states, "max-states", 1))
        if args.experts:
            multiplier = decimal_value(args.quota_multiplier, "quota-multiplier")
            confidence = decimal_value(args.confidence, "confidence")
            if multiplier < 1 or not 0 < confidence < 1:
                raise ValueError("require quota-multiplier >= 1 and confidence strictly between 0 and 1")
            result["experts"] = load_experts(args.experts, multiplier, confidence)
        if args.self_test:
            self_test()
            result["self_test"] = "passed"
    except (OSError, ValueError, csv.Error) as exc:
        source = ", ".join(str(path) for path in (args.catalog, args.experts) if path is not None)
        print(f"[FAIL:bpw-planner] {source or 'planner'}: {exc}. See --help for the input contract.", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        if "plan" in result:
            chosen = result["plan"]
            print(f"Packed {chosen['packed_bytes']} / {chosen['budget_bytes']} bytes "
                  f"({chosen['actual_bpw_exact']} BPW); loss {chosen['loss_exact']}")
            for row in chosen["assignments"]:
                print(f"{row['tensor']}: {row['format']} ({row['bytes']} bytes)")
            uniform = chosen["best_uniform"]
            print(f"Best uniform: {uniform['format']}, loss {uniform['loss_exact']}" if uniform
                  else "No uniform format fits the catalog and cap.")
        for row in result.get("experts", []):
            print(f"{row['expert']}: rank <= {row['rank_upper_bound']}/{row['d_in']}, "
                  f"routed-token deficit {row['token_deficit']}; {row['action']}")
        if args.self_test:
            print("BPW planner self-test passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
