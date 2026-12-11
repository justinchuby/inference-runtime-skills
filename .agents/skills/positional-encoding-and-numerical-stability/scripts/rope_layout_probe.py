#!/usr/bin/env python3
"""Probe scalar RoPE layout, long-context precision and normalized frequency recipes."""

import argparse
import json
import math
import struct
import sys
from decimal import Decimal, localcontext
from pathlib import Path

PI = Decimal("3.1415926535897932384626433832795028841971693993751058209749445923078164")
CONTEXTS = (4096, 65536, 262144, 1_000_000, 1048576, 2097152, 4194304)
DEFAULT_CONFIG = {
    "rotary_dim": 64,
    "theta": 10000,
    "original_max_position_embeddings": 8192,
    "yarn": {"factor": 8, "beta_fast": 32, "beta_slow": 1, "truncate": False},
    "llama3": {"factor": 8, "low_freq_factor": 1, "high_freq_factor": 4},
    "longrope": {"short_factor": 1, "long_factor": 8},
}


class ArgumentParser(argparse.ArgumentParser):
    def error(self, message):
        self.print_usage(sys.stderr)
        self.exit(2, f"[FAIL:rope-arguments] {message}. See --help for valid arguments.\n")


def adjacent(vector):
    half = len(vector) // 2
    return tuple(value for pair in zip(vector[:half], vector[half:]) for value in pair)


def rotate(vector, position, neox):
    output = list(vector)
    for pair, rate in enumerate((1.0, 0.1, 0.01, 0.001)):
        a, b = (pair, pair + 4) if neox else (2 * pair, 2 * pair + 1)
        c, s = math.cos(position * rate), math.sin(position * rate)
        output[a], output[b] = vector[a] * c - vector[b] * s, vector[a] * s + vector[b] * c
    return tuple(output)


def dot(left, right):
    return math.fsum(a * b for a, b in zip(left, right))


def layout_witness():
    wq = ((2, -1), (1, 3), (0, 1), (-2, 2), (3, 0), (1, 4), (2, 1), (4, -2))
    wk = ((1, 1), (2, 1), (3, 1), (0, -2), (-2, 1), (2, 0), (1, -3), (1, -2))
    bq, bk = (1, 0, 0, 1, 0, 0, 0, 0), (0, 1, 0, 0, 0, 1, 0, 0)

    def project(weight, bias, x):
        return tuple(dot(row, x) + b for row, b in zip(weight, bias))

    q, k = project(wq, bq, (1, 3)), project(wk, bk, (2, -1))
    qp, kp = project(adjacent(wq), adjacent(bq), (1, 3)), project(adjacent(wk), adjacent(bk), (2, -1))
    qr, kr = rotate(q, 9, True), rotate(k, 2, True)
    qa, ka = rotate(qp, 9, False), rotate(kp, 2, False)
    original, converted = dot(qr, kr), dot(qa, ka)
    omitted = dot(rotate(q, 9, False), rotate(k, 2, False))
    return {
        "neox_dot": original, "norm_dot": converted, "missing_permutation_dot": omitted,
        "absolute_missing_permutation_drift": abs(original - omitted),
        "exact": qa == adjacent(qr) and ka == adjacent(kr) and original.hex() == converted.hex(),
    }


def fp32(x):
    return struct.unpack(">f", struct.pack(">f", x))[0]


def bf16(x):
    # Round binary64 directly to a BF16 grid; avoid FP32-to-BF16 double rounding.
    if not x:
        return x
    spacing = math.ldexp(1.0, max(math.frexp(abs(x))[1] - 8, -133))
    return round(x / spacing) * spacing


def cody_waite(angle):
    # Split pi/2; a quadrant reduction is a 2*pi reduction with a smaller trig interval.
    n = round(angle * (2.0 / math.pi))
    hi = float.fromhex("0x1.921fb54400000p+0")
    lo = float.fromhex("0x1.0b4611a626331p-34")
    remainder = (angle - n * hi) - n * lo
    s, c = math.sin(remainder), math.cos(remainder)
    return remainder, n, ((s, c), (c, -s), (-s, -c), (-c, s))[n % 4]


def decimal_trig(angle):
    tau = 2 * PI
    r = angle % tau
    if r > PI:
        r -= tau
    s_term, c_term = r, Decimal(1)
    sine, cosine = s_term, c_term
    for n in range(1, 48):
        s_term *= -(r * r) / ((2 * n) * (2 * n + 1))
        c_term *= -(r * r) / ((2 * n - 1) * (2 * n))
        sine += s_term
        cosine += c_term
    return sine, cosine


def precision_witness():
    rows = []
    with localcontext() as ctx:
        ctx.prec = 70
        for context in CONTEXTS:
            for position in (context - 1, context):
                for rate in ("1", "0.37", "0.0001"):
                    f = Decimal(rate)
                    reference = position * f
                    sine, cosine = decimal_trig(reference)
                    for dtype, cast, bits in (("bf16", bf16, 7), ("fp32", fp32, 23), ("fp64", float, 52)):
                        angle = cast(position * cast(float(f)))
                        r, n, (s, c) = cody_waite(angle)
                        formed = Decimal.from_float(angle)
                        exact_reduced = formed - n * PI / 2
                        rows.append({
                            "context_tokens": context, "position": position, "inverse_frequency": rate,
                            "phase_dtype": dtype, "formed_angle": angle,
                            "phase_ulp_rad": math.ldexp(1.0, math.frexp(abs(angle))[1] - 1 - bits),
                            "absolute_phase_error_rad": float(abs(formed - reference)),
                            "absolute_reduction_error_rad": float(abs(Decimal.from_float(r) - exact_reduced)),
                            "absolute_sin_error": float(abs(Decimal.from_float(s) - sine)),
                            "absolute_cos_error": float(abs(Decimal.from_float(c) - cosine)),
                        })
    return rows


def expect_fields(config, fields, name):
    if not isinstance(config, dict) or config.keys() != set(fields.split()):
        raise ValueError(f"{name} must contain exactly: {fields}")
    return config


def bounded_number(value, name, minimum, maximum):
    if type(value) not in (int, float) or not minimum <= value <= maximum:
        raise ValueError(f"{name} must be a number in [{minimum}, {maximum}]")
    return value


def frequency_witness(config):
    expect_fields(config, "rotary_dim theta original_max_position_embeddings yarn llama3 longrope", "config")
    d = config["rotary_dim"]
    original = config["original_max_position_embeddings"]
    if type(d) is not int or not 2 <= d <= 4096 or d % 2:
        raise ValueError("rotary_dim must be an even integer in [2, 4096]")
    if type(original) is not int or not 2 <= original <= 2**31 - 1:
        raise ValueError("original_max_position_embeddings must be an integer in [2, 2147483647]")
    theta = bounded_number(config["theta"], "theta", 1.01, 1e12)
    yarn = expect_fields(config["yarn"], "factor beta_fast beta_slow truncate", "yarn")
    llama3 = expect_fields(config["llama3"], "factor low_freq_factor high_freq_factor", "llama3")
    longrope = expect_fields(config["longrope"], "short_factor long_factor", "longrope")
    ys = bounded_number(yarn["factor"], "yarn.factor", 1, 1e6)
    ls = bounded_number(llama3["factor"], "llama3.factor", 1, 1e6)
    fast = bounded_number(yarn["beta_fast"], "yarn.beta_fast", 1e-6, 1e6)
    slow = bounded_number(yarn["beta_slow"], "yarn.beta_slow", 1e-6, 1e6)
    low = bounded_number(llama3["low_freq_factor"], "llama3.low_freq_factor", 1e-6, 1e6)
    high = bounded_number(llama3["high_freq_factor"], "llama3.high_freq_factor", 1e-6, 1e6)
    if fast <= slow or high <= low or type(yarn["truncate"]) is not bool:
        raise ValueError("require beta_fast > beta_slow, high_freq_factor > low_freq_factor and boolean truncate")
    start, stop = (d * math.log(original / (math.tau * beta)) / (2 * math.log(theta)) for beta in (fast, slow))
    if yarn["truncate"]:
        start, stop = math.floor(start), math.ceil(stop)
    start, stop = max(start, 0), min(stop, d - 1)
    if stop < start:
        raise ValueError("YaRN correction ramp is inverted after clipping; check theta, original length and beta values")
    if stop == start:
        stop += 0.001

    def factors(key):
        values = longrope[key]
        if not isinstance(values, list):
            values = [values] * (d // 2)
        if len(values) != d // 2:
            raise ValueError(f"longrope.{key} must have {d // 2} elements or be a scalar")
        return [bounded_number(value, f"longrope.{key}", 1e-6, 1e6) for value in values]

    short, long = factors("short_factor"), factors("long_factor")
    rates = []
    for i, (a, b) in enumerate(zip(short, long)):
        f = theta ** (-2 * i / d)
        weight = min(1.0, max(0.0, (i - start) / (stop - start)))
        smooth = min(1.0, max(0.0, (original * f / math.tau - low) / (high - low)))
        rates.append({"pair": i, "base": f, "yarn": f * ((1 - weight) + weight / ys),
                      "llama3": f * ((1 - smooth) / ls + smooth),
                      "longrope_short": f / a, "longrope_long": f / b})
    return {
        "pairs": rates, "yarn_ramp": [start, stop], "yarn_mscale": 1 + 0.1 * math.log(ys),
        "llama3_mscale": 1.0,
        "longrope_example": [
            {"length": length, "table": "long" if length > original else "short",
             "mscale": math.sqrt(1 + math.log(max(1, length / original)) / math.log(original))}
            for length in (original - 1, original, original + 1)
        ],
        "longrope_policy": "whole-request length switch; default Su-style amplitude for each example length",
    }


def padded_positions(width, pad, cache_start):
    return [None if column < pad else cache_start + column - pad for column in range(width)]


def unique_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON field {key!r}; keep a single value")
        result[key] = value
    return result


def self_test(layout, precision, frequency):
    if not layout["exact"] or layout["absolute_missing_permutation_drift"] <= 1:
        raise ValueError("layout fixture must match exactly only with the Q/K permutation")
    rows = {(r["position"], r["inverse_frequency"], r["phase_dtype"]): r for r in precision}
    if rows[1048576, "1", "fp32"]["phase_ulp_rad"] != 0.125 or bf16(257) != 256 or bf16(259) != 260:
        raise ValueError("phase spacing or BF16 ties-to-even differs from the binary reference")
    if rows[4194303, "1", "bf16"]["absolute_phase_error_rad"] != 1.0:
        raise ValueError("BF16 must lose the last position on the 4 Mi boundary fixture")
    if max(r["absolute_reduction_error_rad"] for r in precision) > 2e-15:
        raise ValueError("FP64 Cody-Waite lost precision reducing the rounded phase")
    if max(max(r["absolute_sin_error"], r["absolute_cos_error"])
           for r in precision if r["phase_dtype"] == "fp64") > 1e-9:
        raise ValueError("FP64 coefficients differ from the high-precision oracle by more than 1e-9")
    if frequency["pairs"][0]["llama3"] != 1 or frequency["pairs"][0]["longrope_long"] != 0.125:
        raise ValueError("frequency fixture must preserve the fastest Llama 3 pair and stretch LongRoPE")
    if not math.isclose(frequency["pairs"][-1]["llama3"], frequency["pairs"][-1]["base"] / 8):
        raise ValueError("Llama 3 must stretch the longest wavelengths in the fixture")
    if not any(r["base"] / 8 < r["llama3"] < r["base"] for r in frequency["pairs"]):
        raise ValueError("Llama 3 fixture must exercise the smooth blend")
    if [r["table"] for r in frequency["longrope_example"]] != ["short", "short", "long"]:
        raise ValueError("LongRoPE must switch strictly beyond the original length")
    if padded_positions(5, 2, 8) != [None, None, 8, 9, 10]:
        raise ValueError("left padding must not consume absolute positions")
    if not math.isclose(frequency["yarn_mscale"], 1 + 0.1 * math.log(8)):
        raise ValueError("YaRN mscale does not match the fixture")
    truncated = frequency_witness({**DEFAULT_CONFIG, "yarn": {**DEFAULT_CONFIG["yarn"], "truncate": True}})
    if truncated["pairs"] == frequency["pairs"]:
        raise ValueError("YaRN fixture must distinguish fractional and truncated ramps")


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--self-test", action="store_true", help="check the built-in scalar fixtures")
    mode.add_argument("--config", type=Path, help="read a normalized probe JSON config (see the variant matrix)")
    parser.add_argument("--json", action="store_true", help="emit full precision, layout, and frequency data as JSON")
    args = parser.parse_args(argv)
    try:
        config = (json.loads(args.config.read_text(encoding="utf-8"), object_pairs_hook=unique_fields)
                  if args.config is not None else DEFAULT_CONFIG)
        layout, precision, frequency = layout_witness(), precision_witness(), frequency_witness(config)
        if args.self_test:
            self_test(layout, precision, frequency)
    except (OSError, ValueError) as exc:
        source = args.config if args.config is not None else "built-in RoPE fixture"
        print(f"[FAIL:rope-probe] {source}: {exc}. Check the normalized fields and rerun --self-test.", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps({"layout": layout, "precision": precision, "frequencies": frequency,
                          "left_pad_positions": [padded_positions(5, 0, 12), padded_positions(5, 2, 8)]},
                         allow_nan=False, indent=2))
    else:
        print(f"NEOX/NORM exact: {layout['exact']}; missing-permutation drift: "
              f"{layout['absolute_missing_permutation_drift']:.9g}")
        for dtype in ("bf16", "fp32", "fp64"):
            maximum = max(max(row["absolute_sin_error"], row["absolute_cos_error"])
                          for row in precision if row["phase_dtype"] == dtype)
            print(f"{dtype} phase, FP64 reduction (4 Ki-4 Mi): max sin/cos error {maximum:.9g}")
        print(f"YaRN mscale: {frequency['yarn_mscale']:.9g}; left-pad example: {padded_positions(5, 2, 8)}")
        if args.self_test:
            print("RoPE probe self-test passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
