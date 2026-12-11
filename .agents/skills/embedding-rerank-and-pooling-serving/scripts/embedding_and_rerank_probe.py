#!/usr/bin/env python3
"""Verify padding invariance, crop normalization, and two-class rerank scores."""

import argparse
import json
import math
import struct
import sys
from dataclasses import dataclass


class FixtureError(Exception):
    """A failed fixture with a named embedding or reranker contract."""


def require(condition: bool, gate: str, detail: str) -> None:
    if not condition:
        raise FixtureError(f"[FAIL:{gate}] {detail}")


Vector = tuple[float, ...]


def fp32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", value))[0]


def packed(vector: Vector) -> bytes:
    return struct.pack(f"<{len(vector)}f", *vector)


def pool(rows: list[Vector], valid: list[bool], mode: str) -> Vector:
    if len(rows) != len(valid):
        raise ValueError(f"{len(rows)} rows have {len(valid)} mask entries; supply one entry per row")
    selected = [row for row, is_valid in zip(rows, valid) if is_valid]
    if not selected:
        raise ValueError("no valid pooling rows; supply a nonempty sequence or fix its mask")
    width = len(selected[0])
    if not width or any(len(row) != width for row in selected):
        raise ValueError("inconsistent valid row widths; provide checkpoint-width vectors")
    if mode == "LAST":
        return selected[-1]
    if mode != "MEAN":
        raise ValueError(f"unknown fixture pooling mode {mode!r}; use LAST or MEAN")
    totals = [0.0] * width
    for row in selected:
        for i, element in enumerate(row):
            totals[i] = fp32(totals[i] + element)
    return tuple(fp32(total / len(selected)) for total in totals)


def crop_normalize(vector: Vector, width: int) -> Vector:
    if not 0 < width <= len(vector):
        raise ValueError(f"width {width} exceeds bounds 1..{len(vector)}; use a supported MRL width")
    cropped = vector[:width]
    norm = math.hypot(*cropped)
    if not math.isfinite(norm) or norm == 0:
        raise ValueError(f"width {width} crop has norm {norm}; supply a finite nonzero representation")
    return tuple(fp32(value / norm) for value in cropped)


@dataclass(frozen=True)
class BinaryScore:
    log_odds: float
    log_yes: float
    log_no: float


def rerank(yes: float, no: float) -> BinaryScore:
    if not math.isfinite(yes) or not math.isfinite(no):
        raise ValueError("nonfinite yes/no logits; use finite values from a supported head")
    try:
        margin = fp32(fp32(yes) - fp32(no))
    except OverflowError as exc:
        raise ValueError("yes/no logit or margin exceeds FP32; rescore with supported head bounds") from exc
    remainder = math.log1p(math.exp(-abs(margin)))
    return BinaryScore(margin, fp32(min(0.0, margin) - remainder),
                       fp32(-max(0.0, margin) - remainder))


def check_pooling() -> int:
    items = [
        [(1.0, 4.0, -2.0), (3.0, 2.0, -4.0)],
        [(3.0, -3.0, 3.0), (0.0, 3.0, 6.0), (6.0, 0.0, -3.0)],
        [(-0.0, 2.0, -2.0)],
    ]
    means = [(2.0, 3.0, -3.0), (3.0, 0.0, 2.0), (0.0, 2.0, -2.0)]
    flattened = [row for seq in items for row in seq]
    poison = (math.nan, math.inf, -999.0)
    offset = 0
    for index, (seq, mean) in enumerate(zip(items, means)):
        valid = [True] * len(seq)
        pads = [poison] * (5 - len(seq))
        invalid = [False] * len(pads)
        views = (
            (flattened[offset:offset + len(seq)], valid),
            (pads + seq, invalid + valid),
            (seq + pads, valid + invalid),
            (seq[:1] + pads + seq[1:], valid[:1] + invalid + valid[1:]),
        )
        for mode, expected in (("LAST", seq[-1]), ("MEAN", mean)):
            for name, (rows, mask) in zip(("ragged", "left", "right", "gapped"), views):
                actual = pool(rows, mask, mode)
                require(packed(actual) == packed(expected), "POOL-PARITY",
                        f"item {index} {name} {mode}: {actual} != {expected}; inspect valid indices and reduction order")
        offset += len(seq)

    try:
        pool([poison], [False], "MEAN")
    except ValueError:
        pass
    else:
        raise FixtureError("[FAIL:POOL-EMPTY] padding-only input returned a vector; reject an empty mask")
    return len(items)


def check_mrl() -> list[float]:
    vector = (3.0, 4.0, 12.0)
    normalized = crop_normalize(vector, 3)
    norms = []
    for width in range(1, len(vector) + 1):
        actual = crop_normalize(vector, width)
        norm = math.hypot(*actual)
        norms.append(norm)
        require(math.isclose(norm, 1.0, rel_tol=0.0, abs_tol=1e-7), "MRL-NORM",
                f"width {width} has norm {norm}; compute L2 over the requested crop")
    require(packed(crop_normalize(vector, 2)) == packed((0.6, 0.8))
            and math.isclose(math.hypot(*normalized[:2]), 5.0 / 13.0, abs_tol=1e-7),
            "MRL-ORDER", "crop/normalize and crop-only golden values differ; verify normalization ownership")

    for invalid, width in (((0.0, 0.0, 12.0), 2), ((math.inf, 2.0), 2), (vector, 4)):
        try:
            crop_normalize(invalid, width)
        except ValueError:
            pass
        else:
            raise FixtureError(f"[FAIL:MRL-INVALID] width {width}, vector {invalid!r} did not fail explicitly")
    return norms


def check_scores() -> int:
    fixtures = (
        (1000.0, 999.0, 1.0),
        (-999.0, -1000.0, 1.0),
        (2048.5, 2048.0, 0.5),
        (-1000.0, 1000.0, -2000.0),
        (1000.0, -1000.0, 2000.0),
        (0.0, 0.0, 0.0),
    )
    for yes, no, expected in fixtures:
        score = rerank(yes, no)
        swap = rerank(no, yes)
        require(score.log_odds == expected and score.log_yes == swap.log_no
                and score.log_no == swap.log_yes and swap.log_odds == -expected
                and all(math.isfinite(logp) for logp in (score.log_yes, score.log_no))
                and math.isclose(math.exp(score.log_yes) + math.exp(score.log_no), 1.0, abs_tol=1e-7)
                and math.isclose(score.log_yes - score.log_no, expected, abs_tol=1e-7),
                "RERANK-LOG-ODDS", f"yes={yes}, no={no}, result={score}; widen and score in log space")
    half_yes, half_no = struct.unpack("<ee", struct.pack("<ee", 2048.5, 2048.0))
    require(half_yes == half_no and rerank(2048.5, 2048.0).log_odds == 0.5, "RERANK-FP16-CONTROL",
            "narrowing control did not erase the near-tie margin; do not score from rounded FP16 logits")
    return len(fixtures)


def self_test() -> dict[str, int | list[float]]:
    return {"pooling_items": check_pooling(), "crop_norms": check_mrl(), "score_pairs": check_scores()}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="run the bundled contract fixtures (default)")
    parser.add_argument("--json", action="store_true", help="print fixture counts and crop norms as JSON")
    args = parser.parse_args()
    try:
        result = self_test()
    except FixtureError as exc:
        print(exc, file=sys.stderr)
        return 1
    except ValueError as exc:
        print(f"[FAIL:FIXTURE-INPUT] {exc}; inspect the bundled fixture inputs", file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True) if args.json else
          f"PASS: {result['pooling_items']} padding/ragged cases, 3 crop widths, "
          f"{result['score_pairs']} FP32 score pairs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
