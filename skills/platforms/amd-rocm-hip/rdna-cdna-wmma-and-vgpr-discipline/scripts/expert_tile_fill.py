"""Estimate independently padded expert rows for one routed GEMM on one rank."""

import argparse
import json
from pathlib import Path


def analyze(counts: list[int], tiles: list[int]) -> dict:
    """Count row slots. A zero-count expert launches no work."""
    if not isinstance(counts, list) or not counts:
        raise ValueError("expected a nonempty JSON array of per-expert row counts")
    for i, count in enumerate(counts):
        if type(count) is not int or count < 0:
            raise ValueError(f"counts[{i}] must be a nonnegative integer, got {count!r}")
    if not tiles or any(type(t) is not int or t <= 0 for t in tiles):
        raise ValueError("provide one or more positive integer tile sizes with --tiles")
    useful = sum(counts)
    result = []
    for tile in sorted(set(tiles)):
        blocks = sum((x + tile - 1) // tile for x in counts)
        slots = blocks * tile
        result.append({
            "tile_rows": tile,
            "row_tiles": blocks,
            "padding_rows": slots - useful,
            "fill_fraction": useful / slots if slots else None,
        })
    return {
        "experts": len(counts),
        "active_experts": sum(x > 0 for x in counts),
        "assignments": useful,
        "ceil_mean_rows": (useful + len(counts) - 1) // len(counts),
        "max_rows": max(counts),
        "candidates": result,
    }


def self_test() -> None:
    balanced = analyze([8, 8, 8, 8], [8])
    skewed = analyze([29, 1, 1, 1], [8])
    assert balanced["ceil_mean_rows"] == skewed["ceil_mean_rows"] == 8
    assert balanced["candidates"][0]["padding_rows"] == 0
    assert skewed["candidates"][0]["padding_rows"] == 24
    assert analyze([0], [4])["candidates"][0]["fill_fraction"] is None
    assert analyze([0, 5], [4, 4])["candidates"] == [
        {"tile_rows": 4, "row_tiles": 2, "padding_rows": 3, "fill_fraction": 0.625}
    ]
    for counts, tiles in [([], [4]), ([-1], [2]), ([True], [1]), ([2], [0])]:
        try:
            analyze(counts, tiles)
        except ValueError:
            continue
        raise AssertionError(f"invalid input accepted: {counts}, {tiles}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("counts", nargs="?", type=Path, help="JSON array of routed rows per local expert")
    parser.add_argument("--tiles", type=int, nargs="+", help="candidate tile heights in rows")
    parser.add_argument("--self-test", action="store_true", help="run deterministic examples and exit")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        print("OK")
        return
    if not args.counts or not args.tiles:
        parser.error("provide a JSON file and --tiles, for example counts.json --tiles 8 16")
    try:
        counts = json.loads(args.counts.read_text(encoding="utf-8"))
        print(json.dumps(analyze(counts, args.tiles), indent=2))
    except (OSError, ValueError) as exc:
        parser.error(f"{args.counts}: {exc}")


if __name__ == "__main__":
    main()
