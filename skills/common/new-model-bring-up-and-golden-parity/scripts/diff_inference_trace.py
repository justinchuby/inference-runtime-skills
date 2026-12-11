#!/usr/bin/env python3
"""Compare small, teacher-forced inference traces in recorded execution order."""

import argparse
import itertools
import json
import math
import random
import struct
import sys
import tempfile
from pathlib import Path


FORMATS = {"f32": "f", "f16": "e", "bf16": "H", "i32": "i"}
SENTINELS = {"NaN", "+Inf", "-Inf"}
MAX_ELEMENTS = 1_000_000
HINTS = (
    (("rope", "rotary"), "Check NORM vs NEOX Q/K pairing or double permutation; then check absolute positions and phase precision."),
    (("norm",), "Check RMSNorm(1+w) folding, epsilon and accumulator precision before casting."),
    (("embed",), "Check token IDs, embedding row layout and the embedding scale at its declared cast point."),
    (("head", "gdn", "kv"), "Check grouped vs tiled head mapping, cache ownership, and logical positions."),
    (("mask", "softmax", "pad"), "Check visible keys, left-padding positions and the all-masked-row policy."),
    (("token", "bos"), "Check rendered bytes, tokenizer revision and duplicate BOS ownership."),
)


class TraceError(ValueError):
    pass


def require(condition, context, remedy):
    if not condition:
        raise TraceError(f"{context}: {remedy}")


def unique_fields(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"duplicate JSON key {key!r}", "export each field exactly once")
        result[key] = value
    return result


def decode_json(text):
    def reject_constant(value):
        raise TraceError(f"bare JSON {value}: use quoted NaN, +Inf, or -Inf tensor sentinels")

    return json.loads(text, object_pairs_hook=unique_fields, parse_constant=reject_constant)


def decode_jsonl(path, text):
    entries = []
    for i, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            entries.append(decode_json(line))
        except ValueError as error:
            raise TraceError(f"{path}:{i}: {error}; export one JSON object per line") from error
    require(bool(entries), str(path), "put a versioned header on the first JSONL line")
    return entries[0], entries[1:]


def integer(value, minimum=0):
    return type(value) is int and value >= minimum


def label(value):
    return isinstance(value, str) and bool(value.strip())


def probe_key(record):
    return tuple(record[k] for k in ("phase", "token", "layer", "visit", "probe"))


def coordinates(shape):
    return itertools.product(*(range(dimension) for dimension in shape))


def canonical_float(dtype, value):
    if dtype == "bf16":
        bits, = struct.unpack("<I", struct.pack("<f", value))
        bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
        return struct.unpack("<f", struct.pack("<I", bits))[0]
    fmt = "<" + FORMATS[dtype]
    return struct.unpack(fmt, struct.pack(fmt, value))[0]


def read_binary(path, record, context):
    raw = record["binary"]
    require(isinstance(raw, dict), context, "set binary to an object containing path and optional offset_bytes")
    filename, offset = raw.get("path"), raw.get("offset_bytes", 0)
    require(label(filename) and integer(offset), context, "provide a relative binary path and nonnegative byte offset")
    root = path.parent.resolve()
    relative = Path(filename)
    target = (root / relative).resolve()
    require(not relative.anchor and target.is_relative_to(root) and target != root,
            context, "place the binary sidecar below the manifest directory")
    unpack = struct.Struct("<" + FORMATS[record["dtype"]])
    strides = record["strides"]
    require(offset % unpack.size == 0, context, "align offset_bytes to element size")
    end = offset + sum((n - 1) * s for n, s in zip(record["shape"], strides)) + unpack.size
    with target.open("rb") as stream:
        stream.seek(0, 2)
        require(end <= stream.tell(), context, f"restore the sidecar: strided span ends at byte {end}")
        values = []
        for coord in coordinates(record["shape"]):
            stream.seek(offset + sum(i * s for i, s in zip(coord, strides)))
            data = stream.read(unpack.size)
            require(len(data) == unpack.size, context, "restore a complete, immutable sidecar")
            value, = unpack.unpack(data)
            if record["dtype"] == "bf16":
                value, = struct.unpack("<f", struct.pack("<I", value << 16))
            if isinstance(value, float) and not math.isfinite(value):
                value = "NaN" if math.isnan(value) else ("+Inf" if value > 0 else "-Inf")
            values.append(value)
    return values


def tensor_values(path, record, context):
    shape, axes, strides, dtype = (record.get(k) for k in ("shape", "axes", "strides", "dtype"))
    require(isinstance(shape, list) and 1 <= len(shape) <= 16 and all(integer(x, 1) for x in shape),
            context, "export a non-empty shape of rank 1..16 (use shape [1] and a named axis for scalars)")
    count = math.prod(shape)
    require(count <= MAX_ELEMENTS, context, f"slice the probe to at most {MAX_ELEMENTS} elements while preserving named axes")
    require(isinstance(axes, list) and len(axes) == len(shape) and all(map(label, axes))
            and len(set(axes)) == len(axes), context, "provide one distinct logical axis name per dimension")
    require(isinstance(dtype, str) and dtype in FORMATS, context, "choose dtype f32, f16, bf16, or i32")
    size = struct.calcsize("<" + FORMATS[dtype])
    require(isinstance(strides, list) and len(strides) == len(shape)
            and all(integer(x) and x % size == 0 for x in strides),
            context, "provide nonnegative byte strides aligned to dtype, in logical axis order")
    require(("values" in record) != ("binary" in record),
            context, "provide exactly one of values or binary")
    if "binary" in record:
        return read_binary(path, record, context)
    values = record["values"]
    require(isinstance(values, list) and len(values) == count,
            context, f"export {count} values in logical row-major order, not physical order")
    limit = {"f32": float.fromhex("0x1.fffffep127"), "bf16": float.fromhex("0x1.fep127"), "f16": 65504}.get(dtype)
    for i, value in enumerate(values):
        if dtype == "i32":
            valid = type(value) is int and -(2**31) <= value < 2**31
        elif isinstance(value, str):
            valid = value in SENTINELS
        else:
            valid = type(value) in (float, int) and -limit <= value <= limit
        require(valid, f"{context}, value {i}", f"export a decoded {dtype} value or an allowed float sentinel")
    if dtype == "i32":
        return values
    return [value if isinstance(value, str) else canonical_float(dtype, value) for value in values]


def load_trace(path):
    try:
        text = path.read_text(encoding="utf-8")
        if path.suffix.casefold() == ".jsonl":
            header, records = decode_jsonl(path, text)
        else:
            header = decode_json(text)
            records = header.get("records") if isinstance(header, dict) else None
        require(isinstance(header, dict) and type(header.get("version")) is int and header["version"] == 1,
                str(path), "export trace version 1")
        identity = header.get("identity")
        require(isinstance(identity, dict) and set(identity) == {"model", "inputs", "contract"}
                and all(map(label, identity.values())),
                str(path), "set identity.model, identity.inputs and identity.contract to pinned revision or digest strings")
        require(isinstance(records, list) and bool(records), str(path), "export at least one ordered probe record")
        keys = set()
        for i, record in enumerate(records):
            context = f"{path}, record {i}"
            require(isinstance(record, dict) and all(label(record.get(k)) for k in ("phase", "probe"))
                    and integer(record.get("token")) and integer(record.get("layer"), -1)
                    and integer(record.get("visit")), context,
                    "set phase/probe names, nonnegative absolute token and visit, and layer >= -1")
            key = probe_key(record)
            require(key not in keys, context, f"emit probe {key} once; use visit for looped layers")
            keys.add(key)
            policy = record.get("nonfinite", "forbid")
            require(policy in ("forbid", "mask-negative-inf"), context,
                    "use nonfinite=forbid or mask-negative-inf for an additive mask")
            record["values"] = tensor_values(path, record, context)
        return identity, records
    except (OSError, ValueError, RecursionError, RuntimeError) as error:
        if isinstance(error, TraceError):
            raise
        raise TraceError(f"{path}: {error}; check JSON encoding and restore accessible sidecars") from error


def numeric_metrics(ref, got, zero_floor):
    error2 = math.fsum((a - b) ** 2 for a, b in zip(ref, got))
    ref2 = math.fsum(a * a for a in ref)
    got2 = math.fsum(b * b for b in got)
    denominator = max(math.sqrt(ref2), zero_floor)
    relative = math.sqrt(error2) / denominator
    cosine = None
    if ref2 and got2:
        cosine = max(-1.0, min(1.0, math.fsum(a * b for a, b in zip(ref, got)) / (math.sqrt(ref2) * math.sqrt(got2))))
    return {
        "max_abs_diff": max((abs(a - b) for a, b in zip(ref, got)), default=0.0),
        "relative_l2": relative,
        "nmse": relative * relative,
        "cosine_similarity": cosine,
        "finite_pairs": len(ref),
    }


def first_failure(left, right, thresholds):
    ref, got = left["values"], right["values"]
    policy = left.get("nonfinite", "forbid")
    indices = []
    absolute = None
    for i, (a, b) in enumerate(zip(ref, got)):
        if isinstance(a, str) or isinstance(b, str):
            if policy != "mask-negative-inf" or (a, b) != ("-Inf", "-Inf"):
                return (i, "nonfinite_mismatch", None) if absolute is None else (absolute, "absolute_limit", None)
        else:
            indices.append(i)
            if absolute is None and abs(a - b) > thresholds["max_abs"]:
                absolute = i
    metrics = numeric_metrics([ref[i] for i in indices], [got[i] for i in indices], thresholds["zero_floor"])
    if absolute is not None:
        return absolute, "absolute_limit", metrics
    if metrics["relative_l2"] > thresholds["rel_l2"]:
        i = next(i for i in indices if ref[i] != got[i])
        return i, "relative_limit_first_changed_coordinate", metrics
    return None, None, metrics


def compare(reference, candidate, thresholds):
    ref_id, left = load_trace(reference)
    got_id, right = load_trace(candidate)
    require(ref_id == got_id, "trace identity mismatch", "capture the same model, teacher-forced inputs and numerical contract")
    require(len(left) == len(right), "probe count mismatch", "export the same complete ordered probe set from both runs")
    for a, b in zip(left, right):
        key = probe_key(a)
        require(key == probe_key(b), f"probe order mismatch: {key!r} vs {probe_key(b)!r}",
                "align phase, position, layer, visit and probe in capture order")
        for field in ("shape", "axes", "dtype", "nonfinite"):
            default = "forbid" if field == "nonfinite" else None
            require(a.get(field, default) == b.get(field, default), f"{key!r}: {field} mismatch",
                    "export the same declared logical shape, axis order, dtype and non-finite policy; do not flatten")
    summaries = []
    first = None
    for a, b in zip(left, right):
        index, reason, metrics = first_failure(a, b, thresholds)
        phase, token, layer, visit, probe = probe_key(a)
        key = dict(phase=phase, token=token, layer=layer, visit=visit, probe=probe)
        summaries.append({**key, "metrics": metrics})
        if index is None or first is not None:
            continue
        rest, coord = index, []
        for size in reversed(a["shape"]):
            rest, element = divmod(rest, size)
            coord.append(element)
        hint = next((message for names, message in HINTS if any(name in probe.casefold() for name in names)),
                    "Re-run this probe with identical saved inputs and state, then compare its immediate producers.")
        if reason == "nonfinite_mismatch":
            hint = "Check first non-finite producer, padded-row poison and reset ordering. " + hint
        first = {
            **key, "coord_index": list(reversed(coord)), "flat_index": index, "axes": a["axes"],
            "reference": a["values"][index], "candidate": b["values"][index], "reason": reason, "hint": hint,
        }
    return {
        "status": "diverged" if first else "match",
        "identity": ref_id, "thresholds": thresholds,
        "first_divergence": first, "probes": summaries,
    }


def self_test():
    rng = random.Random(253)
    layers = [
        dict(phase="decode", token=42, layer=layer, visit=0, probe=probe, shape=[2, 2],
             axes=["head", "channel"], strides=[8, 4], dtype="f32",
             values=[rng.randrange(1, 128) / 8 for _ in range(4)])
        for layer, probe in [(0, "q_rope"), (2, "residual"), (3, "rms_norm"), (3, "q_rope")]
    ]
    layers[0]["values"][0] = 0.1  # Same stored float32 on both sides despite decimal JSON.
    identity = dict(model="tiny-r1", inputs="teacher-42", contract="f32-v1")
    limits = dict(max_abs=0.0, rel_l2=0.0, zero_floor=1e-12)
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        reference, candidate = root / "ref.jsonl", root / "got.json"
        header = dict(version=1, identity=identity)
        reference.write_text("\n".join(map(json.dumps, [header, *layers])), encoding="utf-8")

        def replay(records):
            candidate.write_text(json.dumps({**header, "records": records}), encoding="utf-8")
            return compare(reference, candidate, limits)

        with (root / "tensor.bin").open("wb") as stream:
            a, b, c, d = layers[0]["values"]
            stream.write(struct.pack("<6f", a, c, -99, b, d, -99))
        raw = {k: v for k, v in layers[0].items() if k != "values"}
        raw.update(binary={"path": "tensor.bin"}, strides=[4, 12])
        assert replay([raw, *layers[1:]])["status"] == "match"
        for change in (dict(shape=[1, 4]), dict(axes=["channel", "head"])):
            try:
                replay([{**layers[0], **change}, *layers[1:]])
            except TraceError as error:
                assert "mismatch" in str(error)
            else:
                raise AssertionError("incompatible layout was accepted")
        poisoned = replay([{**layers[0], "values": [a, "NaN", c, d]}, *layers[1:]])["first_divergence"]
        assert poisoned["reason"] == "nonfinite_mismatch" and poisoned["coord_index"] == [0, 1]
        for index, expected in ((2, "RMSNorm(1+w)"), (3, "NORM vs NEOX")):
            broken = [dict(record) for record in layers]
            values = layers[index]["values"]
            broken[index]["values"] = [v * 2 for v in values] if index == 2 else [values[i] for i in (0, 2, 1, 3)]
            witness = replay(broken)["first_divergence"]
            assert witness["layer"] == 3 and expected in witness["hint"]
            assert witness["coord_index"] == ([0, 0] if index == 2 else [0, 1])
        doubled = numeric_metrics([3.0, 4.0], [6.0, 8.0], 1e-12)
        assert doubled["max_abs_diff"] == 4 and doubled["relative_l2"] == doubled["nmse"] == 1
        assert doubled["cosine_similarity"] == 1
        mask = {"values": ["-Inf"], "nonfinite": "mask-negative-inf"}
        assert first_failure(mask, mask, limits)[0] is None
        assert first_failure({"values": ["NaN"]}, {"values": ["NaN"]}, limits)[0] == 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="Run deterministic CPU-only fixtures.")
    commands = parser.add_subparsers(dest="command")
    diff = commands.add_parser("compare", help="Compare version-1 JSON or JSONL traces and emit a JSON receipt.")
    diff.add_argument("reference", type=Path)
    diff.add_argument("candidate", type=Path)
    diff.add_argument("--max-abs", type=float, default=0.0, help="Maximum absolute error (default: exact).")
    diff.add_argument("--rel-l2", type=float, default=0.0, help="Maximum relative L2 error (default: exact).")
    diff.add_argument("--zero-floor", type=float, default=1e-12, help="Reference norm floor, >= 1e-100.")
    args = parser.parse_args(argv)
    if args.self_test:
        self_test()
        print("PASS: clean binary/JSONL, layout refusal, non-finite policy and layer-3 localization")
        return 0
    if args.command is None:
        parser.error("[FAIL:usage] use compare REFERENCE CANDIDATE or --self-test")
    thresholds = dict(max_abs=args.max_abs, rel_l2=args.rel_l2, zero_floor=args.zero_floor)
    try:
        require(all(math.isfinite(v) and v >= 0 for v in thresholds.values()) and args.zero_floor >= 1e-100,
                "invalid tolerance", "use finite nonnegative limits and --zero-floor >= 1e-100")
        receipt = compare(args.reference, args.candidate, thresholds)
    except TraceError as error:
        print(f"[FAIL:incomparable] {error}", file=sys.stderr)
        return 2
    print(json.dumps(receipt, indent=2, allow_nan=False))
    if receipt["first_divergence"]:
        first = receipt["first_divergence"]
        print(f"[FAIL:divergence] {first['phase']} token {first['token']} layer {first['layer']} "
              f"visit {first['visit']} {first['probe']}{first['coord_index']}: {first['reason']}. {first['hint']}",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
