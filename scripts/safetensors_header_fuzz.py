#!/usr/bin/env python3
"""Validate a bounded safetensors profile and test 40 defensive rejection rules."""

from __future__ import annotations

import argparse
import io
import json
import os
import stat
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Callable


U64_MAX = (1 << 64) - 1
HEADER_MAX = 64 << 20
DTYPE_BYTES = {
    "BOOL": 1, "I8": 1, "U8": 1, "F8_E4M3": 1, "F8_E5M2": 1,
    "I16": 2, "U16": 2, "F16": 2, "BF16": 2,
    "I32": 4, "U32": 4, "F32": 4,
    "I64": 8, "U64": 8, "F64": 8,
}


class Rejected(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def require(condition: bool, code: str, message: str) -> None:
    if not condition:
        raise Rejected(code, message)


@dataclass(frozen=True)
class Limits:
    header_bytes: int = HEADER_MAX
    depth: int = 16
    structural_tokens: int = 2_000_000
    string_chars: int = 262_144
    tensors: int = 100_000
    rank: int = 16
    offset_alignment: int = 1


def u64(value: object, field: str) -> int:
    require(type(value) is int, "INTEGER_TYPE", f"{field} must be an integer")
    assert isinstance(value, int)
    require(0 <= value <= U64_MAX, "INTEGER_RANGE", f"{field} must fit in unsigned 64 bits")
    return value


def checked_mul(a: int, b: int, field: str) -> int:
    require(not a or b <= U64_MAX // a, "SIZE_OVERFLOW", f"{field} exceeds unsigned 64-bit size")
    return a * b


def payload_size(file_bytes: int, length: int, limits: Limits) -> int:
    file_bytes = u64(file_bytes, "file size")
    length = u64(length, "header size")
    require(file_bytes >= 8, "FILE_PREFIX", f"file has {file_bytes} bytes; expected at least 8")
    require(length > 0, "HEADER_EMPTY", "header length is zero")
    require(length <= limits.header_bytes, "HEADER_LIMIT", f"header exceeds the {limits.header_bytes}-byte limit")
    require(length <= file_bytes - 8, "HEADER_RANGE", "declared header does not fit after the size field")
    return file_bytes - 8 - length


def decode_utf8(data: bytes) -> str:
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise Rejected("UTF8", f"header is not UTF-8 at byte {exc.start}") from exc


def scan_budget(text: str, limits: Limits) -> None:
    depth = structure = length = 0
    in_string = escaped = False
    for ch in text:
        if in_string:
            if ch == '"' and not escaped:
                in_string = False
                continue
            length += 1
            require(length <= limits.string_chars, "STRING_LIMIT", "encoded JSON string exceeds the length budget")
            escaped = ch == "\\" and not escaped
        elif ch == '"':
            in_string, escaped, length = True, False, 0
            structure += 1
        elif ch in "{}[],:":
            structure += 1
            if ch in "{[":
                depth += 1
                require(depth <= limits.depth, "NESTING_LIMIT", "JSON nesting exceeds the depth budget")
            elif ch in "}]":
                require(depth > 0, "JSON_SYNTAX", "unexpected JSON closing delimiter")
                depth -= 1
        require(structure <= limits.structural_tokens, "STRUCTURE_LIMIT", "JSON exceeds the structural-token budget")


def safe_text(value: str, field: str, *, key: bool = False) -> None:
    for ch in value:
        code = ord(ch)
        require(not 0xD800 <= code <= 0xDFFF, "UNICODE_SCALAR", f"{field} contains an unpaired surrogate")
        require(not key or (code >= 32 and code != 127), "CONTROL_KEY", f"{field} contains a control character")


def object_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        safe_text(key, "JSON member name", key=True)
        require(key not in result, "DUPLICATE_KEY", "JSON contains a repeated object member")
        result[key] = value
    return result


def parse_int(value: str) -> int:
    require(len(value.lstrip("-")) <= 20, "INTEGER_DIGITS", "JSON integer exceeds the u64 digit budget")
    return int(value)


def bad_scalar(_value: str) -> object:
    raise Rejected("JSON_NUMBER", "safetensors profile requires integer numbers and finite JSON")


def parse_header(text: str, limits: Limits) -> object:
    require(text.startswith("{"), "HEADER_START", "safetensors header must start with a JSON object")
    scan_budget(text, limits)
    try:
        decoder = json.JSONDecoder(
            object_pairs_hook=object_pairs, parse_int=parse_int,
            parse_float=bad_scalar, parse_constant=bad_scalar,
        )
        value, end = decoder.raw_decode(text)
    except json.JSONDecodeError as exc:
        raise Rejected("JSON_SYNTAX", f"invalid JSON at character {exc.pos}") from exc
    require(not text[end:].strip(" "), "HEADER_PADDING", "expected only ASCII spaces after the JSON object")
    return value


def tensor_span(value: object, payload: int, limits: Limits) -> tuple[int, int]:
    require(isinstance(value, dict), "TENSOR_OBJECT", "tensor descriptor must be an object")
    assert isinstance(value, dict)
    require(value.keys() == {"shape", "dtype", "data_offsets"}, "TENSOR_FIELDS",
            "tensor descriptor must contain exactly shape, dtype and data_offsets")
    dtype, shape, offsets = value["dtype"], value["shape"], value["data_offsets"]
    require(isinstance(dtype, str) and dtype in DTYPE_BYTES, "DTYPE", "tensor dtype is not in the supported scalar profile")
    require(isinstance(shape, list), "SHAPE", "tensor shape must be an array")
    require(len(shape) <= limits.rank, "RANK", f"tensor rank exceeds {limits.rank}")
    dims = [u64(dim, "shape dimension") for dim in shape]
    numel = 0 if 0 in dims else 1
    for dim in dims:
        numel = checked_mul(numel, dim, "shape product")
    expected_bytes = checked_mul(numel, DTYPE_BYTES[dtype], "element count times itemsize")
    require(isinstance(offsets, list) and len(offsets) == 2, "OFFSETS", "need exactly two data-relative offsets")
    start, end = (u64(n, "tensor offset") for n in offsets)
    require(start <= end, "SPAN_ORDER", "tensor end offset precedes start")
    require(end <= payload, "SPAN_RANGE", f"tensor span exceeds the {payload}-byte payload")
    require(end - start == expected_bytes, "SPAN_SIZE", "tensor span length does not match shape and dtype")
    require(start == end or start % limits.offset_alignment == 0, "SPAN_ALIGNMENT",
            f"the backend profile requires tensor starts aligned to {limits.offset_alignment} bytes")
    return start, end


def check_coverage(spans: list[tuple[int, int]], payload: int) -> None:
    cursor = 0
    for start, end in sorted(spans):
        require(start >= cursor, "OVERLAP", "sorted tensor spans overlap or an empty tensor lies inside another span")
        require(start == cursor, "HOLE", "tensor spans do not start at the next payload boundary")
        cursor = end
    require(cursor == payload, "TRAILING_BYTES", "payload has trailing unreferenced bytes")


def validate_metadata(value: object, payload: int, limits: Limits) -> dict:
    require(isinstance(value, dict), "ROOT_OBJECT", "header must be a tensor-name object")
    assert isinstance(value, dict)
    tensor_count = len(value) - int("__metadata__" in value)
    require(tensor_count <= limits.tensors, "TENSOR_LIMIT", f"header exceeds the {limits.tensors}-tensor budget")
    spans = []
    for name, descriptor in value.items():
        require(isinstance(name, str) and bool(name), "TENSOR_NAME", "tensor name must be a nonempty string")
        safe_text(name, "tensor name", key=True)
        if name == "__metadata__":
            require(isinstance(descriptor, dict), "METADATA_OBJECT", "__metadata__ must be a string-to-string object")
            for key, text in descriptor.items():
                require(isinstance(key, str) and isinstance(text, str), "METADATA_STRING", "__metadata__ entries must be strings")
                safe_text(key, "metadata key", key=True)
                safe_text(text, "metadata value")
        else:
            spans.append(tensor_span(descriptor, payload, limits))
    check_coverage(spans, payload)
    return {"tensor_count": tensor_count, "payload_bytes": payload}


def read_exact(source: BinaryIO, size: int, field: str) -> bytes:
    data = source.read(size)
    require(len(data) == size, "SHORT_READ", f"file ended while reading {field}; verify the checkpoint is complete and immutable")
    return data


def validate_file(path: Path, limits: Limits) -> dict:
    require(stat.S_ISREG(path.stat().st_mode), "FILE_TYPE", "supply a regular checkpoint file")
    with path.open("rb") as source:
        before = os.fstat(source.fileno())
        require(stat.S_ISREG(before.st_mode), "FILE_TYPE", "opened checkpoint is not a regular file")
        prefix = read_exact(source, 8, "header size")
        length = int.from_bytes(prefix, "little")
        payload = payload_size(before.st_size, length, limits)
        metadata = parse_header(decode_utf8(read_exact(source, length, "header")), limits)
        descriptor = validate_metadata(metadata, payload, limits)
        after = os.fstat(source.fileno())
        require((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns),
                "FILE_CHANGED", "checkpoint changed during validation; stage an immutable copy and rerun")
    return {"status": "valid", "header_bytes": length, **descriptor}


def rule_cases() -> list[tuple[str, str, Callable[[], object]]]:
    limits = Limits()

    def span(*, shape: object = None, dtype: object = "U8", offsets: object = None,
             payload: int = 4, profile: Limits = limits) -> tuple[int, int]:
        value = {"shape": [4] if shape is None else shape, "dtype": dtype,
                 "data_offsets": [0, 4] if offsets is None else offsets}
        return tensor_span(value, payload, profile)

    return [
        ("short fixed envelope", "FILE_PREFIX", lambda: payload_size(7, 1, limits)),
        ("truncated read", "SHORT_READ", lambda: read_exact(io.BytesIO(), 1, "envelope")),
        ("empty header", "HEADER_EMPTY", lambda: payload_size(8, 0, limits)),
        ("header over 64 MiB", "HEADER_LIMIT", lambda: payload_size(HEADER_MAX + 9, HEADER_MAX + 1, limits)),
        ("header exceeds file", "HEADER_RANGE", lambda: payload_size(9, 2, limits)),
        ("header length addition overflow guard", "HEADER_RANGE", lambda: payload_size(U64_MAX, U64_MAX, Limits(header_bytes=U64_MAX))),
        ("strict UTF-8", "UTF8", lambda: decode_utf8(bytes([255]))),
        ("JSON object start", "HEADER_START", lambda: parse_header("[]", limits)),
        ("unclosed JSON", "JSON_SYNTAX", lambda: parse_header("{", limits)),
        ("non-space header padding", "HEADER_PADDING", lambda: parse_header("{}\n", limits)),
        ("JSON nesting budget", "NESTING_LIMIT", lambda: scan_budget('{"a":[]}', Limits(depth=1))),
        ("JSON structure budget", "STRUCTURE_LIMIT", lambda: scan_budget("{}", Limits(structural_tokens=1))),
        ("JSON string budget", "STRING_LIMIT", lambda: scan_budget('{"ab":0}', Limits(string_chars=1))),
        ("numeric digit budget", "INTEGER_DIGITS", lambda: parse_int("1" * 21)),
        ("disallowed JSON nonfinite value", "JSON_NUMBER", lambda: bad_scalar("NaN")),
        ("duplicate tensor member", "DUPLICATE_KEY", lambda: object_pairs([("x", 1), ("x", 2)])),
        ("NUL in key", "CONTROL_KEY", lambda: safe_text(chr(0), "key", key=True)),
        ("unpaired surrogate", "UNICODE_SCALAR", lambda: safe_text(chr(0xD800), "value")),
        ("descriptor root type", "ROOT_OBJECT", lambda: validate_metadata([], 0, limits)),
        ("tensor count budget", "TENSOR_LIMIT", lambda: validate_metadata({"x": {}}, 0, Limits(tensors=0))),
        ("empty tensor name", "TENSOR_NAME", lambda: validate_metadata({"": {}}, 0, limits)),
        ("metadata object type", "METADATA_OBJECT", lambda: validate_metadata({"__metadata__": []}, 0, limits)),
        ("metadata value type", "METADATA_STRING", lambda: validate_metadata({"__metadata__": {"x": []}}, 0, limits)),
        ("tensor descriptor type", "TENSOR_OBJECT", lambda: tensor_span([], 0, limits)),
        ("missing tensor fields", "TENSOR_FIELDS", lambda: tensor_span({"shape": []}, 0, limits)),
        ("unknown dtype", "DTYPE", lambda: span(dtype="unsupported")),
        ("shape is not an array", "SHAPE", lambda: span(shape="4")),
        ("rank budget", "RANK", lambda: span(shape=[1, 4], profile=Limits(rank=1))),
        ("negative dimension", "INTEGER_RANGE", lambda: span(shape=[-1])),
        ("boolean dimension", "INTEGER_TYPE", lambda: span(shape=[True])),
        ("shape product overflow", "SIZE_OVERFLOW", lambda: span(shape=[U64_MAX, 2])),
        ("itemsize arithmetic overflow", "SIZE_OVERFLOW", lambda: span(shape=[U64_MAX], dtype="F32")),
        ("offset pair arity", "OFFSETS", lambda: span(offsets=[0])),
        ("inverted span", "SPAN_ORDER", lambda: span(offsets=[4, 0])),
        ("span exceeds payload", "SPAN_RANGE", lambda: span(offsets=[2, 6])),
        ("empty tensor claims bytes", "SPAN_SIZE", lambda: span(shape=[0])),
        ("backend offset alignment", "SPAN_ALIGNMENT", lambda: span(offsets=[1, 5], payload=5, profile=Limits(offset_alignment=2))),
        ("overlapping tensor spans", "OVERLAP", lambda: check_coverage([(0, 2), (1, 3)], 3)),
        ("unreferenced gap", "HOLE", lambda: check_coverage([(1, 3)], 3)),
        ("trailing unreferenced bytes", "TRAILING_BYTES", lambda: check_coverage([(0, 2)], 3)),
    ]


def self_test() -> dict:
    cases = rule_cases()
    receipt = []
    for name, expected, operation in cases:
        try:
            operation()
        except Rejected as exc:
            require(exc.code == expected, "SELF_TEST", f"{name}: expected {expected}, received {exc.code}")
        else:
            raise Rejected("SELF_TEST", f"{name}: expected {expected}, but operation accepted")
        receipt.append({"case": name, "expected": expected})
    positive = {
        "right": {"dtype": "U8", "shape": [2], "data_offsets": [1, 3]},
        "scalar": {"dtype": "U8", "shape": [], "data_offsets": [0, 1]},
        "empty": {"dtype": "U8", "shape": [0, 4], "data_offsets": [1, 1]},
        "__metadata__": {"purpose": "reference fixture"},
    }
    valid = validate_metadata(parse_header(json.dumps(positive), Limits()), 3, Limits())
    require(valid == {"tensor_count": 3, "payload_bytes": 3}, "SELF_TEST", "valid scalar and empty tensor fixture failed")
    require(len(receipt) == 40, "SELF_TEST", f"expected 40 rejection rules, got {len(receipt)}")
    return {"status": "passed", "rejection_rules": receipt, "valid_fixture": valid}


class Parser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        self.exit(2, f"[FAIL:ARGUMENT] {message}; use --help for the supported validation profile.\n")


def main() -> int:
    parser = Parser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, nargs="?", help="Validate an existing regular safetensors file.")
    parser.add_argument("--self-test", action="store_true", help="Run the rejection rules and valid control.")
    parser.add_argument("--emit-dir", type=Path, help="Write a JSON rule receipt (no checkpoint payloads).")
    parser.add_argument("--json", action="store_true", help="Print structured results.")
    parser.add_argument("--offset-alignment", type=int, default=1, help="Optional power-of-two backend offset alignment in bytes.")
    args = parser.parse_args()
    a = args.offset_alignment
    if not 1 <= a <= 65536 or a & (a - 1):
        parser.error("--offset-alignment must be a power of two from 1 through 65536")
    if args.checkpoint and (args.self_test or args.emit_dir):
        parser.error("validate a checkpoint or run/emit the rule suite, not both")
    if not (args.checkpoint or args.self_test or args.emit_dir):
        parser.error("supply a checkpoint, --self-test or --emit-dir")
    try:
        result = validate_file(args.checkpoint, Limits(offset_alignment=a)) if args.checkpoint else self_test()
        if args.emit_dir:
            args.emit_dir.mkdir(parents=True, exist_ok=True)
            path = args.emit_dir / "safetensors-validation-rules.json"
            with path.open("x", encoding="utf-8") as output:
                json.dump(result, output, indent=2)
                output.write("\n")
    except Rejected as exc:
        remedy = "correct the fixture or rebuild the checkpoint with a compatible trusted writer"
        print(f"[FAIL:{exc.code}] {exc}; {remedy}.", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"[FAIL:IO] {exc}; verify the input path and use a writable directory without an existing receipt.", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(result, indent=2))
    elif args.checkpoint:
        print(f"Valid header: {result['tensor_count']} tensors, {result['payload_bytes']} payload bytes.")
    else:
        print(f"Passed {len(result['rejection_rules'])} rejection rules and the valid fixture.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
