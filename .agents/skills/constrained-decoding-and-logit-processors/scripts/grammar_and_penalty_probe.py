#!/usr/bin/env python3
"""Verify bounded literal grammar, byte-mask, and branch-history fixtures."""

import argparse
import codecs
import json
import struct
import sys
from collections import Counter
from dataclasses import dataclass, field


class FixtureError(Exception):
    """The named grammar or sampler contract did not hold."""


def require(condition: bool, gate: str, detail: str) -> None:
    if not condition:
        raise FixtureError(f"[FAIL:{gate}] {detail}")


@dataclass
class TrieNode:
    edges: dict[int, "TrieNode"] = field(default_factory=dict)
    terminal: bool = False


def make_trie(rules: tuple[bytes, ...]) -> TrieNode:
    root = TrieNode()
    for rule in rules:
        node = root
        for byte in rule:
            node = node.edges.setdefault(byte, TrieNode())
        node.terminal = True
    return root


def ordinary_match(rules: tuple[bytes, ...], source: bytes) -> tuple[bool, int]:
    steps = 0
    accepted = False
    for rule in rules:
        for actual, expected in zip(source, rule):
            steps += 1
            if actual != expected:
                break
        else:
            accepted |= len(source) == len(rule)
    return accepted, steps


def factored_match(root: TrieNode, source: bytes) -> tuple[bool, int]:
    node = root
    for steps, byte in enumerate(source, 1):
        if byte not in node.edges:
            return False, steps
        node = node.edges[byte]
    return node.terminal, len(source)


class DepthLimit(ValueError):
    """Nesting would exceed the configured stack budget."""


def nested_accepts(text: str, *, max_depth: int) -> bool:
    """Bounded recognizer for value := '[' value? ']'."""
    def value(index: int, depth: int) -> int | None:
        if text[index:index + 1] != "[":
            return None
        if depth > max_depth:
            raise DepthLimit(f"depth {depth} at offset {index} exceeds max_depth={max_depth}")
        index += 1
        if text[index:index + 1] == "[":
            child_end = value(index, depth + 1)
            if child_end is None:
                return None
            index = child_end
        return index + 1 if text[index:index + 1] == "]" else None

    return value(0, 1) == len(text)


@dataclass(frozen=True)
class LiteralState:
    offset: int = 0
    utf8: tuple[bytes, int] = (b"", 0)


def advance(literal: bytes, state: LiteralState, piece: bytes) -> LiteralState | None:
    decoder = codecs.getincrementaldecoder("utf-8")(errors="strict")
    decoder.setstate(state.utf8)
    try:
        decoder.decode(piece)
    except UnicodeDecodeError:
        return None
    if not piece or not literal.startswith(piece, state.offset):
        return None
    return LiteralState(state.offset + len(piece), decoder.getstate())


def mask_words(literal: bytes, state: LiteralState, vocab: tuple[bytes | None, ...]) -> list[int]:
    """None denotes EOG; empty bytes are an ineligible protocol token."""
    mask = [0] * ((len(vocab) + 31) // 32)
    for token_id, piece in enumerate(vocab):
        if piece is None:
            legal = state.offset == len(literal) and not state.utf8[0]
        else:
            legal = advance(literal, state, piece) is not None
        if legal:
            mask[token_id // 32] |= 1 << (token_id % 32)
    return mask


@dataclass(frozen=True)
class TreeNode:
    token_id: int
    parent: int | None


def row_history(committed: list[int], tree: list[TreeNode], parent: int | None) -> list[int]:
    suffix = []
    while parent is not None:
        node = tree[parent]
        suffix.append(node.token_id)
        parent = node.parent
    return committed + list(reversed(suffix))


def fp32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", value))[0]


def repetition(logits: list[float], history: list[int], factor: float) -> list[float]:
    seen = set(history)
    scores = [fp32(logit) for logit in logits]
    factor = fp32(factor)
    return [fp32(score * factor if score < 0 else score / factor) if token in seen else score
            for token, score in enumerate(scores)]


def self_test() -> dict[str, int | list[int]]:
    prefix = b"shared-key::"
    rules = tuple(prefix + bytes((tail,)) for tail in range(32, 64))
    factored = make_trie(rules)
    for text in (*rules, prefix, prefix + b"@", b"x", rules[0] + b"x", b""):
        require(ordinary_match(rules, text)[0] == factored_match(factored, text)[0],
                "GRAMMAR-LANGUAGE", f"factoring changed acceptance for {text!r}; retain all terminal branches")
    before = ordinary_match(rules, prefix)[1]
    after = factored_match(factored, prefix)[1]
    require((before, after) == (384, 12), "GRAMMAR-WORK",
            f"shared-prefix comparisons were {before}/{after}, expected 384/12; check trie traversal")

    require(nested_accepts("[[[]]]", max_depth=3) and not nested_accepts("[[]", max_depth=3),
            "GRAMMAR-DEPTH", "valid cap-boundary nesting or missing closer was mishandled")
    try:
        nested_accepts("[[[[]]]]", max_depth=3)
    except DepthLimit:
        pass
    else:
        raise FixtureError("[FAIL:GRAMMAR-DEPTH] depth 4 reached with cap 3; check before stack growth")

    euro = "\u20ac".encode()
    vocab = (b"\xe2", b"\x82", b"\xac", b"\x82\xac", euro, b"\xe2\x82", b"A", None,
             b"\xed\xa0\x80", b"\xc0\xaf", b"\xe2\x28", b"") + (b"?",) * 20 + (b"\xac",)
    state = LiteralState()
    for index, (piece, expected) in enumerate((
        (b"\xe2", [0b110001, 0]),
        (b"\x82", [0b001010, 0]),
        (b"\xac", [0b000100, 1]),
    )):
        actual = mask_words(euro, state, vocab)
        require(actual == expected, "BYTE-MASK",
                f"state {index} produced {actual}, expected {expected}; inspect unfinished UTF-8 bytes")
        successor = advance(euro, state, piece)
        if successor is None:
            raise FixtureError(f"[FAIL:BYTE-MASK] valid piece {piece.hex()} rejected at state {index}")
        state = successor
    require(state == advance(euro, LiteralState(), euro), "BYTE-MASK",
            "split and complete byte tokens produced different accepting states")
    terminal = mask_words(euro, state, vocab)
    require(terminal == [1 << 7, 0], "BYTE-EOG",
            f"accepting state produced {terminal}; only EOG must remain visible")

    committed = [0, 0]
    tree = [TreeNode(1, None), TreeNode(2, None), TreeNode(0, 0), TreeNode(3, 0)]
    logits = [2.0, -3.0, 5.0, -6.0]
    serial = ([0, 0], [0, 0, 1], [0, 0, 2], [0, 0, 1, 0])
    expected = ([1.0, -3.0, 5.0, -6.0], [1.0, -6.0, 5.0, -6.0],
                [1.0, -3.0, 2.5, -6.0], [1.0, -6.0, 5.0, -6.0])
    flat = repetition(logits, committed + [node.token_id for node in tree], 2.0)
    for index, parent in enumerate((None, 0, 1, 2)):
        history = row_history(committed, tree, parent)
        scores = repetition(logits, history, 2.0)
        require(history == serial[index] and scores == expected[index] and scores != flat,
                "PENALTY-ANCESTRY", f"row {index} got history {history}, scores {scores}; exclude siblings/future IDs")
    counts = Counter(row_history(committed, tree, 2))
    require(counts[0] == 3 and counts[2] == 0, "PENALTY-COUNTS",
            f"frequency history {dict(counts)} lost multiplicity or included a sibling")
    return {"unfactored_prefix_checks": before, "factored_prefix_checks": after,
            "depth_cap": 3, "terminal_mask_words": terminal, "ancestry_rows": len(serial)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="run the bundled contract fixtures (default)")
    parser.add_argument("--json", action="store_true", help="print fixture counts and terminal mask as JSON")
    args = parser.parse_args()
    try:
        result = self_test()
    except FixtureError as exc:
        print(exc, file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True) if args.json else
          f"PASS: {result['unfactored_prefix_checks']} vs {result['factored_prefix_checks']} prefix checks; "
          f"depth limit, UTF-8 mask and {result['ancestry_rows']} ancestry rows agree")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
