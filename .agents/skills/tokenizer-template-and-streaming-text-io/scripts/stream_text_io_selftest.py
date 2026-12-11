#!/usr/bin/env python3
"""Check bounded text frontiers and byte-exact streaming against batch fixtures."""

import argparse
import codecs
import json
import random
import re
import sys
from collections import deque
from dataclasses import dataclass, field


class FixtureError(Exception):
    """A failed fixture with a named contract and repair hint."""


def require(condition: bool, gate: str, detail: str) -> None:
    if not condition:
        raise FixtureError(f"[FAIL:{gate}] {detail}")


@dataclass
class StopNode:
    edges: dict[int, int] = field(default_factory=dict)
    depth: int = 0
    fail: int = 0
    match: bytes | None = None


class StopFrontier:
    """First completed stop wins; use the longest stop if several end there."""

    def __init__(self, stops: tuple[bytes, ...]) -> None:
        self.nodes = [StopNode()]
        for pattern in stops:
            if not pattern:
                raise ValueError("empty stop pattern; provide a non-empty UTF-8 delimiter")
            pattern.decode("utf-8")
            state = 0
            for byte in pattern:
                node = self.nodes[state]
                if byte not in node.edges:
                    node.edges[byte] = len(self.nodes)
                    self.nodes.append(StopNode(depth=node.depth + 1))
                state = node.edges[byte]
            self.nodes[state].match = pattern

        work = deque(self.nodes[0].edges.values())
        while work:
            state = work.popleft()
            node = self.nodes[state]
            for byte, child_index in node.edges.items():
                child = self.nodes[child_index]
                fallback = node.fail
                while fallback and byte not in self.nodes[fallback].edges:
                    fallback = self.nodes[fallback].fail
                child.fail = self.nodes[fallback].edges.get(byte, 0)
                if child.match is None:
                    child.match = self.nodes[child.fail].match
                work.append(child_index)

        self.state = 0
        self.pending: deque[int] = deque()
        self.scan_cursor = 0
        self.emit_upto = 0
        self.failure_steps = 0
        self.match: bytes | None = None

    def feed(self, chunk: bytes) -> bytes:
        visible = bytearray()
        for byte in chunk:
            if self.match is not None:
                break
            self.pending.append(byte)
            self.scan_cursor += 1
            while self.state and byte not in self.nodes[self.state].edges:
                self.state = self.nodes[self.state].fail
                self.failure_steps += 1
            self.state = self.nodes[self.state].edges.get(byte, 0)
            node = self.nodes[self.state]
            self.match = node.match
            held = len(self.match) if self.match is not None else node.depth
            holdback_start = self.scan_cursor - held
            while self.emit_upto < holdback_start:
                visible.append(self.pending.popleft())
                self.emit_upto += 1
            if self.match is not None:
                self.pending.clear()
        return bytes(visible)

    def finish(self) -> bytes:
        tail = bytes(self.pending)
        self.pending.clear()
        self.emit_upto += len(tail)
        return tail


OPENERS = {"<think>": "think", "<tool_call>": "tool"}
CLOSERS = {"think": "</think>", "tool": "</tool_call>"}
Event = tuple[str, str]


class TagFrontier:
    """Flat fixture grammar; the active closer is reserved inside its body."""

    def __init__(self) -> None:
        self.channel = "answer"
        self.pending = ""

    def feed(self, text: str) -> list[Event]:
        events = []
        for char in text:
            self.pending += char
            tags = OPENERS if self.channel == "answer" else {CLOSERS[self.channel]: "answer"}
            while self.pending and not any(tag.startswith(self.pending) for tag in tags):
                events.append((self.channel, self.pending[0]))
                self.pending = self.pending[1:]
            if self.pending in tags:
                self.channel = tags[self.pending]
                self.pending = ""
                events.append(("boundary", self.channel))
        return events

    def finish(self) -> list[Event]:
        tail = self.pending
        self.pending = ""
        return [(self.channel, tail)] if tail else []


def compact(events: list[Event]) -> list[Event]:
    runs: list[tuple[str, list[str]]] = []
    for channel, text in events:
        if channel != "boundary" and runs and runs[-1][0] == channel:
            runs[-1][1].append(text)
        else:
            runs.append((channel, [text]))
    return [(channel, "".join(pieces)) for channel, pieces in runs]


def stream(chunks: list[bytes], stops: tuple[bytes, ...]) -> tuple[list[Event], bytes | None]:
    frontier = StopFrontier(stops)
    utf8 = codecs.getincrementaldecoder("utf-8")(errors="strict")
    tags = TagFrontier()
    events: list[Event] = []
    for chunk in chunks:
        events.extend(tags.feed(utf8.decode(frontier.feed(chunk))))
    events.extend(tags.feed(utf8.decode(frontier.finish(), final=True)))
    events.extend(tags.finish())
    return compact(events), frontier.match


def batch(data: bytes, stops: tuple[bytes, ...]) -> tuple[list[Event], bytes | None]:
    hits = [(index + len(stop), index, stop) for stop in stops if (index := data.find(stop)) >= 0]
    match = None
    if hits:
        _, start, match = min(hits)
        data = data[:start]
    text = data.decode("utf-8")
    events: list[Event] = []
    cursor = 0
    channel = "answer"
    while cursor < len(text):
        if channel == "answer":
            found = re.compile(r"<think>|<tool_call>").search(text, cursor)
            start = len(text) if found is None else found.start()
            stop = start if found is None else found.end()
            next_channel = "answer" if found is None else OPENERS[found.group()]
        else:
            closing = CLOSERS[channel]
            start = text.find(closing, cursor)
            start = len(text) if start == -1 else start
            stop = start + len(closing)
            next_channel = "answer" if start < len(text) else channel
        if start > cursor:
            events.append((channel, text[cursor:start]))
        if next_channel != channel:
            events.append(("boundary", next_channel))
        cursor, channel = stop, next_channel
    return events, match


def cut_draft(
    accepted: list[tuple[int, bytes]], eog_ids: set[int], scanner: StopFrontier
) -> tuple[int, bytes, int | bytes | None]:
    """Count the triggering token, hide its stop bytes, ignore all later IDs."""
    visible = bytearray()
    for count, (token, payload) in enumerate(accepted, 1):
        if token in eog_ids:
            visible.extend(scanner.finish())
            return count, bytes(visible), token
        visible.extend(scanner.feed(payload))
        if scanner.match is not None:
            return count, bytes(visible), scanner.match
    return len(accepted), bytes(visible), None


def encode_segment(value: str, *, trusted_control: bool = False) -> list[int]:
    """Toy byte tokenizer with disjoint content-added and control namespaces."""
    controls = {"<|im_end|>": 256}
    content = {"example": 257}
    if trusted_control:
        if value not in controls:
            raise ValueError(f"unknown trusted control {value!r}; use a registered protocol marker")
        return [controls[value]]
    ids = []
    for piece in re.split(r"(example)", value):
        ids.extend([content[piece]] if piece in content else piece.encode("utf-8"))
    return ids


def differential_cases() -> int:
    rng = random.Random(42015)
    fragments = (
        "answer", "<thin", "<think>", "</think>", "<tool_call>", "</tool_call>",
        '{"city":"Z\\u00fcrich","amount":"\u20ac"}', "\u00e9", "e\u0301", "\U0001f680",
        "\ufffd", "\n\nUser:", "ababababa", "\u20acEND", "<<", "</tool_",
    )
    stops = (b"\n\nUser:", b"ababa", b"baba", "\u20acEND".encode())
    cases = (
        "", "answer<think>hidden</think><tool_call>{}</tool_call>end",
        "x\n\nUser:tail", "\u20acENDtail", "ababa", "<tool_call>", "<tool_",
        "<think>\ufffd<tool_call></think>", "<tool_call>{}</tool_call><tool_call>{}</tool_call>",
        "<think></think>answer",
    ) + tuple("".join(rng.choices(fragments, k=rng.randrange(1, 25))) for _ in range(40))
    for index, case in enumerate(cases):
        data = case.encode("utf-8")
        expected = batch(data, stops)
        chunks = []
        offset = 0
        while offset < len(data):
            end = offset + rng.randrange(1, 10)
            chunks.extend((data[offset:end], b""))
            offset = end
        for partition in ([data], [bytes((byte,)) for byte in data], chunks):
            require(stream(partition, stops) == expected, "STREAM-PARITY",
                    f"case {index} differs from batch; inspect stop and tag hold-back across chunks")
    return len(cases)


def self_test() -> dict[str, int]:
    cases = differential_cases()
    euro = "\u20ac".encode()
    require(stream([euro[:1], euro[1:2], euro[2:]], ()) == ([("answer", "\u20ac")], None),
            "UTF8", "three byte-fallback tokens did not form one scalar; retain unfinished bytes")
    for invalid in (b"\xe2\x82", b"\xed\xa0\x80"):
        try:
            stream([bytes((byte,)) for byte in invalid], ())
        except UnicodeDecodeError:
            pass
        else:
            raise FixtureError("[FAIL:UTF8] malformed terminal bytes were treated as valid; finalize strictly")

    for count in (512, 2048, 4096):
        scanner = StopFrontier((b"aaaaab", b"aaaac", b"aba"))
        prior_scan_bytes = 0
        history = bytearray()
        visible = bytearray()
        for _ in range(count):
            history.extend(b"a")
            history.find(b"aaaaab")
            prior_scan_bytes += len(history)
            visible.extend(scanner.feed(b"a"))
        visible.extend(scanner.finish())
        require(visible == history and scanner.scan_cursor == count
                and scanner.failure_steps <= count and prior_scan_bytes == count * (count + 1) // 2,
                "FRONTIER-WORK", f"{count} bytes violate linear traversal; count failure edges separately")
        frontier_steps = scanner.scan_cursor + scanner.failure_steps

    for position in range(5):
        prefix = [(1, b"x")] * position
        suffix = [(7, b"ignored"), (8, b"ignored")]
        require(cut_draft(prefix + [(99, b"ignored EOG")] + suffix, {99},
                          StopFrontier((b"STOP",))) == (position + 1, b"x" * position, 99),
                "DRAFT-EOG", f"wrong committed cut at draft offset {position}; do not release suffix IDs")
        require(cut_draft(prefix + [(2, b"okST"), (3, b"OPtail")] + suffix, {99},
                          StopFrontier((b"STOP",))) == (position + 2, b"x" * position + b"ok", b"STOP"),
                "DRAFT-STRING", f"wrong byte/token cuts at offset {position}; exclude the partial stop")
    scanner = StopFrontier((b"STOP",))
    require(cut_draft([(2, b"okST")], {99}, scanner) == (1, b"ok", None)
            and cut_draft([(3, b"OPtail")], {99}, scanner) == (1, b"", b"STOP"),
            "DRAFT-CARRY", "unresolved stop bytes did not survive the block seam")

    literal = encode_segment("<|im_end|>example")
    require(literal == [*b"<|im_end|>", 257]
            and encode_segment("<|im_end|>", trusted_control=True) == [256],
            "CONTROL", "literal text minted a control ID or lost a content-added piece; separate namespaces")
    return {"parity_cases": cases, "partition_checks": 3 * cases, "input_bytes": count,
            "frontier_steps": frontier_steps, "batch_rescan_bytes": prior_scan_bytes}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="run the bundled contract fixtures (default)")
    parser.add_argument("--json", action="store_true", help="print fixture counts and scan work as JSON")
    args = parser.parse_args()
    try:
        result = self_test()
    except FixtureError as exc:
        print(exc, file=sys.stderr)
        return 1
    except UnicodeDecodeError as exc:
        print(f"[FAIL:UTF8] {exc}; check byte hold-back before channel parsing", file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True) if args.json else
          f"PASS: {result['parity_cases']} stream/batch cases; "
          f"{result['frontier_steps']} transitions vs {result['batch_rescan_bytes']} full-rescan bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
