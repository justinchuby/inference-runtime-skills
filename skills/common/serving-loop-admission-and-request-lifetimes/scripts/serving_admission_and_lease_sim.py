#!/usr/bin/env python3
"""Model serving credits, sendable-delta writes and asynchronous slot retirement."""

from __future__ import annotations

import argparse
import heapq
import json
import math
import sys
from collections import Counter
from dataclasses import dataclass
from typing import NamedTuple


class Credit(NamedTuple):
    input_bytes: int
    queued_tokens: int
    kv_bytes: int
    pinned_bytes: int


ZERO = Credit(0, 0, 0, 0)
CAP = Credit(8_192, 256, 64 << 20, 256 << 10)
NEED = Credit(4_096, 128, 32 << 20, 128 << 10)


def debit(left: Credit, right: Credit, sign: int) -> Credit:
    return Credit(*(a + sign * b for a, b in zip(left, right)))


def limit(used: Credit, cap: Credit) -> str | None:
    return next((name for name, a, b in zip(Credit._fields, used, cap) if a > b), None)


@dataclass(frozen=True)
class Request:
    arrival_ms: float
    credit: Credit
    cancel_ms: float | None = None


def simulate(requests: list[Request], *, bounded: bool, fence_safe: bool) -> dict:
    """Events are (time, deterministic order, operation, request ID)."""
    pending: list[tuple[float, int, str, int]] = []
    sequence = 0

    def schedule(time: float, operation: str, req: int) -> None:
        nonlocal sequence
        heapq.heappush(pending, (time, sequence, operation, req))
        sequence += 1

    for req, request in enumerate(requests):
        schedule(request.arrival_ms, "queued", req)
        if request.cancel_ms is not None:
            schedule(request.cancel_ms, "cancel", req)

    slots: dict[int, int] = {}
    owned: dict[int, int] = {}
    state: dict[int, str] = {}
    outstanding: dict[int, set[str]] = {}
    live: Credit = ZERO
    peak: Credit = ZERO
    released_work: set[int] = set()
    counts: Counter = Counter()
    rejections: Counter = Counter()
    transitions: Counter = Counter()
    drained_at: dict[int, float] = {}
    drain_times: list[float] = []

    def enter(req: int, new: str) -> None:
        transitions[f"{state.get(req, 'arrival')}->{new}"] += 1
        state[req] = new

    def release_work(req: int) -> None:
        nonlocal live
        if req not in released_work:
            live = debit(live, Credit(0, requests[req].credit.queued_tokens, 0, 0), -1)
            released_work.add(req)

    def reclaim(req: int, now: float) -> None:
        nonlocal live
        release_work(req)
        release = requests[req].credit._replace(queued_tokens=0)
        live = debit(live, release, -1)
        del slots[owned[req]]
        enter(req, "reclaimed")
        drain_times.append(now - drained_at.pop(req))

    def drain(req: int, now: float) -> None:
        if state.get(req) in ("admitted", "running"):
            enter(req, "draining")
            drained_at[req] = now
            if not fence_safe or not outstanding[req]:
                reclaim(req, now)

    while pending:
        now, _, event, req = heapq.heappop(pending)
        if event == "queued":
            enter(req, event)
            need = requests[req].credit
            if (dimension := limit(need, CAP)) is not None:
                rejections[f"413:{dimension}"] += 1
                enter(req, "reclaimed")
                continue
            wanted = debit(live, need, 1)
            dimension = limit(wanted, CAP)
            if bounded and dimension:
                rejections[f"429:{dimension}"] += 1
                enter(req, "reclaimed")
                continue
            if dimension:
                counts["modeled_oom_admissions"] += 1
            slot = next(index for index in range(len(slots) + 1) if index not in slots)
            if any(
                owned[old] == slot and fences
                for old, fences in outstanding.items()
            ):
                counts["live_slot_collisions"] += 1
            slots[slot] = req
            owned[req] = slot
            outstanding[req] = set()
            live = wanted
            peak = Credit(*(max(a, b) for a, b in zip(live, peak)))
            enter(req, "admitted")
            counts["admitted"] += 1
            schedule(now + 1, "running", req)
        elif event == "running" and state[req] == "admitted":
            enter(req, event)
            release_work(req)
            for name, delay in (("graph", 4), ("dma", 7), ("rdma", 12)):
                outstanding[req].add(name)
                schedule(now + delay, name, req)
            schedule(now + 5, "finish", req)
        elif event in ("cancel", "finish"):
            drain(req, now)
        elif event in ("graph", "dma", "rdma"):
            slot = owned[req]
            if slot in slots and slots[slot] != req:
                counts["stale_writes_into_new_owner"] += 1
            outstanding[req].remove(event)
            if state[req] == "draining" and not outstanding[req]:
                reclaim(req, now)

    return {
        "admitted": counts["admitted"],
        "refusals": dict(sorted(rejections.items())),
        "modeled_oom_admissions": counts["modeled_oom_admissions"],
        "peak_credits": peak._asdict(),
        "transitions": dict(sorted(transitions.items())),
        "live_slot_collisions": counts["live_slot_collisions"],
        "stale_writes_into_new_owner": counts["stale_writes_into_new_owner"],
        "max_drain_ms": max(drain_times, default=0),
        "pool_recovery_percent": 100 if live == ZERO and not slots and not any(outstanding.values()) else 0,
    }


def frames(deltas: list[float], terminal_ms: float, k: int) -> list[tuple[float, int]]:
    """Return ideal (write time, ready tokens) for a writable connection."""
    events: list[tuple[float, int]] = []
    ready = 0
    deadline = math.inf

    def flush(now: float) -> None:
        nonlocal ready, deadline
        events.append((now, ready))
        ready = 0
        deadline = math.inf

    for index, now in enumerate(deltas):
        if deadline <= now:
            flush(deadline)
        if not ready:
            deadline = now + 10
        ready += 1
        if index == 0 or ready == k:
            flush(now)
    if deadline < terminal_ms:
        flush(deadline)
    flush(terminal_ms)
    return events


def report(k: int, interval_ms: float, fixed_write_us: float) -> dict:
    burst = [Request(0, NEED) for _ in range(10)]
    canceled = [Request(0, NEED, 2), Request(3, NEED)]
    deltas = [5 + i * interval_ms for i in range(160)]
    end = deltas[-1] + interval_ms
    naive, coalesced = frames(deltas, end, 1), frames(deltas, end, k)
    return {
        "admission": {
            "bounded": simulate(burst, bounded=True, fence_safe=True),
            "unbounded": simulate(burst, bounded=False, fence_safe=True),
        },
        "leases": {
            "immediate_reclaim": simulate(canceled, bounded=True, fence_safe=False),
            "fence_gated": simulate(canceled, bounded=True, fence_safe=True),
        },
        "sse": {
            "assumption": "Writable socket; one modeled write syscall per flush; combined terminal when pending",
            "naive_ttft_ms": naive[0][0],
            "coalesced_ttft_ms": coalesced[0][0],
            "naive_writes": len(naive),
            "coalesced_writes": len(coalesced),
            "write_reduction_x": len(naive) / len(coalesced),
            "naive_fixed_cpu_ms": len(naive) * fixed_write_us / 1_000,
            "coalesced_fixed_cpu_ms": len(coalesced) * fixed_write_us / 1_000,
        },
    }


def self_test() -> None:
    def require(condition: bool, reason: str) -> None:
        if not condition:
            raise ValueError(f"{reason}; inspect event order, budget arithmetic and flush rules")

    demo = report(8, 0.8, 200)
    require(demo["admission"]["bounded"]["refusals"] == {"429:input_bytes": 8}, "burst credit limit missed")
    require(demo["admission"]["unbounded"]["modeled_oom_admissions"] == 8, "negative admission control did not exceed capacity")
    for resource, cap in CAP._asdict().items():
        other = ZERO._replace(**{resource: cap})
        case = simulate([Request(0, other)] * 2, bounded=True, fence_safe=True)
        require(case["refusals"] == {f"429:{resource}": 1}, f"{resource} did not independently gate admission")
    require(demo["leases"]["immediate_reclaim"]["stale_writes_into_new_owner"] > 0, "negative lifetime control failed to collide")
    safe = demo["leases"]["fence_gated"]
    require(safe["live_slot_collisions"] == 0 and safe["stale_writes_into_new_owner"] == 0, "fence-gated slot collided")
    require(safe["pool_recovery_percent"] == 100 and safe["max_drain_ms"] == 11, "pool or last-fence timing mismatch")
    sse = demo["sse"]
    require(sse["naive_ttft_ms"] == sse["coalesced_ttft_ms"] == 5, "first flush delayed")
    require(5 <= sse["write_reduction_x"] <= 8, "fast sendable fixture missed its write reduction")
    require(frames([1, 3, 5, 15, 17], 18, 8) == [(1, 1), (13, 2), (18, 2)], "timer or terminal flush mismatch")


class Parser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        self.exit(2, f"[FAIL:ARGUMENT] {message}; use --help for valid ranges.\n")


def main() -> int:
    parser = Parser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="Run boundary and negative controls.")
    parser.add_argument("--json", action="store_true", help="Emit the complete structured receipt.")
    parser.add_argument("--tokens-per-frame", type=int, default=8, help="Ready-token threshold (1..128).")
    parser.add_argument("--sendable-gap-ms", type=float, default=0.8, help="Uniform gap between sendable deltas.")
    parser.add_argument("--fixed-write-us", type=float, default=200, help="Modeled fixed CPU cost per write.")
    args = parser.parse_args()
    if not 1 <= args.tokens_per_frame <= 128:
        parser.error("--tokens-per-frame must be between 1 and 128")
    if not all(math.isfinite(v) and 0 < v <= 1e6 for v in (args.sendable_gap_ms, args.fixed_write_us)):
        parser.error("gap and write cost must be finite and in (0, 1e6]")
    if args.self_test:
        try:
            self_test()
        except ValueError as exc:
            print(f"[FAIL:SELF_TEST] {exc}", file=sys.stderr)
            return 1
        print(json.dumps({"self_test": "passed"}) if args.json else "Self-test passed.")
        return 0
    result = report(args.tokens_per_frame, args.sendable_gap_ms, args.fixed_write_us)
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        bounded = result["admission"]["bounded"]
        safe = result["leases"]["fence_gated"]
        sse = result["sse"]
        print(f"Bounded refusals: {bounded['refusals']}; unbounded modeled OOM admissions: "
              f"{result['admission']['unbounded']['modeled_oom_admissions']}")
        print(f"Fence-gated collisions: {safe['live_slot_collisions']}; pool recovery: {safe['pool_recovery_percent']}%")
        print(f"TTFT {sse['coalesced_ttft_ms']:.2f} ms; {sse['write_reduction_x']:.2f}x fewer modeled writes.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
