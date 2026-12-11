# End-to-end inference engineering recipes

These are reproducible **sizing and diagnosis examples**, not measured model
benchmarks. Replace every illustrative byte count and rate with the matching
checkpoint, device, operating-system budget and trace before claiming a win.
Use the [capacity worksheet](../../skills/router/references/capacity-and-roofline-feasibility-worksheet.md)
and [Day-0 checklist](new-model-bring-up.md) for the input and quality contracts.

## A. Make `Qwen3-30B-A3B` 2x faster

### A1 · Define the win and record the baseline

Target **committed** decode at batch size one: `48 -> 96 tok/s`, same model,
context distribution, tokenizer, greedy/quality contract and thermal state.
Keep time to first token and tail time per output token as independent
metrics. The example uses one fixed-context workload and `180 GB/s`
sustained DRAM bandwidth; it does not prescribe a quality tier or hardware.
Record `baseline.json` with the artifact hashes, context, concurrency,
reference policy, active format, and prefill/decode clock domains.
Capture actual execution intervals and route IDs; compute union duration
before declaring a host bubble. Use the same context in candidate runs.

### A2 · Do not size from “30B” or “A3B”

Assume an 18 GB serialized container; measure this from the actual shards.
For the hypothetical packed representation, 48 banks × 128 experts ×
`2,500,000 B` per expert plus `750,000,000 B` dense/shared = `16.11 GB`
resident. The dense/shared number represents one physical set per device
in this ledger. Activation sparsity does not remove resident allocations.

For one row routed to eight experts per bank, one cold read per selected
expert is `48*8*2,500,000 = 960,000,000 B`. Add `0.75 GB` dense/shared
to get `1.71 GB` active weights; add `0.54 GB` of measured-or-estimated
KV/activation/readout traffic to get `2.25 GB` per step.
For multi-row work compute the **per-bank union**. With independent uniform
routes, `U(m) = 128*(1-(15/16)^m)` gives `8` at `m=1`, and
`14911/512 = 29.123046875` at `m=4`. Real steps can have a smaller or
larger union and different cache reuse; log actual IDs and bytes. Never
multiply the A3B label by format bits and call it a DRAM counter.

### A3 · Reject the fixed-traffic target before touching an ISA

- Bandwidth floor: `2.25e9 / 180e9 = 12.5 ms`, or at most `80 tok/s`.
- With `1 ms` independently measured serialized work, the ceiling drops to `1/0.0135 ≈ 74.07 tok/s`.
- At `96 tok/s`, step budget is `10.4167 ms`. After `1 ms` serial, the byte envelope is `1.695 GB`.
- If route sorting is only `4 ms` of the `20.8333 ms` baseline, deleting it entirely yields at most `20.8333 / 16.8333 ≈ 1.238x`.

This rules out fixed-byte dispatch as the sole route to 2x under these
assumptions. Check the bandwidth counter; do not use a marketing copy rate
or count the same queue gap in both bandwidth and serial time.

### A4 · Price one small-M candidate, then speculation and format

`M` is input rows; `M_e` is rows actually routed to a given expert.
Histogram expert bins, including the zero/one-row tail and the hot experts.
In an illustrative sweep, a vector route costs `8 us * M_e` per bin;
a packed grouped leaf costs `18 us + 3 us * M_e`, including sorting/setup.
It loses at `M_e=3` (`24 < 27 us`), wins narrowly at 4 (`32 > 30 us`),
and can lose again if its activation scatter adds more than `2 us`.
Use this as the shape test, not a shipping threshold.

For four verification rows the modeled routed read becomes
`29.123046875*48*2,500,000 = 3,494,765,625 B`. With `0.75 GB` shared
weights and `0.80 GB` other traffic, verify moves `5,044,765,625 B`.
Expected committed tokens are `1 + P(A>=1) + P(A>=2) + P(A>=3)` for
this verify policy, with one base commit and at most three accepted
drafts. With survivals `0.75,0.50,0.25`, useful work is `2.5` tokens.
At `180 GB/s` and `2 ms` serial drafting/setup, it is at most about
`83.3 tok/s` for this cohort, below the goal. Measure the accepted-depth
histogram by context and load; bypass if measured committed-token goodput
falls or tails rise. Stop at an emitted end marker and do not count drafts.

A candidate reducing expert physical reads to `1.5 MB` each moves
`0.576 GB` routed. With the same `0.75 GB` dense and `0.54 GB` other,
`1.866 GB` does **not** fit the `1.695 GB` budget. If a separate legal
state/reuse change reduces other traffic to `0.34 GB`, `1.666 GB` gives
`9.256 ms` bandwidth + `1 ms` serial, or about `97.5 tok/s` ceiling.
This only clears feasibility. Compare packed decode to the same packed
scalar semantics, then measure calibrated quality against full precision.
Do not enable W4A4 decode to chase this arithmetic.

### A5 · Decide on observations, not the ceiling

Use the emitted `qwen-budget.json` below; repeat with the candidate bytes,
adding any repack/backing and changed operation counts.
Compare sorted/unsorted and scalar/vector/packed dispatch around the measured
`M_e` knee, then run [the five gates](../../skills/common/five-gate-verification-and-negative-results/SKILL.md).
Alternate baseline and candidate A/B/B/A with cold and warm working sets;
report achieved committed tok/s and p99 output delay, not ceiling as a result.
**Stop** when the roof remains below target, the quality/thermal/tail contract
fails, or accepted depth does not repay verification cost. Keep the best
validated smaller gain rather than implying that 2x has been demonstrated.

## B. Port `Gemma 4` without OOMing

### B1 · Fix the workload and enumerate the state owners

Illustrative one-request design: retain 32,768 committed tokens, `W=4096`,
usable device cap `7 GiB = 7168 MiB`, and require media overlap with a live
text request. Read a particular variant's config and tensors before assigning
real full/local head sizes, shared layers, PLE (per-layer embeddings) and
modality requirements. The counts here are a **sizing fixture**, not a
released variant's complete layer schedule.

- Use 8 global KV owners and 16 SWA ring owners in the fixture, plus 8 borrowing layers that append no cache of their own.
- With four KV heads, 128 channels and BF16 (bfloat16), K and V are `1024 B` each per row; the separate full K/V baseline is `512 MiB` at 32K.
- `K==V` projection sharing is not equality of processed K and V. If parity permits one persistent `1024 B` row and reconstructing K with the specified gain/rotation/order, full storage becomes `256 MiB`.
- Local rings retain separate K/V: `16*4096*2048 = 128 MiB`. Each anchor controls its own absolute positions and fence; borrowed KV is not duplicated.
- With 128 rows per page and four staged verification rows at a page-aligned boundary, this conservative model adds one page per owner: `1 MiB` global plus `4 MiB` local, for `389 MiB` tree state.

### B2 · Price overlap and change placement before changing semantics

| Phase | Simultaneously live device memory in MiB | Result against 7168 MiB |
|---|---|---|
| Old load/repack | `4608 weights + 3072 source/repack + 384 reserve = 8064` | Fails by 896. |
| Bounded repack | `4608 + 512 + 384 = 5504` | Fits with 1664 headroom. |
| Chunked prefill | `4608 + 384 KV + 768 activation + 384 workspace + 64 staging + 384 reserve = 6592` | Fits with 576 headroom. |
| Tree verify | `4608 + 389 KV + 128 activation + 384 workspace + 32 staging + 384 reserve = 5925` | Fits with 1243 headroom. |
| Media plus live text | `4608 + 384 KV + 640 activation + 832 workspace + 128 staging + 384 reserve = 6976` | Fits with 192 headroom. |

With separate processed K/V, the media peak rises to `7232 MiB` (64 MiB too
large). If the one-row reconstruction fails parity, reduce media overlap or
workspace by **more** than 64 MiB, or change placement; do not switch to a
shorter context silently. Account for full-precision or source backing even
when a mapper does not materialize the whole source container.

Keep the illustrative `1536 MiB` PLE table on SSD, not resident on-device;
1,536 MiB added to the 6,976 MiB media peak would exceed the cap by `1344 MiB`.
For one lookup cohort with `64` row requests and `16` unique `1 KiB` rows,
gather `16 KiB` logically, then account for aligned SSD reads (up to `64 KiB`
with distinct 4 KiB sectors in this example). Retain duplicates in original
request order. Use bounded host pages, short-read/ID failure checks, ready
and last-use fences, and credit-backed pinned device staging. Keep the
staging lease until the final consumer completes, even on cancellation.

### B3 · Bring up in small, falsifiable increments

1. Establish strict config/weight map and text parity; capture a pinned teacher-forced fixture.
2. Verify one global and one SWA block using **separate** K/V before trying shared representation.
3. Add borrower eligibility and compare an owner/borrower pair across `W-1`, `W`, `W+1`, resume and left padding.
4. Compare reconstructed K and stored V against the two-row oracle at the exact cast points, including post-wrap and long positions.
5. Add PLE resident-vs-gather row parity, repeated and out-of-range IDs, and a delayed consumer across cancellation.
6. Grow load, chunked prefill, verification and media overlap to actual peaks. Log physical high water, faults and retired leases independently.

**Stop** if observed backing exceeds the approved tier budget, if the
reference trace diverges, or if requested modality overlap has not been
tested. Reprice all tiers before enabling any variant. Require G16 and
media G14 evidence rather than counting a successful allocation as parity.

## Reproduce both ledgers

Save this standalone generator as `make-recipe-budgets.py` in a scratch
directory. It writes one JSON file per example to its current directory.
The opaque packed weight sizes in this example stand in for the audited
geometry worksheet; a real run should price each tensor or uniform group.

```python
import json
from pathlib import Path

MIB = 2**20
PHASES = ("startup_repack", "chunked_prefill", "tree_decode", "multimodal_encode")

def weight(name, size):
    return dict(id=name, rows=1, cols=size, block_elements=1, block_bytes=1,
                row_alignment_bytes=1, metadata_bytes=0, copies=1)

def phase(ids, state=(), repack=0, activation=0, workspace=0, staging=0, reserve=0, roof=None):
    return dict(source="assumed", resident_ids=ids, state=list(state), repack_bytes=repack*MIB,
                activation_bytes=activation*MIB, workspace_bytes=workspace*MIB,
                staging_bytes=staging*MIB, reserve_bytes=reserve*MIB, roofline=roof)

bank = dict(mode="observed", experts=128, top_k=8, rows=1, unique_experts=8,
            bytes_per_expert=2500000, bank_copies=48)
roof = dict(source="assumed", expert_banks=[bank], base_weight_read_bytes=750000000,
            other_read_write_bytes=540000000, ops=10000000000, bandwidth_bytes_s=180000000000,
            compute_ops_s=120000000000000, serial_seconds=0.001, useful_tokens=1,
            baseline_tok_s=48, target_speedup=2)
qids = ["dense", "experts"]
qphases = {name: phase(qids, reserve=512) for name in PHASES}
qphases["startup_repack"] = phase(qids, repack=1024, reserve=512)
qphases["chunked_prefill"] = phase(qids, workspace=1024, reserve=512)
qphases["tree_decode"] = phase(qids, workspace=512, reserve=512, roof=roof)

def gemma_state(provisional):
    def span(extra):
        return dict(committed_rows=32768, provisional_rows=provisional, copies=1, **extra)
    common = dict(page_rows=128, aux_bytes_per_allocation=0)
    return [
        dict(id="global_owners", kind="shared_kv", allocations=8, row_bytes=1024,
             ranges=[span({})], **common),
        dict(id="local_owners", kind="swa", allocations=16, row_bytes=2048, window_rows=4096,
             ranges=[span({"sink_rows": 0})], **common),
    ]

gids = ["repacked"]
gphases = {
    "startup_repack": phase(gids, repack=512, reserve=384),
    "chunked_prefill": phase(gids, gemma_state(0), activation=768, workspace=384, staging=64, reserve=384),
    "tree_decode": phase(gids, gemma_state(4), activation=128, workspace=384, staging=32, reserve=384),
    "multimodal_encode": phase(gids, gemma_state(0), activation=640, workspace=832, staging=128, reserve=384),
}
hphases = {name: phase([], staging=64, reserve=256) for name in PHASES}
hphases["multimodal_encode"] = phase([], staging=128, workspace=256, reserve=256)
for file, total, tiers in [
    ("qwen-budget.json", 18000000000, [
        dict(name="device", budget_bytes=20*2**30, phases=qphases,
             weights=[weight("dense", 750000000), weight("experts", 15360000000)])]),
    ("gemma-budget.json", 10*2**30, [
        dict(name="device", budget_bytes=7168*MIB, phases=gphases, weights=[weight("repacked", 4608*MIB)]),
        dict(name="host", budget_bytes=2048*MIB, phases=hphases, weights=[])]),
]:
    Path(file).write_text(json.dumps(dict(version=1, container_bytes=total, tiers=tiers)), encoding="utf-8")
```

Run the generator locally, then use the repository-relative commands with the
generated files (replace their locations if you ran in a different directory):

```text
python make-recipe-budgets.py
python skills/router/scripts/inference_budget.py qwen-budget.json --json
python skills/router/scripts/inference_budget.py gemma-budget.json --json
python skills/common/new-model-bring-up-and-golden-parity/scripts/diff_inference_trace.py compare reference.jsonl candidate.jsonl
```

`reference.jsonl` and `candidate.jsonl` come from the engine's fixed-ID
capture, not from this generator. For Qwen the compact ledger deliberately
sizes weights and a placeholder workspace only; state and allocators must be
added from the real trace before treating its capacity verdict as a fit.
Expected sizing witnesses: Qwen `target_exceeds_roof` at about `74.07 tok/s`
with serial time; Gemma device peak `6976 MiB` and `192 MiB` headroom.
Bind measured accuracy, dispatch, bytes and service differences to the
same artifact revision before changing defaults.
