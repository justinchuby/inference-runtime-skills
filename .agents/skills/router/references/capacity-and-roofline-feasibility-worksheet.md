# Capacity and roofline feasibility before coding

Use this worksheet to reject plans that cannot fit or cannot achieve a
requested rate, not to promise a speedup. Read the
[first-principles primer](genai-perf-primer-for-novices.md) for interval timing
and the [worked recipes](../../../../docs/checklists/end-to-end-worked-recipes.md)
for two complete ledgers. Every number needs an input source and a workload.

## 1. Pin the contract

| Write down | Why it changes the bound |
|---|---|
| Checkpoint and importer revision, committed format | File bytes, aliases and backend repack can change independently. |
| Prompt length, decode context, concurrent/live requests | Prefill rows and active sequences are not the same quantity. |
| Per-phase shape and target metric | Committed tokens/s, time to first token and per-output-token delay are distinct. |
| Measured usable capacity per physical tier | Device allocation budgets and unified memory are not advertised SKU memory. |
| Sustained bandwidth and compute under relevant load | A warm cache or different instruction type is not a DRAM or compute roof. |
| Baseline and acceptance policy | Same tokens, context, concurrency, quality and hardware state before claiming 2x. |

`1 GB = 1,000,000,000 B`; `1 GiB = 1,073,741,824 B`.
`1 MiB = 1,048,576 B`; `1 KiB = 1024 B`.
Use integer bytes for allocation sums and bandwidth in raw bytes/s.
Do not silently substitute decimal GB for GiB at a hard cap.
Label measurements, estimates and absent counters separately.

## 2. Keep three weight numbers separate

1. **Container** is the actual on-disk sum of required shards, headers and padding.
   Count sharded artifacts once; report optional variants and duplicate files separately.
2. **Resident** is unique physical *backing* for the backend's representation in each tier.
   Multiply by real replicas and shards, not the number of logical aliases.
3. **Active traffic** is bytes transferred through a specified memory resource per step.
   Use counters or a documented estimate of actual reads and reuse; inactive
   resident experts still cost capacity and need not cost step bandwidth.

For `cols` elements per row and `g` elements per packed block:

```text
blocks_per_row = ceil(cols / g)
stored_row = round_up(blocks_per_row * stored_block_bytes, row_alignment)
resident = (rows * stored_row + out_of_row_metadata) * physical_copies
```

End groups can contain padded slots. `stored_block_bytes` includes its scale,
zero point or codebook only when physically included in the block. Feed
repacked geometry, not nominal bits/weight, to the ledger. Example: 9 values
at 8 values/5 B per block and 8 B row alignment consume `round_up(10,8)=16 B`
per row. Two rows and 4 B metadata cost `36 B`, even if tied input and output
layers both use the same allocation. Duplicate physical copies cost `72 B`.

### Mixture-of-experts union

Let `E` be routed experts, `k` distinct choices per row, and `m` routed rows.
For independent uniform top-k sets the chance a particular expert is not
selected in a row is `1-k/E`. Expected union:

```text
U(m) = E * (1 - (1 - k/E)^m)
```

`E=8,k=2,m=2` gives an expected `3.5` distinct experts; an observed step has
an integer union (e.g. 3). Count a separate union per actual routed bank and
critical resource. Add shared expert and dense reads once in base traffic.
With differing expert sizes, sum the observed byte-weighted IDs instead
of multiplying a uniform size, and model split banks or transfers separately.
An observed union is not a count of physical misses: multiple launches may
re-read one expert, or a hot expert may be served by cache. Measure misses,
read amplification, rank imbalance and link crossings before deciding between
sharding, reuse, and bit-width changes.

## 3. Count live state, not just logical context

| Kind | Byte ledger per unique allocation | Lifetime note |
|---|---|---|
| Global KV | `page_round(rows) * stored_KV_row`; logical row is `Hkv*(Dk*bk + Dv*bv)` before metadata | Grows with context, includes live prefix leases and provisional rows. |
| Sliding-window attention (SWA) | Round each physical range after capping regular rows at `W`, then count distinct sinks and staged rows | Modulo slot is not absolute position; avoid overwriting a visible or in-flight row. |
| Multi-head latent attention (MLA) | Compressed latent, rotary portion and sparse index sidecars at their respective stored strides | Independently paged sidecars may need separate allocations. |
| Shared KV | One persistent representation per physical owner, only when layout and lifetime really alias | K==V within a layer and cross-layer anchors are distinct contracts. |
| GDN / Mamba-style recurrence | Matrix/state and convolution taps per bank/checkpoint per live sequence | Bounded in context, not in number of live requests/branches. |

`Hkv` counts key/value heads; `Dk,Dv` are key/value widths; `bk,bv` are
bytes per element. Allocate sparse/page metadata, packing sidecars and ring
handles at their actual high water. Count shared prefix pages once physically,
but keep their leases live until the last owner retires. If copy-on-write
can clone a page, reserve the extra copy in that phase.

Example: 24 full layers, 8 local layers of `W=4096`, two GDN layers,
32,768 committed rows, one request, `Hkv=8`, `Dk=Dv=128`, and 2 B elements.
Each attention layer uses `4096 B/row`; global is `3 GiB`, SWA is `128 MiB`.
Two `64*128*128` float32 matrices take `8 MiB`, not counting taps or snapshots.
After SWA wraps the logical marginal rate is `24*4096 = 96 KiB/token`.
With `2.25 GiB` of resident weights, `1 GiB` live workspace and `512 MiB`
runtime reserve (which in this example includes taps and page overhead),
the live total is `6.8828125 GiB`. At `7 GiB` only `120 MiB` remain.
An overlapping `256 MiB` scratch allocation fails by `136 MiB`.

## 4. Sweep the peak by physical tier and phase

| Phase | Simultaneously live allocations to test |
|---|---|
| Startup/repack | Source mapping/pages actually backed, old/new copies while repacking, compiler graph arenas, staging and runtime reserve. |
| Chunked prefill | Resident weights, prior KV/frontier, extra page(s), active and queued activation tiles, workspaces, staging. |
| Tree decode | Weight bank, committed leaves, candidate scratch and snapshots, accepted-not-yet-published work and cache leases. |
| Multimodal encode | Text that remains live while media encodes, media weights/activations, projector, PLE row staging, retired leases still fenced. |

At each overlap high-water snapshot, sum live objects, then take the maximum.
Do not sum mutually exclusive phase peaks. Do not ignore a peak simply
because it ends before the first decode. A real overlap not covered by the
named snapshots belongs in the relevant phase ledger and in the receipt.
On unified memory architecture (UMA) one physical allocation can have two
views. Count once, then add independently backed staging and runtime pressure.
Reserved virtual address space is not necessarily physically backed; record both.
Set a reserve for allocator fragmentation, driver/OS pressure and admitted
variability. Stop on any over-budget tier; exact equality leaves no extra
space beyond the declared reserve and needs explicit high-water confirmation.

## 5. Bound time for the same useful work

For step traffic `B`, sustained bandwidth `W`, operations `F`, and sustained
compute `P`, `T_floor = max(B/W,F/P) + T_serial`. Add only critical-path time
that cannot overlap these terms; for serialized stages compute and sum their
individual lower bounds, or take the max across genuinely overlapped resources.
Count all relevant traffic and operations (attention, KV, routing, spills,
readout, scratch and required links) where measured. A weight-only roof is an
optimistic bound, not an end-to-end rate.

At `180 GB/s` and `3.75 GB` per useful decode token, the memory term is
`20.8333 ms`, or at most `48 tok/s`. A `42 tok/s` baseline cannot reach
`84 tok/s` with fixed traffic. Even ignoring compute and serial work,
`B <= 180e9/84 ≈ 2.143 GB` per useful token is required.
Prefill is a separate accounting cell: `2*2048*3e9 / 120e12 = 102.4 ms`
for active linear operations only, excluding attention and time-to-first-token
queueing. Do not double a counter that already counts FLOPs (floating-point operations).
For batching, divide **committed** tokens by step time for aggregate goodput;
retain per-stream latency as a separate outcome. Never count rejected drafts.

## Version-1 ledger and runnable example

Save the example below as `budget.json` and run from the repository root.
It models one tiny physical tier; zeros are explicit absences, not unknowns.

```json
{
  "version": 1,
  "container_bytes": 64,
  "tiers": [{
    "name": "device", "budget_bytes": 256,
    "weights": [{"id":"tied", "rows":2, "cols":9, "block_elements":8, "block_bytes":5,
                 "row_alignment_bytes":8, "metadata_bytes":4, "copies":1}],
    "phases": {
      "startup_repack": {"source":"assumed","resident_ids":["tied"],"state":[],"repack_bytes":64,"activation_bytes":0,"workspace_bytes":0,"staging_bytes":0,"reserve_bytes":16,"roofline":null},
      "chunked_prefill": {"source":"assumed","resident_ids":["tied"],"state":[],"repack_bytes":0,"activation_bytes":32,"workspace_bytes":0,"staging_bytes":0,"reserve_bytes":16,"roofline":null},
      "tree_decode": {"source":"assumed","resident_ids":["tied"],"state":[],"repack_bytes":0,"activation_bytes":0,"workspace_bytes":0,"staging_bytes":0,"reserve_bytes":16,
        "roofline":{"source":"assumed","base_weight_read_bytes":36,"other_read_write_bytes":4,"expert_banks":[],"ops":80,"bandwidth_bytes_s":100,"compute_ops_s":1000,"serial_seconds":0,"useful_tokens":1,"baseline_tok_s":2,"target_speedup":2}},
      "multimodal_encode": {"source":"assumed","resident_ids":[],"state":[],"repack_bytes":0,"activation_bytes":0,"workspace_bytes":0,"staging_bytes":0,"reserve_bytes":16,"roofline":null}
    }
  }]
}
```

```text
python skills/router/scripts/inference_budget.py --self-test
python skills/router/scripts/inference_budget.py budget.json --json
```

Expected: `36 B` tied weights; startup peak `116 B`, headroom `140 B`.
Decode is bandwidth-bound with `2.5 tok/s` ceiling; the target `4 tok/s` exceeds it.
Valid receipts exit `0` even if an estimate does not fit; invalid ledgers exit `2`.
Read `capacity_verdict` and roofline `verdict`, not just the process exit code.

**State entries:** use unique `id`, `kind`, number of identical physical
`allocations`, and `aux_bytes_per_allocation`. For `global`, `swa`, `mla`,
or `shared_kv`, give physical `row_bytes`, `page_rows`, and `ranges` with
`committed_rows`, `provisional_rows` and `copies` (independently rounded ranges).
For `swa` also give `window_rows` and per-range `sink_rows`, a subset of committed
rows outside the regular window. For recurrent entries use `kind:"gdn"`,
`matrix_bytes`, `tap_bytes`, `banks`, and `live_sequences`. Price separately
allocated taps/banks with separate groups if their lifetimes differ.

**Traffic entries:** in `expert_banks`, use `mode:"observed"` with
`unique_experts`, or `mode:"uniform"` for the expected union. Give `experts`,
`top_k`, `rows`, `bytes_per_expert` and `bank_copies`. This assumes one read per
chosen expert per bank copy. For nonuniform sizes or direct measured all-weight
traffic, put the actual weight bytes into `base_weight_read_bytes` instead
and omit banks already included there. Use `source:"measured"`, `"assumed"`
or `"mixed"` per phase and roofline; `roofline:null` means no estimate.
For unmeasured required bytes, obtain measurements or use a labeled conservative
estimate, not a fictitious zero. Model each limiting tier's own traffic and
baseline exposure; independent per-tier roofs do not predict multi-tier overlap.

## Decision

- **Does not fit:** reduce overlapping workspace/backing or change placement and remeasure. Do not silently drop requested context, semantics or concurrency.
- **Goal above the roof:** change bytes, reuse, useful work, or the target before tuning ISA (instruction set architecture) dispatch.
- **Goal below the roof:** still not a promise. Check device interval union, dispatch, memory counters, thermal steady state and long-tail quality.
- **Unknown peak or rates:** collect a scoped trace; use the [subsystem build order](runtime-subsystem-map-and-build-order.md) if no runnable baseline exists.
