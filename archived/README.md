# Archived Review Artifacts (`archived/`)

This directory preserves historical, point-in-time review snapshots whose findings have been fully resolved and folded into the active 26-skill (`1` Router + `14` Common + `11` Platform across 6 hardware tracks), 14-runtime suite on `main`. Keeping superseded review snapshots in `archived/` prevents agents and readers from mistaking resolved historical defects or draft skill names for current repository state while preserving full audit provenance.

## Index of Archived Artifacts

| Artifact | Reviewed Snapshot | Original Scope | Superseded By (Live Canonical Docs & Skills) |
|---|---|---|---|
| [`opus-second-opinion-audit.md`](opus-second-opinion-audit.md) | `e037661` *(18-skill / 10-engine early draft)* | Adversarial `Claude Opus 5.5` critique surfacing defects `D1–D14`, missing skills `N1–N5`, blind spots `B1–B31`, falsifiable gates `G1–G11`, and Chimera designs `D1–D7` | Wave 3 & Wave 4 (`26` skills across `14` engines): [`beyond-sota-composites.md`](../skills/router/references/beyond-sota-composites.md), [`master-negative-result-ledger.md`](../skills/common/five-gate-verification-and-negative-results/references/master-negative-result-ledger.md), [`wave3-14-runtime-synthesis.md`](../docs/cross-pollination/wave3-14-runtime-synthesis.md), and [`multi-agent-and-multi-model-serving.md`](../docs/cross-pollination/multi-agent-and-multi-model-serving.md) |
