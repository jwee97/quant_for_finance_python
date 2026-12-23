# Tracker evidence semantics: what the layer columns record

Audit of `tracking/requirements.csv` at commit `cbc6439887fc` (474 rows). Nothing in this audit changes a status, a layer cell, a piece of historical evidence or `MASTER_SPEC.md`.

## Question

Rows with status *Failed verification* (S05.1.03, S05.1.05, S05.1.07) show `yes` in every applicable layer column (backend, api, ui, unit_test, integration_test, numerical, docs; empirical `n/a`). Do those cells record a completed verification activity or a satisfied acceptance criterion?

## Finding

Neither. They record that a layer has been **built and covered** (a claim that tests or code exist for it), which is the precondition `scripts/tracker.py check` enforces before a row may be *Verified* (`yes` or `n/a`, never `no`). They have no value for "this layer was exercised and the criterion failed".

Evidence from the repository:

* `tracker.py check` tests only `layer == "no"` for Verified rows. The vocabulary is `yes / no / n/a`; there is no failed or not-assessed value.
* `tracker.py apply` copies the `layers` object of an update entry verbatim. 1,660 of the 3,186 entries in `tracking/updates/*.json` carry one. 143 of the 144 entries that set *Failed verification* carry a `layers` object, written by the verifier (the verifier's own template, `WORKSTREAM_BRIEF.md`, shows all `yes`). Of the 142 verifier entries with layers, 109 are entirely `yes`/`n/a` and 33 contain at least one `no`.
* In the history of `tracking/requirements.csv`, S05.1.03 appears in 17 snapshots with 11 status changes and 1 change of its layer cells (the initial population); S05.1.05: 16 snapshots, 9 status changes, 1 layer change; S05.1.07: 15 snapshots, 10 status changes, 2 layer changes. The cells did not move when the status moved between *Verified*, *Implemented — unverified* and *Failed verification*.
* The failure is described only in free text (`evidence`, `limitations`: for example the round-9 time-contract defects D1 to D13), which no tool reads.

The columns therefore answer "is this layer implemented and tested?" and not "did this layer's acceptance criterion pass?". A reader of the CSV alone cannot tell the two apart.

## How many rows look verified without being so

(`python scripts/tracker.py audit-layers`; "looks verified" = every layer cell `yes` or `n/a`, i.e. what `check` demands of a Verified row.)

| Status | Rows | All cells yes (strict) | All cells yes or n/a | Any `no` |
|---|---|---|---|---|
| Verified | 314 | 3 | 314 | 0 |
| Existing — verified | 1 | 0 | 1 | 0 |
| Implemented — unverified | 97 | 1 | 94 | 3 |
| In progress | 37 | 0 | 30 | 7 |
| Failed verification | 3 | 0 | 3 | 0 |
| Blocked | 5 | 0 | 1 | 4 |
| Existing — unverified | 14 | 0 | 2 | 12 |
| Not started | 3 | 0 | 0 | 3 |

130 rows that are not Verified (3 Failed, 94 Implemented — unverified, 30 In progress, 2 Existing — unverified, 1 Blocked) carry layer cells indistinguishable from a Verified row, and no row has any recorded per-layer result. Strict all-`yes` is rare because `empirical` is `n/a` almost everywhere (446 of 474: the platform holds no real historical data), which is itself a statement about applicability and not about a pass.

Separately, the commit on which a Verified row's evidence was obtained is not a field. 199 of the 315 verified rows quote a commit hash somewhere in the free-text evidence column; the other 116 name none; none has it in a structured form.

## Proposal (implemented, additive and optional)

Principle: do not reinterpret or rewrite any existing field; add a sidecar that says what the existing fields do not.

1. **Sidecar `tracking/layer_results.json`** (absent until an update supplies a value; nothing is back-filled). Keyed by requirement id:
   * `layer_results`: per layer (same eight names), one of `passed`, `failed`, `not_assessed`, `not_applicable`, `historical_requires_reverification`.
   * `evidence_commit`, `evidence_commit_source` (`explicit` or `apply_head`), `evidence_tree_dirty`, `evidence_date`.
2. **Update files** may carry `layer_results`, `evidence_commit`, `evidence_date`. An old update file (without them) applies exactly as before; the csv columns written are unchanged. When `evidence_commit` is absent, `git rev-parse HEAD` at apply time is recorded and marked `apply_head`: it identifies where the tracker was updated, not necessarily the tree the tests ran on, and `evidence_tree_dirty` says whether the working tree had uncommitted changes. A verifier who ran tests at a known commit should pass that commit explicitly.
3. **`tracker.py check`** validates the sidecar only when present (unknown id, unknown layer, value outside the five). It does not require it.
4. **`tracker.py audit-layers [--json] [--ids] [--strict]`** is advisory (exit 0 unless `--strict`): per status, the rows whose layer cells all read `yes`/`n/a`, how many are flagged `failed`/`not_assessed`/`historical_requires_reverification` in the sidecar, and the Verified rows with no recorded `evidence_commit`; it also lists Verified rows whose recorded layer results contradict Verified.
5. **`IMPLEMENTATION_TRACKER.md`** gains an additive final section (the matrix above it is unchanged) that states how to read the marks and tabulates counts and recorded results.

Meaning of the five values (new vocabulary; none is inferred from an old cell):

| Value | Meaning |
|---|---|
| `passed` | the layer's acceptance criterion was assessed at `evidence_commit` and met |
| `failed` | assessed and not met (the failing criterion is named in `evidence`/`limitations`) |
| `not_assessed` | nobody assessed it at the recorded commit, whatever the csv cell says |
| `not_applicable` | does not apply to the requirement (reason in `limitations`, as for `n/a` today) |
| `historical_requires_reverification` | the cell and evidence predate a change that touches the row's dependencies (see `docs/requirement_dependencies.md`); kept, flagged, not downgraded |

## Migration notes

* No migration is needed to keep the current tracker valid: `check` passes with 474 rows and every existing update file applies.
* Suggested order (owner or lead decision, not done here): (a) verifiers include `layer_results` and an explicit `evidence_commit` in new update files; (b) the three Failed Section 5 rows get `failed` on the layers the verifier names (the verifier, not this tool, decides which); (c) for rows that a critical fix may affect, `requirement_dependencies.py impact` lists candidates, and a lead may record `historical_requires_reverification` per layer; (d) a Verified row without `layer_results` stays legacy and valid.
* `--strict` of `audit-layers` is a gate that can be switched on once the legacy backlog is worked through; it is off by default so nothing breaks.
* Not covered: the sidecar does not make an unverified claim true, and `passed` is only as good as the verifier who wrote it. A shared test passing is not a reason to record `passed` for another row.
