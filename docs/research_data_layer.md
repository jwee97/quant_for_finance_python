# Research data layer (MASTER_SPEC §5.1)

`src/research/datalayer.py`, routes `/api/data/layer/*` (`src/webapp/datalayer_api.py`), card on the **Data health** page (`static/data_layer.js`). Everything here is a rule about *time* and *identity*, not a data source: nothing is fetched and the API keeps nothing.

## What it adds and what it reuses
| Need | Implementation | Reused |
|---|---|---|
| Bitemporal storage (§5.1.02) | `BitemporalStore`: SQLite, `(series, entity, valid_time, known_time, value)`; a restatement is a new row; `UPDATE`/`DELETE` are refused by triggers; `as_of`, `history`, `revisions`, `snapshot` | — |
| Immutable dataset versions (§5.1.04) | `DatasetVersions`: content-addressed (`sha256(name, content hash, parent)`), write-once parquet + manifest, read-only files, `verify` recomputes both hashes, `lineage` walks parents | `ml.provenance.frame_hash` |
| Reproducible dataset manifests (§5.1.13) | `experiment_manifest`: verified dataset hashes + code hash + seed + parameters; `manifest_id` equal ⇔ inputs equal; `snapshot_contract` gives the `research.contracts.DataSnapshot` view | `research.contracts` |
| Feature store (§5.1.12) | `FeatureStore` on the bitemporal store; `matrix(names, decision_time)` returns only values known by the decision time and the `known_at` of each | — |
| Corporate actions (§5.1.06) | `adjust_prices(close, actions, known_at)` | `data.health.check_corporate_actions` checks, this adjusts |
| Delisting (§5.1.08) | `apply_delisting` with an explicit policy; no default | — |
| Cross-market alignment (§5.1.14) | `align_asof`: latest value with `available_at <= decision_time`, with its age and an optional staleness limit | — |
| Quality score (§5.1.11) | `quality_score`: stated heuristic over `data.health.check_series` | `data.health` |

Not touched here: historical universe membership (`universelab/membership.py` exists, unverified against this row), currency and unit normalisation (point-in-time FX exists in the portfolio/ML code; not mapped to this row). Both rows stay as they are in the tracker.

## Pipeline chain and incremental evaluation (§5.3)
`src/research/pipeline.py`: `PipelineRun` records one pass through *Data → Features → Market State → Forecasts → Statistical Evidence → Alpha Combination → Portfolio → Risk → Execution → Outcomes → Attribution → Monitoring → Retraining* and validates it (parents at earlier stages; no stage up to execution dated after the decision; outcomes strictly after the decision; retraining after monitoring; every non-data record has a parent; a **prospective** run was recorded before its first outcome, otherwise the evidence is historical). It records and checks; it does not run models, and skipped stages are listed (`complete` only with all thirteen). `from_ledger` builds a prospective run from a `ml.prospective` commitment and settlement. `StreamEvaluator` takes bounded outcomes one at a time and returns the sequential evidence after each; the e-process at `n` is tested equal to the value in the full-series path (predictable betting), so batch and incremental evaluation share one code path. Routes `/api/data/layer/pipeline` and `/stream`; both are tools in the card.

## Conventions and their limits
* **Valid time vs known time.** A value cannot be known before the instant it describes (`known_time < valid_time` is refused). Forecasts and scheduled values are not stored as observations. As-of ties on `known_time` go to the later insert.
* **Adjustment.** A split of `s` divides earlier prices by `s`; a dividend `D` per post-split share with ex-date close `P_ex` is treated as reinvested at that close (earlier prices × `P_ex/(P_ex+D)`). The adjusted return across an ex-date equals the total return `s(P_ex+D)/P_prev − 1` exactly (tested). Vendors that use `1 − D/P_prev` differ. With `known_at`, only actions with an ex-date (and a `recorded_at` when given) up to that date are used. Withholding tax, spin-offs, rights issues and mergers are *not* modelled; unknown action kinds are refused.
* **Delisting.** `supplied` (the vendor's return), `zero_optimistic` (0%, labelled optimistic: ends at the last price) or `performance_loss` (−30%, the convention attributed to Shumway (1997, *J. Finance* 52(1):327–340) for missing performance-delisting returns; the paper's own table has **not** been re-read here, so the figure is an assumption, not an estimate for any name). The terminal return compounds with the day's return.
* **Quality score.** `100 × completeness × max(0, 1 − 0.25·n_error_checks − 0.05·n_warning_checks)`. It ranks inputs and gates research; it has **not** been calibrated against forecast error or any outcome.
* **Immutability** is enforced by the store (triggers, read-only files, hash verification), not by the operating system: a user with write access can still delete a directory; `verify` will say so.

## Tests
`tests/test_datalayer.py` (22: as-of correctness, look-ahead refusal, append-only, snapshot stability under later revisions, tamper detection, lineage, manifest identity, adjustment identities, point-in-time adjustment, delisting policies, alignment, quality), `tests/test_datalayer_api.py` (23), `tests/test_webapp_datalayer_browser.py` (3). All use synthetic or hand-computed inputs; no market claim is made.
