# ADR-0005: Dataset-level rights registry; unknown is denied (OD-09)

Status: Accepted in principle (owner, 23 December). The design is in `PHASE_II_WAVE1_READINESS.md` section 9; this record fixes the rules.

## Decision

1. One registry row per dataset (not per provider only), recording per OPERATION a state of `granted`, `denied` or `unknown`; `unknown` is treated as `denied` by every gate. Operations: access, storage, research use, redistribution, derived-output publication, retention.
2. A state is `granted` only with evidence: a terms URL, the date it was read, the reviewer, and a quotation or section reference. A term that was not read from the primary source is `unknown`. No licence fact is entered from memory or from a second-hand source.
3. A licence gate function `check(dataset_id, operation)` is called at every export, bundling, publication and storage path (inventory in the readiness document). A path that is not routed through it is a defect, found by a scan test.
4. Quarantine: a dataset whose redistribution state is not `granted` is marked quarantined; it may be used locally for research but is excluded from any export, committed artifact, packaged data, report or published figure that contains its values, until an owner decision grants the operation or the data is replaced.
5. No provider is activated, no paid subscription taken, no third-party data stored without a separate owner approval per provider (OD-03).

## Consequences

The bundled `data/raw` files (Yahoo ETF histories, FRED series, Fama-French factors) and the package data `src/assets/free_data/*.csv` are committed and shipped; their redistribution state is `unknown` today and therefore denied for any new export. Whether the existing commit itself is acceptable is an owner question, not decided here.

## Reconciliation with the merged implementation (tip dbe4533)

The first wave merged `src/dataplatform/registry.py` (P24.01.02, Implemented, unverified). It already realises most of this record, with these name differences, which this ADR adopts instead of its earlier vocabulary: states are `yes` / `no` / `unknown` (read: granted / denied / unknown) in the fields `redistribution`, `commercial_use`, `access`, `storage`, `research`, `derived_outputs`, `retention`; the gate is `licence_gate(operation, provider, dataset)` (returns the row only for an explicit verified `yes`), with `quarantined()`, `require_redistribution()` and `rights()`. The registry key is (provider, dataset), which is dataset level. `RawStore.export_bundle` calls the gate. What is NOT yet in place and remains Wave 1 work: (a) a reviewer field and a quotation or section reference per granted state (the row records the terms URL, read date and `verified`, not the reviewer or the quoted clause); (b) routing of the repository export paths inventoried in section 9 of the readiness document through the gate, and the scan test that fails on an unrouted path (P24.14.01); (c) the correction of the P24.14.01 row text, which allows an "explicit override logged" and thereby conflicts with OD-09 (unknown equals denied). Of 33 registry rows, 7 have verified terms; 26 are NOT VERIFIED and quarantined.
