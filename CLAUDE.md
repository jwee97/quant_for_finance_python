# CLAUDE.md — companion to CLAUDE.MD

@CLAUDE.MD

`CLAUDE.MD` (upper-case extension, added to this branch by the repository owner) holds the permanent development instructions and is authoritative; it is not edited here. This file only records the repository-specific
commands and the exact session state. (Two files differing only in case collide on case-insensitive file systems: the owner may want to merge them under one name.)

## Resume protocol
Read `MASTER_SPEC.md` → `IMPLEMENTATION_TRACKER.md` → `VERIFICATION_REPORT.md` → `KNOWN_LIMITATIONS.md` → `AUDIT_REPORT.md`, then `python scripts/tracker.py summary`.

## Tracker
`tracking/requirements.csv` is the source of truth (one row per bullet of MASTER_SPEC sections 5–23). `python scripts/tracker.py sync|summary|render|check|set`. *Verified* requires every layer (backend, api, ui, unit,
integration, numerical, empirical, docs) `yes` or `n/a` with a reason, evidence naming a command and result, and existing test files (`tracker.py check` enforces it). `scripts/tracker_seed_audit.py` records the
audit and the verified section-6 work and is idempotent. Never delete a row to shrink the denominator.

## Commands
- Evidence engine: `python -m pytest tests/test_sequential_evidence.py tests/test_sequential_evidence_api.py tests/test_webapp_sequential_evidence_browser.py -q -o addopts=""` (61 tests, ~35 s)
- Full baseline: `python -m pytest tests -q -n 4 -o addopts=""` → `reports/baseline/pytest_baseline_full.log` (very long)
- Simulations: `python scripts/run_sequential_simulations.py` → `reports/sequential_simulations.json` (synthetic)

## Session state (end of session 1)
* **Done**: persistent documents; tracker (474 rows); Phase 0 audit (symbol-level); Phase 2 sequential evidence engine with API, UI, docs, 61 tests (section 6: 19 Verified, 1 In progress).
* **Baseline of the existing suite**: started before `src/` changed and still running when the session ended; append its final result to `VERIFICATION_REPORT.md` and re-run any failure alone.
* **Unresolved**: the final holdout evaluation of the NVDA/MU allocation study is blocked pending the owner's decision (do not reuse the consumed plan without explicit authorisation).
* **Next executable action**: Phase 1 — write the mapping from the twelve research contracts to the existing equivalents (`ml/contracts.py`, `ml/provenance.py`, `ml/registry.py`, `ml/prospective.py`, `ml/pit.py`,
  `assets/common.envelope`) in `ARCHITECTURE.md`, then add only what is missing; in parallel Phase 4 (covariance): verify the existing estimators in `portfolio/covariance.py` and
  `portfolio/dynamic_covariance.py` against analytical benchmarks, then add nonlinear shrinkage and eigenvector regularisation, with tests, API and UI. Finish Phase 2: CPCV and permutation tests in `candidate_evidence`.
