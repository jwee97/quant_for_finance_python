# CHANGELOG

## Unreleased — Comprehensive research and engineering upgrade (session 1)
### Added
* Persistent assignment system: `MASTER_SPEC.md`, `IMPLEMENTATION_TRACKER.md` (generated), `tracking/requirements.csv` (474 requirements), `scripts/tracker.py`, `scripts/tracker_seed_audit.py`, `AUDIT_REPORT.md`, `RESEARCH_REGISTRY.md`,
  `VERIFICATION_REPORT.md`, `KNOWN_LIMITATIONS.md`, `CLAUDE.md`, `reports/baseline/` (full-suite baseline).
* Sequential statistical evidence engine (`src/validation/sequential.py`, `sequential_sim.py`, `evidence_engine.py`): betting e-processes and mixtures, betting and normal-mixture confidence sequences, SPRT, e-values and
  calibrators, e-BH/e-Bonferroni, LORD++, SAFFRON, e-LOND, sequential forecaster comparison, conservative sequential Sharpe bounds, VaR/ES e-backtests, e-detector for alpha decay, per-method assumptions registry,
  Monte Carlo evidence (`reports/sequential_simulations.json`), candidate comparison next to White/SPA/BH/DSR/PBO, prospective-ledger evidence.
* API `/api/evidence/sequential/*` (catalog, series, compare, risk, candidates, ledger, fdr, sprt, decay, simulate); UI card *Sequential evidence* on the Research Evidence page.
* Tests: `tests/test_sequential_evidence.py` (39), `tests/test_sequential_evidence_api.py` (15), `tests/test_webapp_sequential_evidence_browser.py` (7). Docs: `docs/sequential_evidence.md`.
* Research data layer (`src/research/datalayer.py`, `/api/data/layer/*`, card on Data health): bitemporal append-only store, immutable content-addressed dataset versions with manifests and lineage, feature store, point-in-time corporate-action adjustment, explicit delisting policies, availability-based alignment, heuristic quality score. 48 tests; `docs/research_data_layer.md`.
### Fixed
* A wrong journal in a reference (e-detectors) found by verification; documented in RESEARCH_REGISTRY.md.
### Earlier in the same branch (previous assignments)
* ML portfolio-allocation upgrades (multi-horizon audit, FX in the pipeline, robustness studies, Research Sessions integration, up-front refusal of relative-return forecasts): commits e8613ad, 4123a1c and before.

## 2026-12-23 — Specification amendment A-001 (S14.0.27)
* `MASTER_SPEC.md` section 14, last bullet: exploratory execution is distinguished from formal validation and promotion, per the owner directive of 2026-12-23. Old and new text, authority and verification status: `docs/spec_amendments.md`. Row identity and the 474 denominator are unchanged; the row is flagged for re-verification.
