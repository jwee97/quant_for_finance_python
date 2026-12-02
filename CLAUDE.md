# CLAUDE.md — working on this repository

Resume protocol (read these, in order, before doing anything): `MASTER_SPEC.md` (the full assignment) → `IMPLEMENTATION_TRACKER.md` (state of every requirement, generated) → `VERIFICATION_REPORT.md` (what has
been run and what it showed) → `KNOWN_LIMITATIONS.md`. Then `python scripts/tracker.py summary`. Do not rely on a conversation's memory of what was done.

## Tracker
`tracking/requirements.csv` is the source of truth (one row per bullet of MASTER_SPEC sections 5–23). `python scripts/tracker.py sync|summary|render|check|set`. A row is **Verified** only when every layer
(backend, api, ui, unit, integration, numerical, empirical, docs) is `yes` or `n/a` with a stated reason, evidence names a command and its result, and `tests` lists files that exist (`tracker.py check` enforces
this). Never raise a status to make a count look better; never delete a row to shrink the denominator.

## Rules that matter here
- Extend existing modules (`src/validation`, `src/ml`, `src/portfolio`, `src/derivatives`, `src/webapp`); the audit (AUDIT_REPORT.md) lists what already exists. Do not add a second implementation of something present.
- No look-ahead: a forecast/graph/regime/covariance at time t uses information available at t only. Filtered ≠ smoothed. Tests rewrite the future to prove it.
- The protected test/forward segments are read only through evaluation plans (`/api/ml/evaluate`); the evidence endpoints refuse them. Do not circumvent the holdout guard.
- Distinguish synthetic demonstrations, historical backtests, replications and prospective evidence in code, UI and docs. No fabricated references: verify bibliographic details before writing them down
  (RESEARCH_REGISTRY.md records what was verified; one citation error was found and fixed that way).
- Do not weaken a test to make code pass. Do not commit secrets. Commit trailers: see the session's attribution reminder. Push only to the session branch.

## Commands
- Fast checks for the evidence engine: `python -m pytest tests/test_sequential_evidence.py tests/test_sequential_evidence_api.py -q -o addopts=""`
- Browser: `python -m pytest tests/test_webapp_sequential_evidence_browser.py -q -o addopts=""` (Playwright + Chromium are preinstalled)
- Full suite baseline: `python -m pytest tests -q -n 4 -o addopts=""` (long; see reports/baseline/)
- Simulations: `python scripts/run_sequential_simulations.py` → `reports/sequential_simulations.json` (synthetic data)
