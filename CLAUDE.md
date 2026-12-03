# CLAUDE.md

The first part (down to the line "Repository-specific") is the repository owner's permanent instruction set, merged verbatim from the former `CLAUDE.MD`; it is authoritative and is changed only by the owner. The second part holds repository-specific commands and the exact session state.

---

Permanent Quantitative Finance Development Instructions

Source of truth

Always read MASTER_SPEC.md, IMPLEMENTATION_TRACKER.md, ARCHITECTURE.md, AUDIT_REPORT.md and KNOWN_LIMITATIONS.md before beginning substantial development.

The complete master specification remains authoritative across sessions.

Never silently reduce its scope.

Development standards

- Use maximum appropriate reasoning effort.
- Inspect existing implementations before adding new ones.
- Prefer mathematical correctness over implementation speed.
- Prefer research validity over attractive backtest results.
- Preserve backward compatibility.
- Avoid duplicate abstractions.
- Never substitute placeholders for required implementations.
- Never fabricate data, research findings or test results.
- Never conceal known limitations.
- Never weaken tests to hide implementation defects.
- Never claim completion without supporting evidence.

Task execution protocol

For every implementation task:

1. Read the requirement and acceptance criteria.
2. Inspect existing code.
3. Identify mathematical assumptions and dependencies.
4. Design the implementation.
5. Implement the actual functionality.
6. Integrate with existing APIs and research workflows.
7. Integrate applicable frontend controls.
8. Write automated tests.
9. Verify numerical and mathematical correctness.
10. Run regression tests.
11. Update documentation.
12. Update the persistent implementation tracker.
13. Record supporting evidence.

Quantitative research integrity

Enforce point-in-time data availability, temporal validation, realistic execution assumptions, appropriate statistical inference and reproducible research.

Always distinguish prediction, association and causation.

Always distinguish simulated, historical, replicated and prospective results.

Context and session management

Do not rely on conversation history as the sole record of project requirements.

Persist progress after every meaningful implementation milestone.

When approaching context or resource limits, record:

- Completed tasks.
- Files modified.
- Tests executed.
- Test results.
- Unresolved issues.
- Outstanding requirements.
- Next executable action.

On subsequent sessions, resume from this persistent state.

Completion

A module existing in the repository does not establish that its functionality is complete.

A passing unit test does not establish empirical alpha.

A frontend page does not establish working backend integration.

A model is verified only when all applicable acceptance criteria are supported by evidence.

Continue implementing outstanding feasible requirements rather than stopping after planning or partial delivery.

---

# Repository-specific

## Parallel workstreams
See `WORKSTREAM_BRIEF.md` (agents work in git worktrees; shared files are touched only through marked `slot:` lines; tracker updates travel as `tracking/updates/<name>.json` and are applied by `python scripts/tracker.py apply`; only an independent verification pass may use `--allow-verified`). `python scripts/run_baseline.py` runs the full suite resumably in chunks (`--report` prints totals).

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

## Session state (session 2, in progress; updated after the pipeline commit 41ac126)
* **Tracker** (`tracker.py summary`): Verified 23 (9 section 6 + 14 section 8 after the covariance fixes returned 7 rows to unverified), Implemented — unverified ~124, In progress 11, Blocked 1, Not started ~257. Baseline of the existing suite: `python scripts/run_baseline.py --report` (11+ chunks, 0 failures so far; restart with `--chunk-size 12 --workers 2` after any container restart).
* **Merged and pushed**: covariance (+ its independent verification, + 9 defect fixes), regimes, microstructure/Hawkes (S11.0.26 Blocked: no event-level data), mathlib, research data layer (S05.1: bitemporal store, dataset versions, feature store, PIT adjustment, delisting, alignment, quality), pipeline chain + stream evidence (S05.3).
* **Running agents**: independent verifiers for regimes (acbbe11e55833f7b7), Hawkes (a844d3bc23c8df589), mathlib (a052766877a1f8b6f); covariance round-2 re-verification of 9 fixed rows (a0b5e99f740c10dbf, output `tracking/updates/verify_covariance_round2.json`). Each reports with a branch holding `tests/test_verify_*.py` and `tracking/updates/verify_*.json`.
* **Next executable action**: when a verifier reports, `git merge --no-edit <its branch>`, `python scripts/tracker.py apply tracking/updates/verify_<name>.json --allow-verified` (only verifier output may use the flag), `tracker.py check`, render, commit, push; if defects are pinned by strict xfail, launch a fixer agent then a re-verifier. Then wave two: distributional S10, systemic S12, options S16, alpha_ml S13/S14, network alpha S07 (depends on covariance + regimes, both implemented), fundamentals S15, portfolio S18, execution S19, Observatory S20, engineering S21, frontend S22, verification S23. Slots reserved in api.py/server.py/index.html: distributional, systemic, options, alpha_ml.
* **Unresolved**: NVDA/MU final holdout evaluation blocked pending owner decision (do not reuse the consumed plan); regimes S09 regime-conditioned alpha / adaptive weighting have no API/UI, retraining and portfolio integration informational only; Hawkes empirical calibration and realised-kernel empirical validation blocked (no event-level / intraday data); S05.1.07 historical universe membership and S05.1.10 currency normalisation map to existing code not yet verified against the rows.
* **Outstanding**: re-verification of 11 section-6 rows; CPCV/permutation completion is implemented but unverified; online e-BH; adapters for the remaining contracts (FeatureSet, MarketState, DistributionForecast, RiskForecast, ExecutionPlan, ModelArtifact) and an API/UI for `research/contracts.py`; verification of the 58 "Existing — unverified" rows.
