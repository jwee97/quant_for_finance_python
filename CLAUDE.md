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

## Session state (end of session 1)
* **Done**: persistent documents; tracker (474 rows); Phase 0 audit (symbol-level); Phase 2 sequential evidence engine with API, UI, docs, 61 tests (section 6: 19 Verified, 1 In progress).
* **Baseline of the existing suite**: the first unchunked run died at 64% (container recycled) with no failures recorded; `scripts/run_baseline.py` now runs it resumably (results in `reports/baseline/status.csv`); append the totals to `VERIFICATION_REPORT.md` and re-run any failing chunk alone against a worktree of commit 4123a1c to attribute it.
* **Unresolved**: the final holdout evaluation of the NVDA/MU allocation study is blocked pending the owner's decision (do not reuse the consumed plan without explicit authorisation).
* **Next executable action**: Phase 1 — write the mapping from the twelve research contracts to the existing equivalents (`ml/contracts.py`, `ml/provenance.py`, `ml/registry.py`, `ml/prospective.py`, `ml/pit.py`,
  `assets/common.envelope`) in `ARCHITECTURE.md`, then add only what is missing; in parallel Phase 4 (covariance): verify the existing estimators in `portfolio/covariance.py` and
  `portfolio/dynamic_covariance.py` against analytical benchmarks, then add nonlinear shrinkage and eigenvector regularisation, with tests, API and UI. Finish Phase 2: CPCV and permutation tests in `candidate_evidence`.
