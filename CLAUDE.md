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

## Session state (session 2, in progress; updated after network round-2 re-verification)
* **Tracker** (`tracker.py summary`): Verified 123, Implemented — unverified 58, In progress 12, Blocked 2 (S11.0.26 no event-level data; S07.0.15 no supply-chain data), Failed verification 0, Existing — unverified 56, Not started 223 (of 474). Verified sections so far: 6 (partly), 8 (covariance), 9 (regimes), 11 (Hawkes; Event simulation row awaits re-verification after the lead's API fix), 7 (network), 17 (mathlib wave one). Baseline of the existing suite: `python scripts/run_baseline.py --report` (48+ chunks, `--dist loadfile`; failures attributed in VERIFICATION_REPORT.md: two browser tests fail at the original commit 4123a1c too, one is load-sensitive).
* **Workflow that works**: implementer agent (worktree) -> merge + `tracker.py apply tracking/updates/<name>.json` -> independent verifier agent (tests in `tests/test_verify_<area>_*.py`, `tracking/updates/verify_<area>.json`, applied only by the lead with `--allow-verified`) -> fixer (the implementer) -> re-verifier. All agents stall on the usage limit repeatedly; after each reset resume them with SendMessage (ids below), restart the baseline runner (`python scripts/run_baseline.py --chunk-size 12 --workers 2`).
* **Agents (ids for SendMessage)**: regimes implementer afa8a9062de73e633 / verifier acbbe11e55833f7b7; Hawkes implementer a96503ea97e948f9d / verifier a844d3bc23c8df589; mathlib implementer a70fbf867f3fc7c56 / verifier a052766877a1f8b6f (verifying wave two: 12 new rows + 6 residual rows; report pending, output `tracking/updates/verify_mathlib_wave2.json`); network implementer ad8158110b36e49d5 / verifier adf8d68d24afdad1b; covariance verifier a0b5e99f740c10dbf.
* **Next executable action**: (1) when the mathlib wave-two verifier reports, merge its branch (`worktree-agent-a052766877a1f8b6f`), apply with `--allow-verified`, fix defects through the mathlib implementer, re-verify. (2) Wave two implementers: distributional S10 (slot distributional), systemic S12 (slot systemic), options/vol S16 (slot options), alpha/ML S13/S14 (slot alpha_ml), fundamentals S15, portfolio S18, execution realism S19, Observatory S20, engineering S21, frontend S22, verification S23. (3) Re-verify the Hawkes Event-simulation row and the API-14 limitation (slow-switching theory_mean_intensity).
* **Unresolved**: NVDA/MU final holdout evaluation blocked pending owner decision (do not reuse the consumed plan); regimes S09 regime-conditioned alpha / adaptive weighting have no API/UI and retraining/portfolio use is informational; Hawkes empirical calibration and realised-kernel empirical validation blocked (no event-level/intraday data); network GNN rows .13/.14 lack API/UI/training on data; S05.1.07 historical universe membership and S05.1.10 currency normalisation map to existing code not yet verified.
* **Outstanding**: re-verification of 11 section-6 rows and the section-5 rows; online e-BH; adapters for the remaining research contracts and an API/UI for `research/contracts.py`; verification of the 56 "Existing — unverified" rows; mathlib not-started (mean-field games/control, strategic execution; multivariate EVT beyond bivariate).
