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

## Session state (session 2, in progress; updated after merging the systemic-risk workstream)
* **Tracker** (`tracker.py summary`): Verified 173, Implemented — unverified 70, In progress 14, Blocked 2 (S11.0.26 no event-level data; S07.0.15 no supply-chain data), Failed verification 0, Existing — unverified 52, Not started 163 (of 474). Verified sections so far: 6 (partly), 7 (network), 8 (covariance), 9 (regimes), 10 (distributional, round 1: 13 rows), 11 (Hawkes), 17 (mathlib waves 1-2), 19 (execution, 24/25). Baseline of the existing suite: `python scripts/run_baseline.py --report` (failures attributed in VERIFICATION_REPORT.md; a clean re-run of chunks 045-052 on a quiet machine is still pending before any "baseline green" claim).
* **Workflow that works**: implementer agent (worktree) -> merge + `tracker.py apply tracking/updates/<name>.json` -> independent verifier agent (tests in `tests/test_verify_<area>_*.py`, `tracking/updates/verify_<area>.json`, applied only by the lead with `--allow-verified`) -> fixer (the implementer) -> re-verifier. Agents stall on the usage limit; after each reset resume them with SendMessage and restart the baseline runner (`python scripts/run_baseline.py --chunk-size 12 --workers 2`).
* **Agents (ids for SendMessage)**: distributional implementer ae67df24f79d644d3 / verifier a1181286f76544bb6 (round 2: 9 rows S10.0.04/.06/.09/.10/.11/.12/.13/.14/.17 awaiting re-verification; output `tracking/updates/verify_distributional_round2.json`; branch `worktree-agent-a1181286f76544bb6`); systemic implementer a272d47b11bacca37 (done, merged, 21 rows S12.0.01-.21 Implemented — unverified) / verifier a667a7aab363e3b14 (running; output `tracking/updates/verify_systemic.json`; branch `worktree-agent-a667a7aab363e3b14`); earlier: regimes afa8a9062de73e633 / acbbe11e55833f7b7; Hawkes a96503ea97e948f9d / a844d3bc23c8df589; mathlib a70fbf867f3fc7c56 / a052766877a1f8b6f; network ad8158110b36e49d5 / adf8d68d24afdad1b; covariance verifier a0b5e99f740c10dbf.
* **Next executable action**: (1) when a verifier reports, merge its branch, `python scripts/tracker.py apply tracking/updates/verify_<area>.json --allow-verified`, `tracker.py check`, `render`, commit + push; send defects to the implementer, then re-verify. (2) Merge the systemic limitations (docs/systemic_risk.md, tracking/updates/systemic.json) into KNOWN_LIMITATIONS.md. (3) Launch wave-two implementers not yet started: options/vol S16 (slot options), alpha/ML S13/S14 (slot alpha_ml), fundamentals S15, portfolio S18, Observatory S20, engineering S21, frontend S22, verification S23. (4) Re-verify Hawkes Event-simulation row and API-14 limitation.
* **Unresolved**: NVDA/MU final holdout evaluation blocked pending owner decision (do not reuse the consumed plan); regimes regime-conditioned alpha / adaptive weighting have no API/UI; Hawkes empirical calibration and realised-kernel empirical validation blocked (no event-level/intraday data); network GNN rows .13/.14 lack API/UI/training; S10.0.18 distribution-driven allocation not wired; systemic risk has no empirical validation on institutions (no data), DebtRank-style propagation unchecked against the paper, several theory items not implemented (Glasserman-Young probability theorems, GLT/Duarte-Eisenbach indices, Cifuentes-Ferrucci-Shin, SES, Rogers-Veraart rescue).
* **Outstanding**: re-verification of 11 section-6 rows and the section-5 rows (data layer + pipeline implemented, unverified); online e-BH; adapters/API/UI for `research/contracts.py`; verification of the 52 "Existing — unverified" rows; mathlib not-started (mean-field games/control, strategic execution; multivariate EVT beyond bivariate); S5.1.07 historical universe membership and S5.1.10 currency normalisation.
