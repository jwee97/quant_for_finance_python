# PHASE_II_IMPLEMENTATION_PLAN: skeleton (part C owns the cross-cutting sequence)

STATUS: SKELETON. Fill durations only after the audit is reviewed; none are invented here. Do not start broad implementation before the owner reviews the audit and specification.

## 1. Principles

Quality over count; reuse before build; every row verified by an independent pass; simulation recovery is not empirical validation; no protected holdout access; no live trading. The old tracker (474 rows) and Phase II tracker are separate denominators.

## 2. Sequence

| Step | Content | Phase II sections | Gate to leave the step |
|---|---|---|---|
| 1 | Existing remediation (not Phase II rows): finish S17.x incompletes that Section 30 builds on, S16.0.28, S18.0.28, S15.2.28 security rows, the S14.0.27 gate migration | original rows | `python scripts/tracker.py summary` movement recorded; `tracker.py check` 0 problems |
| 2 | Research data infrastructure | 24 (part A) | FILL(A): dataset contract, PIT dataset, lineage tests |
| 3 | Unified experiment orchestration | 25 (part B) | FILL(B): DAG runner enforces gates at every node; enumeration test |
| 4 | A small number of complete empirical studies (data first, pre-registration only after approval) | 26 (FILL) | FILL: pre-registration approved, results incl. negative |
| 5 | Market microstructure expansion | 27 (FILL) | FILL |
| 6 | Statistical learning and time-series modelling | 28-29 (FILL) | FILL: each model through the policy registry |
| 7 | Additional mathematical models | 30 (this part) | per row: dossier, analytical benchmark, limiting cases, convergence, independent verification |
| 8 | Cross-laboratory integration | FILL | FILL |
| incremental | Mathematical visualisation | 31 (this part) | P31.1.01-.03 before any panel; each panel through the shared block pathway |

Visualisation is incremental: the framework rows (P31.1.*) are in wave 0-1 of `roadmap_c.md`; every maths or study row adds its viz plan to its acceptance criteria and uses the framework.

## 3. Section 30/31 detail

See `roadmap_c.md` (waves, workstreams, parallel safety). Section 30 starts with the process gates (P30.12.*) and the "connect what exists" rows (P30.2.01, P30.6.01), then verified extensions, then heavy models last.

## 4. Per-row workflow (from CLAUDE.md task protocol)

1 read criteria; 2 inspect existing code; 3 state assumptions; 4 design; 5 implement; 6 integrate API; 7 integrate UI; 8 tests; 9 numerical/mathematical verification; 10 regression; 11 docs; 12 Phase II tracker; 13 evidence.
Implementer sets at most `Implemented - unverified`; an independent verifier runs `phase2_tracker.py apply FILE --allow-verified`. Typical rounds: 2-4.

## 5. Risks register (FILL at consolidation)

Data availability (rates/credit vols, event-level data), dependency risk (torch-only pieces, optional packages), compute cost of heavy MC tests, registry staleness guards, import-cycle ratchet, agent usage limits, review bottlenecks; plus the blockers listed in `roadmap_c.md`.

## 6. Reporting

After each milestone: counts before/after from both trackers, files modified, tests executed with results, unresolved issues, next action (CLAUDE.md persistence rule).
