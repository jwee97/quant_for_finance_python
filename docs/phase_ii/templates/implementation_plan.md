# PHASE_II_IMPLEMENTATION_PLAN

Status: PLAN FOR OWNER REVIEW. No durations are estimated (none can be derived from the repository); effort is expressed as dependency levels and row counts computed from `depends_on`. Do not begin broad implementation until the audit and specification have been reviewed (section 8).

## 1. Principles

Quality over count; reuse before build; every row independently verified; simulation recovery is not empirical validation; no protected holdout access; no live trading; no weakening of benchmark enforcement, temporal integrity, provenance, evidence or promotion gates. Implementers set at most `Implemented — unverified`; an independent verifier applies `python scripts/phase2_tracker.py apply FILE --allow-verified`. The original tracker (474 rows) and the Phase II tracker are separate denominators. Per-row workflow follows CLAUDE.md: read criteria, inspect code, state assumptions, design, implement, integrate API, integrate UI, test, verify mathematics, regress, document, update the Phase II tracker, record evidence. Agents work in worktrees; shared files change only through `slot:` lines (`WORKSTREAM_BRIEF.md`); tracker updates travel as JSON files; after any merge that adds tests run `python scripts/observatory_report.py --write-docs` and `python scripts/verification_coverage.py --update-baseline`.

## 2. Roadmap (dependency-ordered phases)

| Phase | Content | Phase II sections | Entry gate | Exit gate |
|---|---|---|---|---|
| 1 | Completion of existing remediation (original rows; not Phase II rows) | original | owner review of this plan | the items in section 3 re-verified or recorded; `python scripts/tracker.py summary` movement recorded; `tracker.py check` 0 problems |
| 2 | Research data infrastructure | 24 (WS-D1..D4) | S05.1.03/.05/.07 re-verified (or the dependent rows explicitly scheduled behind them); OD-01, OD-02, OD-13, OD-24 decided | dataset contract, PIT dataset builder and lineage tests pass; truncation-invariance test on the builder; raw store integrity audit (P24.02.03); `phase2_tracker.py check` 0 problems |
| 3 | Unified experiment orchestration | 25 (WS-O1..O4) | P24.05.01 and P24.02.01 landed (manifest inputs); OD-05, OD-06, OD-10 decided | DAG runner enforces gates at every node; the node-type enumeration test (architecture 3.6) passes; golden tests orchestrated == direct (P25.01.04) |
| 4 | A SMALL number of complete empirical studies (programme protocol first, then programme 4; others reduced or Blocked) | 26 (WS-E0, WS-E01..E10) | P26.00.01 protocol frozen with a hash before any result; OD-08 decided; owner approval of every pre-registration; P26.00.04 inference helpers verified (CP-02) | pre-registered results incl. negative ones preserved; evidence class on every number; no claim beyond the evidence class |
| 5 | Market microstructure expansion | 27 (WS-MS-A..I) | P27.1.01 schema and P27.1.03 granularity gate; OD-16, OD-18 decided | each row verified on simulated data with `empirical = n/a` and a "no market calibration" limitation (OD-18), event-level rows stay Blocked |
| 6 | Statistical learning and time-series modelling | 28, 29 (WS-SL-*, WS-TS-*) | P29.1.01/P29.1.02 common protocol; P28.4.03, P28.5.02 verified; OD-12, OD-16 decided | each model through the policy registry; negative results kept |
| 7 | Additional mathematical models | 30 (WS-C0..C4) | P30.12.01 dossier checker; OD-15, OD-20, OD-21 decided | per row: dossier, analytical benchmark, limiting cases, convergence, independent verification |
| 8 | Cross-laboratory integration | cross-section edges below; original S10.0.18, S18.0.28 | the producing rows verified | end-to-end test through the DAG |
| incremental | Mathematical visualisation | 31 (WS-C5, WS-C6) | P31.1.01-.03 before any panel | each panel through the shared block pathway; origin badge and calculation proof pass |

Visualisation is incremental: the framework rows (P31.1.*) are at dependency levels 1-2; every maths or study row adds a visualisation plan to its acceptance criteria and uses the framework.

## 3. Existing machinery that must be verified first (not Phase II rows; never re-counted)

Phase II rows that build on these wait for their independent verification. Statuses are those of `tracking/requirements.csv` at the consolidation tip.

| Original rows | Status at tip | Needed by | Action |
|---|---|---|---|
| S05.1.03 (observation and availability timestamps), S05.1.05 (provenance and lineage), S05.1.07 (historical universe membership) | Failed verification (S05: 26 Verified, 3 Failed) | P24.03, P24.04, P24.12, P24.13, P25.02 | fix and re-verify before building PIT infrastructure |
| S07 (network): 5 Verified, 16 Implemented-unverified, 2 In progress, 1 Blocked (S07.0.15) | partial | programme 1 (P26.01.*) | independent verification pass; programme 1 stays Blocked for data regardless |
| S10 (distributional): 13 Verified, 5 Implemented-unverified (S10.0.04, .05, .10, .11, .18) | partial | programme 4 (P26.04.*), the first study | verify S10.0.04/.05/.10/.11 before programme 4 results; S10.0.18 (distribution-driven allocation `run()` not wired) |
| S16 (options): 28 Implemented-unverified | none verified at tip | programme 7, P29.8.01 | independent verification; programme 7 stays Blocked for data |
| S17 (mathlib): 46 Verified, 12 Existing-unverified, 2 Implemented-unverified, 7 In progress, 3 Not started | partial | Section 30 (P30.1.04/.1.05/.2.04 pointers, S17.7.06-08, S17.8.01) | verify S17.1.04, S17.7.09/.10 before extending; implement S17.7.06-08 under original ids |
| S14.0.27 (benchmark gate) In progress; S21.0.09 caching and S21.0.14 data versioning In progress; S14 rows Implemented-unverified (25) | partial | P25.03, P25.06, P27.8.02, P29.1.02 | complete gate migration; do not build orchestration caching on an unfinished S21.0.09 |
| S11.0.25 (order-flow estimators) Implemented-unverified; S11.0.26 Blocked | partial | S27 | P27.3.01/.02 verify and connect |
| S18.0.28 (rates in the portfolio lab) Implemented-unverified; S16.0.28 pricing validation | partial | P30.6.01 pointer, P30.9.04 pointer | complete under original ids |
| time-parse rewrite (233 modules) re-verification | pending (KNOWN_LIMITATIONS) | every new timestamp code | re-verify before stacking P24 on it |

## 4. Dependency graph (computed from `depends_on`; acyclic, checked by `scripts/phase2_consolidate.py` and `tests/test_phase2_consolidate.py`)

The graph has one node per row of `tracking/phase_ii_requirements.csv` (including pointer and excluded rows) and one edge per `depends_on` entry; levels are longest-chain depth from rows without dependencies. Rows in the same level can start together once their workstream's other prerequisites (section 3) are met.

{{waves}}

### 4.1 Cross-section edges

{{section_edges}}

## 5. Workstreams that can run in parallel

Workstreams touch disjoint new files except where noted; shared files change only through `slot:` lines. The table shows each workstream's rows and the dependency levels it spans.

{{workstreams}}

Parallel-safe groups (from the part roadmaps, confirmed against the merged graph): data platform (WS-D1..D4), orchestrator (WS-O1..O4) after P24.05.01, programme protocol (WS-E0), the ten programme workstreams after WS-E0 (they share only the append-only multiplicity ledger and the orchestrator), microstructure sub-streams (WS-MS-*), statistical-learning sub-streams (WS-SL-*), time-series sub-streams (WS-TS-*), Section 30 maths (WS-C1..C4), visualisation framework (WS-C5) then panels (WS-C6).

Serialise (not parallel-safe): every edit to `src/benchmarks/policy.py` (P27.8.02, P29.1.02, P29.9.02, P29.9.03, P28.7.02, P25.06.01); `MarketStore.upsert_bars` (P24.02.02), the `DatasetVersions` manifest (P24.11.01) and `ExperimentManager.spec_hash` (P25.07.05) (stored identifiers change); the three consolidation rows P27.8.05, P28.4.04, P28.5.01 (each rewires shared code behind verified tests; run `tests/test_multiple_testing.py tests/test_robustness.py tests/test_stats.py tests/test_verify_execsim_*.py tests/test_forecast_tests.py tests/test_benchmark_policy.py` before and after); shared registry files `mathlib_api.py`, `blocks.js`, `options_lab_api.py` (marked `slot:` lines only).

## 6. Priorities and gating rows

P0 rows make everything else checkable (dossier checker, viz schema and fail-closed origin badge, genuine-calculation proof, leakage harnesses). Do these first within their phase:

{{p0}}

## 7. Compute and dependency risks

See PHASE_II_OPEN_ITEMS.md section 4 for the complete list (R-01 to R-11). Planning consequences: regenerate `docs/engineering_dependencies.md` in the target environment first (R-01); implement natively, without `pywt`, `cvxpy`, `pymc`, `knockpy`, `numba` unless OD-12 approves (R-02); use pyarrow only for columnar events (OD-13); declare `hypothesis` in the test extra (OD-11); treat Ray as unverified, so determinism claims are for serial and joblib (R-03); keep heavy Monte Carlo tests inside the `run_baseline.py` chunking with a `scale` parameter (R-08); run suites with `OMP_NUM_THREADS=1 PYTHONHASHSEED=0` and at most 2 workers.

## 8. What must NOT start before the owner reviews

1. Any Phase II implementation beyond the planning tooling in this repository (`scripts/phase2_tracker.py`, `scripts/phase2_consolidate.py` and their tests).
2. Any change to `src/benchmarks/policy.py` (new families need owner approval, OD-16), `scripts/check_architecture.py` LAYERS (OD-15, OD-24), or the staleness-guard baselines (OD-23).
3. Any new dependency (OD-10 to OD-13) or any data download, scrape or storage of third-party data (licence terms are NOT VERIFIED for all but seven sources; OD-03, OD-09).
4. Any pre-registration freeze, protected-holdout access or evaluation, any reuse of the consumed NVDA/MU holdout, any use of the unfrozen semiconductor plan.
5. Any `MarketStore.upsert_bars` change (OD-02) or `spec_hash` change (OD-05).
6. Any claim of empirical findings for programmes 1, 5, 6, 7, 9.
7. Any live trading, order routing or broker integration (never).

## 9. First actions after review (in order)

1. Owner answers OD-01 to OD-24 (PHASE_II_OPEN_ITEMS.md); the consolidator records the answers in the rows' `limitations` and re-imports.
2. Close phase 1 items in section 3 (these are original rows owned by the existing remediation queue).
3. Start phase 2 and the parallel-safe P0 rows: P24.01.01-02 (registry and licence record), P31.1.01 (viz block schema), P30.12.01 (model dossier checker), P27.1.01 (canonical event schema), P25.01.01 (DAG specification), P26.00.01 (protocol template).
4. Report after each milestone: counts before/after from both trackers, files modified, tests run with results, unresolved issues, next action (CLAUDE.md persistence rule).

## Appendix: part roadmaps (verbatim, for traceability)

### Part A (Sections 24-26)

{{roadmap_a}}

### Part B (Sections 27-29)

{{roadmap_b}}

### Part C (Sections 30-31)

The `X:` cross-part notes that this text refers to were not present in `requirements_c.csv`; they are resolved to real ids in decision CP-06 (PHASE_II_MASTER_SPEC.md section 5): P30.6.06 now depends on P24.05.01, and the other Section 30/31 rows are tier-1 library rows with no Section 24/25 dependency by design.

{{roadmap_c}}
