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

| Level | Rows | Row ids (rows within a level can run in parallel in different workstreams) |
|---|---|---|
| 1 | 61 | P24.01.01 P24.06.01 P24.08.01 P25.01.01 P27.1.01 P27.4.01 P27.4.02 P27.8.02 P27.8.05 P28.1.01 P28.1.02 P28.1.04 P28.2.01 P28.3.01 P28.3.03 P28.3.06 P28.4.03 P28.5.01 P28.6.01 P28.7.01 P28.7.03 P28.7.04 P28.8.01 P28.8.03 P29.1.01 P29.2.02 P29.2.03 P29.2.04 P29.2.05 P29.4.01 P29.5.03 P29.7.01 P29.7.03 P29.8.01 P30.1.01 P30.1.04 P30.1.05 P30.2.01 P30.2.04 P30.2.05 P30.3.01 P30.4.01 P30.4.02 P30.4.03 P30.6.01 P30.7.01 P30.7.06 P30.8.01 P30.8.02 P30.8.03 P30.9.01 P30.9.02 P30.9.03 P30.9.05 P30.10.01 P30.10.05 P30.11.01 P30.11.02 P30.11.04 P30.12.01 P31.1.01 |
| 2 | 73 | P24.01.02 P24.01.03 P24.02.01 P24.04.01 P24.08.02 P25.01.02 P25.01.03 P25.02.01 P27.1.02 P27.1.03 P27.1.06 P27.1.08 P27.7.01 P28.1.03 P28.1.05 P28.3.02 P28.3.04 P28.3.07 P28.3.08 P28.4.01 P28.4.02 P28.4.04 P28.4.05 P28.5.02 P28.5.03 P28.6.02 P28.6.03 P28.7.02 P28.8.04 P29.1.04 P29.2.01 P29.2.06 P29.3.01 P29.3.02 P29.4.02 P29.6.01 P29.7.02 P29.9.01 P29.9.04 P29.10.02 P30.1.02 P30.1.03 P30.2.02 P30.2.03 P30.3.02 P30.3.03 P30.5.01 P30.6.02 P30.7.02 P30.7.03 P30.8.04 P30.8.05 P30.9.04 P30.10.02 P30.10.03 P30.11.03 P30.12.02 P31.1.02 P31.1.03 P31.1.04 P31.1.05 P31.1.07 P31.3.01 P31.4.01 P31.5.01 P31.5.02 P31.6.01 P31.7.01 P31.8.01 P31.9.01 P31.10.01 P31.11.01 P31.12.01 |
| 3 | 39 | P24.02.02 P24.02.03 P24.03.01 P24.04.02 P24.05.01 P24.07.01 P24.14.01 P25.01.04 P25.02.02 P25.04.02 P26.00.04 P27.1.07 P27.2.02 P27.2.05 P27.3.02 P27.3.04 P27.3.06 P27.4.05 P27.5.01 P27.5.04 P27.7.02 P27.8.01 P27.8.04 P28.2.02 P28.3.05 P28.8.02 P29.1.02 P29.3.03 P29.4.03 P29.4.04 P29.5.01 P29.6.02 P30.5.02 P30.6.03 P30.6.04 P30.7.04 P30.7.05 P31.1.06 P31.13.01 |
| 4 | 38 | P24.03.02 P24.05.02 P24.06.02 P24.07.02 P24.09.01 P24.10.01 P24.10.02 P24.11.01 P24.12.01 P24.14.02 P25.04.01 P25.06.01 P25.06.04 P27.1.09 P27.1.10 P27.1.11 P27.2.03 P27.2.06 P27.3.03 P27.4.06 P27.5.02 P27.5.03 P27.6.02 P27.6.03 P27.8.03 P29.1.03 P29.3.04 P29.5.02 P29.7.04 P29.8.02 P29.9.02 P29.9.03 P29.9.05 P29.10.01 P30.6.05 P30.6.06 P30.10.04 P31.2.01 |
| 5 | 15 | P24.09.02 P24.13.01 P24.15.01 P25.02.03 P25.05.01 P25.06.02 P25.06.03 P26.00.02 P27.1.04 P27.2.01 P27.2.04 P27.3.01 P27.3.05 P27.6.01 P29.10.03 |
| 6 | 12 | P24.13.02 P25.02.04 P25.03.01 P25.07.01 P25.07.05 P26.00.01 P26.00.03 P27.1.05 P27.3.07 P27.3.08 P27.4.03 P27.4.04 |
| 7 | 13 | P25.03.02 P25.04.03 P25.05.02 P26.01.01 P26.02.01 P26.03.01 P26.04.01 P26.05.01 P26.06.01 P26.07.01 P26.08.01 P26.09.01 P26.10.01 |
| 8 | 13 | P25.04.04 P25.07.03 P25.07.06 P26.01.02 P26.02.02 P26.03.02 P26.04.02 P26.05.02 P26.06.02 P26.07.02 P26.08.02 P26.09.02 P26.10.02 |
| 9 | 12 | P25.07.02 P25.07.04 P26.01.03 P26.02.03 P26.03.03 P26.04.03 P26.05.03 P26.06.03 P26.07.03 P26.08.03 P26.09.03 P26.10.03 |
| 10 | 11 | P26.00.05 P26.01.04 P26.02.04 P26.03.04 P26.04.04 P26.05.04 P26.06.04 P26.07.04 P26.08.04 P26.09.04 P26.10.04 |

Longest dependency chain (10 rows): P24.01.01 -> P24.02.01 -> P24.05.01 -> P24.05.02 -> P25.02.03 -> P25.03.01 -> P25.04.03 -> P25.04.04 -> P25.07.02 -> P26.00.05.

### 4.1 Cross-section edges

```mermaid
flowchart LR
  S24["S24 Research Data Infrastructure"]
  S25["S25 Unified Experiment Orchestration"]
  S26["S26 End-to-End Empirical Research"]
  S27["S27 Advanced Market Microstructure"]
  S28["S28 Advanced Statistical Learning"]
  S29["S29 Advanced Time-Series Modelling"]
  S30["S30 Additional Mathematical Models"]
  S31["S31 Mathematical Visualisation"]
  S27 -->|1 edges| S24
  S31 -->|1 edges| S24
  S24 -->|1 edges| S25
  S24 -->|11 edges| S26
  S25 -->|23 edges| S26
  S28 -->|2 edges| S26
  S24 -->|1 edges| S27
  S29 -->|2 edges| S27
  S27 -->|1 edges| S28
  S28 -->|1 edges| S29
  S24 -->|1 edges| S30
  S30 -->|1 edges| S31
```

Cross-section dependency edges (computed from `depends_on`):

| Edge | Count |
|---|---|
| S24 depends on S27 | 1 |
| S24 depends on S31 | 1 |
| S25 depends on S24 | 1 |
| S26 depends on S24 | 11 |
| S26 depends on S25 | 23 |
| S26 depends on S28 | 2 |
| S27 depends on S24 | 1 |
| S27 depends on S29 | 2 |
| S28 depends on S27 | 1 |
| S29 depends on S28 | 1 |
| S30 depends on S24 | 1 |
| S31 depends on S30 | 1 |

## 5. Workstreams that can run in parallel

Workstreams touch disjoint new files except where noted; shared files change only through `slot:` lines. The table shows each workstream's rows and the dependency levels it spans.

| Workstream | Rows | Dependency levels spanned | First ... last row |
|---|---|---|---|
| (original id) | 10 | 1-1 | P30.1.04 ... P30.11.04 |
| WS-C0 | 2 | 1-2 | P30.12.01 ... P30.12.02 |
| WS-C1 | 8 | 1-4 | P30.1.01 ... P30.6.06 |
| WS-C2 | 6 | 1-3 | P30.2.01 ... P30.5.02 |
| WS-C3 | 11 | 1-3 | P30.1.03 ... P30.8.05 |
| WS-C4 | 14 | 1-4 | P30.3.01 ... P30.11.03 |
| WS-C5 | 7 | 1-3 | P31.1.01 ... P31.1.07 |
| WS-C6 | 13 | 2-4 | P31.2.01 ... P31.13.01 |
| WS-D1 | 21 | 1-6 | P24.01.01 ... P24.15.01 |
| WS-D2 | 2 | 2-3 | P24.04.01 ... P24.04.02 |
| WS-D3 | 4 | 1-4 | P24.06.01 ... P24.07.02 |
| WS-D4 | 2 | 4-5 | P24.09.01 ... P24.09.02 |
| WS-E0 | 5 | 3-10 | P26.00.01 ... P26.00.05 |
| WS-E01 | 4 | 7-10 | P26.01.01 ... P26.01.04 |
| WS-E02 | 4 | 7-10 | P26.02.01 ... P26.02.04 |
| WS-E03 | 4 | 7-10 | P26.03.01 ... P26.03.04 |
| WS-E04 | 4 | 7-10 | P26.04.01 ... P26.04.04 |
| WS-E05 | 4 | 7-10 | P26.05.01 ... P26.05.04 |
| WS-E06 | 4 | 7-10 | P26.06.01 ... P26.06.04 |
| WS-E07 | 4 | 7-10 | P26.07.01 ... P26.07.04 |
| WS-E08 | 4 | 7-10 | P26.08.01 ... P26.08.04 |
| WS-E09 | 4 | 7-10 | P26.09.01 ... P26.09.04 |
| WS-E10 | 4 | 7-10 | P26.10.01 ... P26.10.04 |
| WS-MS-A data model | 5 | 1-6 | P27.1.01 ... P27.1.05 |
| WS-MS-B reconstruction | 6 | 2-4 | P27.1.06 ... P27.1.11 |
| WS-MS-C queue and fill | 6 | 3-5 | P27.2.01 ... P27.2.06 |
| WS-MS-D estimators | 8 | 3-6 | P27.3.01 ... P27.3.08 |
| WS-MS-E theory models | 6 | 1-6 | P27.4.01 ... P27.4.06 |
| WS-MS-F book models | 4 | 3-4 | P27.5.01 ... P27.5.04 |
| WS-MS-G control | 3 | 4-5 | P27.6.01 ... P27.6.03 |
| WS-MS-H cross-venue | 2 | 2-3 | P27.7.01 ... P27.7.02 |
| WS-MS-I integration | 5 | 1-4 | P27.8.01 ... P27.8.05 |
| WS-O1 | 5 | 1-3 | P25.01.01 ... P25.02.01 |
| WS-O2 | 9 | 3-8 | P25.02.02 ... P25.04.04 |
| WS-O3 | 7 | 4-8 | P25.05.01 ... P25.07.06 |
| WS-O4 | 5 | 6-9 | P25.07.01 ... P25.07.05 |
| WS-SL-A theory | 5 | 1-2 | P28.1.01 ... P28.1.05 |
| WS-SL-B pacbayes | 2 | 1-3 | P28.2.01 ... P28.2.02 |
| WS-SL-C hd-inference | 8 | 1-3 | P28.3.01 ... P28.3.08 |
| WS-SL-D comparison | 5 | 1-2 | P28.4.01 ... P28.4.05 |
| WS-SL-E bootstrap | 3 | 1-2 | P28.5.01 ... P28.5.03 |
| WS-SL-F online | 3 | 1-2 | P28.6.01 ... P28.6.03 |
| WS-SL-G robust-meta-interp | 4 | 1-2 | P28.7.01 ... P28.7.04 |
| WS-SL-H integration | 4 | 1-3 | P28.8.01 ... P28.8.04 |
| WS-TS-A interface | 4 | 1-4 | P29.1.01 ... P29.1.04 |
| WS-TS-B classical | 6 | 1-2 | P29.2.01 ... P29.2.06 |
| WS-TS-C hd-var | 4 | 2-4 | P29.3.01 ... P29.3.04 |
| WS-TS-D factor-mixed | 4 | 1-3 | P29.4.01 ... P29.4.04 |
| WS-TS-E long-memory | 3 | 1-4 | P29.5.01 ... P29.5.03 |
| WS-TS-F score-driven | 2 | 2-3 | P29.6.01 ... P29.6.02 |
| WS-TS-G spectral-wavelet | 4 | 1-4 | P29.7.01 ... P29.7.04 |
| WS-TS-H functional-ct | 4 | 1-4 | P29.8.01 ... P29.9.02 |
| WS-TS-I sequence-models | 3 | 2-4 | P29.9.03 ... P29.9.05 |
| WS-TS-J integration | 3 | 2-5 | P29.10.01 ... P29.10.03 |

Parallel-safe groups (from the part roadmaps, confirmed against the merged graph): data platform (WS-D1..D4), orchestrator (WS-O1..O4) after P24.05.01, programme protocol (WS-E0), the ten programme workstreams after WS-E0 (they share only the append-only multiplicity ledger and the orchestrator), microstructure sub-streams (WS-MS-*), statistical-learning sub-streams (WS-SL-*), time-series sub-streams (WS-TS-*), Section 30 maths (WS-C1..C4), visualisation framework (WS-C5) then panels (WS-C6).

Serialise (not parallel-safe): every edit to `src/benchmarks/policy.py` (P27.8.02, P29.1.02, P29.9.02, P29.9.03, P28.7.02, P25.06.01); `MarketStore.upsert_bars` (P24.02.02), the `DatasetVersions` manifest (P24.11.01) and `ExperimentManager.spec_hash` (P25.07.05) (stored identifiers change); the three consolidation rows P27.8.05, P28.4.04, P28.5.01 (each rewires shared code behind verified tests; run `tests/test_multiple_testing.py tests/test_robustness.py tests/test_stats.py tests/test_verify_execsim_*.py tests/test_forecast_tests.py tests/test_benchmark_policy.py` before and after); shared registry files `mathlib_api.py`, `blocks.js`, `options_lab_api.py` (marked `slot:` lines only).

## 6. Priorities and gating rows

P0 rows make everything else checkable (dossier checker, viz schema and fail-closed origin badge, genuine-calculation proof, leakage harnesses). Do these first within their phase:

| Row | Class | Status | Requirement |
|---|---|---|---|
| P27.1.01 | MISSING | Not started | Define a canonical market-by-order (MBO) message schema (ts_event, ts_recv, available_at, venue sequence number, instrument_id, order_id, ac |
| P27.1.02 | MISSING | Not started | Define a market-by-price (MBP, aggregated depth) update schema with depth levels and snapshot/delta semantics, and an exact aggregation func |
| P27.1.03 | PARTIAL | Not started | Add a data-granularity gate: every microstructure dataset carries granularity in {daily_bar, intraday_bar, top_of_book, mbp, mbo, trades_onl |
| P27.1.06 | MISSING | Not started | Exchange event sequencing: deterministic ordering by (venue, sequence, ts_event), detection and typed handling of gaps, duplicates, out-of-o |
| P27.1.07 | PARTIAL | Not started | Order-book reconstruction from an MBO log by replaying messages through the existing price-time-priority matcher (reuse LimitOrderBook, do n |
| P27.1.08 | PARTIAL | Not started | Make the existing simulators (ZIFlow/ExecutionSimulator and lob.simulate_lob) emit a canonical MBO/MBP message log tagged source=synthetic,  |
| P27.8.03 | PARTIAL | Not started | Temporal-leakage test harness for event-level calculations: scramble all events after t and assert that every statistic available at t (sign |
| P28.8.04 | PARTIAL | Not started | Leakage test for any selection pipeline in S28 (knockoffs, lasso selection, bandit warm-start): selection and tuning happen only inside the  |
| P29.1.01 | PARTIAL | Not started | Common time-series forecasting protocol layered on the existing forecast.base.Forecaster (do not create a second hierarchy): adapters for ec |
| P29.1.02 | PARTIAL | Not started | Fair benchmark protocol for time-series forecasting: identical rolling origins, horizons, information sets, refit schedule, loss functions a |
| P29.10.02 | PARTIAL | Not started | Causality (scramble-future) test applied uniformly to every time-series model in S29 through one reusable harness. |
| P30.12.01 | MISSING | Not started | Require a model dossier for every new Section 30 model (mathematical formulation, assumptions and validity range, references, analytical or  |
| P31.1.01 | PARTIAL | Not started | Define one machine-readable visualisation specification (a 'viz block'): type, title, numeric payload, axes with units, and a mandatory orig |
| P31.1.02 | PARTIAL | Not started | Render the origin badge on every chart card and fail closed: a block lacking origin, or whose origin kind contradicts its data (an 'empirica |
| P31.1.03 | MISSING | Not started | Provide a 'genuine calculation' proof for every displayed number: each viz block carries a calc descriptor (function key plus validated para |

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

Scope: planning only. 100 new atomic requirements in `requirements_a.csv` (S24 29, S25 26, S26 45); 3 candidate requirements recorded as covered by existing Verified rows and excluded from the new denominator (P24.03.03 by S05.1.10, P24.06.03 by S05.1.11, P24.08.03 by S15 PIT rows). 94 of the 100 touch original rows (66 distinct original IDs are cited); overlapping original rows keep their own IDs and statuses; incomplete original rows (S05.1.03, .05, .07 Failed verification; S07, S10, S16 Implemented-unverified; S14.0.27 In progress; S21.0.09/.14 In progress; all S17 items) are NOT re-counted.

Classification of the 100: PARTIAL 63, MISSING 20, BLOCKED_DATA_OR_DEPENDENCY 12, IMPLEMENTED_DISCONNECTED 4, IMPLEMENTED_UNVERIFIED 1. Status: Not started 88, Blocked 12. Priority P1 36, P2 40, P3 24.

#### 1. Workstreams

| Workstream | Content | Requirements |
|---|---|---|
| WS-D1 | Registry, raw store, catalogue, versions, lineage, PIT builder, ingestion, governance, API/UI | P24.01.x-P24.05.x, P24.08.x, P24.10.x-P24.15.x |
| WS-D2 | Instrument master, delisting | P24.04.01-02 |
| WS-D3 | Quality framework, reconciliation | P24.06.01-02, P24.07.01-02 |
| WS-D4 | Event-level storage (mechanism now, real data Blocked) | P24.09.01-02 |
| WS-O1 | DAG spec, scheduling, contracts, component wrapping, config | P25.01.x, P25.02.01 |
| WS-O2 | Manifest, seeds, cache, resources, checkpoint, failure isolation | P25.02.02-04, P25.03.x, P25.04.x |
| WS-O3 | Sweeps, policy integration, taint, holdout and pre-registration | P25.05.x, P25.06.x, P25.07.06 |
| WS-O4 | Reporting, API, UI, legacy entry points | P25.07.01-05 |
| WS-E0 | Common programme protocol, evidence classes, multiplicity, inference helpers | P26.00.x |
| WS-E01 .. WS-E10 | One per programme | P26.01.x .. P26.10.x |

#### 2. Dependency-ordered tasks

Stage 0 (precondition, not new work; owned by the existing remediation track): independent re-verification of S05.1.03, S05.1.05, S05.1.07 and of the time-parse downgrades, re-verification of S07/S10/S16 Implemented-unverified rows needed by programmes 1, 4 and 7, and completion of S14.0.27 / S21.0.09 / S21.0.14. Phase II must not mark any of these Verified.

Stage 1 (foundations, can start in parallel; no cross-dependencies):
* A. P24.01.01, P24.01.02 (registry + licence record); then P24.14.01, P24.14.02.
* B. P24.02.01-03 (raw store), P24.02.02 (non-overwriting bar revisions with migration).
* C. P25.01.01-02 (DAG spec and scheduler; pure code on networkx or a small Kahn implementation) and P25.02.01 (config validation).
* D. P26.00.01-02, P26.00.04 (protocol template, evidence classes, inference helpers): documentation and schema work with no data dependency.

Stage 2 (depends on stage 1):
* P24.03.01-02 normalisation and the MarketStore-to-events bridge (after A, B).
* P24.05.01 catalogue (after B), P24.12.01 lineage graph (after B), P24.11.01 schema versioning.
* P24.08.01 vintage query verification (independent of the rest; can start in stage 1), P24.13.02 label regimes.
* P25.01.03-04 typed contracts and component wrapping (after C), P25.02.02-04 seeds and manifests (after C and P24.05.01 partially; the manifest format can start from the existing three formats).
* P25.03.01-02 cache, P25.04.x execution, resources, checkpoint, failure isolation (after C).
* P26.00.03 multiplicity ledger (after P25.05.01).

Stage 3 (integration):
* P24.05.02 ML pipeline commits DatasetVersions, P24.13.01 PIT builder, P24.10.01-02 incremental ingestion, P24.06.01-02 quality, P24.07.01-02 reconciliation, P24.04.x instrument master.
* P25.05.x sweeps and selection, P25.06.01-04 policy integration, taint propagation, P25.07.01-06 reporting, API, UI, legacy conversion, pre-registration.
* P24.15.01 data API/UI (after P24.05.01, P24.12.01).

Stage 4 (programmes; each depends on P26.00.x, P25.01.04 and P24.13.01):
* Run now (data present): programme 4 (all four requirements), then 3, 10, 2 (limited), 8 (limited).
* Simulation-recovery studies (`.02`) for all ten can run in parallel as soon as the protocol (`.01`) is frozen; they never become empirical evidence.
* Blocked until data exist: P26.01.03-04, P26.05.03-04, P26.06.03-04, P26.07.03-04, P26.09.03-04, plus P24.08.02 (vintages) and P24.09.02 (event data).

#### 3. What can run in parallel (safe)

* Stage 1 items A, B, C, D touch disjoint files (data layer, orchestrator package, docs/templates). Only the registry (P24.01.01) and the provenance enumeration (P24.14.02) touch `src/webapp/health_api.py` and `payload.py`; they must use the `slot:` mechanism of WORKSTREAM_BRIEF.md.
* WS-D2, WS-D3, WS-D4 are independent of WS-O*.
* The ten programme workstreams are independent of each other after WS-E0; they share only the multiplicity ledger (append-only) and the orchestrator.
* Not parallel-safe: anything that changes `MarketStore.upsert_bars` (P24.02.02), the `DatasetVersions` manifest (P24.11.01) and `ExperimentManager.spec_hash` (P25.07.05) at the same time, because stored identifiers change.

#### 4. Blockers (all explicit)

| ID | Blocker | Effect |
|---|---|---|
| B1 | No real option quotes or chains | P26.07.03-04 Blocked |
| B2 | No event-level (tick, quote, book) data and no verified licence for any source | P24.09.02, P26.06.03-04 Blocked |
| B3 | No fundamentals, filings, survivorship-free equity histories with delistings, or sector history in the repository (SEC EDGAR is reachable but nothing is stored and delistings are not available) | P26.05.03-04 Blocked; P26.01.03-04 Blocked (equity stat-arb) |
| B4 | No institution-level or position/margin data | P26.09.03-04 Blocked |
| B5 | FRED/ALFRED unreachable from the sandbox; bundled macro is latest vintage | P24.08.02 Blocked; revised macro series must be labelled in programme 3 |
| B6 | No prospective ledger with real commitments (needs time) | S13.0.24, S14.0.26 stay Blocked; no programme can claim PROSPECTIVE evidence |
| B7 | Licence status of bundled data (ETF CSVs from Yahoo, FRED market series, Fama-French) not established | P24.14.01 must precede export or publication |
| B8 | Protected holdouts: the old NVDA/MU holdout is consumed; the semiconductor plan is an unfrozen draft needing owner approval | No holdout access in any Phase II test; P25.07.06 tests use synthetic data only |

#### 5. Design decisions needed from the owner

* D1: Unify or bridge the two time models (engine events with `available_at` versus research bitemporal `(valid_time, known_time)` observations): one canonical store or a documented bridge (affects P24.03, P24.08, P24.13).
* D2: Change `MarketStore.upsert_bars` to append revisions (schema migration of any existing user database) or keep it and add a parallel raw store (P24.02.02).
* D3: Data acquisition: whether the owner will supply licensed data (equity histories with delistings, fundamentals, option chains, tick data) or approve forward collection of live observations (Deribit/Coinbase/Kraken/Cboe) whose terms must be read by a human first; without one of these, five programmes stay Blocked.
* D4: Compatibility rule for `framework.ExperimentManager.spec_hash` when data identity becomes a content hash (stored run identifiers would change).
* D5: Orchestrator technology: small in-repo DAG (recommended, networkx is installed) versus an external workflow engine (rejected in audit_s25 row 24 as redundant for single-host research); confirm.
* D6: Whether the research workspace gets a new "Orchestrator" tab or extends the existing research/experiments pages (P25.07.04).
* D7: Programme order and scope: programme 4 first is recommended because it is the only one fully testable on bundled data; confirm, and confirm that the 15-ETF reduced versions of programmes 2, 3, 8, 10 are acceptable as labelled limited studies rather than waiting for data.
* D8: Treatment of the bundled FRED market-quote series (VIX, MOVE): keep, label, or replace with an alternative licensed source.
* D9: Whether to declare `pydantic` as a dependency for spec validation (installed here, not declared in `requirements.txt`) or keep the existing hand-written validators.

#### 6. Dependency risks

* R1: Python 3.13 sandbox with NumPy 2.5.3, pandas 3.0.5, SciPy 1.18.1, torch 2.16.0; `docs/engineering_dependencies.md` was generated with NumPy 2.4.6 / Python 3.11 and says Polars, Pydantic, Hypothesis are absent. Behaviour on pandas 3 (copy-on-write, string dtype) may differ from the environment of earlier verification; regenerate the dependency report first.
* R2: DuckDB is an optional extra and polars is absent; columnar event storage should rely on pyarrow (already a base dependency) unless the owner approves a new dependency (decision needed; S21.0.01 evaluation rule).
* R3: Hypothesis is installed but not declared; property-based tests required by Phase II need it declared in the test extra.
* R4: Ray is an optional extra with no tests; the executor's Ray backend is unverified, so determinism claims (P25.04.01) are for serial and joblib only.
* R5: Provider adapters depend on third-party services that change without notice (Yahoo chart endpoint, Cboe, Deribit); recorded fixtures are the only stable test basis.
* R6: SQLite append-only triggers protect `BitemporalStore` only against SQL-level mutation; file-level tampering is detected by hash only for `DatasetVersions`, not for the SQLite file (P24.02.03 should extend the audit).
* R7: The time-parse rewrite touched 233 modules; any new component using timestamps must use the shared parser (`src/utils/timeparse.py`) and may inherit unverified behaviour until re-verification.

#### 7. Mathematical limitations to state in every programme report

* HAC/Newey-West and block bootstraps are asymptotic and sensitive to the lag and block length; with overlapping labels the effective sample is about T/h; with 15 assets cross-sectional statistics have very few independent units.
* e-values and confidence sequences are valid only under their stated assumptions (bounded observations, conditional null, constant conditional mean for the betting CS); AR(1) dependence violates them (stored 21.7% false rejection at phi=0.5).
* Linear and nonlinear shrinkage optimality is asymptotic with N and T both large; results at N=15, T=5200 do not support high-dimensional claims.
* Filtered regime probabilities depend on the model and refit schedule; there is no ground truth on real data; regime-conditioned statistics have an effective sample equal to the number of regime episodes.
* Hawkes cross-excitation is association; a latent common factor can produce apparent excitation; exponential kernels are a modelling choice.
* SVI/SSVI calibration is non-convex; arbitrage-free parameter conditions are necessary for no static arbitrage in the model, not evidence the surface is right.
* Conformal guarantees are marginal and need exchangeability or an explicit adaptive variant; the delay-d ACI bound in the repository is an extension without a published proof.
* Deflated Sharpe and reality-check results depend on the trial count; the ledger count is a lower bound on the true number of looks.
* Simulation recovery shows that an estimator can recover a generator's parameters; it does not show that markets follow the generator.

#### 8. Verification gaps (what Phase II cannot yet claim)

* No requirement here is Verified; every row is Not started or Blocked. Independent verification (separate pass, `--allow-verified`) is required for each.
* The references in `requirements_a.csv` carry one of three marks: web-verified on 2026-12-22 (Croushore-Stark, Ledoit-Wolf 2004, Gneiting-Raftery, Gatheral-Jacquier, Eisenberg-Noe, Bacry et al. arXiv record, Hou-Xue-Zhang, Sandve et al., Wilkinson et al., Gu-Kelly-Xiu, Cont-Stoikov-Talreja, Ang-Bekaert, W3C PROV-DM, Acemoglu et al.), recorded in RESEARCH_REGISTRY.md (cited as [RESEARCH_REGISTRY id]), or UNVERIFIED REFERENCE (classic works cited from memory, not checked this session). No paper has been read in full.
* This audit did not execute any test, so statements about test counts are file-level; "Verified" statuses are the tracker's, not this audit's.
* Bacry et al. "Hawkes processes in finance": the arXiv record was verified; the journal volume cited in RESEARCH_REGISTRY RH4 was not re-confirmed by this search.
* Terms of use were read for seven sources only (data_sources_s24.md); everything else is NOT VERIFIED.
* Programme machinery in S07 and S16 and part of S10 is Implemented-unverified at the tip; programme requirements that depend on it cannot be completed ahead of their verification.
* No empirical result exists for any programme: all stored studies are simulated except accounting-identity checks on three SEC fixtures and a 15-candidate historical selection check, neither of which is a programme result.

### Part B (Sections 27-29)

Planning only. No change to `src/`, `webapp/`, `tests/`, `MASTER_SPEC.md`, `tracking/requirements.csv`, `CLAUDE.md` or the 474-row denominator. Deliverables in this folder: `audit_s27.md`, `audit_s28.md`, `audit_s29.md`, `requirements_b.csv` (116 requirements), this file.

#### 1. Counts

| Section | New requirements | MISSING | PARTIAL | IMPL_UNVERIFIED | IMPL_DISCONNECTED | BLOCKED | REDUNDANT (consolidation) | status Blocked |
|---|---|---|---|---|---|---|---|---|
| S27 Market microstructure | 45 | 18 | 18 | 4 | 0 | 4 | 1 | 4 |
| S28 Statistical learning | 34 | 20 | 8 | 4 | 0 | 0 | 2 | 0 |
| S29 Time series | 37 | 15 | 7 | 8 | 3 | 4 | 0 | 4 |
| Total | 116 | 53 | 33 | 16 | 3 | 8 | 3 | 8 |

Priority: P0 11, P1 29, P2 46, P3 30 (P0 = gating infrastructure and leakage). References: 66 of 116 rows cite only web-verified references; 50 rows include at least one `UNVERIFIED REFERENCE` (title/authors recalled but not confirmed this session; they must be checked before the requirement is implemented). ALREADY_VERIFIED capabilities (Kyle one-period, Avellaneda-Stoikov, Hawkes, AC/OW/square-root impact, queue-position, execution attribution, exchange rules, multiple testing, online e-BH, SPA/RC, regime models, forecast combination) are overlaps and are listed in the audits as covered by Sxx.x.xx, not counted.

Overlap with the original specification: 79 of 116 requirements name an original ID in `overlaps_original`; in every case the original row is either partially covering (so the new row is the missing remainder), a verification/integration of an unverified original (S11.0.25, S14.0.xx, S17.x), or a policy/leakage constraint (S14.0.27, S05.1.xx). Rows that would only restate a Verified original were not created (one was drafted and removed: a regression pin for online e-BH, S06.0.10-12). Three rows are consolidation work on redundant code (P27.8.05, P28.4.04, P28.5.01); the owner may decide to keep them out of the denominator since they add no new capability.

#### 2. Dependency-ordered implementation roadmap

Levels come from the `depends_on` column (a topological sort, no cycles). Within a level, tasks in different workstreams run in parallel.

* Level 1 (no dependencies): P27.1.01 P27.4.01 P27.4.02 P27.8.02 P27.8.05 P28.1.01 P28.1.02 P28.1.04 P28.2.01 P28.3.01 P28.3.03 P28.3.06 P28.4.03 P28.5.01 P28.6.01 P28.7.01 P28.7.03 P28.7.04 P28.8.01 P28.8.03 P29.1.01 P29.2.02 P29.2.03 P29.2.04 P29.2.05 P29.4.01 P29.5.03 P29.7.01 P29.7.03 P29.8.01
* Level 2: P27.1.02 P27.1.03 P27.1.06 P27.1.08 P27.7.01 P28.1.03 P28.1.05 P28.3.02 P28.3.04 P28.3.07 P28.3.08 P28.4.01 P28.4.02 P28.4.04 P28.4.05 P28.5.02 P28.5.03 P28.6.02 P28.6.03 P28.7.02 P28.8.04 P29.1.04 P29.10.02 P29.2.01 P29.2.06 P29.3.01 P29.3.02 P29.4.02 P29.6.01 P29.7.02 P29.9.01 P29.9.04
* Level 3: P27.1.04 P27.1.07 P27.2.02 P27.2.05 P27.3.02 P27.3.04 P27.3.06 P27.4.05 P27.5.01 P27.5.04 P27.7.02 P27.8.01 P27.8.04 P28.2.02 P28.3.05 P28.8.02 P29.1.02 P29.3.03 P29.4.03 P29.4.04 P29.5.01 P29.6.02
* Level 4: P27.1.05 P27.1.09 P27.1.10 P27.1.11 P27.2.03 P27.2.06 P27.3.03 P27.3.08 P27.4.06 P27.5.02 P27.5.03 P27.6.02 P27.6.03 P27.8.03 P29.1.03 P29.10.01 P29.3.04 P29.5.02 P29.7.04 P29.8.02 P29.9.02 P29.9.03 P29.9.05
* Level 5: P27.2.01 P27.2.04 P27.3.01 P27.3.05 P27.6.01 P29.10.03
* Level 6: P27.3.07 P27.4.03 P27.4.04

Recommended sequencing against the global Phase II order (data infrastructure, orchestration, empirical studies, microstructure, statistical learning and time series, other models):

1. Gating work first (P0): P27.1.01 (schema), P27.1.03 (granularity gate), P27.1.06/.07/.08 (sequencing, replay, synthetic message logs), P27.8.03 and P29.10.02 (leakage harnesses), P28.8.04 (selection-pipeline leakage), P29.1.01 and P29.1.02 (common forecasting protocol and fair benchmark). These make later rows testable and keep the benchmark/leakage rules intact.
2. Verify and expose what already exists before adding models (cheap, high value): P29.2.01-06 (econometrics API and independent verification, P1/P2), P27.3.01/.02/.06/.07 (order_flow estimators), P28.4.03 (DM/Clark-West), P28.5.02 and P28.5.01 (bootstrap), P28.6.02 (Hedge), P28.7.03 (Shapley), P29.4.01 and P29.3.02 (DFM, BVAR).
3. Core new inference tools: P28.4.01 (MCS), P28.3.03/.04 (knockoffs), P28.3.01 (debiased lasso), P28.6.01 (OCO), P28.2.01 (PAC-Bayes), P29.3.01 (lasso VAR), P29.5.01 (GPH/Whittle), P29.6.01 (GAS).
4. Microstructure models on the reconstructed synthetic books: P27.2.02/.03, P27.3.04, P27.4.x, P27.5.x, P27.6.01.
5. Research-grade items last (P3): latent LOB, TVP-SV-VAR, meta-learning, S4/Mamba, functional models.
6. Empirical rows (P27.2.04, P27.3.08, P27.7.02, P29.10.03, P29.1.04, P29.9.05, P27.1.05) stay Blocked until data and owner approval exist.

#### 3. Workstreams that can run in parallel

Disjoint file sets, so they can run in separate worktrees with the existing `slot:` line and `tracking/updates/<name>.json` protocol of `WORKSTREAM_BRIEF.md`:

| Workstream | Requirements | Touches (new files unless noted) | Shared files (slot lines) |
|---|---|---|---|
| WS-MS-A/B data model and reconstruction | P27.1.* | `src/microstructure/events.py`-style new modules; reuse `execution_sim/book.py` read-only | microstructure API route table |
| WS-MS-C/D queue, fill, estimators | P27.2.*, P27.3.* | `src/microstructure/` new files; `order_flow.py` only extended | microstructure API |
| WS-MS-E/F/G/H theory, book and control models | P27.4-P27.7 | new modules | none |
| WS-SL-A/B theory and PAC-Bayes | P28.1.*, P28.2.* | new `src/stats/learning/*` | none |
| WS-SL-C hd inference | P28.3.* | new files | none (multiple-testing front door P28.3.08 touches `stats/inference.py`) |
| WS-SL-D comparison and WS-SL-E bootstrap | P28.4.*, P28.5.* | `validation/forecast_tests.py`, `probability/resampling.py` (consolidation touches four modules: sequence it alone) | benchmark policy |
| WS-SL-F online, WS-SL-G robust/meta/interpretable | P28.6.*, P28.7.* | `models/online.py`, new files | none |
| WS-TS-A interface | P29.1.* | `src/forecast/*` | forecast API, benchmark policy |
| WS-TS-B classical verification, WS-TS-C hd-VAR, WS-TS-D factor/mixed | P29.2-P29.4 | `src/econometrics/*`, new `tests/test_verify_econometrics_*` | new `/api/econometrics` route table |
| WS-TS-E/F/G | P29.5-P29.7 | new modules | none |
| WS-TS-H/I | P29.8, P29.9 | new modules, `ml/deep` adapters | benchmark policy |

Not parallel (serialise): P28.5.01 and P28.4.04 and P27.8.05 (each rewires shared code behind verified tests; run the dependent regression packs `tests/test_multiple_testing.py tests/test_robustness.py tests/test_stats.py tests/test_verify_execsim_*.py tests/test_forecast_tests.py tests/test_benchmark_policy.py` before and after); every edit to `src/benchmarks/policy.py` (P27.8.02, P29.1.02, P29.9.02, P29.9.03, P28.7.02).

Cross-section dependencies to respect: P27.4.04 and P27.7.01 need P29.2.03 (VAR/VECM verification); P28.4.01 (MCS) feeds P29.1.03; P29.1.02 depends on P28.4.01; P29.7.04 needs P29.7.03; P28.5.01 precedes P28.4.01.

#### 4. Blockers (current)

| Requirement | Reason |
|---|---|
| P27.1.05 | needs a Massive plan with trades/quotes (quotes Advanced), key and recorded fixtures; none on platform |
| P27.2.04, P27.3.08, P27.7.02 | need licensed event-level (and for P27.7.02 multi-venue synchronised) data; platform ships none (S11.0.26 Blocked, same root cause) |
| P29.1.04 | needs real-time macro vintages (not shipped); mechanism testable on synthetic data |
| P29.7.03 | native wavelet implementation or approved `pywt` install (not installed; never installed in the repo env by this work) |
| P29.9.05 | Chronos/TimesFM weights not on platform (no Hugging Face cache, `chronos-forecasting` absent, `timesfm` 3.0.2 present); pretraining contamination cannot be excluded |
| P29.10.03 | needs owner approval of a study plan and an approved data source; protected holdouts stay untouched |

Pre-existing blockers that these rows inherit and do not resolve: S11.0.26 (event data), S13.0.24 / S14.0.26 (prospective evidence needs elapsed time), S15.2.07 (analyst estimates), S07.0.15 (supply chain).

#### 5. Open design and owner decisions

1. New benchmark-policy families (P27.8.02 microstructure predictors, P29.1.02 time-series forecasting ladder, P29.9.03 sequence models, P28.7.02 meta-learning): the Dec 22 decision 1 rule requires owner-approved task-specific policies; any conflict with a MASTER_SPEC requirement must be flagged first. Specifically: extend `ml.forward_return.neural` or add a family; whether `sde.neural` (calibration) should be reused for forecasting (P29.9.02).
2. Dependency policy: native numpy implementation versus installing `pywt`, `knockpy`, `cvxpy`, `pymc`/`numpyro` (P28.3.04 SDP knockoffs, P29.3.04 TVP-SV-VAR, P29.7.03). Recommendation: native, no new dependency, equicorrelated knockoffs only.
3. Whether the three consolidation rows count in the new denominator.
4. Whether the econometrics workspace (P29.2.01) is a new tab or lives in the Forecast Lab.
5. Unverified references (50 rows) must be checked before implementation; owner may prefer to drop a method rather than implement from an unverified source (notably P27.5.03 latent LOB, P27.3.03 multi-level OFI, P28.1.05, P29.3.04).
6. Whether synthetic-only microstructure rows (queue-reactive, propagator, GLFT) justify full "Verified" status without any empirical layer: recommended answer: verification of the mathematics on simulation with `empirical = n/a` and an explicit "no market calibration" limitation, as already done for S19 rows.
7. Plan for any event-level empirical study: a pre-registration (assets/dates/thresholds fixed before results, immutable hashes after approval), as with the NVDA/MU prospective holdout rule.

#### 6. Dependency risks

* Missing libraries (checked by import in this environment): pywt, cvxpy, pymc, numpyro, jax, numba, linearmodels, ruptures, knockpy, mapie, shap, sktime, darts, statsforecast, pykalman, skfolio, chronos. Present: numpy 2.5, scipy 1.18, pandas 3.0, scikit-learn 1.10, statsmodels 0.15, arch 9.0, torch 2.16, lightgbm 4.7, xgboost 3.5, hypothesis 6.177, sympy, networkx, pyarrow (duckdb absent), timesfm 3.0.2, hmmlearn 0.3.3.
* Version drift: numpy 2.x / pandas 3.0 / scipy 1.18 are very recent; third-party reference tools (statsmodels 0.15, arch 9.0) are the independent oracles for S29 verification; if they change behaviour tests may need tolerance review.
* Performance: native Gillespie/Python loops in `execution_sim/book.py` are slow for 1e6-path benchmarks (P27.2.02); numba is absent, so use vectorised or reduced-size benchmarks with Monte-Carlo intervals rather than adding a dependency.
* Compute cost: PAC-Bayes/knockoff/bootstrap simulation studies (hundreds of replications) must follow the `run_baseline.py` chunking and the existing "scale" parameter pattern of `sequential_sim.py` to keep the suite tractable.

#### 7. Mathematical limitations (stated up front)

* Theorem guarantees (fixed-X knockoff FDR for n >= 2p, model-X with known covariance, polyhedral selective inference with Gaussian known-variance errors, PAC-Bayes for iid samples, Hedge/OGD regret bounds for bounded convex losses, Glosten-Milgrom/Kyle equilibria under their stated information structure) do not transfer to serially dependent, heavy-tailed, non-stationary financial data; each row requires a negative-control or empirical-FDR/coverage report and a label distinguishing theorem from observation.
* Simulation recovery is not market validation; every microstructure row on synthetic books is labelled synthetic and makes no calibration claim. ExecutionSimulator flow is exogenous: no feedback or information impact.
* Consistency of the micro-price, queue-reactive, propagator and MRR estimators on real data cannot be asserted without event-level data.
* VPIN is documented as a contested predictor; it is verified as a computation only.
* GPH/local-Whittle bandwidth choice and ARFIMA finite-sample bias are known; R/S Hurst is biased in short samples.
* MCS/SPA/DM use asymptotics and block-bootstrap tuning; HAC lag choice matters in short samples (P28.4.03 reports it).
* Foundation-model zero-shot evaluation on historical data is contaminated by pretraining unless the window is post-cutoff.
* No row requires an advanced model to outperform a simpler one as a condition of mathematical correctness.

#### 8. Verification gaps (existing, to be closed by the rows above)

* `src/microstructure/order_flow.py` and `src/econometrics/*` have no independent verification pass, no tracker row of their own and (for econometrics) no API/UI.
* `validation/forecast_tests.py` (DM, Clark-West) has unit tests only and no HLN correction; four duplicate DM code paths exist.
* `probability/resampling.py` (the block bootstraps used by S06/S13 verified rows) has only the unit tests in `tests/test_stats.py`; coverage under dependence is not shown. Three further bootstrap copies exist.
* `models/online.py::hedge_aggregate` fixes its learning rate from a known horizon and reports a loose "bound" series; the regret bound is not tested adversarially.
* `execution_sim` studies are verified, but `microstructure/execution.py` duplicates Almgren-Chriss with a different kappa convention.
* No event-level leakage harness exists (`validation/leakage.py` operates on daily `MarketData`).
* Benchmark policy has no family for classical/time-series forecasting, microstructure predictors or meta-learning; `sde.neural`, `graph.forecast`, `pinn`, `rl.deep` have no runners.
* Reference verification: 50 requirement rows contain references marked `UNVERIFIED REFERENCE`; verified ones are tagged `[web-verified]` (title, venue, year found in bibliographic records during this audit; theorem statements were NOT checked against full text because most sources were abstract-level).

#### 9. Next executable action

Review this folder with the other Phase II parts, resolve the owner decisions in section 5 (policy families, dependency policy, denominator treatment of consolidation rows), then start Level 1 P0 items. Do not start implementation before that review.

### Part C (Sections 30-31)

The `X:` cross-part notes that this text refers to were not present in `requirements_c.csv`; they are resolved to real ids in decision CP-06 (PHASE_II_MASTER_SPEC.md section 5): P30.6.06 now depends on P24.05.01, and the other Section 30/31 rows are tier-1 library rows with no Section 24/25 dependency by design.

Dependency order is from the `depends_on` column of `requirements_c.csv`. Cross-part dependencies (Section 24 data, Section 25 orchestration, benchmark gates) are listed as "X:" notes because part A and B IDs were not visible
when this was written; the consolidation step must convert them to real IDs.

#### Workstreams

| WS | Content | Rows | Safe to run in parallel with |
|---|---|---|---|
| WS-C0 | Process gates: model dossier checker, reference registry (P30.12.01-02) | 2 | all (do first, small) |
| WS-C1 | Stochastic processes, short-rate, HW, HJM, LMM, swaptions (P30.1.*, P30.6.*) | 7 | WS-C2, C5 |
| WS-C2 | Control, games (P30.2.*, P30.5.*) | 6 | WS-C1, C4, C5 |
| WS-C3 | Credit and exotics (P30.7.*, P30.8.*, P30.1.03) | 11 | C2, C4, C5 (C3 credit waits for C1 hazard/CIR) |
| WS-C4 | Numerical pricing, rare events, optimisation (P30.3.*, P30.9.*-P30.11.*) | 12 | C1, C2, C5 |
| WS-C5 | Viz framework (P31.1.*) | 7 | all maths workstreams |
| WS-C6 | Viz panels (P31.2-P31.13) | 13 | after P31.1.01/.02/.03 land |

Shared files (registry, `mathlib_api.py`, `blocks.js`, `options_lab_api.py`) must be touched only through the marked `slot:` lines of `WORKSTREAM_BRIEF.md`; tracker updates travel as `tracking/updates/*.json` for the ORIGINAL tracker and
as phase-II update files for `scripts/phase2_tracker.py apply`.

#### Dependency-ordered sequence

Wave 0 (no dependencies, immediately parallel): P30.12.01, P30.12.02, P31.1.01, P30.1.01, P30.2.01, P30.3.03, P30.6.01 (pointer: S18.0.28), P30.10.01, P30.11.01, P30.8.01, P30.8.02, P30.7.01, P30.9.02, P30.9.03.
Wave 1: P31.1.02, P31.1.03 (needs P31.1.01), P30.6.02 (needs P30.6.01), P30.3.01, P30.2.02, P30.5.01 (needs P30.2.01), P30.9.01, P30.10.02, P30.7.02, P30.8.05 (needs P30.8.01).
Wave 2: P31.1.04-.07, P31.2.01, P31.3.01, P31.4.01, P31.5.01, P31.6.01 (all need P31.1.01 and P31.1.03 for the proof), P30.6.03 (needs P30.6.02), P30.3.02, P30.5.02, P30.2.03, P30.7.03, P30.7.05, P30.8.03, P30.8.04.
Wave 3: P31.5.02, P31.7.01, P31.8.01, P31.9.01, P31.10.01, P31.11.01, P31.12.01, P31.13.01 (needs P30.2.01 and the framework), P30.6.04, P30.6.05, P30.7.04, P30.10.03, P30.10.04, P30.11.02, P30.1.02, P30.1.03.
Blocked/never before data: P30.6.06 (vol-cube data), any empirical calibration.

Original rows that Section 30 depends on and that must be finished by their own remediation queue first (not duplicated here): S17.1.04, S17.7.09/10 (verify before extending), S17.7.06-08 (MFG/MFC/strategic execution: implement under the original IDs; P30.5.* games may reuse their solvers),
S17.8.01 (multivariate EVT), S16.0.28 (pricing validation) and S18.0.28 (rates in the portfolio lab).

#### Priority rationale

P0: gates that make everything else checkable (dossier checker, viz schema, fail-closed origin badge, genuine-calculation proof). P1: connect what exists (control, short-rate), verify before extending (American unification, rare-event diagnostics),
and the visual panels that cost little. P2/P3: new models in order of financial relevance to the platform (rates and credit exposure, exotics) and verification cost (heavy: LMM, SLV, BSDE last).

#### Design decisions needing the owner (also in the final report)

* D1: Are P30.5 differential games new scope or part of S17.7.08 (strategic execution)? Chosen here: new scope for generic LQ games, execution game as an application that reuses S17.7.08 solvers.
* D2: Where do core rate models live? Options: keep in `assets` (layer 6), or create `src/rates` at layer 3 with the `assets` module re-exporting. Recommend the second; needs the owner to approve a new package and layer entry in `scripts/check_architecture.py`.
* D3: Whether S17.7.06-08 are to be implemented at all in Phase II. They are in the original denominator and remain there.
* D4: Which reference list policy: references marked UNVERIFIED must be verified at implementation time (P30.12.02).
* D5: Data source for rates/credit volatility (Blocked rows): ask the owner whether to ingest a licensed quote set or keep synthetic-only.
* D6: Merge S31 framework rows into S22.0.13/14 as acceptance criteria (zero overlap) or keep as new counted rows (current choice, with explicit `new_scope_over_original`).
* D7: Whether `hypothesis` is permitted as a test dependency for property-based tests (S21.0.01 evaluated it; confirm it is installed).
