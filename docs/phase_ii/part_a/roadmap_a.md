# Phase II Part A: roadmap for Sections 24, 25 and 26

Scope: planning only. 100 new atomic requirements in `requirements_a.csv` (S24 29, S25 26, S26 45); 3 candidate requirements recorded as covered by existing Verified rows and excluded from the new denominator (P24.03.03 by S05.1.10, P24.06.03 by S05.1.11, P24.08.03 by S15 PIT rows). 94 of the 100 touch original rows (66 distinct original IDs are cited); overlapping original rows keep their own IDs and statuses; incomplete original rows (S05.1.03, .05, .07 Failed verification; S07, S10, S16 Implemented-unverified; S14.0.27 In progress; S21.0.09/.14 In progress; all S17 items) are NOT re-counted.

Classification of the 100: PARTIAL 63, MISSING 20, BLOCKED_DATA_OR_DEPENDENCY 12, IMPLEMENTED_DISCONNECTED 4, IMPLEMENTED_UNVERIFIED 1. Status: Not started 88, Blocked 12. Priority P1 36, P2 40, P3 24.

## 1. Workstreams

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

## 2. Dependency-ordered tasks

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

## 3. What can run in parallel (safe)

* Stage 1 items A, B, C, D touch disjoint files (data layer, orchestrator package, docs/templates). Only the registry (P24.01.01) and the provenance enumeration (P24.14.02) touch `src/webapp/health_api.py` and `payload.py`; they must use the `slot:` mechanism of WORKSTREAM_BRIEF.md.
* WS-D2, WS-D3, WS-D4 are independent of WS-O*.
* The ten programme workstreams are independent of each other after WS-E0; they share only the multiplicity ledger (append-only) and the orchestrator.
* Not parallel-safe: anything that changes `MarketStore.upsert_bars` (P24.02.02), the `DatasetVersions` manifest (P24.11.01) and `ExperimentManager.spec_hash` (P25.07.05) at the same time, because stored identifiers change.

## 4. Blockers (all explicit)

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

## 5. Design decisions needed from the owner

* D1: Unify or bridge the two time models (engine events with `available_at` versus research bitemporal `(valid_time, known_time)` observations): one canonical store or a documented bridge (affects P24.03, P24.08, P24.13).
* D2: Change `MarketStore.upsert_bars` to append revisions (schema migration of any existing user database) or keep it and add a parallel raw store (P24.02.02).
* D3: Data acquisition: whether the owner will supply licensed data (equity histories with delistings, fundamentals, option chains, tick data) or approve forward collection of live observations (Deribit/Coinbase/Kraken/Cboe) whose terms must be read by a human first; without one of these, five programmes stay Blocked.
* D4: Compatibility rule for `framework.ExperimentManager.spec_hash` when data identity becomes a content hash (stored run identifiers would change).
* D5: Orchestrator technology: small in-repo DAG (recommended, networkx is installed) versus an external workflow engine (rejected in audit_s25 row 24 as redundant for single-host research); confirm.
* D6: Whether the research workspace gets a new "Orchestrator" tab or extends the existing research/experiments pages (P25.07.04).
* D7: Programme order and scope: programme 4 first is recommended because it is the only one fully testable on bundled data; confirm, and confirm that the 15-ETF reduced versions of programmes 2, 3, 8, 10 are acceptable as labelled limited studies rather than waiting for data.
* D8: Treatment of the bundled FRED market-quote series (VIX, MOVE): keep, label, or replace with an alternative licensed source.
* D9: Whether to declare `pydantic` as a dependency for spec validation (installed here, not declared in `requirements.txt`) or keep the existing hand-written validators.

## 6. Dependency risks

* R1: Python 3.13 sandbox with NumPy 2.5.3, pandas 3.0.5, SciPy 1.18.1, torch 2.16.0; `docs/engineering_dependencies.md` was generated with NumPy 2.4.6 / Python 3.11 and says Polars, Pydantic, Hypothesis are absent. Behaviour on pandas 3 (copy-on-write, string dtype) may differ from the environment of earlier verification; regenerate the dependency report first.
* R2: DuckDB is an optional extra and polars is absent; columnar event storage should rely on pyarrow (already a base dependency) unless the owner approves a new dependency (decision needed; S21.0.01 evaluation rule).
* R3: Hypothesis is installed but not declared; property-based tests required by Phase II need it declared in the test extra.
* R4: Ray is an optional extra with no tests; the executor's Ray backend is unverified, so determinism claims (P25.04.01) are for serial and joblib only.
* R5: Provider adapters depend on third-party services that change without notice (Yahoo chart endpoint, Cboe, Deribit); recorded fixtures are the only stable test basis.
* R6: SQLite append-only triggers protect `BitemporalStore` only against SQL-level mutation; file-level tampering is detected by hash only for `DatasetVersions`, not for the SQLite file (P24.02.03 should extend the audit).
* R7: The time-parse rewrite touched 233 modules; any new component using timestamps must use the shared parser (`src/utils/timeparse.py`) and may inherit unverified behaviour until re-verification.

## 7. Mathematical limitations to state in every programme report

* HAC/Newey-West and block bootstraps are asymptotic and sensitive to the lag and block length; with overlapping labels the effective sample is about T/h; with 15 assets cross-sectional statistics have very few independent units.
* e-values and confidence sequences are valid only under their stated assumptions (bounded observations, conditional null, constant conditional mean for the betting CS); AR(1) dependence violates them (stored 21.7% false rejection at phi=0.5).
* Linear and nonlinear shrinkage optimality is asymptotic with N and T both large; results at N=15, T=5200 do not support high-dimensional claims.
* Filtered regime probabilities depend on the model and refit schedule; there is no ground truth on real data; regime-conditioned statistics have an effective sample equal to the number of regime episodes.
* Hawkes cross-excitation is association; a latent common factor can produce apparent excitation; exponential kernels are a modelling choice.
* SVI/SSVI calibration is non-convex; arbitrage-free parameter conditions are necessary for no static arbitrage in the model, not evidence the surface is right.
* Conformal guarantees are marginal and need exchangeability or an explicit adaptive variant; the delay-d ACI bound in the repository is an extension without a published proof.
* Deflated Sharpe and reality-check results depend on the trial count; the ledger count is a lower bound on the true number of looks.
* Simulation recovery shows that an estimator can recover a generator's parameters; it does not show that markets follow the generator.

## 8. Verification gaps (what Phase II cannot yet claim)

* No requirement here is Verified; every row is Not started or Blocked. Independent verification (separate pass, `--allow-verified`) is required for each.
* The references in `requirements_a.csv` carry one of three marks: web-verified on 2026-12-22 (Croushore-Stark, Ledoit-Wolf 2004, Gneiting-Raftery, Gatheral-Jacquier, Eisenberg-Noe, Bacry et al. arXiv record, Hou-Xue-Zhang, Sandve et al., Wilkinson et al., Gu-Kelly-Xiu, Cont-Stoikov-Talreja, Ang-Bekaert, W3C PROV-DM, Acemoglu et al.), recorded in RESEARCH_REGISTRY.md (cited as [RESEARCH_REGISTRY id]), or UNVERIFIED REFERENCE (classic works cited from memory, not checked this session). No paper has been read in full.
* This audit did not execute any test, so statements about test counts are file-level; "Verified" statuses are the tracker's, not this audit's.
* Bacry et al. "Hawkes processes in finance": the arXiv record was verified; the journal volume cited in RESEARCH_REGISTRY RH4 was not re-confirmed by this search.
* Terms of use were read for seven sources only (data_sources_s24.md); everything else is NOT VERIFIED.
* Programme machinery in S07 and S16 and part of S10 is Implemented-unverified at the tip; programme requirements that depend on it cannot be completed ahead of their verification.
* No empirical result exists for any programme: all stored studies are simulated except accounting-identity checks on three SEC fixtures and a 15-candidate historical selection check, neither of which is a programme result.
