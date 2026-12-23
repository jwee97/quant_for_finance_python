# Phase II part B roadmap: Sections 27, 28, 29

Planning only. No change to `src/`, `webapp/`, `tests/`, `MASTER_SPEC.md`, `tracking/requirements.csv`, `CLAUDE.md` or the 474-row denominator. Deliverables in this folder: `audit_s27.md`, `audit_s28.md`, `audit_s29.md`, `requirements_b.csv` (116 requirements), this file.

## 1. Counts

| Section | New requirements | MISSING | PARTIAL | IMPL_UNVERIFIED | IMPL_DISCONNECTED | BLOCKED | REDUNDANT (consolidation) | status Blocked |
|---|---|---|---|---|---|---|---|---|
| S27 Market microstructure | 45 | 18 | 18 | 4 | 0 | 4 | 1 | 4 |
| S28 Statistical learning | 34 | 20 | 8 | 4 | 0 | 0 | 2 | 0 |
| S29 Time series | 37 | 15 | 7 | 8 | 3 | 4 | 0 | 4 |
| Total | 116 | 53 | 33 | 16 | 3 | 8 | 3 | 8 |

Priority: P0 11, P1 29, P2 46, P3 30 (P0 = gating infrastructure and leakage). References: 66 of 116 rows cite only web-verified references; 50 rows include at least one `UNVERIFIED REFERENCE` (title/authors recalled but not confirmed this session; they must be checked before the requirement is implemented). ALREADY_VERIFIED capabilities (Kyle one-period, Avellaneda-Stoikov, Hawkes, AC/OW/square-root impact, queue-position, execution attribution, exchange rules, multiple testing, online e-BH, SPA/RC, regime models, forecast combination) are overlaps and are listed in the audits as covered by Sxx.x.xx, not counted.

Overlap with the original specification: 79 of 116 requirements name an original ID in `overlaps_original`; in every case the original row is either partially covering (so the new row is the missing remainder), a verification/integration of an unverified original (S11.0.25, S14.0.xx, S17.x), or a policy/leakage constraint (S14.0.27, S05.1.xx). Rows that would only restate a Verified original were not created (one was drafted and removed: a regression pin for online e-BH, S06.0.10-12). Three rows are consolidation work on redundant code (P27.8.05, P28.4.04, P28.5.01); the owner may decide to keep them out of the denominator since they add no new capability.

## 2. Dependency-ordered implementation roadmap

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

## 3. Workstreams that can run in parallel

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

## 4. Blockers (current)

| Requirement | Reason |
|---|---|
| P27.1.05 | needs a Massive plan with trades/quotes (quotes Advanced), key and recorded fixtures; none on platform |
| P27.2.04, P27.3.08, P27.7.02 | need licensed event-level (and for P27.7.02 multi-venue synchronised) data; platform ships none (S11.0.26 Blocked, same root cause) |
| P29.1.04 | needs real-time macro vintages (not shipped); mechanism testable on synthetic data |
| P29.7.03 | native wavelet implementation or approved `pywt` install (not installed; never installed in the repo env by this work) |
| P29.9.05 | Chronos/TimesFM weights not on platform (no Hugging Face cache, `chronos-forecasting` absent, `timesfm` 3.0.2 present); pretraining contamination cannot be excluded |
| P29.10.03 | needs owner approval of a study plan and an approved data source; protected holdouts stay untouched |

Pre-existing blockers that these rows inherit and do not resolve: S11.0.26 (event data), S13.0.24 / S14.0.26 (prospective evidence needs elapsed time), S15.2.07 (analyst estimates), S07.0.15 (supply chain).

## 5. Open design and owner decisions

1. New benchmark-policy families (P27.8.02 microstructure predictors, P29.1.02 time-series forecasting ladder, P29.9.03 sequence models, P28.7.02 meta-learning): the Dec 22 decision 1 rule requires owner-approved task-specific policies; any conflict with a MASTER_SPEC requirement must be flagged first. Specifically: extend `ml.forward_return.neural` or add a family; whether `sde.neural` (calibration) should be reused for forecasting (P29.9.02).
2. Dependency policy: native numpy implementation versus installing `pywt`, `knockpy`, `cvxpy`, `pymc`/`numpyro` (P28.3.04 SDP knockoffs, P29.3.04 TVP-SV-VAR, P29.7.03). Recommendation: native, no new dependency, equicorrelated knockoffs only.
3. Whether the three consolidation rows count in the new denominator.
4. Whether the econometrics workspace (P29.2.01) is a new tab or lives in the Forecast Lab.
5. Unverified references (50 rows) must be checked before implementation; owner may prefer to drop a method rather than implement from an unverified source (notably P27.5.03 latent LOB, P27.3.03 multi-level OFI, P28.1.05, P29.3.04).
6. Whether synthetic-only microstructure rows (queue-reactive, propagator, GLFT) justify full "Verified" status without any empirical layer: recommended answer: verification of the mathematics on simulation with `empirical = n/a` and an explicit "no market calibration" limitation, as already done for S19 rows.
7. Plan for any event-level empirical study: a pre-registration (assets/dates/thresholds fixed before results, immutable hashes after approval), as with the NVDA/MU prospective holdout rule.

## 6. Dependency risks

* Missing libraries (checked by import in this environment): pywt, cvxpy, pymc, numpyro, jax, numba, linearmodels, ruptures, knockpy, mapie, shap, sktime, darts, statsforecast, pykalman, skfolio, chronos. Present: numpy 2.5, scipy 1.18, pandas 3.0, scikit-learn 1.10, statsmodels 0.15, arch 9.0, torch 2.16, lightgbm 4.7, xgboost 3.5, hypothesis 6.177, sympy, networkx, pyarrow (duckdb absent), timesfm 3.0.2, hmmlearn 0.3.3.
* Version drift: numpy 2.x / pandas 3.0 / scipy 1.18 are very recent; third-party reference tools (statsmodels 0.15, arch 9.0) are the independent oracles for S29 verification; if they change behaviour tests may need tolerance review.
* Performance: native Gillespie/Python loops in `execution_sim/book.py` are slow for 1e6-path benchmarks (P27.2.02); numba is absent, so use vectorised or reduced-size benchmarks with Monte-Carlo intervals rather than adding a dependency.
* Compute cost: PAC-Bayes/knockoff/bootstrap simulation studies (hundreds of replications) must follow the `run_baseline.py` chunking and the existing "scale" parameter pattern of `sequential_sim.py` to keep the suite tractable.

## 7. Mathematical limitations (stated up front)

* Theorem guarantees (fixed-X knockoff FDR for n >= 2p, model-X with known covariance, polyhedral selective inference with Gaussian known-variance errors, PAC-Bayes for iid samples, Hedge/OGD regret bounds for bounded convex losses, Glosten-Milgrom/Kyle equilibria under their stated information structure) do not transfer to serially dependent, heavy-tailed, non-stationary financial data; each row requires a negative-control or empirical-FDR/coverage report and a label distinguishing theorem from observation.
* Simulation recovery is not market validation; every microstructure row on synthetic books is labelled synthetic and makes no calibration claim. ExecutionSimulator flow is exogenous: no feedback or information impact.
* Consistency of the micro-price, queue-reactive, propagator and MRR estimators on real data cannot be asserted without event-level data.
* VPIN is documented as a contested predictor; it is verified as a computation only.
* GPH/local-Whittle bandwidth choice and ARFIMA finite-sample bias are known; R/S Hurst is biased in short samples.
* MCS/SPA/DM use asymptotics and block-bootstrap tuning; HAC lag choice matters in short samples (P28.4.03 reports it).
* Foundation-model zero-shot evaluation on historical data is contaminated by pretraining unless the window is post-cutoff.
* No row requires an advanced model to outperform a simpler one as a condition of mathematical correctness.

## 8. Verification gaps (existing, to be closed by the rows above)

* `src/microstructure/order_flow.py` and `src/econometrics/*` have no independent verification pass, no tracker row of their own and (for econometrics) no API/UI.
* `validation/forecast_tests.py` (DM, Clark-West) has unit tests only and no HLN correction; four duplicate DM code paths exist.
* `probability/resampling.py` (the block bootstraps used by S06/S13 verified rows) has only the unit tests in `tests/test_stats.py`; coverage under dependence is not shown. Three further bootstrap copies exist.
* `models/online.py::hedge_aggregate` fixes its learning rate from a known horizon and reports a loose "bound" series; the regret bound is not tested adversarially.
* `execution_sim` studies are verified, but `microstructure/execution.py` duplicates Almgren-Chriss with a different kappa convention.
* No event-level leakage harness exists (`validation/leakage.py` operates on daily `MarketData`).
* Benchmark policy has no family for classical/time-series forecasting, microstructure predictors or meta-learning; `sde.neural`, `graph.forecast`, `pinn`, `rl.deep` have no runners.
* Reference verification: 50 requirement rows contain references marked `UNVERIFIED REFERENCE`; verified ones are tagged `[web-verified]` (title, venue, year found in bibliographic records during this audit; theorem statements were NOT checked against full text because most sources were abstract-level).

## 9. Next executable action

Review this folder with the other Phase II parts, resolve the owner decisions in section 5 (policy families, dependency policy, denominator treatment of consolidation rows), then start Level 1 P0 items. Do not start implementation before that review.
