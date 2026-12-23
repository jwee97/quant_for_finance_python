# Phase II part B: audit of Section 28, Advanced Statistical Learning

Planning/audit only, from source at branch tip b633024. Original IDs from `tracking/requirements.csv`; Phase II IDs from `requirements_b.csv`. Overlaps are listed, not counted. Theorem guarantees are kept separate from empirical observations throughout: a guarantee holds under stated assumptions (iid, exchangeability, mixing, Gaussian errors, known covariance), an empirical observation holds only in the simulations that were run.

## 1. Existing statistical and validation infrastructure (reuse, do not duplicate)

| Area | Where | State |
|---|---|---|
| E-values, e-processes, confidence sequences, SPRT, e-BH, e-LOND, online e-BH, LORD++, SAFFRON, e-detectors | `src/validation/sequential.py` (990 lines), `sequential_sim.py`, `evidence_engine.py`, `webapp/sequential_api.py`, `static/evidence_sequential.js` | Verified (S06.0.01-20, 20 rows Verified), 5 `test_verify_sequential_*` files, `test_sequential_online_e_bh.py`, browser tests |
| White Reality Check, Hansen SPA, PBO/CSCV | `src/validation/multiple_testing.py` | Verified via S06.0.18 / S13.0.23; `tests/test_multiple_testing.py`, `tests/test_replication.py` |
| Romano-Wolf StepM, Storey q-values, BH/BY/Holm/Hochberg, deflated Sharpe, PSR, bootstrap CI (BCa) | `src/stats/inference.py` | unit tests in `tests/test_stats.py`; used by S13 rows |
| HAC and dependence-aware inference with one output contract | `src/ml/inference.py` (`StatResult`, `hac_mean`, `sharpe_inference`, `paired_difference`) | S14 family; `tests/test_ml_statistical_inference.py`, `test_ml_inference_parity.py` |
| Diebold-Mariano, Clark-West, OOS R2 | `src/validation/forecast_tests.py`; also `distributional/scoring.py::skill_test`, `benchmarks/policy.py::paired_loss_test`, `sequential.compare_forecasters` | four separate DM paths; no Harvey-Leybourne-Newbold option; `tests/test_forecast_tests.py` only (no independent verification pass) |
| Dependent bootstraps | `src/probability/resampling.py` (moving, circular, stationary, optimal block length, wild multipliers, subsampling); duplicates in `validation/robustness.py`, `validation/multiple_testing.py`, `stats/inference.py` | `tests/test_stats.py` only |
| Conformal prediction (split, online/ACI) | `src/distributional/conformal.py` | S10.0.10/.11 Implemented-unverified; `tests/test_verify_distributional_conformal.py` exists |
| Purged CV, CPCV, embargo, label-overlap uniqueness | `validation/cpcv.py`, `validation/walk_forward.py`, `ml/intervals.py` | used by S14.0.20/S14.0.27 |
| Leakage detection | `validation/leakage.py` (`scramble_future`, daily `MarketData`), `ml/featsel.py` (selection inside fit) | `tests/test_leakage*.py`, `test_verify_mllab_leakage.py` |
| Online learning | `src/models/online.py` (`OnlineRidge`, `NLMS`, `KalmanRW`, `hedge_aggregate`), `ml/ensembles.py` (`thompson_weights`, `hedge_weights`) | S14.0.23 Implemented-unverified; `tests/test_online.py`, `test_online_model.py` |
| Off-policy evaluation | `src/ml/offpolicy.py` | optional, ESS floor |
| Interpretability | `ml/explainability.py` (permutation importance, `shapley_sampling`), `models/explain.py` | S14.0.15/.16 Implemented-unverified; `tests/test_explain.py` |
| Robust allocation (DRO) | `src/ml/dro.py` | S17.3.05 Existing-unverified; allocation not learning |
| Double ML / causal forests | `causal/estimators.py`, `mathlib/causalforest.py` | S17.9.01 Existing-unverified, S17.9.04 Verified |
| Complexity | `src/ml/complexity.py` (random-feature ridge, "Virtue of Complexity") | a model, not a complexity measure |

Not installed in the environment (checked by import): `knockpy`, `mapie`, `shap`, `cvxpy`, `ruptures`, `statsforecast`, `skfolio`, `pymc`, `numpyro`, `jax`, `numba`, `pywt`. Installed: numpy 2.5, scipy 1.18, pandas 3.0, scikit-learn 1.10, statsmodels 0.15, arch 9.0, torch 2.16, lightgbm 4.7, xgboost 3.5, hypothesis 6.177, sympy, networkx. Consequence: knockoffs, debiased lasso, PAC-Bayes, MCS, bandits and OCO must be implemented natively on numpy/scipy/sklearn (no SDP solver; equicorrelated knockoffs need none).

## 2. Capability audit

| # | Capability | Classification | Exact code / tests | Original overlap | Phase II req |
|---|---|---|---|---|---|
| 1 | Statistical learning theory: empirical Rademacher, VC, growth function | MISSING | none (`rademacher` hit in `probability/resampling.py` is wild-bootstrap multipliers) | none | P28.1.01, P28.1.02 |
| 2 | Complexity measures of fitted models | PARTIAL | `ml/complexity.py::RandomFeatureRidge`; `mllab/frontier.py` | S14.0.03 Implemented-unverified | P28.1.05 (theory reference only) |
| 3 | Generalisation bounds under dependence / effective sample size | PARTIAL | `ml/intervals.py::average_uniqueness`, `concurrency`; `ml/inference.py::overlap_lags` | S14.0.27 | P28.1.03 |
| 4 | Algorithmic stability | MISSING | none | none | P28.1.04 |
| 5 | PAC-Bayes | MISSING | KL helpers only: `mathlib/bayes.py::gaussian_kl_diag_vs_full` (reusable) | none | P28.2.01, P28.2.02 |
| 6 | High-dimensional inference (debiased lasso) | MISSING | scikit-learn Lasso only; `stats/regression.py` OLS/HAC | none | P28.3.01, P28.3.02 |
| 7 | Selective inference | MISSING | none (hits for "selective/polyak" in `mathlib/bayes.py` are unrelated) | none | P28.3.06, P28.3.07 |
| 8 | Knockoff filters (fixed-X, model-X) | MISSING | none | none | P28.3.03, P28.3.04, P28.3.05 |
| 9 | Multiple testing: FWER/FDR, p and e versions | ALREADY_VERIFIED | `stats/inference.py`, `validation/sequential.py`, `validation/multiple_testing.py` | S06.0.10-12, S06.0.18, S13.0.23 | covered; front-door consolidation P28.3.08 (PARTIAL) |
| 10 | Online FDR, e-BH, LORD/SAFFRON/e-LOND | ALREADY_VERIFIED | `sequential.online_e_bh`, `e_lond`, `lord_plus_plus`, `saffron` | S06.0.10, S06.0.11, S06.0.12 | covered, no new requirement (a pin-only regression item was removed from the CSV) |
| 11 | E-processes and sequential forecast comparison | ALREADY_VERIFIED | `sequential.compare_forecasters`, `betting_e_process` | S06.0.02, S06.0.13 | covered |
| 12 | White RC, Hansen SPA, PBO, deflated Sharpe | ALREADY_VERIFIED | `multiple_testing.py`, `stats/inference.py` | S06.0.18, S13.0.23 | covered |
| 13 | Romano-Wolf stepwise testing | IMPLEMENTED_UNVERIFIED | `stats/inference.py::romano_wolf` | S13.0.23 (stated as verified; Romano-Wolf's own size/power not found in a verify_* file) | included in P28.3.08 equivalence tests |
| 14 | Model confidence set (Hansen-Lunde-Nason) | MISSING | none (only mentions in docstrings) | none | P28.4.01 |
| 15 | Diebold-Mariano / Clark-West | IMPLEMENTED_UNVERIFIED | `validation/forecast_tests.py` (no HLN correction; asymptotic normal only) | none | P28.4.03 |
| 16 | Giacomini-White conditional predictive ability; fluctuation test | MISSING | only a text mention in `benchmarks/policy.py` | none | P28.4.02, P28.4.05 |
| 17 | Duplicate DM paths | INAPPROPRIATE_OR_REDUNDANT | four implementations (see section 1) | none | P28.4.04 (consolidate) |
| 18 | Dependent bootstrap kernels | IMPLEMENTED_UNVERIFIED | `probability/resampling.py` | used by S13/S06 | P28.5.02 (coverage verification) |
| 19 | Duplicate bootstrap kernels | INAPPROPRIATE_OR_REDUNDANT | `robustness.stationary_bootstrap_indices`, `multiple_testing.bootstrap_means`, `stats/inference.bootstrap_ci` | none | P28.5.01 |
| 20 | Sieve bootstrap; wild bootstrap | PARTIAL | wild multipliers only | none | P28.5.03 |
| 21 | Online convex optimisation (OGD, EG/OMD, ONS, AdaGrad) | MISSING | `models/online.py` has RLS/NLMS/Kalman only | S14.0.23 | P28.6.01 |
| 22 | Expert aggregation (Hedge, fixed share) | IMPLEMENTED_UNVERIFIED | `models/online.py::hedge_aggregate` (eta set from known horizon, loose "bound" series), duplicate `ml/ensembles.py::hedge_weights` | S14.0.23, S13.0.19 | P28.6.02 |
| 23 | Contextual bandits | PARTIAL | non-contextual Thompson `ml/ensembles.py::thompson_weights`; OPE `ml/offpolicy.py` | none | P28.6.03 |
| 24 | Conformal / calibrated intervals | IMPLEMENTED_UNVERIFIED | `distributional/conformal.py` | S10.0.10, S10.0.11 | no new requirement |
| 25 | Robust learning (Huber, MoM) | MISSING | covariance-level only (Tyler, robust scatter) | S08.0.13-15 Verified (covariance) | P28.7.01 |
| 26 | Distributionally robust learning | PARTIAL | `ml/dro.py` (allocation) | S17.3.05 | no new requirement |
| 27 | Meta-learning | MISSING | transfer-learning rows exist but no MAML/meta structure | S14.0.05, S14.0.06 Implemented-unverified | P28.7.02 |
| 28 | Interpretable learning: Shapley attribution | IMPLEMENTED_UNVERIFIED | `ml/explainability.py::shapley_sampling` | S14.0.15, S14.0.16 | P28.7.03 |
| 29 | Interpretable-by-design learners | MISSING | none | none | P28.7.04 |
| 30 | Double/debiased ML, causal forests | IMPLEMENTED_UNVERIFIED | `causal/estimators.py`, `mathlib/causalforest.py` | S17.9.01-04 | no new requirement |
| 31 | Assumption/guarantee registry | PARTIAL | `evidence_engine.all_assumptions` (Section 6 only) | S06.0.19 | P28.8.01 |
| 32 | Simulation harness for size/power | PARTIAL | `validation/sequential_sim.py` | S06.0.20 | P28.8.03 |
| 33 | Workspace/API integration | MISSING | existing ML Lab / Sequential Evidence workspaces | S22 | P28.8.02 |
| 34 | Selection-pipeline leakage tests | PARTIAL | `ml/featsel.py`, `validation/leakage.py` | S14.0.27 In progress | P28.8.04 |

## 3. Counts for S28 (new requirements)

34 new requirements: MISSING 20, PARTIAL 8, IMPLEMENTED_UNVERIFIED 4, INAPPROPRIATE_OR_REDUNDANT 2 (consolidations P28.4.04, P28.5.01). Capabilities wholly covered by original rows (rows 9-12 above, plus conformal, DML, DRO) create no new requirements.

## 4. Design caveats recorded

* Knockoff FDR control is a theorem for fixed-X linear models with n >= 2p and exact exchangeability for model-X with known covariance. Financial features are serially dependent and covariances are estimated, so FDR on real data is an empirical observation at best (P28.3.05 requires the negative control).
* PAC-Bayes bounds assume iid samples; overlapping return labels violate that. The bound module must refuse rather than quietly apply (P28.2.02).
* Selective-inference conditional p-values assume Gaussian errors with known variance; the lasso path result is conditional on the selection event only.
* MCS/SPA/RC/DM tests are asymptotic and depend on block-bootstrap tuning; none implies economic significance.
* Bandit feedback is not observed for unchosen portfolio actions in a backtest, so historical bandit evaluation requires the OPE gate (P28.6.03).
* "Advanced models must beat simpler models" is NOT a correctness condition for any S28 method; each method is verified on its mathematics, and benchmark-ladder comparison is a separate research step under the policy registry.
