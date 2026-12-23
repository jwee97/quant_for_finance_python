# Phase II part B: audit of Section 29, Advanced Time-Series Modelling

Planning/audit only, from source at branch tip b633024. Overlaps with original rows are listed, not counted.

## 1. What exists

### Econometrics (`src/econometrics`, about 1,600 lines)
`arima.py` (exact-likelihood ARMA via state space, `fit_arima`, `select_arima`, `rolling_forecasts`, Yule-Walker), `statespace.py` (`StateSpace` Kalman filter and smoother, local level, local linear trend, time-varying regression, Kalman hedge ratio), `var.py` (`fit_var`, `irf`, FEVD, Johansen, VECM, ECM), `garch.py` (GARCH/GJR/EGARCH, Normal/t, forecasts, QLIKE, walk-forward volatility), `factor.py` (Bai-Ng criteria, two-step PCA + Kalman dynamic factor with ragged edge, `fit_bvar` Minnesota prior with dummy observations), `trackers.py` (`kalman_ar1`, `sv_tracker`).

* Tests: `tests/test_econometrics.py` (422 lines, about 26 tests) compares with statsmodels (ARIMA, VAR, Johansen, VECM, local level) and `arch` (GARCH family) and checks parameter recovery and causality. That is a real independent reference, but there is NO `test_verify_econometrics*` suite and NO tracker row (the only mapped row is S17.1.06 "Stochastic filtering", Existing-unverified, pointing at `statespace.py`).
* API / UI: NO route and NO frontend imports `src.econometrics` (grep over `src/webapp`). It is reached only indirectly through the Forecast Lab (`forecast/others.py::ARMAReturns` uses `fit_arima`, `forecast/montecarlo.py::GarchMC` uses `fit_garch`, `forecast/stochvol.py` uses `trackers`) and `strategies/econometric.py`. VAR/VECM/BVAR/DFM/state space have no connection to any workspace.

### Forecast Lab (`src/forecast`, 3,000 lines; `webapp/forecast_api.py`, `static/forecast.js`)
The one common interface already exists: `forecast/base.py` (`History`, `Forecast` samples of cumulative log returns, `Forecaster` with `fit(history, horizons)` and `predict(state, history, horizons, n, rng)`, structurally causal), a registry of about 28 methods (`registry.CLASSES`: random walk, RiskMetrics, historical, Hull-White, GBM, stationary bootstrap, GARCH variants, FHS, EVT-FHS, GARCH-VG/NIG, Heston, jump diffusion, SV Kalman, HAR, PDV, Markov, HMM, GP, Kalman trend, Theta, ARMA, analogues, blends), `evaluate.py` (rolling origins, CRPS, pinball, coverage, PIT, blends), `scoring.py`, `verdict.py`. API `/api/forecast/plan|run|stop`; tests `test_forecast_*` (about 14 files) and `test_webapp_forecast_browser.py`. The interface is price -> distribution of cumulative log returns for one asset. It does not cover multivariate output (VAR), mean+variance-only models, or cross-sectional alpha models.

### Deep and foundation sequence models
`ml/deep/nets.py` (RNN, TCN, PatchTST, iTransformer, DLinear, N-BEATS, N-HiTS, TFT, autoencoder), `models/deep_forecast.py`, `models/deep_sequence.py` (FNN/CNN/LSTM/GRU/Transformer), `models/deep_family.py`, `strategies/deep.py` (Chronos-Bolt and TimesFM zero-shot wrappers; `chronos-forecasting` is not installed, `timesfm` 3.0.2 is installed, no model weights or Hugging Face cache present), `mathlib/signatures.py` (neural CDE, S17.2.05 Verified), `mathlib/neuralsde.py`. Benchmark policies in `src/benchmarks/policy.py` (11): `ml.forward_return.neural` (lists lstm, gru, tcn, patchtst, nbeats, nhits, itransformer, dlinear, tft, ...), `tsfm.zero_shot`, `dist.mdn_pnn`, `sde.neural` (no runner), `graph.forecast` (no runner), etc. Runners exist for distributional, scenario, GNN, hedging only (`benchmarks/runners.py`). There is no time-series-forecasting task family that covers classical models or multi-horizon point/quantile forecasts of macro/volatility series.

### Other related
`stats/timeseries.py` (ADF, PP, KPSS, variance ratio, R/S Hurst, Ljung-Box, ARCH-LM, Engle-Granger, Granger), `probability/ou.py`, `ml/features.py::fracdiff` (fixed-window fractional differencing), `assets/rates.py::nelson_siegel`, `fit_nelson_siegel`, `models/macro_forecast.py`, `mathlib/dynamics.py` (DMD, EDMD), regime and changepoint models (`models/regime_*`, S09 Verified), `probability/dynamic_copula.py` (S08.0.22 Verified).

### Not installed
`pywt` (wavelets), `linearmodels`, `pymc`, `numpyro`, `sktime`, `darts`, `statsforecast`, `pykalman`, `ruptures`, `numba`, `jax`, `cvxpy`. Installed: statsmodels 0.15, arch 9.0, scipy.signal, torch 2.16. Wavelets must be native or require an approved dependency (owner decision).

## 2. Capability audit

| # | Capability | Classification | Exact code | API/UI | Tests | Original overlap | Phase II req |
|---|---|---|---|---|---|---|---|
| 1 | Common forecasting interface | PARTIAL | `forecast/base.py::Forecaster`, `registry.METHODS` (single-asset return distribution only) | `/api/forecast/*`, `forecast.js` | `tests/test_forecast_base.py` etc. | S10.0.17 (scoring) | P29.1.01 |
| 2 | Fair benchmark protocol across model classes, reusing `src/benchmarks/policy.py` | PARTIAL | `forecast/evaluate.py` rolling origins; policies exist for neural/TSFM/distributional only | forecast API | `tests/test_forecast_evaluate.py`, `tests/test_benchmark_policy.py` | S14.0.27, owner decision 1 | P29.1.02, P29.1.03 |
| 3 | Real-time vintages | BLOCKED_DATA_OR_DEPENDENCY | `models/macro_forecast.py`, `marketdata/events.py` revision/available_at (mechanism) | none | `tests/test_macro_forecast.py` | S05.1.01 | P29.1.04 |
| 4 | ARIMA / state space / Kalman | IMPLEMENTED_UNVERIFIED | `econometrics/arima.py`, `statespace.py`, `trackers.py` | none (only through Forecast Lab ARMA/Kalman) | `tests/test_econometrics.py` vs statsmodels | S17.1.06 Existing-unverified | P29.2.01, P29.2.02 |
| 5 | VAR / VECM / Johansen / IRF | IMPLEMENTED_UNVERIFIED (disconnected) | `econometrics/var.py` | none | `tests/test_econometrics.py` vs statsmodels | none | P29.2.01, P29.2.03 |
| 6 | GARCH family | IMPLEMENTED_UNVERIFIED | `econometrics/garch.py` | via Forecast Lab GARCH-MC | `tests/test_econometrics.py` vs `arch` | S08.0.10 (DCC, covariance side) | P29.2.04 |
| 7 | Unit-root / cointegration / Granger battery | IMPLEMENTED_UNVERIFIED | `stats/timeseries.py` | none | `tests/test_stats.py` | none | P29.2.05 |
| 8 | Forecast Lab forecasters (HAR, HMM, Theta, Kalman trend, analogues) | IMPLEMENTED_UNVERIFIED | `forecast/others.py`, `markov.py`, `more.py` | Forecast Lab | `tests/test_forecast_methods.py`, `test_forecast_more_exact.py` | none | P29.2.06 |
| 9 | High-dimensional (lasso) VAR | MISSING | none (`network/graphs.py` hit is a graph estimator) | none | none | none | P29.3.01 |
| 10 | Bayesian VAR (Minnesota) | IMPLEMENTED_UNVERIFIED | `econometrics/factor.py::fit_bvar` | none | `tests/test_econometrics.py` | none | P29.3.02 |
| 11 | BVAR hyper-parameter selection, TVP-SV-VAR | MISSING | none | none | none | S09.0.08-11 (different model class) | P29.3.03, P29.3.04 |
| 12 | Dynamic factor models (two-step) | IMPLEMENTED_UNVERIFIED | `econometrics/factor.py` | none | `tests/test_econometrics.py` | S08.0.17 (covariance application Verified) | P29.4.01 |
| 13 | DFM by EM/QML | MISSING | none | none | none | none | P29.4.02 |
| 14 | Mixed-frequency (MIDAS, MF-VAR) | MISSING | none (the "midas" hit in `research/compare.py` is unrelated text) | none | none | none | P29.4.03, P29.4.04 |
| 15 | Fractional integration (GPH, local Whittle, ARFIMA) | MISSING | R/S Hurst only (`stats/timeseries.hurst_exponent`); `ml/features.py::fracdiff` is a feature transform | none | none | none | P29.5.01, P29.5.02; `fracdiff` verification P29.5.03 |
| 16 | Score-driven (GAS) | MISSING | none (the "GAS" matches are unrelated words) | none | none | S08.0.22 dynamic copulas Verified (different dynamics) | P29.6.01, P29.6.02 |
| 17 | Spectral analysis | MISSING | none beyond `np.fft` in `mathlib/topology.py` (surrogates) | none | none | S17.5.03/.04 (Koopman/DMD, not spectral estimation) | P29.7.01, P29.7.02 |
| 18 | Wavelets / multiscale | BLOCKED_DATA_OR_DEPENDENCY | none; `pywt` not installed; native implementation possible | none | none | none | P29.7.03 (dependency decision), P29.7.04 (causal multiscale; MISSING) |
| 19 | Functional time series | MISSING | Nelson-Siegel pieces only: `assets/rates.py`, `swaps/curves.py` | rates API/UI blocked per S18.0.28 | none | S18.0.28 | P29.8.01, P29.8.02 |
| 20 | Continuous-time forecasting (OU/CAR irregular sampling) | PARTIAL | `probability/ou.py`, `econometrics/trackers.py::kalman_ar1`, general `StateSpace` | none | `tests/test_trackers.py` | S17.1.04, S17.1.06 | P29.9.01 |
| 21 | Neural CDE / latent ODE forecasters | IMPLEMENTED_DISCONNECTED | `mathlib/signatures.py` (S17.2.05 Verified); policy `sde.neural` has no runner | mathlib workspace only | `tests/test_verify_mathlib_*.py` | S17.2.05, S17.2.06 | P29.9.02 |
| 22 | Existing deep nets on a common interface | IMPLEMENTED_DISCONNECTED | `ml/deep/nets.py`, `models/deep_forecast.py` (reached through ML Lab, not the Forecast Lab) | ML Lab | `tests/test_deep_models.py`, `test_ml_deep_modern.py` | S14.0.27 policy | P29.9.04 |
| 23 | Structured state-space sequence models (S4, Mamba-style) | MISSING | none (the "mamba/S4" grep hits are HTML/CSS strings) | none | none | none | P29.9.03 |
| 24 | Foundation models (Chronos, TimesFM) | BLOCKED_DATA_OR_DEPENDENCY | `strategies/deep.py` wrappers; policy `tsfm.zero_shot`; weights not on platform | via ML Lab strategy | `tests/test_benchmark_policy.py` | S14.0.27 | P29.9.05 |
| 25 | Forecast combination, Bates-Granger | ALREADY_VERIFIED (as tracked under the Forecast Lab tests; no tracker row) | `forecast/evaluate.py::combine_weighted`, `registry.BLEND*` | Forecast Lab | `tests/test_forecast_combine_exact.py` | S13.0.19 for alpha combination | no new requirement |
| 26 | Regime switching, changepoints | ALREADY_VERIFIED | `models/regime_*.py` | regime workspaces | `tests/test_verify_regimes_*.py` | S09.0.01-20 (S09.0.15 Impl-unverified, S09.0.20 In progress) | covered |
| 27 | Causality (scramble-future) harness for every forecaster | PARTIAL | structural for registry in `tests/test_forecast_base.py`; `validation/leakage.py` daily only | none | `tests/test_forecast_base.py`, `test_leakage.py` | S14.0.27 | P29.10.02 |
| 28 | Workspace integration | PARTIAL | `forecast_api.py`, `forecast.js` | existing | `tests/test_forecast_api.py`, `tests/test_webapp_forecast_browser.py` | S22 | P29.10.01 |
| 29 | Empirical comparison study | BLOCKED_DATA_OR_DEPENDENCY | none shipped; data need an approved source | none | `tests/test_forecast_study.py` (mechanism) | S13.0.24/S14.0.26 prospective rows Blocked | P29.10.03 |
| 30 | Empirical-mode decomposition, SSA | INAPPROPRIATE_OR_REDUNDANT | not proposed: EMD has end-effect and sifting look-ahead problems with no sampling theory for forecasting use; SSA overlaps spectral/PCA tools | n/a | n/a | n/a | no requirement |

## 3. Counts for S29 (new requirements)

37 new requirements: MISSING 15, IMPLEMENTED_UNVERIFIED 8, PARTIAL 7, BLOCKED_DATA_OR_DEPENDENCY 4 (all status Blocked), IMPLEMENTED_DISCONNECTED 3.

## 4. Fair-benchmark design (reusing `src/benchmarks/policy.py`)

1. Every model class (classical, high-dimensional, score-driven, multiscale, neural, TSFM) is wrapped by an adapter onto `forecast.base.Forecaster` (P29.1.01) so existing CRPS, pinball, PIT and calibration code is reused. Mean/variance models produce samples from their fitted predictive law; models that give only a point forecast are scored by squared/absolute error and labelled "point only".
2. A single rolling-origin protocol (`forecast/evaluate.py`), identical origins and information sets, pre-declared horizon set and primary loss, refit schedule recorded (P29.1.02). Eligible baselines: random walk, drift, AR(p) by BIC, HAR for volatility targets, constant-variance and RiskMetrics for scale.
3. Tiers as in the existing registry: library execution (no certificate), exploratory (stamped `unvalidated`), formal (baselines required, fails closed), promotion (enforced). New task families are added with `_add(Policy(...))`; no existing policy is weakened. This is an owner-decision item (new families, per the Dec 22 decision 1).
4. Inference: HAC-DM with overlap lag, HLN small-sample option, Clark-West for nested models, model confidence set and conditional predictive ability for many models (S28), multiplicity accounted for in the report (P29.1.03). Negative results kept. No universal outperformance threshold; advanced models are not required to beat simple ones to be mathematically correct.
5. Foundation models: evaluation windows must follow the model's declared training cutoff or be stamped `contamination-possible`; pretraining contamination of historical financial data cannot be excluded and is recorded as a limitation (P29.9.05).
6. Wavelet/multiscale features admit only causal (one-sided) filters; the common two-sided DWT is rejected for prediction by a leakage test (P29.7.04).

## 5. Findings worth knowing

* The econometrics library is the best-tested unverified code in the repository (independent references exist) and the least connected (no API, no UI, no tracker row). Exposing and independently verifying it (P29.2.01-05) is the cheapest high-value S29 work and it unblocks P27.4.04 and P27.7.01.
* There is no wavelet, spectral, long-memory, score-driven, mixed-frequency or functional-data code at all. All are new, native implementations.
* Two parallel forecasting stacks exist (Forecast Lab distribution forecasters; ML Lab cross-sectional deep forecasters) with different interfaces; the plan bridges them with adapters instead of a third interface.
