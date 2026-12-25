# Wave 4 time-series dossier: protocol, fair benchmark, comparison report and econometric verification evidence

Scope: P29.1.01-03, P29.2.02-06, P29.3.02, P29.4.01, P29.10.02. Status of every row: implemented, NOT independently verified (an independent verifier must re-derive the evidence). All evidence below is
SYNTHETIC simulation recovery or analytic/oracle agreement: nothing here is empirical validation, nothing is prospective, no alpha is claimed. Numbers come from `reports/ts_wave4_simulations.json`
(`python scripts/run_ts_simulations.py`, fixed seeds) and from the tests named in each section.

Production / oracle map (the oracle is never the production code):

| Area | Production | Independent oracle |
|---|---|---|
| ARIMA likelihood, parameters | `econometrics/arima.py` (exact Kalman likelihood, own code) | statsmodels `ARIMA`; multivariate-normal log-density on the exact autocovariance matrix (scipy + `arma_acovf`); psi weights by `scipy.signal.lfilter` |
| VAR, IRF, FEVD, Granger, Johansen | `econometrics/var.py` | statsmodels `VAR`, `coint_johansen`, `VECM`; analytic identities; planted DGP |
| GARCH family | `econometrics/garch.py` (own likelihood) | `arch` package; analytic unconditional variance and recursion; Patton robust-loss property |
| Test battery | `stats/timeseries.py` | statsmodels, `arch.unitroot`; Monte Carlo under stated DGPs |
| BVAR | `econometrics/factor.py::fit_bvar` (dummy observations) | closed-form conjugate posterior written independently in the test; OLS |
| DFM, Bai-Ng | `econometrics/factor.py` | planted factor model; `scipy.linalg.subspace_angles` |
| Protocol, fair benchmark, report | `forecast/protocol.py`, `forecast/evaluate.py::evaluate_fair`, `research/ts_forecast.py` | Wave 3 inference modules (`validation/dm_tests`, `model_confidence_set`, verified) as components; Monte Carlo of the report's own size |

## P29.1.01 Common forecasting protocol (`src/forecast/protocol.py`)
Layered on `forecast.base.Forecaster` (no second hierarchy). `ProtocolSpec` documents input history, unit (cumulative log return from the origin), output kind (samples | quantiles | mean_variance), minimum history,
information set, seeding and assumptions; `spec_of` derives one for every registered forecaster. `forecast_at(model, data, origin, horizons, n, seed)` masks the data at `origin` (position or timestamp, parsed by
`utils.timeparse`), refuses a fit cut-off after `as_of` (`LookaheadError`), seeds explicitly and stamps the information set in `Forecast.info["protocol"]`. Adapters (`PanelForecaster` family) for VAR, BVAR, VECM and DFM carry a dated
panel whose rows after the origin are dropped; `NetForecaster` wraps any `fit(X, y)/predict(X)` regressor (an `ml.deep` net, or an sklearn net in the tests) with a residual bootstrap. Outputs are samples scored by
`forecast.scoring` (CRPS, pinball). Not done: foundation-model adapters (no weights authorised or downloaded); a torch `ml.deep` sequence net is not wired (the generic adapter accepts one, untested here); quantile and mean+variance
output kinds are declared but only `samples` is produced.
Tests: `tests/test_ts_protocol.py` (adapter vs native VAR forecast and covariance, BVAR shrinkage, VECM error correction, seeded determinism, panel masking, timestamp/position equivalence, scoring consistency).

## P29.1.02 Fair benchmark protocol (`evaluate.evaluate_fair`, `forecast/ts_baselines.py`)
Identical rolling origins, horizons, information set (history up to the origin), refit schedule, loss (CRPS) and pre-declared primary metric for every model; equal declared tuning budget enforced; baseline ladder
random walk, drift (mean), AR(p) by BIC (ridge AR available); seasonal naive is not applicable to daily returns (stated in the result). Formal tier refuses without the required baselines (fail closed);
exploratory tier runs and is stamped UNVALIDATED; a failed fit is kept as NaN and counted; no outperformance threshold. IMPORTANT LIMIT: the acceptance asks for a task-family entry in `benchmarks.policy`; that file
was not edited (instructions). `docs/phase_ii/ts_forecast_policy_proposal.md` states the exact proposal and OWNER DECISION; until then results say `protocol_complete_no_policy_verdict` and `promotion_eligible: false`.
Tests: `tests/test_ts_fair_protocol.py` (baseline correctness incl. AR(1) recovery and analytic multi-step mean, fail-closed, identity hash, future rewrite).

## P29.1.03 Forecast-comparison report (`research/ts_forecast.py`)
DM with HLN correction (lag from the target overlap), Giacomini-White, model confidence set and Holm across model-versus-benchmark comparisons, all from the verified Wave 3 modules; states models compared, candidates and the declared
search size (an under-declared search is refused); carries the evidence hash. Null experiment (all models equal in expectation, 3 candidates, 300 replications): familywise Holm rejection rate 0.063 at nominal 0.05
(Wilson 99.7 percent band includes 0.05); power against a 10 percent lower loss exceeds 0.8.

## P29.2.02 ARIMA / state space / Kalman (`tests/test_ts_econometrics_arima.py`)
Model: ARIMA(p,d,q), exact Gaussian likelihood by the Kalman filter, `w_t = mu + sum phi_i w_{t-i} + e_t + sum theta_j e_{t-j}`. Results: log-likelihood equals statsmodels to 1e-6 at the oracle's optimum for four (p,q) orders;
parameters within 2e-3; forecast mean equals the closed form for AR(1); forecast variance equals `sigma2 * cumsum(psi^2)` with psi from `scipy.signal.lfilter` for d = 0, 1, 2; missing-data likelihood equals the exact marginal
Gaussian log-density to 1e-8; smoothed values at missing dates equal the conditional expectation; filtered differs from smoothed; rolling forecasts unchanged under a scrambled future. AR(1) 95 percent CI coverage 0.93 (200
replications, n = 400). Defect found and fixed: `fit_arima` accepted 2 observations for ARMA(3,3); it now refuses fewer than max(10, 3(p+q+1)) observations.
References: Durbin & Koopman (2012) UNVERIFIED REFERENCE; Lutkepohl (2005) UNVERIFIED REFERENCE (neither checked; none read in full).

## P29.2.03 VAR / VECM / Johansen / IRF / FEVD / Granger (`tests/test_ts_econometrics_var.py`)
Coefficients, log-likelihood, residual covariance, forecasts, forecast MSE, IRF (orthogonalised and not), FEVD and the Wald Granger test equal statsmodels (1e-8 to 1e-10). Orthogonal IRF at horizon 0 equals the Cholesky
factor; FEVD rows sum to 1; an explosive VAR is flagged `is_stable() == False`. NEW: `irf_bootstrap` (recentred residual bootstrap, percentile bands, seeded). Coverage of the true orthogonalised IRF on a planted VAR(1), 200
replications, nominal 0.90: 0.855 (UNDER-coverage, as expected of an uncorrected percentile bootstrap at n = 250; Kilian bias correction not implemented and refused explicitly). Johansen: trace and max-eigenvalue statistics
equal statsmodels; planted rank 1 selected in 0.913 of 150 replications (error rate 0.087); independent random walks: false-positive rate 0.10 (size distortion above nominal 0.05, n = 400, 3 series).
Granger Wald test: size within the Wilson band, power > 0.8 against a 0.3 coefficient.

## P29.2.04 GARCH family (`tests/test_ts_econometrics_garch.py`)
GARCH/GJR/EGARCH with Normal/Student-t: log-likelihood equals `arch` (after the n ln 100 Jacobian of the percent scaling) to 0.05 and the parameters agree (alpha, beta to 5e-3, nu to 2 percent); analytic unconditional variance,
persistence, half-life and the multi-step variance recursion verified by independent re-derivation; news-impact asymmetry; simulated variance matches the recursion. Parameter recovery (GARCH normal, n = 1500, 200
replications): mean alpha 0.078 (true 0.08), mean beta 0.876 (true 0.88), sd 0.017 and 0.029 (small-sample bias visible). QLIKE ranks the true variance first under both a noisy and a smooth unbiased proxy while absolute
error on variance does not (Patton 2011 property, demonstrated, reference UNVERIFIED). Walk-forward volatility unchanged by a rewritten future. Defect fixed: `fit_garch` accepted 20 observations and a constant series
(NaN); it now requires 100 finite returns and positive variance. Creal-Koopman-Lucas (2013) is [web-verified] in the row but is about GAS models, not used here.

## P29.2.05 Time-series test battery (`tests/test_ts_econometrics_tests.py`)
Statistics equal statsmodels / `arch` for ADF (n, c, ct; statistic, p, lags), KPSS, Phillips-Perron statistic (p-value interpolation differs by up to 0.01), Ljung-Box, variance ratio (robust and plain), Engle-Granger and
Granger F; ARCH-LM within 2 percent of statsmodels (different effective sample). 200-replication size/power: ADF size 0.05 (random walk n = 250), power 0.91 vs AR(0.9) and 1.0 vs AR(0.5); KPSS size 0.03, power 0.77 vs a
random walk (n = 300: modest); PP size 0.04, power 1.0; variance ratio size 0.06, power 0.905/0.945 vs AR(-/+0.15), robust to volatility switching; Ljung-Box size 0.065, power 0.94; deterministic trend: ADF with `ct`
and KPSS with `ct` behave correctly, ADF `c` loses power on a trend-stationary series. Hurst R/S on white noise (true 0.5): the textbook uncorrected slope is 0.56 / 0.57 / 0.55 at n = 100 / 400 / 2000 (biased up); the
platform's Anis-Lloyd-corrected estimator gives 0.475 / 0.507 / 0.503.

## P29.2.06 HAR, Kalman trend, Theta, Hidden Markov, Analogues (`tests/test_ts_forecasters_dgp.py`)
HAR: planted log-HAR coefficients (0.35, 0.35, 0.25) recovered as (0.349, 0.332, 0.272) at n = 6000 and equal a direct OLS to 5e-3. Kalman trend: variances recovered within a factor 2-3 at n = 500. Theta: SES alpha 0.3 recovered
(median within 0.12). HMM: regime volatilities (0.005, 0.02) recovered within 30 percent; staying probabilities within 0.08 (1260 days). For each: out-of-sample PIT on its own DGP is uniform (KS p > 0.01) and a documented
failure DGP is detected by CONDITIONAL calibration (Ljung-Box on the PIT and on its dispersion): predictable direction for HAR/Analogues/HMM/Kalman, volatility regimes for Kalman/Theta. Marginal PIT cannot see these failures
(an unconditional spread is right on average); that is why conditional checks are used. Causality of each is checked through the registered harness. No performance claim on real data. Corsi (2009) UNVERIFIED REFERENCE.

## P29.3.02 Minnesota BVAR (`tests/test_ts_econometrics_bvar_dfm.py`)
Dummy-observation posterior mean equals the closed-form conjugate posterior (prior precision (sigma_i j^decay / lambda)^2, own-lag prior mean) to 1e-8 for four (p, lambda, decay, prior-mean) settings; lambda -> infinity equals
OLS; lambda -> 0 equals the prior mean; shrinkage is monotone in lambda. DIFFERENCE FROM BGR, documented: the legacy prior scale sigma_i is the sd of differences/levels, not the univariate AR residual sd of Banbura-Giannone-
Reichlin; the new `scale="ar_residual"` option implements the BGR choice (verified against its own closed form); the default is unchanged. The returned Sigma is the OLS residual covariance (the prior's contribution to Sigma is not added),
and no marginal likelihood is implemented. Planted VAR(1), N = 20, T = 60: BVAR beats OLS one-step MSFE in 100 of 100 replications, median MSFE ratio 0.73. Reference BGR (2010) [web-verified].

## P29.4.01 Dynamic factor model and Bai-Ng criteria
Planted 3-factor model (N = 100, T = 200, AR(0.6) factors): IC1 and IC2 select the true r in 200 of 200 replications; IC3 only 61.5 percent (so the acceptance holds for IC1/IC2, not IC3); inadequate N = 10, T = 20: 1.7 percent
(the criterion is not reliable there; the acceptance says adequate N, T). Maximum principal angle between the estimated and true factor space: 29.1, 16.1, 10.8 degrees at (N, T) = (15, 40), (40, 100), (100, 250): shrinks with
N, T. Ragged edge / 10 percent missing completely at random: factor-space angle within 8 degrees of the dense case, common component of the missing cells correlated > 0.9 with the truth (the documented loss). With parameters held
fixed the Kalman-filtered nowcast is unchanged by a rewritten future (the smoother is not: negative control); the parameters themselves are estimated on the full sample passed, so a point-in-time nowcast must REFIT at each
origin (the `DFMForecaster` adapter does, proven by the harness). References Bai & Ng (2002), Stock & Watson (2002) [web-verified].

## P29.10.02 Causality harness (`forecast/causality.py`)
One harness: replace everything after the origin (history and panel) by noise, assert identical forecasts (same seed), assert the scramble is non-vacuous, and assert no state contamination (the same instance first run on the scrambled
future at a later origin). Negative control `LeakyCentredSmoother` fails. Registry: every method in `forecast.registry.METHODS` and every protocol adapter must be in `CAUSALITY_REGISTRY` (`uncovered()` must be empty, tested), so a new
model must opt in. Limit: a pass is necessary, not sufficient (a model cannot be proven causal by finite tests); the scramble is multiplicative noise on prices and Gaussian noise on panels.

## Not done / not claimed
No empirical study; no foundation or deep-net adapters beyond the generic wrapper; no task-family policy registered (owner decision); RESEARCH_REGISTRY rows not added; transfer-entropy / Granger "universal" tests named in the
assignment text are not part of the CSV row P29.10.02 (scramble harness) and were not built; bundled-ETF retrospective runs not executed (all evidence synthetic).

## Finite-sample findings recorded, not fixed (Wave 4b)
* **IRF residual-bootstrap band coverage 0.855 versus 0.90 nominal** (`reports/ts_wave4_simulations.json`, VAR(1), simulated). The percentile band of `econometrics.var.irf_bootstrap` uses a recentred residual bootstrap without small-sample bias correction of the autoregressive coefficients; OLS coefficients of persistent VARs are biased toward zero, so the bootstrap distribution is centred away from the truth and percentile bands under-cover. This is the textbook cause; no correction is implemented. `bias_correct=True` is refused rather than silently ignored. Consumers must read the bands as approximate lower-coverage intervals (about 85% actual for a 90% label in that DGP). A bootstrap-after-bootstrap correction (Kilian 1998) would be the standard remedy: UNVERIFIED REFERENCE (not bibliographically checked), not implemented.
* **Johansen trace test null false-positive rate 0.10 versus 0.05 nominal** (3 independent random walks, n=400, 150 replications, Monte Carlo standard error about 0.025, so 0.10 is about two standard errors above 0.05). Known tendency of the asymptotic trace test to over-reject in finite samples with several variables; reported rank (0.913 correct on a planted rank-1 DGP) is a descriptive aid, and a rank decision should not be treated as a size-5% test at n=400, k=3. No small-sample correction implemented.
* **Retrospective result**: see `ts_retrospective_results.md`; HAR in the registry underperforms the random-walk ladder at the 5-day horizon on these ETFs.
