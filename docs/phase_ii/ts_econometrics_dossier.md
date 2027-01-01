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
replications, nominal 0.90: 0.855 for the PLAIN percentile bootstrap (under-coverage at n = 250; the original Wave 4 finding). Since Wave 4c the default is a bootstrap-after-bootstrap bias correction (`bias_correct=True`; plain bands remain with `bias_correct=False`): the independent verifier measured pointwise coverage of the DEFAULT bands at 0.884 to 0.901 (R = 500, nominal 0.90) and simultaneous (all cells at once) coverage of 0.54 to 0.59, so the bands are pointwise and must not be read as a joint band. The earlier statement that the bias correction is 'not implemented and refused' is withdrawn. The Kilian reference was never verified and is not cited. Johansen: trace and max-eigenvalue statistics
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
Planted 3-factor model (N = 100, T = 200, AR(0.6) factors): IC1 and IC2 select the true r in 200 of 200 replications; IC3 selects it in 0.86 to 0.90 of replications depending on the seed set (see the IC3 table below), so the 95 percent acceptance holds for IC1 and IC2, not IC3; inadequate N = 10, T = 20: 1.7 percent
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

## Finite-sample findings and their Wave 4c treatment
* **IRF residual-bootstrap bands.** Plain percentile bands under-covered (pooled coverage 0.84 at T=100 and 0.855 at T=250 against nominal 0.90, VAR(1), 200 replications, 99 draws; the independent verifier measured 0.842 and 0.867 with 299 draws). Cause: OLS coefficients of a persistent VAR are biased toward zero and the bootstrap inherits that bias. `econometrics.var.irf_bootstrap` now defaults to a bootstrap-after-bootstrap bias correction (stage 1 estimates the coefficient bias, stage 2 generates samples from the bias-corrected coefficients and corrects each re-estimated set with the stage-1 bias term, both under a stability rule; an approximation, no nested third stage, documented in the docstring). Measured pooled coverage 0.88 (T=100) and 0.87 (T=250): better than plain, still BELOW nominal; the verifier's pin (200 replications, T=100, 299 draws, coverage >= 0.90 - 2 SE) passes. `bias_correct=False` returns the plain bands. The method is named by its procedure; the originating paper (Kilian 1998) was NOT bibliographically verified and is not cited as a verified reference.
* **Johansen deterministic term.** With `det_order=0` (unrestricted constant) the statsmodels critical values are valid only when the series drift; on driftless random walks the null false-positive rate of the 5% trace test was 0.097 at n=400, k=3 (0.12-0.14 asymptotically, independent Monte Carlo). `johansen` now has `drift="auto"|"present"|"absent"`: "present" is the statsmodels table (unchanged numbers), "absent" uses a table simulated here (`scripts/gen_johansen_tables.py` -> `src/econometrics/johansen_nodrift.json`, m = 1..8 common trends, n=1500, 10000 replications), "auto" pre-tests a zero mean of the differences at 1% (HAC Wald) and picks the table; both tables, the choice and warnings are returned. Measured false-positive rate with "auto": 0.063 driftless and 0.06 with drift 0.3 (300 replications, MC SE 0.013); planted-rank recovery 0.96 (n=400). The pre-test makes the size not exactly nominal for small non-zero drift. Max-eigenvalue and trace tables for more than 8 variables fall back to the drift table with a warning.
* **Measured selection rates of the three Bai-Ng criteria (planted factor panel, AR(0.6) factors, 200 replications, seeds 9000-9199 for the author's run; the independent verifier's figures use its own seeds and are given beside them).** Monte Carlo standard error of a rate near 0.9 is about 0.02, near 0.3 about 0.03.

  | N, T, true r | IC1 | IC2 | IC3 (author, seeds 9000-9199) | IC3 (verifier) |
  | --- | --- | --- | --- | --- |
  | 100, 200, 3 | 1.000 | 1.000 | 0.895 | 0.86 |
  | 200, 200, 3 | 1.000 | 1.000 | 0.365 | 0.305 |
  | 300, 300, 3 | 1.000 | 1.000 | 0.915 | 0.92 |
  | 50, 100, 3 | 0.985 | 1.000 | 0.240 | 0.17 |
  | 100, 200, 5 | 0.995 | 1.000 | 0.470 | 0.45 |

  IC3 reaches 95 percent in none of the five designs; its rate is not monotone in (N, T) (it is worst when N and T are equal, because its penalty ln(min(N,T))/min(N,T) is then smallest relative to the other two), so no "adequate N, T" restriction rescues the literal wording. The earlier figure of 61.5 percent in this dossier was a different design and seed set and is withdrawn. Script: `scripts/measure_bai_ng_rates.py` (output `reports/ts_bai_ng_rates.json`), which uses `tests/test_verify_phase2_wave4r_bvar_dfm.py::factor_panel`; the verifier's pin is `test_pin_every_returned_bai_ng_criterion_selects_the_true_r_at_adequate_n_t` and stays a strict xfail.
* **Bai-Ng IC3.** The penalty of IC3 is fixed by its definition and is too small for N=100, T=200, r=3 (planted r selected in 0.86 of replications, against 1.00 for IC1 and IC2). The requirement's 95% selection criterion is therefore met by IC1 and IC2, not IC3. `select_n_factors` defaults to IC2 and documents IC3 as not recommended. Proposed minimal amendment of the P29.4.01 criterion text (for the owner; the CSV was not edited): replace "Bai-Ng IC selects the true r in at least 95 percent of 200 replications" by "Bai-Ng IC1 and IC2 select the true r in at least 95 percent of 200 replications for adequate N, T; IC3 is reported with its measured rate".
* **Markov-chain forecasters.** `markov_volatility` states are terciles of trailing-month volatility, not estimated regimes; its reported stormy-state volatility is biased low (17-30%) when the storm regime is not a third of days, and the one-step distribution can fail calibration on some samples. Documented in the model's `fails` text and `state_level_note`; not changed.
* **Retrospective result**: see `ts_retrospective_results.md`; HAR in the registry underperforms the random-walk ladder at the 5-day horizon on these ETFs.


## Foundation-model adapter (P29.1.01) and the overlap limitation

`src/research/ts_foundation.py` implements the common forecasting protocol over a pluggable `FoundationBackend` (context window, quantile or sample output, horizon). It contains no model-hub access, no download and no network code, and ships no real backend. Weights are refused unless an identity record exists (model name, version, SHA-256 of the weights file, training-data cutoff, contamination note) and the local file hashes to the recorded checksum; a forecast whose origin precedes the training cutoff is refused as contamination. The run identity includes the backend id, the context length, the output kind and the record digest. The only backend in the repository is `StubBackend`, a deterministic AR(1) test double: the tests show mechanism (protocol conformance, refusals, causality-harness registration, identity coverage) and say nothing about foundation models. **No real foundation-model evaluation exists.** To enable one the owner must first record the identity (name, version, checksum, cutoff, contamination note), place the weights locally and let `verify_weights` pass, supply a backend that reads only that file, choose origins on or after the cutoff, and register a task-family benchmark policy. Evidence class: mechanism only, exploratory, never promotion eligible.

Overlap limitation: with origins spaced closer than the horizon the targets overlap; the end-to-end null rejection rate measured by the independent verifier at horizon 21, step 10 was 0.074, above nominal (see `ts_forecast_policy_proposal.md`).

## Wave 4x: centred state-space prior, Forecast Lab exposure

* `local_level` / `local_linear_trend` now start the filter at the sample mean (`a0 = mean`, level prior variance `1e7 sd^2`, slope `N(0, 1e7 sd^2)`), i.e. they filter the centred series. Against the independent mpmath exact-diffuse batch oracle the smoothed level agrees to 1e-8 sd and the log-likelihood to 1e-7 at mean/sd = 1e2, 1e3, 1e4, 3e4 and 1e5 (before: 4.4e-2 sd and 0.58 at 3e4). Invariant under a shift: innovations, F_t, log-likelihood, variances and q; the levels move by the shift. The documented limit for a gap inside the first k time steps (likelihood 4 to 24 from the exact diffuse one, smoother exact) is NOT removed: exact diffuse initialisation was not implemented. The Joseph form was not needed and was not adopted.
* New routes (exploratory, simulated, causal flags): `/api/tsresearch/statespace` (local level, local linear trend, time-varying regression, Kalman hedge ratio) and `/api/tsresearch/dfm` (Bai-Ng IC1/IC2/IC3, two-step DFM, ragged-edge nowcast, optional measured selection rates), with the matching Forecast Lab modes. Row P29.2.01 is not claimed.

## Wave 4z: causal prior, estimate invariance, compute budgets

* `local_level(y, causal=True)` / `local_linear_trend(y, causal=True)`: prior mean = the FIRST observation (slope 0), prior variance = 1e7 times the observation variance (a data-independent prior in the model's own units). Given the fitted variances the filtered path at `t` depends on `y_1..y_t` only (bitwise prefix-equal under 4 kinds of future rewrite), the fit is shift- and scale-equivariant, and P0/H is 1e7 at any mean/sd. The likelihood equals the default's and the exact diffuse one to O(1e-7): the diffuse prior makes the prior mean irrelevant (measured vs the mpmath oracle at mean/sd up to 1e6: smoothed level 2.7e-8 sd, loglik 5e-8). The variances are still whole-sample ML estimates (hyper-parameter leak, flagged). The default (`causal=False`) keeps the whole-sample centring and is NOT strictly causal (the route says so and sets `filtered: false` for it). The route default is `causal: true`.
* Estimates under a 1e5 sd shift (series seed 404, n 60): local level sigma2_eps/sigma2_eta agree to 2e-8 relative after the optimiser polish (L-BFGS-B tight tolerances then Nelder-Mead), previously 2.6e-3; trend sigma2_eps 1e-6, sigma2_level 7e-6; sigma2_slope sits at the boundary (compare absolutely). The claim is now: innovations, F_t, log-likelihood as functions of the parameters and the filtered/smoothed levels are shift-invariant up to rounding of `y - prior mean`; fitted variances agree to the optimiser tolerance, not exactly.
* The covariance update is the Joseph form (PSD to rounding). `time_varying_regression(causal_init=True)` returns `filtered_std` scaled by an EXPANDING variance estimate (innovations before `t` plus one pseudo-observation of 1): causal, defined at every date; a materially negative variance is a `ValueError`, never a NaN.
* `bai_ng_criteria(k_max >= min(N, T))` raises `ValueError` (the criteria are degenerate at k = min(N, T)); the DFM route refuses the same, and `n_factors >= min(N, T)`.
* Request bounds: state-space ML fits (`local_linear_trend`, `time_varying_regression`/`kalman_hedge_ratio` with `q` null) n <= 600, `local_level` n <= 1200 (a fixed `q` is one filter pass: no cap beyond 1200); DFM `n_series^3 * n <= 6e7` (the dense filter inverts an N x N matrix per date; n_series 50, n 200 measured 1.7 s) and `replications * n_series * n * min(n_series, n) <= 4e8`; typed 400 refusals with the budget in the message.
* `q` and `n_factors` explicit null / non-numbers are refused (absent = estimate / criterion choice); the page sends a non-numeric entry as typed so the server refuses it and the page shows the error.

## Wave 4aa: ARIMA optimiser (P29.2.02, numerical layer)

`fit_arima` maximises the exact Gaussian likelihood over an unconstrained space in which the AR and MA coefficients are mapped from tanh-transformed partial autocorrelations (Jones 1980, Monahan 1984), so every candidate is stationary and invertible. Since Wave 4aa it starts from four points (zeros, zeros shifted by 0.3 in PACF space, a Hannan-Rissanen regression, and a Yule-Walker fit of the AR part with a zero MA part), runs BFGS from each, polishes the two best distinct optima with L-BFGS-B and Nelder-Mead, and, when p + q >= 2, restarts eight times from seeded random perturbations of the best point, keeping the best likelihood throughout. `ARIMAResult.fit_info` records the winning start, whether a polish improved on BFGS, the number of evaluations, the convergence flag of the winning run and the largest inverse AR and MA root moduli.

Why: ARMA likelihoods with p, q >= 1 are multimodal near AR/MA cancellation and near the unit circle. The Wave 4z verifier showed three plain ARMA(2,2)/(3,1) series where the old two-start BFGS stopped 0.3 to 4.7 log-likelihood units below the optimum that statsmodels reaches. The likelihood itself was never wrong (it agrees with statsmodels to 5e-13).

Limits: the fit is slower than before (typically 0.2 s for p+q<=2 and a few seconds to a minute for higher orders, up to about 150 s for a difficult ARMA(3,3) on a loaded machine, because of the restarts); a global optimum is not guaranteed, only that no independent optimiser tried (statsmodels L-BFGS, Nelder-Mead, Powell from its defaults and from its own optimum) found a higher likelihood in the measured sweep recorded in `tracking/updates/fix_phase2_wave4aa.json`. Near-cancelling ARMA(3,3) fits put an MA root on the unit circle (the likelihood is flat there): the reported MA root modulus is then 1.0 to rounding and the parameters are weakly identified.

Other Wave 4aa changes: the dynamic-factor library refuses `n_factors >= number of series` with a typed `ValueError`; the DFM route replication budget is 2e7 (the earlier 4e8 could not bind; n_series 50, n 480, 50 replications took 116 s at load average 20 and is now refused); log-variance parameters of the structural optimiser are clipped to +-30, which removes the `exp` overflow warning during line searches. Known and not changed here: `src/dataplatform/route_classes.py` holds duplicate route entries (gate fixer owns that file).
