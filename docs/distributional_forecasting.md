# Distributional alpha forecasting (MASTER_SPEC section 10)

Code: `src/distributional/` (backend: `scoring`, `predictive`, `sim`, `quantile`, `density`, `neural`, `joint`, `multivariate`, `conformal`, `ensemble`, `tail`, `portfolio`, `evidence`, `pipeline`, `report`),
`src/webapp/distributional_api.py` (14 routes under `/api/distribution/`), `src/webapp/static/distributional.js` (the card on the **Forecast** page, mounted by a three-line hook in `forecast.js`), tests
`tests/test_distributional_*.py` and `tests/test_webapp_distributional_browser.py`, and `scripts/run_distributional_studies.py` -> `reports/distributional_studies.json`, which produces every number quoted below
(seeds are fixed in the script).

**Status: implemented; 13 of the 17 rows were independently verified (see VERIFICATION_REPORT.md) and the defects the verifier found in the other four are fixed here and await re-verification (section 14); the net-of-cost portfolio evaluation of S10.0.17 part (b) is section 15.** Simulated results are SYNTHETIC: they show a method behaving when its assumptions hold or fail, with the true distribution known.
Historical results (section 12) are walk-forward forecasts of the platform's bundled daily ETF prices and are *prediction*, not causation, and no claim of alpha. A good score is not an edge.

## 1. What a distributional forecast is, and how it is judged

A forecast is a distribution `F_t` for the outcome `y_t` (here a cumulative log return over a horizon). It is judged by **proper scoring rules** (Gneiting and Raftery 2007): in expectation the true
distribution scores best, so a forecaster cannot gain by shading a statement. Lower is better.

* **CRPS** `integral (F(x) - 1{x >= y})^2 dx = E|X - y| - 1/2 E|X - X'|`. Closed forms: normal `sigma [z(2 Phi(z) - 1) + 2 phi(z) - 1/sqrt(pi)]`; Student t (`nu > 1`); Gaussian mixture
  `sum_i w_i A(y - mu_i, s_i^2) - 1/2 sum_ij w_i w_j A(mu_i - mu_j, s_i^2 + s_j^2)`, `A(m, s^2) = m(2 Phi(m/s) - 1) + 2 s phi(m/s)`. Each is checked against independent Simpson quadrature of the definition
  (to 1e-7 for the normal and the mixture). The ensemble form is the *fair* one of Ferro (2014) (reused from `forecast.scoring`): its bias is checked at an ensemble of 8 draws (fair form unbiased, plain form
  too high by more than 0.02). From quantiles: `2 sum_k w_k pinball_k` with mid-point weights on `[0, 1]` — an APPROXIMATION that ignores the tails beyond the outer levels; the SIGN of its error depends on the grid (`crps_grid` study; N(0, 1) forecast of N(0, 1) outcomes, exact CRPS 0.5648: 5 levels -3.0%, 7 levels -1.7%, 9 levels 0.1 to 0.9 +4.7%, 19 levels +1.4%, 39 levels +0.4%, 99 levels +0.01%; an earlier version of this page said it is always lower: that was wrong for the 19-level grid the pipeline uses)
  and so it is never compared with an exact CRPS (the pipeline compares quantile-only models on a common 19-level approximation, and the world study compares them with the oracle computed the same way).
* **Pinball loss**, **interval score** `(u - l) + (2/alpha)(l - y)+ + (2/alpha)(y - u)+`, **log score** (needs a density: quantile forecasts have none and say so), **energy score**
  `E||X - y|| - 1/2 E||X - X'||` (= CRPS in one dimension; checked against a brute-force double loop; proper in every dimension but blind to a wrong correlation), the **variogram score** (Scheuerer and Hamill 2015;
  proper, not strictly proper) as the complement for dependence, and the **threshold-weighted CRPS** `E|v(X) - v(y)| - 1/2 E|v(X) - v(X')|` with `v(x) = min(x, t)` for the lower tail.
* **Propriety is demonstrated, not assumed** (`scoring.propriety_curve`, route `/api/distribution/propriety`): the expected CRPS, log score, 5% pinball and 90% interval score of `N(0, s^2)` forecasts under a
  standard normal truth are minimised at `s = 1` (Monte Carlo, 60000 draws), while the deliberately improper `(s - |y|)^2` is minimised at `sqrt(2/pi) = 0.80`.
* **Calibration**: PIT values `F_t(y_t)` are uniform for a calibrated forecast (U-shaped: too narrow; hump: too wide; sloped: biased). Tests: Kolmogorov-Smirnov and Cramer-von Mises of uniformity, the Berkowitz
  (2001) likelihood ratio on `Phi^{-1}(PIT)` (exact Gaussian AR(1) against mean 0, variance 1, no autocorrelation, chi-square 3), Kupiec (unconditional coverage), Christoffersen (independence, and with Kupiec the
  conditional coverage, chi-square 2), the dynamic quantile test of Engle and Manganelli (2004), and the Mincer-Zarnowitz regression `y = a + b f` with a Newey-West covariance and the Wald test of `(a, b) = (0, 1)`.
  Their *sizes* are checked by simulation through Wilson intervals (KS, Berkowitz, Kupiec, Christoffersen, conditional coverage, DQ at a nominal 5% are not contradicted). **Assumption:** independent forecasts;
  overlapping horizons are thinned by `stride`. Finding (pinned in a test): with 5-step overlapping targets the naive Mincer-Zarnowitz Wald test rejects a TRUE hypothesis 49% of the time at a nominal 5% (1000 replications, n = 800; 48% at n = 2500; the 200-replication check in the tests sees 45-56%, an independent
  verification 51.6%); a Newey-West lag of `2(h - 1)` = 8 brings it to 9% and lag `h - 1` = 4 leaves 13.7%: HAC removes most of the distortion, not all of it (an earlier version of this page said 58% and 11%: those were different sample sizes and 200-300 replications).

## 2. One interface and simulated worlds with a known truth

Every model returns a `Predictive` (`Normal`, `StudentT`, `MixtureNormal`, `Samples`, `QuantileSet`) with `quantile`, `cdf`/`pit`, `crps`, `logpdf` (where defined), `interval`, `sample`. The worlds
(`sim.py`) give features `X`, outcomes `y` and the **oracle** conditional distribution: `hetero` (normal, mean and scale move), `student` (heavy tails), `bimodal` (two modes; the mean sits in the gap), `regime`
(mixture weights move) and `noise` (the null: the features carry nothing). `ar_garch_returns` and `joint.gjr_series` give return series with a known conditional law.

## 3. Quantile models (S10.0.01, S10.0.02)

`LinearQuantileRegression`: for each level the pinball loss is minimised exactly by linear programming (Koenker and Bassett 1978; HiGHS); never worse than statsmodels' IRLS in pinball loss, with coefficients within
0.05, and for no regressors it reproduces the sample quantile's loss. Crossing quantiles are repaired by monotone rearrangement (sorting; Chernozhukov, Fernandez-Val and Galichon 2010) and the share that crossed is
reported. `QuantileBoosting`: one boosted pinball model per level (scikit-learn histogram boosting or LightGBM). Neither has a density or a mean: their CRPS is the level-grid approximation.

## 4. Density models (S10.0.03, S10.0.06, S10.0.09)

* **Distributional boosting** (`DistributionalBoosting`, normal or Student t with fixed `nu`): own natural-gradient boosting of `(mu, log sigma)` with regression trees, early stopping on the last 20% of the training
  rows. **NGBoost (Duan et al. 2020) is not installed and was not used**; the analytic gradients and natural gradients (`g / I`) are checked against finite differences to 1e-7 and against the Fisher information.
* **Bayesian linear regression** (`BayesianLinear`): conjugate normal-inverse-gamma; posterior predictive is the Student t with `2 a_n` degrees of freedom. Checked against Monte Carlo from the posterior (400000
  draws), against OLS under a vague prior, by **simulation-based calibration** (Talts et al. 2018: ranks of the true parameters uniform, p > 0.001 for every parameter, 400 replications, and the check has power:
  it rejects a posterior fitted with a prior 15 times too tight), by the exact nominal coverage of the posterior predictive interval over the prior predictive (Wilson interval contains 0.8), and by posterior
  predictive checks that flag a planted heteroskedasticity or heavy tail and pass the correct model. The aleatoric / epistemic split is `E[sigma^2]` and `E[sigma^2] x' V_n x` (sums to the predictive variance exactly).
* **Conditional kernel density** (`ConditionalKDE`): Nadaraya-Watson weights over the 60 nearest standardised neighbours, Gaussian kernel in `y`, bandwidths chosen by the log score on the last 25% of the
  training rows. A `MixtureNormal` with a closed-form CRPS; integrates to one (quadrature). Curse of dimensionality: the effective number of neighbours is reported.

## 5. Neural models (S10.0.04, S10.0.05)

`MixtureDensityNetwork` (Bishop 1994) and `ProbabilisticNN` (normal or Student t head, `nu` learned; optional dropout), small, seeded, one thread, early stopping on the last 20% of rows. The mixture loss equals the numpy log
score of the same mixture and its gradient matches finite differences. Recovery tests against known mixtures: in `bimodal` the sorted component means are within 0.15 of the truth and the weights and scales within
0.12; in `regime` the CRPS is within 5% of the oracle; a one-component network cannot fit two modes (log score worse by more than 0.3).

## 6. Joint return-volatility and multivariate forecasts (S10.0.07, S10.0.08)

`joint`: the joint law of the next `h` days' return `R` and realised volatility `V = sqrt(mean r^2)` on the plane `(R, log V)` from one GJR-GARCH(1,1)-t mechanism (`econometrics.garch.fit_garch`, state advanced
with `GARCHResult.simulate(returns=...)`): the leverage dependence is a consequence of the model, not a fitted copula. `walk_forward` scores it by the energy score on the standardised plane against the unconditional
block law and against the SAME margins with the dependence destroyed. `multivariate`: Gaussian and multivariate Student t (EM, Liu and Rubin 1995, `nu` by profile likelihood) with sample / Ledoit-Wolf / EWMA
covariance, scored by log score, energy score, variogram score and the Mahalanobis PIT (`chi2(d)` for the Gaussian, `F(d, nu)` for the t). The forecast scales the one-day mean and covariance by `h` and has no
multivariate volatility dynamics beyond the window or decay.

## 7. Conformal prediction and interval calibration (S10.0.10, S10.0.11, S10.0.12)

Existing code (`ml.calibration.rolling_split_conformal`, `adaptive_conformal`, `forecast.scoring.conformal_stretch`, `interval_miss`, `ml.contracts.validate_quantiles`) was **checked unchanged**
(`tests/test_distributional_existing.py`, 10 tests): the ACI bound holds on iid, alternating, growing-scale and shifted sequences; rolling split conformal has the nominal coverage on exchangeable data and under-covers
after a variance shift; the delay rule reads only outcomes older than the delay. New (`conformal.py`): split conformal with abs, scaled and CQR (Romano et al. 2019) scores; `online_conformal` with split,
weighted (Barber et al. 2023: weights `rho^age`, the test point's weight at infinity) and adaptive (Gibbs and Candes 2021) methods; `PITRecalibrator` (the idea of Kuleshov et al. 2018) and `calibrate_intervals`.

* Split conformal on exchangeable data has coverage exactly `ceil((n + 1)(1 - alpha)) / (n + 1)` (0.9 at `n = 99`): 6000 trials, Wilson interval contains 0.9.
* ACI: `|mean(err) - alpha| <= (max(alpha_1, 1 - alpha_1) + gamma) / (gamma T)` for ANY sequence (the interval is the whole line when `alpha_t <= 0` and empty when `alpha_t >= 1`): checked on six sequences
  including all-huge and alternating ones, at three step sizes. **This is a long-run average**: see section 12 for the misses right after a shift. Proposition 4.1 and the empty-set / whole-line convention were verified in the arXiv text. With a delay `d > 1` (multi-step forecasts) the level is updated only with errors whose outcomes are known (row `t - d`, a point-in-time rule) and the bound becomes `((max(a1, 1-a1) + (d+1) gamma)/gamma + d)/T` (own derivation, checked on adversarial sequences, not from the paper). The platform's existing `ml.calibration.adaptive_conformal` was corrected the same way (it used the previous row's error at any delay, and a point interval instead of the empty set when `alpha_t >= 1`, which falsified its stated bound for a perfect forecast).
* Time-series conformal has **no** guarantee (split, weighted); the payload says so.

## 8. Ensembles (S10.0.13) and uncertainty (S10.0.14)

`linear_pool` (exact `MixtureNormal` when the members are normal or mixtures), `quantile_average` (Vincentization), `BetaLinearPool` (Ranjan and Gneiting 2010), `optimise_weights`. The documented pathology is
demonstrated in a simulation with known truth (`pooling_experiment`): `Z1, Z2 ~ N(0,1)`, `y = Z1 + Z2 + e`; member k sees only `Z_k` and says `N(Z_k, 2)` (each exactly calibrated); the ideal forecaster is
`N(Z1 + Z2, 1)`.
Uncertainty: `decompose_uncertainty` is the law of total variance over an ensemble (aleatoric = mean of member variances, epistemic = variance of member means), `bootstrap_ensemble`, `mc_dropout_decompose`.

## 9. Tail-aware prediction (S10.0.15)

`ConditionalEVT` (McNeil and Frey 2000): a generalised Pareto distribution fitted (existing `probability.evt.fit_gpd`) to the exceedances of the standardised residuals of PAST forecasts in each tail, quantile
`mu + sigma z_p`; expected shortfall from the fitted GPD. `tail_backtest`: Kupiec at 5%, 1%, 0.5% and a one-sided screening test of the shortfall residuals. Levels below `1/n` are extrapolations.

## 10. Distributional portfolio optimisation (S10.0.16) and feeding distributions to the decision engine (S10.0.18)

`scenarios_from_forecasts` draws joint scenarios from the marginal predictive distributions through a Gaussian copula (no tail dependence: checked to be below that of a t copula). Decision rules on scenarios:
`cvar_book` (**`ml.portfolio_alloc._cvar_lp` itself**, tested against a brute-force search and a direct call), `utility_book` (CRRA / exponential expected utility, SLSQP; matches a brute-force grid) and
`mean_variance_book` (the point rule, `portfolio_alloc._solve`; refuses a weight floor, which that solver silently ignores). `compare_point_and_distribution` is the simulated-truth study evaluating books on
100000 draws of the TRUE law. Epistemic uncertainty enters the decision through the pooled margin (a pool of members that disagree about the mean gets a smaller weight than one that hides the disagreement).
**S10.0.18 (round 3):** the experiment pipeline's `forecast_kind = "distribution"` now consumes the distribution (`ml.alloc_distribution`, `ml.portfolio_alloc.run(distribution=...)`, documented in `docs/portfolio_allocation.md`): a `DistributionPanel` of joint scenarios per decision date (validated for horizon, asset order, units, availability timestamp and model version) or, without a density, the model's own resolved forecast errors around its point forecast (labelled as such). The `cvar` allocator optimises mean-CVaR over them, the covariance allocators use the predictive covariance. Not independently verified; simulated scenarios only, no empirical claim.

## 11. Pipeline, point-in-time audit and sequential evidence

`pipeline.walk_forward`: at origin `t` features use returns up to `t`; a model fitted at origin `t0` uses only rows whose label ended by `t0` (a test records the training sizes) and is refitted every
`refit_every` origins; origins are `stride >= horizon` days apart. `pipeline.audit` moves the cut to an origin, rewrites every later return with noise ten times as large and requires every forecast issued up to the
cut to be **bit-identical** (largest difference 0 in the tests); a feature that reads tomorrow's return is caught (negative control). Skill versus the baseline (a normal whose log scale is linear in the log 21-day
volatility, fitted by maximum likelihood) is measured on the exact CRPS when both forecasts have one and on a common 19-level approximation otherwise. `evidence.compare_scores` wraps the anytime-valid comparison
of `validation.sequential` on score differences clipped to a bound declared before the first forecast, and states the clipping.

## 12. Numerical findings (every number is produced by `scripts/run_distributional_studies.py`; seeds fixed there)

**Models against the known truth** (2000 training and 2000 test rows, seed 0; excess CRPS over the oracle, 90% coverage; `quantile` models compare with the oracle's CRPS computed from the same levels):

| world | oracle CRPS | constant normal | linear QR | quantile GBM | cond. KDE | dboost normal / t | MDN | PNN normal / t | Bayes linear |
|---|---|---|---|---|---|---|---|---|---|
| hetero | 0.613 | +17.2% | +1.0% | +1.6% | +3.1% | +2.3% / +2.0% | +0.7% | +0.5% / +0.5% | +7.1% |
| student | 0.562 | +10.8% | +0.3% | +1.2% | +2.9% | +1.7% / +1.1% | +0.8% | +1.0% / +0.4% | +6.2% |
| bimodal | 0.892 | +8.7% | +0.2% | +0.7% | +2.0% | +5.7% / +6.2% | +0.3% | +5.8% / +5.5% | +5.3% |
| regime | 0.545 | +25.8% | +4.7% | +1.1% | +1.3% | +3.9% / +2.9% | +0.3% | +2.9% / +2.2% | +6.3% |
| noise | 0.551 | 0.0% | +0.2% | +0.5% | +1.7% | +0.1% / +0.4% | +0.2% | +0.1% / +0.1% | +0.1% |

Readings: in the two-mode world every unimodal parametric head (boosting, PNN, Bayes, constant) is 5 to 9% above the oracle and its 90% interval over-covers (97 to 100%); only the mixture network, the
kernel density and the quantile models follow the shape. In the NULL world no model beats the unconditional normal (the conditional KDE is 1.7% worse: the price of fitting neighbours' noise). The PIT KS
test rejects the unimodal heads in `bimodal` and `regime` and passes the right-family heads in `hetero` and `student` (`dboost_normal` fails it in `student`, `dboost_t` passes).

**Pooling** (n = 8000, seed 1; members each calibrated, PIT variance 0.082 against the uniform 0.0833): the linear pool has PIT variance 0.061 (KS p 1e-18), 90% coverage 96.3% (over-dispersed); the quantile
average 0.069 and 94.6%; the beta-transformed pool 0.081 and 90.6% (fitted a = 1.49, b = 1.51); CRPS: members 0.789, linear pool 0.700, quantile average 0.686, beta pool 0.686, ideal 0.554. Pooling improves the CRPS
while hurting calibration.

**Uncertainty** (6 members; true noise variance inside the data 0.0913; epistemic is the UNBIASED variance of the member means, ddof = 1, `epistemic_unbiased`; the population version that sums to the pool variance is 5/6 of it, e.g. 0.0022 and 0.0271 for the first case, both in the report): neural ensemble, n = 400: aleatoric 0.100, epistemic 0.0027 inside and 0.0325 outside the training range; n = 3000: aleatoric 0.0918, epistemic
0.0007 inside and 0.0097 outside. A bootstrap ensemble of TREES (own boosting) shows epistemic 0.0081 inside and 0.0050 outside at n = 400 (0.0017 and 0.0033 at n = 3000): trees extrapolate flat, so it
**does not flag the extrapolation**, which the neural ensemble does (12 and 13 times larger outside).

**Conformal after a 3x variance shift at day 2000** (alpha = 0.1, window 500). Single path (seed 4): misses in the first 50 days: rolling split 68%, weighted 50%, ACI (gamma = 0.005) 46%. **That single path does not generalise:** over 30 seeds (`conformal_shift_seeds`;
seeds 1000-1029) the mean first-50-day miss rates are split 58% (sd 7.6%), weighted 41% (sd 4.7%), ACI 42% (sd 5.2%), i.e. ACI is no better than the decay-weighted method, and both beat plain rolling split by about 17 points; over
the first 200 days: 42%, 21%, 17%. Last 1000 days of the single path: 10.8%, 9.7%, 10.2%. ACI's whole-sample miss rate equals 0.100 (gap 0.0 against a bound of 0.046). The guarantee is the average, not the stretch after the shift.

**Tails** (unit-variance t with 4 degrees of freedom, 30 seeds; mean and RMSE of `log(estimate / truth)` at the 0.5% and 0.1% quantiles): n = 1000: EVT -0.011 / 0.157, Gaussian -0.344 / 0.376, empirical -0.065 / 0.166;
n = 2500: EVT 0.007 / 0.112, Gaussian -0.346 / 0.372, empirical -0.009 / 0.133; n = 8000: EVT 0.006 / 0.052, Gaussian -0.360 / 0.384, empirical 0.002 / 0.075. The Gaussian understates the extreme quantile by
about 30%; EVT is better than the empirical quantile by 5 to 30% in RMSE, and at n = 1000 only marginally.

**Decisions from distributions** (certainty equivalent of a CRRA-5 investor, evaluated on 100000 draws of the TRUE law, 12 replications; utility book minus point (mean-variance) book): Gaussian world:
-4.5e-6 (se 3.1e-6) at n = 1000 and -4.3e-7 (se 7.7e-7) at 6000: no difference. Mild crash asset (2% x -20%, mean and variance matched): 3.6e-5 (se 5.9e-5) and 8.9e-6 (se 1.1e-5): not detectable.
Severe crash asset (1% x -45%): 6.1e-4 (se 3.8e-4, better in 50% of replications) at n = 1000, 5.6e-4 (se 1.4e-4, better in all 12) at n = 6000; the utility book holds 0.34 of the crash asset against
0.49 for the point book (oracle 0.32) and its worst 0.1% outcome is -18.3% against -25.7%. The distribution matters only for a severe tail AND enough data to estimate it.

**One-step walk-forward in a simulated GARCH-t world** (3200 days, 1199 origins every 2 days, oracle known; CRPS / log score): constant normal 0.4945 / 1.335; volatility-scaled normal 0.4897 / 1.314;
dboost t 0.4871 / 1.269; linear QR 0.4744 on the 19-level approximation (compared with the baseline's on the same approximation: skill +0.7%, DM p 0.005); Bayesian linear 0.4939; PNN normal 0.4913;
oracle 0.4843 / 1.258. The room above the baseline is 1.1% in CRPS in this world and only the t booster and the quantile regression take part of it.

**Historical walk-forward on the platform's bundled daily ETF prices** (HISTORICAL, last 5000 days to 2026-09-21, first forecast after 1000 training days, refit every 40 origins, no tuning on the outcome; skill is the
CRPS gain over the volatility-scaled normal, Diebold-Mariano p unadjusted; `bayes_linear`, whose constant noise is too wide, is 10 to 19% worse everywhere):

| series, horizon | origins | linear QR | dboost normal | dboost t | PNN t | historical quantiles |
|---|---|---|---|---|---|---|
| SPY, 5 days | 798 | +2.6% (p 1e-4) | -0.2% | +0.7% (p 0.40) | +1.6% (p 0.015) | -2.5% |
| TLT, 5 days | 798 | -0.3% | -0.2% | -0.1% | -0.3% | -1.2% |
| GLD, 5 days | 798 | -0.5% | -1.7% (p 0.007) | -0.2% | -2.1% (p 0.013) | -0.7% |
| SPY, 21 days | 189 | +1.9% (p 0.20) | -5.4% (p 4e-4) | -2.9% | +1.4% (p 0.25) | -1.9% |

This is a **mostly negative result**: of 28 model-series pairs against the baseline, two (SPY 5-day linear QR and PNN-t) are positive at an unadjusted 5%; with 28 tests that is about what chance gives, the
SPY series is one sample, and no multiple-testing correction, cost or prospective check is applied. Simply scaling by volatility is worth 1 to 6.5% in CRPS over an unconditional normal on every series (the real
gain is the volatility, as in the simulation); the flexible distributional models add at most a few per cent on one series. No claim of an edge is made.

## 13. Limitations (not hidden)

* Everything is implemented and **not independently verified**; the simulations are synthetic; the ETF results are one historical sample, not prospective evidence.
* NGBoost is not installed (own implementation). Neural results move with the seed. The quantile-only models have no density and an approximate CRPS.
* The Gaussian copula has no tail dependence; the multivariate forecasts have no volatility dynamics; the joint model is a single GJR-GARCH mechanism.
* Conformal guarantees: exchangeability for split; long-run average for ACI; none for weighted / rolling.
* The net-of-cost evaluation of distribution-driven books (section 15) is one historical path of ten ETFs, long-only with a cap, with no tail dependence in the CVaR book and no turnover penalty in the optimiser; it is not prospective evidence.
* S10.0.18 is not wired into the experiment allocation pipeline. Distributional forecasts are not used by the ML experiment runner. The protected test and forward segments and the NVDA/MU holdout are never read.
* References: see `RESEARCH_REGISTRY.md` (DF1-DF22): 20 records verified by web search on 2026-12-05/06, the rest marked NOT verified.

## 14. Findings of the independent verification and what was done about them

The verifier (`tests/test_verify_distributional_*.py`, `VERIFICATION_REPORT.md`) marked 13 of the 17 rows Verified and 4 Failed (S10.0.06, S10.0.09, S10.0.10, S10.0.17). Each defect below was reproduced by a failing strict-xfail test, fixed in the source (no test was weakened; each xfail marker was removed only when its test passes), and covered by a regression test in `tests/test_distributional_fixes.py`. The four rows are back to "Implemented — unverified" and await a second independent verification; the rows whose code changed (S10.0.04, .11, .12, .13, .14) are set back the same way.

| Defect | Fix |
|---|---|
| Mixture CDF / PIT outside [0, 1] (rounding of a sum of 60 normal CDFs), and the conditional-KDE walk-forward aborting on the resulting PIT | `pit_mixture_normal` and the pooled CDF are clipped to [0, 1]; the walk-forward scores a series whose later returns are ten times noisier |
| ACI with a delay `d > 1` updated its level with an outcome that had not happened yet (not point in time), in `distributional.conformal.online_conformal` and in the platform's `ml.calibration.adaptive_conformal` | the level is updated with the error of row `t - d`; `d = 1` reproduces the old recursion bit for bit whenever `alpha_t` stays inside (0, 1), missing forecasts included (tested against a reimplementation of the old code); it differs only on rows with `alpha_t >= 1`, where the old code used a point interval and the new one the empty set. A first version of the fix applied the update of row `t - d` only at row `t`, so a skipped row (non-finite forecast) lost it for good and the stated bound failed (every 5th forecast missing: average miscoverage 0.05 against a bound of 0.038); found by the second verification, now every not-yet-applied error is applied at the next processed row; the bound for `d > 1` is `((max(a1, 1 - a1) + (d + 1) gamma) / gamma + d) / T` (own derivation, checked on adversarial sequences, not from the paper); `d = 0` (own outcome in the calibration window, not point in time) keeps its old one-row lag |
| `adaptive_conformal` returned a point interval when `alpha_t >= 1`, contradicting its documented empty set and falsifying the stated bound for a perfect forecast | Proposition 4.1 of Gibbs and Candes was read in the arXiv text: `alpha_t < 0` gives the whole line with no error, `alpha_t > 1` the empty set with an error. Now the whole line / empty set, counted in `n_whole_line` / `n_empty` |
| Bayes tab defaults violated the tab's own cap on `n` (HTTP 400 on the default request) | the cap is 10 to 1000 with the cost estimate matching it; the default request runs |
| `_names` raised a TypeError (HTTP 500) on a nested list | type-checked first: HTTP 400 |
| `decompose_uncertainty`: `epistemic` used `ddof = 1` while `total = aleatoric + epistemic` is claimed to be the variance of the pool | `epistemic` is the population variance of the member means (so `total` is exactly the pool variance, tested against the pool), and `epistemic_unbiased` (ddof 1, a factor `M / (M - 1)` larger) and `total_unbiased` are reported separately |
| `crps_quantiles` documentation said the level-grid CRPS is lower than the exact one | the sign depends on the grid (N(0, 1): 5 levels -3.0%, 9 levels +4.7%, 19 levels +1.4%, 99 levels +0.01%, `crps_grid` study); docstring and section 1 corrected. The verifier's xfail for the old claim stays, correctly, because it tests the claim that was wrong |
| The point-in-time audit missed a label ending one day late unless the cut sat on a refit block start | the audit rewrites the future after two cuts: the requested one and the first origin of its refit block; it returns `cuts_checked` and `cut_effective`, and the verifier's test that pinned the blind spot now asserts that all five mid-block cuts are caught |
| `source = "simulated"` silently ignored supplied `y`, `mu`, `sigma`, `returns`, `mid`, and `source = "user"` or `"simulated"` ignored `ticker(s)` and `rows` | refused with a message naming the source (HTTP 400) |

Documentation corrections: the shift study of section 12 is now reported over 30 seeds (the single path of seed 4 was not representative); the naive Mincer-Zarnowitz size at overlapping 5-step horizons is 49% (1000 replications, n = 800) against the verifier's 51.6% at its own settings, and the earlier "58%" mixed two sample sizes. All new numbers are produced by `scripts/run_distributional_studies.py` (`conformal_shift_seeds`, `mz_size`). Four references (Christoffersen 1998, Mincer and Zarnowitz 1969, Bishop 1994, Gal and Ghahramani 2016) were verified by web search and upgraded in `RESEARCH_REGISTRY.md`.

## 15. Net-of-cost portfolio evaluation of distributional forecasts (S10.0.17, part b)

`src/distributional/netportfolio.py`, API `POST /api/distribution/portfolio` with `kind = "net"` (a job above 6 s, refused above 240 s before computing), UI: the Portfolio decisions tab, "Net-of-cost walk-forward books on platform prices". Numbers below are `python scripts/run_distributional_studies.py --only net_portfolio` (seed 0, about 7 minutes) -> `reports/distributional_studies.json`, key `net_portfolio`. **HISTORICAL, one path, not prospective, not a claim of alpha.**

**Design (point in time).** Ten bundled ETFs (SPY, QQQ, IWM, EFA, EEM, TLT, IEF, LQD, GLD, VNQ; common calendar from 2006-01-03). Every 21 trading days each asset gets a walk-forward predictive distribution of its next-21-day log return (`pipeline.walk_forward`: fitted only on rows whose label had ended by the refit origin, refitted every 8 decisions, first training window 1000 days) from four models: the unconditional normal, the volatility-scaled normal, the Bayesian linear model (Student t) and distributional boosting (normal). Three rules turn the ten margins and the trailing 252-day correlation (information up to the decision day) into long-only, fully invested books with no weight above 35%: mean-variance on the forecast moments (the point-forecast rule), CVaR on 2000 Gaussian-copula scenarios of the whole margins (`ml.portfolio_alloc` linear programme), and inverse forecast volatility. Four books use no forecaster: equal weight (the reference), inverse 63-day volatility, mean-variance on the trailing 252-day sample mean and covariance, and CVaR on the trailing 756 days' overlapping 21-day returns. All 16 books are run through the authoritative `BacktestEngine` (decisions held from the next close, drift between decisions, 5 bps per unit of traded notional); 199 decisions, 4188 evaluated days (2010-01-27 to 2026-09-21). The audit `netportfolio.audit` rewrites all returns after a cut with noise ten times larger and requires the weights decided up to the cut to be identical (it passes; a negative control that reads the full-sample correlation fails it, both in `tests/test_distributional_netportfolio.py`).

**Result: mostly negative, with one mixed positive.** Net Sharpe (annualised, 5 bps): equal weight 0.83; best distribution-driven book CVaR on the Bayesian-linear forecasts 1.05 (net return 7.3%, volatility 6.9%, turnover 2.7 a year); best book with no forecaster CVaR on historical simulation 0.94. Ten of the twelve distribution-driven books have a higher net Sharpe than equal weight on this path, but **no difference to equal weight is significant** (36 paired block-bootstrap tests of Sharpe differences, Holm-adjusted: the smallest adjusted p against equal weight is 1.0; the e-BH procedure, HAC with Benjamini-Hochberg and White's Reality Check (p = 0.56) over the 15 candidates reject nothing; the deflated Sharpe probability of the best candidate is 0.16). The mean-variance books built from the noisier conditional models pay for turnover: mean-variance on the Bayesian-linear forecasts has net Sharpe 0.65 at 5 bps and 0.44 at 25 bps (turnover 11.6 a year), mean-variance on the sample moments 0.72.

**What the distribution adds, isolated** (paired Sharpe differences, Holm-adjusted over the family of 36): CVaR book minus mean-variance book of the same forecasts: -0.11 (unconditional normal), -0.09 (volatility-scaled), **+0.39 (Bayesian linear; raw p 0.003, Holm p 0.105)**, +0.11 (boosting); the CVaR book on the Bayesian-linear forecasts minus the CVaR book on the unconditional normal: **+0.17, 90% interval [0.09, 0.25], raw p 0.001, Holm p 0.036**, the only one of the 36 tests that survives the adjustment; the same Bayesian-linear forecasts under the mean-variance rule are **-0.33** worse than the unconditional normal (raw p 0.006, Holm p 0.20), and under the inverse-volatility rule -0.02. So the one surviving contrast is specific to one model and one rule, goes the other way under another rule, and is one of 36; it is a reason to look at it prospectively, not evidence of an edge. Against the books with no forecaster the conditional distributions are mixed: mean-variance on the volatility-scaled forecasts is +0.27 above mean-variance on sample moments (raw p 0.11, not significant), the CVaR books on the volatility-scaled and boosting forecasts are 0.04 and 0.11 below the historical-simulation CVaR book.

**Confounds, stated.** (1) The unconditional-normal mean is an expanding-window mean, so "mean-variance on the unconditional normal" differs from "mean-variance on sample moments" mainly by the estimation window of the mean, and the first beats the second by 0.27: part of what looks like the value of a forecast distribution is the value of a longer window. (2) The e-process and HAC tests are of the mean excess RETURN over equal weight and therefore penalise a book that takes less risk; the Sharpe-difference tests are the risk-adjusted comparison, and the paired bootstrap (`validation.robustness.paired_sharpe_test`) is the stationary bootstrap without the studentisation of Ledoit and Wolf (2008), so it approximates their method (DF22). (3) Risk aversion 5, the 35% cap, the 21-day horizon, 5 bps and the model list were fixed before the run and not tuned, but they are one configuration chosen by the author, who had seen the earlier ETF walk-forward of section 12, and apart from small development probes on six assets (not reported) no other configuration was run; the number of candidates (15 against equal weight, 36 tests) is reported and entered the multiple-testing procedures. (4) The Gaussian copula has no tail dependence, the optimiser has no turnover penalty, and costs are linear.
