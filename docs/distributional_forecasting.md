# Distributional alpha forecasting (MASTER_SPEC section 10)

Code: `src/distributional/` (backend: `scoring`, `predictive`, `sim`, `quantile`, `density`, `neural`, `joint`, `multivariate`, `conformal`, `ensemble`, `tail`, `portfolio`, `evidence`, `pipeline`, `report`),
`src/webapp/distributional_api.py` (14 routes under `/api/distribution/`), `src/webapp/static/distributional.js` (the card on the **Forecast** page, mounted by a three-line hook in `forecast.js`), tests
`tests/test_distributional_*.py` and `tests/test_webapp_distributional_browser.py`, and `scripts/run_distributional_studies.py` -> `reports/distributional_studies.json`, which produces every number quoted below
(seeds are fixed in the script).

**Status of everything below: implemented, not independently verified.** Simulated results are SYNTHETIC: they show a method behaving when its assumptions hold or fail, with the true distribution known.
Historical results (section 12) are walk-forward forecasts of the platform's bundled daily ETF prices and are *prediction*, not causation, and no claim of alpha. A good score is not an edge.

## 1. What a distributional forecast is, and how it is judged

A forecast is a distribution `F_t` for the outcome `y_t` (here a cumulative log return over a horizon). It is judged by **proper scoring rules** (Gneiting and Raftery 2007): in expectation the true
distribution scores best, so a forecaster cannot gain by shading a statement. Lower is better.

* **CRPS** `integral (F(x) - 1{x >= y})^2 dx = E|X - y| - 1/2 E|X - X'|`. Closed forms: normal `sigma [z(2 Phi(z) - 1) + 2 phi(z) - 1/sqrt(pi)]`; Student t (`nu > 1`); Gaussian mixture
  `sum_i w_i A(y - mu_i, s_i^2) - 1/2 sum_ij w_i w_j A(mu_i - mu_j, s_i^2 + s_j^2)`, `A(m, s^2) = m(2 Phi(m/s) - 1) + 2 s phi(m/s)`. Each is checked against independent Simpson quadrature of the definition
  (to 1e-7 for the normal and the mixture). The ensemble form is the *fair* one of Ferro (2014) (reused from `forecast.scoring`): its bias is checked at an ensemble of 8 draws (fair form unbiased, plain form
  too high by more than 0.02). From quantiles: `2 sum_k w_k pinball_k` with mid-point weights on `[0, 1]` — an APPROXIMATION that ignores the tails beyond the outer levels; it is **lower** than the exact CRPS
  and so is never compared with an exact CRPS (the pipeline compares quantile-only models on a common 19-level approximation, and the world study compares them with the oracle computed the same way).
* **Pinball loss**, **interval score** `(u - l) + (2/alpha)(l - y)+ + (2/alpha)(y - u)+`, **log score** (needs a density: quantile forecasts have none and say so), **energy score**
  `E||X - y|| - 1/2 E||X - X'||` (= CRPS in one dimension; checked against a brute-force double loop; proper in every dimension but blind to a wrong correlation), the **variogram score** (Scheuerer and Hamill 2015;
  proper, not strictly proper) as the complement for dependence, and the **threshold-weighted CRPS** `E|v(X) - v(y)| - 1/2 E|v(X) - v(X')|` with `v(x) = min(x, t)` for the lower tail.
* **Propriety is demonstrated, not assumed** (`scoring.propriety_curve`, route `/api/distribution/propriety`): the expected CRPS, log score, 5% pinball and 90% interval score of `N(0, s^2)` forecasts under a
  standard normal truth are minimised at `s = 1` (Monte Carlo, 60000 draws), while the deliberately improper `(s - |y|)^2` is minimised at `sqrt(2/pi) = 0.80`.
* **Calibration**: PIT values `F_t(y_t)` are uniform for a calibrated forecast (U-shaped: too narrow; hump: too wide; sloped: biased). Tests: Kolmogorov-Smirnov and Cramer-von Mises of uniformity, the Berkowitz
  (2001) likelihood ratio on `Phi^{-1}(PIT)` (exact Gaussian AR(1) against mean 0, variance 1, no autocorrelation, chi-square 3), Kupiec (unconditional coverage), Christoffersen (independence, and with Kupiec the
  conditional coverage, chi-square 2), the dynamic quantile test of Engle and Manganelli (2004), and the Mincer-Zarnowitz regression `y = a + b f` with a Newey-West covariance and the Wald test of `(a, b) = (0, 1)`.
  Their *sizes* are checked by simulation through Wilson intervals (KS, Berkowitz, Kupiec, Christoffersen, conditional coverage, DQ at a nominal 5% are not contradicted). **Assumption:** independent forecasts;
  overlapping horizons are thinned by `stride`. Finding (pinned in a test): with 5-step overlapping targets the naive Mincer-Zarnowitz Wald test rejects a TRUE hypothesis 58% of the time at a nominal 5%;
  a Newey-West lag of `2(h - 1)` brings it to about 9% (lag `h - 1` leaves 11%): HAC removes most of the distortion, not all of it.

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
  including all-huge and alternating ones, at three step sizes. **This is a long-run average**: see section 12 for the misses right after a shift. The proposition number in Gibbs and Candes is not verified.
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
**S10.0.18 is In progress, not done:** the connection to `ml.portfolio_alloc` is at the level of its LP and its limits object (a function and an API route); the experiment pipeline's `forecast_kind = "distribution"`
still reads only the mean and the allocation `run()` is not changed (existing behaviour is untouched by design).

## 11. Pipeline, point-in-time audit and sequential evidence

`pipeline.walk_forward`: at origin `t` features use returns up to `t`; a model fitted at origin `t0` uses only rows whose label ended by `t0` (a test records the training sizes) and is refitted every
`refit_every` origins; origins are `stride >= horizon` days apart. `pipeline.audit` moves the cut to an origin, rewrites every later return with noise ten times as large and requires every forecast issued up to the
cut to be **bit-identical** (largest difference 0 in the tests); a feature that reads tomorrow's return is caught (negative control). Skill versus the baseline (a normal whose log scale is linear in the log 21-day
volatility, fitted by maximum likelihood) is measured on the exact CRPS when both forecasts have one and on a common 19-level approximation otherwise. `evidence.compare_scores` wraps the anytime-valid comparison
of `validation.sequential` on score differences clipped to a bound declared before the first forecast, and states the clipping.

## 13. Limitations (not hidden)

* Everything is implemented and **not independently verified**; the simulations are synthetic; the ETF results are one historical sample, not prospective evidence.
* NGBoost is not installed (own implementation). Neural results move with the seed. The quantile-only models have no density and an approximate CRPS.
* The Gaussian copula has no tail dependence; the multivariate forecasts have no volatility dynamics; the joint model is a single GJR-GARCH mechanism.
* Conformal guarantees: exchangeability for split; long-run average for ACI; none for weighted / rolling.
* S10.0.18 is not wired into the experiment allocation pipeline. Distributional forecasts are not used by the ML experiment runner. The protected test and forward segments and the NVDA/MU holdout are never read.
* References: see `RESEARCH_REGISTRY.md` (DF1-DF22): 16 records verified by web search on 2026-12-05, the rest marked NOT verified.
