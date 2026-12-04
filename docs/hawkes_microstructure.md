# Hawkes processes and market microstructure

Code: `src/microstructure/hawkes.py` (model, exact likelihood and gradient, estimation, stability), `hawkes_sim.py` (event simulation, Cox benchmarks, order-book stream), `hawkes_diag.py` (time-rescaling,
parameter recovery, bootstrap, the spurious cross-excitation study), `hawkes_apps.py` (forecasts, liquidity shocks, cancellation, networks, market making, execution timing, adapters).
API: `src/webapp/microstructure_api.py` (`/api/microstructure/*`). UI: the *Market microstructure* card on the **Execution** page (`static/microstructure.js`, mounted by `renderLab` in `app.js`).
Tests: `tests/test_hawkes.py`, `tests/test_hawkes_apps.py`, `tests/test_microstructure_api.py`, `tests/test_webapp_microstructure_browser.py`. Larger studies: `python scripts/run_microstructure_studies.py` -> `reports/microstructure_hawkes_studies.json`.

## 0. What this is and is not

Everything here runs on **simulated events** (labelled `simulated` in code, payloads and UI) or on events the user posts (`user_file`). **The platform contains no event-level data** (no timestamped trades, quotes or
order-book messages), and daily/intraday OHLCV bars cannot calibrate an event-level model: counts per bar throw away the event times the likelihood uses. Every empirical-calibration item is therefore *Blocked*,
and the data needed is: timestamped trades (exchange time, millisecond or finer) with aggressor side or the quotes just before each trade; limit-order-book messages (add/cancel/execute, side, level, size);
venue/feed, tick size and session calendar; thousands of events per component and regime; and, for a factor-adjusted model, an observable common signal. The estimation code is complete and verified on simulated
events with known parameters; it says nothing about any market. Excitation is a statistical association between event times (prediction), not a causal effect.

## 1. Model

For components `i = 1..D`, with `b_i(t) = mu_i^{z(t)} exp(kappa_i . x(t))` and a normalised kernel `g_ij`:

    lambda_i(t) = b_i(t) + sum_j sum_{s in N_j, s < t} alpha_ij^{z(t)} w_j(m_s) g_ij(t - s)

* **Exponential kernel** `g(t) = beta exp(-beta t)` (shared, per-source or per-pair `beta`). **Power-law kernel** `g(t) = (eta - 1) c^(eta-1) (t + c)^(-eta)`, optionally truncated at `H` (then the branching
  coefficient is `alpha G(H)`); `eta, c` shared by pairs; O(n m) cost (m = events in the window; `H = inf` is O(n^2)); the pair `(eta, c)` is only weakly identified (different pairs give nearly the same kernel), so read
  the kernel plot, the kernel mass over a few lags and `alpha`, not `eta` alone.
* **Marked**: `w_j(m) = (m / m_ref_j)^gamma_j`, `m_ref` the sample mean mark; `gamma = 0` is unmarked. Marks are assumed independent of the past given the type.
* **State-dependent**: an observable piecewise-constant state selects `mu^z` and `alpha^z`. **Common-factor-adjusted / Cox-immigration**: `kappa` loads an observable factor into the baseline. **Cox benchmark**: `alpha = 0`.
* **Branching ratio** = spectral radius of `Phi_ij = alpha_ij E[w_j] G(H)`; stationary iff < 1; mean intensity `(I - Phi)^{-1} mu`; asymptotic count covariance `(I - Phi)^{-1} diag(lambda) (I - Phi)^{-T}`.
  Several states: each state's radius and the occupancy-weighted matrix are reported; a switching system is not guaranteed stable by the radii (a screen, not a proof). Near criticality (> 0.95) the report warns.
* **State and marks in the API/UI.** A scenario can alternate two regimes (`state_period`, `state_alpha_scale`, `state_mu_scale`: regime 1 has the excitation and baseline multiplied) or the user can post a state path with the
  events (`events.state = {edges, values}`, piecewise constant, known in real time); the fit option `use_state` estimates regime-specific `mu` and `alpha` and reports each regime's branching ratio next to the
  occupancy-weighted one. For marked scenarios the reported truth uses the *mean mark weight* `E[w] = exp(gamma (gamma - 1) sigma^2 / 2)` (unit-mean log-normal marks): the true branching ratio is `alpha E[w]`, not `alpha`,
  and the stability guard uses the same quantity (an earlier version ignored it and under-reported the branching ratio and mean intensity).
* **Point-in-time**: `lambda_i(t)` uses events strictly before `t` (ties do not excite each other) and covariates in force *just before* `t` (pieces are left-open, right-closed). Tests rewrite the future.

## 2. Likelihood, estimation, regularisation

`ell = sum_i [ sum_k log lambda_i(t_k) - int lambda_i ]`, with `int_a^b sum_{s<t} w g(t-s) dt = Phi(b) - Phi(a)`, `Phi(x) = sum_{s<=x} w G(x-s)`, valid for every kernel. The exponential recursion is vectorised by blocks
(cumulative sums rescaled by `exp(beta u)` inside blocks of span `300/beta`, carried exactly across blocks): O(n) per pair, no overflow. **Checks** (tests): the vectorised value equals Ozaki's sequential recursion and
a brute-force O(n^2) double sum (marks, states, factors, truncation, conditional windows, tie handling), the two-event closed form, and the Poisson limit; the analytic gradient (mu, alpha, beta, eta, c, kappa, gamma)
equals central finite differences to 1e-6 relative; and the conditional likelihood chains exactly over blocks (`ell[0,T] = ell[0,a] + ell(a,T | past)`).

* **MLE**: L-BFGS-B on `(log mu, alpha >= 0, log kernel parameters, kappa, gamma)` with several starting decay rates; optional spectral-radius constraint (SLSQP re-fit when the unconstrained optimum is above the limit);
  Wald standard errors from the observed information (finite-difference Jacobian of the analytic gradient; boundary `alpha = 0` get none).
* **A binding stability constraint is reported.** The default fit refits under `rho(Phi) <= 0.99` when the unconstrained optimum is above it. That refit used to look like an ordinary stable, near-critical fit. It now
  sets `constraint_binding`, `stationarity_supported = false`, the unconstrained branching ratio and likelihood, the likelihood cost of the constraint and a warning in the payload and on the page: data whose event rate
  trends (a Poisson process with a linear trend gives an unconstrained ratio of about 1.17) are not stationary, and the stable parameters returned are the best *stable* ones, not evidence that the process is stationary.
* **Elastic net** (`fit_penalised`): proximal gradient with backtracking on `-ell/n + l1 sum alpha + l2/2 sum alpha^2`, `mu, alpha >= 0`, decay rates fixed, diagonal unpenalised by default; the stability
  constraint is restored by rescaling `alpha` (the stable set is not convex in `alpha`, so this is a feasibility heuristic, documented). Estimates are biased towards zero by design; `penalty_path` selects the penalty on
  a temporal validation split. At zero penalty the fit reproduces the MLE log-likelihood.

## 3. Simulation

Ogata's modified thinning (exponential and power-law, marks, states, factors, a start from an observed state for forecasting) and, independently, the branching (cluster) representation (immigrants plus Poisson offspring
at kernel lags, state thinning). Their mean rates agree with the theoretical mean intensity and with each other, and the count variance with the theory above (tests). Cox benchmarks: log-Gaussian (exact OU
discretisation, mean-matched) and shot-noise factors, constant on a grid of width `dt`.

## 4. Goodness of fit and recovery

* **Time-rescaling** (Brown et al. 2002): `tau_k = Lambda(t_k) - Lambda(t_{k-1})` should be i.i.d. Exp(1): KS distance, Q-Q points, mean and variance, Ljung-Box on `tau`, per component. The KS p-value is
  conservative because parameters are estimated from the same events; a parametric-bootstrap p-value is available. Measured (200 replications, univariate, T = 300, seed 9000): with the true model fitted
  the KS test rejects at 5% in 0 of 200 (0.0%, Wilson [0.0%, 1.9%]) -- conservative -- and
  Ljung-Box in 7; with a homogeneous-Poisson model fitted to the clustered data KS rejects 100.0% but **Ljung-Box only 17.5%**: the independence test has low power on rescaled
  times (an independent verifier found 8-44% depending on the design), so a Ljung-Box pass is weak evidence.
* **Recovery** (`parameter_recovery`): bias, sd, RMSE against sample size and the coverage (Wilson interval) of Wald intervals; `parametric_bootstrap` gives percentile intervals for the branching ratio.

## 5. The spurious cross-excitation investigation

Design: `D` components that are Cox processes driven by ONE common log-Gaussian OU factor, **no excitation of any kind**. Fitted by (a) a plain multivariate Hawkes model, (b) the factor-adjusted model with the true
factor treated as observed (oracle), (c) the same with a *causal* proxy (trailing count rate of an extra stream that responds to the same factor), (d) a Cox model. A homogeneous-Poisson control and a variant with a
genuine 0 -> 1 edge are included. Test: likelihood ratio of "no cross-excitation" against `chi2(D(D-1))`, rejection rate with Wilson intervals. The null lies on the boundary of the parameter space, which suggests the chi-square
reference is conservative, but the **measured size is nominal**: under homogeneous-Poisson data (300 replications, D = 2, T = 300) it rejected 16 times at 5% (5.3%, Wilson [3.3%, 8.5%]) and 34 at 10% (11.3%);
an independent verifier measured 37 of 700 (5.3%) at 5% and 9.4% at 10%. The test is therefore not described as conservative.

Measured results (seeded, synthetic): section 8 and the tests, which assert: plain off-diagonal branching above 0.1 and rejection in at least 75% of
replications; oracle-adjusted below half of the plain value and below 0.08 with rejection in at most 25%; the proxy-adjusted fit removes only part of it (the proxy lags the factor and carries Poisson noise); the Cox
benchmark has lower BIC than the factor-adjusted Hawkes model when there is no true excitation; with a true edge the adjusted model still finds it and its direction. **Limits**: a latent factor with no observable or
proxy is not identified from second-order information (Jung and Lee 2026): the adjustment needs an observable factor, and a poor proxy leaves a residual spurious edge. The paper's own Whittle estimator and
third-order identification are not implemented.

## 6. Applications (synthetic unless events are supplied)

* **Forecasting** (`forecast_intensity`, `forecast_evaluation`, `predictive_scores`): the conditional mean intensity solves a linear ODE in the decayed sums, computed with a matrix exponential from the observed
  state (equals Monte Carlo from the same state, tests); baselines and states are held at their value at the origin. Models are fitted before the split only and scored by the **log predictive likelihood** of the later
  events given their past (exact, proper), against homogeneous Poisson, the factor-driven Cox benchmark and the (adjusted) Hawkes model, with block-based standard errors. Order-arrival and trade-intensity forecasting
  are these functions applied to the limit-order and market-order components. Honest results: on clustered synthetic flow the Hawkes model gains clearly in log predictive likelihood, while count forecasts over a
  horizon much longer than the memory are no better than Poisson counts.
* **Liquidity shocks** (`burst_probability`, `liquidity_shock_evaluation`): Monte Carlo probability from the fitted model started at the observed state that the number of events in the next window reaches a training
  quantile; scored by Brier score and reliability against the training base rate and the Poisson probability. With few origins the standard error is large (reported); no skill is claimed.
* **Order cancellation** (`cancellation_study`): six order-book event types with marked market orders and a cancellation baseline `mu q(t)^kappa` (`kappa = 1`: proportional to the queue). Queue dependence is detected by likelihood
  ratio in 8 of 8 seeds. Over seeds 0-7 (T = 250, true `kappa` = 1, `theta` = 0.1) the estimate is `kappa_bid` mean 1.18 (sd 0.29, range 0.84 to 1.63) and
  `kappa_ask` mean 1.19 (sd 0.17, range 1.00 to 1.40); single seeds vary by that much, so a single run proves little (an earlier version of this document quoted one unstated seed). A bug found by this study (an event saw the
  queue *after* its own jump) is fixed: covariates are left-continuous, with a regression test.
* **Cross-asset and order-book networks** (`excitation_network`, `cross_asset_study`, `order_book_network_study`): directed graph of `Phi`, in/out strength, Perron shares, density, reciprocity, z-statistics,
  edge precision/recall against the known generating network. A common factor produces false edges in the plain fit; the oracle-adjusted fit removes them. The order-book network (threshold 0.05, T = 250, seeds 0-7) recovers the generating edges with precision mean 0.78 (range 0.25-1.00) and recall mean 0.81
  (range 0.25-1.00): weak edges are missed and spurious ones appear.
* **Market making** (`market_making_study`): Avellaneda-Stoikov quotes (`market_making.as_quotes`) against Hawkes-driven flow whose orders move the mid by `iota`; policies: naive AS, AS with the unconditional flow
  variance, intensity-aware (variance from the fitted current intensity, reservation shifted by the expected impact of the forecast net flow). Parameters of the intensity model are fitted on an independent simulated
  sample. In the Poisson/no-impact limit its fill count matches the existing time-stepped simulator (test). Paired differences with standard errors on common random numbers; the intensity-aware rule
  reduced inventory and wealth variance and *lowered* mean wealth (fewer fills): a risk/return trade in a synthetic world, **not a profit claim**.
* **Execution timing** (`execution_timing_study`): TWAP against `avoid_intensity` (smaller slices when total intensity is forecast high) and `accelerate_adverse` (larger slices before forecast sell pressure), in four
  scenarios that separate *depletion* (impact multiplied when the book is hit faster) from *information* (flow moves the price). The TWAP arm equals `execution.implementation_shortfall` (test). Unequal slices pay a convexity
  penalty (visible in the placebo), so a rule must earn more than that. In the 1000-path study (section 8) **neither rule beat TWAP in any scenario**; relative to each other, avoiding intensity is cheaper where the
  channel is depletion and accelerating is cheaper where it is information, as the mechanisms suggest, but the gaps are small. 'Avoid toxic flow' is not a free lunch.
* **Adapters**: `trades_to_events` (existing tick/Lee-Ready rules, size marks), `lob_frame_to_events` (`simulate_lob`), `intensity_order_flow_table` (causal intensity joined with `ofi`, signed volume, mid change, spread, `kyle_lambda`,
  `vpin`), `intensity_scaled_impact` (scales `engine.costs.ImpactModel`). The zero-intelligence book (constant-rate limit and market orders, book-size-driven cancellation) shows no own-type excitation for limit and market
  orders; its fitted cross terms reflect state dependence, which a stationary Hawkes model without the book state can only express as excitation.

## 7. Limitations

No event-level data on the platform (all calibration Blocked); exponential kernels for forecasts and strategy studies; power-law fits are slow and `eta`/`c` weakly identified; single regime for the power law; marks independent
of the past; the factor must be observable; the elastic-net stability step is heuristic; Wald intervals are asymptotic and invalid at the boundary; the strategy studies are stylised worlds with assumed impact and prove nothing about profit;
the liquidity-shock and count-forecast evaluations use few origins (capped for speed).

## 8. Larger precomputed studies

`python scripts/run_microstructure_studies.py` (seed 2026, 648 s) writes `reports/microstructure_hawkes_studies.json`. All **synthetic**. Numbers as measured:

**Spurious cross-excitation** (2 components, T = 600, one common log-Gaussian factor, sd 0.8, loadings 1.0 and 0.7; mean off-diagonal branching coefficient; LR test of "no cross-excitation" at 5%, rejection rate with Wilson 95% interval):

| Data | Fitted model | Off-diagonal branching | Self-excitation | Rejections |
|---|---|---|---|---|
| no excitation at all (20 replications) | plain Hawkes | **0.219** (sd 0.034) | 0.237 | 20/20 [84%, 100%] |
| | factor-adjusted, true factor observed | 0.024 (sd 0.032) | 0.012 | 2/20 = 10% [3%, 30%] |
| | factor-adjusted, causal proxy | 0.161 (sd 0.035) | 0.172 | 20/20 [84%, 100%] |
| | Cox benchmark vs adjusted Hawkes (mean BIC) | 1858.6 vs 1882.2 (Cox preferred) | | |
| | homogeneous-Poisson control, plain fit | 0.043 | | 0/20 [0%, 16%] |
| true edge 0 -> 1 of 0.30 (12 replications; true mean off-diagonal 0.15) | plain | 0.341 | | 12/12 |
| | adjusted, oracle | 0.146 | | 12/12; adjusted Hawkes BIC 1751.8 beats Cox 1777.5 |
| 3 components, no excitation (10) | plain / oracle / proxy | 0.168 / 0.025 / 0.137 | | 10/10, 0/10, 10/10 |

So the plain fit reports a branching ratio of about 0.47 for data that contain no excitation; observing the factor removes essentially all of it; a causal proxy built from another event stream removes only about a quarter.

**Parameter recovery** (univariate, true mu 0.5, alpha 0.4, beta 5; 150 replications per size; an earlier 30-replication table was too small to quote an RMSE at T = 1600):

| T | replications | alpha bias | alpha RMSE | Wald 95% coverage (Wilson) |
|---|---|---|---|---|
| 100 | 150 | -0.007 | 0.084 | 95% [91, 98] |
| 400 | 150 | -0.007 | 0.046 | 95% [90, 97] |
| 1600 | 150 | +0.001 | 0.021 | 96% [92, 98] |

**Market making** (`market_making_study`): Avellaneda-Stoikov quotes (`market_making.as_quotes`) against Hawkes-driven flow whose orders move the mid by `iota`; policies: naive AS, AS with the unconditional flow
  variance, intensity-aware (variance from the fitted current intensity, reservation shifted by the expected impact of the forecast net flow). Parameters of the intensity model are fitted on an independent simulated
  sample. In the Poisson/no-impact limit its fill count matches the existing time-stepped simulator (test). Paired differences with standard errors on common random numbers; the intensity-aware rule
  reduced inventory and wealth variance and *lowered* mean wealth (fewer fills): a risk/return trade in a synthetic world, **not a profit claim**.
* **Execution timing** (`execution_timing_study`): TWAP against `avoid_intensity` (smaller slices when total intensity is forecast high) and `accelerate_adverse` (larger slices before forecast sell pressure), in four
  scenarios that separate *depletion* (impact multiplied when the book is hit faster) from *information* (flow moves the price). The TWAP arm equals `execution.implementation_shortfall` (test). Unequal slices pay a convexity
  penalty (visible in the placebo), so a rule must earn more than that. In the 1000-path study (section 8) **neither rule beat TWAP in any scenario**; relative to each other, avoiding intensity is cheaper where the
  channel is depletion and accelerating is cheaper where it is information, as the mechanisms suggest, but the gaps are small. 'Avoid toxic flow' is not a free lunch.
* **Adapters**: `trades_to_events` (existing tick/Lee-Ready rules, size marks), `lob_frame_to_events` (`simulate_lob`), `intensity_order_flow_table` (causal intensity joined with `ofi`, signed volume, mid change, spread, `kyle_lambda`,
  `vpin`), `intensity_scaled_impact` (scales `engine.costs.ImpactModel`). The zero-intelligence book (constant-rate limit and market orders, book-size-driven cancellation) shows no own-type excitation for limit and market
  orders; its fitted cross terms reflect state dependence, which a stationary Hawkes model without the book state can only express as excitation.

## 7. Limitations

No event-level data on the platform (all calibration Blocked); exponential kernels for forecasts and strategy studies; power-law fits are slow and `eta`/`c` weakly identified; single regime for the power law; marks independent
of the past; the factor must be observable; the elastic-net stability step is heuristic; Wald intervals are asymptotic and invalid at the boundary; the strategy studies are stylised worlds with assumed impact and prove nothing about profit;
the liquidity-shock and count-forecast evaluations use few origins (capped for speed).

## 8. Larger precomputed studies

`python scripts/run_microstructure_studies.py` (seed 2026, 648 s) writes `reports/microstructure_hawkes_studies.json`. All **synthetic**. Numbers as measured:

**Spurious cross-excitation** (2 components, T = 600, one common log-Gaussian factor, sd 0.8, loadings 1.0 and 0.7; mean off-diagonal branching coefficient; LR test of "no cross-excitation" at 5%, rejection rate with Wilson 95% interval):

| Data | Fitted model | Off-diagonal branching | Self-excitation | Rejections |
|---|---|---|---|---|
| no excitation at all (20 replications) | plain Hawkes | **0.219** (sd 0.034) | 0.237 | 20/20 [84%, 100%] |
| | factor-adjusted, true factor observed | 0.024 (sd 0.032) | 0.012 | 2/20 = 10% [3%, 30%] |
| | factor-adjusted, causal proxy | 0.161 (sd 0.035) | 0.172 | 20/20 [84%, 100%] |
| | Cox benchmark vs adjusted Hawkes (mean BIC) | 1858.6 vs 1882.2 (Cox preferred) | | |
| | homogeneous-Poisson control, plain fit | 0.043 | | 0/20 [0%, 16%] |
| true edge 0 -> 1 of 0.30 (12 replications; true mean off-diagonal 0.15) | plain | 0.341 | | 12/12 |
| | adjusted, oracle | 0.146 | | 12/12; adjusted Hawkes BIC 1751.8 beats Cox 1777.5 |
| 3 components, no excitation (10) | plain / oracle / proxy | 0.168 / 0.025 / 0.137 | | 10/10, 0/10, 10/10 |

So the plain fit reports a branching ratio of about 0.47 for data that contain no excitation; observing the factor removes essentially all of it; a causal proxy built from another event stream removes only about a quarter.

**Parameter recovery** (univariate, true mu 0.5, alpha 0.4, beta 5, 30 replications per size): alpha bias -0.011 / -0.016 / +0.005 and RMSE 0.095 / 0.057 / 0.016 at T = 100 / 400 / 1600; Wald coverage 97% / 90% / 100%
(Wilson intervals [83, 99], [74, 97], [89, 100]).

**Market making** (300 paths, T = 40, common random numbers): mean wealth 16.88 (naive AS), 16.49 (unconditional-variance AS), 15.97 (intensity-aware); mean |inventory| 1.43 / 1.26 / 1.16. Intensity-aware minus unconditional: wealth
-0.52 (se 0.12), mean |inventory| -0.098 (0.010), wealth variance -3.9 (1.7). The intensity-aware rule trades lower inventory risk for lower expected wealth in this synthetic world: no profit claim.

**Execution timing** (1000 paths; shortfall per share, rule minus TWAP, with standard errors; TWAP shortfall about 0.11-0.18):

| Scenario | avoid intensity | accelerate into sell pressure |
|---|---|---|
| placebo (flow carries no information, no depletion) | +0.0060 (0.0019) | +0.0099 (0.0017) |
| depletion only | +0.0010 (0.0019) | +0.0328 (0.0024) |
| information only | +0.0055 (0.0027) | +0.0016 (0.0026) |
| both | +0.0006 (0.0027) | +0.0245 (0.0030) |

Positive = costlier than TWAP: no rule gained significantly in any scenario.

**Multi-seed studies** (committed in the same script): cancellation `kappa` over 8 seeds and the order-book network over 8 seeds are summarised in section 6; the per-seed values are in the JSON
(`cancellation_multi_seed`, `order_book_network_multi_seed`), as are the size studies (`lr_test_size_under_poisson`, `time_rescaling_size_and_power`).

## 9. References

Hawkes (1971) *Biometrika* 58(1):83-90; Ogata (1981) *IEEE Trans. Inf. Theory* 27(1):23-31; Ozaki (1979) *Ann. Inst. Statist. Math.* 31(1):145-155; Bacry, Mastromatteo, Muzy (2015) *Market Microstructure and
Liquidity* 1(1):1550005 (arXiv:1502.04592); Bacry and Muzy (2014) *Quantitative Finance* 14(7):1147-1166; Bacry, Delattre, Hoffmann, Muzy (2013) *Quantitative Finance* 13(1):65-77; Brown, Barbieri, Ventura,
Kass, Frank (2002) *Neural Computation* 14(2):325-346; Jung and Lee (2026) arXiv:2610.19428. Verified status and non-verified classical references: `RESEARCH_REGISTRY.md` (RH1-RH9). Implemented from the formulas, not replicated.
