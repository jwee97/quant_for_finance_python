# Portfolio construction and investment decision engine (MASTER_SPEC section 18)

Code: `src/portfolio/engine/` (new), reusing `src/portfolio/*` (hierarchical, nested clustering, risk parity, Black-Litterman, Bayesian, Wasserstein CVaR, drawdown), `src/equity/qp.py` (the interior-point QP solver),
`src/ml/allocation.py` (the square-root-impact cost model, for capacity), `src/distributional`, `src/models/regime_hmm.py`, `src/instruments`. API: `/api/pfengine/*` (`src/webapp/portfolio_engine_api.py`,
`portfolio_engine_kinds.py`, `portfolio_engine_common.py`). Page: a card under the *Alpha, Risk and Portfolio Lab* page (`src/webapp/static/portfolio_engine.js`). Tests: `tests/test_pfe_core.py`,
`test_pfe_methods.py`, `test_pfe_analytics_evaluate.py`, `test_pfe_api.py`, `test_webapp_pfe_browser.py`, `test_pfe_docs.py`. Studies: `scripts/run_portfolio_studies.py` -> `reports/portfolio_studies.json`
(every number in the generated block at the end of this document comes from it, and `tests/test_pfe_docs.py` fails if the block and the JSON disagree).

**What this document does not claim.** No allocation here is evidence of alpha. A passing test shows that an optimiser solves the problem it states; it does not show the problem is worth solving. Simulated
worlds have a known truth and show recovery and estimation loss; the one historical study is a look at development data (train and validation segments of the default plan; the protected test and forward segments are
never read) and its out-of-sample figures are not a holdout.

## 1. One constraint model, one formulation

Weights `w` are fractions of capital; `mu` and `Sigma` are for the holding period (`horizon` days of the supplied returns; the daily moments times `horizon`); the utility is

    U(w) = mu'w - (lambda/2) w'Sigma w - c'|w - w0| - (1/2)(w - w0)' diag(k) (w - w0) - b' max(-w, 0) - delta'|w|

(`c` proportional trading cost, `k` quadratic impact, `b` borrow cost of the short book, `delta` a holding penalty used by the robust box). Absolute values become auxiliary variables that exist only when a cost or a
limit needs them, so the problem is a convex QP in `x = [w, u, v, s]` with rows `l <= A x <= u`, solved by the primal-dual interior-point method of `src/equity/qp.py` followed by an active-set polish.
Constraint families (`EngineConstraints`, a subclass of the existing `Constraints`): position bounds (per name or common), net exposure (equality or band), gross leverage, margin budget, group caps and floors, an L1
turnover cap, liquidity (position <= a share of average daily dollar volume; trade <= a participation rate), borrow (per-name short availability, total short book) and factor bands `lo <= B'w <= hi`.

* **Certificate.** `kkt_certificate` recomputes stationarity, primal feasibility, dual signs and complementary slackness from the returned point and multipliers, scaled by the problem's own scale (portfolio
  utilities are of order 1e-4, so an absolute tolerance would accept a 1% error). A point that fails is not returned: the status is `failed` with the reason.
* **Shadow prices.** Every constraint is a row, so the multiplier of a binding row is the derivative of the optimal utility with respect to that limit (checked against finite differences of re-solved problems).
  They are unique only when the active constraints are linearly independent; a long-only book with net 1 and gross limit 1 would split the multiplier between two copies of the same row, so the redundant
  gross row is not built.
* **Infeasibility.** A linear programme over all rows decides emptiness before any objective is touched; an elastic programme then reports the total violation and which families conflict (one minimal-total-violation
  repair, not a unique cause). The engine never answers an impossible problem with a corner solution.

## 2. Rows

| Row | What exists | Checked against |
|---|---|---|
| S18.0.01 Mean-variance | `core.solve`; frontier and maximum-Sharpe search (`methods.frontier`) | closed form with equality constraints, `Sigma^-1 mu / lambda`, GMV closed form, independent SLSQP, 20 000 random feasible points, the existing allocator |
| S18.0.02 Black-Litterman | existing module + typed views + constrained optimisation | master formula equals the alternative form; certain-view and no-view limits; reverse-optimisation round trip |
| S18.0.03 Bayesian | NIW posterior (existing); mean of constrained optima over draws with the draws' spread | conjugacy, draw moments, book inside the draw range |
| S18.0.04 HRP / HERC | existing; books checked against the limits | two-asset closed form, permutation invariance, independent recursion |
| S18.0.05 NCO | existing | exact equality with the GMV book for a block-diagonal covariance; one-cluster limit |
| S18.0.06 Risk parity | existing exact budgeting; constrained variant reports its share error | equal and budgeted contributions, diagonal closed form, independent convex solve |
| S18.0.07 Robust | `engine.robust`: box + ellipsoid for the mean, covariance inflation | support function against random points of the set, independent smooth solve, limits |
| S18.0.08 Distributionally robust | `scenario` kind `dro_cvar` under every constraint | equals the existing module; the tail-moving adversary attains the bound; eps = 0 is min-CVaR |
| S18.0.09 CVaR | `scenario` kind `cvar` | LP value equals the recomputed empirical CVaR; equals the existing solver; grid search |
| S18.0.10 Drawdown-aware | CDaR / maximum drawdown LPs; exposure rule `drawdown_scale` | existing module, brute force, order sensitivity; the rule's gap risk is shown |
| S18.0.11 Uncertainty-aware | standard-error box and estimation ellipsoid | monotone penalty, infinite standard error removes a name, ellipsoid coverage by simulation |
| S18.0.12 Distributional | expected-utility SQP with the exact Hessian under the constraints | existing SLSQP book, CARA closed form, skewed-tail case |
| S18.0.13 Regime-conditioned | filtered HMM probabilities, regime moments, exact mixture moments | simulation of the mixture, rewrite-the-future filter test, recovery of a known two-state world |
| S18.0.14 Multi-period | LQ dynamic programme; constrained joint QP; MPC step | stacked normal equations, a hand derivation, Riccati convergence, joint plan >= myopic path |
| S18.0.15-.16 Costs, turnover | linear, quadratic and impact costs; L1 turnover cap | one-asset no-trade-zone closed form; the existing allocator; shadow price against finite differences |
| S18.0.17-.20 Liquidity, borrow, leverage, factor bands | rows of the pack; capacity uses `ml.allocation` | satisfaction of every family at the returned book; `check_weights` flags a breach |
| S18.0.21 Capacity | AUM curve with square-root impact and a participation cap | monotone net return; profit-maximising AUM; the impact coefficient is an assumption |
| S18.0.22 Dynamic risk budgets | regime-blended budgets solved exactly; volatility target; drawdown scaling | risk shares equal the blended budget to 1e-8 |
| S18.0.23 Model uncertainty | average, maximin, minimax regret through the saddle-point dual | no single-model book beats it on the worst case; duality gap closed |
| S18.0.24 Alpha combination | BLUE / inverse-variance combination of return forecasts, walk-forward | closed forms, a duplicate source adds nothing, error variance by simulation, point-in-time test |
| S18.0.25-.26 MCR, MCRet | volatility and CVaR contributions; marginal utility, marginal Sharpe | Euler identities, finite differences, the existing contributions module, stationarity against the KKT multipliers |
| S18.0.27 Sensitivity | exact Jacobian of the optimal weights; grid; bootstrap dispersion; stress | closed form on a free set, central finite differences |
| S18.0.28 Asset classes | exposure mapping for futures, FX, crypto, options (delta), rates (PV01) | exact P&L identity, lot rounding, second-order option error scales with the squared move |
| S18.0.29 Validation | KKT certificates, infeasibility diagnosis, audit matrix, perturbation and scale invariance, walk-forward with Holm | rewrite-the-future test, cost accounting, failed decisions counted |

## 3. Reading the results (what the studies below measured, negatives included)

* **Estimation error dominates.** In worlds whose true means differ across assets, optimisers that use an estimated mean can beat 1/N, but only where the data are long enough: the generated tables list, window by
  window, which optimisers are *clearly* better than 1/N (the paired 95% interval entirely below zero). At the shortest window (126 days) the sample-mean and Bayes-Stein optimisers are **not** clearly better (their
  intervals include zero); the advantage is established from the longer windows, and the gap grows with the window. Charging for the mean's standard error helps most at short windows. In the negative control (every
  true mean equal: nothing to estimate) every optimiser that uses the estimated mean is *worse* than 1/N, while minimum variance and risk parity are better (the truth there *is* the minimum-variance book).
  Which world a market resembles is not something these tables decide.
* **Historical walk-forward (development data).** Point estimates of the Sharpe ratio of the minimum-variance family are above 1/N's (mostly lower volatility at a similar mean return). Before any adjustment, some
  of the 95% bootstrap intervals of the Sharpe difference exclude zero (the generated lines under each table name them) and others, including minimum variance's, include it with an unadjusted p near 0.05. That is
  eight allocators compared with the same benchmark on the same sample: after the Holm adjustment over the family no allocator is shown to outperform 1/N (the smallest adjusted bootstrap p is printed under each table
  and is far above 0.05). 'Not established with 148 monthly decisions' is what that means, not 'shown equal'. Using the estimated mean (Bayes-Stein) raises turnover and does not improve on the zero-mean books.
* **Density-fed distributional optimiser (historical, development data).** Fed by the predictive density of a `src/distributional` model refitted on the window before every decision, the expected-utility
  optimiser has the highest Sharpe point estimate of the books compared on this sample, with a higher turnover than the others. How strong the evidence looks depends on the family it is judged in: against 1/N
  with only the two other allocators of its own study (own family) it is clearly significant, while minimum variance, which is *not* established in the eight-allocator family, also becomes 'significant' in that small
  family. The honest column is the **pooled family** (all distinct allocators tried on this sample, adjusted together), printed in the generated table; whatever it says, it is one development path (overlapping monthly
  decisions, 2008-2020), counts only the allocators and not the other choices made on the way (utility, risk aversion, centring, scenario count, the optimiser's cost scaling), reads no protected segment, and is **not
  evidence of alpha**: only a prospective or holdout evaluation could be.
* **Multi-period.** A joint plan cannot be worse than trading period by period (it is the global optimum of the same objective) and the gain is positive in every simulated setting; it is small unless trading
  costs are large relative to the expected returns. The forecast path is given to both policies, so this measures the optimiser, not the forecast.
* **Regime-conditioned allocation.** Implemented and point-in-time, with exact mixture moments; in the simulated study it did **not** reduce out-of-sample volatility relative to unconditional minimum variance, even in the
  world built to contain predictable regimes (the 'blend' and 'current' books were slightly worse): the regime-specific covariances are estimated from a few episodes and their estimation error costs more than the
  composition change gains. The mixture book is almost the unconditional one because the stress component dominates the mixture's second moment. No claim of benefit is made.
* **Alpha combination.** The walk-forward best-linear-unbiased combination beats the best single source when the sources' errors are independent and loses to it when they are strongly correlated (the estimated, shrunk
  error covariance is then too noisy); equal weights are worse than both in these worlds.
* **Estimation ellipsoid.** Its simulated coverage matches the nominal level, under the i.i.d. normal assumption it rests on.

## 4. Limitations (all repeated in the catalogue the page shows)

* Shadow prices are non-unique when active constraints are dependent. Heuristic allocators (HRP, NCO, risk parity) ignore position and group limits; their breaches are reported, not repaired; constrained risk parity has
  no exact solution and reports its share error.
* The covariance box holds for long-only books and is a relaxation; the estimation ellipsoid rests on i.i.d. normality, which returns violate.
* Regime means are the least reliable inputs and are off by default; the regime-return link is an association.
* The multi-period solver plans on a given forecast path; the Garleanu-Pedersen closed form is not implemented (the engine's recursion is its own, derived in the module).
* Capacity rests on an assumed impact coefficient and, off the platform, assumed volumes. The platform holds no market-impact, borrow or short-availability data: those inputs are assumptions you set.
* Options enter as delta-equivalent exposures (gamma, vega and theta are not in the risk); rates and swaps: the Rates tab prices par swaps (PV01 by full repricing, `src.swaps`) on an ASSUMED zero curve and yield-change covariance that you set, the Instruments tab takes a supplied PV01; there are no bundled FX, futures, options or swap series; inverse
  contracts are refused.
* Factor-exposure bands: the page offers the window's market beta (any source) and Fama-French loadings of one to six factors (platform source, loadings estimated by OLS over the window's own dates only; standard errors
  shown). A loading is a regression slope, an association, estimated with error, and ETF holdings drift: the band constrains the *estimated* exposure.
* Distributional optimisation offers three scenario sources: Student-t margins with a Gaussian copula and historical sums (descriptions of the sample) and the predictive density of a `src/distributional` model
  refitted on the window before the decision (a forecast; only outcomes known at the decision date are training targets). The walk-forward comparison can run the density route net of costs. The distribution-driven
  allocation inside the ML pipeline (S10.0.18, `ml.portfolio_alloc.run`) is a different code path and remains open.
* Dense solves run with single-threaded BLAS (reference-counted): on a machine whose cores are shared, a multi-threaded BLAS made a 320 x 320 factorisation a thousand times slower (a 17 s plan took 0.2 s).
* Dependent active limits (for a long-only book, the net-exposure row and a gross limit are the same function of the weights) make the individual shadow prices an arbitrary split: the solution now carries a
  per-solve flag, names the rows, and reports the identified sum (checked against the finite difference of moving both limits).
* References: bibliographic records were verified by web search at abstract level and no paper text was read (see `RESEARCH_REGISTRY.md` PE1-PE9); nothing is claimed as replicated.

## 5. Studies

<!-- BEGIN:studies (generated by scripts/run_portfolio_studies.py --render-doc; do not edit) -->

Seeded run (`quick` = False); the studies are independent and individually seeded (last invocation re-ran only: density_walk_forward).

### Solver certification (SYNTHETIC random problems)

| quantity | value |
|---|---|
| problems | 400 |
| diagnosed infeasible | 3 (confirmed by an independent linear programme: 3) |
| solved with a KKT certificate | 397 of 397 (1; Wilson 0.9904 to 1) |
| worst scaled KKT residual | 4.18e-06 |
| worst constraint violation | 3.00e-11 |
| engine utility at least SLSQP's (to 1e-9) | 44 of 44 |
| worst shortfall against SLSQP | -3.23e-13 |

### Estimation loss against the truth (SIMULATED: 10 assets, 3-factor world with known covariance, long-only cap 0.3, lambda 5.0, horizon 21; loss = oracle utility - true utility of the estimated book (fractions of capital per horizon); 30 seeds)

means_differ (daily sd of the true means 3e-4) | window 126. Loss in units of 1e-4 (mean with 95% t interval); paired with 1/N.

| method | mean loss | loss minus 1/N | share of worlds better than 1/N (Wilson) |
|---|---|---|---|
| equal_weight | 53.37 [47.80, 58.95] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.11] |
| min_variance | 53.96 [46.47, 61.46] | 0.59 [-3.74, 4.92] | 0.47 [0.30, 0.64] |
| mean_variance_sample_mu | 50.50 [41.87, 59.13] | -2.87 [-11.35, 5.61] | 0.63 [0.46, 0.78] |
| mean_variance_bayes_stein | 45.60 [38.25, 52.96] | -7.77 [-15.84, 0.30] | 0.67 [0.49, 0.81] |
| robust_box1 | 44.42 [36.36, 52.47] | -8.96 [-17.49, -0.43] | 0.73 [0.56, 0.86] |
| risk_parity | 53.25 [47.06, 59.44] | -0.12 [-2.41, 2.17] | 0.53 [0.36, 0.70] |
| hrp | 53.35 [45.80, 60.89] | -0.02 [-3.79, 3.74] | 0.53 [0.36, 0.70] |
| uncertainty_aware_z0.5_ellipsoid0.9 | 41.54 [34.61, 48.46] | -11.83 [-19.76, -3.91] | 0.77 [0.59, 0.88] |
Paired 95% interval entirely below zero (clearly better than 1/N): robust_box1, uncertainty_aware_z0.5_ellipsoid0.9. Entirely above zero (clearly worse): none.

means_differ (daily sd of the true means 3e-4) | window 252. Loss in units of 1e-4 (mean with 95% t interval); paired with 1/N.

| method | mean loss | loss minus 1/N | share of worlds better than 1/N (Wilson) |
|---|---|---|---|
| equal_weight | 53.37 [47.80, 58.95] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.11] |
| min_variance | 54.83 [47.65, 62.00] | 1.45 [-2.37, 5.28] | 0.40 [0.25, 0.58] |
| mean_variance_sample_mu | 41.33 [32.54, 50.11] | -12.05 [-22.07, -2.02] | 0.67 [0.49, 0.81] |
| mean_variance_bayes_stein | 39.47 [31.12, 47.82] | -13.90 [-23.52, -4.29] | 0.73 [0.56, 0.86] |
| robust_box1 | 41.07 [32.20, 49.95] | -12.30 [-22.08, -2.52] | 0.70 [0.52, 0.83] |
| risk_parity | 53.35 [47.22, 59.49] | -0.02 [-2.13, 2.09] | 0.50 [0.33, 0.67] |
| hrp | 52.97 [45.48, 60.46] | -0.40 [-4.26, 3.46] | 0.53 [0.36, 0.70] |
| uncertainty_aware_z0.5_ellipsoid0.9 | 37.83 [30.19, 45.47] | -15.54 [-24.35, -6.74] | 0.87 [0.70, 0.95] |
Paired 95% interval entirely below zero (clearly better than 1/N): mean_variance_sample_mu, mean_variance_bayes_stein, robust_box1, uncertainty_aware_z0.5_ellipsoid0.9. Entirely above zero (clearly worse): none.

means_differ (daily sd of the true means 3e-4) | window 750. Loss in units of 1e-4 (mean with 95% t interval); paired with 1/N.

| method | mean loss | loss minus 1/N | share of worlds better than 1/N (Wilson) |
|---|---|---|---|
| equal_weight | 53.37 [47.80, 58.95] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.11] |
| min_variance | 54.92 [47.42, 62.41] | 1.55 [-2.71, 5.81] | 0.43 [0.27, 0.61] |
| mean_variance_sample_mu | 23.27 [17.26, 29.28] | -30.10 [-38.94, -21.26] | 0.90 [0.74, 0.97] |
| mean_variance_bayes_stein | 21.75 [16.28, 27.22] | -31.62 [-39.99, -23.26] | 0.93 [0.79, 0.98] |
| robust_box1 | 23.75 [17.34, 30.15] | -29.63 [-38.42, -20.83] | 0.90 [0.74, 0.97] |
| risk_parity | 53.52 [47.17, 59.88] | 0.15 [-2.22, 2.52] | 0.47 [0.30, 0.64] |
| hrp | 52.58 [45.18, 59.99] | -0.79 [-4.53, 2.95] | 0.53 [0.36, 0.70] |
| uncertainty_aware_z0.5_ellipsoid0.9 | 20.96 [15.71, 26.20] | -32.41 [-40.45, -24.38] | 0.93 [0.79, 0.98] |
Paired 95% interval entirely below zero (clearly better than 1/N): mean_variance_sample_mu, mean_variance_bayes_stein, robust_box1, uncertainty_aware_z0.5_ellipsoid0.9. Entirely above zero (clearly worse): none.

means_equal (negative control: nothing to estimate in the mean) | window 126. Loss in units of 1e-4 (mean with 95% t interval); paired with 1/N.

| method | mean loss | loss minus 1/N | share of worlds better than 1/N (Wilson) |
|---|---|---|---|
| equal_weight | 2.29 [1.79, 2.79] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.11] |
| min_variance | 0.16 [0.13, 0.20] | -2.13 [-2.62, -1.63] | 1.00 [0.89, 1.00] |
| mean_variance_sample_mu | 14.53 [12.08, 16.98] | 12.24 [9.75, 14.73] | 0.03 [0.01, 0.17] |
| mean_variance_bayes_stein | 11.24 [8.85, 13.63] | 8.95 [6.51, 11.38] | 0.03 [0.01, 0.17] |
| robust_box1 | 11.11 [9.20, 13.03] | 8.83 [6.77, 10.88] | 0.07 [0.02, 0.21] |
| risk_parity | 0.43 [0.33, 0.53] | -1.86 [-2.29, -1.43] | 1.00 [0.89, 1.00] |
| hrp | 1.02 [0.79, 1.25] | -1.27 [-1.76, -0.77] | 0.83 [0.66, 0.93] |
| uncertainty_aware_z0.5_ellipsoid0.9 | 7.73 [5.99, 9.46] | 5.44 [3.56, 7.32] | 0.10 [0.03, 0.26] |
Paired 95% interval entirely below zero (clearly better than 1/N): min_variance, risk_parity, hrp. Entirely above zero (clearly worse): mean_variance_sample_mu, mean_variance_bayes_stein, robust_box1, uncertainty_aware_z0.5_ellipsoid0.9.

means_equal (negative control: nothing to estimate in the mean) | window 252. Loss in units of 1e-4 (mean with 95% t interval); paired with 1/N.

| method | mean loss | loss minus 1/N | share of worlds better than 1/N (Wilson) |
|---|---|---|---|
| equal_weight | 2.29 [1.79, 2.79] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.11] |
| min_variance | 0.08 [0.07, 0.10] | -2.21 [-2.70, -1.71] | 1.00 [0.89, 1.00] |
| mean_variance_sample_mu | 12.35 [10.01, 14.69] | 10.06 [7.74, 12.38] | 0.00 [0.00, 0.11] |
| mean_variance_bayes_stein | 9.81 [7.53, 12.09] | 7.52 [5.31, 9.73] | 0.03 [0.01, 0.17] |
| robust_box1 | 9.86 [7.56, 12.15] | 7.57 [5.30, 9.83] | 0.03 [0.01, 0.17] |
| risk_parity | 0.38 [0.29, 0.46] | -1.91 [-2.35, -1.48] | 1.00 [0.89, 1.00] |
| hrp | 0.82 [0.64, 1.01] | -1.47 [-1.97, -0.96] | 0.83 [0.66, 0.93] |
| uncertainty_aware_z0.5_ellipsoid0.9 | 8.00 [5.65, 10.35] | 5.71 [3.38, 8.04] | 0.10 [0.03, 0.26] |
Paired 95% interval entirely below zero (clearly better than 1/N): min_variance, risk_parity, hrp. Entirely above zero (clearly worse): mean_variance_sample_mu, mean_variance_bayes_stein, robust_box1, uncertainty_aware_z0.5_ellipsoid0.9.

means_equal (negative control: nothing to estimate in the mean) | window 750. Loss in units of 1e-4 (mean with 95% t interval); paired with 1/N.

| method | mean loss | loss minus 1/N | share of worlds better than 1/N (Wilson) |
|---|---|---|---|
| equal_weight | 2.29 [1.79, 2.79] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.11] |
| min_variance | 0.03 [0.02, 0.04] | -2.26 [-2.76, -1.76] | 1.00 [0.89, 1.00] |
| mean_variance_sample_mu | 11.77 [9.81, 13.73] | 9.48 [7.43, 11.52] | 0.03 [0.01, 0.17] |
| mean_variance_bayes_stein | 6.93 [5.45, 8.42] | 4.65 [3.03, 6.26] | 0.13 [0.05, 0.30] |
| robust_box1 | 9.93 [8.18, 11.68] | 7.64 [5.75, 9.53] | 0.07 [0.02, 0.21] |
| risk_parity | 0.33 [0.26, 0.40] | -1.96 [-2.40, -1.51] | 1.00 [0.89, 1.00] |
| hrp | 0.93 [0.73, 1.14] | -1.36 [-1.87, -0.85] | 0.87 [0.70, 0.95] |
| uncertainty_aware_z0.5_ellipsoid0.9 | 6.74 [5.30, 8.18] | 4.45 [2.84, 6.07] | 0.13 [0.05, 0.30] |
Paired 95% interval entirely below zero (clearly better than 1/N): min_variance, risk_parity, hrp. Entirely above zero (clearly worse): mean_variance_sample_mu, mean_variance_bayes_stein, robust_box1, uncertainty_aware_z0.5_ellipsoid0.9.

### Walk-forward on the bundled ETFs (HISTORICAL (development data: train and validation segments only): 8 bundled ETFs, window 504 days, rebalance every 21 days, 5 bp per unit traded, long-only cap 0.4; comparisons with 1/N by paired HAC and bootstrap, Holm across the family)

Data 2006-02-06 to 2020-07-10; the protected test segment starts 2020-07-13 and is not read.

Expected returns `zero`; 148 decisions from 2008-02-08 to 2020-05-14. Holm step-down over 8 comparisons with the benchmark; 'outperforms' needs an adjusted bootstrap p below 0.05 for the Sharpe difference.

| method | annualised return | volatility | Sharpe | max drawdown | mean turnover | Sharpe diff vs 1/N [95% bootstrap] | p Sharpe diff (bootstrap, Holm) | p mean-return diff (HAC, Holm) | outperforms 1/N |
|---|---|---|---|---|---|---|---|---|---|
| equal_weight | 0.0550 | 0.1337 | 0.411 | 0.374 | 0.037 | benchmark | | | |
| inverse_vol | 0.0508 | 0.0870 | 0.584 | 0.231 | 0.036 | 0.172 [-0.007, 0.342] | 0.332 | 1 | no |
| min_variance | 0.0575 | 0.0650 | 0.884 | 0.131 | 0.048 | 0.473 [-0.021, 0.894] | 0.332 | 1 | no |
| risk_parity | 0.0508 | 0.0732 | 0.694 | 0.175 | 0.035 | 0.282 [0.006, 0.606] | 0.332 | 1 | no |
| hrp | 0.0471 | 0.0634 | 0.742 | 0.100 | 0.045 | 0.331 [-0.173, 0.848] | 0.359 | 1 | no |
| nco | 0.0476 | 0.0553 | 0.862 | 0.107 | 0.065 | 0.451 [-0.062, 0.934] | 0.332 | 1 | no |
| mean_variance_bayes_stein | 0.0575 | 0.0650 | 0.884 | 0.131 | 0.048 | 0.473 [0.020, 0.840] | 0.259 | 1 | no |
| robust_box1 | 0.0578 | 0.0700 | 0.826 | 0.129 | 0.078 | 0.415 [-0.182, 0.976] | 0.359 | 1 | no |
| cvar | 0.0629 | 0.0708 | 0.889 | 0.164 | 0.085 | 0.478 [0.025, 0.943] | 0.332 | 1 | no |
Unadjusted 95% bootstrap intervals of the Sharpe difference that exclude zero: risk_parity, mean_variance_bayes_stein, cvar. Smallest Holm-adjusted bootstrap p over the family: 0.259; allocators with an adjusted p below 0.05: none.

Expected returns `bayes_stein`; 148 decisions from 2008-02-08 to 2020-05-14. Holm step-down over 8 comparisons with the benchmark; 'outperforms' needs an adjusted bootstrap p below 0.05 for the Sharpe difference.

| method | annualised return | volatility | Sharpe | max drawdown | mean turnover | Sharpe diff vs 1/N [95% bootstrap] | p Sharpe diff (bootstrap, Holm) | p mean-return diff (HAC, Holm) | outperforms 1/N |
|---|---|---|---|---|---|---|---|---|---|
| equal_weight | 0.0550 | 0.1337 | 0.411 | 0.374 | 0.037 | benchmark | | | |
| inverse_vol | 0.0508 | 0.0870 | 0.584 | 0.231 | 0.036 | 0.172 [-0.007, 0.342] | 0.379 | 1 | no |
| min_variance | 0.0575 | 0.0650 | 0.884 | 0.131 | 0.048 | 0.473 [-0.021, 0.894] | 0.379 | 1 | no |
| risk_parity | 0.0508 | 0.0732 | 0.694 | 0.175 | 0.035 | 0.282 [0.006, 0.606] | 0.379 | 1 | no |
| hrp | 0.0471 | 0.0634 | 0.742 | 0.100 | 0.045 | 0.331 [-0.173, 0.848] | 0.599 | 1 | no |
| nco | 0.0476 | 0.0553 | 0.862 | 0.107 | 0.065 | 0.451 [-0.062, 0.934] | 0.379 | 1 | no |
| mean_variance_bayes_stein | 0.0563 | 0.0967 | 0.582 | 0.221 | 0.272 | 0.170 [-0.347, 0.664] | 0.599 | 1 | no |
| robust_box1 | 0.0669 | 0.0842 | 0.795 | 0.136 | 0.164 | 0.384 [-0.194, 0.931] | 0.599 | 1 | no |
| cvar | 0.0629 | 0.0708 | 0.889 | 0.164 | 0.085 | 0.478 [0.025, 0.943] | 0.379 | 1 | no |
Unadjusted 95% bootstrap intervals of the Sharpe difference that exclude zero: risk_parity, cvar. Smallest Holm-adjusted bootstrap p over the family: 0.379; allocators with an adjusted p below 0.05: none.

### Distributional optimiser fed by predictive densities, net of costs (HISTORICAL (development data): the same 8 ETFs, window 504, rebalance 21 days, 5 bp, long-only cap 0.4, zero expected returns (scenario means centred on them), CRRA 5; the density route refits the model of src/distributional on the window before each decision)

148 decisions. Own family: Holm step-down over 3 comparisons with the benchmark; 'outperforms' needs an adjusted bootstrap p below 0.05 for the Sharpe difference. **Pooled family**: the same sample was also used for the 8 allocators of the previous study, so the last column adjusts the raw bootstrap p-values of all 10 distinct allocators tried on it (zero-mean runs) together; that is less optimistic than the own-family column but still understates the search (it counts allocators only, not windows, costs, copulas or density models tried; a 12-variant check by the verifier gave raw p between 0.0025 and 0.035 and an adjusted p near 0.05 for a family of about 20-22).

| method | annualised return | volatility | Sharpe | max drawdown | mean turnover | Sharpe diff vs 1/N [95% bootstrap] | raw bootstrap p | p Holm, own family | p Holm, pooled family |
|---|---|---|---|---|---|---|---|---|---|
| equal_weight | 0.0550 | 0.1337 | 0.411 | 0.374 | 0.037 | benchmark | | | |
| min_variance | 0.0575 | 0.0650 | 0.884 | 0.131 | 0.048 | 0.473 [0.014, 0.877] | 0.0224 | 0.0249 | 0.332 |
| distributional_t_copula | 0.0600 | 0.0652 | 0.920 | 0.136 | 0.035 | 0.509 [0.065, 0.896] | 0.0125 | 0.0249 | 0.112 |
| distributional_density_vol_scaled_normal | 0.0695 | 0.0666 | 1.044 | 0.129 | 0.156 | 0.632 [0.268, 0.982] | 0.00249 | 0.00748 | 0.0249 |

### Multi-period plan against myopic trading (SIMULATED: forecast path mu_t = mu_0 phi^t given to both policies (so the comparison is of the optimiser, not of the forecast); utility measured on the same path; the plan cannot be worse than the myopic path (global optimum))

| setting | gain of planning (utility) | relative gain | share of worlds with a gain |
|---|---|---|---|
| phi=0.2,quad_cost=0.0005 | 2.678e-06 [2.214e-06, 3.142e-06] | 0.001 | 1.00 |
| phi=0.2,quad_cost=0.005 | 9.921e-05 [7.938e-05, 1.190e-04] | 0.062 | 1.00 |
| phi=0.2,quad_cost=0.02 | 1.303e-04 [9.701e-05, 1.636e-04] | 0.145 | 1.00 |
| phi=0.8,quad_cost=0.0005 | 7.376e-07 [6.177e-07, 8.575e-07] | 0.000 | 1.00 |
| phi=0.8,quad_cost=0.005 | 4.100e-05 [3.249e-05, 4.951e-05] | 0.008 | 1.00 |
| phi=0.8,quad_cost=0.02 | 2.447e-04 [1.893e-04, 3.001e-04] | 0.046 | 1.00 |
| phi=0.95,quad_cost=0.0005 | 4.306e-08 [3.091e-08, 5.521e-08] | 0.000 | 1.00 |
| phi=0.95,quad_cost=0.005 | 2.243e-05 [1.615e-05, 2.872e-05] | 0.002 | 1.00 |
| phi=0.95,quad_cost=0.02 | 5.330e-04 [4.357e-04, 6.304e-04] | 0.046 | 1.00 |

### Regime-conditioned allocation, positive and negative control (SIMULATED walk-forward, 4 assets, regimes persist with probability 0.995 per day (about 200 days) in the positive control, none in the negative control, window 500, rebalance every 42 days, regime probabilities averaged over the 42-day holding period, long-only cap 0.6, no regime means: out-of-sample volatility of three regime-conditioned books relative to the unconditional minimum-variance book (a ratio below 1 favours the regime allocation))

| world | book | volatility ratio to unconditional minimum variance (95% t) | share of seeds with a lower volatility (Wilson) |
|---|---|---|---|
| positive_control_regimes_exist (6 seeds) | mixture | 1.005 [0.993, 1.018] | 0.50 [0.19, 0.81] |
| positive_control_regimes_exist (6 seeds) | blend | 1.034 [1.010, 1.059] | 0.00 [0.00, 0.39] |
| positive_control_regimes_exist (6 seeds) | current | 1.025 [0.995, 1.054] | 0.00 [0.00, 0.39] |
| negative_control_no_regimes (6 seeds) | mixture | 1.001 [0.999, 1.002] | 0.50 [0.19, 0.81] |
| negative_control_no_regimes (6 seeds) | blend | 1.000 [0.999, 1.002] | 0.50 [0.19, 0.81] |
| negative_control_no_regimes (6 seeds) | current | 1.002 [1.000, 1.004] | 0.17 [0.03, 0.56] |

### Drawdown control (SIMULATED daily returns with a bad middle regime, equal exposure scaled by (1 - dd/0.15) day by day)

Maximum-drawdown reduction 0.2925 [0.2766, 0.3083]; total return given up -0.0386 [-0.0760, -0.0012]; paths that still breach the 15% limit: 0 of 200 (Wilson 0.00 to 0.02).

### Alpha combination (SIMULATED: three sources observing a common predictable component with error sd 0.003, 0.005, 0.008; walk-forward BLUE with shrinkage 0.2 / 0.2 against the best single source and equal weights)

| errors | MSE BLUE (walk-forward) | MSE best single source | MSE equal weights | share of worlds BLUE beats the best source (Wilson) |
|---|---|---|---|---|
| independent_errors | 1.071e-04 | 1.089e-04 | 1.106e-04 | 1.00 [0.76, 1.00] |
| correlated_errors_0.8 | 1.150e-04 | 1.089e-04 | 1.248e-04 | 0.00 [0.00, 0.24] |

### Coverage of the estimation ellipsoid (SIMULATED i.i.d. normal returns (the assumption the ellipsoid rests on; real returns violate it))

| nominal | empirical (Wilson) |
|---|---|
| 0.8 | 0.804 [0.792, 0.816] |
| 0.9 | 0.905 [0.896, 0.914] |
| 0.95 | 0.952 [0.945, 0.958] |

### Time per call (20 assets, 750 days, this machine (shared, one thread): seconds per call)

| method | seconds |
|---|---|
| mean_variance | 0.01 |
| min_variance | 0.01 |
| hrp | 0.00 |
| nco | 0.01 |
| risk_parity | 0.00 |
| robust | 0.01 |
| cvar | 0.03 |
| cdar | 0.13 |
| dro_cvar | 1.46 |
| bayesian | 0.37 |
| distributional | 0.18 |
| model_uncertainty | 0.11 |
| regime | 2.94 |

<!-- END:studies -->


## 6. Cross-lab hand-offs (S10.0.18, S18.0.28, regime path, systemic caps)

* **Distribution to allocation (S10.0.18).** `scenarios=density_forecast` draws scenarios from a distributional model fitted only on the window up to the decision date (`asof`, point-in-time: a date after the data or with fewer than 120 days before it is refused; rewriting every later return changes nothing). The result carries `contracts`: asset order, horizon in days, currency (USD for platform data, none for simulated), units, model version with a content hash, per-asset predictive standard deviation and the portfolio's scenario-return quantiles, one `DistributionForecast` per asset and the `PortfolioDecision` that references them. `center=sample` keeps the density's own mean, `inputs` replaces it by the engine's expected-return input.
* **Rates and swaps (S18.0.28).** The `rates` analysis (validate tab) builds par pay-fixed swaps on an ASSUMED, labelled SIMULATED zero curve (no yield history is on the platform), prices them with `src/swaps`, takes PV01 by full repricing (central difference of 1 bp) and builds the book in units of pay-fixed notional per unit of capital: return per unit weight = PV01 x curve change in bp. A gross DV01 limit enters as a margin-style budget with rate |PV01|, the net DV01 band as a factor loading; the KKT multipliers certify optimality. Options, FX, futures and crypto remain as before; a real rates book needs your curve history.
* **Regime path.** `regime_path_text` (`date:p1|p2;...`, 60 to 600 rows, kind `filtered_realtime`) replaces the engine's own hidden-Markov filter; the transition matrix is estimated from the path by soft counts (biased toward switching, as filtered probabilities lag), next-period probabilities propagate the last row. Smoothed and in-sample paths, rows after the window and paths off its calendar are refused.
* **Systemic caps.** `use_systemic` with `systemic_caps_text` adds hard per-name bounds; `POST /api/integration/systemic_caps` computes MES per asset against the equal-weighted market and applies cap = max(floor, base (1 - strength x MES / max MES)). A cap is a policy rule over an association measure, not a forecast.
* **Receiver-verified provenance of a Fundamentals panel (S15.2.28).** The origin of an external signal panel is no longer a label the sender writes. The Fundamentals Lab signs the panel it offers (`src/fundamentals/lab/panelseal.py`: HMAC-SHA256 with the key of its provenance tokens over the origin the statement book's own seal proves, the book digest, the factor, the first and last date, the SHA-256 of the exact panel text and the issue time) and the Alpha Lab verifies the token server-side in `ext_signal_token`. A missing token with origin `historical`, and any token that is forged, edited, signed with another key, expired (14 days), dated in the future or issued for another panel, is refused with the reason; a valid token's origin decides (a declared origin never overrides it, and the response says when it was ignored). Typed and simulated panels are still scored, labelled "NOT verified", and never passed on as historical (`handoff` is `None`). Universe: the Alpha Lab scores only the assets of its sealed platform book (15 bundled ETFs), and ETFs have no statements; a company factor cannot be scored on ETF returns, and the platform holds no price history for those companies. The panel offered by the Fundamentals Lab says so (`scorable_in_alpha_lab`, `universe_reason`); where five or more of its tickers ARE in the Alpha Lab's book the panel is narrowed to them, signed and scorable. Limit: the token is an integrity control, not a security boundary: code in the same process can seal a book and sign (`test_same_process_seal_abuse_is_a_documented_limit_of_the_token_not_a_boundary`), and a restart without `FUNDLAB_SIGNING_KEY` invalidates every token. The Portfolio lab's own `alpha_origin` field is still a label for numbers typed straight into it: a LABEL ONLY, not verified (its help text says so); it checks no panel token. The non-ASCII signature defect (`hmac.compare_digest` raising TypeError, an HTTP 500 where a refusal was due) is fixed: signatures are compared as UTF-8 bytes. **Gap, stated precisely:** the signed panel is consumed only by the Alpha Lab's external-signal analyses (scored, never committed to the prospective ledger). There is no path from a signed Fundamentals panel into an ML dataset feature or into the prospective ledger: the ML dataset builder takes only platform-computed feature groups, so a receiver-side verification there would need a new external-feature ingestion in the dataset builder (point-in-time alignment, feature hashing into the experiment fingerprint, token verification at build time and again on every rebuild); this was not implemented, and no claim of ML or prospective consumption is made.
* **Signed-authorisation route for panel registration and ledger commits (S15.2.28, owner decision of Dec 22; tracker status In progress: independent security verification found core controls holding, ML consumption is not implemented).** Changing stored state with a Fundamentals panel needs an OPERATOR, not a label: `POST /api/signalroute/dryrun` (read-only; records the dry run and returns `dry_run_sha256`, the exact binding and a confirmation phrase `CONFIRM <operation> <hash12>`), `/authorise` (re-runs the dry run, checks the recorded dry run, the hash and the phrase, issues a token valid at most 10 minutes, default 5), `/execute` (verifies the signature and `kid`, expiry, operator, operation, SHA-256 of the exact parameters, affected resources; takes exclusive per-resource locks; re-runs the dry run INSIDE the lock and compares the dry-run hash and the state hash; consumes the token with one atomic `UPDATE ... WHERE status='issued'` in SQLite; then executes). Operations: `panel.register` (only a panel whose Fundamentals token proves origin `historical`; the record is stored with a server HMAC) and `ledger.commit_panel` (last date of a registered panel restricted to the platform book's assets, at least five, committed as `operator:<name>`; the ledger classifies replay versus prospective by its own clock and the dry run previews it). Operators come from the JSON file named by `QUANT_OPERATORS_FILE` (`{"operators": [{"operator": "alice", "role": "operator", "key_sha256": "<sha256 of the key>"}]}`, roles viewer < operator < admin, mode 600, never the key itself); the key is sent as `Authorization: Bearer <key>` and compared in constant time. Signing keys come from the file named by `QUANT_AUTHZ_KEYS_FILE` (`{"active": "k2", "keys": {"k1": "<64+ hex>", "k2": "<64+ hex>"}}`, mode 600): rotate by adding a key and making it active; deleting a key voids its tokens and records. Without both files every route answers 403 "not configured" (fail closed; 503 only when the audit log or token store cannot be used). Every dry run, issue, refusal (with reason), consumption and outcome is one line of `data/user/authz/audit.jsonl` (operator, hashes, resources, previous hash, HMAC). `GET /api/signalroute/audit` verifies the chain. The Fundamentals -> Alpha hand-off card offers the flow (dry run, review, confirm, execute) for a historical signed panel; the page only drives the server's checks. Not implemented: ML dataset consumption of registered panels (no external-feature ingestion exists); limits in `KNOWN_LIMITATIONS.md` (minimal single-operator mechanism, no 2FA or lockout, in-process code can bypass it, tail truncation). Evidence: `tests/test_signedtoken_route.py` (HTTP adversarial suite), `tests/test_signedtoken_processes.py` (processes), `tests/test_webapp_signedtoken_browser.py`.
* **Signed-authorisation route: hardening after the independent security verification (S15.2.28).** (A1) The audit log's chain is now also checked for UNSIGNED entries: once a keyring is given to `verify`, or once the log holds any signed entry, an entry with no key id is a problem, so history cannot be rewritten as unsigned entries by someone who only has file access; an unconfigured route no longer logs at all. (Anchor) `execute` returns `audit_head` (entries, last hash) and `GET /api/signalroute/status` shows the head without verifying the chain; `GET /api/signalroute/audit?expected_head=<hash>` fails when a head you recorded earlier is no longer in the log. Tail truncation is detectable ONLY against a head you kept outside the server. (R1) Wrong or missing operator credentials are counted per peer address (10 refusals in 10 minutes lock the address for 2 s, then 4 s, 8 s ... up to 15 minutes; HTTP 429, the credential is not even looked at while locked, only the lockout start is logged) and refused requests of an authenticated operator per operator (60 in 10 minutes). The limiter is per process and in memory, and the peer address (not X-Forwarded-For) is the source; behind a proxy every client shares the proxy's address. The audit append reads only the log's tail (O(1)); the full chain is verified once per audit directory when the route is first used (a broken chain then closes `authorise` and `execute` with 503) and on each explicit `/audit` request, never per `status` request. (T1) The Alpha Lab and ML Lab `commit` actions (`alpha_kinds_b.run_prospective`, `ml_kinds_b.run_prospective`) write the same ledger with the page token only; they now take the route's exclusive lock `ledger:<strategy version>` and leave a signed `lab_ledger_write` audit entry, and `execute` re-runs the dry run a second time after consuming the token and immediately before the effect, so a commit that landed in between (even one that did not take the lock) voids the execution (the token is spent, nothing is written). Those lab commits do NOT require an operator key: owner decision 3 covers the signed Fundamentals panel route, and requiring an operator for platform-computed lab commits is a further owner decision (proposed: yes before any lab commit is treated as evidence). (L1) `authz.sqlite` (and its -wal/-shm files) is created 0600 and the authz directories 0700. (D1) A JSON integer of more than 4300 digits is a 400. (D2) The listen backlog is 128. ML consumption of signed external signals is NOT implemented. Evidence: `tests/test_signedtoken_hardening.py`, `tests/test_verify_signedtoken_unit.py`, `tests/test_verify_signedtoken_http.py`.
* **Signed-authorisation route: round 3 (S15.2.28, In progress).** (A1b) An audit entry that names a signing key id which is not in the keyring is a verification FAILURE, unless a rotation record accounts for it: when the active key changes while the previous key is still in the keyring, the next audit append first writes a `key_rotation` entry (`retired=<old>;active=<new>`) signed by the NEW key, and only then may the old key be removed from the keyring (entries of a retired key are then counted as `unverifiable_macs`, still bound by the chain; an entry naming the retired key AFTER its rotation record fails). So rotate in this order: add the new key, make it active, use the route once, then delete the old key. Removing the old key before the first use leaves a history under an unknown key id, which `verify` reports as a failure. (L2) Every file the route creates (panel records, `audit.lock`, `locks/*.lock`, the store) is created 0600 with `os.open` and a mode, whatever the umask, and loose files and directories are tightened to 0600 / 0700 when the route is first used after a start. (Lockout trade-off) The lockout counts refusals per SOURCE address: every loopback client, and every client behind a reverse proxy, shares one source, so ten wrong keys from any of them lock that source out (even for a valid key) for 2 s, doubling to a 900 s cap; an attacker who can reach the server can therefore deny service to the operators sharing the source. `X-Forwarded-For` is ignored by default (a client can write it). Set `QUANT_TRUSTED_PROXIES` (comma-separated proxy IP addresses) and, only for requests whose TCP peer is in that list, the source becomes the rightmost forwarded address that is not itself a trusted proxy (`reqctx.resolve_source`); entries that are not IP addresses are ignored. Residual items, stated plainly: (1) tampering with the audit file after startup closes `authorise` and `execute` only when `GET /api/signalroute/audit` is called (the chain is verified at first use and on that call, never per request); (2) a garbage line appended to the log makes the next append fail, and every operation then answers 503 `audit_unavailable`; repair by restoring the file from a backup that matches a recorded head and calling `/audit` (the startup result is refreshed by that call); (3) the Alpha Lab and ML Lab ledger `commit` actions need no operator (an owner decision is pending), and they take the lock and write the signed audit entry only when the route is configured (operators file and keyring present): on an unconfigured route they commit with neither lock nor audit entry; (4) ML consumption of signed external signals is NOT implemented. Evidence: `tests/test_signedtoken_round3.py`, `tests/test_verify_signedtoken_round2_http.py`.
* **What a hand-off fingerprints.** `sender_fingerprint` is a 53-bit non-cryptographic label of the `{path, body}` of the request the SENDER actually posted (regime and execution studies now record the exact posted body; the fundamentals hand-off records the panel's SHA-256 and token); `request_fingerprint` is the SHA-256 prefix of the request the RECEIVER ran. Carried long texts travel as `#sha256:<hex>:<characters>` and are compared by content; a legacy `#len:N` marker is compared by length only and a same-length text is listed in `fields_unverifiable_length_only`. A hand-off's `expect.model_version` is compared with the density model that RAN (refused when `scenarios` is not `density_forecast`).
* **Empty rates book.** With `use_carry` off the expected return is zero and the cheapest book in risk and cost is to hold nothing: the rates analysis then says "EMPTY BOOK" in its reading, a warning block and `empty_book: true`, and its source banner says the curve is ASSUMED (not a known-truth world).
* Evidence: `tests/test_integration_handoffs.py`, `tests/test_webapp_integration_handoffs_browser.py`, `tests/test_verify_integration_*.py`.
