# Options and volatility lab (MASTER_SPEC section 16)

The lab extends the platform's existing options code (`src/derivatives/`, `src/assets/option_models.py`, the Options page) with 28 requirements. It sits under the results of the **Options** page as a card with six tabs (Surface, Rough volatility, Volatility strategies, Hedging, Model risk, Validation); its backend is `src/derivatives/{arbfree,roughvol,volstrat,hedging,modelrisk,pricing_validation}.py`, its API `src/webapp/options_lab_api.py` (`/api/optionslab/*`) and its page `src/webapp/static/options_lab.js`.

## What the evidence is, and is not

* **The platform holds no historical option quotes and no tick data.** Every option-based number below comes from (a) closed forms and exact simulations of a model, (b) the seeded synthetic option market of `src/derivatives/synthetic.py` (a stochastic-volatility-with-jumps world whose quotes carry a variance premium of 25% and a fixed skew **built in**), or (c) numbers typed into a request. Such results show that the code recovers what was put in, how estimators behave and how large errors are. **They say nothing about whether a market pays a variance premium, whether skew mean-reverts, or whether any strategy has an edge.**
* Underlying-only measures (realised volatility, cross-asset volatility, the daily-proxy Hurst estimate) can use the platform's bundled daily prices; they are labelled HISTORICAL and are noisy proxies.
* Every response carries `source` (`simulated`, `platform`, `user_file`) and warnings; the page shows both beside the result. The seeds are in the requests and in `scripts/run_options_studies.py`.
* Nothing here is marked verified: the tracker rows are *Implemented — unverified* until an independent pass.

## Reproducing the numbers

`python scripts/run_options_studies.py` writes `reports/options_studies.json` (about 45 s on one core; all seeds in the script); `--markdown` prints the block below from the committed JSON. A test regenerates the block and compares it with this file, and re-runs the quick studies against the JSON.

## Contents and mathematics

### Surfaces (S16.0.01 - S16.0.05, S16.0.11)

Total implied variance `w(k, T) = sigma^2 T` against `k = ln(K/F)`.

* **Arbitrage-constrained SVI** (`arbfree.fit_svi_arbfree`). `surface.fit_svi_slice` only *penalises* a negative butterfly density `g(k)`; the new fit imposes `g >= margin` on a grid, `w > 0`, Roger Lee's wing cap `b(1 +- rho) <= 2` and optionally `w(k) >= w_prev(k)` (calendar) as hard constraints (SLSQP from several starts), adds cutting planes wherever a grid four times denser than the solver's still shows a violation, and reports whether the constraints were met (`constraints_met`) instead of assuming it. `fit_svi_term_structure` fits expiries in order with the calendar floor.
* **SSVI** is `surface.SSVISurface` / `fit_ssvi` (reused). Gatheral and Jacquier's Theorem 4.1 (arXiv text read) says an SSVI surface is free of calendar-spread arbitrage **if and only if** `theta_t` is non-decreasing and `0 <= d(theta phi)/d theta <= (1 + sqrt(1 - rho^2)) phi / rho^2`. `surface.ssvi_arbitrage_free` checks only the lower half; `arbfree.ssvi_calendar_theorem` evaluates both and a test confirms the iff against brute force and finds a surface that passes the old check and is calendar-arbitrageable. The old function is left unchanged (backward compatibility); the discrepancy is recorded below.
* **eSSVI** (`arbfree.essvi_*`, `fit_essvi`): `w = (theta + rho psi k + sqrt((psi k + theta rho)^2 + theta^2 (1 - rho^2)))/2` with a slice-specific `rho`. The pairwise calendar conditions of Hendriks and Martini were read as **restated** in Mingone (2022) (necessary: `theta2 > theta1`, `psi2 >= psi1 max((1+rho1)/(1+rho2), (1-rho1)/(1-rho2))`, non-strict because identical `(rho, psi)` with a larger `theta` is arbitrage-free; sufficient: also `psi2 <= psi1 theta2/theta1`); the original paper was not read. They are compared with the surface itself (`check_essvi_conditions_numerically`) and agree: no sufficient pair was arbitrageable and no pair violating the necessary condition was free (table below). `fit_essvi` fits `(rho_i, psi_i)` slice by slice under the butterfly and calendar conditions against the previous slice; interpolation between slices is linear in total variance with no theorem claimed.
* **Diagnostics** (`arbfree.diagnose_surface`): `g(k)`, `w(k, T2) - w(k, T1)`, and in price space monotonicity, convexity, intrinsic bound and monotonicity in maturity of the forward-normalised call, each with the worst value and location. Checked on a grid only.
* **Local volatility** is `surface.local_volatility` (reused); `arbfree.dupire_forward_pde` solves `c_T = sigma_loc^2 (c_yy - c_y)/2` (Crank-Nicolson after two implicit steps, graded time grid) and must reprice the surface: it does, to the errors in the table, at about second order.
* **Risk-neutral density**: from a surface (`surface.risk_neutral_density`, reused: integrates to one with forward mean for an arbitrage-free slice and goes negative for the Gatheral-Jacquier example) and from quotes (`arbfree.breeden_litzenberger`, second difference in the strike, which turns price noise `e` into density noise `e / dK^2`: two parts in ten thousand of noise on prices of order one produce more than twenty negative "probabilities" on a 401-strike grid).

### Rough volatility, forward variance, vol-of-vol (S16.0.07 - S16.0.10)

* **Forward variance** `xi_0(t) = dW/dt` of the model-free total variance `W(T) = -2 E ln(S_T/F) = 2 int OTM/K^2 dK` (`roughvol.model_free_total_variance`, `forward_variance_curve`); a falling `W` is a negative forward variance (calendar arbitrage) and is reported, not repaired silently.
* **Rough Bergomi**: `V_t = xi_0(t) exp(eta W~_t - eta^2 t^{2H}/2)`, `W~` the Riemann-Liouville process. The joint Gaussian vector `(W~, W)` on the grid is simulated **exactly** by a Cholesky factor; `Cov(W~_s, W~_t) = 2H t^a s^{a+1}/(a+1) 2F1(-a, 1; a+2; s/t)`, `a = H - 1/2` (derived here, checked against quadrature to 1e-7). Prices use the conditional Monte Carlo estimator that integrates the independent Brownian motion analytically, with a martingale correction; standard errors are reported. Checks: `E V_t = xi_0(t)`, eta -> 0 gives Black-Scholes at the integrated forward variance, H = 1/2 equals an independent Euler simulation of the lognormal-variance model, and the at-the-money skew scales like `T^{H - 1/2}` (table).
* **Rough Heston** (`roughvol.RoughHeston`): the characteristic function by the Adams predictor-corrector scheme for the fractional Riccati equation, prices by the Lewis integral. At `alpha = 1` it equals `levy.Heston.cf` (second-order convergence); `h(-i) = 0` (martingale); the mean variance `theta + (V0 - theta) E_alpha(-lam t^alpha)` (Mittag-Leffler) agrees with `E ln S_T = -1/2 int E V` read independently off the Riccati solution.
* **Vol-of-vol**: implied (`vol_of_vol_from_smile`: `sigma(k) = alpha + rho nu k/2 + (2 - 3 rho^2) nu^2 k^2/(12 alpha)`, the expansion of Hagan's formula for beta = 1 checked against `pricing.sabr_vol`, so `nu^2 = 3 alpha c + 6 s^2`); it is the lognormal-SV vol-of-vol that reproduces the smile and, for a Heston smile, is *below* `xi/(2 sqrt(v0))`: model dependent. Realised (`realised_vol_of_vol`): from non-overlapping windows of realised variance with the sampling noise of squared returns (`4/window` in the variance of the difference) and the window-smoothing (`3/2` for a Brownian log-variance) removed; a bootstrap interval is optional. `estimate_hurst` is the increment-scaling regression and is **biased towards zero by measurement noise** (table): a small Hurst exponent from daily realised-variance proxies is not evidence of rough volatility.

### Variance, volatility swaps and the variance risk premium (S16.0.12 - S16.0.14)

* `surface.variance_swap_strike` / `vix_style_index` (reused, tested) and `volstrat.replication_bracket`: the strip's truncation is separated (the omitted wings contribute a non-negative amount, so the strip alone is a lower estimate; flat-wing extrapolation at the outermost implied volatility is reported beside it). Checks: flat Black-Scholes (`sigma^2`), Merton (closed form `2 (omega - k_1)` for any Levy model), and the VIX-style index of the synthetic market against the log-contract of its own surface.
* **Heston swaps are exact**: `E exp(-s int v)` is derived from the Riccati equations (checked against ODE integration and Monte Carlo), the variance strike is its first moment and the **volatility-swap strike** `E sqrt(RV)` follows from `sqrt(x) = (2 sqrt(pi))^{-1} int (1 - e^{-sx}) s^{-3/2} ds`; Brockhaus-Long's second-order approximation is reported with its error (table). `variance_swap_value` marks a seasoned swap.
* **Variance risk premium** (`volstrat.vrp_estimates`): ex post (implied minus the realised variance of the following window), ex ante (against a point-in-time HAR-RV forecast refitted only on windows that have ended) and trailing, with Newey-West and block-bootstrap inference. On simulated worlds the estimator recovers the premium put in; the **HAC interval under-covers** at about 83% (Wilson 66-93%) and the 5% test rejects a zero premium in 17% of null worlds: overlapping 21-day windows make the standard error too small in samples of 1500 days. No implied-variance history of a real market is on the platform.

### Strategies and cross-asset volatility (S16.0.15 - S16.0.18)

`volstrat.smile_signals` (constant-maturity ATM volatilities, term slope, forward volatility, 25-delta-like risk reversal and butterfly) are computed from one date's chain; `SignalTimed` trades an **existing** strategy (`RiskReversal`, `CalendarSpread`) only while an expanding-window z-score (strictly past values) is on one side of a threshold, and `signal_predictiveness` regresses a forward change on the z-score with a HAC error. The synthetic surface has fixed skew parameters, so skew moves only through the variance level: the numbers are a test of the machinery. `dispersion_study` repeats the existing dispersion backtest across worlds with and without an implied-correlation premium. `vol_panel`, `lead_lag` (circular block bootstrap band) and `connectedness` (Diebold-Yilmaz generalised FEVD) quantify cross-asset volatility relations as associations.

### Hedging (S16.0.19 - S16.0.22)

* **Static** (`hedging.solve_neutral`, `static_hedge_errors`): `M q = -g` neutralises delta, gamma, vega to round-off; the revaluation error under a joint shock is second order for delta, at least third for delta-gamma (pure spot shocks), and second order for delta-gamma-vega once vanna and volga matter (table).
* **Dynamic** (`dynamic_hedge_study`) in a flat implied-volatility model whose options are not arbitrage-free with each other: in a constant-volatility world the self-financing hedge has mean error 0 and error std falling like `1/sqrt(dates)`; with volatility moving, vega hedging removes most of the error and gamma hedging with a long-dated option *adds* vega risk (table). Costs are charged on value traded; the exact cost identity is tested; a no-trade tolerance trades less at the price of a wider spread of outcomes.
* **Cost-aware hedging** reuses `derivatives.costs` (Leland, Whalley-Wilmott, Davis-Panas-Zariphopoulou), already exposed on the Options page; this lab adds the comparison route and tests.
* **Deep hedging** is `derivatives.deep_hedging` (reused), trained as a job on the same paths as the classical rules.
* **Reinforcement learning** (`HedgeMDP`): a finite MDP on a spot grid; tabular Q-learning from sampled transitions is compared with exact dynamic programming on the same MDP (measured, three seeds, 8 dates x 33 nodes x 9 holdings: at the API defaults of 200 rounds x 2000 samples the learned policy gives up 53% to 118% of the optimal start-state value; at 250 x 3000 it gives up 17% to 21% and agrees with the optimal policy on about 63% of states, its own value estimate being 21% to 26% too optimistic; with 8 times the samples per round (250 x 24000) the shortfall is 2% to 3%, still with 12% of the states disagreeing: see the sample-budget table below) and both are evaluated on continuous paths against the Black-Scholes delta hedge. It is a toy: coarse grid, one asset, constant volatility.

### Model risk and attribution (S16.0.23 - S16.0.27)

* **Calibration stability** (`modelrisk.calibration_stability`): parametric bootstrap of simulated quotes, dispersion of parameters and of a price outside the quoted range, Jacobian condition number, least-squares standard errors beside the bootstrap, and multi-start dispersion.
* **Pricing model disagreement** reuses the platform's pricing rows (`assets.option_models`): range, half-range reserve, and the excess over the same models' range on the vanilla. The output also carries the Monte Carlo standard error of the range (root sum of squares of the two extreme models' standard errors), the range over that error and a flag `range_distinguishable_from_mc_noise` (range > 2 standard errors); when it is false a warning says the range is simulation noise at that path count. Pricing every model on the same seed does NOT make a difference less noisy than a level (measured over 8 seeds at 6000 paths: sd of the difference 0.0493, sd of the level 0.0484, ratio 1.02); an earlier version of this note claimed the opposite and was removed.
* **Joint scenarios**: full revaluation cube over spot, parallel volatility and rate shocks with sticky-strike or sticky-delta volatility, and a correlated Monte Carlo (Gaussian or Student) against the delta-gamma-vega-rho-theta Taylor line and the delta-normal figure. All shock parameters are HYPOTHETICAL unless the request says where they were estimated.
* **Martingale optimal transport bounds** (`mot_bounds`): the two-date linear programme over martingale couplings of two discretised marginals (the construction preserves convex order by working with call functions and their convex minorant), the dual super-hedge read from the multipliers, and strong duality as a test. Identities that must hold hold: `E(Y - X)^2 = Var Y - Var X` for every coupling, the bounds of a payoff of one date collapse to its value, and an explicit martingale model lies inside.
* **P&L attribution** (`pnl_attribution`): delta, gamma, vega, volga, vanna, theta, rho, carry, costs and an unexplained residual (never forced to zero).

### Validation (S16.0.28)

`pricing_validation.run_validation` runs 26 checks (analytical solutions against independent quadrature/finite differences/another algorithm, no-arbitrage on three models, limiting cases, convergence orders, a positive control that must fail on a known bad smile). **No published numerical benchmark table was reproduced**: none was checked against its source.

## Numbers

<!-- numbers:begin -->
**Arbitrage-constrained SVI on the Gatheral-Jacquier example (SIMULATED data from the published parameters; T = 1, 41 quotes, k in [-1.5, 1.5])**

| quantity | value |
|---|---|
| minimum of g(k) of the true slice | -0.03286 at k = 0.88 |
| penalty fit (`surface.fit_svi_slice`): rmse in vol, minimum g on a dense grid | 0.004454, -0.01415 |
| hard-constrained fit: rmse in vol, minimum g on a dense grid | 0.006289, 5.2e-07 |
| constraints met; active | yes; butterfly g(k) >= 0 |

**eSSVI pairwise calendar conditions against brute force (4000 random slice pairs, seed 0)**

| count | value |
|---|---|
| pairs passing the SUFFICIENT test; of which arbitrageable | 152; 0 |
| pairs violating the NECESSARY test; of which arbitrage-free | 3156; 0 |
| pairs passing the necessary but not the sufficient test that are arbitrage-free | 509 of 844 |

**Dupire forward PDE with the local volatility of an SSVI surface (largest price error per unit forward, |ln K/F| <= 1.5)**

| grid (space x time) | error |
|---|---|
| 301x60 | 0.0002493 |
| 701x200 | 6.713e-05 |
| 1201x400 | 3.148e-05 |

**Rough Bergomi: log-log slope of the at-the-money skew against maturity (eta 1.5, rho -0.7, 150,000 paths, 100 dates, seed 1)**

| H | observed slope | theory H - 1/2 |
|---|---|---|
| 0.1 | -0.3536 | -0.4 |
| 0.3 | -0.1863 | -0.2 |
| 0.5 | 0.01232 | 0 |

**Rough Heston: ratio of the ATM skew at T = 0.25 to that at T = 1 (nu 0.35, rho -0.7)**

| H | ratio | power-law 4^(1/2 - H) |
|---|---|---|
| 0.1 | 2.211 | 1.741 |
| 0.5 | 1.303 | 1 |

**Rough Heston at H = 1/2 against Heston: largest price difference by number of scheme steps**

| steps | difference |
|---|---|
| 50 | 1.526e-05 |
| 100 | 3.727e-06 |
| 200 | 9.212e-07 |
| 400 | 2.29e-07 |

**Hurst estimator on exact fractional Brownian motion (8 seeds, 1500 points)**

| true H | mean estimate | sd |
|---|---|---|
| 0.1 | 0.1022 | 0.009945 |
| 0.3 | 0.3022 | 0.01583 |
| 0.5 | 0.5015 | 0.01948 |

**The same estimator when the log-volatility proxy carries measurement noise (true H = 0.3)**

| noise sd (increment sd = 1) | estimate |
|---|---|
| 0.0 | 0.277 |
| 0.5 | 0.22 |
| 1.0 | 0.1417 |
| 2.0 | 0.06146 |

**Implied vol-of-vol of a Heston smile (xi 0.5, v0 0.04, T = 0.05)**: lognormal-SV equivalent nu = 1.009, rho = -0.7931 (true -0.7); xi / (2 sqrt(v0)) = 1.25.

**Heston swaps (T 0.5, v0 0.04, kappa 2, theta 0.05, xi 0.6; Monte Carlo with exact CIR transitions, 400,000 paths, seed 0)**

| quantity | closed form / Laplace | Monte Carlo |
|---|---|---|
| variance strike | 0.0436788 | 0.0436985 |
| volatility-swap strike | 0.194152 | 0.194202 (s.e. 0.00012) |
| variance of realised variance | 0.0012808 | 0.0012825 |
| Brockhaus-Long approximation (error) | 0.191457 (-0.00269) | |

**Variance risk premium estimators (30 simulated worlds of 1500 days, premium 0.01 put in, 21-day horizon)**

| quantity | value |
|---|---|
| mean ex post estimate (sd across worlds) | 0.009907 (0.002677) |
| coverage of the HAC 95% interval (Wilson) | 0.8333 (0.6644-0.9266) |
| rejection rate of the 5% test when the premium is 0 (Wilson) | 0.1667 (0.07336-0.3356) |

**Dispersion study (12 worlds, 10 components, 1260 days, cost 0.5 vol point; P&L per unit of index vega in volatility units)**

| implied-correlation premium | mean P&L before cost (s.e.) | after cost | worlds significant at 5% (Wilson) | recovered premium |
|---|---|---|---|---|
| null | 0.001005 (0.00069) | -0.008995 | 0 (0-0.24) | -0.01027 |
| 0.10 | 0.02108 (0.0011) | 0.01108 | 1 (0.76-1) | 0.08973 |

**Signals of the synthetic market (300 days, quotes every 2 days, built-in variance premium 0.25, seed 3): does a signal's z-score predict its own change over the next 10 quote dates (HAC t-statistic)**

| signal | slope | t | n |
|---|---|---|---|
| rr | -0.004954 | -1.74 | 100 |
| term_slope | -0.004195 | -2.226 | 100 |
| atm_front | -0.01509 | -1.727 | 100 |

| simulated backtest (platform option backtester) | total return | Sharpe | trades | costs |
|---|---|---|---|---|
| risk reversal untimed | 0.0006779 | 2.435 | 189 | 47.5 |
| risk reversal rr timed | 0.0002685 | 1.315 | 50 | 25.7 |
| calendar untimed | 2.396e-05 | 0.1073 | 60 | 39 |
| calendar slope timed | -4.64e-05 | -1.019 | 36 | 23.4 |

**Static hedges: observed order of the full-revaluation error in the shock size**

| hedge | pure spot shocks | spot and volatility shocks |
|---|---|---|
| delta | 2 | 1.21 |
| delta gamma | 4.01 | 1 |
| delta gamma vega | 3.07 | 1.98 |

**Dynamic hedging of a sold 3-month call for one month (8000 paths, seed 7; error in units of the initial option price)**

| world | hedge | mean | std | cost paid |
|---|---|---|---|---|
| constant vol 21 dates | delta | 0.0002967 | 0.04918 | 0 |
| constant vol 21 dates | delta gamma | 1.497e-05 | 0.0008114 | 0 |
| constant vol 21 dates | delta gamma vega | 1.637e-05 | 0.0007812 | 0 |
| constant vol 84 dates | delta | 0.0001718 | 0.02446 | 0 |
| constant vol 84 dates | delta gamma | -6.488e-07 | 0.0002101 | 0 |
| constant vol 84 dates | delta gamma vega | -5.974e-07 | 0.0001987 | 0 |
| stochastic vol | delta | -0.01856 | 0.1635 | 0 |
| stochastic vol | delta gamma | 0.01893 | 0.1995 | 0 |
| stochastic vol | delta gamma vega | 0.02913 | 0.01519 | 0 |
| stochastic vol 10bp costs | delta | -0.06366 | 0.1611 | 0.04507 |
| stochastic vol 10bp costs | delta gamma | -0.02691 | 0.2049 | 0.04581 |
| stochastic vol 10bp costs | delta gamma vega | -0.04537 | 0.01732 | 0.07444 |
| stochastic vol 10bp costs tolerance 0.4 | delta | -0.04927 | 0.2044 | 0.02814 |
| stochastic vol 10bp costs tolerance 0.4 | delta gamma | -0.01547 | 0.1965 | 0.03382 |
| stochastic vol 10bp costs tolerance 0.4 | delta gamma vega | -0.02818 | 0.04179 | 0.05564 |

**Tabular Q-learning against dynamic programming on the same hedging MDP (8 dates, 33 nodes, 9 holdings, cost 20 bp, seed 2; evaluation on 30,000 continuous paths)**

| rule | mean | std | certainty equivalent | cost |
|---|---|---|---|---|
| dp | -0.0791 | 0.3386 | -0.1388 | 0.07931 |
| q learning | -0.08126 | 0.421 | -0.1774 | 0.08205 |
| delta | -0.09265 | 0.2998 | -0.1403 | 0.09292 |
| no hedge | 0.003096 | 1.564 | -3.196 | 0 |

Value at the start state: dynamic programming -0.6127; the learner's OWN estimate -0.4516 (optimistic by 0.161, i.e. 26.3% of the optimum); the policies agree on 0.624 of all states.

**Q-learning against dynamic programming as the sample budget grows (same MDP, three seeds per row: 2, 3, 4; V_dp = -0.6127)**

Relative regret is (V_dp - V_policy) / |V_dp| at the start state with the learned policy evaluated exactly on the MDP; estimate error is the learner's own start-state value over |V_dp|, positive when optimistic.

| setting | rounds x samples | relative regret (3 seeds) | estimate error (3 seeds) | policy agreement (3 seeds) |
|---|---|---|---|---|
| API default | 200 x 2000 | 1.18, 0.526, 0.614 | 0.467, 0.441, 0.524 | 0.508, 0.545, 0.517 |
| study setting | 250 x 3000 | 0.208, 0.165, 0.199 | 0.263, 0.211, 0.247 | 0.624, 0.638, 0.627 |
| 4 x samples per round | 250 x 12000 | 0.101, 0.0389, 0.0471 | 0.0227, 0.0377, 0.0767 | 0.812, 0.822, 0.801 |
| 8 x samples per round | 250 x 24000 | 0.0167, 0.0304, 0.0221 | -0.0208, 0.0239, 0.000415 | 0.875, 0.88, 0.875 |

**Martingale optimal transport bounds (sigma 0.2 to T1 = 0.25; the second marginal is that of independent increments of volatility 0.25 to T2 = 1; forward 1)**

| payoff, grid | lower | upper | independent-increment model |
|---|---|---|---|
| forward-start call, n = 41 | 0.07158 | 0.119 | 0.09948 |
| forward-start call, n = 81 | 0.07192 | 0.1193 | 0.09948 |
| (Y - X)^2, n = 61 | 0.065154837 | 0.065154837 | Var Y - Var X = 0.065154837 |

**Calibration stability of Merton on simulated quotes (noise 0.002, 40 bootstrap re-calibrations, seed 3)**

| parameter | true | fitted | least-squares s.e. | bootstrap sd | ratio |
|---|---|---|---|---|---|
| sigma | 0.15 | 0.1506 | 0.00116 | 0.00117 | 1.01 |
| lam | 0.6 | 0.5857 | 0.036 | 0.0364 | 1.01 |
| mu_j | -0.08 | -0.07987 | 0.00227 | 0.00211 | 0.929 |
| sigma_j | 0.12 | 0.1207 | 0.00179 | 0.00198 | 1.11 |

Jacobian condition number 97.72; relative s.d. of a price at k = 0.45 (outside the quoted range) 0.0239; of 8 random starts 0.5 reached the best fit (rmse 0.001886), the worst ended at 0.01559.

**Short 10-lot straddle, 20 days, hypothetical joint distribution (spot vol 0.2, vol of vol 0.5, correlation -0.7; 20,000 draws): loss measures (positive = loss)**

| method | VaR 95% | ES 95% | VaR 99% | ES 99% | rmse against full revaluation |
|---|---|---|---|---|---|
| full revaluation | 45.48 | 62.4 | 73.89 | 87.33 | 0 |
| delta-gamma-vega-rho-theta | 61.41 | 89.62 | 109.3 | 135.6 | 20.5 |
| delta-normal | 33.17 | 45.53 | 53.12 | 63.36 | 33.25 |

**P&L attribution residual when every shock is halved (time step quartered)**

| scale | actual P&L | unexplained | share of the components |
|---|---|---|---|
| 1.0 | -2.557 | 0.01182 | 0.00311 |
| 0.5 | -1.266 | 0.001747 | 0.000976 |
| 0.25 | -0.6294 | 0.0003092 | 0.000357 |

Residual ratios on halving: 6.77, 5.65 (8 would be a pure third-order remainder; the rate moves with the shock scale here, and the omitted dS dr cross term is second order: with the rate held fixed the ratios are about 11 and 10).

**Pricing validation suite**: 26 of 26 checks passed.
<!-- numbers:end -->

## Findings that disagree with a first expectation (kept)

* `pricing.heston_price` with the old fixed Gil-Pelaez cut-off `upper = 200` returned a NEGATIVE call (-0.00216 against a true 5.8e-11 at T = 0.02, xi = 1, rho = -0.9, K = 110; wrong by 0.7% at xi = 2, T = 1) with no warning, and `heston_calibrate` inherited it. Fixed: the default is now adaptive (windows of doubling length until two successive windows add less than 1e-11 S), a non-converged integral or a price outside the static no-arbitrage bounds raises `ValueError`, and an explicit `upper` keeps the legacy fixed cut-off with the bounds check. Checked against an independent COS pricer (`tests/test_options_round3_fixes.py`) and the adaptive Lewis path to 1e-8; legitimate parameters changed by less than 5e-8 against the old function.
* The deep-hedging training objective did not improve over 60 iterations (certainty equivalent -0.572 -> -0.587, batch noise): the network stays near its starting band/delta rule. The response now reports `training` (first and last window means, change, `improved`) and a warning when it did not improve, and carries the benchmark-policy label (`hedging.deep`, `validation_status`) that the page shows as a banner. This is a preserved negative result, not a fix.
* The penalty fit of the existing code does **not** remove the butterfly arbitrage of the Gatheral-Jacquier smile (minimum g about -0.014 on a dense grid); the hard-constrained fit does, at a cost of two tenths of a volatility point.
* `surface.ssvi_arbitrage_free` omits the upper bound of the calendar theorem; a surface exists that passes it and is calendar-arbitrageable (tested). Not changed, for compatibility.
* Gamma hedging alone can *raise* the hedging error when volatility moves (long-dated hedge option adds vega); delta-gamma-vega cuts it by about 90%.
* The HAC standard error for overlapping-window premia is over-confident (coverage 83%, false-positive rate 17% at 5%). One mechanism, derived and checked in the independent verification (`tests/test_verify_options_volstrat.py`): the mean of the last `h` independent draws is a moving average of order `h - 1` whose long-run variance is exactly `sigma^2`, but the Bartlett estimator with `h - 1` lags has expectation `(2/3) sigma^2` (the triangular weights `1 - j/h` shrink every autocovariance), so the standard error is about 18% too small and a nominal 95% interval covers about 91% before any small-sample effect. The study's coverage (83%) is lower than this 91% calculation; the remaining gap was not decomposed here (finite-sample effects and the HAR forecast error are candidates, not established). A block bootstrap is reported beside the HAC interval.
* The percentile bootstrap of the connectedness index lies above its near-zero point estimate for independent series (a non-negative statistic): read its upper edge.
* Taylor-gamma loss measures *overstate* the tail of a short straddle against full revaluation while delta-normal understates it (table); the Taylor line lacks volga and vanna terms.
* The implied vol-of-vol of a Heston smile depends on the model used to read it.
* The P&L residual falls by 5.6 to 6.8 when every shock is halved, not 8 (a pure third-order remainder). The cause is the omitted `dS dr` cross term between the spot and the rate, which is second order in the shocks: the Greeks are taken at the start rate, so the rate effect at the end state is not the linear `rho dr` term. Charm and the vega-theta cross terms are third order and do not explain it. With the rate held fixed the ratios are about 11 and 10 (checked in `tests/test_verify_options_modelrisk.py`).

## Limitations

See the catalogue returned by `/api/optionslab/catalog` (shown on the page): simulated data only; Monte Carlo and scheme errors; rough Heston instability at high frequencies; toy RL MDP; deep hedging trained on constant volatility; MOT bounds depend on the grid and the Black-Scholes marginals; hypothetical scenario distributions; attribution Taylor residual; eSSVI interpolation; grid-only arbitrage checks; legacy functions left unchanged.

## References and what was read

Recorded with their verification status in `RESEARCH_REGISTRY.md` (rows OV1-OV16) and in the catalogue. Read in text: Gatheral and Jacquier 2014 (arXiv:1204.0646: SSVI definition, Theorems 4.1 and 4.2, Lee's wing condition, Example 3.1) and Mingone 2022 (arXiv:2204.00312: the eSSVI parametrisation and the restated Hendriks-Martini conditions). Bibliographic records verified by search at abstract level: Bayer-Friz-Gatheral, El Euch-Rosenbaum, Beiglboeck-Henry-Labordere-Penkner, Kolm-Ritter, Buehler et al., Diebold-Yilmaz, Corsi, Hendriks-Martini. Others are standard results re-derived and tested here (Dupire, Breeden-Litzenberger, Newey-West, Brockhaus-Long). No paper's published numbers were reproduced.
