# Liquidity contagion and systemic risk (MASTER_SPEC section 12)

Code: `src/systemic/` (`measures.py`, `liquidity.py`, `stress.py`, `firesale.py`, `funding.py`, `clearing.py`, `agents.py`, `scenario.py`). API: `src/webapp/systemic_api.py` (`/api/systemic/*`). UI: `src/webapp/static/systemic.js`,
a card mounted under the results of the **Scenarios** page (hook in `scenarios.js`). Tests: `tests/test_systemic_*.py` and `tests/test_webapp_systemic_browser.py`. Numbers below: `python scripts/run_systemic_studies.py` (seeded).

> **A simulated systemic cascade illustrates a mechanism. It is not a prediction.** Nothing here is calibrated to a market; the platform holds no market depth, haircut, margin schedule, funding, balance-sheet or
> bid/ask data. Every parameter of the integration scenario is labelled `calibrated` (with evidence) or `hypothetical`, and a hypothetical outcome is refused as a forecast.

## What was reused and what is new

| Row | Reused (verified here against a closed form) | New |
|---|---|---|
| S12.0.20 liquidation horizon | `src/algo/liquidation.liquidation_horizon` (bisection): **verified correct** against the exact piecewise-linear inverse on 300 random books (largest relative gap 5.5e-14) and against an independent bisection | `horizon_exact`, `horizon_with_limits` (per-position participation limits, stressed volume, impact budget), `compare_with_existing_horizon` |
| S12.0.16 / S12.0.05 liquidity | `src/algo/liquidation.liquidation_profile` (spread, temporary and permanent impact) prices the endogenous cost | `lvar_exogenous` (Bangia et al.), `lvar_endogenous` (cost + timing risk of the schedule), `liquidation_schedule` |
| S12.0.07 / .08 / .15 margin and liquidation | the event engine through `src/execution_sim/scenarios.margin_liquidation`: its margin-call price equals `funding.margin_call_price` to 1e-9 for three parameter sets | `collateral_state`, `forced_liquidation`, the funding / market decomposition |
| S12.0.09 cash-flow stress | `src/cashflow/redemption.redemption_cost` (identical numbers in `redemption_event`) | `cashflow_waterfall` with its accounting identities |
| S12.0.17 correlation under stress | `src/portfolio/cov_advanced.regime_mixture_covariance` | truncation null, copula tails, Forbes–Rigobon, fire-sale induced covariance |
| S12.0.12–.14 measures, S12.0.15, S12.0.01–.03, .06, .10, .11, .18, .19 | — | everything in `src/systemic/` |
| S12.0.21 integration | the components above | `scenario.run`, the parameter registry and the claim ladder |

## 1. Risk measures (`measures.py`)

Returns convention: a loss is a negative return; `q` is the lower-tail probability.

* **CoVaR / DeltaCoVaR** (Adrian and Brunnermeier 2016): `P(Y <= CoVaR_q | X = VaR_q(X)) = q`, `DeltaCoVaR = CoVaR(X at VaR) - CoVaR(X at median)`. Estimators: linear quantile regression `Q_q(Y|X) = a + bX`
  (an exact linear programme, HiGHS; checked against `statsmodels` and by the sub-gradient optimality of the check loss) with `DeltaCoVaR = b (VaR_q(X) - median(X))`; empirical conditional quantiles
  in a rank band around the conditioning level or beyond it. **The "X at its VaR" and "X beyond its VaR" events give different numbers** (the second averages over more extreme X): both are reported and not interchangeable.
  Closed forms: bivariate normal `CoVaR = mu_y + sd_y z_q (rho + sqrt(1 - rho^2))`, `DeltaCoVaR = rho sd_y z_q`; bivariate Student t (conditional law t with nu+1 degrees of freedom, scale `sd_y sqrt((nu+z^2)(1-rho^2)/(nu+1))`).
  *Negative result:* in a fat-tailed world the conditional quantile is not linear in x, and the quantile regression **understates DeltaCoVaR by 68%** (table below). Rolling CoVaR is point in time (checked by rewriting the future).
  CoVaR is an *association* between tail returns, not a causal effect of one institution on the system.
* **MES** (Acharya et al. 2017): `MES = -E[R_i | R_m <= VaR_q(R_m)]`; normal `-mu + rho sd phi(z_q)/q`; Student t `E[Z; Z <= c] = -f_nu(c)(nu + c^2)/(nu - 1)`; bootstrap standard errors.
* **SRISK** (Brownlees and Engle 2017): `SRISK = k D - (1-k) W (1 - LRMES)`; the aggregate sums the *positive* parts (a surplus is not netted). `LRMES` here is the iid-return value: exact for normal log returns
  (`-E[exp(R_i) - 1 | R_m <= log(1 - C)]` in closed form), by simulation (the paper's equation (3)), or the paper's static approximation (4). **Equation (4) is the expected h-period LOG loss: in our check it exceeds the exact arithmetic LRMES (0.521 against 0.398)**.
  This is CONSISTENT with the paper (ESRB WP 37), which says formula (4) "has a negative approximation error and should be used for short horizon prediction only": with error = exact - approximation, a negative error means the approximation is
  too high. An overstated LRMES overstates SRISK, i.e. it errs on the conservative side; the effect grows with the horizon. Because (4) is a log-loss expectation it can exceed 1 (e.g. 1.38 for sd 3%, rho 0.9, one day); the SRISK route then CAPS the arithmetic LRMES at 1 and says so (`lrmes_capped`, a warning on the reply): the cap makes SRISK smaller than the uncapped formula would give. (An earlier draft of these docs called this a discrepancy with the paper: it was a misreading of the sign.) The inputs (market capitalisation, debt, `k`, the 40% decline) are **user-supplied**: the platform's fundamentals store holds `total_debt`
  (`src/fundamentals/metrics.py`) but no point-in-time market-capitalisation feed is wired to this card, so the row is "where the inputs are available" and they are typed in.

## 2. Liquidity-adjusted VaR / ES and the liquidation horizon (`liquidity.py`)

* **Exogenous (Bangia et al. 1999):** `LVaR = VaR + sum_i (|V_i|/2)(mu_i + k sd_i)` for relative spreads with mean `mu_i` and sd `sd_i`, `k` the spread's own quantile (default the normal `z_alpha`); summing treats spreads as
  perfectly correlated, `spread_correlation` < 1 is an assumption that lowers the dispersion part. `LES` is `ES + ES of the spread cost` and is labelled an **upper bound** (two tail expectations are added).
* **Endogenous:** the book is sold at a constant participation rate; cost from the platform's liquidation profile (spread, power-law temporary impact `eta sigma (q/V)^beta`, permanent impact) and timing risk
  `z sqrt(sum_t r_t' Sigma r_t)` with `r_t` the value still held after day `t` (checked against the Almgren–Chriss variance `sigma^2 sum x_k^2`). A volume haircut is a *stress assumption*.
* **Horizon:** `F(t) = sum_i min(x_i, r_i t)` is piecewise linear; the days to raise a share of gross value are its exact inverse. With limits: participation `p_i`, volume `(1 - h) ADV_i`, and an impact budget that caps
  `p` so that `spread/2 + eta sigma p^beta` equals the budget exactly (a budget below the half-spread makes the position unsellable: infinite horizon, reported). **Gap found in the existing function (not changed):** `liquidation_horizon` does not validate `participation` > 1
  (it accepts 500% of volume); the new functions refuse it. Its results on valid input are correct.

## 3. Reverse stress testing and correlation under stress (`stress.py`)

* **Reverse stress:** the minimum-Mahalanobis shock that produces a loss `L`. Linear exposures: `s* = -L Sigma w/(w' Sigma w)`, distance `L/sqrt(w' Sigma w)`, valid for singular `Sigma`; the numerical solver (SLSQP) agrees to 1e-7.
  Delta-gamma: stationary points `u = mu (I - mu H)^{-1} g` in whitened coordinates, `mu` from a scalar equation scanned between the poles `1/h_j`; the smallest-norm stationary point is the global minimum and agrees with the solver
  and with an independent ray search. Two defects were found and fixed: the first root scan used a coarse grid and missed the global minimum (ray-search test); the second, found by the independent verification, missed the root that lies
  *next to the pole* `1/h_min` when the linear exposure in the most concave direction is tiny (the root sits at a distance of order `g_p^2` from the pole, below floating-point spacing of `mu`; reported 2-30x too large for near delta-neutral
  short-gamma books). The scan now also works in the coordinate `t = 1 - mu h_p` in which the pole is exact (`den_k = ((h_p - h_k) + t h_k)/h_p`) on log-spaced grids from 1e-60 to 1e2 on both sides of every pole, rejects brackets that merely straddle another pole, and **the reply's headline is
  the smaller of the secular and solver solutions** (`selected` says which; `agreement` is their gap, 4e-16 on the frozen cases). If the solver does not converge (it still does not on uniform short-gamma books with a hedged delta, e.g. `G = -c I`, delta 1e-9) the secular solution is returned, `numeric` is null and `solver_converged` is false (an earlier version refused such requests although the secular solution existed); the refusal remains only when neither solution exists. With bounds on the shocks only the solver is available. Plausibility `P(chi2 >= d^2)` is a Gaussian statement: it says nothing about fat tails or regime changes.
* **Correlation under stress** separates three effects: (1) *selection bias*: conditioning on a tail of X lowers the measured correlation even when the correlation is constant (closed form
  `rho r/sqrt(rho^2 r^2 + 1 - rho^2)`, `r^2` the truncated variance ratio): 0.6 becomes 0.268 in the worst 5%; a "stress correlation" must be compared with this null, not with the unconditional value; (2) *tail dependence*: the Student t copula's joint
  tail is 1.4, 2.2 and 4.9 times the Gaussian's at 5%, 1% and 0.1% (computed by one-dimensional quadrature, accurate where `scipy`'s multivariate CDF is not); (3) *regime mixtures* (law of total covariance). The fire-sale channel is in section 4.

## 4. Fire sales, margin spirals, funding vs market liquidity (`firesale.py`, `funding.py`)

Model (a leverage-targeting mechanism in the spirit of Greenwood, Landier and Thesmar 2015, re-derived, not replicated): institution `i` with assets `A_i`, debt, leverage `L_i` and portfolio return `rho_i` sells `S_i = -(L_i - 1) A_i rho_i` (this restores its leverage
exactly; tested) pro rata over its holdings; the price impact of all sales is linear in the dollars sold over the market depth `D_j`. Total returns solve `r = r0 + B r` with `B = diag(1/D) W' diag((L-1)A) W`: the first round is `r0 + B r0`,
the fixed point `(I - B)^{-1} r0` is the limit of the rounds iff the spectral radius `rho(B) < 1` (the eigenvalues of `B` are real and non-negative; `B` and the institution spillover matrix share their non-zero spectrum).
Homogeneous case: `B = N V (1/m - 1)/D`, price `P = P^s (1 - B)/(1 - B P^s)`; two symmetric assets: common mode `c/(2D)`.

* **Nonlinear equilibrium** (exact revaluation, one-sided sales, insolvent institutions sell everything): the greatest fixed point of a map monotone while institutions are solvent. **Finding:** the nonlinear system
  loses its solvent clearing price at `B* = (P^s - (1 - m))/(P^s m)` — 0.939 for a 2% shock — *before* the linear spectral radius reaches 1; past it every holder is insolvent and the price falls to `P^s/(1 + P^s N V/D)`.
* **Margin spiral:** the round-by-round path converges geometrically with ratio `B P^s` when stable; margins that rise with the portfolio drop (funding channel) deepen the fall in a system whose constant-margin `B` is below one.
* **Funding vs market liquidity** (stylised reduced form, not Brunnermeier–Pedersen's model): a margin rise forces sales even with no price move, a thinner market does not; the two channels reinforce each other (positive interaction).
  `d ln B/d ln D = -1`, `d ln B/d ln m = -1/(1-m)` (checked by finite difference).
* **Endogenous impact:** if the amplification rises with the drop, `B(x) = B0 (1 + phi x)`, the total drop solves `B0 phi x^2 - (1 - B0) x + x0 = 0`; it exists only for `x0 <= (1-B0)^2/(4 B0 phi)`: a **tipping point** (iteration confirms divergence beyond it).
* **Induced covariance:** `(I-B)^{-1} Sigma0 (I-B)^{-T}`: uncorrelated fundamentals become correlated through common selling.
* **Collateral and forced liquidation:** call price `P* = D/((1-h)q)`; the sale restoring the constraint is `(D - (1-h)V)/(h - penalty)`, feasible only when the haircut exceeds the penalty; otherwise the lender's loss is reported.
* **Cash-flow waterfall:** cash first, then sales capped at `participation x (1 - haircut) x ADV` per position, at the platform's temporary-impact cost. `pro_rata` sells the same SHARE OF EACH POSITION'S VALUE (as `src/cashflow` does: equal dollars from equal positions) and a position whose daily capacity binds is capped, the rest being made up by the others (an earlier version sold a common share of the daily capacity instead, selling 1:2 from two equal positions with ADV 1:100); identities (demand = paid + shortfall, cash balance, assets conserved) are in every reply.

## 5. Interbank networks and counterparty exposure (`clearing.py`)

Eisenberg–Noe clearing by the fictitious default algorithm (waves of default; the greatest clearing vector), independently checked by the monotone iteration (200 random networks, agreement 1e-15). Uniqueness: a chain from every node to an outside
liability (spectral radius of the relative-liabilities matrix below one) or strictly positive endowments; a closed cycle with no outside assets has a continuum of clearing vectors (the greatest and least differ: shown). Rogers–Veraart bankruptcy costs `alpha`, `beta`
(closed form on a chain). **Glasserman–Young:** the proven inequality `sum_{j in D} w_j <= beta_i (x_i - w_i)` for contagion defaults is evaluated on a network (the paper's star example, reconstructed from its text, gives the thresholds 80 and the +5 change); it held on all 600 random networks, 284 of which had contagion defaults. Furfine's cascade and a DebtRank-style propagation (defined here, **not** checked against the paper) give counterparty exposure propagation.

## 6. Multi-agent liquidation simulation (`agents.py`)

Heterogeneous leverage, margins (initial, maintenance, target), sizes and portfolios from a seeded generator; agents under their maintenance level sell pro rata to the target margin; a market maker takes the other side. Conservation of units and cash holds to rounding error
(1e-16). The `clearing` mode reproduces the homogeneous closed form to 1e-9 and the aggregate solver on heterogeneous populations to 3e-13. **The `sequential` mode (sales at the prevailing price) differs and has no fixed sign:** it ends milder than clearing
for B = 0.75 and B = 1.07 and harsher for B = 2 (table). Prices do not recover and nobody is strategic.

## 7. The integration scenario (`scenario.py`)

Every parameter has a status. `calibrated` needs evidence with non-empty `source`, `data_window`, `method`, `error`; the record must be structured (`source`, `data_window`, `method` non-empty strings, `error` a non-empty string or a finite non-negative number: booleans and numbers in place of descriptions are refused); an incomplete record is *downgraded* to hypothetical and says so; the status is self-reported and is never checked against the data it cites; with `calibrate_from_platform` the platform's evidence is attached only to the platform's own estimate: a value you type that differs from it stays hypothetical (the reply lists `overridden_by_user`); the shock is hypothetical by construction; structural settings (counts, seed) are neither. The platform can calibrate volatility and correlation
from its bundled daily prices (with standard errors) and does so on request. `claim_level` is `hypothetical` whenever any outcome-driving parameter is hypothetical; even with all calibrated it is `calibrated_inputs`, a conditional simulation,
and `is_prediction` is always false. `require_calibrated` raises for a hypothetical scenario used as a forecast. The scenario runs the fire-sale, agent, collateral, liquidity and cash-flow components and the event-engine cross-check.

## Reproducible numbers

Generated by `python scripts/run_systemic_studies.py` (all seeded and simulated; a test compares this block with the script's output).

<!-- numbers:begin -->
| Study (seeded, simulated) | Result |
|---|---|
| CoVaR, bivariate normal (rho 0.6, sd 1% and 2%, q 5%): closed form CoVaR / DeltaCoVaR | -0.04606 / -0.01974 |
|   mean of 40 quantile-regression estimates (n = 1500 each): CoVaR / DeltaCoVaR (s.e. of the mean of DeltaCoVaR) | -0.04614 / -0.01997 (0.00021) |
| CoVaR, bivariate Student t (nu 3, rho 0.5, q 1%): closed form DeltaCoVaR / mean of 12 quantile-regression estimates / relative bias | -0.1102 / -0.03509 / -0.681 |
| Empirical CoVaR on 1.5 million normal draws: X near VaR (band) CoVaR / DeltaCoVaR | -0.04618 / -0.01999 |
| Empirical CoVaR when X is BEYOND its VaR: estimate / closed form | -0.05234 / -0.0522 |
| MES (normal, rho 0.7, sd_y 2%, q 5%): closed form / empirical (1.5 million draws) | 0.02888 / 0.02877 |
| MES (Student t, nu 4, rho 0.6, sd_y 2%, q 5%): closed form | 0.03843 |
| LRMES (sd 1.5% and 2%, rho 0.7, 126 days, 40% decline): exact / simulated (s.e.) / equation (4) of Brownlees-Engle | 0.3978 / 0.3969 (0.0017) / 0.5209 |
| SRISK, W 100, D 900, LRMES 0.5, k 8% | 26 |
| Correlation of a constant rho 0.6 in the worst 5% of X: closed form / sample (4 million draws) | 0.2685 / 0.2665 |
| Student t copula (rho 0.5, nu 4) joint tail probability against the Gaussian at q 5%, 1%, 0.1%; lower tail dependence | 1.39, 2.22, 4.86; 0.253 |
| Reverse stress (2 factors, loss 40,000): Mahalanobis distance, linear exposures / short-gamma secular solution / short-gamma numerical solver | 3.714 / 2.136 / 2.136 |
| Platform liquidation_horizon against the exact inverse, largest relative gap over 300 random books | 5.5e-14 |
| Homogeneous fire sale (10 holders, margin 25%, depth 4000, shock -5%): B / closed-form price / equilibrium solver price | 0.75 / 0.826087 / 0.826087 |
|   return: nonlinear / linear approximation r0/(1 - B) | -0.1739 / -0.2 |
|   solvency threshold B* for a 2% shock (the linear threshold is 1) | 0.9388 |
| Agents, depth 4000 (B = 0.75): clearing price / sequential price; insolvent holders (clearing, sequential) | 0.8261 / 0.8712; 0, 0 |
| Agents, depth 2800 (B = 1.07): clearing price / sequential price; insolvent holders (clearing, sequential) | 0.7093 / 0.7863; 10, 0 |
| Agents, depth 1500 (B = 2): clearing price / sequential price; insolvent holders (clearing, sequential) | 0.5816 / 0.4778; 10, 0 |
| 80 heterogeneous agents, 4 assets: largest price difference between the agent simulation and the aggregate solver; spectral radius; conservation errors (units, cash) | 3.0e-13; 0.569; 2.9e-16, 1.4e-16 |
| Endogenous impact (B0 0.5, phi 2, first drop 5%): total drop / linear drop / critical first drop | 0.1382 / 0.1 / 0.0625 |
| Eisenberg-Noe chain (A owes B 10, B owes C 10, A holds 4): payments; closed cycle without outside assets: greatest and least clearing vectors | [4.0, 4.0, 0.0]; [5.0, 5.0] and [0.0, 0.0] |
| Glasserman-Young star (paper's example as reconstructed): contagion index of the centre; peripheral defaults at a shock of 79 and of 81 | 40; 0 and 4 |
| Glasserman-Young inequality on random networks: checked / with contagion defaults / violations | 600 / 284 / 0 |
| Default integration scenario: claim level / hypothetical parameters / spectral radius / engine margin-call price against closed form | hypothetical / 18 / 0.3423 / 60.517718 vs 60.517718 |
<!-- numbers:end -->

## API and UI

`GET /api/systemic/catalog`; `POST /api/systemic/{measure, liquidity, stress, firesale, clearing, agents, collateral, scenario}`. Bodies are strictly typed (no booleans, strings or nulls as numbers; unknown keys refused; `n_boot` is 0 or at least 2, 200 or more being advisable), requests are costed first and refused above 240 s
or run as a job above 6 s, no request returns HTTP 500 on garbage (fuzzed), JSON has no NaN. The card has eight tabs (risk measures, liquidity, stress and correlation, fire sales and spirals, interbank network, agent-based liquidation, collateral and cash flow,
integration scenario with the parameter table and an evidence box); sources are labelled SIMULATED, HISTORICAL (platform prices) or user numbers.

## Limitations (also in the tracker)

KNOWN_LIMITATIONS-ready text: *Systemic risk (S12; `docs/systemic_risk.md`): all results are simulated or typed-input illustrations of mechanisms, never predictions; no empirical validation against any institution or crisis (no institution-level data on the platform); calibration labels are self-reported
(evidence is a structured record, not checked against data) and only volatility and correlation can be calibrated from platform prices; linear quantile-regression CoVaR is biased in fat-tailed worlds (-68% on DeltaCoVaR at nu 3, q 1%); SRISK inputs are typed, LRMES is iid, and the paper's static approximation (4) overstates the exact LRMES (as the paper says), i.e. conservatively;
the reverse stress test is Gaussian elliptical; the fire-sale and agent models are linear-impact, passive, and their sequential versus clearing timings differ without a fixed sign; the DebtRank-style propagation is not the paper's algorithm; the Glasserman-Young probability theorems, the Greenwood-Landier-Thesmar vulnerability index, the Duarte-Eisenbach index and SES are not implemented;
the existing `liquidation_horizon` does not validate participation above 100% (unchanged).*

Details:

* No empirical validation against any historical crisis (no institution-level data): empirical layers are `n/a` or Blocked, not complete.
* Fire-sale and agent models: linear price impact, passive pro rata sellers, no recovery, no information, no strategic behaviour; the sequential/clearing difference shows how much the timing convention matters.
* The reverse stress test is Gaussian elliptical; CoVaR by linear quantile regression is biased in fat-tailed worlds; empirical CoVaR uses few tail observations.
* SRISK inputs are typed; LRMES is iid, not GARCH-DCC; the paper's static approximation (4) overstates the exact LRMES (consistent with the paper's remark of a negative approximation error), which is conservative for SRISK.
* Glasserman–Young probability theorems, the Greenwood–Landier–Thesmar vulnerability index, the Duarte–Eisenbach index, SES and the Cifuentes–Ferrucci–Shin model are not implemented.
* Eisenberg–Noe: single maturity, no seniority; DebtRank-style propagation is not the paper's algorithm.
* The existing `liquidation_horizon` is unchanged (it does not validate participation above one).
