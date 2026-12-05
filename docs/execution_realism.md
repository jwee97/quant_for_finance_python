# Execution and backtesting realism (MASTER_SPEC section 19)

Package `src/execution_sim`, API `src/webapp/execution_api.py` (`/api/execsim/*`), card `src/webapp/static/execution_realism.js` on the **ML Strategy Explorer** page (`strategy.js`),
tests `tests/test_execution_sim_*.py` and `tests/test_webapp_execution_realism_browser.py`, every number below reproduced by `python scripts/run_execution_realism_studies.py`
(writes `reports/execution_realism_studies.json`, about two minutes, one CPU thread, seeds in the script).

**Everything numerical here is SIMULATED** (generated price paths, a zero-intelligence order flow, typed inputs). Nothing is calibrated to a market, nothing is a claim of alpha, and no saved experiment,
NVDA/MU holdout or ML test/forward segment is read.

## What existed and what was added

Most of section 19 already existed in the platform. The audit marked it "Not started" because it was never checked against a benchmark. This work **verifies the existing components against closed forms
and builds only what was missing**.

| Row | Status | Where |
|---|---|---|
| .01 event-driven backtesting | reused + new | `src/engine/engine.py`, `src/backtest/engine.py`, `src/ml/execution.py` reused; `scenarios.engine_equivalence` (new) compares all three; `book.py` (new) is an event-driven order-book simulator |
| .02 order lifecycle | reused + new | `src/ml/realism.OrderBook`, `src/engine/orders.py`; new legal-transition table `book.LEGAL` (a superset including `in_flight`) |
| .03 partial fills | reused + new | `src/engine/execution.simulate_fill`, `fill_with_limits`; new: depth walking and queue-position fills in `book.py` |
| .04 spreads | reused + new | `src/engine/costs.SpreadModel`; new `attribution.spread_decomposition` (effective = realised + impact, exact) |
| .05 impact | reused + new | square root (`src/backtest/impact.py`, `ImpactModel`); new `impact.py`: Almgren-Chriss exact discrete, Obizhaeva-Wang, Kyle |
| .06 temporary / permanent | new | `impact.ac_cost`, `simulate_ac` |
| .07 slippage | reused + new | `SlippageModel`; new `attribution.fixed_slippage_price`, `delay_slippage`, `benchmark_slippage` |
| .08 latency | reused + new | engine `fill_policy="latency"`; new data / submit / cancel latency with jitter in `book.py` |
| .09 queue position | new | `book.py` exact queue and `QueueTracker` estimators |
| .10, .11 participation, volume limits | reused + new | `LiquidityModel`, `fill_with_limits`; new `participation.pov_schedule` |
| .12-.14 borrow, short cost, financing | reused | `BorrowBook`, `Ledger.accrue_borrow`, `accrue_interest`; scenarios `borrow_availability`, `short_carry` |
| .15, .16 margin, liquidation | reused | `MarginModel`, engine `_liquidate`; scenario `margin_liquidation` |
| .17 funding | reused | `funding_payment`; scenario `perp_funding` |
| .18 futures roll | reused | `roll_events`; scenario `futures_roll` |
| .19 options expiry | reused, partly checked | ledger settlement arithmetic (scenario `option_expiry`); the engine's exercise and assignment workflows are **not** re-verified here |
| .20 settlement | new | `settlement.py` |
| .21 corporate actions | reused | `apply_action`, `datalayer.adjust_prices`; scenario `corporate_actions` |
| .22 exchange rules | new | `rules.py` |
| .23 multi-currency | reused | `CurrencyConverter`; scenario `multi_currency` |
| .24 execution quality attribution | new | `attribution.py` |
| .25 simulated vs calibrated | new | `assumptions.py` (+ `research.contracts.ExecutionPlan`) |

## S19.0.25: the assumption registry

Each study has a *fill convention* and a set of *friction components*. A component is `calibrated` (with evidence: sample, date, method, error; otherwise it is reported as `assumed`), `data`, `assumed`
(a SIMULATED assumption) or `not_modelled`. The claim ladder is `optimistic` < `simplified` < `modelled` < `calibrated`; a **same-close fill** (decision close = fill close) and an **arrival-price fill** are `optimistic`,
**refused as realistic** (`require_realistic` raises, the API sets `refused_as_realistic`, the page shows "NOT REALISTIC"), and a lag of 0 under a convention that needs a later fill is read as a same-close fill.
A realism claim also needs spread, impact or slippage, fees and a participation or volume limit, plus borrow for shorts, financing and margin for leverage, roll for futures, exercise for options, funding and
liquidation for perpetuals, FX for several currencies and corporate actions. `plan_from_report` builds the `ExecutionPlan` contract with every simulated assumption listed (the contract itself requires a same-close
fill to be declared as optimistic).

Applied to the platform's own engines (`from_backtest_engine`, `from_execution_spec`, `from_engine_config`): the vectorised engine with `signal_lag = 0` is `optimistic`; with lag 1 it is `simplified` (a linear cost has no
impact, no participation limit, no latency); the ML realistic adapter with its default costs and volume is `modelled` (every cost is an ASSUMED number: the default impact coefficient is not calibrated).

## Engines against each other (S19.0.01)

With frictions off the three engines are the same book to rounding: the maximum absolute difference of daily returns over 12 runs (two books, three seeds) is below 1e-14 between the realistic adapter (sizing at the fill)
and the vectorised engine, and between the event engine and the adapter (sizing at the decision). With a 5 bp linear cost the event engine and the adapter still agree to 5e-15, and the vectorised engine differs by
0.8e-5 to 4.8e-5 of a daily return: the cost is charged on the previous close's equity there and on the day's equity in the ledger (cost x turnover x the day's return), the documented second-order difference.

## The simulated order book (S19.0.02, .03, .08, .09)

`book.py`: price-time priority on an integer tick grid; our market and limit orders pass `new -> in_flight -> working -> partial -> filled / cancelled / expired / rejected` (every history is checked against
`LEGAL`); data, submit and cancel latency (plus exponential jitter); partial fills by walking levels and by queue position; time in force. The other participants are a zero-intelligence flow with the rates of
`src/microstructure/lob.py` (the mean spread of both simulators is the same, tested) with orders kept as objects. **Nothing reacts to our orders** and the flow is uninformed, so there is no permanent impact and no
adverse selection: a passive buy is filled and then the mid is on average half a tick above the fill (0.508 ticks, n = 1000), which real markets would not give. Passive fill probability against the horizon (n = 1000, seed 1,
Wilson 95%): 0.002 at 2 time units, 0.035 at 5, 0.774 [0.747, 0.799] at 20, 0.979 at 60; the queue ahead on arrival averages 9.9. A fill probability in a static queue with only market sells equals the Poisson tail (tested).

Queue estimators from level-2 changes (a backtest cannot see the queue): against the exact queue (n = 851 runs, seed 2, bias = estimate minus truth in order units, [se]):
`pro_rata` -0.021 [0.025] (unbiased under uniform cancellation), `all_ahead` -1.148 [0.037] (optimistic), `all_behind` +2.855 [0.066] (conservative); RMSE 0.74, 1.58, 3.45. **Pro-rata is unbiased only because the simulated
cancellations are uniform**; real cancellations are not, and no real order-by-order data was available to test that.

Latency (market order of 5 units, n = 400 per row, seed 4): mean cost against the arrival mid 0.546 ticks at latency 0 and 0.543 at 200 (the mid has no drift), standard deviation 0.148, 0.181, 0.282, 0.418, 0.696 at latencies 0, 5, 20, 60, 200.
Delay costs variance, not mean, here; it would cost mean only if the signal that triggered the order decays (`attribution.delay_slippage` states that assumption).

## Impact (S19.0.05, .06)

Almgren-Chriss in exact discrete time (`impact.py`). Path by path the shortfall is exactly noise + permanent + temporary (the origin-based split: earlier trades move later prices; it equals gamma/2 (X^2 - sum n^2) and is
schedule-independent only as N grows). The closed-form optimal schedule (discrete kappa from cosh(kappa tau) = 1 + kappa~^2 tau^2/2, kappa~^2 = lambda sigma^2 / eta~, eta~ = eta - gamma tau / 2) equals an independent linear solve of the
first-order conditions to 1e-15 of the shares. Simulation (200,000 paths, seed 7) against the formula, X = 1e5, T = 5, N = 20, gamma = 2.5e-7, eta = 2.5e-6, eps = 0.0625, lambda = 1e-6 (ASSUMED values):
optimal schedule expected cost 12514.5 (simulated 12531.3, se 78.3, z = 0.22), std 35054 (35015); TWAP 12437.5 (12451.3, z = 0.17), std 37274 (37234). The risk-averse optimum costs MORE on average and risks less (objective 13743 vs 13827).

**Finding about an existing module.** `src/microstructure/execution.py` uses the continuous kappa and eta in place of eta~; its schedule differs from the exact discrete optimum by 0.47% of X at N = 5, 5.1e-3% at N = 50 and 5.1e-5% at N = 500, and its
expected cost omits the term -gamma/2 sum n_k^2 (exactly, tested). Both vanish as tau -> 0, so the module is correct in the continuous limit and not at coarse N with permanent impact. It was left unchanged (another workstream's file).

Obizhaeva-Wang: the cost of a schedule in a block book with resilience is (1/(2q)) x'Ex with E_ij = exp(-rho|t_i - t_j|); the optimum on a grid is X E^-1 1 / (1'E^-1 1) with cost X^2 / (2 q 1'E^-1 1) and 1'E^-1 1 = 1 + N tanh(rho T/(2N)),
tending to X^2 / (q (rho T + 2)) (blocks at both ends, constant rate between). With X = 1e5, T = 1, q = 1e6, rho = 5: discrete (N = 400) 1428.58, continuous 1428.57, even slices 1599.7, one block 5000. Derived from the stated model and verified
numerically, **not** read from the paper. Kyle: lambda = sigma_v/(2 sigma_u) recovered by regression in a simulated equilibrium (0.2500 vs 0.25, se 0.0002; insider profit 0.9996 vs 1.0).

## Execution quality (S19.0.24)

Implementation shortfall (Perold): `IS = s Q (P_e - P_d) - [s (Q_f P_e - sum q p) - F]` splits exactly into delay, market move, execution (spread and slippage), opportunity (unfilled) and fees; 300 random buys, sells, partial and empty fills and a hand
example (62 = 7 + 18 + 5 + 30 + 2) close to rounding. With a simulated counterfactual path the market move splits into drift and own impact. A TWAP of 60 units in 6 slices in the simulated book (n = 200, seed 1): total 133.7 tick-units
(2.2 ticks per unit): market move 71.6 (includes the order's own mechanical impact), execution 62.0, opportunity 0.1; the same with 5 time units of latency 132.3.

## Rules, settlement, participation (S19.0.10, .11, .20, .22)

`rules.py`: exact-decimal tick tables, lots, minimum notional, bands (rounded inward), sessions from the platform calendars, short-sale rules, `check_fills` for the fills of a backtest. Verified against a source: the base US increments (0.01 at
or above 1.00, 0.0001 below; the 2024 half-cent amendment is **not** included and its compliance date was being revised). Every other template value is illustrative. `settlement.py`: T+n on a calendar, effective-dated US equity cycle (T+2 for trades
from 2017-09-05, T+1 from 2024-05-28; verified by search of SEC sources), settled + unsettled = trade-date cash exactly, buying power of a cash account. One-off exchange closures are not in the rule-based calendars. `participation.py`: children never exceed
the rate, the session ADV limit or the remainder, lots round down, the unfilled part is reported, and the rewritten future leaves earlier children unchanged.

## Benchmark scenarios

Each runs a platform component on a simulated input and compares it with a closed form (all pass at the defaults; the largest absolute error of any check is 8e-10): borrow fees and interest on a short with compounding through cash; margin-call price
P* = (q P0 - capital)/(q (1 - m)) against the engine's first forced sale (the same close); funding sign and amount; a futures roll changing equity by the fees only; option cash settlement; a split (equity unchanged), a dividend (shares x amount) and the reinvested wealth ratio
equal to the `adjust_prices` total-return ratio; a EUR holding's local gain and translation; a market order larger than the displayed depth.

## Limitations (all stated also in the API catalog)

* No component is calibrated: spread, impact, slippage, latency, queue and fees are assumed values; the audit lists each one.
* The simulated flow is exogenous and uninformed: no adverse selection, no permanent impact, no reaction. Passive fills look better than they would in a market.
* No securities-lending, funding-rate or order-by-order data ships with the platform; borrow, funding and the queue estimators are shown on typed or simulated inputs.
* Option exercise and assignment workflows of the event engine are not re-verified here; early closes and one-off market closures are not modelled; exchange-rule templates other than the base US ticks are illustrative.
* The engines agree to rounding only when their documented assumptions are matched (sizing at the fill or at the decision).

## References

Almgren and Chriss, *Journal of Risk* 3(2):5-39 (working paper 2000; DOI 10.21314/JOR.2001.041): bibliographic record verified by search, formulas re-derived and checked here, paper's numbers not reproduced. Obizhaeva and Wang, *Journal of Financial Markets* 16(1):1-32 (2013): record verified, not
replicated. Kyle, *Econometrica* 53(6):1315-1335 (1985): record verified (some listings give the last page as 1336). Perold, *Journal of Portfolio Management* 14(3):4-9 (1988): record verified, full text not read. Smith et al. (2003) and Cont, Stoikov, Talreja (2010): **not verified** (cited as in `src/microstructure/lob.py`).
SEC Rule 15c6-1 compliance dates and Regulation NMS Rule 612 base increments: verified by search. See `RESEARCH_REGISTRY.md`, entries X1-X8.
