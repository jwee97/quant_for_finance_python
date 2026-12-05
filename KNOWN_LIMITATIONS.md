# KNOWN_LIMITATIONS

## Scope
* Of 474 requirement bullets (sections 5–23 of MASTER_SPEC.md) only section 6 (sequential evidence) has been worked end to end in this session. See IMPLEMENTATION_TRACKER.md for the exact counts; nothing else is claimed.
* The audit is a symbol-level inventory, not a line-by-line review (AUDIT_REPORT.md). 69 rows are "Existing — unverified".
* Section 6 was independently verified once (commit 5dce8fa): 9 rows Verified, 5 Failed verification and 6 unverified at that commit. The defects (SAFFRON constraint, confidence-sequence claim, Sharpe label, grid hull, ES wording, γ normalisation, input validation, API typing and silent imputation) were fixed afterwards; the 11 affected rows are *Implemented — unverified* until re-verified.

## Sequential evidence engine
* Validity needs the stated assumptions: bounded observations declared in advance and a null about the conditional mean. A series whose conditional mean differs from the null (e.g. AR(1) with φ = 0.5) is *not* protected (21.7% false rejection in simulation).
* The betting confidence sequence assumes a CONSTANT conditional mean (no guarantee for a mean that changes over time) and is a hull over a fixed grid widened by one grid point; resolution is reported. Memory is O(T × grid) (guarded).
* The Sharpe interval is exact under its assumptions (constant conditional mean and second moment, bounded returns) up to the grid resolution and the union bound; per period; its upper edge can be unbounded for short or noisy series.
* The ES e-backtest's null is that the VaR forecast is not too low and the ES−VaR gap is not too small (as in the published e-backtest, whose statistic it equals): a correct ES with a conservative VaR can make it reject.
* LORD++/SAFFRON assume independent p-values (SAFFRON FDR 0.082 ± 0.013 at correlation 0.5, not guaranteed); e-LOND (valid under dependence) is conservative with low power (0.10). The spending sequence has a fixed horizon of 100,000 hypotheses. Online e-BH is not implemented.
* The decay detector's run-length guarantee is approximate when the reference level is estimated from the series itself.
* `candidate_evidence` now includes CPCV selection and a block sign-flip permutation test (this session); neither has been independently verified.
* No real prospective ledger exists in this repository: the ledger path was verified with simulated commitments. No claim is made about any strategy's skill.
* Power is modest against small effects (median stopping time 308 observations for a mean of 0.05 on a ±1 series; 50% of runs stopped within 800).
* All simulations are synthetic.

## Carried over from the previous assignment (still true)
* The final untouched-holdout evaluation of the NVDA/MU allocation study was not run: its plan was consumed by a plumbing failure and reuse was not authorised. No test/forward result exists for it.
* A live fetch of exchange rates was never exercised (offline fake provider only); the FX hedge is not exchange-accurate (no forward points or financing).
* Relative-return (excess return) forecasts cannot be allocated; the platform refuses them up front.

## Session 2 additions
* **Stale in-app verification groups.** Fixes to `src/portfolio/covariance.py` change the source hash of the `riskmodels` (P2-07), `allocation` and `notrade` groups in `src/ml/verification.py`; any recorded run of those in a deployment's app database reads as stale until it is re-run from the app. The tests behind them pass (`tests/test_ml_risk_models.py`: 10 of 10 on the merged tree).
* **Research data layer** (`docs/research_data_layer.md`): the −30% delisting value is a convention (Shumway 1997 table not re-read), the quality score is an uncalibrated heuristic, adjustments cover splits and cash dividends only, immutability is by hash verification not OS protection.
* **Regimes** (verifier findings, being fixed): `/smc` and `/switching` set parameters from the whole series while labelled filtered; degenerate (constant) series give false break signals; some inputs return HTTP 500. See the `Failed verification` rows in the tracker.
* **Mathematical research library** (`docs/mathematical_research_library.md`; demonstrations on generated or typed data, no empirical claim): the permutation tests in *Distribution shift* (`transport.shift`) and *MMD* (`dynamics.mmd`) default to block length 1, i.e. an i.i.d. permutation test, which over-rejects on autocorrelated data (the independent verifier measured 86% and 82% rejection at a nominal 10% for AR(1) with phi = 0.9); replies now carry a prominent warning, but the default is unchanged for backward compatibility: use a block length of the order of the dependence range. `kernel_ridge_loo` defaults to the fixed-mean hat-matrix shortcut (the true refit is `refit_mean=True`); persistent homology is capped at 50 points and has no ripser/gudhi cross-check; the Cox model uses Breslow ties only; rough Bergomi, mean-field games/control and strategic execution are not implemented; the causal forest is a simplified honest forest (not grf) whose intervals under-cover at jumps and edges and rest on an untested unconfoundedness assumption; the neural SDE is an Euler maximum-likelihood fit (drift identified only through the total observed time); multivariate extremes are bivariate only.
