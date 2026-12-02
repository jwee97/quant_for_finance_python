# KNOWN_LIMITATIONS

## Scope
* Of 474 requirement bullets (sections 5–23 of MASTER_SPEC.md) only section 6 (sequential evidence) has been worked end to end in this session. See IMPLEMENTATION_TRACKER.md for the exact counts; nothing else is claimed.
* The audit is a symbol-level inventory, not a line-by-line review (AUDIT_REPORT.md). 69 rows are "Existing — unverified".
* **No requirement is marked Verified.** Implementers record *Implemented — unverified*; only an independent adversarial pass (section 25) may promote a row. Section 6 (20 rows) is awaiting that pass.

## Sequential evidence engine
* Validity needs the stated assumptions: bounded observations declared in advance and a null about the conditional mean. A series whose conditional mean differs from the null (e.g. AR(1) with φ = 0.5) is *not* protected (21.7% false rejection in simulation).
* The confidence-sequence interval is a hull over a grid; resolution is reported with each result. Memory is O(T × grid) (guarded).
* The Sharpe-ratio interval is a conservative composition (per period), not an exact anytime-valid interval; none exists without further assumptions.
* The ES e-backtest is conditional on the VaR forecast being the true quantile and was derived from the Rockafellar–Uryasev identity; it has **not** been compared with the e-statistics of the published e-backtesting paper.
* LORD++/SAFFRON assume independent p-values; e-LOND (valid under dependence) is conservative with low power. Online e-BH is not implemented.
* The decay detector's run-length guarantee is approximate when the reference level is estimated from the series itself.
* `candidate_evidence` now includes CPCV selection and a block sign-flip permutation test (this session); neither has been independently verified.
* No real prospective ledger exists in this repository: the ledger path was verified with simulated commitments. No claim is made about any strategy's skill.
* Power is modest against small effects (median stopping time 308 observations for a mean of 0.05 on a ±1 series; 50% of runs stopped within 800).
* All simulations are synthetic.

## Carried over from the previous assignment (still true)
* The final untouched-holdout evaluation of the NVDA/MU allocation study was not run: its plan was consumed by a plumbing failure and reuse was not authorised. No test/forward result exists for it.
* A live fetch of exchange rates was never exercised (offline fake provider only); the FX hedge is not exchange-accurate (no forward points or financing).
* Relative-return (excess return) forecasts cannot be allocated; the platform refuses them up front.
