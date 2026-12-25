# Proposal: task-family benchmark policy for time-series forecasting (P29.1.02)

Status: PROPOSAL for owner decision (OD-16 requires the exact policy id, ladder, metrics and gating before `src/benchmarks/policy.py` is edited). Nothing here is registered. `src/benchmarks/policy.py` was not touched.

## Proposed entry
* id: `ts.forecast.protocol` (task family: distributional forecasting of h-day log returns / realised variance from a price history).
* Eligible architectures: econometric (ARIMA, GARCH family, VAR/BVAR/VECM, DFM, HAR, state space), regime models, `forecast.protocol.NetForecaster` nets.
* Required baselines (formal tier): `random_walk`, `drift` (historical mean), `ar_bic`; recommended `ridge_ar`. Volatility tasks additionally `har`. Seasonal naive is not applicable to daily returns.
* Metrics: CRPS (primary, pre-declared), pinball at 5/25/50/75/95, PIT calibration, QLIKE for variance targets.
* Statistical acceptance: one-sided HLN Diebold-Mariano of candidate vs best baseline on per-origin CRPS, lag from target overlap; Holm over candidates; MCS reported. No universal outperformance threshold.
* Economic acceptance: none (a forecast is not a strategy).
* Failure behaviour: fail closed under the formal tier when a required baseline or an equal tuning budget is missing (`evaluate.evaluate_fair`, already implemented); a loss is preserved as a negative result.
* Promotion: platform history only; simulated evidence never promotion-eligible; until this policy is registered `evaluate_fair` returns `promotion_eligible: false` with the blocker "no task-family policy registered".
* Conflict analysis with MASTER_SPEC S14.0.27: none (adds a family; weakens nothing).

## Owner decision requested
Approve (or amend) the id, ladder and gating above so a follow-up can register it and reuse `evaluate_fair` as the runner (`runner_status: implemented`).
