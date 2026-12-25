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


## Exact proposed registry record (fields of `benchmarks.policy.Policy`; NOT applied)
| field | value |
|---|---|
| id | `ts.forecast.protocol` |
| architectures | `econometric_ts`, `garch_family`, `var_family`, `dfm`, `har`, `regime_forecaster`, `net_forecaster` |
| task_family | `ts_distributional_forecast` |
| targets | `cum_log_return_h`, `realised_variance_h` |
| dataset_compat | platform price history, no look-ahead (`forecast.protocol.forecast_at` masks at the origin); h-day target overlap handled by origin spacing >= horizon |
| baselines_required | `random_walk`, `drift`, `ar_bic` |
| baselines_optional | `ridge_ar`, `har` (variance targets) |
| metrics / primary_metric | `crps`, `pinball`, `qlike`, `squared_error`, PIT / `crps` or `qlike` (pre-declared per run; `evaluate.FAIR_METRICS`) |
| statistical | one-sided HLN Diebold-Mariano vs each baseline, Holm over candidates, MCS reported, search-size refusal (`research.ts_forecast.comparison_report`) |
| economic | none |
| evidence_required | identity hash of the fair-protocol spec (data hash, origins, seed, tuning budgets, metric), loss matrix, failures |
| failure | fail closed (formal tier): missing baseline or unequal tuning budget refuses the run; exploratory tier stamps UNVALIDATED |
| promotion | `platform` sources only; synthetic never promotion-eligible |
| runner / runner_status | `src.research.ts_forecast.evaluate_fair` / `implemented` (the runner lives in layer 6 so that `forecast` keeps no import of `benchmarks`) |
| baselines_implemented | `random_walk`, `drift`, `ar_bic`, `ridge_ar` |
| entry_points | Forecast Lab time-series research card (`/api/tsresearch/compare`), `scripts/run_ts_retrospective.py` |

## MASTER_SPEC conflict analysis
* S14 (mandatory meaningful, task-appropriate benchmarks before formal experiment, promotion or strategy eligibility for complex neural architectures; MASTER_SPEC.md line 296): the proposal ADDS a task family for time-series forecasting and requires a ladder (random walk, drift, AR-BIC) for every candidate under the formal tier, fail closed. It weakens nothing and removes no existing policy. Neural `NetForecaster` candidates inherit the formal-tier requirement; the existing ML Lab neural policies are unchanged.
* The exploratory tier in `evaluate_fair` corresponds to the explicitly requested research mode already allowed by S14 for complex neural architectures: outputs are stamped UNVALIDATED, are never promotion-eligible and cannot enter formal selection. For classical econometric models (ARIMA, GARCH) S14 does not mandate a benchmark; the exploratory tier is a convenience, not a bypass of any mandatory requirement. Whether S14.0.27's amended wording (separate owner action) changes this is for the owner.
* P29.1.02 requires same information sets, partitions, horizons and tuning budget, walk-forward with purge/embargo, and a baseline ladder: implemented; "purge/embargo" is realised as origin spacing >= horizon (no overlapping targets) and is stated, not claimed as a separate CV purge.
* No universal outperformance threshold is introduced (consistent with the owner rule against universal thresholds).
* Until the owner registers this record, `evaluate_fair` returns `promotion_eligible: false`.

## Owner decision requested
Approve (or amend) the id, ladder and gating above so a follow-up can register it and reuse `evaluate_fair` as the runner (`runner_status: implemented`).
