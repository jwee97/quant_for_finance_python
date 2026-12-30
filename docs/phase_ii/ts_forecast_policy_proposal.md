# Proposal: task-family benchmark policy for time-series forecasting (P29.1.02)

Status: PROPOSAL for owner decision (OD-16 requires the exact policy id, ladder, metrics and gating before `src/benchmarks/policy.py` is edited). Nothing here is registered. `src/benchmarks/policy.py` was not touched.

## Proposed entry
* id: `ts.forecast.protocol` (task family: distributional forecasting of h-day log returns / realised variance from a price history).
* Eligible architectures: econometric (ARIMA, GARCH family, VAR/BVAR/VECM, DFM, HAR, state space), regime models, `forecast.protocol.NetForecaster` nets.
* Required baselines (formal tier): `random_walk`, `drift` (historical mean), `ar_bic`; recommended `ridge_ar`. Volatility tasks additionally `har`. Seasonal naive is not applicable to daily returns.
* Metrics: CRPS (primary, pre-declared), pinball at 5/25/50/75/95, PIT calibration, QLIKE for variance targets.
* Statistical acceptance (as implemented, Wave 4c): one-sided HLN Diebold-Mariano of EVERY non-benchmark model (candidates and the other baselines) against ONE benchmark, the random walk, on per-origin loss in the pre-declared metric; the lag comes from the run's origin spacing (`ceil(horizon/step)`); Holm over all those tests, plus a Bonferroni-over-the-declared-search p-value; MCS reported. It is NOT a test against the best baseline: a candidate that beats the random walk but not the best baseline is not distinguished by this report (the MCS shows it). No universal outperformance threshold.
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
| dataset_compat | platform price history, no look-ahead (`forecast.protocol.forecast_at` masks at the origin); h-day target overlap is NOT prevented: runs with step < horizon are accepted, labelled `overlapping_targets: true`, and every test on them takes its HAC lag from the run's step |
| baselines_required | `random_walk`, `drift`, `ar_bic` |
| baselines_optional | `ridge_ar`, `har` (variance targets) |
| metrics / primary_metric | `crps`, `pinball`, `qlike`, `squared_error`, PIT / `crps` or `qlike` (pre-declared per run; `evaluate.FAIR_METRICS`) |
| statistical | one-sided HLN Diebold-Mariano of each non-benchmark model vs the random-walk benchmark, Holm over all tested models, Bonferroni over the declared search, MCS reported; search size below the number tested is refused (`research.ts_forecast.comparison_report`) |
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
* P29.1.02 requires same information sets, partitions, horizons and tuning budget, walk-forward with purge/embargo, and a baseline ladder. Implemented: identical origins, horizons, refit schedule (one common schedule, a failed fit does not shift it), loss and declared tuning budget (counted where the model exposes `tuning_trials_used`); baseline slots must hold the baseline class itself. Purge and embargo (Wave 4h): `evaluate_fair(..., purge_embargo=e)` ENFORCES origin spacing >= horizon + e and refuses a smaller step (fail closed); the setting is part of the evidence identity. It is OPT-IN: the default (`purge_embargo=None`) still accepts overlapping origins and only labels them, because the Forecast Lab allows them (making it mandatory for the formal tier is an owner decision). The text below describes the default behaviour: origin spacing is not forced to be >= the horizon. A run with step < horizon (for example horizon 21, step 10, which the API allows) is accepted, labelled overlapping, and its tests use an overlap-aware lag; an end-to-end null size of 0.074 was measured by the verifier at that setting, so overlapping runs are less reliable. A strict purge/embargo (refusing overlap) is a possible tightening that would need the owner to accept the loss of the overlapping runs the Forecast Lab allows.
* No universal outperformance threshold is introduced (consistent with the owner rule against universal thresholds).
* Until the owner registers this record, `evaluate_fair` returns `promotion_eligible: false`.

## Owner decision requested
Approve (or amend) the id, ladder and gating above so a follow-up can register it and reuse `evaluate_fair` as the runner (`runner_status: implemented`).

## Owner decision requested: P29.4.01 criterion wording (Bai-Ng IC3)

Status: P29.4.01 stays In progress. The acceptance criterion says the Bai-Ng criterion selects the true number of factors in at least 95 percent of 200 replications at adequate N, T. IC1 and IC2 meet this (1.00 at N = 100, T = 200, r = 3 and in the other designs measured except IC1 at 0.985 and 0.995 for two of them). IC3 does not meet it in any measured design (rates 0.17 to 0.92, full table in `docs/phase_ii/ts_econometrics_dossier.md`). IC3's penalty is fixed by its definition, so it cannot be tuned, and no restriction of "adequate" N, T rescues it because its rate is not monotone in N and T. The criterion text in the tracker was not edited.

Proposed minimal amendment (for the owner to approve or refuse): "Bai-Ng IC1 and IC2 select the true r in at least 95 percent of 200 replications for adequate N, T; IC3 is reported with its measured rate".

Independent verifier's view, recorded as given: this is a post-hoc narrowing of an acceptance criterion after the criterion failed on one of three variants, and is defensible only with explicit owner approval. Without that approval the row stays In progress. The default of `select_n_factors` is IC2 in either case, and the dossier reports every IC3 rate it measured, including the failures. IC1 is below 0.99 in two designs (N = 50, T = 100: 0.985; r = 5: 0.995), still above 0.95.

## Known limitation: overlapping targets (step < horizon)

A run whose origins are spaced closer than the horizon has overlapping targets. It is accepted, labelled `overlapping_targets`, and the comparison report uses a HAC lag derived from the run's step. This is not a purge or an embargo. An independent verifier measured the end-to-end null rejection rate of the whole pipeline at horizon 21 and step 10 as 0.074, which is above the nominal level: p-values from such runs are somewhat too small, and the Forecast Lab card and the run's `overlap_note` say so. Confirmatory comparisons should use a step at least as large as the horizon. Strict purge or embargo enforcement exists as an opt-in argument (`purge_embargo`) but is not the default of the formal tier, and no task-family policy is registered (policy.py is not edited by this stream), which is why P29.1.02 stays In progress.

## Wave 4x: draft ADR text and the optional hook (P29.1.02; policy.py NOT edited)

Draft decision record (unnumbered; ADR-0009 is taken by baseline policies): *Context.* P29.1.02 requires the fair protocol to be "registered as a task-family entry in the benchmark policy registry". *Proposed decision.* Register `ts.forecast.protocol` exactly as in the record above: required baselines `random_walk`, `drift`, `ar_bic` (plus `har` for variance targets as an eligible baseline), metrics `crps` (primary, pre-declared), `pinball`, `qlike`, statistics one-sided HLN Diebold-Mariano against the random walk with Holm and Bonferroni-over-search, MCS reported, no economic gate, no universal outperformance threshold, formal tier fails closed without the ladder, simulated evidence never promotion eligible. *Consequences.* A formal `evaluate_fair` run could then carry a policy verdict; today it cannot. *Not decided here:* whether HAR is required or only eligible for variance targets, and whether `purge_embargo` becomes mandatory in the formal tier (both listed above as owner decisions).

Hook added in Wave 4x: `evaluate_fair(..., policy_ref="ts.forecast.protocol")` (optional, default `None`). The value is recorded in `status.proposed_policy_ref` with `status.policy_registered: false` and nothing else changes: `promotion_eligible` stays false, the blocker text is unchanged, the evidence hash does not include it. It registers nothing and enforces nothing; the literal acceptance criterion (a registered entry) stays unmet, so P29.1.02 stays In progress.

## Wave 4x: IC3 definition check (P29.4.01)

`bai_ng_criteria` was compared term by term with Bai & Ng (2002), eq. (9)-(11), on a non-square panel (`tests/test_ts_wave4x_exposure.py::test_bai_ng_penalties_equal_the_paper_definitions_written_out_term_by_term`): IC1 `ln V + k (N+T)/(NT) ln(NT/(N+T))`, IC2 `ln V + k (N+T)/(NT) ln(min(N,T))`, IC3 `ln V + k ln(min(N,T))/min(N,T)`. All three agree to 1e-12: there is no formula bug, IC3 is unchanged, the criterion text is unchanged, and the owner decision above (IC3 reported with its measured rate) stays open.
