# Benchmark policy coverage matrix (owner decisions 1 and 2, Dec 22)

Written by the implementer, NOT independently verified. The machine-readable form is `GET /api/ml/benchmark-policies`; `tests/test_benchmark_policy.py` checks that this file names every registered policy. No new research model was introduced: every runner reuses an existing implementation (see ARCHITECTURE.md).

Tiers: T1 library execution (no certificate), T2 exploratory (explicit opt-in, output `unvalidated`), T3 formal experiment (task benchmark required, default), T4 promotion / downstream eligibility.

## 1. Coverage by training entry point

| Entry point (file) | Family | Policy | Benchmark | Baselines implemented | T1 | T2 | T3 | T4 |
|---|---|---|---|---|---|---|---|---|
| ML routes, `ml.experiments.run_experiment`, `ml.models.make_model` (torch nets, gcn/gat, ppo/sac) | supervised forecasting (RL kinds: RL on the ML path) | `ml.forward_return.neural` | forward-return ladder on the same data identity | naive, ridge, lasso, enet, forest, gbm, mlp | no (factory guard) | `benchmark_gate` flag/off (labelled) | ladder required (default `enforce`) | refused: no candidate-versus-ladder runner |
| `strategies.deep` deep_window / `strategies.representation` | supervised forecasting | `ml.forward_return.neural` | ladder (`guard_data`) | as above | no | flag/off | ladder required | refused |
| `strategies.deep` chronos / timesfm | supervised, zero-shot | `tsfm.zero_shot` | ladder with naive + ridge at the model horizon (new `_tsfm_guard`) | naive, ridge (seasonal naive not applicable; no ARIMA/ETS) | no | flag/off | ladder required | refused |
| `strategies.factor_models` ml_factor_model kind mlp | supervised, cross-sectional | `ml.factor_mlp` | ladder h=21 with naive, ridge, enet (new `guard_data`) | naive, ridge, lasso, enet | no | flag/off | ladder required | refused |
| `distributional.pipeline` mdn / pnn_normal / pnn_t via `/api/distribution/walkforward` | distributional forecasting | `dist.mdn_pnn` | walk-forward CRPS, paired Diebold-Mariano | constant normal, constant Student t, historical, vol-scaled normal | library only | `research_mode` exploratory | inline evidence | needs platform data and verdict passed |
| same models on distribution worlds / audit / ensemble-uncertainty | distributional | `dist.mdn_pnn` | none (no runner for these variants) | n/a | library | exploratory only | refused with the way forward | refused |
| `scenarios.generators` wgan_gp / factor_vae / diffusion (`/api/scenarios/run`, CLI `quant scenarios`) | generative modelling | `scenario.generative` | held-out energy score on terminal returns | bootstrap, Student copula | library | exploratory | inline evidence | platform data and passed |
| `network.gnn` (`/api/network/gnn`) | supervised node regression (simulated task) | `network.gnn` | paired DM on squared error | ridge own, MLP without graph, ridge neighbour mean | library | exploratory | inline evidence | never (simulated) |
| `derivatives.deep_hedging` (`/api/optionslab/hedging` kind deep, `assets.option_models.hedge_report`) | hedging objective | `hedging.deep` | exponential-utility paired test plus CVaR rule | none, delta (band reported) | library | exploratory | inline evidence | never (simulated) |
| `mathlib.neuralsde` / `demo_nsde` | numerical / calibration | `sde.neural` | NONE (runner not implemented) | none | generated-path demo, labelled | own series: exploratory only | refused | refused |
| `models.pinn` | numerical solver | `pinn` | NONE (runner not implemented) | none | library, no caller | exploratory only | refused | refused |
| `models.graph_forecast` | supervised forecasting with a graph | `graph.forecast` | NONE (runner not implemented; no VAR baseline) | none | library, no caller | exploratory only | refused | refused |
| `rl.deep` (DQN, DDPG, TD3, SAC, PPO) | RL control | `rl.deep` | NONE (runner not implemented) | none | library, no caller in src | exploratory only | refused | refused |

Families are not forced onto the forward-return ladder: generative models are scored on scenario quality, hedgers on hedging objectives, solvers on numerical residuals/analytic solutions, RL on episode returns. The ladder is used only for forecasters of forward returns.

## 2. Gaps, bypass paths and inconsistent enforcement found by the audit

Fixed in this change: (a) `assets.option_models.hedge_report` (CLI `quant models`, `/api/models`) trained a deep hedger with no policy: its deep row now carries a benchmark status against no hedge and delta (simulated, never promotable); (b) `quant scenarios` called `scenarios.report.run` with learned generators and no policy: it now has `--research-mode` and runs the formal benchmark by default; (c) chronos / timesfm and the factor MLP were unguarded; (d) the distributional `ensemble` uncertainty kind (a ProbabilisticNN ensemble) was unguarded; (e) a neural model could be promoted through `ml.gates.authorize_stage` on the other gates alone.

Fixed in round 2 (verifier defects A1, A2, B1, B2, B3, C1, D1, D2):
- A1: `framework.validate.check_causality` runs its perturbed copy under `mllab.gate.diagnostic_scope(reference, cutoff, reason)`: the copy reuses the real data's ladder ONLY when it equals the reference up to the cutoff (same columns and index; an edit before the cutoff is refused), and each use is logged with mode `diagnostic`. An ordinary run on perturbed prices is still refused. `tests/test_strategies.py` records a real ladder for its synthetic bundle (no blanket disable).
- A2: the `ml.factor_mlp` text no longer promises a backtest `research_mode`; the backtest routes have only the operator opt-down (`QUANT_BENCHMARK_GATE=flag`, labelled unvalidated).
- B2: `/api/ml/forward/step`, `/api/ml/strategy/controls`, `/api/ml/allocation/compare` and `/api/ml/rebacktest` call `ml.gates.downstream_benchmark_status`: an experiment recorded `unvalidated` (neural trained under flag, or an ensemble with unrecorded members) is refused unless the body sets `acknowledge_unvalidated: true`; every reply carries a `benchmark` label. A neural experiment saved before the status record existed is labelled `benchmark_status_unrecorded` and allowed (a stated limit: legacy rows are not retro-classified).
- B3: `guard_data` returns a label dict (`validation_status` `unvalidated` or `benchmark_recorded`, `promotion_eligible` always False) and `ForecastPanel.validation` carries it from deep_window, deep_representation, chronos, timesfm and the factor MLP.
- C1: the mathlib neural SDE on a user series honours the operator floor (exploratory refused under `QUANT_BENCHMARK_GATE=enforce`).
- D1: `paired_loss_test` applies the Harvey-Leybourne-Newbold correction with a Student t reference (see KNOWN_LIMITATIONS for the Monte Carlo); evidence needs `n_eval >= 30` (`policy.MIN_EVAL`).
- D2: GNN evidence aggregates the (date, node) losses to one mean loss per date before the DM test, and `n_eval` is the number of test dates.

Still open (not fixed, stated):
1. Library functions are unguarded by design (T1): `distributional.pipeline.make_model`, `scenarios.generators`, `derivatives.deep_hedging.train`, `network.gnn.fit_node_regressor`, `models.pinn`, `models.graph_forecast`, `rl.deep`, and scripts such as `scripts/run_distributional_studies.py` call them directly. Only `ml.models.make_model` guards at factory level, so enforcement is inconsistent between families.
2. Neural SDE (own series), PINN, graph forecasting and deep RL have no benchmark runner; their formal tier is refused and no baseline is implemented.
3. ML-path torch models, deep_window / deep_representation, chronos / timesfm and the factor MLP are checked only for the existence of a ladder on the same data; the network is never compared with it (`ml.gates` refuses their promotion instead).
4. (Fixed in round 2, defect B1.) `ExperimentRegistry.log_experiment` now writes `benchmark_status.json` (every member kind, the neural kinds, the gate mode, `validation_status`) into the experiment directory; `benchmark_promotion_block` reads it and refuses an ensemble with a neural member, and an ensemble with no such record is refused (fail closed).
5. The GNN and hedging evidence is simulated (promotable_sources empty); no platform GNN or hedging study exists.
6. Distribution routes `worlds`, `audit` and ensemble-uncertainty with a neural model have no formal runner.
7. The `portfolio_engine` density models are a fixed non-neural whitelist (`DENSITY_MODELS`); verified, no bypass.
8. `mathlib.signatures` imports torch for a differential-equation solver demo only; classified T1.
9. `books/catalog` lists models by name; it executes nothing.
10. The record stores are editable files: an integrity control, not a security boundary.

## 3. Audit of the four target families (`ml.targets`, `mllab.core.platform_panel`, `mllab.targets_eval`)

| Family | Definition (as coded) | Unit | Point-in-time status | Eligibility rule | Recommended benchmark contract |
|---|---|---|---|---|---|
| rank | percentile rank of `fwd_ret_h` across the assets on the date (ties: pandas average); needs a cross-section | rank in (0, 1], NOT a return | uses the date's own forward cross-section as the label only; features at t | ladder of family `rank` on the same data identity; never an executable return (`ml.contracts` refuses it in cost-aware and allocation paths) | Spearman IC with HAC t, rank ICIR, top-minus-bottom spread of REALISED returns, score stability; the baseline ladder must be scored on the same family |
| riskadj | `fwd_ret_h` divided by the trailing 63-day volatility scaled to the horizon (min 40 observations) | return per unit volatility, NOT a return | volatility ends at the decision date (tested by perturbing later prices) | ladder of family `riskadj`; refused as a return | association with the label, vol-adjusted spread and IR, correlation of the score with trailing volatility (a pure volatility score must be flagged), IC against the raw return |
| resid_ret | `fwd_ret_h` minus beta times the benchmark return, beta from the trailing 252 days ending at the decision date, ONE factor | decimal return relative to the benchmark | loading is PIT; no size/value/momentum factor data exist on the platform | ladder of family `resid_ret` with the same benchmark; usable as a return only dollar-neutral | residual IC, correlation of the score with beta and long-short portfolio beta (neutrality), residual spread and IR; multi-factor residuals need PIT factor data (absent) |
| sector_ret | `fwd_ret_h` minus the group mean on the date; asset with no peer has no label | decimal return relative to the group | NOT point in time: the group map is the bundle's static asset classes; Section 5 `PitUniverse` records membership, not classification | ladder of family `sector_ret` bound to the group-map hash; the ladder records `classification_pit: false` | within-group IC, sector-relative IC, group-neutral spread and IR, sector tilt; promotion-ineligible while the map is static; requires a PIT classification store to lift |

Audit findings: (i) the ladder label is lag 0 and demeaned per date, but an ML request's own label lag is not compared with the ladder's (stated limit); (ii) purge equals the horizon, embargo 0, recorded in the ladder partition; (iii) the `excess_ret` ladder deliberately does not unlock a derived family and the reverse; (iv) existing eligibility is unchanged for every target outside the four approved ones: `fwd_vol`, `direction`, `topbottom`, `barrier` and the others stay refused (fail closed).
