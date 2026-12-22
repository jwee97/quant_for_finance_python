# Alpha Lab and Machine Learning Lab expansion (MASTER_SPEC sections 13 and 14)

Status: every row below is **Implemented, unverified** (see `tracking/updates/alpha_ml.json`): an implementer's own evidence, not an independent verification. Nothing here is an empirical finding about a market:
simulated worlds show that methods recover what was put in; the one illustration on the bundled ETF prices is reported as it came out.

## Where it is

* Backend: `src/alphalab/` (`world`, `signal_eval`, `orthogonal`, `interact`, `crowding`, `economics`, `combine`, `monitor`, `discover`, `lifecycle`, `dashboard`) and `src/mllab/` (`core`, `ablate`, `frontier`, `shift`, `economics`, `uncertainty`, `stability`, `online`, `leakage`).
* API: `GET /api/alphaexp/catalog`, `POST /api/alphaexp/{ic,factors,economics,combine,evidence,dashboard}` and `GET /api/mllab/catalog`, `POST /api/mllab/{ablation,transfer,evaluation,stability,training}`
  (`src/webapp/alpha_lab_api.py`, `ml_lab_api.py`, built on `alpha_ml_common.py`). Each analysis declares its fields once; the same declaration validates the request (booleans, strings, `null` and non-finite
  numbers are refused with a 400; unknown keys are refused; every number is range-checked; caps are checked before anything is allocated) and builds the page's form.
  A request whose honest estimate exceeds 6 s runs as a background job; one above 300 s is refused with the estimate. The estimates are measured on this code and tested (`actual <= 2 x estimate + 1 s`).
* UI: `src/webapp/static/alpha_ml.js` mounts a card under the **Alpha & Portfolio Lab** page and under the **Machine learning** page (through the `alpha_ml` slot lines; neither page's script was edited: a
  MutationObserver re-mounts the card after a page redraw and its state survives). Controls are generated from the catalogue; results are generic blocks (tables, key-value tables, line and bar charts,
  notes) with the source labelled, assumptions and limitations in a collapsible, and a run manifest for ML results.
* Tests: `tests/test_alpha_ml_*.py`, `tests/test_mllab_*.py`, `tests/test_webapp_alpha_ml_browser.py`, `tests/test_alpha_ml_docs.py`.
* Studies: `python scripts/run_alpha_ml_studies.py` writes `reports/alpha_ml_studies.json` (seed 2026, single thread, about 3 minutes); the numbers at the bottom of this page are generated from it.

## Sources, and what each may say

* **simulated**: seeded worlds with a known truth (`alphalab.world.simulate_alpha_world`, `mllab.core.simulate_panel`, two-market and covariate-shift worlds). A result says the code recovers what was put in.
* **platform**: the bundled daily prices (HISTORICAL), restricted to the **train and validation** segments of the platform's default segment plan (`ml.splitters.segment_plan`, 20% validation, 15% test, 15% forward
  from the end): the protected test and forward segments of ML experiments are never read, no saved experiment is read, and the NVDA/MU final holdout is untouched. A history too short to leave them alone is refused.
* **user_file**: numbers typed into a request (the promotion policy's evidence).

Prediction, association and causation: an IC, a regime-conditional IC, a permutation importance and an interaction coefficient are associations between a signal and a later return. Nothing here is a causal claim.
Simulated, historical, replicated and prospective results are labelled in the payload (`source`, `source_text`) and on the page; **no result is prospective**: a commitment of a signal built from bundled history is a
replay and the ledger says so.

## Section 13: Alpha Lab

| Row | What it does | Mathematics and assumptions |
|---|---|---|
| 13.01 cross-sectional and time-series IC | `ic.ic_series` (reused); `signal_eval.time_series_ic` | the per-asset correlation over time (timing skill) against the cross-sectional IC (ranking skill); interval by a circular block bootstrap over dates, which keeps cross-asset dependence |
| 13.02 rank IC | `signal_eval.rank_ic_report` | Spearman, Pearson and winsorised Pearson with HAC t; for a bivariate normal `E rho_S = (6/pi) asin(rho/2)` |
| 13.03 IC information ratio | `signal_eval.ic_information_ratio` | `IR = mean/sd`; `se = sqrt((1 + IR^2/2)/n)` inflated by the HAC ratio; block-bootstrap interval; with N assets and true correlation rho, `IR ~ rho sqrt(N-1)/(1-rho^2)` |
| 13.04 conditional IC | `signal_eval.conditional_ic` | bins are expanding quantiles of the state's own past (point in time); regression `IC_t = a + b z_(t-1)` with a HAC standard error |
| 13.05-06 decay, half-life | `ic.lagged_ic`, `fit_decay` (reused); `signal_eval.decay_report` | `IC(k) = IC(1) exp(-(k-1)/tau)`, half-life `tau ln 2`, bootstrap interval; a decay rate of an insignificant IC is not reported |
| 13.07 orthogonalisation | `orthogonal.orthogonalise` | sequential Gram-Schmidt (order matters) or Loewdin `X (X'X)^(-1/2)` (closest orthonormal set), per date |
| 13.08 neutralisation | `orthogonal.neutralise` | weighted least squares residual on exposures and group dummies per date; exactly orthogonal to them; a signal that is a combination of the controls leaves nothing |
| 13.09 marginal contribution | `orthogonal.marginal_sharpe`, `leave_one_out`, `incremental_ic` | exact identity `SR2(K+1) - SR2(K) = (alpha/sigma_eps)^2` (checked to 1e-10); a new stream that is, to rounding error, a combination of the existing ones is reported as `collinear` (no marginal contribution, t undefined) instead of rounding noise over rounding noise; duplicated existing books do not raise |
| 13.10 redundancy | `orthogonal.redundancy_report` | mean cross-sectional correlation, VIF, average-linkage clusters, effective number `K^2 / sum C` after sign alignment (a signal and its negative are the same information; strongly correlated pairs are aligned first, and when the signed sum would still imply more than K distinct signals the signs are flipped greedily to maximise `s'Cs`, which is at least K for every sign-locally-optimal vector, so the number never exceeds K; `sign_flipped` lists them) |
| 13.11 interactions | `interact.interaction_study`, `friedman_h2` | Fama-MacBeth product term and a dependent double sort must agree; H^2 is 0 for an additive model, 1 for a pure product, 1/3 for `x1 + x2 + x1 x2` |
| 13.12 factor timing | `interact.factor_timing` | walk-forward regression of the factor's next return on lagged states; OOS R^2 against the expanding mean, Clark-West, sign restriction, timed strategy net of costs |
| 13.13 crowding | `capacity.crowding_report` (reused); `crowding.comomentum` | average pairwise correlation of market-adjusted returns within the winners and losers (idea of Lou and Polk; not a replication) |
| 13.14-15 breadth, independent bets | `breadth.*` (reused); `crowding.alpha_bets` | `K^2 / sum C`, participation ratio, Meucci's entropy, the IR the combination implies |
| 13.16 capacity | `capacity.*` (reused); `economics.capacity_closed_form`, `capacity_for_book` | with `T` the TRADED notional per year (purchases plus sales, twice the one-way turnover; feeding the one-way figure understated the cost 2.83 times and overstated capacity): `net(A) = g - T (c + kappa sqrt(A))`: `A0 = ((g/T - c)/kappa)^2`, `A* = ((g - Tc)/(1.5 T kappa))^2` |
| 13.17 break-even costs | `economics.breakeven_cost` | `c* = mean(g)/mean(tau)` with `tau = sum|dw|` the TRADED notional (purchases plus sales; `signal_book()["turnover"]`), the cost being paid on every traded dollar, so it is a cost per traded dollar and a round trip pays it twice; one-way turnover (`turnover_one_way`, half of `tau`) is the unit of the AR(1) closed form and of the promotion policy's cap. Block-bootstrap interval and the cost that keeps a t target |
| 13.18 turnover | `economics.turnover_report` | for a standardised AR(1) signal the one-way turnover of the gross-1 book is `sqrt((1 - phi)/2)`; `phi` is recovered from the lag-1 RANK autocorrelation `rho_S = (6/pi) asin(phi/2)` as `phi = 2 sin(pi rho_S/6)` (using `rho_S` itself was about 5% high / 10% short at `phi = 0.9`) |
| 13.19 combination | `combine.walk_forward_combination` | optimal weights `w proportional to C^(-1) rho` (which equal the regression coefficients when `y = beta'z + e`), IC `rho' C^(-1) rho`; IC weighting is optimal only for uncorrelated signals |
| 13.20 Bayesian weighting | `combine.bayes_ic`, `bayes_weights`, `walk_forward_combination("bayes")`, `local_level_filter` | normal-normal empirical Bayes: shrinkage `B = s^2/(s^2 + tau^2)`; the posterior means feed weights `(C + ridge I)^(-1) theta_post` that are evaluated out of sample and point in time against the other methods; Kalman local level, filtered only (its default observation variance is the EXPANDING variance to each date; the page's drift scale is an ABSOLUTE sd per period typed by the user, never estimated from the series) |
| 13.21 regime-conditioned | `combine.regime_weights` | regime-specific mean IC weighted by FILTERED probabilities, IC of date u used from u + horizon |
| 13.22 deterioration monitoring | `monitor.monitor_ic` | Page CUSUM calibrated by simulation to a target run length and an e-detector (`P(alarm by n) <= alpha n`), reference from the burn-in only |
| 13.23 adjusted discovery | `discover.discover`, `simulate_discovery` | Bonferroni, Holm, BH, BY, effective-test Sidak, Reality Check, e-BH on a whole family; error rates with Wilson intervals |
| 13.24 prospective validation | `lifecycle.commit_signal`, `settle_from_prices`, `prospective_evidence` on the platform's immutable ledger | replays never count (classification rests on the ledger's clock and the decision timestamp: a declared label start later than `MAX_FILL_LAG_BDAYS` = 1 business day after the decision, the first return day settlement actually uses is capped); an incomplete window does not settle; sequential evidence on settled prospective decisions only, thinned by at least the horizon STORED with the commitments (a smaller horizon passed is reported in `horizon_note` and not used; a larger one thins harder) |
| 13.25 promotion and retirement | `lifecycle.Policy`, `evaluate_stage` | declared thresholds; missing evidence fails; a retirement trigger overrides; a hashed record covering policy, evidence, stage, assumed cost and planned capital; typed evidence must be a finite number in its domain (a share in [0, 1], counts and capacity not negative) |
| 13.26 dashboards | `dashboard.compare_signals` | quality, economics, redundancy, family-wise evidence and portfolio construction (`breadth.constrained_transfer`) side by side |

## Section 14: Machine Learning Lab

| Row | What it does | Mathematics and assumptions |
|---|---|---|
| 14.01 feature ablation | `ablate.feature_ablation` | refit without a group and permute the group within each test date; the two can differ for duplicated features |
| 14.02 model ablation | `ablate.model_ablation`, `component_variants` | one component removed at a time, paired HAC test of the daily IC difference |
| 14.03 complexity frontiers | `frontier.complexity_frontier` | in-sample and out-of-sample IC along a path; ridge degrees of freedom `sum s^2/(s^2 + lambda)` (the trace of the hat matrix); one-standard-error rule |
| 14.04 linear versus nonlinear | `ablate.benchmark_ladder` | each model against the best simpler one, Holm-adjusted |
| 14.05 cross-market transfer | `ml.transfer.run` (reused), `shift.simulate_two_markets` | disjoint source and target assets, cutoff in time, scaler fitted on the source only, negative transfer a result |
| 14.06 temporal transfer | `shift.temporal_transfer` | a frozen early fit against rolling refits |
| 14.07 domain adaptation | `shift.importance_weights`, `coral` | density-ratio weights from a logistic discriminator; CORAL makes the source covariance exactly the target's; neither repairs a changed labelling function |
| 14.08 shift detection | `ml.drift` (reused), `shift.c2st`, `mmd_test`, `panel_block_groups` | PSI and KS (BH over features), cross-validated classifier AUC and MMD with a BLOCK permutation of consecutive dates (block length about twice the autocorrelation time, `ceil(2/(1-phi))`, at most one seventh of the dates, from the features' persistence (`shift.block_plan`; the page shows phi, the block used and needed, the number of blocks and a `size_controlled` flag, and WARNS that the joint p-values must not be read when the history is too short for the persistence), whole blocks held out in the cross-validation; the row-wise permutation rejected 53% (C2ST) and 80% (MMD) of stationary persistent panels at a nominal 5% in our study (about 95% and 85% for the verifier)), MMD with the closed form `2 sqrt(s^2/(s^2+2)) (1 - exp(-d^2/(2(s^2+2))))` for two normals |
| 14.09 regime-conditioned evaluation | `economics.regime_ic` | the model's out-of-sample IC by causal state bins |
| 14.10-11 economic losses, utility training | `economics.economic_scores`, `train_utility` | positions are sized with a variance known at the decision (the training window's, or the expanding variance of labels known at each date), never the variance of all evaluated labels; in the quadratic case `beta = beta_OLS/(gamma sigma^2)` exactly; a cap and a trading cost break the identity |
| 14.12 calibration | `uncertainty.interval_report`, `pit_uniformity` | static Gaussian versus rolling conformal coverage, Wilson intervals, PIT |
| 14.13-14 disagreement, diversity | `uncertainty.disagreement`, `ensemble_diversity` | `(fbar - y)^2 = mean (f_i - y)^2 - mean (f_i - fbar)^2` exactly; `sigma^2 (rho + (1 - rho)/M)` for equicorrelated members |
| 14.15-16 feature and importance stability | `stability.feature_stability`, `importance_stability`, `stability_selection` | PSI by block, Kendall W over DISJOINT blocks (overlapping expanding refits would agree by construction), selection frequency over subsamples |
| 14.17 adversarial robustness | `stability.linear_worst_case`, `attack_model`, `robustness_curve` | for `f = w'x + b` the worst change within an l_inf ball is `eps |w|_1` (dual norm); the attack attains it |
| 14.18 sensitivity | `stability.input_sensitivity` (lab-level; `ml.sensitivity` is NOT used: it works on saved experiments, which the lab never touches) | average finite-difference derivative and first-order variance share (`b_j^2 / sum b^2` for a linear model) |
| 14.19 hyperparameter optimisation | `ops.hpo.Study` (reused) | search on an early window with every trial counted, a selection report, the chosen setting scored on later dates |
| 14.20 nested temporal validation | `leakage.nested_tuned_walk_forward` (lab-level; `ml.nested` is NOT used) | choice on an inner window of each training block; the outer test block takes no part (tested by rewriting its labels) |
| 14.21 experiment tracking | a manifest on every lab result (lab-level; `ml.registry` experiment tracking is NOT used) | request hash, data hash, seed, library versions; `repro` re-runs and compares |
| 14.22 champion-challenger | `online.champion_challenger` (lab-level; `ml.champion` is NOT used) | anytime-valid comparison of daily ICs (`validation.sequential.compare_forecasters`) |
| 14.23 online learning | `online.RLS`, `online_ridge`, `Hedge` | RLS equals the batch forgetting ridge exactly; Hedge regret `<= ln(N)/eta + eta T/8` |
| 14.24 decay detection | `online.model_decay` (`ml.drift.performance_drift` is NOT used) | the monitors of `alphalab.monitor` on the model's IC |
| 14.25 continual learning | `online.continual_linear`, `ewc_solution` | EWC in the linear-Gaussian case: `theta = (S_B + lam F)^(-1) (m_B + lam F theta_A)` |
| 14.26 prospective evaluation | `ml.prospective` (reused) | commitments `model:<name>@<version>`; replays never count |
| 14.27 leakage and benchmarks | `leakage.run_audit`; `ablate.benchmark_ladder`; `gate.check`, `gate.guard` | selection, tuning, overlapping labels, graph construction and scaling on pure-noise panels; platform ladder runs are recorded and EVERY route that builds a neural model checks for one run on its data at the network's horizon (the ML API's experiment-configuration step, which train, tune, search, comparison, optimisation, null controls and plan candidates all pass through; `training_api.prepare` even with `checkpointing: false`; the graph networks gcn / gat included; `run_experiment` for library callers under the operator's floor); the DEFAULT is `enforce` (owner decision): a missing ladder REFUSES the build with the way forward; `flag` (warn, record and train) and `off` (needs a recorded `benchmark_override` reason, status `overridden`, a BENCHMARK WAIVED warning) are explicit opt-ins only (request field `benchmark_gate`, CLI `--benchmark-gate`, or `QUANT_BENCHMARK_GATE=flag`); an explicit `QUANT_BENCHMARK_GATE=enforce` is a floor that no request can lower; a garbage `benchmark_gate` is refused on every route, logged, and never unlocks a network; the opt-down a request was approved for travels into its job thread; `GET /api/ml/benchmark-gate` shows the mode, the recorded ladders and the counts and latest events (refusals included); the ML workspace's refusal banner has a 'Run the benchmark first' action (it records the ladder on the platform panel with its dataset identity, so it unlocks the platform's default universe at that horizon); the gate looks at EVERY model a request builds: the model's own kind, the members of an ensemble (`members='lstm,ridge'`), any model nested in its settings and the `kinds` a search will try; the request-level `benchmark_gate` / `benchmark_override` of a request apply to all of its sub-steps (a comparison's models, a search's trials); every neural build and every REFUSED attempt is logged in `mllab/gate_events.jsonl` (route, mode, status, reason), and every `/api/ml/*` response that builds a neural model carries `benchmark_gate` (status, mode, warning), not only a checkpointed `/api/ml/train`; a complex model is shown against the best simpler one |

## Limitations (what is not done or not claimed)

* Simulated worlds are the only place a result can be compared with a truth; platform results come from 15 bundled ETFs: cross-sectional statistics on so few assets are noisy, and the platform illustration below is not a claim of alpha.
* HAC t statistics for overlapping horizons are approximate in short samples; row-level tests (KS, C2ST, MMD, PIT) ignore dependence between rows of one date and are optimistic.
* Multiple-testing corrections cover the family tried in ONE request; they do not count earlier looks at the same data or other families. The e-BH route is conservative.
* The empirical-Bayes intervals under-cover (hyper-parameter uncertainty ignored), measured below.
* The effective-test Sidak correction is a mildly liberal heuristic (the verifier measured 7.5% family-wise error at a nominal 5%); Holm's measured family-wise error (6.2%, Wilson interval 2.7% to 13.8%) is consistent with 5%, not shown to be below it. The IC information-ratio HAC interval covers about 91% at a nominal 95% (600 dates, horizon 4). The Siegmund ARL approximation was within 1% of the exact value at the calibrated thresholds.
* The dashboard's 'portfolio construction' columns are this module's own forecast-to-long-only-QP step (`breadth.constrained_transfer`), not the section-18 engine (`src/portfolio/engine` now exists, implemented and unverified, and is not wired into the dashboard).
* BENCHMARK GATE SCOPE, stated plainly: the gate covers the ML EXPERIMENT PATH and the backtest `deep_window` and `deep_representation` forecasters (`strategies/deep.py` and `strategies/representation.py` call `gate.guard_data` before every fit; under `flag` they write a `gate_events` row (status satisfied/missing) and a FLAGGED RuntimeWarning: the same ladder rule, applied to the backtest bundle's prices at the model's horizon, default `enforce`; a backtest on data no ladder was run on is refused, and a causality check that perturbs the later data is different data and needs its own ladder) (the ML path being: the ML API routes, `training_api.prepare`, `run_experiment` and the model factory `make_model`, which the CLI, saved-experiment re-runs, multiseed, retraining, simulation and frozen evaluation use; ensemble members written `kind[setting=value;...]` are read through the brackets; the reinforcement-learning agents ppo, sac and recurrent_ppo of that path are covered). Neural training elsewhere is NOT behind the gate: the distributional neural networks, the network (graph) similarity GNN, deep hedging, the mathlib neural SDE, and the Scenarios tab's neural generators `wgan_gp`, `factor_vae` and `diffusion` (`POST /api/scenarios/run` trains them with no ladder; they are generative models of return paths, not forecasters, so the forecasting ladder is not their benchmark: documented, not gated). The CLI and library callers find the ladder record through the web app's root, else `QUANT_APP_ROOT`, else the repository root.
* BENCHMARK GATE OWNER DECISIONS and WINDOW LIMIT: OWNER DECISIONS (neural trainers deliberately left ungated, documented; revisit only on the owner's word): distributional MDN / ProbabilisticNN, Scenarios `wgan_gp` / `factor_vae` / `diffusion` (generative models of paths, not forecasters), `chronos` / `timesfm` (pre-trained zero-shot models: nothing is trained), `ml_factor_model` kind `mlp` (sklearn MLPRegressor with 8 hidden units, the ladder's own nonlinear rung), the network GNN (simulated task), deep hedging (simulated paths), the mathlib neural SDE (simulated paths); library-only, reachable from no route (tests and scripts): `pinn`, `graph_forecast`, `rl.deep`. Classification of every neural trainer in `src` (gated / documented-ungated / library-only) is enforced by `tests/test_verify_mllab_gate_round8_api.py::test_inventory_every_neural_trainer_in_src_is_classified`. LADDER WINDOW LIMIT, quantified: an unset request end reads the whole history, and rows after the ladder's end are not compared with it (on the repository's real bundle 28.2% of the rows, 1468 of 5211, 5.9 years, follow the ladder's end 2020-11-12). The unlock rule is unchanged; `GET /api/ml/benchmark-gate` now returns `ladder_windows` and `window_limit`, and every refusal names the ladder's window.
* BENCHMARK GATE POLICY, stated plainly: the specification says benchmarks are REQUIRED before complex neural architectures and the owner approved enforcement (Dec 18): the default is `enforce`. `flag` and `off` exist only as explicit, labelled opt-ins. WHAT THE GATE CHECKS: that a ladder RECORD exists in `mllab/ladders.jsonl` under the app root that was run on the data the network trains on (round 7 of the verification found that a ladder keyed by horizon alone unlocked a network on another universe). Each record carries a DATASET IDENTITY: the ordered universe, the price window (start, end), the label (`excess_ret_h`, the h-day forward return demeaned across the universe), the feature specification, the horizon, a content fingerprint of the panel actually used and a fingerprint of each asset's price history over the window. THE RULE: source `platform`; the same horizon; the request's target a forward-return target (`fwd_ret` or `excess_ret`, the label the ladder measured; `fwd_vol`, `direction`, `rank`, `barrier` and the other targets are not); the request's universe a SUBSET OR EQUAL of the ladder's (a ladder on a wider panel is evidence about a narrower one, never the reverse); an explicit request `start` / `end` inside the ladder's price window (an UNSET `start` / `end` is NOT bounded: it reads the WHOLE available history, while the ladder stops at the validation end because the protected segments are never read, so data after the ladder's window is not fingerprinted and not compared; this was considered and left as it is, because requiring the request window to lie inside the ladder window would refuse the ML page's default request after 'Run the benchmark first' on the real bundle, whose history runs years past the ladder's end; the fingerprint covers the window the ladder measured, and a request that wants the check on its later data sets an explicit `end`); and the price history of every requested asset over the ladder's window identical to what the ladder read (a different history under the same ticker is refused). Containment rather than equality is the rule chosen; equality would refuse a one-asset or shorter-window experiment that a wider ladder fully covers. The refusal names which of horizon / target / universe / dates / fingerprint / identity differs. The record must be a ladder: DISTINCT models, including naive and a linear baseline (ridge, lasso or enet); `['naive', 'naive']` is not a ladder. A LEGACY record without a dataset identity never unlocks: the refusal says to re-run the benchmark; `benchmark_gate: flag` is the explicit way past it. The model factory (CLI, saved-experiment re-runs) cannot see the data and requires only a valid ladder with an identity at any horizon. WHAT IT DOES NOT CHECK: that the ladder used the network's FEATURE set (the ladder's panel is the lab's eight price features), that the network beat the baselines (it is not required to win), or that the record is genuine: anybody with write access to the app root can append a record (with a matching identity). A damaged line in `ladders.jsonl` or `gate_events.jsonl` is skipped with a logged warning (a valid ladder after it still counts; `GET /api/ml/benchmark-gate` does not fail on damaged files); `benchmark_override` is at most 500 characters. It is a POLICY AND INTEGRITY control against forgetting the benchmark, NOT a security boundary. Tests that train networks record a real ladder through the `benchmark_ladder` fixture; none switches the gate off. S14.0.27 is Implemented — unverified: the enforcement change awaits an independent re-verification.
* BENCHMARK POLICY REGISTRY (owner decisions 1 and 2, Dec 22; `src/benchmarks/policy.py`, `GET /api/ml/benchmark-policies`). OWNER DECISIONS that replace the earlier 'deliberately left ungated' list: every research-facing complex neural architecture has a TASK-SPECIFIC policy. The forward-return ladder is the benchmark of the ML path, `deep_window`, `deep_representation`, `chronos` / `timesfm` (naive and ridge required; seasonal naive not applicable) and `ml_factor_model` kind `mlp` (naive, ridge, enet). The distributional MDN / ProbabilisticNN (walk-forward CRPS against constant normal, constant Student t, historical and volatility-scaled normal), the Scenarios generators `wgan_gp` / `factor_vae` / `diffusion` (held-out energy score against bootstrap and copula), the network GNN (against ridge, MLP without the graph and ridge on neighbour means) and deep hedging (no hedge and delta; utility test plus a CVaR rule) run their baselines INLINE on one partition and one tuning budget; the verdict is a paired one-sided Diebold-Mariano test against the best required baseline at the recorded level, never a universal threshold. The neural SDE (own series), `pinn`, `graph_forecast` and `rl.deep` have a policy but NO runner: exploratory-only. FOUR TIERS: (1) low-level library execution, no certificate; (2) exploratory: only with the explicit `research_mode: "exploratory"`, the output carries `validation_status: "unvalidated"` and is never promotion-eligible, and `QUANT_BENCHMARK_GATE=enforce` removes the mode; (3) formal (the default): the task's benchmark is required and its verdict (passed or failed) is stored, a failed benchmark is a preserved negative result that makes the model promotion-ineligible; (4) promotion and downstream strategy eligibility need a passed verdict on platform data (`ml.gates.authorize_stage` refuses neural model kinds, `benchmarks.policy.promotion_check` fails closed). The labs show the status as a badge; the refusal text names the way forward. The exploratory mode is a SPEC DISCREPANCY awaiting owner approval (KNOWN_LIMITATIONS.md). TARGET FAMILIES: `rank` (Spearman IC, rank ICIR, top-minus-bottom quantile spread, ranking stability), `riskadj` (association with the volatility-scaled label, vol-adjusted spread and information ratio, correlation with trailing volatility), `resid_ret` (residual IC, factor neutrality, residual spread; one factor, the benchmark) and `sector_ret` (within-group IC, sector-relative IC, group-neutral spread; the platform's group map is static, not point in time) are approved forward-return-derived targets: the ladder route takes `target`, records the family's metrics and unlocks only a network on the SAME family and data identity (`QUANT_BENCHMARK_GATE=enforce` keeps it so). Ranks, normalised scores and residuals are not executable returns (`ml.contracts`).
* Prospective model evaluation (S14.0.26): `model_created`, `data_cutoff` and `fit_cutoff` are CALLER-SUPPLIED and cannot be proved from inside the platform (the artifact hashes are recorded but not verified); only the ledger's clock and the decision timestamp are trusted. The classification is deliberately conservative: a commitment written more than one business day after its decision is a replay, so a strategy that waits to commit does not count; nothing here is prospective evidence until real time has elapsed.
* The joint shift tests (C2ST, MMD) are approximate: with persistence phi = 0.9 independent seeds gave size between 2% and 13% at a nominal 5%, and for phi >= 0.99 on a few hundred dates they are not size-controlled at all (the page says so and withholds its reading); see the table in the numbers section.
* The decay half-life estimator is unbiased (40 worlds: mean 3.464 against the truth 3.466); the seed-2026 miss in the studies is a low draw of about 2.6 sd, a single seed's noise, not evidence of bias.
* Regime-conditioned weighting in the simulated study uses the world's true filter (an oracle): its gain is an upper bound.
* Comomentum is the idea of Lou and Polk, not a replication; factor timing is single-factor (the multi-factor SDF-based method of the literature is not implemented).
* Capacity rests on assumed impact and volume; it is hypothetical. The promotion policy's thresholds are conventions.
* No prospective evidence exists: bundled history can only be replayed. Prospective alpha and model validation need elapsed time and a live feed; the mechanics are tested on a simulated clock.
* A deep neural architecture is not trained anywhere in this lab; the benchmark ladder is the gate such a model must pass. Continual learning is the exact linear-Gaussian case, not a neural one.
* The Meinshausen-Buhlmann error bound is quoted with its assumptions unchecked. The Siegmund ARL approximation is as recalled and compared with simulation.
* Leakage audits quantify the mistakes on pure-noise panels; they certify no platform experiment. The scaling audit finds no harm for a cross-sectional rank IC and says so.
* Existing modules reused without re-verification (status "Existing, unverified" in the tracker): `ml.transfer`, `ml.drift`, `ml.prospective`, `ops.hpo`. NOT used by the lab, although they cover neighbouring ground at experiment level: `ml.calibration`, `ml.regime_eval`, `ml.sensitivity`, `ml.nested`, `ml.registry` (experiment tracking), `ml.champion`; rows 14.18, 14.20, 14.21 and 14.22 are lab-level implementations.

## References

See `RESEARCH_REGISTRY.md`, rows AM1-AM17: every record was checked by web search at abstract level on 2026-12-07 unless the row says otherwise; none of the papers' numbers was reproduced.
Lou and Polk (2022) is published in the *Review of Financial Studies* 35(7), not in the *Review of Asset Pricing Studies*.

## Numbers (generated from `reports/alpha_ml_studies.json`)

<!-- numbers:begin -->
**Alpha Lab (SIMULATED worlds with a known truth; seed 2026)**

IC against closed forms (20 worlds, 60 assets, 1000 dates, loading 0.06):

| quantity | closed form | measured |
|---|---|---|
| Pearson IC | 0.0599 | 0.0601 |
| Spearman IC (6/pi) asin(rho/2) | 0.0572 | 0.0575 |
| IC information ratio rho sqrt(N-1)/(1-rho^2) | 0.4617 | 0.4647 |

Decay: true time constant 5 (half-life 3.466); fitted half-life 3.147, bootstrap 95% interval 2.945 to 3.36 (this seed's interval does not cover the truth and the estimate is about 9% short of it; the independent verifier found the estimator unbiased over 40 worlds, mean half-life 3.464 against the truth 3.466, so seed 2026 is a low draw of about 2.6 sd, not a bias: a single seed is not evidence about the estimator).

Marginal Sharpe identity: largest gap |SR2(K+1) - SR2(K) - (alpha/sigma_eps)^2| over 40 draws = 0; false positive rate of the intercept t when alpha is exactly zero: 5.3% [3.3, 8.5] (16/300).

Turnover and capacity against closed forms:

| quantity | closed form | measured |
|---|---|---|
| one-way turnover, signal persistence 0.0 | 0.7071 | 0.7051 |
| one-way turnover, signal persistence 0.5 | 0.5 | 0.4974 |
| one-way turnover, signal persistence 0.9 | 0.2236 | 0.2203 |
| profit-maximising capital A* | 1.83e+07 | 1.83e+07 |

Combination (5 Gaussian worlds, correlated signals, true weights proportional to beta): population IC of the optimal combination 0.346; mean out-of-sample IC: equal 0.3254, ic 0.3348, icir 0.3356, optimal 0.346, s0 0.3379.

Empirical Bayes (15 signals, 250 dates, 400 worlds): MSE ratio of the posterior means to the raw means 0.7751; coverage of the nominal 95% interval 91.5% [90.8, 92.2] (5490/6000) (too narrow: hyper-parameter uncertainty is ignored); bias of the best-looking signal's estimate: raw 0.006, posterior -0.0003.

Regime-conditioned weights (signal sign flips with a hidden regime, ORACLE filter): IC 0.0651 against 0.0061 unconditional (t of the difference 7.103); negative control, random regime probabilities, share of worlds with a significant gain: 0.0% [0.0, 8.8] (0/40).

Monitoring: CUSUM calibrated to ARL0 = 300 simulates 300.6 (Siegmund approximation 317); a one-standard-deviation drop is detected after a median 8.5 dates; runs with a false alarm before the drop: 10.0% [4.7, 20.2] (6/60). With no change, an alarm within 500 dates: CUSUM (ARL0 500) 55.0% [46.1, 63.6] (66/120); e-detector (alpha 0.001, bound P <= 0.5) 25.8% [18.8, 34.3] (31/120).

Discovery, 30 pure-noise signals (family-wise error rate = any false discovery); 80 families, alpha 0.05 (unadjusted family-wise error in theory 0.7854):

| procedure | family-wise error rate | mean false discovery proportion | power |
|---|---|---|---|
| unadjusted_significant | 85.0% [75.6, 91.2] (68/80) | 0.85 | n/a |
| bonferroni | 6.2% [2.7, 13.8] (5/80) | 0.0625 | n/a |
| holm | 6.2% [2.7, 13.8] (5/80) | 0.0625 | n/a |
| bh | 6.2% [2.7, 13.8] (5/80) | 0.0625 | n/a |
| by | 3.8% [1.3, 10.4] (3/80) | 0.0375 | n/a |
| sidak_meff | 7.5% [3.5, 15.4] (6/80) | 0.075 | n/a |
| ebh | 0.0% [0.0, 4.6] (0/80) | 0 | n/a |

Discovery, 5 real signals (population IC 0.04) among 30; 80 families, alpha 0.05 (unadjusted family-wise error in theory 0.7226):

| procedure | family-wise error rate | mean false discovery proportion | power |
|---|---|---|---|
| unadjusted_significant | 80.0% [70.0, 87.3] (64/80) | 0.1953 | 0.9825 |
| bonferroni | 5.0% [2.0, 12.2] (4/80) | 0.0098 | 0.835 |
| holm | 5.0% [2.0, 12.2] (4/80) | 0.0098 | 0.8375 |
| bh | 21.2% [13.7, 31.4] (17/80) | 0.0466 | 0.915 |
| by | 5.0% [2.0, 12.2] (4/80) | 0.0098 | 0.8375 |
| sidak_meff | 5.0% [2.0, 12.2] (4/80) | 0.0098 | 0.8375 |
| ebh | 0.0% [0.0, 4.6] (0/80) | 0 | 0.6675 |

Factor timing: planted slope b = 0.15 (population R^2 0.022) gives out-of-sample R^2 0.0165, timed net Sharpe 1.856 against static 0.1926; with NO predictability (80 worlds) the mean OOS R^2 is -0.0018 and Clark-West rejects in 1.2% [0.2, 6.8] (1/80).

Comomentum of a crowded group (closed form 0.5): winners 0.5007, losers -0.0048. Interaction test false-positive rate in an additive world: 5.8% [2.9, 11.6] (7/120).

**ML Lab (SIMULATED panels with a known truth)**

Benchmark ladder (each model against the best simpler one, Holm over rungs):

| world | ridge | forest | gbm |
|---|---|---|---|
| linear | ridge: IC 0.272 (earns) | forest: IC 0.265 | gbm: IC 0.266 |
| nonlinear | ridge: IC -0.0103 | forest: IC 0.406 (earns) | gbm: IC 0.33 |
| null | ridge: IC -0.0066 | forest: IC -0.0049 | gbm: IC -0.0038 |

Null worlds in which any rung earned its complexity: 5.0% [0.9, 23.6] (1/20).

Feature ablation (linear world; informative = f0, f1; noise = f3-f5):

| group | IC lost on removal (refit) | t | IC lost when permuted |
|---|---|---|---|
| informative | 0.1458 | 15.27 | 0.1965 |
| noise | -0.0002 | -0.3888 | -0.0004 |

Complexity frontier in a pure-noise world (tree depth):

| depth | in-sample IC | out-of-sample IC |
|---|---|---|
| 1 | 0.0351 | 0.0056 |
| 3 | 0.0716 | 0.0114 |
| 6 | 0.1189 | 0.0026 |
| 10 | 0.1811 | -0.0019 |

MMD^2 of two unit normals 1.2 apart: closed form 0.2464, mean of 30 unbiased estimates 0.2376. Size at 5% over 40 null draws of IID rows: C2ST 0.0% [0.0, 8.8] (0/40), MMD 5.0% [1.4, 16.5] (2/40); with a 0.6 mean shift p = 0.0244 (C2ST), 0.0164 (MMD).

Joint shift tests (C2ST with a logistic classifier, MMD) on PERSISTENT panels: the lab's simulated world with AR(1) features of persistence phi, 60 null panels per phi (no shift), 20 assets x 300 dates, 39 permutations, nominal level 5%. A row-wise permutation is anti-conservative on persistent features; the lab's tests permute BLOCKS of consecutive dates with the automatic block length of `shift.block_plan` (about twice the autocorrelation time, `ceil(2/(1-phi))`, but at most one seventh of the dates so that the permutation has enough distinct arrangements) and hold whole blocks out in the cross-validation. `size_controlled` is the plan's own flag: the block used is at least three quarters of the one needed (a first version used one half and flagged phi = 0.99 as controlled, where the measured size was 17% / 12%; the lag-1 estimate of a short sample is biased low, 0.974 for a true 0.99). Rejection rates with Wilson intervals:

| true phi | estimated phi | block used / needed (dates) | plan says size-controlled | row-wise C2ST | row-wise MMD | block C2ST | block MMD |
|---|---|---|---|---|---|---|---|
| 0.0 | 0 | 2 / 2 | 100% of panels | 5.0% [1.7, 13.7] (3/60) | 0.0% [0.0, 6.0] (0/60) | 1.7% [0.3, 8.9] (1/60) | 1.7% [0.3, 8.9] (1/60) |
| 0.5 | 0.4918 | 4 / 4 | 100% of panels | 8.3% [3.6, 18.1] (5/60) | 15.0% [8.1, 26.1] (9/60) | 6.7% [2.6, 15.9] (4/60) | 8.3% [3.6, 18.1] (5/60) |
| 0.9 | 0.8864 | 18 / 18 | 100% of panels | 58.3% [45.7, 69.9] (35/60) | 65.0% [52.4, 75.8] (39/60) | 10.0% [4.7, 20.2] (6/60) | 10.0% [4.7, 20.2] (6/60) |
| 0.97 | 0.9555 | 42 / 45 | 100% of panels | 86.7% [75.8, 93.1] (52/60) | 95.0% [86.3, 98.3] (57/60) | 6.7% [2.6, 15.9] (4/60) | 3.3% [0.9, 11.4] (2/60) |
| 0.99 | 0.974 | 42 / 77 | 0% of panels | 86.7% [75.8, 93.1] (52/60) | 98.3% [91.1, 99.7] (59/60) | 16.7% [9.3, 28.0] (10/60) | 11.7% [5.8, 22.2] (7/60) |

Power of the block tests (40 panels each; feature 0 shifted by the stated multiple of its sd from the split):

| panels | C2ST | MMD |
|---|---|---|
| phi_0.9_shift_0.5_sd_feature_0 | 82.5% [68.0, 91.2] (33/40) | 85.0% [70.9, 92.9] (34/40) |
| phi_0.9_shift_1.0_sd_feature_0 | 100.0% [91.2, 100.0] (40/40) | 100.0% [91.2, 100.0] (40/40) |
| phi_0.97_shift_0.5_sd_feature_0 | 45.0% [30.7, 60.2] (18/40) | 20.0% [10.5, 34.8] (8/40) |
| phi_0.97_shift_1.0_sd_feature_0 | 65.0% [49.5, 77.9] (26/40) | 42.5% [28.5, 57.8] (17/40) |

LIMITATION, stated plainly: with features as persistent as phi = 0.99 the 180 + 120 dates hold about 1.5 independent observations, so no permutation test can control its size and also have power; the page then says NOT SIZE-CONTROLLED and its joint p-values must not be read (the per-feature KS at effective sample sizes is the test to use). Where the table shows the plan flagging a persistence as controlled, the measured size is in the same row; sizes of 2x nominal were measured by the verifier at phi 0.9 with other seeds (5/60 and 8/60), so treat the joint tests as approximate.

Cross-market transfer with a short target history (15% of the dates):

| coefficient correlation of the two markets | verdict | transfer IC | from-scratch IC |
|---|---|---|---|
| 0.95 | inconclusive | 0.3287 | 0.3336 |
| -0.9 | negative_transfer | -0.2668 | 0.3023 |

Domain adaptation, target mean squared error of a linear model:

| world | unadapted | importance-weighted | CORAL | oracle (target labels) |
|---|---|---|---|---|
| covariate_shift | 0.5316 | 0.1685 | 1.635 | 0.1532 |
| no_shift | 0.3469 | 0.347 | 0.3468 | 0.3464 |

Temporal transfer (IC of a frozen early fit in the first and second half of later windows; rolling refit mean):

| world | frozen, first half | frozen, second half | refit |
|---|---|---|---|
| stable | 0.3168 | 0.31 | 0.3128 |
| concept_shift | 0.3157 | -0.0593 | 0.1818 |

Interval calibration (claimed 90%): stable world, static Gaussian 0.8922, rolling conformal 0.8996; after a 2.5x volatility shock (last block) static 0.4826, conformal 0.9008.

Ensemble of 5 equally accurate members with error correlation rho:

| rho | ensemble MSE | closed form sigma^2 (rho + (1-rho)/5) | ambiguity identity gap |
|---|---|---|---|
| 0.0 | 0.2003 | 0.2 | 0 |
| 0.5 | 0.5935 | 0.6 | 0 |
| 0.9 | 0.9227 | 0.92 | 0 |

Importance stability (Kendall W across 5 disjoint blocks): real signal 0.7577, mean of 10 null worlds 0.1913 (unrelated rankings: 0.2). Stability selection frequencies: f0 1, f1 1, f2 0, f3 0.1, f4 0.075, f5 0 ... (planted features f0, f1).

Adversarial robustness of a ridge forecaster (rank IC; eps in standard deviations of the features):

| eps | clean | l_inf attack | random sign noise |
|---|---|---|---|
| 0.0 | 0.3511 | 0.3511 | 0.3511 |
| 0.25 | 0.3511 | 0.3219 | 0.3417 |
| 1.0 | 0.3511 | -0.1013 | 0.2431 |
| 2.0 | 0.3511 | -0.1364 | 0.1621 |

Hedge: regret over its bound sqrt(T ln N / 2) on 60 random sequences: largest 0.526, mean 0.352 (a bound that holds for any sequence is far from tight on random ones). Online ridge IC in the last 30% of dates after a concept shift: remember everything -0.3031, forgetting 0.97 0.2992. Utility training equals OLS/(gamma sigma^2) to 0; with a 60 bp cost and a 0.5 cap the utility-trained forecaster trades 0.0202 against 0.0204 per period for the squared-error one, net utility 0.0046 against 0.0046: NO gain in this configuration.

Leakage audits on panels whose label is PURE NOISE (share of panels with a significant IC, t > 1.96; honest nominal about 5%):

| leak | honest: mean IC, share significant | leaky: mean IC, share significant |
|---|---|---|
| selection | -0.0011, 0.0% [0.0, 11.3] (0/30) | 0.0368, 53.3% [36.1, 69.8] (16/30) |
| tuning | 0.0059, 0.0% [0.0, 16.1] (0/20) | 0.0313, 20.0% [8.1, 41.6] (4/20) |
| overlap | 0.0011, 10.0% [2.8, 30.1] (2/20) | 0.1561, 100.0% [83.9, 100.0] (20/20) |
| graph | -0.0012, 0.0% [0.0, 11.3] (0/30) | 0.169, 100.0% [88.6, 100.0] (30/30) |
| scaling | -0.0045, 5.0% [0.9, 23.6] (1/20) | -0.0046, 5.0% [0.9, 23.6] (1/20) |

**Illustration on the bundled ETF prices (HISTORICAL; HISTORICAL: 15 assets, 2007-04-11 to 2020-11-12 (train and validation segments of the default plan; the protected test segment starts 2020-11-13 and is not read).)**

15 assets. A family of 14 library signals at a 5-day horizon: counts of discoveries unadjusted_significant 6, bonferroni 4, holm 4, bh 5, by 4, sidak_meff 5, ebh 0, passes_hlz_t3 4; Reality Check p 0.006; effective number of tests 4.006.

| signal | mean rank IC | HAC t | Holm p |
|---|---|---|---|
| lowvol_21 | -0.0528 | -3.713 | 0.0029 |
| lowvol_126 | -0.0525 | -3.59 | 0.0043 |
| lowvol_63 | -0.051 | -3.518 | 0.0052 |
| mom_252 | 0.0494 | 3.295 | 0.0108 |
| mom_126 | 0.0368 | 2.507 | 0.1218 |

ML ladder on the platform's 8 price features (rank IC): naive 0 (t n/a), ridge 0.0291 (t 2.04), earns, gbm 0.0162 (t 1.25).
<!-- numbers:end -->
