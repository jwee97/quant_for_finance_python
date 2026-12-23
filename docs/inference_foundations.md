# Statistical inference foundations (Phase II, Wave 3)

Code: `src/validation/{dm_tests, dependent_resampling, model_confidence_set, testing_frontdoor, assumption_registry, selection_leakage, simulation_harness, inference_adapter, inference_studies}.py`.
API: `/api/inference/*` (`src/webapp/inference_api.py`). UI: the "Statistical inference foundations" card on the Research Evidence page, under Sequential Evidence.
Simulations: `python scripts/run_inference_simulations.py` -> `reports/phase2_inference_simulations.json`. Tests: `tests/test_inference_*.py`, `tests/test_time_parse_sweep_wave3.py`.

## Evidence classes used here

* **theorem**: a guarantee proved in the cited paper under stated conditions (the conditions are asymptotic; no finite-sample guarantee is claimed unless the registry says so).
* **simulation**: behaviour measured by Monte Carlo under an ASSUMED generator ("simulation recovery under assumed generator"). Not evidence about markets.
* **empirical**: observed on real data. There is none in this wave.

No reference has been read in full or reproduced. A reference whose bibliographic detail was not confirmed is shown as `UNVERIFIED REFERENCE` (decision OD-17); the registry (`/api/inference/registry`) lists each with its verification level on the ladder
unverified < bibliographic < full text < sections read < assumptions checked < reproduced. Equations below are written from the published algorithms and tested by identities and simulation, not against the papers' tables.

## Diebold-Mariano, HLN, Clark-West, Giacomini-White (`dm_tests`, P28.4.03 / P28.4.02)

Loss differential `d_t = L_a,t - L_b,t`; a positive statistic means A has the larger loss.

* `DM = dbar / sqrt(V / n)`, `V = gamma_0 + 2 sum_{k>=1} w_k gamma_k`, `gamma_k = (1/n) sum_{t>k} (d_t - dbar)(d_{t-k} - dbar)`.
* h-step forecast errors are MA(h-1) under the null, so the default is the rectangular kernel with truncation lag `h - 1` (unbiased for an MA(h-1) process; tested). A non-positive rectangular estimate falls back to Bartlett at the same lag and says so. A lag below `h - 1` is refused.
  Other kernels: Bartlett, Parzen, quadratic spectral (all positive semi-definite; checked against `arch.covariance.kernel` and `statsmodels` S_hac to 1e-10). Lag rules: `horizon`, Newey-West `floor(4 (n/100)^(2/9))`, Andrews (1991) AR(1) plug-in
  (constants cross-read with arch; arch's own data-driven bandwidths use a different plug-in, so the bandwidths themselves are not compared).
* **HLN**: `DM_HLN = DM * sqrt((n + 1 - 2h + h(h-1)/n) / n)`, p-value from Student t(n-1). Applied once: the result carries `statistic` (the one `p_value` belongs to), `statistic_unadjusted` and `hln_factor`. It equals the single-correction nowcast DM
  (`fundamentals.lab.surprise.diebold_mariano`, defect S15.2.05 absent) and the benchmark policy's paired test (`benchmarks.policy.paired_loss_test`) to 1e-10 (tests). The factor is derived for the rectangular kernel at lag h-1 and the 1/n divisor; with other kernels it is an approximation.
* **Clark-West** (nested models): `f_t = (y-f1)^2 - [(y-f2)^2 - (f1-f2)^2]`, one-sided, normal reference (or t(n-1)); the naive DM of the same pair is returned for contrast.
* **Giacomini-White**: `Z_t = h_t d_t`, `W = n Zbar' Omega^{-1} Zbar ~ chi2(q)`; Omega is the uncentred HAC covariance (Bartlett, lag h-1); a constant instrument with `center=True` reproduces DM^2 exactly. Expanding-window forecasts are refused (theory needs a finite window).
* Degenerate input (identical or perfectly collinear losses) returns `degenerate: true` with a NaN statistic, never a large number. NaN/inf/booleans/short series are refused; horizon is a checked positive whole count.

Limitations: asymptotic tests; size can deviate in short samples with long horizons and heavy tails (see the tables). The legacy entry points (`validation.forecast_tests`, `distributional.scoring.skill_test`, `benchmarks.policy.paired_loss_test`, `fundamentals.lab.surprise`) were NOT rewritten (backward compatibility);
equivalence tests pin them to this implementation. Consolidating them behind one signature is row P28.4.04.

## Dependent resampling interface (`dependent_resampling`, P28.5.01 / P28.5.02)

One interface; **no new bootstrap kernel**. iid / moving / circular / stationary indices, the Politis-White block length (with the Patton-Politis-White correction), wild multipliers and subsampling are delegated to `probability.resampling`; intervals to `stats.inference.bootstrap_ci`;
matrix bootstrap means to `validation.multiple_testing.bootstrap_means` (equality of outputs tested). Not available: the tapered block bootstrap and the AR-sieve bootstrap (refused by name). Two stationary-bootstrap generators exist, `validation.robustness.stationary_bootstrap_indices` (behind
`bootstrap_means`) and `probability.resampling.stationary_indices`; with the same Generator state they return identical indices (tested; an earlier version of this note wrongly claimed different draw orders). They are not merged: that refactor of verified Generation-1 code is outside this row.
Politis-White vs the closed-form AR(1) optimum `b = (2 G^2 / D)^(1/3) n^(1/3)` (`politis_white_ar1`): table below. `ljung_box` / `require_dependence_aware` refuse an i.i.d. interval for a serially correlated series (it has no power against volatility clustering: a pass is not evidence of independence).

## Model Confidence Set (`model_confidence_set`, P28.4.01)

`t_ij = dbar_ij / sqrt(vhat_ij)`, `T_R = max |t_ij|` with elimination `argmax_i max_j t_ij`; `T_max = max_i t_i.` with `t_i. = dbar_i. / sqrt(vhat_i.)` and elimination `argmax t_i.`; `vhat` and the null distribution from one stationary-bootstrap draw set
(`bootstrap_means`; block = maximum Politis-White length of the demeaned losses); step p-value `mean(T* > T)`, MCS p-values monotonised by a running maximum; the MCS is the set with p >= alpha. Ties break to the lowest index, so the elimination order is a deterministic function of data and seed.
Guarantee: asymptotic `P(M0 in MCS) >= 1 - alpha`; finite-sample size is measured below.

## Multiple-testing front door (`testing_frontdoor`, P28.3.08)

`multiple_testing(method, p|e|returns|selection, alpha)` returns one `TestingResult` for bonferroni, holm, hochberg, bh, by, storey, romano_wolf, e_bh, e_bonferroni, e_lond, online_e_bh, lord_plus_plus, saffron and a labelled pass-through of a knockoff selection.
It delegates every procedure (identical adjusted p-values and rejections tested; a test asserts the module contains no sorting/cumulative-extremum code of its own) and attaches the error rate, the dependence assumption (BH: independence or PRDS; BY and the e-procedures: arbitrary; Hochberg: independence/MTP2),
valid and invalid regimes. **Not done:** there is no knockoff construction in the repository (P28.3.03 is a separate row), so `knockoff_selection` can only record a selection computed elsewhere.

## Assumption-and-guarantee registry (`assumption_registry`, P28.8.01)

One entry per method: theorem guarantee, conditions, empirical observation (a pointer: live numbers are merged from the simulation report at request time, none typed), failure modes, valid and invalid regimes, evidence class, references with verification level. A test fails if a front-door method or a Wave 3 test lacks an entry
and if a reference string differs from the requirements table; `/api/inference/registry` also returns the sequential-evidence entries of `evidence_engine.all_assumptions`. The UI shows the evidence badge (theorem / simulation / empirical) beside every result.

## Selection-leakage test (`selection_leakage`, P28.8.04, P0)

`selection_leakage_test(pipeline, X, y, n_train)`: the pipeline (any callable returning the selected features and tuned settings) must give an identical output when every row after `n_train` is permuted and rescaled (several seeds); determinism is checked first and a control confirms the test is not vacuous
(scrambling the TRAINING rows must change the output, else `inconclusive`). Planted controls: whole-sample screening and tuning on the evaluation window are detected, training-window equivalents pass (table below). Scope: detects dependence on later rows only (not labels built from future prices, and not leakage inside the training window: see purging/embargo in `ml`).

## Simulation harness (`simulation_harness`, P28.8.03)

Per-replication streams `SeedSequence(seed).spawn(n_reps)[r]`: results do not depend on the number of workers (tested for 1 and 2 joblib processes). Reports rates with Wilson intervals and Monte Carlo standard errors `sqrt(p(1-p)/R)`; every report is labelled synthetic. The tables below are rendered from the report by `scripts/run_inference_simulations.py --write-docs` (a test fails if they drift).

## Programme adapter (`inference_adapter`, P26.00.04)

`series_interval` (HAC or block bootstrap or subsampling; i.i.d. refused for serially correlated series) and `forecast_comparison` (DM with a stated horizon). The experiment layer's component registry accepts only research-contract port types and none carries a loss series or an interval, so these are plain importable functions, **not yet DAG nodes**;
`src/experiment` was not edited. Panel (cluster / time-aware panel) intervals are not provided.

## Simulation results (synthetic generators only)

<!-- sim-tables:begin -->
Generated from `reports/phase2_inference_simulations.json` (seed 20261223, scale 1.0, runtime 151.6 s on one core, Python 3.13.18, NumPy 2.5.3). simulation recovery under assumed generator (synthetic; not empirical evidence). Each entry is a rate with its Monte Carlo standard error.

**bootstrap_coverage_ar1** (replications per cell: 400; reference values: rejection rates under a true null 0.05, interval coverage 0.95, MCS `all_best_inside` at least 0.90)

| cell | circular.mean | iid.mean | moving.mean | stationary.mean | subsampling.mean |
|---|---|---|---|---|---|
| `{"n": 100, "rho": 0.0}` | 0.950 (MC SE 0.011) | 0.960 (MC SE 0.010) | 0.943 (MC SE 0.012) | 0.953 (MC SE 0.011) | 0.825 (MC SE 0.019) |
| `{"n": 100, "rho": 0.5}` | 0.843 (MC SE 0.018) | 0.705 (MC SE 0.023) | 0.830 (MC SE 0.019) | 0.845 (MC SE 0.018) | 0.795 (MC SE 0.020) |
| `{"n": 100, "rho": 0.9}` | 0.657 (MC SE 0.024) | 0.343 (MC SE 0.024) | 0.645 (MC SE 0.024) | 0.647 (MC SE 0.024) | 0.627 (MC SE 0.024) |
| `{"n": 500, "rho": 0.0}` | 0.943 (MC SE 0.012) | 0.943 (MC SE 0.012) | 0.950 (MC SE 0.011) | 0.940 (MC SE 0.012) | 0.885 (MC SE 0.016) |
| `{"n": 500, "rho": 0.5}` | 0.925 (MC SE 0.013) | 0.730 (MC SE 0.022) | 0.910 (MC SE 0.014) | 0.902 (MC SE 0.015) | 0.863 (MC SE 0.017) |
| `{"n": 500, "rho": 0.9}` | 0.870 (MC SE 0.017) | 0.370 (MC SE 0.024) | 0.860 (MC SE 0.017) | 0.853 (MC SE 0.018) | 0.840 (MC SE 0.018) |

**bootstrap_coverage_other** (replications per cell: 400; reference values: rejection rates under a true null 0.05, interval coverage 0.95, MCS `all_best_inside` at least 0.90)

| cell | circular | iid | moving | stationary | subsampling |
|---|---|---|---|---|---|
| `{"generator": "garch", "n": 250}` | 0.948 (MC SE 0.011) | 0.950 (MC SE 0.011) | 0.945 (MC SE 0.011) | 0.950 (MC SE 0.011) | 0.892 (MC SE 0.015) |
| `{"generator": "long_memory", "n": 250}` | 0.537 (MC SE 0.025) | 0.335 (MC SE 0.024) | 0.515 (MC SE 0.025) | 0.550 (MC SE 0.025) | 0.557 (MC SE 0.025) |
| `{"generator": "regime_switching", "n": 250}` | 0.738 (MC SE 0.022) | 0.640 (MC SE 0.024) | 0.720 (MC SE 0.022) | 0.745 (MC SE 0.022) | 0.743 (MC SE 0.022) |

**clark_west_nested** (replications per cell: 2000; reference values: rejection rates under a true null 0.05, interval coverage 0.95, MCS `all_best_inside` at least 0.90)

| cell | reject_clark_west | reject_naive_dm |
|---|---|---|
| `{"beta": 0.0}` | 0.035 (MC SE 0.004) | 0.001 (MC SE 0.000) |
| `{"beta": 0.15}` | 0.240 (MC SE 0.010) | 0.017 (MC SE 0.003) |
| `{"beta": 0.3}` | 0.774 (MC SE 0.009) | 0.166 (MC SE 0.008) |

**dm_size_horizon** (replications per cell: 2000; reference values: rejection rates under a true null 0.05, interval coverage 0.95, MCS `all_best_inside` at least 0.90)

| cell | reject_dm_hln | reject_dm_normal |
|---|---|---|
| `{"h": 1, "n": 100}` | 0.051 (MC SE 0.005) | 0.056 (MC SE 0.005) |
| `{"h": 1, "n": 250}` | 0.049 (MC SE 0.005) | 0.050 (MC SE 0.005) |
| `{"h": 1, "n": 50}` | 0.045 (MC SE 0.005) | 0.052 (MC SE 0.005) |
| `{"h": 4, "n": 100}` | 0.065 (MC SE 0.005) | 0.076 (MC SE 0.006) |
| `{"h": 4, "n": 250}` | 0.043 (MC SE 0.005) | 0.047 (MC SE 0.005) |
| `{"h": 4, "n": 50}` | 0.076 (MC SE 0.006) | 0.105 (MC SE 0.007) |

**gw_size_power** (replications per cell: 1000; reference values: rejection rates under a true null 0.05, interval coverage 0.95, MCS `all_best_inside` at least 0.90)

| cell | reject_dm | reject_gw_conditional |
|---|---|---|
| `{"delta": 0.0, "n": 250}` | 0.059 (MC SE 0.007) | 0.054 (MC SE 0.007) |
| `{"delta": 0.2, "n": 250}` | 0.046 (MC SE 0.007) | 0.815 (MC SE 0.012) |
| `{"delta": 0.4, "n": 250}` | 0.046 (MC SE 0.007) | 1.000 (MC SE 0.000) |

**mcs_size_power** (replications per cell: 500; reference values: rejection rates under a true null 0.05, interval coverage 0.95, MCS `all_best_inside` at least 0.90)

| cell | all_best_inside | dominated_eliminated |
|---|---|---|
| `{"m": 5, "n": 250, "shift": 0.0, "statistic": "T_R"}` | 0.874 (MC SE 0.015) | 0.034 (MC SE 0.008) |
| `{"m": 5, "n": 250, "shift": 0.0, "statistic": "T_max"}` | 0.958 (MC SE 0.009) | 0.010 (MC SE 0.004) |
| `{"m": 5, "n": 250, "shift": 0.5, "statistic": "T_R"}` | 0.880 (MC SE 0.015) | 0.996 (MC SE 0.003) |
| `{"m": 5, "n": 250, "shift": 0.5, "statistic": "T_max"}` | 0.950 (MC SE 0.010) | 1.000 (MC SE 0.000) |

**mean_interval_ar1** (replications per cell: 500; reference values: rejection rates under a true null 0.05, interval coverage 0.95, MCS `all_best_inside` at least 0.90)

| cell | hac | iid_t | stationary |
|---|---|---|---|
| `{"n": 250, "rho": 0.0}` | 0.956 (MC SE 0.009) | 0.960 (MC SE 0.009) | 0.948 (MC SE 0.010) |
| `{"n": 250, "rho": 0.5}` | 0.904 (MC SE 0.013) | 0.768 (MC SE 0.019) | 0.888 (MC SE 0.014) |

**block_length_ar1** (mean estimated Politis-White length over replications vs the closed-form AR(1) value)

| rho | n | stationary (estimate) | stationary (analytic) | circular (estimate) | circular (analytic) |
|---|---|---|---|---|---|
| 0.0 | 500 | 1.49 | 1.00 | 1.66 | 1.00 |
| 0.5 | 500 | 8.09 | 9.61 | 9.26 | 11.01 |
| 0.9 | 500 | 26.18 | 35.54 | 29.96 | 40.68 |

**selection_leakage_controls** (share of replications with each outcome)

| control | passed | leak_detected | inconclusive |
|---|---|---|---|
| clean_screen | 1.000 | 0.000 | 0.000 |
| clean_tuning | 1.000 | 0.000 | 0.000 |
| leaky_screen | 0.000 | 1.000 | 0.000 |
| leaky_tuning | 0.000 | 1.000 | 0.000 |

<!-- sim-tables:end -->

Reading them honestly: coverage and size are for the stated generators (AR(1) Gaussian, GARCH(1,1), ARFIMA(0,0.3,0), two-state Markov mean/volatility switching) and finite n; the block methods improve on the i.i.d. bootstrap but still under-cover at strong persistence and in long-memory series, subsampling at rate 1/2 is
poor at these sample sizes, and none of this is a theorem.
