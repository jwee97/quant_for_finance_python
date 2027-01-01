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
  At h = 1 the default lag is 0; the quadratic-spectral bandwidth is then 0 and keeps only the variance term (earlier versions divided 0 by 0 and reported ordinary data as a constant loss differential). Other kernels: Bartlett, Parzen, quadratic spectral (all positive semi-definite; checked against `arch.covariance.kernel` and `statsmodels` S_hac to 1e-10). Lag rules: `horizon`, Newey-West `floor(4 (n/100)^(2/9))`, Andrews (1991) AR(1) plug-in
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
Guarantee: asymptotic `P(M0 in MCS) >= 1 - alpha` (fixed m, n to infinity, stationary weakly dependent loss differentials); the finite-sample size is measured in table `mcs_size_power` (3000 replications per cell, m = 5, alpha = 0.10, 999 bootstrap draws).
**Size work (round 3).** The round-2 verifier measured `T_R` at 0.8793 [0.867, 0.891] (n = 250, 299 draws, 3000 replications), below the row criterion of 0.90. Investigation (own scratch experiments, 3000 replications each, i.i.d. chi-square losses): more draws (B = 999) moved the rate to
about 0.890; a finite-B p-value `(1 + #{T* >= T}) / (B + 1)` moved it by under 0.002 (not adopted, the paper's form and the verifier's identity test are kept); the block length was the cause. The Politis-White length is computed per model and the code took the MAXIMUM over models: on i.i.d. losses that
averages 2.6 against a true block of 1 (the maximum of m noisy estimates is biased upwards), and the oversized block makes the bootstrap liberal. The default is now the MEDIAN over models (`block_rule='median'`; `'max'` stays available); a fixed block of 1 gave 0.895 at B = 299, the median rule 0.893 at
B = 299 and the table below at B = 999. The rule was chosen after seeing these i.i.d. results, so the i.i.d. rows are partly in-sample for that choice; the dependent rows are not.
Result in the table: `T_R` contains every model in 0.8993 [0.888, 0.910] of replications at n = 250 and 0.9007 [0.889, 0.911] at n = 1000; `T_max` 0.9457 and 0.9183 (conservative). The n = 250 point estimate for `T_R` is still 0.0007 under the literal 0.90 (about 0.1 Monte Carlo standard errors, indistinguishable from 0.90);
the criterion is NOT met as a strict point comparison at n = 250 and is met at n = 1000. **Assumption violation:** with serially dependent losses (squared AR(1), rho = 0.5, n = 250) the same procedure contains every model in only 0.82 (`T_R`) and 0.92 (`T_max`): the i.i.d.-calibrated size does not transfer to dependent
data, and larger blocks did not repair it in scratch runs (fixed blocks of 3 to 12 at rho = 0.8 gave 0.59 to 0.72). A model dominated by an exact constant margin (zero-variance loss differential) has an infinite statistic and is eliminated; tied models are kept.
Seeds: every seeded entry point (`model_confidence_set`, the resampling interface, `run_study`, `selection_leakage_test`) requires an explicit whole-number seed; `None` (operating-system entropy) and a bool are refused.

## Multiple-testing front door (`testing_frontdoor`, P28.3.08)

`multiple_testing(method, p|e|returns|selection, alpha)` returns one `TestingResult` for bonferroni, holm, hochberg, bh, by, storey, romano_wolf, e_bh, e_bonferroni, e_lond, online_e_bh, lord_plus_plus, saffron and a labelled pass-through of a knockoff selection.
It delegates every procedure (identical adjusted p-values and rejections tested; a test asserts the module contains no sorting/cumulative-extremum code of its own) and attaches the error rate, the dependence assumption (BH: independence or PRDS; BY and the e-procedures: arbitrary; Hochberg: independence/MTP2),
valid and invalid regimes. **Not done:** there is no knockoff construction in the repository (P28.3.03 is a separate row), so `knockoff_selection` can only record a selection computed elsewhere. `lam` (Storey, SAFFRON) must be a number in [0, 1): `lam = 1` divided by zero and gave all-NaN q-values, now refused. The HTTP reply carries the registry's evidence class (Storey is `simulation`, not `theorem`) and the card shows `unclassified` if a reply lacks one, never a default `theorem`.
The front door is exercised through the shared simulation harness (study `multiple_testing_front_door`, 1000 replications per cell, 60 one-sided z-tests, alpha = 0.10, equicorrelation 0 and 0.5, 0 and 20 percent true effects; e-values are likelihood ratios against the stated alternative): BH, Holm, Bonferroni, BY and e-BH
keep their false discovery rate or family-wise error below 0.10 in the table; Storey q-values do NOT under equicorrelation 0.5 (false discovery proportion above 0.30 with 20 percent true effects) and are slightly above nominal under independence. Synthetic generators only.
References in the registry carry their source: `requirements_table` (the string and its flag are in the requirements table), `crossref` (bibliographic fields looked up on Crossref, nothing read) or `unlisted_unverified` (not found: displayed UNVERIFIED REFERENCE: Holm 1979, Xu & Ramdas 2024 for e-LOND/online e-BH, SAFFRON 2018). BH is attributed to Benjamini & Hochberg (1995), not to Wang & Ramdas (2022), which is the e-BH paper.

## Assumption-and-guarantee registry (`assumption_registry`, P28.8.01)

One entry per method: theorem guarantee, conditions, empirical observation (a pointer: live numbers are merged from the simulation report at request time, none typed), failure modes, valid and invalid regimes, evidence class, references with verification level. A test fails if a front-door method or a Wave 3 test lacks an entry
and if a reference string differs from the requirements table; `/api/inference/registry` also returns the sequential-evidence entries of `evidence_engine.all_assumptions`. The UI shows the evidence badge (theorem / simulation / empirical) beside every result.

## Selection-leakage test (`selection_leakage`, P28.8.04, P0)

Two checks, neither a proof of absence.

**1. Future-scramble invariance test** `selection_leakage_test(pipeline, X, y, n_train, n_scrambles=3, seed)`. `pipeline(X, y, n_train)` returns what it decided (selected features, tuned settings, fitted constants). Null hypothesis H0: the output is a
function of rows `< n_train` only. For a deterministic pipeline the output under H0 is identical under every transformation of the later rows, so any change rejects H0 with type-I error 0 (exact test; `p_value` is 0.0 on a change and 1.0
otherwise, and 1.0 is not evidence of absence). The evidence is therefore the POWER of the battery. Each round applies eight transformations to the rows after `n_train`: joint row permutation with positive scaling; label permutation (breaks the feature-label pairing);
random label sign flips (defeats statistics invariant to permutation and positive scaling, such as sign agreement); label amplification x10 (favours less regularisation); feature amplification x10 (favours more); independent column permutation; fresh Gaussian
labels; a location shift of the features. Rules: (a) determinism is checked with 12 calls on copies of the same input (an unseeded pipeline with K possible outputs slips through with probability K^-11), a pipeline that mutates its input is also
`inconclusive`; (b) transforming the TRAINING rows must change the output, else `inconclusive` (it ignores its data); (c) any change after `n_train` is `leak_detected`, with the changes counted per transformation; (d) `passed` needs no change in at least
3 rounds (24 transformations): fewer rounds give `inconclusive`, never `passed`. `passed` means no leak was visible to this battery.

**2. Structural fit-ledger audit** `structural_leakage_audit(pipeline, X, y, n_train)`: the pipeline obtains rows only through `FitLedger.fit / tune / standardize / select_top_k`, which record the index set of every fit and every tuning-validation set; the audit requires
all of them inside `[0, n_train)`. A whole-sample fit or a tuning-on-evaluation-window ROUTED THROUGH THE LEDGER is detected with certainty, no scrambling involved. Transforms on later rows (`ledger.transform`) must be row-wise (one output per row, unchanged when other rows are dropped): a function there that aggregates or mixes rows is reclassified as a fit on the rows it read and audited as one (so a whole-sample scaler smuggled through `transform` is reported). **Documented limit:** a pipeline that reads the raw arrays by another route (a closure over them, or `ledger._X`) bypasses the ledger entirely; combine with check 1.

**What neither check can see** (attached to every result, shown in the card and recorded in the registry): leakage through statistics invariant to every transformation of the battery; look-ahead inside the training window (shuffled cross-validation folds, a scaler
fitted on training rows later than the rows it predicts); duplicate rows shared between training and evaluation rows (an evaluation leak); overlapping labels built from future prices without purging and embargo; labels constructed from future prices; non-deterministic or data-ignoring pipelines (those are inconclusive); and, for the structural audit,
any data read by a route other than the ledger or dishonest index sets. Power against other leak forms is unknown.

Measured detection and false-alarm rates for the planted controls (1 and 3 rounds, 300 replications each, Wilson intervals in the report) are in the table below; they describe those controls on that synthetic design (n = 240, 8 features, n_train = 160), not any other pipeline.

## Simulation harness (`simulation_harness`, P28.8.03)

Per-replication streams `SeedSequence(seed).spawn(n_reps)[r]`: results do not depend on the number of workers (tested for 1 and 2 joblib processes). Reports rates with Wilson intervals and Monte Carlo standard errors `sqrt(p(1-p)/R)`; every report is labelled synthetic. The tables below are rendered from the report by `scripts/run_inference_simulations.py --write-docs` (a test fails if they drift).

## Programme adapter (`inference_adapter`, P26.00.04)

`series_interval` (HAC or block bootstrap or subsampling; i.i.d. refused for serially correlated series) and `forecast_comparison` (DM with a stated horizon). The experiment layer's component registry accepts only research-contract port types and none carries a loss series or an interval, so these are plain importable functions, **not yet DAG nodes**;
`src/experiment` was not edited. Panel (cluster / time-aware panel) intervals are not provided.

**Report builder and panel intervals (round 3, `inference_report`).** `inference_stamp` labels a result with its method and the parameter that method needs (lag, block or cluster); `build_report` refuses any result without a complete stamp, and an i.i.d. stamp needs a stated reason (and is refused if the Ljung-Box guard finds serial correlation in a supplied series). `panel_interval` gives entity, period or two-way (Cameron-Gelbach-Miller) cluster-robust intervals for a panel mean (CR1 factor, t(G-1)); fewer than 5 clusters is refused. The entity-clustered standard error equals statsmodels' cluster-robust OLS-on-constant result (oracle test); the two-way variance equals V_entity + V_time - V_white. Coverage (study `panel_interval_coverage`, 1000 replications, synthetic generators): the White interval covers 0.35 to 0.51 when observations are clustered; the two-way interval covers 0.946 to 0.950 in all four cells (nominal 0.95), while one-way intervals fail when the omitted dimension carries dependence (entity-only 0.28 when only a period shock exists). The result is simulation recovery under assumed generators, not empirical evidence. HTTP: `/api/inference/panel_interval` (fields values, entity, period, cluster), `/api/inference/report`; Romano-Wolf is now offered at `/api/inference/multiple_testing` (explicit seed required).

## Round 4 (Wave 3e): fixes after the Wave 3s verdict

**Report builder.** `validate_stamp` checks every field strictly: lag a whole number at least 0 (never a bool, string, NaN or fraction), block a finite number of at least 1, cluster in the closed set (`entity`, `time`, `two_way`), level strictly between 0 and 1, parameters that do not belong to the method rejected, the estimate a finite number (never bool, None or a string), an interval with lower <= upper. `build_report` and `/api/inference/report` both use it. An i.i.d. stamp needs a stated reason AND the Ljung-Box check it rests on (`inference_stamp('iid', series=...)` stores the p-value; `build_report` re-checks it and refuses below 0.01). The only i.i.d. stamp without a series is `purpose='comparison_only'` (the White interval shown beside a cluster interval); `build_report` refuses it as a programme result. A new parameter-free method `e_process` labels anytime-valid sequences.

**Two-way variance.** V_entity + V_period - V_white can be negative in small panels (about 2 in 1500 at 5 clusters). It is no longer clamped to a zero-width interval: the result falls back to the larger one-way variance (the Cameron-Gelbach-Miller remedy, [UNVERIFIED REFERENCE]; an eigenvalue adjustment is the multi-way analogue and is not implemented), the reply carries `variance_adjustment` with the reason, and a zero variance (constant data) is refused.

**Enforcement.** `research.ts_forecast.comparison_report` (every Diebold-Mariano row and the model confidence set) and `distributional.evidence.compare_scores` (Diebold-Mariano and the anytime-valid sequence) now build their stamps and pass them through `build_report` before returning, so they cannot emit a comparison without a valid stamp. No other programme result producer routes through the builder: the Sequential Evidence engine, the portfolio and fundamentals reports, the options and ML labs do not, and nothing forces a new producer to. The protocol is therefore enforced for two producers and available for the rest.

**HAC interval.** The `hac` interval is now prewhitened (AR(1) filter, Newey-West variance of the filtered series, divided by (1 - phi)^2), applied only when the AR(1) coefficient exceeds two standard errors; `prewhiten=False` gives the plain interval. Coverage of the mean of an AR(1) series with phi = 0.5, 2000 replications per cell, seeds 700 + n streams (not the verifier's): prewhitened 0.938 (MC SE 0.005) at n = 250 and 0.953 at n = 1000; plain Newey-West 0.902 and 0.923; i.i.d. t 0.747 and 0.737; percentile stationary bootstrap 0.889 and 0.920. Nominal 0.95. The prewhitened interval is within one MC standard error of nominal at n = 1000 and 2.4 standard errors short at n = 250; the bootstrap remains well short. The row says "within the Monte Carlo tolerance" without defining it; no tolerance was invented. Not tried: fixed-b critical values, studentised bootstrap.

**P28.4.01 size, negative result.** Two further finite-sample corrections were tried on fresh seeds (1500 replications, n = 250, m = 2, chi-square(1) losses, B = 299; size of the all-models-contained event, MC SE about 0.008): per-replicate studentised statistics (bootstrap-t with the dependence ratio held fixed) 0.884 against 0.882 uncorrected; fast double bootstrap (Davidson-MacKinnon, one second-level draw per first-level sample) 0.890 against 0.887 uncorrected. Neither moves the size outside Monte Carlo noise and neither reaches 0.90, so neither is shipped. The default procedure is unchanged from round 3 (median block rule, 999 draws): size 0.8993 [0.888, 0.910] at n = 250, m = 5 (3000 replications), but about 0.886 at m = 2 (verifier). The uncorrected path is the oracle-equal reference. The likely cause is the heavy-tailed loss differential (kurtosis of a difference of chi-square(1) variables is about 12): the studentised statistic converges slowly, an effect no one-step bootstrap tried here removes.

## Round 5 (Wave 3g): fixes after the Wave 3t verdict

**Constant series.** `series_interval` / `dependent_interval` refuse a constant series for every method and statistic (it returned a zero-width interval, or NaN for the Sharpe ratio, as a valid result) and refuse any bootstrap interval that is not finite or has zero width.

**Report builder.** An interval must have positive width; for HAC, Diebold-Mariano, Giacomini-White, cluster and i.i.d. stamps (estimate plus or minus a critical value times a standard error) it must also contain its estimate. Percentile-bootstrap and subsampling intervals need only be finite with positive width, because bias can legitimately put the estimate outside. An integer too large for a float is a typed refusal. **An i.i.d. stamp is an attestation the builder could not check**, so it now commits to its series by SHA-256 digest and `build_report` requires the result to carry that series (30 to 20000 numbers), re-runs the Ljung-Box guard on it and refuses on a digest mismatch, a missing series or p < 0.01. A forged `{"p_value": 0.9}` is refused. The model-confidence-set entry of `research.ts_forecast.comparison_report` no longer passes alpha as its estimate: it carries the benchmark's MCS p-value (a quantity the procedure produces).

**HAC coverage, root cause.** The Wave 3e prewhitening had two avoidable biases: (i) the OLS AR(1) coefficient is biased downward by about (1 + 3 phi) / n (Kendall 1954), so the filter under-removes persistence at n = 100; (ii) the fixed Newey-West bandwidth was applied to an already nearly white series, adding noise. The fix is the bias-corrected coefficient and the Andrews (1991) AR(1) plug-in bandwidth on the prewhitened series (usually 0 or 1), always applied. Measured on disclosed seeds 51_000_000 + i and 91_000_000 + i (2000 replications, scratch study over variants): current rule 0.936 / 0.944 (phi 0.5, n 100 / 250), bias correction alone 0.944 / 0.946, plus Andrews bandwidth 0.947 / 0.947; phi 0.8: 0.906 / 0.934 became 0.936 / 0.949. The reported study (`mean_interval_ar1`, 2000 replications per cell, harness seeds) gives coverage of the 0.95 interval for the prewhitened `hac` interval at phi = 0.5: 0.941 (n 100), 0.942 (n 250), 0.948 (n 1000); phi = 0.8: 0.937, 0.944, 0.951; phi = 0: 0.945, 0.951, 0.952; phi = -0.5: 0.945, 0.946, 0.952 (MC SE 0.005 each). Under the predeclared reading (0.95 inside the Wilson 95% interval at 2000 replications) the cells at n = 1000 and phi = 0 pass; the cells at phi = 0.5 and 0.8 with n = 100 and 250 sit 0.5 to 1.3 points below 0.95 and, depending on the seed set, are inside or just outside the interval: on the verifier's seeds (31_400_250 + r) phi = 0.5, n = 250 is 0.938, Wilson upper 0.9455, so that pin is NOT flipped. Plain Newey-West (`prewhiten=False`) remains available and undercovers badly at phi = 0.8 (0.77 to 0.83) and overcovers at phi = -0.5. The percentile stationary bootstrap interval stays short of nominal (phi 0.5: 0.848 / 0.888 / 0.916 at n 100 / 250 / 1000; phi 0.8: 0.79 / 0.84 / 0.90); a studentised variant (per-replicate variance times the observed dependence ratio) measured 0.895 vs 0.893 at n = 250 and 0.917 vs 0.911 at n = 1000, no material gain, not shipped. The row's "Monte Carlo tolerance" is still undefined and no tolerance is invented.

**P28.4.01 size, root cause and fix.** Checks on identical chi-square(1) losses: (a) more bootstrap draws do not matter (m = 5, n = 250: 0.909 at B = 1999 against 0.903 at B = 499, within noise); (b) a plain i.i.d. t-test of the loss differential has keep-rate 0.8985 / 0.8968 / 0.8968 at n = 100 / 250 / 500 (4000 replications), i.e. no procedure that studentises with an estimated variance can be expected to exceed about 0.90; (c) the MCS draw-based statistic (observed t uses the bootstrap variance of the mean, replicates are divided by the same fixed variance, as in the paper) was 0.008 lower at n = 100 (0.8912) than bootstrap-t with a per-replicate standard error (0.8988); (d) the estimated Politis-White block is above 1 on white losses (estimation noise) and inflates the resampling variance. Two changes follow, both for `T_R` with the automatic block: the block is 1 unless a Ljung-Box screen (familywise 5 percent over the models) finds serial correlation in a deviation series (`block_rule='detect'`, otherwise the median Politis-White length), and the replicates are studentised by their own standard errors (`studentisation='bootstrap_t'`: sqrt(vhat s2*_b / s2_obs), the variance of the resampled loss differential per replicate, from bootstrap means of the cross products over the same resampled rows). A user-supplied `mean_block` keeps the paper's fixed-variance procedure (hand-coded oracle equality on the same draws is unchanged: `studentisation='fixed'`). `T_max` keeps the fixed procedure and the median block (bootstrap-t made it undersized: 0.888 against 0.91 at m = 3, n = 250). Measured keep-rate (all models contained), `T_R`, alpha = 0.10, B = 499, 3000 replications, seeds 85_000_000 + i (scratch grid) and the report study (harness seeds):

| m | n = 100 (scratch / report) | n = 250 | n = 500 |
|---|---|---|---|
| 2 | 0.8947 / 0.9033 | 0.894 / 0.9093 | 0.896 / 0.896 |
| 3 | 0.901 / 0.9073 | 0.899 / 0.8983 | 0.9053 / 0.9073 |
| 5 | 0.907 / 0.901 | 0.903 / 0.8897 | 0.8953 / 0.888 |

Every scratch cell has a Wilson 95% upper bound of at least 0.90 (lowest: 0.9045); in the report study m = 5 at n = 500 (0.888, Wilson [0.876, 0.899]) is wholly below 0.90 and m = 5, n = 250 touches it (upper 0.900). The true size of the procedure is therefore about 0.89 to 0.91, depending on the seeds: a residual shortfall of up to 0.01 at some cells, not removed. Power (m = 5, n = 250, margin 0.25 / 0.5 / 1.0): the dominated model is eliminated in 0.673 / 0.998 / 1.0 of replications. Serially dependent losses (squared AR(1), rho 0.5, m = 3): keep-rate 0.808 / 0.838 / 0.857 at n = 100 / 250 / 500: the MCS remains badly undersized under dependence of this strength and a larger B (1999: 0.846 against 0.836) or the maximum block rule (0.849) does not repair it; this failure case is unresolved. Not tried: iterated or prepivoted p-values, a minimum block tied to the estimated autocorrelation beyond the screen.

**Registry and badges.** The `panel_interval` and `inference_report` entries describe the current behaviour; the MCS route and card are badged "asymptotic only (finite-sample size below nominal)" with the measured numbers rather than "theorem". The pin "every S28 method has an entry" remains a strict xfail: 24 of the 36 S28 rows are Not started, so their methods do not exist. Knockoff selection stays a pass-through label (P28.3.03 to P28.3.05 are Not started).

## Round 6 (Wave 3h): fixes after the Wave 3u verdict

All numbers are synthetic ("simulation recovery under assumed generator"); none is evidence about markets.

* **HAC reference distribution at small n.** The prewhitened HAC interval used `t(n-1)`; at n = 100 it covered 0.941 (phi 0.5) and 0.928 to 0.934 (phi 0.8) at nominal 0.95. Root cause: the prewhitened long-run variance is itself estimated with an error that grows with persistence, so the studentised mean has heavier tails than `t(n-1)`. Remedy: Student t with `df = min(0.4 s, max(0.7 s (1-phi)/(1+phi), 3))`, `s = n (n/100)^0.3`. The three constants are EMPIRICAL: chosen from 450 (constant, cap, exponent) triples against 20 calibration cells (n 50, 100, 250, 500; phi -0.5 .. 0.8; 5000 to 16000 replications; seeds 44e6, 49e6, 53e6 +), so they are fitted, not derived. They are NOT Kiefer-Vogelsang fixed-b critical values (not implemented) and were calibrated at level 0.95 only. Validation on fresh seeds 57e6 + i, 10000 replications per cell: every one of 11 cells (n 50 to 1000, phi -0.5 .. 0.8) has 0.95 inside its Wilson interval (n 100: phi 0.5 0.9495, phi 0.8 0.9524, phi 0 0.9472, phi -0.5 0.9489, phi 0.3 0.9487). The harness study `mean_interval_ar1` (2000 replications, MC SE 0.005) gives 0.946 to 0.956 in every cell. A first rule (0.8, cap n-1) failed on a different fresh seed set (0.9442 at phi 0.5, n 100) and was replaced; that is why the seeds are disclosed.
* **Block bootstrap intervals.** The percentile stationary/moving/circular and subsampling intervals stay below nominal (phi 0.5: 0.848 / 0.884 / 0.916; phi 0.8: 0.791 / 0.839 / 0.899 at n 100 / 250 / 1000). New method `studentised` (bootstrap-t with the prewhitened-HAC pivot at the observed bandwidth, Politis-White block, resampling through `bootstrap_distribution`): study `mean_interval_ar1_studentised`, 2000 replications, 0.915 to 0.950, still below nominal in several cells (phi 0.8, n 100: 0.915). No block method reaches nominal; every such result therefore carries a `coverage_label` ("nominal coverage NOT demonstrated" with the saved measured coverage), the report builder appends that to the inference line, and the interval route says so in its evidence class. Use `hac` for the mean.
* **MCS.** Root cause of the T_max m = 2 shortfall: with two models T_max equals T_R (`t_1.` = `d_12/2`), but T_max used the fixed bootstrap variance. T_max at m = 2 now takes the T_R path (bootstrap-t): cell m 2, n 100 0.8875 -> 0.900. Default block: the row names `optimal_block_length`. The default T_R block is still the "detect" rule (block 1 unless a Ljung-Box screen finds serial correlation, then the Politis-White median); `block_rule='median'` (always Politis-White) was measured as the default on the same 18-cell grid (4000 replications, same seeds): T_R 0.8925 / 0.903 / 0.8958 (m 2), 0.903 / 0.897 / 0.9052 (m 3), 0.891 / 0.8932 / 0.8862 (m 5, n 500 whole interval [0.876, 0.8957] below 0.90), and it made three previously passing verifier size cells fail (m 5 n 250, m 2 n 100 on their seeds). The tradeoff is therefore REPORTED, not resolved: the literal block-length criterion is met only by `block_rule='median'` and the size reading is met more often by `detect`. Full 3 x 3 grid with the default, both statistics: table below. Predeclared reading (fail only if the whole Wilson interval is below 0.90): T_R m 5, n 500 FAILS (0.8868, [0.8766, 0.8962]); every other cell, every T_max cell included, passes. The shortfall is not repaired. Squared-AR(1) losses (rho 0.5, m 3): 0.807 / 0.8435 / 0.8658: a documented limitation.
* **Scale.** A series is constant only when all values are equal; variance is computed on the unit scale, so 1e-300 and 1e300 series get scale-equivariant intervals; an unrepresentable result (variance of a 1e300 series) is a typed refusal.
* **Producers through the builder.** `ml.alpha.ic_inference` and `alphalab.signal_eval.ic_information_ratio` now build their intervals through `build_report` (new, with the existing two). Not routed (inventory, no row text requires it): `alphalab.ic.ic_summary` (a t statistic, no interval), `ml.benchmarks`, `ml.diagnostics`, `ml.champion`, `ml.comparison`, `ml.bma`, `ml.allocator_compare` (they use `ml.inference.hac_mean` StatResults with their own method/lag fields), the fundamentals and network comparison code, the sequential evidence engine (anytime-valid sequences, not dependence-aware intervals).
* **i.i.d. stamp binding: NOT closed.** A carried series proves self-consistency only: a producer can attach any white series whose digest it commits to. Binding needs the producer to hand the builder the data so the builder computes the interval itself; that changes the interface of the producers and breaks verifier tests that pass arbitrary estimates with a white series. Left as a documented limitation.
* **Knockoffs.** `knockoff_selection` stays a pass-through with the single label "externally supplied selection": it refuses an omitted design, claims no error rate and carries no theorem badge. No knockoff construction exists (P28.3.03 to P28.3.05 Not started); none was fabricated.

## Simulation results (synthetic generators only)

<!-- sim-tables:begin -->
Generated from `reports/phase2_inference_simulations.json` (seed 20261223, scale 1.0, runtime 1257.8 s on one core, Python 3.13.18, NumPy 2.5.3). simulation recovery under assumed generator (synthetic; not empirical evidence). Each entry is a rate with its Monte Carlo standard error.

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

**mcs_size_power** (replications per cell: 4000; reference values: rejection rates under a true null 0.05, interval coverage 0.95, MCS `all_best_inside` at least 0.90)

| cell | all_best_inside | dominated_eliminated |
|---|---|---|
| `{"m": 2, "n": 100, "n_boot": 499, "rho": 0.0, "shift": 0.0, "statistic": "T_R"}` | 0.901 (MC SE 0.005) | 0.046 (MC SE 0.003) |
| `{"m": 2, "n": 100, "n_boot": 499, "rho": 0.0, "shift": 0.0, "statistic": "T_max"}` | 0.900 (MC SE 0.005) | 0.051 (MC SE 0.003) |
| `{"m": 2, "n": 250, "n_boot": 499, "rho": 0.0, "shift": 0.0, "statistic": "T_R"}` | 0.903 (MC SE 0.005) | 0.045 (MC SE 0.003) |
| `{"m": 2, "n": 250, "n_boot": 499, "rho": 0.0, "shift": 0.0, "statistic": "T_max"}` | 0.905 (MC SE 0.005) | 0.050 (MC SE 0.003) |
| `{"m": 2, "n": 500, "n_boot": 499, "rho": 0.0, "shift": 0.0, "statistic": "T_R"}` | 0.896 (MC SE 0.005) | 0.053 (MC SE 0.004) |
| `{"m": 2, "n": 500, "n_boot": 499, "rho": 0.0, "shift": 0.0, "statistic": "T_max"}` | 0.901 (MC SE 0.005) | 0.053 (MC SE 0.004) |
| `{"m": 3, "n": 100, "n_boot": 499, "rho": 0.0, "shift": 0.0, "statistic": "T_R"}` | 0.909 (MC SE 0.005) | 0.041 (MC SE 0.003) |
| `{"m": 3, "n": 100, "n_boot": 499, "rho": 0.0, "shift": 0.0, "statistic": "T_max"}` | 0.917 (MC SE 0.004) | 0.028 (MC SE 0.003) |
| `{"m": 3, "n": 100, "n_boot": 499, "rho": 0.5, "shift": 0.0, "statistic": "T_R"}` | 0.807 (MC SE 0.006) | 0.082 (MC SE 0.004) |
| `{"m": 3, "n": 250, "n_boot": 499, "rho": 0.0, "shift": 0.0, "statistic": "T_R"}` | 0.898 (MC SE 0.005) | 0.042 (MC SE 0.003) |
| `{"m": 3, "n": 250, "n_boot": 499, "rho": 0.0, "shift": 0.0, "statistic": "T_max"}` | 0.919 (MC SE 0.004) | 0.029 (MC SE 0.003) |
| `{"m": 3, "n": 250, "n_boot": 499, "rho": 0.5, "shift": 0.0, "statistic": "T_R"}` | 0.844 (MC SE 0.006) | 0.071 (MC SE 0.004) |
| `{"m": 3, "n": 500, "n_boot": 499, "rho": 0.0, "shift": 0.0, "statistic": "T_R"}` | 0.908 (MC SE 0.005) | 0.034 (MC SE 0.003) |
| `{"m": 3, "n": 500, "n_boot": 499, "rho": 0.0, "shift": 0.0, "statistic": "T_max"}` | 0.916 (MC SE 0.004) | 0.030 (MC SE 0.003) |
| `{"m": 3, "n": 500, "n_boot": 499, "rho": 0.5, "shift": 0.0, "statistic": "T_R"}` | 0.866 (MC SE 0.005) | 0.056 (MC SE 0.004) |
| `{"m": 5, "n": 100, "n_boot": 499, "rho": 0.0, "shift": 0.0, "statistic": "T_R"}` | 0.901 (MC SE 0.005) | 0.029 (MC SE 0.003) |
| `{"m": 5, "n": 100, "n_boot": 499, "rho": 0.0, "shift": 0.0, "statistic": "T_max"}` | 0.957 (MC SE 0.003) | 0.009 (MC SE 0.002) |
| `{"m": 5, "n": 250, "n_boot": 499, "rho": 0.0, "shift": 0.0, "statistic": "T_R"}` | 0.893 (MC SE 0.005) | 0.031 (MC SE 0.003) |
| `{"m": 5, "n": 250, "n_boot": 499, "rho": 0.0, "shift": 0.0, "statistic": "T_max"}` | 0.943 (MC SE 0.004) | 0.011 (MC SE 0.002) |
| `{"m": 5, "n": 250, "n_boot": 499, "rho": 0.0, "shift": 0.25, "statistic": "T_R"}` | 0.901 (MC SE 0.005) | 0.659 (MC SE 0.007) |
| `{"m": 5, "n": 250, "n_boot": 499, "rho": 0.0, "shift": 0.5, "statistic": "T_R"}` | 0.905 (MC SE 0.005) | 0.999 (MC SE 0.001) |
| `{"m": 5, "n": 250, "n_boot": 499, "rho": 0.0, "shift": 1.0, "statistic": "T_R"}` | 0.902 (MC SE 0.005) | 1.000 (MC SE 0.000) |
| `{"m": 5, "n": 500, "n_boot": 499, "rho": 0.0, "shift": 0.0, "statistic": "T_R"}` | 0.887 (MC SE 0.005) | 0.034 (MC SE 0.003) |
| `{"m": 5, "n": 500, "n_boot": 499, "rho": 0.0, "shift": 0.0, "statistic": "T_max"}` | 0.930 (MC SE 0.004) | 0.016 (MC SE 0.002) |

**mean_interval_ar1** (replications per cell: 2000; reference values: rejection rates under a true null 0.05, interval coverage 0.95, MCS `all_best_inside` at least 0.90)

| cell | hac | hac_plain | iid_t | stationary |
|---|---|---|---|---|
| `{"n": 100, "rho": -0.5}` | 0.952 (MC SE 0.005) | 0.962 (MC SE 0.004) | 1.000 (MC SE 0.000) | 0.901 (MC SE 0.007) |
| `{"n": 100, "rho": 0.0}` | 0.950 (MC SE 0.005) | 0.933 (MC SE 0.006) | 0.945 (MC SE 0.005) | 0.929 (MC SE 0.006) |
| `{"n": 100, "rho": 0.5}` | 0.949 (MC SE 0.005) | 0.886 (MC SE 0.007) | 0.749 (MC SE 0.010) | 0.848 (MC SE 0.008) |
| `{"n": 100, "rho": 0.8}` | 0.956 (MC SE 0.005) | 0.766 (MC SE 0.009) | 0.498 (MC SE 0.011) | 0.791 (MC SE 0.009) |
| `{"n": 1000, "rho": -0.5}` | 0.952 (MC SE 0.005) | 0.969 (MC SE 0.004) | 0.999 (MC SE 0.001) | 0.949 (MC SE 0.005) |
| `{"n": 1000, "rho": 0.0}` | 0.952 (MC SE 0.005) | 0.950 (MC SE 0.005) | 0.952 (MC SE 0.005) | 0.941 (MC SE 0.005) |
| `{"n": 1000, "rho": 0.5}` | 0.949 (MC SE 0.005) | 0.926 (MC SE 0.006) | 0.746 (MC SE 0.010) | 0.916 (MC SE 0.006) |
| `{"n": 1000, "rho": 0.8}` | 0.953 (MC SE 0.005) | 0.833 (MC SE 0.008) | 0.476 (MC SE 0.011) | 0.899 (MC SE 0.007) |
| `{"n": 250, "rho": -0.5}` | 0.947 (MC SE 0.005) | 0.969 (MC SE 0.004) | 0.999 (MC SE 0.001) | 0.938 (MC SE 0.005) |
| `{"n": 250, "rho": 0.0}` | 0.951 (MC SE 0.005) | 0.947 (MC SE 0.005) | 0.953 (MC SE 0.005) | 0.936 (MC SE 0.005) |
| `{"n": 250, "rho": 0.5}` | 0.946 (MC SE 0.005) | 0.900 (MC SE 0.007) | 0.741 (MC SE 0.010) | 0.888 (MC SE 0.007) |
| `{"n": 250, "rho": 0.8}` | 0.953 (MC SE 0.005) | 0.767 (MC SE 0.009) | 0.487 (MC SE 0.011) | 0.839 (MC SE 0.008) |

**mean_interval_ar1_studentised** (replications per cell: 2000; reference values: rejection rates under a true null 0.05, interval coverage 0.95, MCS `all_best_inside` at least 0.90)

| cell | hac | stationary | studentised |
|---|---|---|---|
| `{"n": 100, "rho": 0.0}` | 0.950 (MC SE 0.005) | 0.928 (MC SE 0.006) | 0.942 (MC SE 0.005) |
| `{"n": 100, "rho": 0.5}` | 0.947 (MC SE 0.005) | 0.847 (MC SE 0.008) | 0.930 (MC SE 0.006) |
| `{"n": 100, "rho": 0.8}` | 0.941 (MC SE 0.005) | 0.770 (MC SE 0.009) | 0.915 (MC SE 0.006) |
| `{"n": 1000, "rho": 0.0}` | 0.945 (MC SE 0.005) | 0.931 (MC SE 0.006) | 0.939 (MC SE 0.005) |
| `{"n": 1000, "rho": 0.5}` | 0.953 (MC SE 0.005) | 0.922 (MC SE 0.006) | 0.950 (MC SE 0.005) |
| `{"n": 1000, "rho": 0.8}` | 0.944 (MC SE 0.005) | 0.898 (MC SE 0.007) | 0.933 (MC SE 0.006) |
| `{"n": 250, "rho": 0.0}` | 0.950 (MC SE 0.005) | 0.938 (MC SE 0.005) | 0.948 (MC SE 0.005) |
| `{"n": 250, "rho": 0.5}` | 0.948 (MC SE 0.005) | 0.884 (MC SE 0.007) | 0.935 (MC SE 0.005) |
| `{"n": 250, "rho": 0.8}` | 0.960 (MC SE 0.004) | 0.847 (MC SE 0.008) | 0.934 (MC SE 0.006) |

**multiple_testing_front_door** (replications per cell: 1000; reference values: rejection rates under a true null 0.05, interval coverage 0.95, MCS `all_best_inside` at least 0.90)

| cell | bh.any_false | bh.fdp | bonferroni.any_false | bonferroni.fdp | by.any_false | by.fdp | e_bh.any_false | e_bh.fdp | holm.any_false | holm.fdp | storey.any_false | storey.fdp |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `{"pi1": 0.0, "rho": 0.0}` | 0.095 (MC SE 0.009) | 0.095 (MC SE 0.009) | 0.088 (MC SE 0.009) | 0.088 (MC SE 0.009) | 0.023 (MC SE 0.005) | 0.023 (MC SE 0.005) | 0.007 (MC SE 0.003) | 0.007 (MC SE 0.003) | 0.088 (MC SE 0.009) | 0.088 (MC SE 0.009) | 0.119 (MC SE 0.010) | 0.119 (MC SE 0.010) |
| `{"pi1": 0.0, "rho": 0.5}` | 0.053 (MC SE 0.007) | 0.053 (MC SE 0.007) | 0.042 (MC SE 0.006) | 0.042 (MC SE 0.006) | 0.017 (MC SE 0.004) | 0.017 (MC SE 0.004) | 0.006 (MC SE 0.002) | 0.006 (MC SE 0.002) | 0.042 (MC SE 0.006) | 0.042 (MC SE 0.006) | 0.306 (MC SE 0.015) | 0.306 (MC SE 0.015) |
| `{"pi1": 0.2, "rho": 0.0}` | 0.566 (MC SE 0.016) | 0.078 (MC SE 0.003) | 0.065 (MC SE 0.008) | 0.009 (MC SE 0.001) | 0.116 (MC SE 0.010) | 0.015 (MC SE 0.001) | 0.060 (MC SE 0.008) | 0.009 (MC SE 0.001) | 0.075 (MC SE 0.008) | 0.010 (MC SE 0.001) | 0.692 (MC SE 0.015) | 0.113 (MC SE 0.003) |
| `{"pi1": 0.2, "rho": 0.5}` | 0.275 (MC SE 0.014) | 0.067 (MC SE 0.005) | 0.032 (MC SE 0.006) | 0.004 (MC SE 0.001) | 0.089 (MC SE 0.009) | 0.013 (MC SE 0.002) | 0.051 (MC SE 0.007) | 0.007 (MC SE 0.001) | 0.040 (MC SE 0.006) | 0.005 (MC SE 0.001) | 0.498 (MC SE 0.016) | 0.314 (MC SE 0.012) |

**panel_interval_coverage** (replications per cell: 1000; reference values: rejection rates under a true null 0.05, interval coverage 0.95, MCS `all_best_inside` at least 0.90)

| cell | entity.covered | none.covered | time.covered | two_way.covered |
|---|---|---|---|---|
| `{"entity_sd": 0.0, "period_sd": 1.0, "rho": 0.0}` | 0.277 (MC SE 0.014) | 0.384 (MC SE 0.015) | 0.952 (MC SE 0.007) | 0.946 (MC SE 0.007) |
| `{"entity_sd": 0.3, "period_sd": 0.3, "rho": 0.8}` | 0.938 (MC SE 0.008) | 0.512 (MC SE 0.016) | 0.615 (MC SE 0.015) | 0.947 (MC SE 0.007) |
| `{"entity_sd": 1.0, "period_sd": 0.0, "rho": 0.0}` | 0.956 (MC SE 0.006) | 0.370 (MC SE 0.015) | 0.272 (MC SE 0.014) | 0.949 (MC SE 0.007) |
| `{"entity_sd": 1.0, "period_sd": 1.0, "rho": 0.5}` | 0.862 (MC SE 0.011) | 0.347 (MC SE 0.015) | 0.841 (MC SE 0.012) | 0.950 (MC SE 0.007) |

**block_length_ar1** (mean estimated Politis-White length over replications vs the closed-form AR(1) value)

| rho | n | stationary (estimate) | stationary (analytic) | circular (estimate) | circular (analytic) |
|---|---|---|---|---|---|
| 0.0 | 500 | 1.49 | 1.00 | 1.66 | 1.00 |
| 0.5 | 500 | 8.09 | 9.61 | 9.26 | 11.01 |
| 0.9 | 500 | 26.18 | 35.54 | 29.96 | 40.68 |

**selection_leakage_controls** (share of replications with each outcome, Wilson 95% interval in brackets; `leaky_*` rows should be detected, `clean_*` rows should pass and never be flagged; rounds = n_scrambles, 8 transformations each)

| control | rounds | replications | leak_detected | passed | inconclusive |
|---|---|---|---|---|---|
| clean_screen | 1 | 300 | 0.000 [0.000, 0.013] | 0.000 [0.000, 0.013] | 1.000 [0.987, 1.000] |
| clean_screen | 3 | 300 | 0.000 [0.000, 0.013] | 1.000 [0.987, 1.000] | 0.000 [0.000, 0.013] |
| clean_selection_only | 1 | 300 | 0.000 [0.000, 0.013] | 0.000 [0.000, 0.013] | 1.000 [0.987, 1.000] |
| clean_selection_only | 3 | 300 | 0.000 [0.000, 0.013] | 1.000 [0.987, 1.000] | 0.000 [0.000, 0.013] |
| clean_tuning | 1 | 300 | 0.000 [0.000, 0.013] | 0.000 [0.000, 0.013] | 1.000 [0.987, 1.000] |
| clean_tuning | 3 | 300 | 0.000 [0.000, 0.013] | 1.000 [0.987, 1.000] | 0.000 [0.000, 0.013] |
| leaky_row_normalised | 1 | 300 | 0.957 [0.927, 0.975] | 0.000 [0.000, 0.013] | 0.043 [0.025, 0.073] |
| leaky_row_normalised | 3 | 300 | 1.000 [0.987, 1.000] | 0.000 [0.000, 0.013] | 0.000 [0.000, 0.013] |
| leaky_screen | 1 | 300 | 1.000 [0.987, 1.000] | 0.000 [0.000, 0.013] | 0.000 [0.000, 0.013] |
| leaky_screen | 3 | 300 | 1.000 [0.987, 1.000] | 0.000 [0.000, 0.013] | 0.000 [0.000, 0.013] |
| leaky_selection_only | 1 | 300 | 0.997 [0.981, 0.999] | 0.000 [0.000, 0.013] | 0.003 [0.001, 0.019] |
| leaky_selection_only | 3 | 300 | 1.000 [0.987, 1.000] | 0.000 [0.000, 0.013] | 0.000 [0.000, 0.013] |
| leaky_sign_agreement | 1 | 300 | 0.950 [0.919, 0.969] | 0.000 [0.000, 0.013] | 0.050 [0.031, 0.081] |
| leaky_sign_agreement | 3 | 300 | 0.990 [0.971, 0.997] | 0.010 [0.003, 0.029] | 0.000 [0.000, 0.013] |
| leaky_tuning | 1 | 300 | 1.000 [0.987, 1.000] | 0.000 [0.000, 0.013] | 0.000 [0.000, 0.013] |
| leaky_tuning | 3 | 300 | 1.000 [0.987, 1.000] | 0.000 [0.000, 0.013] | 0.000 [0.000, 0.013] |
| leaky_tuning_discrete | 1 | 300 | 0.980 [0.957, 0.991] | 0.000 [0.000, 0.013] | 0.020 [0.009, 0.043] |
| leaky_tuning_discrete | 3 | 300 | 0.997 [0.981, 0.999] | 0.003 [0.001, 0.019] | 0.000 [0.000, 0.013] |

<!-- sim-tables:end -->

Reading them honestly: coverage and size are for the stated generators (AR(1) Gaussian, GARCH(1,1), ARFIMA(0,0.3,0), two-state Markov mean/volatility switching) and finite n; the block methods improve on the i.i.d. bootstrap but still under-cover at strong persistence and in long-memory series, subsampling at rate 1/2 is
poor at these sample sizes, and none of this is a theorem.
