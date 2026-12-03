# Bayesian changepoints and regime models

MASTER_SPEC section 9. Code: `src/models/regime_bayes.py` (BOCPD, hazards, the `RegimePath` contract), `regime_hmm.py` (sticky HMM, hidden semi-Markov, time-varying transitions, durations, Gibbs sampler, switching
state space), `regime_smc.py` (particle filters), `regime_breaks.py` (structural breaks), `regime_policy.py` (uncertainty, adaptive weights, conditioned covariance / alpha / risk budgets, policies), `regime_sim.py`
(synthetic-truth studies, offline historical illustration). API: `src/webapp/regimes_api.py` (`/api/regimes/bayes/*`). UI: a card at the bottom of the Market Regime Lab (`regime_bayes.js`, mounted by a one-line hook in `regime.js`).
The existing `models/regimes.py` (`bocpd`, `forward_filter`, `backward_smooth`, `walk_forward_hmm`) is **extended, not replaced**: the new BOCPD is tested against it and against enumeration.

**Status of every claim below: implemented from the cited papers' formulas and checked against the tests named; no published number has been reproduced; all simulations are synthetic.** Nothing here shows that any
regime model improves a strategy's profit.

## 1. Filtered versus smoothed: the contract

* **Filtered**: row t is P(S_t | y_1..y_t). **Smoothed**: row t is P(S_t | y_1..y_T) (look-ahead). A third trap is a *filtered* path whose **parameters** were fitted on the whole sample.
* `RegimePath(probs, kind, parameters)` records both. `require_realtime()` raises `LookAheadError` for a smoothed path and for `parameters="estimated_full_sample"`; allocation, risk, alpha and urgency functions
  (`regime_policy`) call it. `RegimePath.as_of(t)` refuses to truncate a smoothed path (its early rows already contain later data).
* Every API payload carries `probability_kind`; the `/hmm` payload returns both versions side by side, each labelled, with the out-of-sample start when `fit_fraction < 1`.
* Tests: rewriting the future leaves filtered outputs up to t bit-identical and changes smoothed ones (`test_regime_hmm.py`, `test_regime_bayes.py`, `test_regimes_api.py`).
* **The bias, on synthetic data** (`smoothing_bias_demo`; `python scripts/run_regime_studies.py` reproduces it; synthetic returns with true parameters, 40 simulations of 500 days per seed, rule "hold tomorrow iff
  P(calm) > 0.5 at today's close"). Mean and range over **seeds 0 to 9**: annualised Sharpe filtered 0.91 (0.77 to 1.04), smoothed 1.15 (1.04 to 1.22), an oracle that knows the true regimes 1.11 (1.00 to 1.21), buy and
  hold 0.34 (0.16 to 0.56); smoothed minus filtered 0.23 (0.18 to 0.35), smoothed better in 68% of simulations (60% to 88%) per seed. The smoothed rule roughly matching the oracle is the signature of leakage (it sees
  tomorrow's return), not skill. (An earlier draft of this page quoted 0.90 / 1.19 / 1.09 / 0.45 for "500 days"; those came from a 600-day run of one seed and are superseded.)

## 2. Bayesian online changepoint detection (`regime_bayes.py`)

Adams and MacKay (2007). H(r) = P(the run ends after its (r+1)-th observation | it has lasted r); the recursion and the three conjugate predictives (Gaussian with known variance; Student-t from a
Normal-Inverse-Gamma prior; multivariate-t from a Normal-Inverse-Wishart prior) are in the module docstring.

* **Verification.** The run-length posterior equals a brute-force sum over all 2^t change configurations (t up to 10) for the Gaussian, Student-t and multivariate predictives, with constant and Weibull hazards, to
  1e-12. The platform's existing `bocpd` is the same recursion: it matches the enumeration (burn-in 2, 11 steps) and my implementation on a 350-step series to 1e-8 (expected run length, short-run mass, MAP).
  The one-dimensional NIW equals the NIG; the single-run predictive integrates to one and equals SciPy's Student-t / multivariate-t.
* **P(r_t = 0) is uninformative under a constant hazard**: it equals the hazard exactly (tested). Read the mass on short runs P(r_t <= s) and the MAP run length instead; with a Weibull (run-length dependent) hazard
  P(r_t = 0) does vary.
* **Hazards**: constant (mean run length), discrete Weibull H(r) = 1 - exp(-(((r+1)/s)^k - (r/s)^k)) (k > 1 rising, k < 1 falling; k = 1 geometric), tabulated, from a duration pmf. **Learned** by marginal likelihood
  over a grid. All hazards advance in lockstep and **every** output row (change probability, short-run mass, expected and most probable run length, the binned run-length posterior, the predictive density and its
  running sum) is the average over the grid with weights P(hazard | data up to t): filtered (tested by rewriting the future). Only the single "best" hazard (the whole-sample optimum) and the per-hazard log
  marginal likelihoods are hindsight, and the payload says so. On simulated series the grid picks a shorter mean run when changes are frequent (tests) and a rising Weibull hazard for regular durations.
* **Approximation**: `max_run` prunes the least probable run lengths (the dropped mass is reported). The expected run length degrades under pruning but the short-run mass used by alarms does not (tested).
* **Prior** is empirical Bayes from the first `burn_in` observations, which the recursion then does not see; row t is a function of the past.
* **Warm-up**: the first observations of any recursion have short runs by construction; the API does not alarm on them.

## 3. Regime models (`regime_hmm.py`)

* **Sticky HMM** (finite-state version of Fox et al. 2011): MAP-EM with rows ~ Dirichlet(alpha + kappa e_i). EM matches the library log-likelihood to 1e-3, the penalised objective never decreases, a huge kappa freezes the
  chain, forward-backward equals enumeration of all state paths (filtered, smoothed, pairwise, P(change)). The infinite-state HDP is not implemented.
* **Hidden semi-Markov** (Yu 2010): exact filter / smoother on the (state, remaining-time) chain; verified against enumeration of all segmentations; with geometric durations and D >= T it **is** the HMM (equal likelihood and
  filtered probabilities); EM recovers non-geometric (Poisson-shaped) durations and beats the HMM by > 20 log-likelihood on such data. Durations: non-parametric, geometric (tail lumped at D), shifted Poisson. The mean duration
  is a lower bound when mass sits at D; the first segment starts at day 1.
* **Time-varying transition probabilities**: multinomial logit on a covariate known at the end of the previous day (so causal; tested by rewriting the covariates). The M-step gradient equals finite differences; the
  fitted slope recovers the simulated one and beats the constant chain; uninformative covariates are shrunk to zero. The API's covariate is the 20-day trailing volatility.
* **Durations**: Kaplan-Meier with right censoring (first spell dropped as left-censored), censored geometric and discrete-Weibull maximum likelihood (the geometric matches its closed form; the Weibull recovers shape 2.5
  / scale 30 from 400 simulated spells).
* **Hierarchical Bayesian regimes**: weak-limit sticky HDP-HMM Gibbs sampler with Normal-Inverse-Gamma emissions. Forward-filtering backward-sampling is exact (sample frequencies of all 16 paths match enumeration);
  with one state the emission posterior equals the analytic NIG; on simulated data the posterior mode of the number of occupied states is 2 and the credible intervals cover the true volatilities; a larger kappa reduces
  spurious changes. Hyperparameters are fixed (not sampled). The auxiliary table-count and sticky-override steps follow the sampler of Fox et al. as I understand it; **I have not compared them with the paper's text or
  numbers**. Posterior summaries are smoothed. Sizes are modest (T <= 500 in the API).
* **Switching state space**: GPB1, GPB2 (the Kim filter) and IMM. **All are approximations** of an exact filter with K^t components. Exact where theory says: K = 1 equals the Kalman filter (`econometrics/statespace.py`);
  with a memoryless state all three equal the HMM filter; GPB2 equals enumeration for the first two observations; on a six-observation example the largest probability error against enumeration is reported by the test
  (below 0.1), GPB2 not worse than GPB1.

## 4. Particle filters (`regime_smc.py`)

Bootstrap (Gordon, Salmond and Smith 1993) and auxiliary (Pitt and Shephard 1999) filters; systematic, stratified, residual, multinomial resampling (unbiased, tested); ESS-triggered resampling (threshold 0 never,
1 always). The likelihood estimate is unbiased on the natural scale (tested over 400 runs). Verified against: the exact Kalman filter (log-likelihood and filtered mean within Monte Carlo error; RMSE slope vs N between -0.75 and
-0.3, theory -0.5), the exact HMM filter on a discrete model, and a 500-point grid filter for stochastic volatility and for regime-switching stochastic volatility (regime probabilities within 0.03 on average). Filtered only:
no smoother is offered.

## 5. Structural breaks (`regime_breaks.py`)

Chow (exact F), sup-F / sup-Wald with trimming (Andrews 1993) and **critical values by simulation**: finite-sample (exact for the design under iid Gaussian errors; the size of the test with that value is 5% by Wilson
interval) and asymptotic (sup of a Brownian-bridge functional). My simulated asymptotic sup-Wald critical values for p = 1, trimming 0.15 are 7.06 / 8.69 / 12.46 at 10% / 5% / 1% (seed 1, 40,000 replications, 2,000-point grid). They are consistent with
Monte Carlo error but **not exact**: the 5% value over seeds 1 to 4 is 8.69, 8.78, 8.69, 8.69, and a grid sup underestimates the continuous one slightly. I have **not** checked them against Andrews' published table
(its bibliographic record was verified, its table values were not). OLS-CUSUM
(Ploberger and Krämer 1992, Kolmogorov limit). Page's CUSUM (online; reference mean and sd from a given window, so with an estimated reference the false-alarm rate exceeds the nominal one). Dynamic-programming
segmentation (Bai and Perron 1998, 2003): equal to exhaustive search on small problems for the mean model, a regression with a slope change, and the Gaussian (mean and variance) cost; minimum segment length enforced;
BIC and LWZ select the number of breaks (for the Gaussian mean-and-variance cost the BIC counts a mean and a variance per segment plus the m break dates, 2(m + 1) + m = 3m + 2 parameters; an earlier version
counted 3(m + 1) + m, which was wrong and is fixed) (the LWZ constants 0.299 and exponent 2.1 are as I recall them from Bai and Perron (2003) and are **not verified**); Bai-Perron's sequential supF(l+1 | l) tests and
break-date confidence intervals are **not implemented**. All but Page's CUSUM are **retrospective**. The tests assume iid errors and are not robust to heteroskedasticity or autocorrelation.

## 6. Uncertainty, weighting, conditioned risk (`regime_policy.py`)

* **Regime uncertainty**: entropy (nats and normalised), margin, effective number of regimes, P(change today).
* **Adaptive model weights** (dynamic model averaging with forgetting, Raftery, Kárný and Ettler 2010): rows sum to one; forgetting 1 equals Bayesian model averaging, forgetting -> 0 follows the latest likelihood;
  the predictive weights for day t do not depend on day t (tested); forgetting re-weights faster after a switch.
* **Mixture covariance** (law of total covariance, list of regime covariances + probabilities): equals the covariance of a simulated mixture, PSD, limits correct. **Soft-assignment moments** with effective sample
  sizes. **Regime-conditioned alpha**: probability-weighted IC with a Fisher-z interval on the effective sample (an association, not causation) and `fit_apply_regime_alpha`, which fits only on outcomes already known at
  the training end (rewriting later outcomes changes nothing). **Risk budgets**: `risk_scale` (expected or conservative budget, entropy haircut, explicit bounds), `blend_risk_budgets`, `volatility_target_scale`.
* **Policies** return recommendation dataclasses with their reason: `retrain_signal` (persistent filtered short-run mass above a threshold, with a cooldown; causal path tested), `risk_scale`,
  `execution_urgency` (a risk-reducing trade is hurried when a change is likely, a risk-adding one slowed, bounded). They are rule-based heuristics; **no profit improvement is claimed or estimated**.
* **Retraining integration**: `ml/adaptive_retrain.evaluate_triggers(..., changepoint=rec.to_dict())` reports the recommendation as an extra, *informational* row `changepoint_alert` (`enabled` False, never in `fired`). The
  default (`None`) leaves behaviour unchanged. Making it a real trigger would need `changepoint_alert` added to `ml/retrain.TRIGGERS` (an existing contract), which was not done. Allocation and execution integration
  are the `risk_scale`, `volatility_target_scale` and `execution_urgency` functions and the `/policy` endpoint; wiring them into `ml/portfolio_alloc.py` was not done (its contract takes a static risk budget).

## 7. Evidence on simulated data (`regime_sim.py`, `/simulate`, `scripts/run_regime_studies.py`; synthetic; seeds explicit)

The figures depend on the seed. `python scripts/run_regime_studies.py` runs every study with seed 0 and with 2026 (the API default) and writes `reports/regime_studies.json`; standard errors are across simulations.

* **Detection** (BOCPD, Student-t, mean run 100, rule P(run <= 5) >= 0.5, 20 series of 400 days with a new N(0, 9) mean at each change). Seed 0: 46 of 75 changes detected within 20 days, delay 2.0 +- 0.6 days
  (median 0.5), precision 0.57 +- 0.05, recall 0.60 +- 0.07, F1 0.57 +- 0.06, 3.3 false alarms per 1000 days with changes, 3.1 with none. **Seed 2026: 41 of 75, delay 1.2 +- 0.4, precision 0.51 +- 0.06, recall 0.53
  +- 0.07, F1 0.50 +- 0.06, 3.5 and 3.4 false alarms per 1000.** Changes to a nearby mean are often invisible, hence recall well below one; the spread between seeds is of the order of the standard errors.
* **Hazard recovery** (8 series of 800, true mean run 60, grid factor 2): seed 0 selected 60 six times and 120 twice; seed 2026 selected 60 five times, 30 once and 120 twice (all within a factor of 2).
* **HMM recovery** (T = 1500, true stay 0.98 / 0.95, sigma 1 / 3, 4 series): mean absolute error of the self-transition 0.002 / 0.013 (seed 0), 0.004 / 0.012 (seed 2026); of the volatility 0.010 / 0.050 and 0.012 / 0.056.
  HSMM mean durations (geometric truth, D = 80): relative error 18% / 34% (seed 0) and 13% / 39% (seed 2026), biased low by the lumped tail.
* **Calibration** (10 series of 800, high-variance regime, 10 bins). Seed 0: true-parameter filter ECE 0.010, Brier 0.093; fitted on the first half and filtering the rest ECE 0.049, Brier 0.095; smoothed (true
  parameters) ECE 0.009, Brier 0.056, accuracy 92% against 88% filtered. Seed 2026: ECE 0.011 / 0.019 / 0.007 and Brier 0.091 / 0.092 / 0.057. The out-of-sample ECE therefore varies by a factor of two or more across seeds.

## 8. Historical illustration (`/illustration`)

Offline daily prices from `data/raw` (nothing fetched). BOCPD alarms and a 2-state HMM filtered out of sample (fitted on the first half) beside its full-sample smoothed version. **No regime truth exists, nothing is
scored and no performance is claimed**; alarm dates are shown for orientation only.

## 8b. Defects found by the independent verification, and what changed

* **Look-ahead through the parameters of `/smc` and `/switching`**: the level of the log-variance, the noise variances and the state prior used to come from the whole series. They now come from a calibration window
  (the first `calibration_n` observations, default min(60, T/4), or your own `log_variance`); the payload carries `calibration.realtime_from`: rows from there are real-time, earlier rows were filtered with parameters
  that saw their own future. Tests rewrite the future and compare the earlier rows bit for bit.
* **Learned hazard**: all outputs are now the filtered grid mixture (section 2).
* **Degenerate and extreme input**: a constant series, a value above 1e100 in magnitude, an integer too large for a float, a non-string date or a ragged matrix are refused with HTTP 400 on every endpoint (the break
  tests, `sup_f_test`, `ols_cusum`, `chow_test`, `bai_perron`, raise `ValueError` for a constant series). `GaussianKnownVariance` caps the standardised square so that an observation beyond 1e154 no longer makes the
  posterior NaN (the cap keeps the arithmetic finite; beyond roughly 1e150 the true log density is not representable, so which run lengths such a row favours is decided by rounding: the row is still a proper distribution, but use the Student-t predictive for data with outliers of that size. The recursion subtracts the largest log joint before adding the hazard terms, which keeps every row normalised at any size of outlier); the particle filter refuses observations above 1e100.
* **Strict typing**: numbers must be JSON numbers (no booleans, no numeric strings), integer settings must be whole numbers, booleans must be `true` / `false`; `values` may not contain booleans or strings.
* **Gibbs burn-in default** is 40% of the iterations (any 60 to 400 iterations work); `prob_other` and `probability_other_states` give the probability mass of states below the 3% share, so rows sum to one.
* **`/hmm` real-time label**: with `fit_fraction < 1` the path-level `filtered.realtime` is **false** (`realtime_status` "partial"): only rows from `filtered.realtime_from` are real-time; earlier rows lie in the fitting window and were filtered with parameters fitted on them. With a whole-series fit `realtime_from` is null and `realtime_status` is "none". The chart splits the filtered line into the in-window part and the real-time part.
* **TVTP covariate** is the trailing 20-day volatility with the expanding standard deviation of the data so far for the first rows (no backward fill).
* **Conservative `risk_scale`** with a threshold above every probability says so in words.

## 9. Limitations (not hidden)

Gaussian emissions throughout (no heavy-tailed emissions except the BOCPD Student-t predictive); BOCPD assumes iid observations within a run (no autocorrelation); the learned hazard is a finite grid; the hierarchical
sampler fixes its hyperparameters and has not been checked against the paper's results; switching state-space parameters are supplied, not estimated (no EM for the switching model); the API's switching model is a local
level with two state-noise variances; particle filters use fixed model parameters (no particle MCMC); HSMM tails are lumped; structural-break tests are retrospective and assume iid Gaussian-type errors; the finite-sample
critical values are for the constant-only design (or the supplied design) only; the Andrews table values and the LWZ constants were not verified; `changepoint_alert` is informational in `adaptive_retrain`; no allocator is
wired to the risk-scale functions; nothing has been evaluated on prospective data or shown to improve a strategy.

## References (verification status in `RESEARCH_REGISTRY.md`, entries RG1-RG14)

Adams and MacKay (2007) arXiv:0710.3742; Hamilton (1989) Econometrica 57(2):357-384; Yu (2010) Artificial Intelligence 174(2):215-243; Fox, Sudderth, Jordan and Willsky (2011) Annals of Applied Statistics 5(2A):1020-1056;
Gordon, Salmond and Smith (1993) IEE Proceedings F 140(2):107-113; Pitt and Shephard (1999) JASA 94(446):590-599; Doucet and Johansen (2011) in the Oxford Handbook of Nonlinear Filtering; Kim (1994) Journal of
Econometrics 60(1-2):1-22; Blom and Bar-Shalom (1988) IEEE Transactions on Automatic Control 33(8):780-783; Andrews (1993) Econometrica 61(4):821-856 (corrigendum 2003, 71(1):395-397); Bai and Perron (1998)
Econometrica 66(1):47-78 and (2003) Journal of Applied Econometrics 18(1):1-22; Ploberger and Krämer (1992) Econometrica 60(2):271-285; Liu, Wu and Zidek (1997) Statistica Sinica 7:497-525; Raftery, Kárný and Ettler
(2010) Technometrics 52(1):52-66.
