# Covariance and dependence research (MASTER_SPEC section 8)

Code: `src/portfolio/cov_advanced.py` (estimators), `cov_registry.py` (catalogue; wraps the estimators the platform already had), `cov_compare.py` (simulation, losses, out-of-sample harness), `cov_spd.py` (Riemannian geometry),
`cov_realised.py` (realised covariance and kernels), `src/probability/dynamic_copula.py` (time-varying dependence), `src/webapp/covariance_api.py` and the **Covariance research** card (`static/covariance_lab.js`) on the Stock Universe Explorer page.
Tests: `tests/test_cov_advanced.py`, `test_cov_geometry_realised_copula.py`, `test_cov_compare.py`, `test_covariance_api.py`, `test_webapp_covariance_browser.py`. References with their verification status: `RESEARCH_REGISTRY.md`, rows RC1-RC24.

Status: every item below is *implemented, unverified*: written from the formulas, tested against analytical benchmarks and simulations, **not** an independent verification and **not** a replication of any paper's published numbers.

## What was already there, and what was checked

`portfolio/covariance.py` (sample, EWMA, Ledoit-Wolf, PCA denoising, nearest PD), `portfolio/dynamic_covariance.py` (GARCH, DCC, O-GARCH), `riskengine/covariance.py` (detoning, graphical lasso) and `probability/copulas.py` (static copulas) are reused, not duplicated; the catalogue wraps them.

* Linear shrinkage: `linear_shrinkage_reference` is an independent transcription of Ledoit and Wolf (2004a, b). Its intensities agree with the platform's to 1e-9 for the identity (scikit-learn), diagonal and constant-correlation targets.
  **Finding (fixed in part):** the platform's identity-target branch returns scikit-learn's matrix on the divisor `T`, whereas the diagonal and constant-correlation branches use `T - 1` (a factor `(T-1)/T`, 0.4% at `T = 250`), and it ignored a supplied `delta`. The default call is unchanged bit for bit (pinned by `tests/test_covariance_exact.py` and used by `ml/risk_models.py`); a supplied `delta` is now honoured (mixing the `T - 1` sample covariance with `tr(S)/p` times the identity, as the other targets do), and `unbiased=True` gives the `T - 1` normalisation with the estimated intensity. Editing `portfolio/covariance.py` changes the source hash of the `riskmodels` verification group (`ml/verification.py`), which therefore reads as stale until it is re-run.
* Marchenko-Pastur: `pca_denoised_covariance` uses the upper edge with unit noise variance on a correlation matrix. `rmt_clip_covariance` fits the noise variance (trace rule), handles `q = N/T > 1`, and preserves the trace.
* Graphical lasso: the KKT conditions hold for the solution (tested against scikit-learn with a tight tolerance); with two variables the off-diagonal precision is zero exactly when `|s12| <= alpha`.
* DCC-GARCH: wrapped as a single-window forecast (`dcc_garch`), slow and capped in the API.

## Estimators

| Method | Idea | Key assumptions | Note |
|---|---|---|---|
| `nonlinear_shrinkage` | Ledoit-Wolf (2020) analytical nonlinear shrinkage: kernel density of the sample spectrum and its Hilbert transform, eigenvalue `d_i = lambda_i / ([pi c lambda_i f]^2 + [1 - c - pi c lambda_i Hf]^2)` | `p`, `n` large with `p/n` fixed; needs `p >= 12` | `p <= n` formulas read from the paper; the `p > n` branch was first written from the authors' code as remembered, then recomputed independently from Appendix C of the working paper by direct quadrature (`tests/test_cov_adversarial.py::test_nonlinear_shrinkage_singular_branch_equals_appendix_C_evaluated_by_direct_quadrature`, rtol 1e-6) and is flagged `verified = True` (agreement with the paper's formulas, not a replication of published numbers) while `sqrt5 h < 1`; beyond that the flag is False |
| `rie` | Bun-Bouchaud-Potters rotationally invariant estimator through the Stieltjes transform of the empirical spectrum | `T > N + 1` | formula as recalled from the review |
| `rmt_clipping` | Eigenvalues inside the Marchenko-Pastur bulk replaced by their mean | noise variance by the trace rule | `q > 1` allowed |
| `eigenvector_regularised` | stabilised signal subspace (block-bootstrap consensus or soft-thresholded eigenvectors) + flat noise floor | | **this module's own construction**, not a published estimator |
| `poet` | Fan-Liao-Mincheva principal orthogonal complement thresholding, adaptive soft/hard thresholds, `K` by Bai-Ng | approximate factor structure, sparse residual | `C` by cross-validation (own implementation), never below the smallest `C` giving a PD matrix |
| `factor_informed`, `dynamic_factor` | `B Sigma_f B' + D` with PCA or market factors; rolling loadings with EWMA factor/residual variances | diagonal residual covariance | dynamic version uses only the rows given |
| `tyler`, `huber`, `student_t`, `mcd` | robust scatter: Tyler's fixed point (shape only, trace-normalised), Huber weights, multivariate-t EM, FastMCD (scikit-learn) | elliptical (Tyler); majority clean (MCD) | Tyler's scale is a stated choice |
| `glasso_stable` | stability selection around the existing graphical lasso; constrained Gaussian MLE on the stable edges | sparse Gaussian graphical model | the Meinshausen-Buhlmann false-edge bound is printed as information, its conditions cannot be checked |
| `bayes_niw` | conjugate normal-inverse-Wishart: the posterior mean is `(k0 Sigma0 + S_c)/(k0 + T)`, with draws and credible intervals | Gaussian likelihood; the prior strength `k0` is a choice | empirical Bayes (`prior_obs = 'eb'`) uses the data twice and is flagged |
| regime mixtures | `regime_mixture_covariance` (arithmetic, law of total covariance, or log-Euclidean / affine-invariant Frechet mean) of regime covariances weighted by regime probabilities you supply | probabilities must be **filtered**, not smoothed | this lab does not estimate regimes |

Eigenvector overlap analysis (`eigen_overlap_analysis`, `rolling_eigenvector_overlap`): squared-overlap matrices between sample and population, sample and out-of-sample, and rolling-window eigenvectors; the out-of-sample eigenvalue `v_i' S_out v_i` against `lambda_i`
(the overfitting of the sample spectrum, which cleaning estimators try to predict); and the spiked-model limits `lambda -> ell (1 + q/(ell-1))`, overlap `-> (1 - q/(ell-1)^2)/(1 + q/(ell-1))` (checked by simulation: for `ell = 3`, `q = 1/4` the simulated overlap was 0.838 against the limit 0.833).

## Riemannian geometry (`cov_spd.py`)

Affine-invariant (Pennec et al. 2006) and log-Euclidean (Arsigny et al. 2007) distances, geodesics, the Frechet (Karcher) mean and piecewise-geodesic interpolation of covariance paths. Tests check symmetry, the triangle inequality on samples,
congruence invariance (all invertible `G` for the affine-invariant metric, orthogonal `G` for log-Euclidean), inversion invariance, geodesic endpoints, constant speed, the Riccati equation for the mean of two matrices, the Karcher gradient condition, the identical-matrices case,
equal determinants of the two means, the Loewner ordering below the arithmetic mean, and that the straight chord between two covariance matrices has a larger log-determinant than the geodesic.

## Realised covariance and kernels (`cov_realised.py`)

Realised covariance (dense, sparse, subsampled), the multivariate realised kernel `K(X) = sum k(h/(H+1)) Gamma_h` with the Parzen weight, jittering, the bandwidth `H* = c* xi^{4/5} n^{3/5}` with `c* = (k''(0)^2/k_{0,0})^{1/5}`: Parzen `c* = 3.5117` (the paper's text prints 3.51; 3.5134 follows only from rounding `k_{0,0}` to 0.269), quadratic spectral `c* = 1.7445` (`k''(0) = -36 pi^2/125`, `k_{0,0} = 1/2`; computed from the same formula, the paper's own value for it was not checked), refresh-time synchronisation.
The **Bartlett** weight has `k'(0) = -1`, outside the BNHLS theory (inconsistent under noise); its default bandwidth is a **heuristic of this module**, the minimiser of an approximate MSE, `H + 1 = (6 n^2 (n+3) omega^4 / IQ)^{1/3}` (proportional to `n`, capped at `n - 1`); on 120 simulated days (n = 400, noise sd 1.2e-3) the rule chose a median H of 25 and the empirical RMSE-minimising H on a grid was 40 (MSE 0.255 against 0.206 in units of the true variance squared, versus 33.6 at H = 1). `psd_guaranteed` is True only for Parzen and Bartlett: the quadratic spectral weight has infinite support and the sum is truncated at `H`, so positive semi-definiteness is not guaranteed (the smallest eigenvalue is reported).
Formulas were checked against the **working-paper version** (CREATES 2008-63) of the multivariate paper, not the published one.

**Daily OHLCV cannot support these estimators and the repository holds no intraday data** (`data/raw` is daily bars). The module runs on supplied arrays and on simulations with microstructure noise; **empirical validation is Blocked** for lack of data, and the API refuses daily-length input.
Simulated (one day = 23 400 ticks, two assets, daily volatility 1%, correlation 0.5, noise sd 2e-4, 40 days): realised variance on the finest grid was 19.7 times the truth (the formula `1 + 2 n omega^2 / IV` gives 19.7), the kernel 1.03 times (RMSE 6.7%), 5-minute realised variance 1.06 times (RMSE 15.6%).
Plain realised covariance on refresh-time returns stays attenuated under asynchronous trading (correlation 0.51 against a true 0.7; the calendar-grid estimate 0.07).

## Dependence and tail dependence over time (`dynamic_copula.py`)

Rolling Kendall tau, empirical lower/upper tail dependence at level `q`, Student-copula-implied tail dependence; a walk-forward **DCC copula** (Engle's recursion on copula scores; `(a, b)` from the Gaussian correlation quasi-likelihood also for the Student copula: disclosed approximation); scores from the
empirical distribution of the *previous* rows only. `evaluate_dependence_models` scores static, trailing-window and DCC Gaussian and Student copulas out of sample with paired HAC intervals. On a simulated pair with a sinusoidal correlation and t(5) tails the filtered correlation tracked the truth
(correlation 0.92 Gaussian, 0.88 Student) and the DCC Student copula had the highest log score (+0.099 per day over the static Gaussian, interval [0.077, 0.121]; 3 000 days, seed 6): a statement about recovery of a known structure, not about markets.

## Comparison harness (`compare_covariance_estimators`)

Rolling, strictly out of sample: every fit sees only the `window` rows before the decision row; the minimum-variance portfolio is held for the next `hold` rows. Reported: Frobenius / Stein / minimum-variance losses and the ratio to the oracle rotation-equivariant estimator (simulations), realised volatility, calibration (log of realised / forecast variance with a HAC interval), QLIKE,
turnover after drift, effective number of bets, diversification ratio, 95% CVaR, condition numbers, how often a positive-definite repair was needed and how large it was, failures with the first reason, sensitivity to bootstrap perturbation of the window, and paired HAC intervals of squared-return differences against a baseline with Holm-adjusted p-values.
**No superiority is claimed without an interval that excludes zero, and then only for that sample, window and universe.** The paired quantity is a noisy proxy of variance.

Example on real data (the platform's 15 ETF files, 4 892 days to 2026-09-21, window 252, 220 monthly decisions, unconstrained GMV, baseline sample covariance): the sample, Tyler, Huber, Student-t, RIE and nonlinear-shrinkage estimates gave realised volatilities within 1% of each other
and paired differences whose intervals were narrow around zero (relative differences between -1.3% and +0.6% of the baseline's mean squared return; Holm p of 0.05 to 1.0, 12 comparisons), i.e. **no demonstrated difference**. `lw_identity` and `bayes_niw` (identity prior target) were far worse (realised volatility 2.5% against 1.05%): shrinking towards a scaled
identity ignores that these assets' variances differ by orders of magnitude (cash-like `SHY` against equities), a failure of the target, not of shrinkage. `poet`, `factor_informed` and `pca_denoised` were worse with intervals excluding zero. The condition number of every covariance estimate was of order 10^4 (a cash-like asset dominates the GMV). This run is historical, one universe, one window.

On simulated factor-model data (20 assets, 1 500 days, window 120, seed 1, 65 decisions): the linear-shrinkage, nonlinear-shrinkage, RIE, Marchenko-Pastur-clipping, POET and Bayesian estimates had lower Frobenius loss than the sample covariance (nonlinear shrinkage 1.32 times the oracle's loss against 1.56 for the sample), while the
PCA-factor and dynamic-factor estimates had a *higher* one (2.05, 2.09); realised GMV variance was lower than the sample's with intervals excluding zero for all of those eight and not for Tyler, Huber, Student-t and the Bayesian estimate (Gaussian data, where robust scatter has nothing to add).

## Numerical findings worth knowing

* Nonlinear shrinkage on an identity population (p = 100..200, n = 400..800): mean absolute deviation of the shrunk eigenvalues from 1 of 0.024-0.037 (the sample eigenvalues spread over 0.08-2.9); on a spiked population (p = 100, n = 300, 10 replications) Frobenius loss per asset: sample 0.448, linear identity 0.309, nonlinear shrinkage 0.123, RIE 0.159, MP clipping 0.140, oracle 0.110.
* POET beat the sample on a sparse-residual factor model (0.645 against 0.783 per asset) but the sample-eigenvector nonlinear shrinkage was better still (0.540): POET is not uniformly best, and with `T > N` the smallest-PD-constant rule degenerates to the sample covariance, which is why the cross-validated constant is the default.
* Tyler's shape error at `t(3)` tails was 0.52 against the sample covariance's 1.51 (25 replications), and nearly unchanged between `t(3)` and Gaussian data (distribution-free).

## Wiring

The Portfolio lab's covariance menu (`portfolio/lab.py`, `webapp/lab_api.py`) now also offers `rmt_clipping`, `poet`, `tyler`, `huber`, `student_t`, `bayes_niw` and `factor_informed` (`ADVANCED_COV_METHODS`); `COV_METHODS` and the default (`shrinkage`) are unchanged.
**Not wired into the ML allocation** (`ml/risk_models.py`): its `METHODS` tuple is validated by `ml/config.py` and `ml/portfolio_alloc.py`, and `risk_models.py` / `portfolio/covariance.py` are inside the source hashes of the `riskmodels`, `allocation` and `notrade` verification groups (`ml/verification.py`), so editing them would mark those checks stale.
`nonlinear_shrinkage` is also not in the lab menu (it needs at least 12 assets).

## Limitations

* The RIE formula, the realised-kernel details of the published paper, the Meinshausen-Buhlmann bound and several classical results are not verified against their sources (see the registry). The nonlinear shrinkage `p > n` branch agrees with Appendix C of the working paper (independent quadrature), not with published numbers; for `sqrt5 n^-e >= 1` (exponent below 0.25 at n = 29) the principal value at the origin is used, flagged `verified = False`, and a non-positive null-space eigenvalue raises `ValueError`.
* Realised kernels: the quadratic-spectral bandwidth constant is computed from the BNHLS formula applied to a truncated infinite-support kernel (this module's use of it); the Bartlett bandwidth is a heuristic (see above); the multivariate bandwidth is the mean of the univariate ones. The API guard for "intraday" input checks the **number of rows only**: a long daily series is indistinguishable from an intraday one by length, and a plausibility rule on the values (e.g. a daily-looking volatility) would wrongly refuse legitimate volatile or illiquid intraday data, and the endpoint takes no timestamps, so it is documented, not enforced.
* `psd_guaranteed` is a statement about the weight function, not a numerical check: use `min_eigenvalue`.
* Degenerate input: the registry converts `ZeroDivisionError` / `FloatingPointError` into `ValueError`; `/estimate` refuses constant columns by name (zero variance makes correlations and the spectrum panel undefined).
* `eigenvector_regularised` is this module's construction.
* The dynamic copula's `(a, b)` come from a Gaussian quasi-likelihood.
* The harness uses the minimum-variance portfolio and squared daily returns as a variance proxy; transaction costs are not charged.
* The platform source offers only the bundled daily files (offline); other tickers need the platform's own downloader and are not fetched here.

## Fixes after the independent verification (section 8)

Defects found by the verifier (`tracking/updates/verify_covariance.json`) and fixed in source, each with the strict-xfail test turned into a passing test (no assertion changed, except two that pinned the *stale* `verified = False` flag of the `p > n` branch, which the verifier itself had shown to be wrong): per-kernel realised-kernel bandwidth (and the 500s on the card's Quadratic spectral / Bartlett options); the estimator tab clears the previous method's parameters; the `sparse_pairs` generator adds block-diagonal residual correlation 0.3 to the factor part, so the truth is positive definite by construction; `psd_guaranteed` False for the truncated quadratic spectral weight; `glasso_stability_selection` no longer deflates the variances twice (`diag = sample variance, ddof = 1`); API 400s for non-object `params`, non-string / unhashable `methods` and `baseline`, constant columns, and registry `ValueError` for numerical breakdown; strict booleans; a bounded bandwidth for the nonlinear shrinkage singular branch; `ledoit_wolf_shrinkage('identity')` honours `delta` and has an `unbiased` option. These are **implemented, unverified** until an independent pass repeats the verification.
