# Sequential (anytime-valid) statistical evidence

Code: `src/validation/sequential.py` (methods), `sequential_sim.py` (Monte Carlo evidence about the methods), `evidence_engine.py` (integration with the fixed-sample procedures and the prospective ledger).
API: `src/webapp/sequential_api.py` (`/api/evidence/sequential/*`). UI: the *Sequential evidence* card on the **Research Evidence** page (`static/evidence_sequential.js`).
Tests: `tests/test_sequential_evidence.py` (39), `tests/test_sequential_evidence_api.py` (15), `tests/test_webapp_sequential_evidence_browser.py` (7). Reproducible simulations: `python scripts/run_sequential_simulations.py`.

## 1. Why a second kind of evidence

A p-value is valid at one pre-specified sample size. Financial research is monitored continuously and stopped when the result looks good; for i.i.d. data with a true null the usual t-test, read after every
observation from n = 10 and stopped at the first p < 0.05, rejects **40.4%** of the time over 400 days (95% Wilson interval 37.4–43.5%; 1000 simulations, seed 2026, `reports/sequential_simulations.json`, `peeking_type1`); read once at the end it rejects 4.7% (3.6–6.2%).
The betting e-process below, monitored the same way, rejected 2.6% (1.8–3.8%), and the normal-mixture confidence sequence 0% (0–0.4%).

## 2. Definitions

* **e-value**: a non-negative statistic E with E[E] ≤ 1 under the null. Markov: P(E ≥ 1/α) ≤ α.
* **e-process / test supermartingale**: (E_t) dominated by a non-negative supermartingale under the null with E_0 = 1. **Ville's inequality**: P(sup_t E_t ≥ 1/α) ≤ α. The null is rejected the first
  time E_t ≥ 1/α, whatever the stopping rule. `1 / max_s E_s` is an anytime-valid p-value.
* **confidence sequence** C_t: P(for all t, θ ∈ C_t) ≥ 1 − α. It may be read after every observation.

## 3. Betting e-process for a bounded mean (`betting_e_process`, `mixture_e_process`)

Observations X_t ∈ [a, b] with bounds fixed before the data are seen; null H₀: E[X_t | F_{t−1}] ≤ m for all t (a **conditional** null). Scale to [0, 1] (x, m'). The capital after t rounds is

  K_t = ∏_{i≤t} (1 + λ_i (x_i − m')),  λ_i ∈ [0, c/m'] predictable (a function of x_1..x_{i−1}), c < 1.

Each factor is positive for every x ∈ [0, 1], and has conditional mean ≤ 1 under H₀, so K is a non-negative supermartingale. `bet="agrapa"` uses λ_t = (μ̂_{t−1} − m') / (σ̂²_{t−1} + (μ̂_{t−1} − m')²)
truncated to [0, c/m'] with μ̂, σ̂² the shrunken running mean and variance (Waudby-Smith and Ramdas 2024). `mixture_e_process` averages fixed bets over a grid (an average of e-processes is an e-process).
Tested: capital equals the product of its factors; changing later observations never changes earlier bets (no look-ahead); Ville's bound by simulation; composite null; mirror symmetry.

**Assumptions** (also shown with every result): bounded observations (a value outside the declared bounds is refused unless `clip=True`, which is counted and changes the series tested); a null about the
*conditional* mean; no independence assumed, but an autocorrelated series whose conditional mean differs from m violates the null: with AR(1), φ = 0.5, unconditional mean 0, the rejection rate of a true
unconditional null was **21.7%** in simulation (`assumption_violations`, 1000 runs). Volatility clustering (a martingale difference) kept the rate at 3.1%, heavy tails clipped to the bounds 3.2%, i.i.d. bounded 3.3%.
Clipping a negatively skewed series (1 − Exp(1), mean 0 before clipping at −1) rejects the true null **96%** of the time because clipping changes the mean being tested.

## 4. Confidence sequences

`confidence_sequence_betting`: for each candidate mean m a hedged capital ½K⁺(m) + ½K⁻(m) (bets on "above" and "below") is a test martingale at the true mean, so {m : capital_t(m) < 1/α} contains it at every time with
probability ≥ 1 − α; intersecting over time keeps validity. The interval is the hull of the accepted grid points. It covers the **average of the conditional means**.
`confidence_sequence_subgaussian`: the mixture supermartingale for σ-sub-Gaussian increments with a N(0, v) mixing law is (1 + vσ²t)^(−1/2) exp(v S_t² / (2(1 + vσ²t))) (identity checked by quadrature), giving
|S_t| ≤ √((σ²t + 1/v)(log(1 + vσ²t) + 2 log(2/α))). Requires sub-Gaussian tails; heavy-tailed returns violate it.

## 5. SPRT (`sprt_gaussian`)
Wald's test of a simple H₀: μ = μ₀ against H₁: μ = μ₁ for i.i.d. N(μ, σ²) with σ declared: stop when the log likelihood ratio leaves (log(β/(1−α)), log((1−β)/α)). The ratio is a test martingale under H₀
(mean 1, tested). It assumes independence and Gaussianity, which returns do not satisfy exactly.

## 6. Multiple testing
* `e_bh` (Wang–Ramdas 2022): reject the k* largest e-values, k* = max{k : e_(k) ≥ m/(αk)}; FDR ≤ α m₀/m under **any** dependence. `e_bonferroni`: e_i ≥ m/α.
* Online: `lord_plus_plus` and `saffron` (p-values; **independence** assumed); `e_lond` (e-values; arbitrary dependence). Simulation (`online_fdr`, α = 0.1, 400 hypotheses, 20% non-null, 200 runs): on
  independent streams LORD++ and SAFFRON had FDR 0.059 (s.e. 0.002) and power 0.73; e-LOND on p-values calibrated to e-values was valid but conservative (FDR ≈ 0, power 0.12 independent / 0.16 correlated), as the
  literature reports. With equicorrelated z-scores (ρ = 0.5), where the independence assumption of LORD++ and SAFFRON fails, FDR was 0.047 (s.e. 0.008) for LORD++ and 0.109 (s.e. 0.015) for SAFFRON: the latter
  is within about one standard error of 0.1, so this run neither shows nor rules out a violation; it is reported because the proof does not cover it.
* Calibrators: `p_to_e(p, κ) = κ p^(κ−1)` (integral 1, tested), `e_to_p = min(1, 1/e)`. Merging: arithmetic mean of e-values for one hypothesis is valid under dependence; the product only under independence
  or sequential conditioning (the test shows the product of two perfectly dependent e-values is not an e-value).

## 7. Applications
* **Forecaster comparison** (`compare_forecasters`): D_t = loss_A − loss_B with |D_t| ≤ declared bound; two one-sided e-processes and a confidence sequence for the average difference. An undeclared bound (taken
  from the data) is flagged `anytime_valid: False`.
* **Sharpe ratio** (`sequential_sharpe_bounds`): no exact anytime-valid interval exists without extra assumptions. The function composes confidence sequences (α/2 each) for the mean and the second moment
  and bounds S = E[r]/√E[r²]; since σ ≤ √E[r²] it is conservative. Per period, not annualised.
* **VaR / ES** (`var_e_process`, `es_e_process`, `joint_var_es_e_process`): VaR — betting on the exceedance indicator against q = 1 − level (conditional null; a wrong rate is detected; clustering is detected
  only with `by_previous_breach=True`, whose power is limited when breaches are rare). ES — by the Rockafellar–Uryasev identity E[(L − VaR)^+] = q (ES − VaR) (checked by quadrature), Z_t = (L_t − VaR_t)^+ /
  (q (ES_t − VaR_t)) has conditional mean 1 under correct forecasts; capital ∏(1 + λ_t(Z_t − 1)) with λ_t from the past. **Conditional on the VaR forecast being the true quantile**; the joint process averages the
  two. Simulated (n = 750, level 97.5%, 300 runs): type I for a correct forecast 1.7% (VaR), 3.0% (ES), 2.3% (joint); with volatility understated by 20% they rejected 97.3%, 96.3% and 97.7%; by 35% all 100%. The construction is derived here from the
  identity; it is **not** claimed to coincide with the e-statistics of Wang, Wang and Ziegel.
* **Alpha deterioration** (`e_detector`): R_t = (R_{t−1} + 1)(1 + λ(m − x_t)) with λ fixed from the smallest shift δ worth detecting; R_t − t is a supermartingale under no change, so the average run length
  is ≥ 1/α. The API's decay mode estimates the reference level from the first days of the series, so the guarantee is approximate there.
* **Prospective ledger** (`ledger_evidence`): the rank IC of each settled prospective decision lies in [−1, 1]. Decisions with overlapping outcome windows break the conditional null, so the series is thinned
  to every h-th decision. Replayed commitments never count.
* **Candidates** (`candidate_evidence`): per-candidate e-values with e-BH next to White's Reality Check, Hansen's SPA, HAC t-tests with BH, the deflated Sharpe ratio of the best, PBO, the **CPCV distribution of
  the selection rule** (`cpcv_selection`: choose the in-sample best on purged/embargoed training groups, record its out-of-sample Sharpe over all C(N, k) splits and the C(N−1, k−1) assembled paths) and a **block
  sign-flip permutation test of the best candidate** (`permutation_max_t`, a randomisation test, exact under the symmetry null; the same flips are applied to every candidate) — each with its own assumptions
  (`FIXED_SAMPLE_ASSUMPTIONS`). Measured level of the permutation test (3000 runs each, α = 0.05, 5 candidates, n = 300): i.i.d. normal 4.7–5.3%, Student-t(6) 4.9%, t(3) 5.2%, GARCH(0.1, 0.85) with blocks of
  10 4.5%. On pure noise the selected candidate's CPCV out-of-sample Sharpe is no better than the average candidate's; with a real edge the right candidate is chosen in every split.

## 8. What this does not do
It does not turn a backtest into evidence of alpha: every guarantee is about a stated null under stated assumptions on the data supplied. The experiment series come from the train and validation segments only;
the protected segments are read through evaluation plans. Power is modest against small effects (for a mean of 0.05 on a ±1 series, 50% of runs stopped within 800 observations, median stopping time 308, against 75% power for a fixed-n t-test at 800; for a mean of 0.1: 99%, median 170.5, against 100%). The simulations are synthetic and say nothing about any market.

## 9. Not yet done (tracked in IMPLEMENTATION_TRACKER.md)
Online e-BH (Fischer–Xu–Ramdas); an e-process for a Sharpe-ratio null with dependence-robust variance; sequential tests on real out-of-sample
ledgers (none exist yet in this repository).
