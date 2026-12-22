# Sequential (anytime-valid) statistical evidence

Code: `src/validation/sequential.py` (methods), `sequential_sim.py` (Monte Carlo evidence about the methods), `evidence_engine.py` (integration with the fixed-sample procedures and the prospective ledger).
API: `src/webapp/sequential_api.py` (`/api/evidence/sequential/*`). UI: the *Sequential evidence* card on the **Research Evidence** page (`static/evidence_sequential.js`).
Tests: `tests/test_sequential_evidence.py`, `tests/test_sequential_evidence_api.py`, `tests/test_webapp_sequential_evidence_browser.py`, `tests/test_verify_sequential_*.py`, `tests/test_sequential_online_e_bh.py`, `tests/test_sequential_section6_fixes.py`, `tests/test_sequential_simulation_docs.py`. Reproducible simulations: `python scripts/run_sequential_simulations.py`.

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
probability ≥ 1 − α; intersecting over time keeps validity. The interval is the hull of the accepted grid points widened to the neighbouring grid point (to the bound at the ends), so a mean in the first or last cell or at a bound is covered. **It assumes a constant conditional mean** (i.i.d. or stationary conditional mean): that is what the published guarantee covers. For a mean that changes over time it has **no guarantee** — a mean of 0.3 then 0.7 missed the running average in 291 of 300 runs (found by the independent verification pass; an earlier version of this document wrongly claimed coverage of the average of the conditional means). The e-process of §3 does not need a constant mean: its null is a bound on the conditional mean.
`confidence_sequence_subgaussian`: the mixture supermartingale for σ-sub-Gaussian increments with a N(0, v) mixing law is (1 + vσ²t)^(−1/2) exp(v S_t² / (2(1 + vσ²t))) (identity checked by quadrature), giving
|S_t| ≤ √((σ²t + 1/v)(log(1 + vσ²t) + 2 log(2/α))). Requires sub-Gaussian tails; heavy-tailed returns violate it.

## 5. SPRT (`sprt_gaussian`)
Wald's test of a simple H₀: μ = μ₀ against H₁: μ = μ₁ for i.i.d. N(μ, σ²) with σ declared: stop when the log likelihood ratio leaves (log(β/(1−α)), log((1−β)/α)). The ratio is a test martingale under H₀
(mean 1, tested). It assumes independence and Gaussianity, which returns do not satisfy exactly.

## 6. Multiple testing
* `e_bh` (Wang–Ramdas 2022): reject the k* largest e-values, k* = max{k : e_(k) ≥ m/(αk)}; FDR ≤ α m₀/m under **any** dependence. `e_bonferroni`: e_i ≥ m/α.
* Online: `lord_plus_plus` and `saffron` (p-values; **independence** assumed); `e_lond` (e-values; arbitrary dependence). The spending sequence γ is normalised over a FIXED horizon of 100,000 hypotheses, so the level
  of hypothesis t never changes when later hypotheses arrive (the verification pass found that normalising over the stream length broke online consistency beyond 1000 hypotheses). SAFFRON's initial wealth must
  satisfy w0 ≤ (1 − λ)α (W0 ≤ α in the paper's parameterisation); with the earlier constraint w0 ≤ λα and default λα/2 (HISTORICAL figures from the verification pass that found the defect, not regenerated by the current simulation script and not reproducible from the committed report) the all-null probability of any rejection reached 10.7% (λ = 0.9) and 18.3% (λ = 0.95) at
  α = 0.05; the default is now (1 − λ)α/2. Simulation (`online_fdr`, α = 0.1, 400 hypotheses, 20% non-null, 200 runs): on independent streams LORD++ and SAFFRON had FDR 0.038 (s.e. 0.002) and power 0.67;
  e-LOND on p-values calibrated to e-values was valid but conservative (FDR ≈ 0, power 0.10 independent / 0.13 correlated), as the literature reports. With equicorrelated z-scores (ρ = 0.5), where the independence
  assumption of LORD++ and SAFFRON fails, FDR was 0.031 (s.e. 0.007) for LORD++ and 0.082 (s.e. 0.013) for SAFFRON: below 0.1 in this run, but not guaranteed by the proof.
* **Online e-BH** (`online_e_bh`; Fischer, Xu and Ramdas, arXiv:2407.20683, Section 2, base procedure for arbitrary dependence; definitions read from the paper). With weights γ_i ≥ 0, Σγ_i ≤ 1 fixed in advance,
  R_t = {i ≤ t : E_i ≥ 1/(k*_t α γ_i)}, k*_t = max{k ≤ t : #{j ≤ t : E_j ≥ 1/(k α γ_j)} ≥ k}. k*_t is non-decreasing, so rejections are never retracted, but a hypothesis NOT rejected when it arrived can be rejected
  later: it is an *online procedure with accept-to-reject changes*, not a procedure that must decide at arrival (use e-LOND for that). |R_t| = k*_t. **Guarantee** (Theorem 2.2): E[sup_t FDP_t] ≤ α·π₀ ≤ α under
  arbitrary dependence between valid e-values (π₀ = sum of the null weights), hence FDR ≤ α at every fixed and every data-adaptive stopping time. It rejects at least what e-LOND rejects at every t (Section 2.2), and with
  γ_i = 1/K for i ≤ K it equals batch e-BH (both tested). Not implemented: the paper's boosting variants (independence, PRDS, local dependence) and the p-value version. Cost O(n·k_max). The API reports `rejection_time`
  and the number of late rejections.
* **Dependence screen** (`dependence_diagnostic`, returned as a WARNING by the `lord_pp` / `saffron` API): flags repeated p-values, serial correlation of the normal scores, a non-uniform null region (p > 1/2) and, when aligned
  `other_streams` are given, cross-series rank correlation. It is a screen for those patterns, not a test of independence; its measured false-alarm rate and power are in the generated block below.
* Input validation: every level (`alpha`, `alpha_levels`) must lie strictly in (0, 1); `grid ≥ 2`, `every ≥ 1`; `p_to_e` / `e_to_p` / `merge_e_values` refuse NaN and out-of-range values.
* Calibrators: `p_to_e(p, κ) = κ p^(κ−1)` (integral 1, tested), `e_to_p = min(1, 1/e)`. Merging: arithmetic mean of e-values for one hypothesis is valid under dependence; the product only under independence
  or sequential conditioning (the test shows the product of two perfectly dependent e-values is not an e-value).

## 7. Applications
* **Forecaster comparison** (`compare_forecasters`): D_t = loss_A − loss_B with |D_t| ≤ declared bound; two one-sided e-processes and a confidence sequence for the average difference. An undeclared bound (taken
  from the data) is flagged `anytime_valid: False`.
* **Sharpe ratio** (`sequential_sharpe_bounds`): for a bounded return series with a constant conditional mean and second moment, ρ = E[r]/√E[r²] is bounded by composing confidence sequences for the mean and the
  second moment (α/2 each, union bound; the second moment uses a fixed log-spaced grid so that daily-return scales are resolved), and S = μ/σ = ρ/√(1 − ρ²) is **strictly increasing in ρ**, so the bounds map exactly
  onto bounds on the Sharpe ratio (an upper bound of ρ ≥ 1 gives an unbounded upper edge). Per period, not annualised. An earlier version described the interval as conservative for the Sharpe ratio; the
  independent verification pass showed it bounded ρ, not S (a true Sharpe ratio of 1.2 was missed in 100 of 100 runs). Corrected; the test now checks coverage of S itself.
* **VaR / ES** (`var_e_process`, `es_e_process`, `joint_var_es_e_process`): VaR — betting on the exceedance indicator against q = 1 − level (conditional null; a wrong rate is detected; clustering is detected
  only with `by_previous_breach=True`, whose power is limited when breaches are rare). ES — by the Rockafellar–Uryasev identity E[(L − VaR)^+] = q (ES − VaR) (checked by quadrature), Z_t = (L_t − VaR_t)^+ /
  (q (ES_t − VaR_t)) has conditional mean 1 under correct forecasts and ≤ 1 whenever the VaR forecast is **not below the true quantile and the forecast gap ES − VaR is not below the true gap** (the null of Wang, Wang
  and Ziegel; the independent verification pass confirmed the statistic equals theirs). It is not a test of ES alone: a correct ES with a conservative VaR can give E[Z] > 1. Capital ∏(1 + λ_t(Z_t − 1)) with λ_t from
  the past; the joint process averages the two. Simulated (n = 750, level 97.5%, 300 runs): type I for a correct forecast 1.7% (VaR), 3.0% (ES), 2.3% (joint); with volatility understated by 20% they rejected 97.3%, 96.3% and 97.7%; by 35% all 100%. 
* **Alpha deterioration** (`e_detector`): R_t = (R_{t−1} + 1)(1 + λ(m − x_t)) with λ fixed from the smallest shift δ worth detecting; R_t − t is a supermartingale under no change, so the average run length
  is ≥ 1/α. The API's decay mode estimates the reference level from the first days of the series, so the guarantee is approximate there.
* **Prospective ledger** (`ledger_evidence`): the rank IC of each settled prospective decision lies in [−1, 1]. Decisions with overlapping outcome windows break the conditional null, so the series is thinned
  to every h-th decision. Replayed commitments never count.
* **Candidates** (`candidate_evidence`): per-candidate e-values with e-BH next to White's Reality Check, Hansen's SPA, HAC t-tests with BH, the deflated Sharpe ratio of the best, PBO, the **CPCV distribution of
  the selection rule** (`cpcv_selection`: choose the in-sample best on purged/embargoed training groups, record its out-of-sample Sharpe over all C(N, k) splits and the C(N−1, k−1) assembled paths) and a **block
  sign-flip permutation test of the best candidate** (`permutation_max_t`, a randomisation test, exact under the symmetry null; the same flips are applied to every candidate) — each with its own assumptions
  (`FIXED_SAMPLE_ASSUMPTIONS`). Measured level of the permutation test (HISTORICAL figures from the verification pass, not regenerated by `scripts/run_sequential_simulations.py` and not reproducible from the committed report; 3000 runs each, α = 0.05, 5 candidates, n = 300): i.i.d. normal 4.7–5.3%, Student-t(6) 4.9%, t(3) 5.2%, GARCH(0.1, 0.85) with blocks of
  10 4.5%. On pure noise the selected candidate's CPCV out-of-sample Sharpe is no better than the average candidate's; with a real edge the right candidate is chosen in every split.

## 7b. Simulation study (generated)
<!-- SIM-GENERATED-START -->
Generated by `python scripts/run_sequential_simulations.py --write-docs` from `reports/sequential_simulations.json` (seed 2026; synthetic data; Wilson 95% intervals; pinned by `tests/test_sequential_simulation_docs.py`).



**Confidence-sequence coverage** (alpha 0.1, n 200, 300 runs each; share of runs that EVER missed the truth, must be at most alpha): betting bernoulli 0.2 4.0% (2.3 to 6.9%); betting beta 2 5 1.3% (0.5 to 3.4%); betting bernoulli 0.03 2.0% (0.9 to 4.3%); normal mixture normal 3.0% (1.6 to 5.6%); normal mixture uniform 0.0% (0.0 to 1.3%).

**Confidence sequence outside its assumption** (alpha 0.1, 300 runs; Bernoulli(0.3) for 150 observations then Bernoulli(0.7) for 150; target = running average of the conditional means): the running average was missed at some look in 96.0% (93.1 to 97.7%) of runs.

**Sharpe interval coverage** (true per-period Sharpe 0.100, n 300, 120 runs): ever missed 0.0% (0.0 to 3.1%); median final width 0.52.

**Forecast comparison** (alpha 0.05, n 400, 300 runs): equal forecasters: e-process A better 0.3% (0.1 to 1.9%), B better 0.0% (0.0 to 1.3%), t-test once 2.7% (1.4 to 5.2%), t-test peeking 36.7% (31.4 to 42.3%); a better by 0.05: e-process A better 100.0% (98.7 to 100.0%), B better 0.0% (0.0 to 1.3%), t-test once 100.0% (98.7 to 100.0%), t-test peeking 100.0% (98.7 to 100.0%); a better by 0.10: e-process A better 100.0% (98.7 to 100.0%), B better 0.0% (0.0 to 1.3%), t-test once 100.0% (98.7 to 100.0%), t-test peeking 100.0% (98.7 to 100.0%).

**Online FDR, common-factor correlation 0.9** (alpha 0.1, 200 runs; FDR [Wilson 95%]): lord_pp 0.029 [0.014, 0.064]; saffron 0.172 [0.124, 0.228]; e_lond 0.000 [0.000, 0.019]; online_e_bh 0.002 [0.000, 0.019]; dependence screen flagged 62.5% (55.6 to 68.9%).

**Online FDR, 100 signals then 300 copies of one null p-value** (alpha 0.1, 200 runs; FDR [Wilson 95%]): lord_pp 0.026 [0.011, 0.057]; saffron 0.352 [0.287, 0.418]; e_lond 0.000 [0.000, 0.019]; online_e_bh 0.000 [0.000, 0.019]; dependence screen flagged 100.0% (98.1 to 100.0%).

**Online e-BH FDR** (uniform weights, 150 hypotheses, alpha 0.1, 400 runs): independent: fixed time 0.000 [0.000, 0.010], stop at 10th discovery 0.000 [0.000, 0.010], sup over time 0.000 [0.000, 0.010]; equicorrelated 0.5: fixed time 0.001 [0.000, 0.010], stop at 10th discovery 0.000 [0.000, 0.010], sup over time 0.001 [0.000, 0.010]; comonotone: fixed time 0.010 [0.004, 0.025], stop at 10th discovery 0.002 [0.000, 0.014], sup over time 0.010 [0.004, 0.025]; worst-case construction 9.6% (8.4 to 11.0%).

**Online FDR, independent z-scores** (alpha 0.1, 200 runs): lord_pp FDR 0.038 [0.020, 0.077], power 0.66; saffron FDR 0.038 [0.020, 0.077], power 0.67; e_lond FDR 0.000 [0.000, 0.019], power 0.10; online_e_bh FDR 0.001 [0.000, 0.019], power 0.16.
<!-- SIM-GENERATED-END -->

## 8. What this does not do
It does not turn a backtest into evidence of alpha: every guarantee is about a stated null under stated assumptions on the data supplied. The experiment series come from the train and validation segments only;
the protected segments are read through evaluation plans. Power is modest against small effects (for a mean of 0.05 on a ±1 series, 50% of runs stopped within 800 observations, median stopping time 308, against 75% power for a fixed-n t-test at 800; for a mean of 0.1: 99%, median 170.5, against 100%). The simulations are synthetic and say nothing about any market.

## 9. Not yet done (tracked in IMPLEMENTATION_TRACKER.md)
An e-process for a Sharpe-ratio null with dependence-robust variance; sequential tests on real out-of-sample
ledgers (none exist yet in this repository).
