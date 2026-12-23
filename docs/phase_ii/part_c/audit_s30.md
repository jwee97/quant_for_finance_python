# Phase II audit, Section 30: Additional Mathematical Models (part C)

Scope: read-only audit of `src/mathlib`, `src/derivatives`, `src/swaps`, `src/instruments`, `src/control`, `src/probability`, `src/numerics`, `src/rl`, `src/models`, `src/assets/short_rate.py` and their API/UI wiring, at the tip of
`claude/multi-asset-quant-platform-uwqect` (b633024). Classified from the code (grep for imports and call sites, function lists, test files that import the module), not from docstrings or tracker status.
Requirement rows are in `requirements_c.csv` (IDs `P30.<sub>.<nn>`). "Covered" rows are pointers to original IDs and are NOT in the Phase II denominator.

## 1. Method

* Function and class inventories of each package (AST-level `def`/`class` listing).
* Wiring check: `grep` for importers of each package inside `src/webapp` and `src/books`. Result: `src/control` is imported only by `src/rl` (MDP) and referenced by `src/books/catalog.py`; no webapp route or JS uses it
  (IMPLEMENTED_DISCONNECTED). `src/assets/short_rate.py` has no importer in `src/webapp` (`rates_api.py` imports `assets.rates` only).
* Test mapping: test files that import the module (`grep -l`); 0 test files = no coverage claimed.
* Overlap check against every row of `tracking/requirements.csv` for Sections 10, 11, 12, 16, 17, 18, 19, 22.

## 2. Inventory by capability

| Capability | What exists (file: symbols) | Wiring | Tests | Classification |
|---|---|---|---|---|
| Stochastic processes | `probability/sde.py`: euler_maruyama, milstein, strong_error, weak_error, simulate_cir (exact), simulate_heston (QE), fit_gbm, fit_cir; `probability/ou.py`: simulate_ou, fit_ou, hitting_time(_moments), optimal_thresholds; `probability/montecarlo.py`: GBM, correlated GBM, Merton jump, GARCH; `derivatives/levy.py`: BS, Merton, Kou, Heston char. functions and samplers; `derivatives/roughvol.py` | libraries; Levy/rough via options lab and models API | test_sde, test_ou, test_levy, test_options_roughvol | IMPLEMENTED_UNVERIFIED (S17.1.04/07/08 are Existing - unverified); no common Ito-process interface (P30.1.01 PARTIAL) |
| BSDE, SLV | none | none | none | MISSING (P30.1.02, P30.1.03) |
| Stochastic control | `control/merton.py` (closed forms, transaction-cost DP `CostDP`, Davis-Norman), `control/hjb.py` (MertonHJB, american_put_hjb), `control/pontryagin.py` (PMP BVP, LQR/Riccati, Almgren-Chriss, Ramsey), `control/mdp.py` (value/policy iteration, POMDP, risk-sensitive), `control/schrodinger.py` (bridges, linearly-solvable MDP) | referenced by `books/catalog.py` and `rl/` only; no API/UI | test_control_continuous (257 lines), test_control_mdp | IMPLEMENTED_DISCONNECTED (P30.2.01); HJB/Pontryagin verification covered by S17.7.09/10 |
| Predictable-return / regime-switching control | none (Merton with constant opportunity set only) | none | none | MISSING (P30.2.02, P30.2.03) |
| Optimal stopping | American: `derivatives/pricing.py` binomial_price, american_lsmc; `derivatives/pde.py` + `numerics/linsolve.py` (PSOR, Brennan-Schwartz); `control/hjb.american_put_hjb`; `derivatives/pide.american`; `exotics.perpetual_american`; OU thresholds | pricing via options lab/models API | test_pde, test_pide, test_exotics, test_derivatives, test_control_continuous | PARTIAL (no unified harness, no dual bound; P30.3.01-03) |
| Mean-field games / control | `systemic/firesale.mean_field_price` is a homogeneous closed form, not an MFG solver | systemic API | test_systemic_firesale | MISSING; tracked as S17.7.06/07 (Not started): pointers P30.4.01-02 |
| Strategic execution | single-agent Almgren-Chriss: `algo/optimize.py`, `control/pontryagin.almgren_chriss_*`, `algo/impact.py`, `execution_sim/` | execution API | test_control_continuous | MISSING for multi-agent; tracked as S17.7.08: pointer P30.4.03 |
| Differential games | none | none | none | MISSING (P30.5.01-02: new scope, not in S17) |
| Interest-rate models | `assets/short_rate.py` (Vasicek, CIR closed form, MC bond, curve and history fits); `swaps/curves.py` (DiscountCurve, bootstrap, Nelson-Siegel); `assets/rates.py` (Nelson-Siegel/Diebold-Li) | short_rate NOT routed | test_short_rate, test_swaps | IMPLEMENTED_DISCONNECTED (short rates); Hull-White, HJM, LMM, swaptions MISSING (P30.6.02-05); market calibration BLOCKED_DATA (P30.6.06) |
| Credit models | `fundamentals/factors.py` naive distance-to-default; `mathlib/survival.py` hazard/competing-risks (event times); `probability/copulas.py`; references to Merton 1974 | factor only | test_fund_factors_exact, test_mathlib_survival | PARTIAL (P30.7.01 structural, P30.7.04 copula); reduced-form, CDS, first-passage, CVA MISSING (P30.7.02, .03, .05) |
| Exotic derivatives | `derivatives/exotics.py`: digital, barrier (Reiner-Rubinstein 8 types), perpetual American, geometric/Levy Asian, MC engine (arithmetic Asian, barrier with Brownian bridge) | barrier/Asian/digital only inside the model-risk route (`options_lab_api.py` ~837) | test_exotics | PARTIAL (P30.8.02, .05); lookback, multi-asset, autocallable MISSING (P30.8.01, .03, .04) |
| Numerical pricing | `derivatives/pde.py` (theta scheme, Rannacher, 1-D), `pide.py`, `fourier.py` (Carr-Madan, Lewis), `pricing.py` (BSM, Black76, Bachelier, Heston, SABR, binomial, LSMC), `pricing_validation.py` (check registry), `probability/montecarlo.py` (antithetic, control variate, scrambled Sobol), MLMC in `mathlib/calculus.py` | options lab validation route | test_pde, test_pide, test_fourier, test_derivatives, test_verify_options_validation | PARTIAL; 2-D ADI, COS, bridge/PCA QMC MISSING (P30.9.01-03); MLMC ALREADY_VERIFIED (S17.7.05) |
| Rare-event simulation | `probability/montecarlo.py`: importance_sampling, effective_sample_size, cross_entropy_is, portfolio_tail_probability_is; `probability/evt.py` (GPD, Hill); `probability/ruin.py` | libraries only | test_probability, test_verify_distributional_ensemble_tail | PARTIAL (P30.10.01); splitting/subset, heavy-tail conditional MC MISSING (P30.10.02-04) |
| Advanced numerical optimisation | QP active-set (`algo/optimize.py`, `mathlib/optdiff.solve_qp`), Riemannian/SPD, differentiable QP, adjoint; `ops/hpo.py`; scipy optimisers in calibration | portfolio engine solvers have certificates (S18.0.29 Verified) | test_mathlib_optdiff, test_verify_mathlib_wave2_optdiff, test_verify_pfe_qp | PARTIAL; ADMM/proximal, CMA-ES MISSING (P30.11.01-02); certificates PARTIAL (P30.11.03 pointer) |
| Neural PDE/BSDE solvers | `models/pinn.py`, `derivatives/deep_hedging.py`, `rl/deep.py` under the central policy registry | library or exploratory | benchmark-policy tests | INAPPROPRIATE_OR_REDUNDANT as new work (P30.2.05) |

## 3. Overlaps with the original denominator (not duplicated)

| Phase II area | Original IDs (status at the audited tip) | Treatment |
|---|---|---|
| SDEs | S17.1.04 (Existing - unverified) | pointer P30.1.04 |
| Levy, jump diffusions, filtering, rough vol | S17.1.07, S17.1.08, S17.1.06 (Existing - unverified), S17.2.07 (In progress), S16.0.07/08 (Implemented - unverified) | pointer P30.1.05 |
| HJB, Pontryagin | S17.7.09, S17.7.10 (Existing - unverified) | pointer P30.2.04 |
| Mean-field games, mean-field control, strategic execution | S17.7.06, S17.7.07, S17.7.08 (Not started) | pointers P30.4.01-03 with RECOMMENDED acceptance criteria; they stay tracked ONLY under the original IDs |
| Multivariate EVT, peaks over threshold | S17.8.01 (In progress), S17.8.04 (Existing - unverified) | pointer P30.10.05 |
| Hazard, competing risks, event survival | S17.8.05/06 (Verified), S17.8.07 (In progress) | pointer P30.7.06 |
| MLMC | S17.7.05 (Verified) | pointer P30.9.05 |
| Differentiable/adjoint/Riemannian/DRO | S17.7.01,03,04,11,12 (Verified), S17.3.05 (Existing - unverified) | pointer P30.11.04 |
| Rates in the portfolio lab | S18.0.28 (Implemented - unverified) | pointer P30.6.01 (connect short_rate to a route) |
| Pricing validation | S16.0.28 (Implemented - unverified) | pointer P30.9.04 |
| Solver certificates | S18.0.29 (Verified for portfolio solvers) | pointer P30.11.03 |

The remaining original S17 incompletes (S17.1.05 Neural SDEs, S17.3.08 scenario generation, S17.5.02 operator learning, S17.5.05 nonlinear market dynamics, S17.6.01/02 Bayesian model averaging / hierarchical Bayes, S17.8.07, S17.9.x causal rows)
are not Section 30 topics and receive no Phase II row; they stay in the remediation queue (Phase II step 1).

## 4. Counts (from `requirements_c.csv`, Section 30)

Counted rows 38: MISSING 25, PARTIAL 9, IMPLEMENTED_DISCONNECTED 1, IMPLEMENTED_UNVERIFIED 1, BLOCKED_DATA_OR_DEPENDENCY 1, INAPPROPRIATE_OR_REDUNDANT 1. Pointer rows ('Covered by original', outside the denominator): 13,
all in Section 30 (P30.1.04, .1.05, .2.04, .4.01-03, .6.01, .7.06, .9.04, .9.05, .10.05, .11.03, .11.04). Pointer classification: IMPLEMENTED_UNVERIFIED 4, MISSING 3, ALREADY_VERIFIED 3, PARTIAL 2,
IMPLEMENTED_DISCONNECTED 1. Recompute with `python scripts/phase2_tracker.py summary` after `import`.

## 5. Blockers, risks, limitations

* **Data**: no cap/floor or swaption volatility quotes, no CDS spreads, no stored option chain, no event-level order-book data (S11.0.26 Blocked). All Section 30 models are verified on analytical and synthetic cases only; any empirical
  claim (rate-model fit, credit calibration, structured-product pricing) is a separate row and stays Blocked until Section 24 provides a dataset contract. Simulation recovery is not market validation.
* **Layering**: Hull-White needs a discount curve. `swaps` is layer 4 and `derivatives` layer 3, so a model module must accept a plain discount callable (or a typing Protocol), with the `DiscountCurve` adapter placed in `swaps`.
  `assets/short_rate.py` sits in the layer-6 `assets` package, an awkward home for a core model: move or re-export from a layer-3 package before other models import it (design decision D2 in `roadmap_c.md`).
* **Registry staleness guards**: adding methods to `mathlib/registry.py` changes the catalogue; `scripts/observatory_report.py --write-docs` and `scripts/verification_coverage.py --update-baseline` must be re-run after any merge that adds tests.
* **Benchmark policy**: any neural component must enter via `src/benchmarks/policy.py` with the analytical/finite-difference baseline; Section 30 adds none.
* **References**: items marked UNVERIFIED REFERENCE in the CSV (Guyon-Henry-Labordere page range, Isaacs publisher details, Vasicek LHP year, Gregory, Pykhtin-Zhu, Kirk, Duffy, Wystup) were not confirmed against a primary source and must not
  be cited in docs until checked (P30.12.02). Checked against publisher/arXiv records: Cardaliaguet-Lehalle 2018 (doi 10.1007/s11579-017-0206-z), Schied-Zhang 2019 (doi 10.1287/moor.2017.0916). Other bibliographic details were
  written from knowledge of the literature and not individually re-verified: treat as "to be verified at implementation time" unless listed above.
* **Mathematical limitations to state in the dossiers**: Gaussian copula static correlation; LSMC lower bias; discrete-monitoring bias for barriers; Feller condition for CIR; MFG uniqueness needs monotonicity; Merton structural
  models give risk-neutral probabilities under strong assumptions (constant volatility, single debt maturity).
