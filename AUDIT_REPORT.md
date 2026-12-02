# AUDIT_REPORT — Phase 0 (repository audit), state at the end of the first session of this assignment

## Scope and honest depth
723 Python modules (152,132 lines) under `src/` in 45 packages, 510 test files, 36 web-app modules and 54 static scripts. A line-by-line audit of this is not what was done. The audit used:
(1) a symbol index (every `def`/`class` name and module docstring, `ast`) searched with capability-specific patterns; (2) reading the modules named below; (3) the earlier sessions' own completed work (tasks 1–91 of the
session task list: fundamentals import, derivatives, crypto, ML reliability, deep-learning training, ML portfolio allocation, FX). **A capability recorded below as "exists" means a function or module with that
purpose was found; it does not mean it was checked against this specification's acceptance criteria** (analytical benchmarks, parameter recovery, PIT integrity, UI integration). Those rows are
*Existing — unverified* in the tracker (69 rows). 384 rows are *Not started*: for them no implementation was found by the index, but absence was not proved by reading every module.

## Inventory (lines of Python per package)
ml 33,353 (126 files) · fundamentals 22,951 (97) · webapp 13,444 (36) · assets 11,586 (41) · strategies 5,598 (31) · derivatives 4,498 (20) · engine 4,705 (26) · portfolio 4,506 (26) · framework 4,406 (29) ·
models 3,981 (18) · algo 2,529 (16) · equity 2,751 (13) · marketdata 2,789 (15) · forecast 2,717 (17) · data 2,342 (10) · probability 1,983 (10) · research 1,984 (8) · validation 1,671 (9) · econometrics 1,601 (7) ·
stats 1,546 (6) · instruments 1,444 (9) · features 1,366 (9) · backtest 1,329 (8) · swaps 1,209 (10) · rl 1,125 (7) · finml 1,091 (9) · and 20 smaller packages.

## Capability map against the specification (by section; counts are from `tracking/requirements.csv`)
| Section | Found by the audit | Missing (no symbol found) |
|---|---|---|
| 5 architecture/contracts | PIT for ML features and fundamentals (`ml/pit.py`, `fundamentals/pitstore.py`), provenance (`ml/provenance.py`), exchange calendars (`instruments/calendars.py`), ML output contracts (`ml/contracts.py`), experiment registry (`ml/registry.py`), prospective ledger (`ml/prospective.py`) | a single DataSnapshot/FeatureSet/MarketState/AlphaForecast/... contract layer; bitemporal storage; feature store; delisting treatment not checked |
| 6 sequential evidence | `ml/champion.py` (group-sequential alpha spending on a predeclared schedule of looks), White RC / SPA / PBO (`validation/multiple_testing.py`), CPCV (`validation/cpcv.py`), DSR (`stats/inference.py`), BH (`validation/forecast_tests.py`), Kupiec/Christoffersen (`risk/var.py`) | e-values, e-processes, confidence sequences, SPRT, online FDR, e-backtests: **now implemented (this session)** |
| 7 residual networks | PCA residuals (`signals/pca_strategy.py`), graph neural model (`ml/graph.py`, contents unverified), graphical lasso covariance (`riskengine/covariance.py`), pairs/cointegration (`strategies/statarb.py`) | dynamic partial-correlation networks, lead-lag and residual-cointegration networks, GAT/temporal GNN, graph factors |
| 8 covariance | Ledoit–Wolf, PCA denoising, detoning, DCC/GARCH/O-GARCH, graphical lasso, PSD repair, forecast evaluation | nonlinear/analytical shrinkage, eigenvector regularisation/overlap, POET, realised covariance/kernels, Tyler, Riemannian/SPD methods, covariance regime mixtures |
| 9 regimes | HMM with filter/smoother separation, GMM, BOCPD (`models/regimes.py`), MS engine | HSMM, sticky/time-varying HMM, particle filter/SMC, Student-t BOCPD multivariate variants, hazard estimation |
| 10 distributional | CRPS, pinball, PIT, interval scores, adaptive and rolling conformal, quantile report | MDN, distributional boosting, energy score, joint return-volatility, multivariate distributions |
| 11 Hawkes | VPIN, Kyle λ, Amihud, Roll, OFI, Avellaneda–Stoikov (`microstructure/`) | **everything Hawkes**; event-level data not present |
| 12 systemic risk | liquidation horizon (`algo/liquidation.py`), stress scenarios (`risk/stress.py`) | CoVaR, MES, SRISK, fire-sale/margin-spiral models, contagion networks |
| 13 Alpha Lab | IC, decay, half-life, breadth, capacity, crowding (`alphalab/`) | Bayesian alpha weighting, promotion/retirement criteria, redundancy detection, nonlinear interactions |
| 14 ML Lab | drift, champion–challenger, nested validation, HPO, registry, prospective ledger, ablation | transfer/domain adaptation, adversarial robustness, continual learning |
| 15 Fundamentals | XBRL/iXBRL, restatements, manual ingestion, PIT store, global connectors (earlier sessions) | reverse DCF, SOTP, MD&A text change, knowledge graphs, event studies on filings |
| 16 options | SVI/SSVI with arbitrage checks, local vol, Heston, RND, variance-swap strike, deep hedging | eSSVI, rough Bergomi/Heston, MOT bounds, delta-vega RL hedging, full P&L attribution to vanna/volga |
| 17 maths library | Lévy/jump diffusions, Kalman, Sinkhorn (bridge), DRO, BMA, hierarchical Bayes, HJB, Pontryagin, EVT/POT, DML (`dml_plr`, `cross_fit_residuals`) | Girsanov, Malliavin, neural SDE/CDE, signatures, optimal-transport barycentres/MMOT, information theory, Koopman/DMD, TDA, RKHS, VI, MLMC, MFG, stochastic programming, differentiable optimisation, causal forests |
| 18 portfolio | MV, BL, HRP/HERC/NCO, risk parity, CVaR, Bayesian, robust/DRO, ML allocation with stabilisers and FX (earlier session) | multi-period, drawdown-aware, distributional and regime-conditioned allocation, capacity-aware allocation |
| 19 execution | cost/impact models, lifecycle, borrow/short costs (ML realism), multi-currency | event-driven order lifecycle, queue position, options exercise, exchange-specific rules (not audited) |
| 20 observatory, 21 engineering, 22 frontend, 23 verification | Research Sessions, Research Evidence page | the Observatory, Pandera/MLflow/Import Linter-type tooling |

## Findings
* **Duplication risk, not duplication**: `ml/champion.py` already does group-sequential testing on the prospective ledger; the new anytime-valid engine is complementary (no predeclared schedule needed) and reads the same ledger. `bocpd`, `adaptive_conformal`, `dml_plr`, `sinkhorn`, DCC and graphical lasso already exist and must be *extended and verified*, not re-implemented.
* **One documentation error found and fixed**: a citation of the e-detector paper as an Annals of Statistics article (it is in the *New England Journal of Statistics in Data Science*); caught by verifying the references (RESEARCH_REGISTRY.md).
* **Data integrity guard preserved**: the evidence endpoints read only train/validation segments of an experiment; the protected test/forward segments are refused (tested). The NVDA/MU final holdout evaluation of the previous assignment is still blocked pending the owner's decision.
* **Performance**: the betting confidence sequence is O(T × grid) memory; a guard refuses > 4×10⁷ cells and tells the caller how to thin the output. `scripts/run_sequential_simulations.py` runs the full simulation set in ~12 s.
* **Mathematically questionable**: none identified, because nothing outside section 6 was re-derived. Rows in *Existing — unverified* are exactly where that question is open.

## Dependency-aware sequence adopted
P1 contracts (consolidate existing ones) ∥ P2 evidence engine (done first because everything else cites it) → P4 covariance → P5 regimes → P6 distributional → P3 network alpha (needs P4, P5) → P7/P8/P9 (consume P2–P6) →
P10–P12 (independent, data-limited) → P13 → P14 → P15–P16 (UI throughout) → P17 → P18 independent verification → P19 reconciliation.
