# MASTER_SPEC — Quantitative Finance Platform: Comprehensive Research and Engineering Upgrade

This file persists the full assignment. It is the denominator of every completion count: `scripts/tracker.py` parses the bullet lists under sections 5–23 and keeps
`tracking/requirements.csv` in step with them (one row per bullet, stable IDs `S<section>.<subsection>.<n>`). A requirement may be marked *Verified* only when every applicable
acceptance criterion is met (see `IMPLEMENTATION_TRACKER.md`). Scope is never reduced to raise a percentage: a requirement that cannot be met is marked *Blocked* with the reason.

## 1. Role and mandate
Act as a multidisciplinary team (quantitative researchers and developers, financial mathematicians, econometricians, ML researchers, derivatives specialists, portfolio managers, risk
engineers, architects, data engineers, frontend engineers). Audit, extend, integrate, test and improve the platform into an institutional-grade, evidence-driven quantitative research
system. This is an implementation assignment, not advice or a plan. Prioritise correctness, completeness, scientific rigour, maintainability and usability over speed. Do not simplify
difficult mathematics, replace sophisticated methods with elementary approximations without disclosure, or call something complete because a module or UI component exists.

## 2. Mandatory operating rules
- Inspect the whole repository before implementing; understand architecture, dependencies, APIs, data models, UI, workflows, mathematical libraries and tests.
- Preserve working functionality and backward compatibility; extend existing implementations rather than creating competing modules.
- Identify partially implemented, disconnected, duplicated or mathematically incorrect functionality.
- No placeholders, fake research results, hardcoded metrics, mock production data or non-functional UI controls.
- Do not silently skip requirements; do not remove functionality to simplify; do not weaken tests to pass.
- No future-data leakage, survivorship bias or unrealistic trading assumptions.
- No fabricated references; no replication-success claims without evidence; no alpha claims without empirical validation.
- Distinguish synthetic demonstrations, historical backtests, paper replications and prospective evidence.
- Where data or dependencies are unavailable, build the supported infrastructure, document the limitation and mark the criterion Blocked, not complete. Continue independent tasks.
- Use parallel workstreams where supported without conflicting edits. Do not stop after a plan. Reversible, logically grouped commits. Never overwrite user changes, expose credentials
  or perform destructive operations without authorisation.

## 3. Persistent implementation and completeness system
Maintain: CLAUDE.md, MASTER_SPEC.md, AUDIT_REPORT.md, IMPLEMENTATION_TRACKER.md, RESEARCH_REGISTRY.md, VERIFICATION_REPORT.md, ARCHITECTURE.md, KNOWN_LIMITATIONS.md, CHANGELOG.md.
Decompose every requirement into uniquely identified tasks recording: requirement ID, description, mathematical formulation, existing status, source files, dependencies, required data,
references, approach, backend / API / UI / unit-test / integration-test / numerical-validation / empirical-validation / documentation status, acceptance criteria, evidence, limitations.
Statuses: Not started; Existing — unverified; Existing — verified; In progress; Implemented — unverified; Verified; Blocked; Failed verification.
Maintain a requirements traceability matrix (requirement → files, tests, docs, verification). Resume from the tracker and repository state after any interruption.

## 4. Phase 0 — Comprehensive repository audit
Audit: module inventory; public interfaces and dependency graph; mathematical models; research methodologies; data ingestion and storage; instrument support; feature engineering; ML;
econometrics; portfolio optimisation; derivatives pricing; stochastic calculus; optimal control; risk; microstructure; execution simulation; fundamentals; backtesting; statistical
inference; model governance; replication; frontend; API endpoints; tests; performance bottlenecks; security and data integrity.
Classify each requested capability: fully implemented and verified / implemented but unverified / partially implemented / implemented but disconnected / duplicated / mathematically
questionable / missing. Run the existing test suite and record a baseline before substantial changes. Inspect textbooks and papers in the repository. Produce a dependency-aware sequence.

## 5. Unified quantitative research architecture
### 5.1 Data intelligence layer
- Point-in-time data snapshots.
- Bitemporal data storage where appropriate.
- Observation timestamps and availability timestamps.
- Immutable dataset versions.
- Data provenance and lineage.
- Corporate action adjustments.
- Historical universe membership.
- Delisting treatment.
- Exchange calendars and trading sessions.
- Currency and unit normalisation.
- Data quality scoring.
- Feature stores.
- Reproducible dataset manifests.
- Cross-market and multi-asset data alignment.
### 5.2 Standardised research contracts (consolidate existing interfaces; no duplicate abstractions)
- DataSnapshot.
- FeatureSet.
- MarketState.
- AlphaForecast.
- DistributionForecast.
- RiskForecast.
- ResearchEvidence.
- PortfolioDecision.
- ExecutionPlan.
- RealisedOutcome.
- ModelArtifact.
- ExperimentManifest.
- Every forecast carries horizon, timestamp, uncertainty, model version, data provenance and assumptions.
### 5.3 Research pipeline
- Data → Features → Market State → Forecasts → Statistical Evidence → Alpha Combination → Portfolio Construction → Risk → Execution → Realised Outcomes → Attribution → Monitoring → Retraining.
- Support both batch research and incremental prospective evaluation.

## 6. Sequential statistical evidence engine
- E-values.
- E-processes.
- Test martingales and supermartingales.
- Anytime-valid hypothesis testing.
- Confidence sequences.
- Sequential probability ratio tests.
- Mixture betting strategies.
- Sequential mean and risk-adjusted return inference.
- Sequential Sharpe ratio inference where theoretically justified.
- Online false discovery rate control.
- LORD and SAFFRON where applicable.
- E-value-based multiple testing.
- Sequential forecast comparison.
- Sequential VaR and Expected Shortfall backtesting.
- Alpha deterioration monitoring.
- Optional stopping robustness.
- Prospective model evidence accumulation.
- Integration with White's Reality Check, Hansen's SPA, PBO, Deflated Sharpe, CPCV, permutation tests, block bootstrap, multiple-testing procedures and prospective forecast ledgers.
- Document dependence, boundedness, moment and conditional-null assumptions of each method; never apply independent-observation formulas indiscriminately to dependent series.
- Simulations of Type I error control, power, optional stopping and sensitivity to assumption violations.

## 7. Dynamic residual network statistical arbitrage
- Rolling factor residualisation.
- Cross-sectional and time-series factor models.
- Dynamic residual correlation networks.
- Partial correlation networks.
- Graphical lasso.
- Dynamic graphical models.
- Lead-lag networks.
- Residual cointegration networks.
- Graph-based mean reversion.
- Graph centrality factors.
- Graph convolutional networks.
- Graph attention networks.
- Temporal graph neural networks.
- Dynamic graph embeddings.
- Supply-chain networks.
- Fundamental similarity networks.
- Sector and industry networks.
- Network contagion factors.
- Network-based relative value signals.
- Graph topology stability analysis.
- Network alpha orthogonalisation.
- Graph construction uses only information available at the prediction timestamp.
- Compare against linear factor models, PCA-residual strategies, conventional stat arb and non-graph ML benchmarks.
- Evaluate incremental alpha, turnover, capacity, factor neutrality and cost-adjusted performance.

## 8. Advanced covariance and dependence estimation
- Linear covariance shrinkage.
- Ledoit-Wolf nonlinear shrinkage.
- Analytical nonlinear shrinkage.
- Random matrix theory denoising.
- Eigenvalue cleaning.
- Eigenvector regularisation.
- Eigenvector overlap analysis.
- Factor-informed covariance estimation.
- POET.
- Dynamic conditional correlation GARCH.
- Realised covariance.
- Realised kernels.
- Heavy-tailed covariance estimators.
- Tyler's M-estimator.
- Robust scatter estimation.
- Sparse precision matrices.
- Dynamic factor covariance.
- Bayesian covariance estimation.
- Riemannian covariance methods.
- SPD manifold interpolation.
- Covariance regime mixtures.
- Tail dependence and dynamic copulas.
- Validate positive semidefiniteness, conditioning and estimator stability.
- Compare by estimation loss, out-of-sample portfolio volatility, turnover, diversification, risk-forecast calibration, minimum-variance performance, tail risk and sensitivity to estimation error.

## 9. Bayesian changepoints and regime modelling
- Bayesian online changepoint detection.
- Multivariate changepoint detection.
- Student-t predictive models.
- Hazard function estimation.
- Hidden semi-Markov models.
- Sticky HMMs.
- Time-varying transition probabilities.
- Switching state-space models.
- Hierarchical Bayesian regimes.
- Particle filtering.
- Sequential Monte Carlo.
- Regime uncertainty estimation.
- Regime duration modelling.
- Structural break detection.
- Adaptive model weighting.
- Regime-conditioned covariance.
- Regime-conditioned alpha.
- Regime-dependent risk budgets.
- Strictly distinguish real-time filtered probabilities from retrospectively smoothed probabilities.
- Integrate changepoint evidence into retraining, allocation, execution aggressiveness and risk controls.

## 10. Distributional alpha forecasting
- Quantile regression.
- Quantile gradient boosting.
- Distributional boosting.
- Mixture density networks.
- Probabilistic neural networks.
- Bayesian predictive distributions.
- Joint return-volatility forecasts.
- Multivariate distribution forecasting.
- Conditional density estimation.
- Adaptive conformal prediction.
- Time-series-aware conformal methods.
- Forecast interval calibration.
- Distributional ensembles.
- Aleatoric and epistemic uncertainty.
- Tail-aware prediction.
- Distributional portfolio optimisation.
- Evaluate with CRPS, pinball loss, log score, energy score, PIT, interval coverage, conditional coverage, calibration, sharpness, economic utility and net portfolio performance.
- Feed distributions and uncertainty into the portfolio decision engine rather than point estimates.

## 11. Hawkes processes and market microstructure
- Univariate Hawkes processes.
- Multivariate Hawkes processes.
- Marked Hawkes processes.
- State-dependent Hawkes processes.
- Exponential and power-law kernels.
- Common-factor-adjusted Hawkes models.
- Cox process benchmarks.
- Self-excitation and cross-excitation.
- Branching ratio estimation.
- Stability diagnostics.
- Event simulation.
- Maximum likelihood estimation.
- Regularised estimation.
- Goodness-of-fit testing.
- Time-rescaling diagnostics.
- Order arrival forecasting.
- Order cancellation modelling.
- Trade intensity forecasting.
- Liquidity shock forecasting.
- Cross-asset excitation.
- Order-book event networks.
- Market-making applications.
- Execution timing.
- Investigate spurious cross-excitation caused by common information shocks.
- Integrate with order-flow imbalance, VPIN, Kyle's lambda, spread estimation, market impact and limit-order-book models.
- Use event-level data where available; never pretend daily OHLCV can calibrate event-level models.

## 12. Liquidity contagion and systemic risk
- Overlapping portfolio networks.
- Fire-sale externalities.
- Endogenous market impact.
- Funding liquidity risk.
- Market liquidity risk.
- Margin spirals.
- Forced liquidation.
- Collateral constraints.
- Cash-flow stress.
- Cross-asset contagion.
- Network stress propagation.
- CoVaR.
- Marginal Expected Shortfall.
- SRISK where required inputs are available.
- Reverse stress testing.
- Liquidity-adjusted VaR and ES.
- Endogenous correlation under stress.
- Multi-agent liquidation simulation.
- Counterparty exposure propagation.
- Portfolio liquidation horizon estimation.
- Integrate existing margin, liquidation, cash-flow, stress and execution components; distinguish calibrated empirical models from hypothetical scenarios.

## 13. Alpha Lab expansion
- Cross-sectional and time-series IC.
- Rank IC.
- IC information ratio.
- Conditional IC.
- IC decay curves.
- Alpha half-life.
- Factor orthogonalisation.
- Factor neutralisation.
- Marginal alpha contribution.
- Alpha redundancy detection.
- Nonlinear factor interactions.
- Factor timing.
- Factor crowding.
- Signal breadth.
- Effective independent bets.
- Alpha capacity.
- Break-even transaction costs.
- Alpha turnover.
- Alpha combination.
- Bayesian alpha weighting.
- Regime-conditioned alpha weighting.
- Signal deterioration monitoring.
- Multiple-testing-adjusted alpha discovery.
- Prospective alpha validation.
- Alpha promotion and retirement criteria.
- Comparative research dashboards integrated with portfolio construction and statistical evidence.

## 14. Machine Learning Lab expansion
- Feature ablation.
- Model ablation.
- Complexity frontiers.
- Linear versus nonlinear benchmark comparisons.
- Cross-market transfer learning.
- Temporal transfer learning.
- Domain adaptation.
- Distribution shift detection.
- Regime-conditioned evaluation.
- Economic loss functions.
- Utility-aware training.
- Uncertainty calibration.
- Model disagreement analysis.
- Ensemble diversity.
- Feature stability.
- Feature importance stability.
- Adversarial robustness.
- Sensitivity analysis.
- Hyperparameter optimisation.
- Nested temporal validation.
- Reproducible experiment tracking.
- Champion-challenger models.
- Online learning.
- Model decay detection.
- Continual learning.
- Prospective model evaluation.
- Prevent leakage via scaling, tuning, feature selection, graph construction and overlapping labels; require meaningful, task-appropriate benchmarks before any formal research experiment, model promotion or downstream strategy eligibility involving a complex neural architecture. Exploratory execution without a benchmark is permitted only in an explicitly requested research mode whose outputs are labelled unvalidated and which must not be represented as validated, produce formal evidence of superiority, be promotion eligible, enter a formal strategy-selection pipeline, bypass a mandatory benchmark, contaminate a protected holdout or launder downstream eligibility; low-level mathematical library execution requires no financial benchmark certificate. (Amended 2026-12-23 by owner authorisation: see docs/spec_amendments.md.)

## 15. Fundamentals Lab expansion
### 15.1 Financial data infrastructure
- International filing ingestion.
- Annual, quarterly and interim reports.
- XBRL and iXBRL.
- PDF table extraction.
- Manual filing ingestion.
- Historical restatements.
- Filing publication timestamps.
- Fiscal period alignment.
- Accounting standard differences.
- Currency conversion.
- Segment reporting.
- Corporate action reconciliation.
- Source-level financial statement provenance.
- Confidence scores for extracted values.
- Validation against accounting identities.
- Support US, Singapore, Japan, South Korea and China where reliable sources and permissions allow.
### 15.2 Fundamental quantitative research
- Accounting anomaly detection.
- Earnings manipulation indicators.
- Accrual quality.
- Earnings quality.
- Fundamental nowcasting.
- Fundamental momentum.
- Earnings revisions.
- Revenue and margin surprises.
- Cash-flow surprises.
- Financing surprises.
- Profitability factors.
- Investment factors.
- Quality factors.
- Fundamental growth factors.
- Economic profit.
- ROIC versus WACC.
- Peer-relative valuation.
- Reverse DCF.
- Sum-of-the-parts valuation.
- Segment-level valuation.
- Filing event studies.
- Annual report textual change detection.
- Management discussion analysis.
- Fundamental knowledge graphs.
- Supplier and customer relationships.
- Fundamental alpha orthogonalisation.
- Fundamental factor decay and capacity.
- Integrate fundamental signals into Alpha Lab, ML, portfolio construction and prospective evaluation.

## 16. Options and Volatility Lab expansion
- Arbitrage-constrained SVI.
- SSVI.
- eSSVI.
- Calendar and butterfly arbitrage diagnostics.
- Local volatility.
- Stochastic volatility.
- Rough Bergomi.
- Rough Heston.
- Forward variance curves.
- Volatility-of-volatility.
- Risk-neutral density extraction.
- Model-free implied variance.
- Volatility risk premium.
- Variance and volatility swaps.
- Skew strategies.
- Term-structure strategies.
- Dispersion strategies.
- Cross-asset volatility relationships.
- Delta-gamma-vega hedging.
- Transaction-cost-aware hedging.
- Deep hedging.
- Reinforcement learning hedging.
- Model calibration stability.
- Pricing model disagreement.
- Joint spot-volatility-rates scenarios.
- Martingale optimal transport pricing bounds.
- P&L attribution: delta, gamma, vega, theta, rho, vanna, volga, carry, transaction costs, unexplained residual.
- Validate pricing against analytical solutions, benchmarks, no-arbitrage conditions, limiting cases and convergence.

## 17. Advanced mathematical research library (standalone demonstrations and integrations)
### 17.1 Stochastic calculus
- Girsanov theorem applications.
- Feynman-Kac representations.
- Malliavin calculus.
- Stochastic differential equations.
- Neural SDEs.
- Stochastic filtering.
- Lévy processes.
- Jump diffusions.
### 17.2 Rough paths and path-dependent learning
- Path signatures.
- Log-signatures.
- Lead-lag transforms.
- Signature kernels.
- Neural controlled differential equations.
- Irregular time-series modelling.
- Rough volatility.
### 17.3 Optimal transport
- Wasserstein distances.
- Sinkhorn algorithms.
- Entropic regularisation.
- Wasserstein barycentres.
- Distributionally robust optimisation.
- Multi-marginal optimal transport.
- Martingale optimal transport.
- Scenario generation.
- Distribution shift analysis.
### 17.4 Information theory
- Mutual information.
- Conditional mutual information.
- Transfer entropy.
- Directed information.
- Information-theoretic feature selection.
- Nonlinear dependence analysis.
### 17.5 Functional analysis and dynamical systems
- Reproducing kernel Hilbert spaces.
- Operator learning.
- Koopman operators.
- Dynamic mode decomposition.
- Nonlinear market dynamics.
- Topological data analysis.
- Persistent homology.
### 17.6 Bayesian statistics
- Bayesian model averaging.
- Hierarchical Bayesian models.
- Particle filters.
- Sequential Monte Carlo.
- Variational inference.
- Posterior predictive checking.
### 17.7 Optimisation and control
- Stochastic programming.
- Chance constraints.
- Differentiable optimisation.
- Adjoint differentiation.
- Multilevel Monte Carlo.
- Mean-field games.
- Mean-field control.
- Strategic execution.
- Hamilton-Jacobi-Bellman methods.
- Pontryagin methods.
- Riemannian optimisation.
- SPD manifold methods.
### 17.8 Extreme value and survival analysis
- Multivariate extreme value theory.
- Conditional extremes.
- Tail dependence.
- Peaks over threshold.
- Hazard models.
- Competing risks.
- Financial event survival models.
### 17.9 Causal inference
- Double/debiased machine learning.
- Orthogonal scores.
- Cross-fitting.
- Causal forests.
- Confounder-adjusted estimation.
- Sensitivity to unobserved confounding.
- Appropriate financial causal identification strategies.
- Do not confuse predictive relationships with causal identification.

## 18. Portfolio construction and investment decision engine
- Mean-variance optimisation.
- Black-Litterman.
- Bayesian allocation.
- Hierarchical Risk Parity.
- Nested Clustered Optimisation.
- Risk parity.
- Robust optimisation.
- Distributionally robust allocation.
- CVaR optimisation.
- Drawdown-aware allocation.
- Uncertainty-aware portfolio construction.
- Distributional portfolio optimisation.
- Regime-conditioned allocation.
- Multi-period portfolio optimisation.
- Transaction-cost-aware allocation.
- Turnover constraints.
- Liquidity constraints.
- Borrow constraints.
- Leverage constraints.
- Factor exposure constraints.
- Capacity-aware allocation.
- Dynamic risk budgets.
- Model uncertainty.
- Alpha combination.
- Marginal contribution to risk.
- Marginal contribution to return.
- Portfolio sensitivity analysis.
- Support equities, FX, futures, options, crypto, rates and swaps where data and models exist.
- Validate feasibility, constraint satisfaction, solver status, numerical stability and out-of-sample economic performance.

## 19. Execution and backtesting realism
- Event-driven backtesting.
- Order lifecycle simulation.
- Partial fills.
- Bid-ask spreads.
- Market impact.
- Temporary and permanent impact.
- Slippage.
- Latency assumptions.
- Queue position modelling.
- Participation constraints.
- Volume limits.
- Borrow availability.
- Short-selling costs.
- Financing costs.
- Margin.
- Liquidation.
- Funding rates.
- Futures rolling.
- Options expiry and exercise.
- Settlement.
- Corporate actions.
- Exchange-specific trading rules.
- Multi-currency accounting.
- Execution quality attribution.
- Do not assume every signal executes at the close used to generate it; identify which execution assumptions are simulated rather than calibrated.

## 20. Quantitative Research Observatory
- Per-paper record: bibliographic information, DOI or verified source, hypothesis, mathematical formulation, assumptions, dataset requirements, original sample period, original benchmark,
  original reported results, replication methodology, replication results, reproducibility status, deviations, statistical evidence, transaction-cost assumptions, economic significance,
  limitations, implementation files, tests, integration opportunities.
- Prioritise: dynamic residual network stat arb; common-factor-adjusted Hawkes; sequential inference; e-backtesting of ES; eigenvector-regularised covariance; BOCPD; distributional alpha
  forecasting; RL for delta-vega hedging; liquidity-driven forced selling; rough volatility; robust portfolio construction; financial ML replication.
- Foundational authors: Ramdas et al.; Adams and MacKay; Ledoit and Wolf; Fan et al.; Avellaneda and Lee; Bacry et al.; Gatheral et al.; Buehler et al.; Greenwood et al.; Gibbs and
  Candès; Gneiting and Raftery; Chernozhukov et al. Verify exact bibliographic details against originals; never fabricate. Use repository textbooks. Distinguish established from preliminary.

## 21. Engineering and architecture improvements
- Evaluate existing dependencies before adding (NumPy, SciPy, Polars, Arrow, DuckDB, Parquet, Numba, JAX, PyTorch, CVXPY, Clarabel, OSQP, CVXPYLayers, PyMC, NumPyro, MLflow, Pandera, Pydantic, Hypothesis, Ray, Dask, OpenTelemetry, Import Linter, Plotly, ECharts); do not install indiscriminately.
- Module boundaries and dependency direction.
- Shared abstractions.
- Type safety.
- Numerical precision.
- Error handling.
- Logging.
- Profiling.
- Caching.
- Memory efficiency.
- Parallel processing.
- Reproducibility.
- Configuration management.
- Data versioning.
- API consistency.
- Background research jobs.
- Progress reporting.
- Cancellation and recovery.
- Test automation.
- Continuous integration.
- Security.
- Documentation.
- Benchmark expensive methods before and after optimisation.

## 22. Frontend and user experience (integrate into existing workspaces; no disconnected demo pages)
- Alpha Lab.
- Machine Learning Lab.
- Fundamentals Lab.
- Options and Volatility Lab.
- Portfolio Construction Lab.
- Covariance Research Lab.
- Regime Research Lab.
- Market Microstructure Lab.
- Systemic Risk Lab.
- Statistical Evidence Lab.
- Mathematical Research Lab.
- Research Observatory.
- Interactive time-series charts, scatter plots, correlation matrices, heatmaps, network graphs, volatility surfaces, distribution plots, confidence bands, evidence accumulation charts,
  exposure charts, factor attribution, waterfall charts, football-field valuations, trade markers, stacked and mirrored charts, scenario comparisons, model comparison tables, experiment
  controls, data quality diagnostics, parameter sensitivity controls, exportable results.
- All metrics from real backend computations or labelled synthetic demonstrations; every control performs its function; loading, empty, error, unavailable-data and partial-result states;
  mathematical explanations, assumptions, parameter descriptions and references; reuse existing charting libraries.

## 23. Mathematical and empirical verification
- Every model has applicable tests: analytical benchmarks, known solutions, limiting cases, parameter recovery, synthetic recovery, convergence, stability, boundary conditions, invalid
  inputs, extreme values, reproducibility, dimensional consistency, statistical calibration, constraint satisfaction, computational performance.
- Where applicable: property-based tests, finite-difference derivative checks, Monte Carlo confidence intervals, simulation-based calibration, gradient verification, solver feasibility
  checks, PSD checks, no-arbitrage checks, conservation and accounting identities, leakage detection, timestamp integrity checks.
- Every empirical strategy: walk-forward, purged CV, embargo, out-of-sample, nested selection, multiple-testing adjustment, costs, liquidity constraints, benchmarks, robustness, prospective
  evaluation. Never optimise on the final test set; a high historical Sharpe ratio is not evidence of alpha.

## 24. Implementation execution order (dependency-aware; no phase omitted)
P0 audit and baseline · P1 shared architecture, contracts, infrastructure · P2 sequential evidence engine · P3 dynamic residual network alpha · P4 covariance and dependence · P5 Bayesian
changepoints and regimes · P6 distributional forecasting · P7 Alpha Lab and ML Lab integration · P8 Fundamentals Lab · P9 portfolio construction and uncertainty-aware allocation · P10 Hawkes
and microstructure · P11 liquidity contagion and systemic risk · P12 options, volatility, hedging · P13 advanced mathematical library · P14 execution realism · P15 Research Observatory ·
P16 frontend integration · P17 performance and engineering · P18 independent verification and regression · P19 final reconciliation. Each phase: vertical slices (backend, API, tests,
documentation, UI).

## 25. Independent review and completion gate
After implementation, a separate verification pass treats the implementation as untrusted: mathematical, numerical and statistical validity; data integrity; look-ahead and survivorship
bias; overfitting; cost realism; API consistency; frontend integration; architecture; performance; security; regression risk; documentation accuracy. Compare MASTER_SPEC against the tracker;
identify missing, partial, unreachable, disconnected, non-functional, untested-assumption, incomplete-integration, duplicate, falsely-claimed and regressing items; fix and re-verify. Do not
declare completion while unimplemented or unverified requirements remain unless documented as Blocked with reasons.

## 26. Final deliverables
Working source; updated interfaces; automated tests; mathematical documentation; research references; reproducible experiments; architecture documentation; traceability matrix; performance
benchmarks; regression results; data and dependency requirements; change log; known limitations; independent verification report; explicit list of outstanding or blocked requirements. The
final report gives actual counts of verified, unverified, failed, blocked and outstanding requirements, the commands executed, test results, files changed and evidence. No subjective
percentages without a traceable denominator.

## 27. Execution instruction
Begin with the audit; persist this specification; create the tracker; establish the baseline; implement. Do not answer with recommendations or roadmaps alone. Continue until all feasible
requirements are implemented and verified or an actual environment, permission, data, context or resource limit prevents it. Before ending any session, persist the exact state, unresolved
tasks, test results and next executable action so a later session can resume without losing scope.
