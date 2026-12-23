# Phase II Part A: per-programme protocol skeletons (Section 26)

Every skeleton below is a PLAN, to be frozen with a hash (P26.00.01) before any result is computed. No performance threshold is proposed. A simulation recovery study is not empirical validation; the two are separate requirements (`.02` simulation, `.03` historical). Evidence classes: ANALYTICAL, SIMULATED, HISTORICAL, REPLICATED, PROSPECTIVE (P26.00.02). "Data on platform" is taken from the repository and from `docs/phase_ii/part_a/audit_s26.md`.

Common to all ten: truncation-invariance leakage test on the dataset builder (`research/integrity.py::truncation_invariance`), purged/embargoed or CPCV validation where labels overlap (`ops/cv.py`), dependence-aware intervals (HAC or block bootstrap, lag stated), programme multiplicity ledger, reproducibility manifest (P25.02.03), negative results preserved, limitations section, no claim beyond the evidence class.

## Programme 1: Dynamic residual network alpha

* **Data verdict**: BLOCKED (no real data for the stated hypothesis). Requirements: P26.01.01 to P26.01.04.
* **Hypothesis**: Residual (factor-neutralised) returns of an asset carry cross-sectional information through the lagged residuals of its neighbours in a time-varying partial-correlation or lead-lag graph, beyond what the asset's own residual history, a PCA-residual strategy and conventional pairs trading contain, after costs.
* **Estimand / outcome measure**: Net-of-cost incremental alpha of the network residual signal over the benchmark set, and the rank IC of the lagged-neighbour residual score at horizon h.
* **Benchmarks (declared, from the policy registry where an architecture is covered)**: own-residual reversal, PCA-residual strategy, conventional pairs trading, sector-neutral reversal, linear factor model (S07.0.23 list).
* **Data on the platform**: 15 ETF daily prices 2006-2026 (SPY, QQQ, IWM, EFA, EEM, AGG, TLT, IEF, SHY, LQD, HYG, GLD, SLV, DBC, VNQ) and Fama-French 5 factors + momentum daily.
* **Data missing**: equity-stock universe with survivorship-free history, sector classification and market-cap (an equity residual network on N=15 ETFs from mixed asset classes is not the stated hypothesis); supply-chain data (S07.0.15 Blocked).
* **Point-in-time rules and temporal validation**: Rolling factor residualisation estimated with data to t only; graph estimated on a trailing window ending at t (network.pit.rewrite_future_check on the full builder); purge = horizon, embargo >= horizon; walk-forward with expanding or rolling refit declared in the protocol; CPCV for the selection of window/threshold hyperparameters.
* **Dependence-aware inference**: HAC/block-bootstrap intervals on daily net P&L and on rank-IC series; Newey-West lag stated; DSR with the programme ledger count.
* **Economic evaluation**: Costs per the execution-realism module with sensitivity; turnover; capacity from participation limits; factor neutrality and incremental alpha after orthogonalisation (S07.0.21, S07.0.24).
* **Reproducibility**: orchestrated run with manifest (data version ids, code hash, config hash, seeds, policy versions, tier); report regenerated from manifest.
* **Negative result definition**: Incremental alpha indistinguishable from zero after costs, or not robust to the graph window, counts as a negative result and is stored.
* **Limitations to state**: Graph edges are statistical association, not causation; residual definition depends on the factor model; results on 15 ETFs say nothing about an equity cross-section; supply-chain edges unavailable.
* **Existing machinery**: src/network/graphs.py, leadlag.py, cointegration.py, signals.py (relative_value_scores, ou_scores), orthogonal.py, compare.py::run_backtest,rank_ic,residual_panels, pit.py::rewrite_future_check, factors.py; src/webapp/network_api.py; src/webapp/static/network_lab.js.
* **Existing simulation evidence**: src/network/sim.py::simulate_network_panel,simulate_leadlag,simulate_cointegrated,recovery_metrics; reports/network_diagnostics.json; reports/network_illustration.json.
* **Existing tests**: tests/test_network_graphs.py; tests/test_network_leadlag_coint.py; tests/test_network_signals_topology.py; tests/test_network_sim_compare.py; tests/test_network_factors.py; tests/test_network_api.py; tests/test_webapp_network_browser.py.
* **Original rows overlapped (not re-counted)**: S07.0.03-S07.0.09, S07.0.19, S07.0.21-S07.0.24 (mostly Implemented-unverified at tip).
* **Primary references**: Avellaneda & Lee, 'Statistical arbitrage in the US equities market', Quantitative Finance 10(7):761-782 (2010) UNVERIFIED REFERENCE; Kipf & Welling, ICLR 2017, arXiv:1609.02907 [RESEARCH_REGISTRY N7, record verified].

## Programme 2: High-dimensional covariance estimation for portfolio risk

* **Data verdict**: AVAILABLE_LIMITED (low-dimensional data only). Requirements: P26.02.01 to P26.02.04.
* **Hypothesis**: For N comparable to or exceeding T, regularised covariance estimators (linear and nonlinear shrinkage, factor/POET, RMT denoising) deliver lower out-of-sample portfolio variance and more stable minimum-variance weights than the sample covariance and an equal-weight benchmark, with differences quantified by dependence-aware tests.
* **Estimand / outcome measure**: Out-of-sample realised variance of minimum-variance portfolios built from each estimator, Frobenius/Stein/portfolio-variance losses against known truth in simulation, and weight turnover.
* **Benchmarks (declared, from the policy registry where an architecture is covered)**: sample covariance, equal weight, inverse volatility, Ledoit-Wolf linear shrinkage, single-factor, DCC where applicable.
* **Data on the platform**: 15 ETF daily returns (N=15, T about 5200: low-dimensional, N/T about 0.003); FF factors; synthetic factor-model generators with known truth.
* **Data missing**: a real high-dimensional panel (N >= 100 with T <= 500 aligned, survivorship-free) for the high-dimensional claim; intraday data for realised covariance (S08.0.11-12 are simulation/typed-data demonstrations).
* **Point-in-time rules and temporal validation**: Estimator fitted on past T observations only, rebalanced on a fixed schedule; variance measured on the next block, never on the fit window; simulation uses factor generators with known covariance and N/T ratios from 0.1 to 3.
* **Dependence-aware inference**: paired out-of-sample variance-ratio comparisons with HAC/block bootstrap (variance of rebalance-period returns is the realised loss); Ledoit-Wolf (2008) robust variance/Sharpe test [RESEARCH_REGISTRY DF22].
* **Economic evaluation**: Turnover and transaction cost of weights; effective number of bets and diversification ratio (cov_compare.py); no alpha claim.
* **Reproducibility**: orchestrated run with manifest (data version ids, code hash, config hash, seeds, policy versions, tier); report regenerated from manifest.
* **Negative result definition**: No estimator beating the equal-weight or sample benchmark out of sample is a reportable outcome.
* **Limitations to state**: N=15 real data is not high-dimensional; shrinkage optimality results are asymptotic in N, T both large; the ETF universe has strong common factors; regime shifts violate stationarity.
* **Existing machinery**: src/portfolio/covariance.py, cov_advanced.py, cov_registry.py, cov_realised.py, cov_spd.py, dynamic_covariance.py, hierarchical.py, nco.py; src/webapp/covariance_api.py; src/webapp/static/covariance_lab.js.
* **Existing simulation evidence**: src/portfolio/cov_compare.py::simulate_factor_returns,synthetic_study,estimation_losses; src/validation/replication.py::ledoit_wolf_intensity,ledoit_wolf_loss (reference replications); reports/ covariance studies via docs/covariance_research.md.
* **Existing tests**: tests/test_covariance_exact.py; tests/test_cov_advanced.py; tests/test_cov_adversarial.py; tests/test_cov_compare.py; tests/test_covariance_api.py; tests/test_dynamic_covariance.py.
* **Original rows overlapped (not re-counted)**: S08.0.01-S08.0.24 (23 of 24 Verified at tip).
* **Primary references**: Ledoit & Wolf 2004 JMVA 88(2):365-411 [web-verified 2026-12-22]; Ledoit & Wolf, 'Analytical nonlinear shrinkage...', Ann. Stat. 48(5):3043-3065 (2020) [RESEARCH_REGISTRY RC4]; Engle, Ledoit & Wolf, 'Large dynamic covariance matrices', JBES 37(2):363-375 (2019) UNVERIFIED REFERENCE; DeMiguel, Garlappi & Uppal, 'Optimal versus naive diversification', RFS 22(5):1915-1953 (2009) UNVERIFIED REFERENCE.

## Programme 3: Bayesian regime-conditioned allocation

* **Data verdict**: AVAILABLE_LIMITED. Requirements: P26.03.01 to P26.03.04.
* **Hypothesis**: Filtered (real-time) regime probabilities from a Bayesian change-point or Markov-switching model, used to condition expected returns, covariance or risk budgets, improve out-of-sample risk-adjusted outcomes or drawdown behaviour net of costs relative to unconditional allocation and to a fixed-rule volatility-scaling benchmark.
* **Estimand / outcome measure**: Difference in out-of-sample net risk-adjusted return and maximum drawdown of regime-conditioned versus unconditional allocation; calibration of filtered regime probabilities (no ground truth on real data).
* **Benchmarks (declared, from the policy registry where an architecture is covered)**: unconditional mean-variance/risk-parity, equal weight, volatility targeting, 60/40, trend rule, regime model with smoothed (look-ahead) labels as a labelled upper bound only.
* **Data on the platform**: 15 ETF daily returns; market-observable macro proxies in data/raw (VIX, MOVE, T10Y2Y, DFF, BAA10Y: FRED latest vintage; VIX/MOVE are market quotes not revised, rates series are not revised, CPI/UNRATE are labelled revised-data risk).
* **Data missing**: real-time macro vintages for revised series (ALFRED); regime ground truth does not exist, so regime accuracy cannot be measured on real data.
* **Point-in-time rules and temporal validation**: Filtered probabilities only (forward filter; refit schedule declared; smoothed labels allowed only as a labelled non-tradable bound); proxies lagged per their release rules; macro series restricted to unrevised market quotes or labelled; walk-forward; purge/embargo around refits.
* **Dependence-aware inference**: walk-forward with expanding refits; paired block-bootstrap on net return differences; regime-conditional statistics with effective sample size (regime episodes, not days) reported.
* **Economic evaluation**: Costs on regime-driven turnover; regime-switching frequency; stability of regime labels across refits (research/regime_lab.stability).
* **Reproducibility**: orchestrated run with manifest (data version ids, code hash, config hash, seeds, policy versions, tier); report regenerated from manifest.
* **Negative result definition**: Regime conditioning not beating volatility targeting or unconditional allocation after costs is stored as negative.
* **Limitations to state**: Regime labels are model constructs; few regime episodes means a very small effective sample; filtered vs smoothed leak risk; macro proxies partly third-party series.
* **Existing machinery**: src/models/regime_bayes.py (run_bocpd), regime_hmm.py (forward_backward), regime_smc.py, regime_policy.py, regime_breaks.py; src/research/regime_lab.py::filtered_hmm,smoothed_hmm,performance_by_regime,stability; src/ml/regime_eval.py; src/portfolio/regime_aware.py; src/webapp/regimes_api.py; src/webapp/static/regime_bayes.js.
* **Existing simulation evidence**: src/models/regime_sim.py and reports/regime_studies.json (recovery of known regimes); docs/bayesian_regimes.md.
* **Existing tests**: tests/test_regime_bayes.py; tests/test_verify_regimes_round3.py; tests/test_regime_policy.py; tests/test_ml_regime_evaluation.py; tests/test_webapp_regimes_browser.py.
* **Original rows overlapped (not re-counted)**: S09.0.01-S09.0.20 (18 Verified, S09.0.15 Implemented-unverified, S09.0.20 In progress); S18 regime-aware allocation.
* **Primary references**: Hamilton 1989 Econometrica 57(2):357-384 [RESEARCH_REGISTRY RG2, verified]; Adams & MacKay, arXiv:0710.3742 (2007) [RESEARCH_REGISTRY RG1]; Ang & Bekaert 2002 RFS 15(4):1137-1187 [web-verified 2026-12-22]; Guidolin & Timmermann, 'Asset allocation under multivariate regime switching', J. Economic Dynamics & Control 31(11):3503-3544 (2007) UNVERIFIED REFERENCE.

## Programme 4: Distributional forecasting and portfolio construction

* **Data verdict**: AVAILABLE. Requirements: P26.04.01 to P26.04.04.
* **Hypothesis**: Probabilistic forecasts of multi-day returns (quantile, mixture/density, conformal) are better calibrated and score better under proper scoring rules than historical and volatility-scaled normal benchmarks, and using the full forecast distribution (CVaR or utility books) changes portfolio outcomes relative to using only its mean and variance.
* **Estimand / outcome measure**: Proper-score differences (CRPS, pinball, log score) between candidate and baseline distributions, PIT calibration, and the economic difference between distribution-based and moment-based books.
* **Benchmarks (declared, from the policy registry where an architecture is covered)**: historical-simulation distribution, volatility-scaled normal, GARCH-type if available, EWMA; mean-variance book on the same first two moments; equal weight.
* **Data on the platform**: 15 ETF daily returns 2006-2026 (10+ regimes incl. 2008, 2020); bundled VIX.
* **Data missing**: none critical for a walk-forward on ETF returns; options-implied or intraday information absent; neural distributional models require the benchmark ladder record before formal use (dist.mdn_pnn policy).
* **Point-in-time rules and temporal validation**: Walk-forward with refits (`distributional.pipeline.walk_forward`), horizon h with overlap handled by HAC lag h-1; no random shuffling; neural candidates only after the dist.mdn_pnn benchmark record (formal) or labelled exploratory.
* **Dependence-aware inference**: Diebold-Mariano / Giacomini-White on score differences with HAC lag = horizon-1 (overlap); PIT uniformity and coverage tests with overlap-aware effective n; paired block bootstrap on portfolio net returns.
* **Economic evaluation**: CVaR/utility books versus mean-variance books with costs; tail-loss behaviour; turnover.
* **Reproducibility**: orchestrated run with manifest (data version ids, code hash, config hash, seeds, policy versions, tier); report regenerated from manifest.
* **Negative result definition**: Neural distributional models failing the baseline ladder, or equal calibration to the volatility-scaled normal, are stored as negative.
* **Limitations to state**: Overlapping horizons reduce effective sample; PIT tests need many observations; conformal guarantees are marginal and assume exchangeability or the stated adaptive variant; ETF daily returns only.
* **Existing machinery**: src/distributional/pipeline.py::walk_forward, scoring.py (CRPS, pinball, log score, PIT, skill_test), quantile.py, density.py, conformal.py, ensemble.py, netportfolio.py, portfolio.py (cvar_book, utility_book), evidence.py; src/webapp/distributional_api.py; src/webapp/static/distributional.js.
* **Existing simulation evidence**: src/distributional/sim.py worlds; reports/distributional_studies.json; src/benchmarks/runners.py::distributional_evidence.
* **Existing tests**: tests/test_distributional_pipeline.py; tests/test_distributional_scoring.py; tests/test_distributional_conformal.py; tests/test_distributional_portfolio.py; tests/test_distributional_netportfolio.py; tests/test_distributional_api.py; tests/test_verify_distributional_pit.py.
* **Original rows overlapped (not re-counted)**: S10.0.01-S10.0.18 (13 Verified, 5 Implemented-unverified at tip: S10.0.04, S10.0.05, S10.0.10, S10.0.11, S10.0.18).
* **Primary references**: Gneiting & Raftery, 'Strictly proper scoring rules, prediction, and estimation', JASA 102(477):359-378 (2007) [web-verified 2026-12-22]; Diebold, Gunther & Tay, 'Evaluating density forecasts with applications to financial risk management', Int. Economic Review 39(4):863-883 (1998) UNVERIFIED REFERENCE; Kupiec 1995 and Christoffersen 1998 [RESEARCH_REGISTRY DF17].

## Programme 5: Fundamental alpha discovery

* **Data verdict**: BLOCKED (no real data for the stated hypothesis). Requirements: P26.05.01 to P26.05.04.
* **Hypothesis**: Systematically generated fundamental and valuation signals, evaluated point-in-time with multiplicity control, include signals with positive out-of-sample information coefficients after costs that survive deflation by the full search count; most discovered signals are expected to fail.
* **Estimand / outcome measure**: Out-of-sample rank IC and net long-short return of each surviving signal, with the false discovery rate over the whole generated family.
* **Benchmarks (declared, from the policy registry where an architecture is covered)**: momentum, value (B/M, E/P), profitability (Novy-Marx), quality, size; random-signal null family (alphalab.discover.null_family); sector-neutral variants.
* **Data on the platform**: SEC EDGAR companyfacts reachable from the sandbox (data.sec.gov HTTP 200 on 2026-12-22; www.sec.gov HTTP 403) but NO fundamentals or filings are stored in the repository; synthetic and simulated providers only (src/fundamentals/providers/simulated.py).
* **Data missing**: survivorship-free equity price history with delistings; security master with identifier history; point-in-time sector classification; fundamentals for delisted companies; EDGAR filing-date based availability for a defined universe; all absent. Analyst estimates (S15.2.07 Blocked).
* **Point-in-time rules and temporal validation**: Point-in-time fundamentals (availability = filing date + lag; restatements as new vintages), survivorship-free universe with delisting returns, walk-forward discovery on train, selection on validation, one frozen evaluation; embargo for label overlap.
* **Dependence-aware inference**: cross-sectional IC with Newey-West on the time series of ICs; Fama-MacBeth style with HAC; BH/e-BH over the full generated family; deflated Sharpe with ledger count.
* **Economic evaluation**: Costs, turnover, capacity, sector and factor neutrality; incremental alpha over momentum/value/profitability.
* **Reproducibility**: orchestrated run with manifest (data version ids, code hash, config hash, seeds, policy versions, tier); report regenerated from manifest.
* **Negative result definition**: The expected outcome for most candidates; the full discovery family is counted.
* **Limitations to state**: Requires data the platform does not hold; most discovered signals expected to fail; accounting-definition changes; XBRL coverage starts about 2009-2011.
* **Existing machinery**: src/fundamentals/discovery.py (DiscoverySpec, splits, bh_qvalues), pit.py, pitstore.py, evaluate.py, walkforward.py, factors.py, combine.py; src/alphalab/discover.py::discover,effective_tests; src/webapp/fundlab_api.py; src/webapp/static/fundamentals_lab.js.
* **Existing simulation evidence**: src/alphalab/discover.py::simulate_discovery,null_family (FDR recovery on planted signals); src/fundamentals/providers/simulated.py.
* **Existing tests**: tests/test_fund_discovery.py; tests/test_fund_walkforward.py; tests/test_fund_evaluate.py; tests/test_fund_pit.py; tests/test_fund_alpha_testing.py; tests/test_fund_lab_api.py.
* **Original rows overlapped (not re-counted)**: S15 (36 of 44 Verified at tip; S15.2.07 Blocked), S13.0 alpha lab discovery.
* **Primary references**: Hou, Xue & Zhang, 'Replicating anomalies', Rev. Financial Studies 33(5):2019-2133 (2020) [web-verified 2026-12-22]; Novy-Marx 2013 JFE 108(1):1-28 [RESEARCH_REGISTRY, record present]; Fama & French, 'A five-factor asset pricing model', J. Financial Economics 116(1):1-22 (2015) UNVERIFIED REFERENCE; Bailey & Lopez de Prado, 'The deflated Sharpe ratio', J. Portfolio Management 40(5):94-107 (2014) [RESEARCH_REGISTRY R12].

## Programme 6: Hawkes and order-flow forecasting

* **Data verdict**: BLOCKED (no real data for the stated hypothesis). Requirements: P26.06.01 to P26.06.04.
* **Hypothesis**: Self- and cross-exciting point-process models forecast short-horizon order arrival, trade intensity and liquidity shocks better (held-out log-likelihood and time-rescaling fit) than a homogeneous Poisson and a Cox/state-dependent Poisson benchmark, and apparent cross-excitation is not an artefact of a latent common factor.
* **Estimand / outcome measure**: Held-out log-likelihood gain and time-rescaling fit of Hawkes models over Poisson/Cox benchmarks; intensity forecast calibration; apparent cross-excitation versus a common-factor-adjusted fit.
* **Benchmarks (declared, from the policy registry where an architecture is covered)**: homogeneous Poisson, Cox (state-dependent) Poisson, exponential-kernel univariate Hawkes, common-factor-adjusted Hawkes.
* **Data on the platform**: NONE for real events: no tick, trade or order-book data in the repository; only simulators (microstructure/lob.py, hawkes_sim.py).
* **Data missing**: licensed or public event-level trade/quote/book data with exchange time stamps for at least one liquid instrument over many sessions (S11.0.26 Blocked); public crypto exchange trade feeds are reachable (Coinbase, Kraken, Deribit HTTP 200 on 2026-12-22) but terms for storage and research use are NOT VERIFIED and public REST history is short.
* **Point-in-time rules and temporal validation**: Chronological split by session; parameters fitted on earlier sessions; forecasts on later ones; no look-ahead in covariates; per-session resampling for uncertainty.
* **Dependence-aware inference**: out-of-sample log-likelihood difference with block (session-level) resampling; time-rescaling KS/QQ diagnostics; session as cluster unit; no pooling across sessions without a dependence statement.
* **Economic evaluation**: Only where an execution or market-making rule exists: simulated-fill versus realistic fill models with fees; otherwise no economic claim.
* **Reproducibility**: orchestrated run with manifest (data version ids, code hash, config hash, seeds, policy versions, tier); report regenerated from manifest.
* **Negative result definition**: No gain over Cox Poisson, or excitation vanishing after common-factor adjustment, is stored.
* **Limitations to state**: Needs event-level data; latent common shocks can mimic excitation (Jung and Lee, RESEARCH_REGISTRY RH8); exponential kernels may misfit; non-stationary intraday seasonality.
* **Existing machinery**: src/microstructure/hawkes.py (EventData, HawkesParams, branching_matrix), hawkes_diag.py, hawkes_apps.py (forecast_intensity, fit_benchmarks), order_flow.py (ofi, kyle_lambda, lee_ready), market_making.py, execution.py; src/webapp/microstructure_api.py; src/webapp/static/microstructure.js.
* **Existing simulation evidence**: src/microstructure/hawkes_sim.py; reports/microstructure_hawkes_studies.json (recovery of known parameters, simulated).
* **Existing tests**: tests/test_hawkes.py; tests/test_hawkes_apps.py; tests/test_verify_hawkes_apps.py; tests/test_microstructure.py; tests/test_microstructure_api.py; tests/test_webapp_microstructure_browser.py.
* **Original rows overlapped (not re-counted)**: S11.0.01-S11.0.26 (23 Verified, S11.0.26 Blocked).
* **Primary references**: Hawkes 1971 Biometrika 58(1):83-90 [RESEARCH_REGISTRY RH1]; Bacry, Mastromatteo & Muzy, 'Hawkes processes in finance', arXiv:1502.04592 (2015) [web-verified 2026-12-22] (journal volume not confirmed by this search; RESEARCH_REGISTRY RH4 lists Market Microstructure and Liquidity 1(1):1550005); Ogata, 'On Lewis simulation method for point processes', IEEE Trans. Inf. Theory 27(1):23-31 (1981) UNVERIFIED REFERENCE; Lee & Ready 1991 (trade signing) UNVERIFIED REFERENCE.

## Programme 7: Volatility surface modelling and hedging

* **Data verdict**: BLOCKED (no real data for the stated hypothesis). Requirements: P26.07.01 to P26.07.04.
* **Hypothesis**: Arbitrage-free parametric surfaces (SVI/SSVI) calibrate option quotes with stable parameters across days and out-of-sample strikes, and hedging with surface-implied Greeks (delta, delta-vega, cost-aware) reduces hedging P&L variance net of transaction costs relative to Black-Scholes constant-volatility delta hedging.
* **Estimand / outcome measure**: Out-of-sample strike/maturity fit error and parameter stability of SVI/SSVI; hedging P&L variance ratio versus Black-Scholes delta hedging net of costs.
* **Benchmarks (declared, from the policy registry where an architecture is covered)**: Black-Scholes constant-vol delta hedge, sticky-strike/sticky-delta rules, un-hedged position, static SVI slice without calendar constraint.
* **Data on the platform**: NO real option quotes or option-chain history in the repository; synthetic option markets (derivatives/synthetic.py); Cboe delayed-quote and Deribit option snapshots are reachable live observations that could be COLLECTED forward in time (Deribit HTTP 200; Cboe returned a redirect HTTP 307; terms NOT VERIFIED), which would be live observations, not history.
* **Data missing**: historical option quotes (bid/ask, open interest, dividends, rates) over at least several months for at least one underlier; time-stamped underlying prices for hedging P&L; the platform's VRP uses bundled VIX only.
* **Point-in-time rules and temporal validation**: Calibrate on day t quotes, evaluate hedges on t+1 .. t+k with quotes known at each re-hedge; hold-out strikes and maturities for fit error; no use of later-day quotes.
* **Dependence-aware inference**: hedging-error variance ratio with day-clustered/block bootstrap (overlapping hedge horizons); calibration stability across dates with explicit serial dependence; arbitrage checks reported as counts.
* **Economic evaluation**: Hedging costs with bid/ask and discrete rebalancing; transaction-cost-aware hedging; P&L attribution.
* **Reproducibility**: orchestrated run with manifest (data version ids, code hash, config hash, seeds, policy versions, tier); report regenerated from manifest.
* **Negative result definition**: No variance reduction after costs relative to constant-vol delta hedging is stored.
* **Limitations to state**: No historical quotes; bid/ask quality; dividends and rates assumptions; SSVI cannot fit every smile; arbitrage-free does not mean correct.
* **Existing machinery**: src/derivatives/surface.py (fit_svi_slice, fit_ssvi, ssvi_arbitrage_free), arbfree.py, calibration.py, iv.py, hedging.py (dynamic_hedge_study), costs.py, deep_hedging.py, roughvol.py, model_validation.py; src/webapp/options_lab_api.py, options_studio_api.py; src/webapp/static/vol_surface.js, options_lab.js.
* **Existing simulation evidence**: src/derivatives/synthetic.py (known-surface generators); reports/options_studies.json (simulated); src/derivatives/model_validation.py (out-of-sample splits).
* **Existing tests**: tests/test_options_arbfree.py; tests/test_verify_options_surface.py; tests/test_options_lab_api.py; tests/test_derivatives_audit.py; tests/test_webapp_options_lab_browser.py.
* **Original rows overlapped (not re-counted)**: S16.0.01-S16.0.28 (all 28 Implemented-unverified at tip).
* **Primary references**: Gatheral & Jacquier 2014 Quant. Finance 14(1):59-71 [web-verified 2026-12-22]; Gatheral, Jaisson & Rosenbaum 2018 Quant. Finance 18(6):933-949 [RESEARCH_REGISTRY OV5/ML25]; Breeden & Litzenberger, 'Prices of state-contingent claims implicit in option prices', J. Business 51(4):621-651 (1978) UNVERIFIED REFERENCE.

## Programme 8: Sequential evidence and alpha deterioration

* **Data verdict**: AVAILABLE_LIMITED. Requirements: P26.08.01 to P26.08.04.
* **Hypothesis**: Anytime-valid sequential evidence (e-processes, confidence sequences, e-detectors) controls false alarms under optional stopping and detects deterioration of a documented strategy's information coefficient faster than a fixed-window rolling-t monitor at a matched false-alarm rate, on the assumptions stated for each method.
* **Estimand / outcome measure**: False-alarm rate under optional stopping and detection delay for planted decay (simulation), and for historical replays the stopping behaviour of each monitor on documented rules.
* **Benchmarks (declared, from the policy registry where an architecture is covered)**: rolling-window t-statistic monitor, CUSUM, fixed-sample tests, White/SPA/DSR/PBO for selection.
* **Data on the platform**: 15 ETF daily returns for HISTORICAL replays of monitoring of simple documented rules (e.g. trend, reversal); synthetic generators with planted decay (validation/sequential_sim.py); NO real prospective ledger (needs elapsed time).
* **Data missing**: a genuine prospective ledger of committed forecasts and settled outcomes (time); strategies with a documented live history. Historical replay is not prospective evidence.
* **Point-in-time rules and temporal validation**: Anytime-valid by construction under the stated conditional null; simulation with known decay; historical replay uses data only up to each monitoring time.
* **Dependence-aware inference**: assumption-stated validity (conditional null, boundedness); simulated Type I error with Wilson intervals; for historical replays the mean-constancy assumption is checked and reported, dependence documented.
* **Economic evaluation**: Not applicable (evidence monitoring); optionally the P&L effect of stopping a decayed rule.
* **Reproducibility**: orchestrated run with manifest (data version ids, code hash, config hash, seeds, policy versions, tier); report regenerated from manifest.
* **Negative result definition**: Monitor not detecting decay faster than rolling-t at matched false-alarm rate is stored.
* **Limitations to state**: Bounded observations and constant conditional mean are assumptions; AR(1) with phi=0.5 broke validity in the stored simulation (21.7% false rejection); historical replay is not prospective.
* **Existing machinery**: src/validation/sequential.py (METHOD_ASSUMPTIONS, e_bh, e_lond, e-detector), evidence_engine.py (candidate_evidence, ledger_evidence, series_evidence), src/ml/prospective.py, src/research/pipeline.py::StreamEvaluator; src/webapp/sequential_api.py; src/webapp/static/evidence_sequential.js.
* **Existing simulation evidence**: src/validation/sequential_sim.py; scripts/run_sequential_simulations.py -> reports/sequential_simulations.json (Type I error, power, optional stopping, synthetic).
* **Existing tests**: tests/test_sequential_evidence.py; tests/test_sequential_evidence_api.py; tests/test_webapp_sequential_evidence_browser.py; tests/test_verify_sequential_integration.py.
* **Original rows overlapped (not re-counted)**: S06.0.01-S06.0.20 (all Verified at tip); S06 online e-BH remains outside (KNOWN_LIMITATIONS: Online e-BH is not implemented).
* **Primary references**: Waudby-Smith & Ramdas 2024 JRSSB [RESEARCH_REGISTRY R1]; Ramdas, Grunwald, Vovk & Shafer 2023 Statistical Science 38(4):576-601 [R2]; Howard, Ramdas, McAuliffe & Sekhon 2021 Ann. Stat. 49(2):1055-1080 [R3]; Wang & Ramdas 2022 [R4]; Choe & Ramdas 2024 Operations Research 72(4):1368-1387 [R8]; Shin, Ramdas & Rinaldo 2024 [R10].

## Programme 9: Liquidity contagion and systemic risk

* **Data verdict**: BLOCKED (no real data for the stated hypothesis). Requirements: P26.09.01 to P26.09.04.
* **Hypothesis**: Overlapping-portfolio and funding-liquidity channels (fire sales, margin spirals, clearing) amplify an initial shock, and market-implied tail-dependence measures (CoVaR, MES) computed from returns rise before stress episodes, relative to correlation-based and VaR-additive benchmarks.
* **Estimand / outcome measure**: Amplification factor of an initial shock in simulated overlapping-portfolio systems relative to the unamplified baseline; time series of CoVaR/MES from ETF returns around stress episodes.
* **Benchmarks (declared, from the policy registry where an architecture is covered)**: unamplified (no fire-sale) loss, correlation-implied loss, additive VaR, Eisenberg-Noe clearing without price impact.
* **Data on the platform**: 15 ETF daily returns spanning the 2008 and 2020 stress episodes (market-level liquidity/credit proxies only: HYG, LQD, TLT, EEM, VNQ); NO institution balance sheets, positions, repo/margin data or counterparty networks.
* **Data missing**: institution-level balance sheets and interbank exposures (confidential or regulatory), fund holdings overlap, margin and haircut histories; therefore the contagion network is never calibrated to a real system and results are mechanism illustrations.
* **Point-in-time rules and temporal validation**: Mechanism studies are simulated and labelled; empirical CoVaR uses data to t; episodes defined before computing results.
* **Dependence-aware inference**: quantile-regression CoVaR with block bootstrap intervals; episode-level (not daily) effective sample size; no causal reading.
* **Economic evaluation**: Not an investment rule; stress losses and liquidation horizons.
* **Reproducibility**: orchestrated run with manifest (data version ids, code hash, config hash, seeds, policy versions, tier); report regenerated from manifest.
* **Negative result definition**: No predictive lead of the measures over stress episodes is a reportable outcome.
* **Limitations to state**: No institution data; contagion networks cannot be calibrated; CoVaR is association; few crisis episodes.
* **Existing machinery**: src/systemic/measures.py (covar_quantreg, covar_empirical, bootstrap_covar), clearing.py, firesale.py, funding.py, liquidity.py, stress.py, scenario.py; src/webapp/systemic_api.py; src/webapp/static/systemic.js.
* **Existing simulation evidence**: src/systemic/agents.py, firesale.py, scenario.py (hypothetical scenarios gated by evidence_ok, require_calibrated); docs/systemic_risk.md; simulated demonstrations only.
* **Existing tests**: tests/test_systemic_funding_clearing.py; tests/test_verify_systemic_clearing.py; tests/test_verify_systemic_agents_scenario.py; tests/test_systemic_api.py; tests/test_webapp_systemic_browser.py.
* **Original rows overlapped (not re-counted)**: S12.0.01-S12.0.21 (all 21 Verified at tip).
* **Primary references**: Eisenberg & Noe 2001 Management Science 47(2):236-249 [web-verified 2026-12-22]; Acemoglu, Ozdaglar & Tahbaz-Salehi 2015 AER 105(2):564-608 [web-verified 2026-12-22]; Brunnermeier & Pedersen, 'Market liquidity and funding liquidity', RFS 22(6):2201-2238 (2009) UNVERIFIED REFERENCE; Brunnermeier 'CoVaR' AER 106(7) (2016) [RESEARCH_REGISTRY SY entries, record present].

## Programme 10: Cross-market model transfer

* **Data verdict**: AVAILABLE_LIMITED. Requirements: P26.10.01 to P26.10.04.
* **Hypothesis**: A forecasting model fitted on a source set of markets transfers to a disjoint target set (different asset class or region) with higher out-of-sample rank IC than a from-scratch target model trained on the target's own short history, or the result is reported as negative transfer.
* **Estimand / outcome measure**: Difference in daily rank IC between the transferred and the from-scratch target model with Newey-West interval; verdict transfer / no transfer / negative transfer.
* **Benchmarks (declared, from the policy registry where an architecture is covered)**: from-scratch target model on its own history, naive and ridge ladders, source model without target recalibration, no-skill.
* **Data on the platform**: 15 ETFs spanning equity regions, bonds, credit, commodities, REIT (domains can be split by asset class); crypto perpetual daily closes BTC and ETH 2018-2026; FF factors.
* **Data missing**: a large cross-section within each domain: with N=15 ETFs the rank-IC and the domain split have very low power and few independent assets; additional international equity/bond series would be needed (provider and licence not verified).
* **Point-in-time rules and temporal validation**: Disjoint source and target securities; source labels end by source_end; target evaluated from eval_start >= source_end; scaler and components fitted on source rows only (ml.transfer).
* **Dependence-aware inference**: Newey-West interval on the daily rank-IC difference (as implemented); with N=15 the cross-sectional IC is noisy: report effective independent assets; permutation by time blocks (not i.i.d.).
* **Economic evaluation**: Net return of target-domain rule with costs, only if the IC difference is credible.
* **Reproducibility**: orchestrated run with manifest (data version ids, code hash, config hash, seeds, policy versions, tier); report regenerated from manifest.
* **Negative result definition**: Negative transfer is a result, not an error.
* **Limitations to state**: N=15 ETFs makes the cross-section tiny; asset-class heterogeneity; BTC/ETH sample is one venue and short.
* **Existing machinery**: src/ml/transfer.py, src/mllab/shift.py (feature_shift_table, block_plan, classifier two-sample test), src/mllab/stability.py, src/ml/datasets.py; src/webapp/ml_lab_api.py (shift route).
* **Existing simulation evidence**: src/ml/transfer.py (disjoint domains, cutoff, same-semantics checks); synthetic domain-shift generators in mllab/shift.py tests.
* **Existing tests**: tests/test_ml_transfer.py; tests/test_verify_mllab_shift.py; tests/test_verify_mllab_gate_and_reuse.py.
* **Original rows overlapped (not re-counted)**: S14.0 (ML lab) transfer/shift rows; S17 distribution-shift rows.
* **Primary references**: Pan & Yang, 'A survey on transfer learning', IEEE TKDE 22(10):1345-1359 (2010) UNVERIFIED REFERENCE; Gu, Kelly & Xiu 2020 RFS 33(5):2223-2273 [web-verified 2026-12-22] (for the cross-sectional ML evaluation convention); Lopez-Paz & Oquab, arXiv:1610.06545 [RESEARCH_REGISTRY, record present] (classifier two-sample tests).
