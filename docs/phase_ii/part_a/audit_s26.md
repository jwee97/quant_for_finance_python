# Phase II Part A: source audit for Section 26 (End-to-End Empirical Research)

Audit date 2026-12-23, branch tip `b633024`. Read-only. Tests not executed. The point of this audit is to separate what the platform can compute (machinery, mostly implemented) from what it can claim (empirical findings, mostly blocked by data).

## 1. What data the platform actually has

| Data | Where | Real history? | Notes |
|---|---|---|---|
| 15 ETF daily OHLCV + adjusted close | `data/raw/{SPY,QQQ,IWM,EFA,EEM,AGG,TLT,IEF,SHY,LQD,HYG,GLD,SLV,DBC,VNQ}.csv`, 2006-01-03 to 2026-09-21 | yes (Yahoo download; licence status NOT VERIFIED) | Survivorship-free by construction (ETFs that still exist); only 15 assets; bundled snapshot ends 2026-09-21 |
| Fama-French 5 factors + momentum, daily | `data/raw/factors` (from the Ken French library, `mba.tuck.dartmouth.edu`) | yes | Licence NOT VERIFIED |
| FRED macro series | `data/raw/macro` (CPIAUCNS, DFF, T10Y2Y, T10Y3M, T10YIE, UNRATE, VIX, MOVE, ...), `data/raw/framework` (DGS2/5/10/20, DTWEXBGS, GDPC1, M1SL, PPIACO ...), `data/raw/altdata` (BAA10Y, GVZ, ICSA, OVX, VIX3M, VXN, CFTC) | yes, LATEST VINTAGE only | revisions look-ahead on revised series (manifest note); third-party series (e.g. CBOE volatility indices, ICE MOVE) may carry copyright (FRED terms read 2026-12-22) |
| Crypto | `data/raw/crypto` BTC/ETH perpetual daily closes (2018-08-14 to 2026-10-05), hourly funding, stablecoin supply | yes (Deribit, DefiLlama) | single venue |
| Text | `data/raw/text/fomc` 172 FOMC statements | yes | |
| Fundamentals, filings, constituents, delistings, analyst estimates | none shipped | no | SEC EDGAR is reachable from the sandbox but nothing is stored |
| Option quotes / chains | none shipped | no | synthetic generators only |
| Tick, quote, order-book events | none | no | simulators only |
| Institution balance sheets / positions / margin | none | no | |
| Prospective ledger with real commitments | none | no | needs elapsed time |

Everything else in the platform runs on simulated or typed data and says so (KNOWN_LIMITATIONS: Hawkes, systemic, options, mathlib, section 5 membership).

## 2. Programme-by-programme audit

Machinery status is the tracker status of the overlapping original rows at the tip. Data verdict: AVAILABLE = the stated hypothesis is testable on bundled data; AVAILABLE_LIMITED = a reduced version is testable and the limits must be stated; BLOCKED = the hypothesis cannot be tested with the data present.

| # | Programme | Machinery (files; tests) | Original rows | Data verdict | Existing evidence of any kind | Classification of "empirical result" capability |
|---|---|---|---|---|---|---|
| 1 | Dynamic residual network alpha | `src/network/` (`graphs.py`, `leadlag.py`, `cointegration.py`, `signals.py`, `orthogonal.py`, `compare.py::run_backtest,rank_ic`, `pit.py::rewrite_future_check`, `sim.py`); API `webapp/network_api.py`; UI `static/network_lab.js`; tests `test_network_*` (9 files), `test_webapp_network_browser.py` | S07.0.03-09, .19, .21-.24 Implemented-unverified; S07.0.15 Blocked; S07.0.01, .02, .06, .10, .20 Verified | BLOCKED (the hypothesis is stated for equities; 15 mixed-asset ETFs are a different, much smaller cross-asset question) | `reports/network_diagnostics.json`, `network_illustration.json`: simulated recovery only | BLOCKED_DATA_OR_DEPENDENCY |
| 2 | High-dimensional covariance estimation | `src/portfolio/covariance.py`, `cov_advanced.py`, `cov_compare.py`, `cov_registry.py`, `cov_realised.py`, `cov_spd.py`, `dynamic_covariance.py`; `src/validation/replication.py::ledoit_wolf_*` (reference replication on simulated data); API `covariance_api.py`; UI `covariance_lab.js`; ~10 test files | S08 23/24 Verified (S08.0.07 eigenvector overlap Implemented) | AVAILABLE_LIMITED: ETFs give N=15 (low-dimensional); high-dimensional claim only via simulation | `docs/covariance_research.md`, synthetic studies | PARTIAL |
| 3 | Bayesian regime-conditioned allocation | `src/models/regime_bayes.py`, `regime_hmm.py`, `regime_smc.py`, `regime_policy.py`; `research/regime_lab.py::filtered_hmm` (refit schedule, filtered vs smoothed), `ml/regime_eval.py`, `portfolio/regime_aware.py`; API `regimes_api.py`; UI `regime_bayes.js`; tests `test_regime_bayes.py`, `test_verify_regimes_round3.py` | S09 18/20 Verified, S09.0.15 Implemented, S09.0.20 In progress | AVAILABLE_LIMITED (ETFs + market-observed proxies VIX, MOVE, T10Y2Y; revised macro excluded or labelled) | `reports/regime_studies.json` (simulated recovery) | PARTIAL |
| 4 | Distributional forecasting and portfolio | `src/distributional/*` (pipeline.walk_forward, scoring, quantile, density, conformal, ensemble, netportfolio, portfolio); `benchmarks/runners.py::distributional_evidence`; API `distributional_api.py` (route-level policy gate for neural models); UI `distributional.js`; tests `test_distributional_*` (12), `test_verify_distributional_pit.py` | S10 13/18 Verified; S10.0.04, .05, .10, .11, .18 Implemented-unverified | AVAILABLE (ETF returns suffice for a walk-forward; options-implied and intraday inputs absent) | `reports/distributional_studies.json`: simulated worlds plus a HISTORICAL section on 15 candidates (White reality check p 0.56, 0 HAC-BH rejections in the stored file; this is a candidate-selection check, not a distributional-forecast skill result; not independently verified) | PARTIAL |
| 5 | Fundamental alpha discovery | `src/fundamentals/discovery.py`, `pit.py`, `pitstore.py`, `evaluate.py`, `walkforward.py`, `factors.py`, `combine.py`; `src/alphalab/discover.py`; API `fundlab_api.py`, `fundamentals_api.py`; UI `fundamentals_lab.js` etc.; tests `test_fund_*` (60+ files) | S15 36/44 Verified; S15.2.07 Blocked (analyst estimates); S13.0.24 Blocked | BLOCKED (no fundamentals, no survivorship-free equity prices, no sector history stored) | `reports/fundamentals_studies.json`: simulated provider studies plus `identities_real_sec` (HISTORICAL, AAPL/WMT/JPM annual 2016 on: 211 accounting-identity checks, 148 pass, 5 fail, 58 not testable; accounting identities only, no alpha claim); `alphalab/discover.py::simulate_discovery` (FDR on planted signals) | BLOCKED_DATA_OR_DEPENDENCY |
| 6 | Hawkes and order-flow forecasting | `src/microstructure/hawkes.py`, `hawkes_diag.py`, `hawkes_apps.py`, `order_flow.py`, `market_making.py`, `lob.py`; API `microstructure_api.py`; UI `microstructure.js`; tests `test_hawkes*.py`, `test_verify_hawkes_apps.py`, `test_microstructure*.py` | S11 23/26 Verified; S11.0.26 Blocked | BLOCKED (no event-level data) | `reports/microstructure_hawkes_studies.json`: simulated | BLOCKED_DATA_OR_DEPENDENCY |
| 7 | Volatility surface modelling and hedging | `src/derivatives/surface.py` (SVI/SSVI), `arbfree.py`, `calibration.py`, `hedging.py`, `deep_hedging.py`, `roughvol.py`, `model_validation.py`; API `options_lab_api.py`, `options_studio_api.py`; UI `vol_surface.js`, `options_lab.js`; tests `test_options_*`, `test_verify_options_surface.py` | S16 28/28 Implemented-unverified (not independently verified at tip after the time-parse downgrade) | BLOCKED (no historical option quotes) | `reports/options_studies.json`: synthetic | BLOCKED_DATA_OR_DEPENDENCY |
| 8 | Sequential evidence and alpha deterioration | `src/validation/sequential.py`, `evidence_engine.py`, `sequential_sim.py`, `ml/prospective.py`, `research/pipeline.py::StreamEvaluator`; API `sequential_api.py`; UI `evidence_sequential.js`; tests `test_sequential_evidence*.py`, `test_verify_sequential_integration.py` (61 in the evidence-engine command) | S06 20/20 Verified; online e-BH not implemented | AVAILABLE_LIMITED: historical replay on ETF strategy returns is possible; prospective ledger does not exist | `reports/sequential_simulations.json` (synthetic Type I error and power) | PARTIAL |
| 9 | Liquidity contagion and systemic risk | `src/systemic/*` (clearing, firesale, funding, liquidity, measures, scenario, stress, agents); API `systemic_api.py`; UI `systemic.js`; tests `test_systemic_*`, `test_verify_systemic_*` | S12 21/21 Verified | BLOCKED for institution-level claims; ETF stress episodes give only market-level proxies | `docs/systemic_risk.md`; simulated mechanisms; `scenario.require_calibrated` refuses claims without evidence | BLOCKED_DATA_OR_DEPENDENCY |
| 10 | Cross-market model transfer | `src/ml/transfer.py` (disjoint domains, cutoff, same-semantics checks, Newey-West interval, negative transfer verdict), `mllab/shift.py`; API via ML lab routes; tests `test_ml_transfer.py`, `test_verify_mllab_shift.py` | S14 ML lab rows (25 Implemented-unverified) | AVAILABLE_LIMITED (15 ETFs by asset class; BTC/ETH daily) | none | PARTIAL |

Counts: AVAILABLE 1 (programme 4), AVAILABLE_LIMITED 4 (programmes 2, 3, 8, 10), BLOCKED 5 (programmes 1, 5, 6, 7, 9).

## 3. Cross-cutting machinery

| Capability | Classification | Evidence |
|---|---|---|
| Programme protocol (hypothesis, benchmarks, PIT data, validation, inference, economics, limitations) frozen before results | PARTIAL | `research/prereg.py` freezes plan hashes for a holdout; `experiments/registry.md` records studies; no common protocol template; RESEARCH_REGISTRY.md has per-paper records (S20.0.01 Implemented-unverified) |
| Evidence-class labelling (analytical/simulated/historical/replicated/prospective) | PARTIAL | `source` label (platform/user_file/simulated) in replies; `ml/prospective.py` separates prospective from replay; no five-class enumeration in stored records |
| Multiplicity ledger across programmes | PARTIAL | `research_controls` study counts and `framework/experiments.py::n_trials` are per-study/per-group |
| Dependence-aware inference helpers | PARTIAL | HAC in `network/compare.py::_hac_mean`; `ml/inference.py`; `distributional/scoring.py::skill_test`; `validation/multiple_testing.py::bootstrap_means` (stationary-style block bootstrap) |
| Negative-result preservation | PARTIAL | tombstones and append-only benchmark records |
| Prospective validation of any programme | BLOCKED | needs elapsed time and a committed ledger; S13.0.24, S14.0.26 Blocked |
| Replication of a published empirical result | MISSING | RESEARCH_REGISTRY: 0 papers replicated, 0 read in full; `validation/replication.py` reproduces Ledoit-Wolf formulas on simulated data only |

## 4. What this means

* Of ten programmes, only programme 4 can be run end to end on bundled real data as stated; programmes 2, 3, 8 and 10 can be run in reduced, explicitly limited form; five (1, 5, 6, 7, 9) have no real data on the platform and their empirical requirements are Blocked. A simulation recovery study is not empirical validation, and the CSV keeps the two as separate requirements (`.02` simulation, `.03` historical).
* None of the ten has a prospective component yet; any claim of persistence out of sample needs the prospective ledger, which needs time. No performance threshold is proposed anywhere in this plan.
* "Already verified" machinery does not make a programme result verified: S07 and S16 machinery is Implemented-unverified at the tip, so P26.01 and P26.07 depend on their independent verification.
