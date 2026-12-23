# Phase II part B: audit of Section 27, Advanced Market Microstructure

Planning/audit only. Read from the actual source at branch tip `claude/multi-asset-quant-platform-uwqect` (b633024). Classification is from code, tests and API, not from filenames or tracker status. Requirement IDs `Pxx` refer to `requirements_b.csv`. Original IDs `Sxx.x.xx` come from `tracking/requirements.csv` (status as of this tip). Overlaps are NOT new requirements and are excluded from the Phase II denominator.

Classification codes: ALREADY_VERIFIED, IMPLEMENTED_UNVERIFIED, PARTIAL, IMPLEMENTED_DISCONNECTED, MISSING, BLOCKED_DATA_OR_DEPENDENCY, INAPPROPRIATE_OR_REDUNDANT.

## 1. What event-level data exists on the platform

None. Evidence:

* `src/webapp/microstructure_api.py` declares `DATA_REQUIRED` and `"event_data_available": False`, and states "no event-level data is shipped with the platform; every calibration item is Blocked until such data are supplied (use source = user_file)".
* `tracking/requirements.csv` S11.0.26 is Blocked for exactly this reason (independent verifier confirmed no timestamped trades, quotes or book messages in the repository).
* `src/marketdata/events.py` defines a normalised event with types `quote, trade, bar, ...`. Quotes carry only top-of-book `bid/ask/bid_size/ask_size`; deeper levels are an unstructured `reference_values` payload. There is no order-message type (no order_id, no add/modify/cancel/execute action, no venue sequence number), so the schema cannot hold market-by-order data.
* `src/marketdata/massive.py` has `get_quotes` / `get_trades` (nanosecond `sip_timestamp`) but they need an Advanced/Developer plan; `capability_registry.py` records them at most as `mock_tested`. No key or recorded response is in the repository.
* Everything event-like on the platform is synthetic: `src/microstructure/lob.py::simulate_lob` (zero-intelligence Gillespie book), `src/execution_sim/book.py` (`ZIFlow`, `ExecutionSimulator`), `src/microstructure/hawkes_sim.py::simulate_book_events`. Daily OHLCV is never to be represented as event-level data; `Corwin-Schultz`, `Roll`, `Amihud` are low-frequency proxies and must be labelled so.

### Data-ingestion interface that would unblock the event-level rows (without fabricating data)

1. Canonical MBO and MBP message schemas with `ts_event`, `ts_recv`, `available_at`, venue sequence, `order_id`, `action`, integer-tick price, size, plus a granularity tag (P27.1.01, P27.1.02, P27.1.03).
2. A file loader (CSV/Parquet) for user-supplied licensed data, with a vendor mapping, sequence/gap/duplicate/out-of-order checks, SHA-256 and licence provenance recorded through the existing Section 5 contracts (P27.1.04). Synthetic files are tagged `source=synthetic` and are refused where the field says empirical.
3. An optional Massive adapter (P27.1.05) that stays `Blocked` until a plan that includes quotes is supplied.
4. A granularity gate so an event-level model cannot run on bars (P27.1.03).

The empirical rows (P27.2.04, P27.3.08, P27.7.02, P27.1.05) remain Blocked until licensed data exist; the mechanism rows are verified on simulated data with the label `synthetic` and no market claim.

## 2. Capability audit

| # | Capability | Classification | Exact code | API / UI | Tests | Original overlap | Phase II req |
|---|---|---|---|---|---|---|---|
| 1 | Order-book reconstruction from MBO messages | PARTIAL | matching engine `src/execution_sim/book.py::LimitOrderBook` (`add_limit`, `add_market`, `cancel`, `depth`, `check`, FIFO price-time); no replay-from-message-log, no message schema | `/api/execsim/book` (simulated only) | `tests/test_execution_sim_book.py`, `tests/test_verify_execsim_book.py` | S19.0.01-03, .09 cover matching and lifecycle only | P27.1.01, P27.1.07, P27.1.08 |
| 2 | Market-by-order / market-by-price schemas | MISSING | `src/marketdata/events.py` top-of-book only | none | none | none | P27.1.01, P27.1.02, P27.1.09 |
| 3 | Exchange event sequencing (gaps, duplicates, out-of-order, snapshot recovery) | MISSING | single-process deterministic simulator; `marketdata/schema.py` checks duplicates for bar/quote events only | none | none | none | P27.1.06 |
| 4 | Auctions, halts, session and tick rules | PARTIAL | `src/execution_sim/rules.py` (tick tables, bands, `session_phase`, `check_order`, `check_fills`) | `/api/execsim/rules` | `tests/test_execution_sim_rules_scenarios.py`, `tests/test_verify_execsim_*.py` | S19.0.22 (Verified) | P27.1.10 (replay integration only) |
| 5 | Queue dynamics: exact queue and queue-position estimators | ALREADY_VERIFIED | `LimitOrderBook.queue_ahead`, `QueueTracker` (`pro_rata`, `all_ahead`, `all_behind`), `studies.queue_estimator_study` | `/api/execsim/book`, UI `execution_realism.js` | `tests/test_verify_execsim_book.py` (555 passed, 5 strict xfail pinned) | S19.0.09 Verified | covered by S19.0.09; extension P27.2.01, P27.1.09 |
| 6 | Fill probability | PARTIAL | `studies.passive_fill_study` (Monte-Carlo with Wilson CI, simulation only); no estimator, no survival model | `/api/execsim/book` study | `tests/test_verify_execsim_api.py` | S19.0.03, S19.0.09 | P27.2.02, P27.2.03; empirical P27.2.04 Blocked |
| 7 | Liquidity resiliency | PARTIAL | Obizhaeva-Wang cost model with resilience rho: `impact.py::ow_cost`, `ow_optimal`; `ZIFlow._replenish`; no estimator of rho | `/api/execsim/impact` | `tests/test_verify_execsim_impact.py` | S19.0.05, S19.0.06 | P27.2.05 |
| 8 | Order-flow imbalance (best level) | IMPLEMENTED_UNVERIFIED | `src/microstructure/order_flow.py::ofi`, `ofi_price_impact` (HC1); `hawkes_apps.intensity_order_flow_table` | `/api/microstructure/lob` calls the table only; standalone OFI not exposed | `tests/test_microstructure.py` (hand cases, planted slope), `tests/test_hawkes_apps.py` | S11.0.25 Implemented-unverified (partial) | P27.3.02 |
| 9 | Multi-level / integrated OFI | MISSING | none | none | none | none | P27.3.03 |
| 10 | Trade classification (tick rule, Lee-Ready) | IMPLEMENTED_UNVERIFIED | `order_flow.tick_rule`, `lee_ready`; `hawkes_apps.trades_to_events` (verified by hand in S11.0.25 evidence) | not exposed standalone | `tests/test_microstructure.py`, `tests/test_verify_hawkes_apps.py` | S11.0.25 | P27.3.01 |
| 11 | Microprice | MISSING | none (grep: no `microprice`) | none | none | none | P27.3.04, P27.3.05 |
| 12 | Adverse selection (effective/realised spread, price impact, VPIN) | IMPLEMENTED_UNVERIFIED | `order_flow.effective_spread`, `realized_spread`, `vpin` | none standalone | `tests/test_microstructure.py` | S11.0.25 | P27.3.07 |
| 13 | Low-frequency liquidity proxies (Roll, Corwin-Schultz, Amihud, daily Kyle lambda) | IMPLEMENTED_UNVERIFIED | `order_flow.roll_spread`, `corwin_schultz`, `amihud`, `kyle_lambda` | not wired (S11.0.25 limitation: "Roll and Corwin-Schultz not wired") | `tests/test_microstructure.py` | S11.0.25 | P27.3.06 |
| 14 | Cross-venue price discovery (information share, component share) | MISSING | none; VECM/Johansen available in `src/econometrics/var.py` (unverified, no API) | none | `tests/test_econometrics.py` (generic) | none | P27.7.01; empirical P27.7.02 Blocked |
| 15 | Kyle (1985), one period | ALREADY_VERIFIED | `execution_sim/impact.py::kyle_lambda`, `simulate_kyle` | `/api/execsim/impact` | `tests/test_verify_execsim_impact.py`, `tests/test_impact_exact.py` | S19.0.05, S19.0.06 Verified | covered |
| 16 | Kyle multi-period / continuous | MISSING | none | none | none | S19.0.05 (one-period only) | P27.4.01 |
| 17 | Glosten-Milgrom | MISSING | none (the grep hit "glosten" in `econometrics/garch.py` is GJR-GARCH, unrelated) | none | none | none | P27.4.02 |
| 18 | Roll (1984) | IMPLEMENTED_UNVERIFIED | `order_flow.roll_spread` | none | `tests/test_microstructure.py` (planted bounce) | S11.0.25 | P27.3.06 |
| 19 | Madhavan-Richardson-Roomans | MISSING | none | none | none | none | P27.4.03 |
| 20 | Hasbrouck VAR (trade-quote impact) | PARTIAL | generic `econometrics/var.py` (`fit_var`, `irf`, `fevd`); no trade/quote model; econometrics has no API and no independent verification | none | `tests/test_econometrics.py` | none | P27.4.04 (depends on P29.2.03) |
| 21 | Avellaneda-Stoikov | ALREADY_VERIFIED | `microstructure/market_making.py` (`as_reservation_price`, `as_optimal_spread`, `simulate_market_making`), Hawkes-aware study in `hawkes_apps.market_making_study` | `/api/microstructure/market_making` | `tests/test_microstructure.py`, `tests/test_verify_hawkes_apps.py` | S11.0.22 Verified | covered |
| 22 | Gueant-Lehalle-Fernandez-Tapia | MISSING | none | none | none | S11.0.22 (AS only) | P27.6.01, P27.6.02 |
| 23 | Cont-Stoikov-Talreja | PARTIAL | the zero-intelligence flow of `lob.simulate_lob` / `ZIFlow` is a simulator of this class; no estimation, no analytic probabilities | `/api/microstructure/lob`, `/api/execsim/book` (simulation) | `tests/test_microstructure.py` | S11.0.21 (book event networks) | P27.2.02, P27.5.01 |
| 24 | Queue-reactive model | MISSING | none (state-independent rates only) | none | none | none | P27.5.02 |
| 25 | Propagator / transient impact | MISSING | OW exponential kernel only (`impact.py`) | none | none | S19.0.05 | P27.4.05, P27.4.06 |
| 26 | Latent / hidden-liquidity order book | MISSING | none | none | none | none | P27.5.03 (research grade, P3) |
| 27 | Hawkes processes on order-book events | ALREADY_VERIFIED | `microstructure/hawkes*.py` | `/api/microstructure/*`, `microstructure.js` | `tests/test_verify_hawkes_*.py` | S11.0.01-24 Verified (S11.0.11 Implemented-unverified; S11.0.25 unverified; S11.0.26 Blocked) | covered |
| 28 | Market impact: Almgren-Chriss, Obizhaeva-Wang, square root | ALREADY_VERIFIED | `execution_sim/impact.py` | `/api/execsim/impact` | `tests/test_verify_execsim_impact.py` | S19.0.05, S19.0.06 | covered; duplicate in `microstructure/execution.py` (continuous kappa) flagged in P27.8.05 |
| 29 | Execution quality attribution | ALREADY_VERIFIED | `execution_sim/attribution.py` | `/api/execsim/shortfall` | `tests/test_verify_execsim_costs.py` | S19.0.24 | covered |
| 30 | Microstructure governance: benchmark policy for predictive microstructure models | MISSING | no `micro.*` policy in `src/benchmarks/policy.py` (11 policies listed) | none | `tests/test_benchmark_policy.py` | owner decision 1 (Dec 22) | P27.8.02 |
| 31 | Event-level leakage harness | PARTIAL | `validation/leakage.py` is `MarketData`-based daily | none | `tests/test_leakage.py` | S14.0.27 | P27.8.03 |
| 32 | Workspace integration and data-sufficiency catalog | PARTIAL | `microstructure_api.py` `catalog`, `studies`, `lob`; `microstructure.js` | existing | `tests/test_microstructure_api.py`, `tests/test_webapp_microstructure_browser.py` | S11.0.26, S22 | P27.8.01, P27.8.04 |
| 33 | Deep LOB prediction networks (DeepLOB-style) | INAPPROPRIATE_OR_REDUNDANT for now | no event data to train on; neural predictors would need a new benchmark policy family first (P27.8.02) | n/a | n/a | n/a | no requirement created; revisit after P27.8.02 and real data |

## 3. Counts for S27 (new requirements)

45 new requirements. By classification: MISSING 18, PARTIAL 18, IMPLEMENTED_UNVERIFIED 4, BLOCKED_DATA_OR_DEPENDENCY 4 (all status Blocked), INAPPROPRIATE_OR_REDUNDANT 1 (consolidation P27.8.05). Capabilities fully covered by original rows and excluded: Kyle one-period, AS market making, Hawkes, AC/OW/square-root impact, queue-position, execution attribution, exchange rules (7 capability families, original IDs listed above).

## 4. Findings worth knowing

* `order_flow.py` (OFI, Kyle lambda, Amihud, Roll, Corwin-Schultz, effective/realised spread, VPIN) has unit tests but no API route, no frontend, no independent verification and no tracker row of its own (only S11.0.25, Implemented-unverified). It is the most "implemented but disconnected" piece of S27.
* Two different Almgren-Chriss implementations exist (continuous kappa in `microstructure/execution.py`, exact discrete in `execution_sim/impact.py`) and two zero-intelligence books (`lob.simulate_lob` aggregate, `ZIFlow` with per-order objects). Consolidation is P27.8.05.
* `ExecutionSimulator` flow is exogenous (no feedback, no information impact), so every cost is "mechanical against this model", per its own docstring; no calibration to any market.
* The Hawkes module is the only section of the platform with real inferential machinery on event times; its `trades_to_events` is the existing user-file ingestion path and should be reused, not replaced.
