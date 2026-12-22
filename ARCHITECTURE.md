# ARCHITECTURE (as built, plus the target for the research contracts)

## Layers as they exist
`src/data`, `marketdata`, `fundamentals` (ingestion, PIT stores) → `features`, `ml` (datasets, models, walk-forward, registry, prospective ledger) → `signals`, `strategies`, `portfolio`, `ml/portfolio_alloc` (decisions) →
`backtest`, `engine`, `ml/execution`, `ml/realism` (execution) → `risk`, `riskengine`, `validation` (evidence) → `research` (Research Sessions, comparison) → `webapp` (36 API modules; `App` collects each part's
`get_routes`/`post_routes`) → `webapp/static` (one script per workspace, shared `Q`/`C` helpers, ECharts + the platform's own line charts).

## Statistical evidence engine (this session)
```
validation/sequential.py        pure functions, NumPy/SciPy only; METHOD_ASSUMPTIONS is the single place each method's null/bounds/dependence/moments are stated
validation/sequential_sim.py    Monte Carlo evidence (seeded; Wilson intervals); used by tests, by the API's simulate route and by scripts/run_sequential_simulations.py
validation/evidence_engine.py   integration: candidate_evidence (e-values + e-BH beside White/SPA/BH/DSR/PBO), ledger_evidence (ml.prospective), series_evidence; FIXED_SAMPLE_ASSUMPTIONS
webapp/sequential_api.py        /api/evidence/sequential/* (validated bodies; experiment series restricted to train/validation; replies pass through payload.clean and the provenance envelope)
webapp/static/evidence_sequential.js   the 'Sequential evidence' card mounted by evidence.js; shows the assumptions beside every result
```
Dependency direction: `webapp → validation → stats/numpy`; `validation.evidence_engine → ml.prospective` is a lazy import (the ledger is optional). No module imports the web layer.

## Research contracts (specification §5.2): `src/research/contracts.py`
Thirteen frozen, validated dataclasses (`Provenance`, `DataSnapshot`, `FeatureSet`, `MarketState`, `AlphaForecast`, `DistributionForecast`, `RiskForecast`, `ResearchEvidence`, `PortfolioDecision`, `ExecutionPlan`,
`RealisedOutcome`, `ModelArtifact`, `ExperimentManifest`) that are **views over records the platform already keeps**, not a second store. Each enforces its time-integrity rules at construction (data available by the
decision time; features known before it; a smoothed regime probability never used for a decision; a model never forecasting its own training period; an outcome never realised before the horizon; an explicit fill-price
convention with "same close" labelled an optimistic assumption; quantiles never crossing; ES ≥ VaR; evidence labelled simulated / historical / replicated / prospective and simulated data never prospective).

| Contract | Existing record it views / adapter | Gap |
|---|---|---|
| DataSnapshot | `ml/provenance.dataset_manifest`, `ml/pit.py`, `fundamentals/pitstore.py`; `research/datalayer.snapshot_contract` (committed dataset versions) | the ML pipeline does not yet persist its datasets through `DatasetVersions`; `BitemporalStore` is separate from the fundamentals PIT store |
| FeatureSet | `ml/feature_registry.py`, `ml/datasets` feature schema | no adapter yet |
| MarketState | `models/regimes.forward_filter` (filtered) / `backward_smooth` (smoothed), `ml/regimes.py` | the regimes workstream will return it |
| AlphaForecast | `forecasts_from_commitment` (prospective ledger) | the ML pipeline's per-date scores are not yet emitted as contracts |
| DistributionForecast | `ml/contracts.validate_quantiles/validate_distribution`, `forecast/scoring.py` | no adapter yet |
| RiskForecast | `risk/var.py`, `portfolio/covariance.py` | no adapter yet |
| ResearchEvidence | `evidence_from_sequential` | other evidence producers (ML gates, `ml/evidence.py`) not adapted |
| PortfolioDecision | `decision_from_commitment`; the ML allocation records (`ml/portfolio_alloc.py`) are the richer source | allocation adapter not written |
| ExecutionPlan | `ml/execution.py`, `engine/lifecycle.py` | no adapter yet |
| RealisedOutcome | `outcome_from_settlement` (ledger settlements) | — |
| ModelArtifact | `ml/registry.py` model records | no adapter yet |
| ExperimentManifest | `manifest_from_report` (ML experiment `report.json`) | — |

Tests: `tests/test_research_contracts.py` (13). Not done: an API route and UI for the contracts; adapters marked "no adapter yet"; making the producers emit contracts natively.

## Conventions
* A statistical result carries its assumptions; an API reply names its source (`platform`, `user_file`, `simulated`).
* The protected segments are read through evaluation plans only; new endpoints that read experiment series refuse them.
* The tracker (`tracking/requirements.csv`) is the source of truth for completion; documents are generated or hand-written around it and never contain percentages without a denominator.

## Research data layer (§5.1): `src/research/datalayer.py`
Bitemporal append-only store, content-addressed immutable dataset versions with manifests and lineage, a feature store that reads only what was known at the decision time, point-in-time corporate-action adjustment, explicit delisting policies, availability-based multi-market alignment and a heuristic quality score. Routes `/api/data/layer/*` are calculators (nothing stored); the card is on the Data health page. See `docs/research_data_layer.md`.

## Benchmark policy registry: `src/benchmarks/` (owner decisions 1 and 2, Dec 22)
- `policy.py` is the ONE registry of task-specific benchmark policies (architecture and task family, eligible baselines, dataset compatibility, metrics, statistical and economic acceptance, required evidence, failure behaviour, promotion restrictions). `runners.py` builds the evidence of the policies with an inline runner by REUSING `distributional.pipeline.walk_forward` and `scoring.skill_test`, `scenarios.generators`, `network.gnn` and `derivatives.costs` / `deep_hedging`; it defines no loss, test, ladder or simulator of its own. `mllab/gate.py` keeps the forward-return ladder (policies `ml.forward_return.neural`, `ml.factor_mlp`, `tsfm.zero_shot` reuse it).
- Evidence records are bound to an identity hash of the data and partition, validated (`validate_evidence`) and judged by recomputation (`evaluate`); a stored verdict is never trusted. Stores: `benchmarks/policy_records.jsonl` (append-only) and `policy_events.jsonl`.
- Tiers: library (no certificate), exploratory (explicit `research_mode`, output `unvalidated`), formal (default, fail closed), promotion (`promotion_check`, `ml.gates.authorize_stage`). `mllab/targets_eval.py` holds the metrics of the four derived target families; `mllab.core.platform_panel(target=...)` builds their labels from `ml.targets`.
- Routes: `GET /api/ml/benchmark-policies` (coverage), `POST /api/mllab/ablation` kind `ladder` with `target`; the labs show `validation_status` as a badge (`app.js` `benchmarkBadge`).
