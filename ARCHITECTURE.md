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

## Research contracts (specification §5.2): target, not built
The twelve contracts (DataSnapshot … ExperimentManifest) are **not** implemented as a layer. Existing equivalents to be consolidated rather than duplicated: `ml/contracts.py` (output contracts of a model run),
`ml/provenance.py` and `assets/provenance.py` (provenance), `ml/registry.py` (experiment reports and lineage ≈ ExperimentManifest/ModelArtifact), `ml/prospective.py` (commitment ≈ PortfolioDecision/AlphaForecast,
settlement ≈ RealisedOutcome), `ml/pit.py` and `fundamentals/pitstore.py` (≈ DataSnapshot), `assets/common.envelope` (payload provenance). Phase 1 begins by writing the mapping and the gaps, then adding only
what is missing.

## Conventions
* A statistical result carries its assumptions; an API reply names its source (`platform`, `user_file`, `simulated`).
* The protected segments are read through evaluation plans only; new endpoints that read experiment series refuse them.
* The tracker (`tracking/requirements.csv`) is the source of truth for completion; documents are generated or hand-written around it and never contain percentages without a denominator.
