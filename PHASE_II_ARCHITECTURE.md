# PHASE_II_ARCHITECTURE

Status: FINAL DRAFT FOR OWNER REVIEW (nothing implemented). Finalises `docs/phase_ii/part_c/architecture_draft.md` with the real component and requirement ids of the merged specification (`PHASE_II_MASTER_SPEC.md`). Package proposals below are proposals: `scripts/check_architecture.py` `LAYERS` was edited once by the WS-O1 wave (Dec 23, provisional OD-24): `"experiment": 6` added next to `research` (covered by `tests/test_architecture.py::test_the_experiment_package_is_mapped_at_the_orchestration_layer_and_joins_no_cycle`); no other package is mapped yet; each new package needs owner approval and a `LAYERS` entry in the same commit as its first file, otherwise the checker reports it as "unmapped". The binding rules (sections 3 to 7) are not to be weakened at implementation.

## 1. Component view: data infrastructure, experiment DAG, studies, gates, portfolio/execution (simulation only), visualisation

```mermaid
flowchart LR
  subgraph DATA[Data infrastructure, Section 24]
    REG[P24.01.01-03 Provider registry + licence record] --> RAW[(P24.02.01-03 Immutable raw store)]
    RAW --> NORM[P24.03.01-02 Normalisation]
    NORM --> IM[P24.04.01-02 Instrument master]
    NORM --> DQ[P24.06.01-02 Quality + P24.07.01-02 reconciliation]
    NORM --> REV[P24.08.01 Revisions and vintages]
    NORM --> EV[(P24.09.01 Event store, schema P27.1.01)]
    DQ --> CAT[P24.05.01-02 Dataset catalogue and versions]
    REV --> CAT
    IM --> PIT[P24.13.01-02 Point-in-time research dataset builder]
    CAT --> PIT
    CAT --> LIN[P24.12.01 Lineage graph + P24.11.01 schema versions]
    GOV[P24.14.01-02 Licence gate + provenance labels] --- CAT
  end
  subgraph ORCH[Experiment orchestration, Section 25]
    PIT --> DAG[P25.01.01-04 DAG spec, scheduler, typed contracts, component wrappers]
    DAG --> MAN[P25.02.01-04 Config, seeds, run manifest]
    DAG --> CACHE[P25.03.01-02 Content-addressed cache]
    DAG --> EXE[P25.04.01-04 Parallel, resources, checkpoint, isolation]
    DAG --> SWP[P25.05.01-02 Sweeps and selection]
  end
  subgraph STUDY[Studies, Section 26]
    PROT[P26.00.01-05 Protocol, evidence class, multiplicity ledger, inference, negative results] --> PRG[P26.01-10 Programmes 1-10]
  end
  subgraph GATE[Gates, shared registry]
    POL[P25.06.01-04 Policy resolution at every node, taint, promotion, engines] --> BEN[src/benchmarks/policy.py: library, exploratory, formal, promotion]
  end
  subgraph MODELS[Models and tools, Sections 27-30]
    MS[S27 microstructure] & SL[S28 statistical learning] & TS[S29 time series] & MA[S30 mathematical models]
  end
  subgraph DEC[Decisions, simulation only]
    PF[Portfolio construction S18] --> EX[Execution simulation S19 + S27: no orders]
  end
  subgraph VIZ[Visualisation, Section 31]
    VB[P31.1.01-07 viz block + origin + calc proof] --> WS[Existing workspaces]
  end
  MAN --> PRG
  SWP --> PRG
  MS --> DAG
  SL --> DAG
  TS --> DAG
  MA -. library tier .-> VB
  DAG --> POL
  PRG --> POL
  POL --> PF
  PF --> EX
  PRG --> VB
  PF --> VB
  EX --> VB
  P24U[P24.15.01 Data API/UI] --- CAT
  P25U[P25.07.01-06 Reports, API, UI, legacy entry points, pre-registration] --- DAG
```

Notes on the figure. The data infrastructure never feeds a model directly: a study consumes a committed point-in-time dataset version (P24.13.01) through the DAG. The gates box is not a stage that runs afterwards: policy resolution happens inside each DAG node (section 3). Section 30 library models are tier 1 and reach visualisation directly through the Mathematical Lab (P31.13.01); they are never promotable.

## 2. Package placement and layering (`scripts/check_architecture.py` LAYERS)

Layers: 0 foundation, 1 mathematics, 2 data and contracts, 3 models, 4 decisions, 5 research, 6 orchestration, 7 interface. A package imports from its own layer or lower. The existing LAYERS map (read from the file; unchanged) places: `utils`, `references`, `numerics` at 0; `probability`, `stats`, `econometrics`, `causal`, `control`, `distributed` at 1; `data`, `marketdata`, `instruments`, `ledger`, `features`, `store`, `cashflow` at 2; `models`, `derivatives`, `signals`, `signalbook`, `forecast`, `equity`, `finml`, `rl`, `microstructure`, `scenarios`, `network`, `mathlib`, `systemic`, `books`, `algo` at 3; `backtest`, `engine`, `swaps`, `portfolio`, `risk`, `riskengine`, `execution_sim` at 4; `ml`, `mllab`, `benchmarks`, `alphalab`, `fundamentals`, `validation`, `distributional`, `strategies`, `framework`, `universelab`, `ops` at 5; `research`, `research_db`, `assets`, `assistant` at 6; `webapp`, `cli` at 7.

| Proposed new or changed component | Requirement ids | Proposed layer | Constraint |
|---|---|---|---|
| Section 30 pure mathematics (stochastic control kernels, differential games, rare-event and optimisation kernels) | P30.2.*, P30.3.*, P30.5.*, P30.9.*-P30.11.* | existing `control`, `probability`, `numerics` (layer 1) | no imports from data or research layers |
| Rate and credit models, Hull-White, HJM, LMM, swaptions | P30.6.*, P30.7.* | NEW `rates` at layer 3 (OD-15); `assets/short_rate.py` re-exports | takes a discount callable or Protocol; never imports `swaps` (layer 4), `swaps` supplies the adapter |
| Viz origin/calc schema | P31.1.01, P31.1.03 | module under `utils` (layer 0) | no dependency on any domain package |
| Viz block builders | P31.2-P31.13 | server side in the owning layer-3 model package; route glue in `webapp` (7) | one shared block pathway |
| Provider registry, raw store, normalisation, quality, instrument master, catalogue schema | P24.01-P24.07, P24.10, P24.11 | NEW `dataplatform` at layer 2 (proposal; OD-24) | see the layering problem below |
| Event schema and event store | P27.1.01, P24.09.01 | `marketdata` (layer 2) | one schema, one store (CP-03) |
| PIT dataset builder, lineage, catalogue persistence on `DatasetVersions` | P24.05, P24.12, P24.13 | stays in `research` (layer 6) | `DatasetVersions`/`BitemporalStore` live in `research/datalayer.py` today |
| Experiment DAG, scheduler, cache, manifest, sweeps | P25.01-P25.05 | NEW `experiment` at layer 6 (orchestration), proposal | imports downward only; studies and gates never import it |
| Policy resolution at nodes, taint | P25.06.* | in `experiment`, calling `benchmarks` (5) | calls `policy.research_mode`, `policy.find_record`, `policy.evaluate`; no re-implementation |
| Studies and programme protocols | P26.* | `research` (6) / `experiment` | studies call the DAG; the DAG calls gates; gates never import studies |
| Microstructure models | P27.* | `microstructure` (3); read-only reuse of `execution_sim` (4) | note an existing upward import `microstructure/execution.py -> execution_sim.impact` is baselined; new code must not add another |
| Statistical learning, time series | P28.*, P29.* | `stats`/`probability` (1) for tests; `forecast`, `models` (3); benchmark entries in `benchmarks` (5) | `econometrics` (1) is the S29 library |

Layering problem found in consolidation (R-10): the data-layer stores `DatasetVersions` and `BitemporalStore` sit in `src/research` (layer 6), so a layer-2 `dataplatform` could not import them. Options: (a) put the whole data platform in a layer-6 package (no layer move, no baseline change); (b) move the two stores down (a refactor of verified code S05.1.01, S05.1.02, S05.1.04, S05.1.13; needs a full re-verification); (c) define Protocols in layer 2 and implement them in `research`. Recommendation: (c) for new code, no move of verified code (OD-24).

Rules (from the draft, kept): every new package is added to LAYERS in the same commit; `python scripts/check_architecture.py` must show no finding outside `config/architecture_baseline.json` and `tests/test_architecture.py` must pass; the existing module-level cycle `alphalab, derivatives, distributional, equity, forecast, fundamentals, ml, models, portfolio, signals` must not gain members (import lazily or invert the dependency); the ratchet may only shrink.

## 3. Policy enforcement at every DAG node

Today policy is enforced route by route; an orchestrator is a new entry point and must not become a bypass (audit S25). The central registry `src/benchmarks/policy.py` defines four tiers (`TIERS = library, exploratory, formal, promotion`) and two research modes (`RESEARCH_MODES = formal, exploratory`; formal is the default).

1. Every node type is registered in a node-type table with exactly one of: a `policy_id` resolvable by `policy_for`, or a declared `library` reason (the node runs a pure numerical routine, produces no signal or score, and is tier 1). A node type with neither fails manifest validation (P25.01.01, P25.06.01).
2. Resolution happens inside node execution, immediately before the component runs, by calling `policy.research_mode`, `policy.find_record` and `policy.evaluate` (single enforcement point; P25.06.01). A formal run without a recorded, matching, untampered benchmark ladder is refused (fail closed). An exploratory run is allowed only with `research_mode = exploratory`, is stamped `validation_status: unvalidated`, and cannot reach promotion. `QUANT_BENCHMARK_GATE=enforce` (the default) removes the exploratory mode on every route including the DAG runner. Policies with `runner_status == "not_implemented"` (`sde.neural`, `pinn`, `graph.forecast`, `rl.deep`) refuse formal runs.
3. Weakest-tier inheritance: a node's output carries the weakest tier of its inputs; a formal node cannot consume an exploratory output without a recorded formal re-run of the upstream node; promotion (`ml.gates.authorize_stage`, `benchmarks.promotion_check`; P25.06.03) consumes only formal outputs. Taint is persisted in the manifest and the report (P25.06.02); there is no manual override.
4. Tiers: library (no certificate, labelled analytical or synthetic, never promotable; Section 30 models), exploratory (explicit unvalidated mode), formal (task-appropriate baselines required), promotion (enforced). Formal and exploratory results are never silently interchangeable.
5. Negative results are persisted in the run ledger and cannot be deleted by a re-run (P25.07.02, P26.00.05).
6. Required test (P25.06.01): a test enumerates every registered node type and asserts that each has a `policy_id` that `policy_for` resolves or a declared library reason; a node type added later without either fails the test. The same test runs once per registry entry (ml.forward_return.neural, ml.factor_mlp, tsfm.zero_shot, dist.mdn_pnn, scenarios generators, network.gnn, hedging.deep, sde.neural, pinn, graph.forecast, rl.deep) and shows: formal without a record is refused; exploratory output is labelled unvalidated; the operator floor refuses exploratory; not-implemented runners refuse formal.
7. New policy entries from Phase II (P27.8.02, P29.1.02, P29.9.02-03, P28.7.02) are added with `_add(Policy(...))`; no existing policy is weakened; each needs owner approval (OD-16) and serialises on `src/benchmarks/policy.py`.

## 4. Temporal integrity, provenance and caching

* Point-in-time datasets only for formal studies; starting points `src/research/universe_pit.py`, `src/research/datalayer.py`, `src/research/contracts.py`. Every artefact carries content hash, source, as-of and revision id. Truncation-invariance and scramble-the-future tests are mandatory for dataset builders (`research/integrity.py::truncation_invariance`; P24.13.01, P27.8.03, P29.10.02).
* Hash chain and lineage format: raw object (SHA-256 of bytes, P24.02.01) -> normalised dataset version (`DatasetVersions` content hash, P24.05.02) -> PIT panel manifest naming every input version (P24.13.01) -> node output hash (P25.02.03) -> report (P25.07.01). Lineage is a multi-parent graph with code-hash edges (P24.12.01); the catalogue lists the single-parent chain (CP-05).
* Content-addressed caching (P25.03.01-02): key = hash(component code hash, canonical config, input artifact hashes, seed, research tier, benchmark-policy `VERSION`, protected-holdout ledger state). A cached exploratory result is never served to a formal request and a holdout evaluation is never replayed from cache.
* `spec_hash` compatibility problem: `framework.ExperimentManager` identifies data by `bundle.name|shape|first date|last date|data_version`, which is not a content hash. Moving to content-addressed inputs changes the `spec_hash` of every stored run. Proposal (OD-05): versioned `spec_hash` (v1 retained for stored runs and reported as such, v2 content-addressed for new runs); the DAG never rewrites a stored v1 identifier (P25.07.05).
* Protected holdouts are never accessed, frozen or evaluated without separate explicit owner authorisation; the consumed NVDA/MU holdout is never reused; orchestrator holdout tests use synthetic data (P25.05.02, P25.07.06).
* Provenance origin object, one schema for the DAG output and viz blocks: `{kind, source id, method key, seed or dataset id, as-of}`; dataset labels (historical, live, user, synthetic; P24.14.02) map onto `empirical` or `synthetic` (CP-04).

## 5. Cross-cutting interfaces to fix at implementation

* Dataset contract object from the data platform to studies and DAG: id, version, as_of, lineage hash, PIT flag, provenance label (P24.05.01, P24.13.01).
* Run-ledger schema and its relation to `src/research/store.py` and `src/research_db` (P25.02.03, P25.07.02).
* Origin object schema (above), shared by DAG outputs and viz blocks (P31.1.01).
* Error taxonomy (refusal vs failure) so the UI shows blocked, unavailable-data and partial-result states (S22.0.14; P25.07.03-04).

## 6. No live trading, no real orders (binding)

No Phase II component may import a brokerage client, hold credentials for order submission or expose a route that submits an order. Execution components are simulators (`execution_sim`, `algo`, `backtest`, `microstructure`, and the simulated broker in `src/engine`, whose `submit_order` is an in-process simulation call, not a broker call). Enforcement: `tests/test_phase2_consolidate.py::test_no_brokerage_sdk_or_broker_host_in_src` scans `src/` for imports of known brokerage SDKs and for broker API hostnames and fails on a hit (a finite deny list: it is a tripwire, not a proof of absence); the DAG node-type table (section 3.6) has no node type that submits, routes or sends orders; an architecture rule forbids network clients in layers 3-5 except through the layer-2 providers.

## 7. Visualisation integration (Section 31)

Every number shown comes from a server calculation; each viz block carries `origin` (analytical, synthetic or empirical) and `calc` (function key, validated parameters, seed or dataset id). The shared block pathway (`blocks.js` DRAW registry and `Q.chartCard`) is the only way workspaces draw Phase II charts (P31.1.07). Three automated layers prove genuine calculation (P31.1.03): server payload recomputation with a paired mutation control, browser-vs-payload equality, and a static lint with a positive control. A block may combine kinds but each series carries its own origin and the badge lists all kinds present; a block lacking origin, or whose origin contradicts its data, fails closed (P31.1.02). Interactive controls re-run server calculations (P31.1.06); "interactive" never means client-side computation.

## 8. Verification hooks

`scripts/check_architecture.py` and `tests/test_architecture.py` (layering); `scripts/phase2_tracker.py check` and `scripts/tracker.py check` (both 0 problems); `scripts/phase2_consolidate.py --check` (generated documents not stale; acyclic dependency graph); the node-type enumeration test (section 3.6); the no-broker scan (section 6); registry staleness guards (`scripts/observatory_report.py --write-docs`, `scripts/verification_coverage.py --update-baseline`) after any merge that adds tests.
