# PHASE_II_ARCHITECTURE: draft (part C owns the cross-cutting skeleton)

STATUS: TEMPLATE. Sections marked FILL are to be completed at consolidation from part A (`docs/phase_ii/part_a`) and part B (`docs/phase_ii/part_b`). Rules in sections 3-6 are binding and should not be weakened in consolidation.

## 1. Component view

```mermaid
flowchart LR
  subgraph L2[Layer 2 data and contracts]
    P[Provider registry] --> R[(Immutable raw store)]
    R --> N[Normalisation + instrument master]
    N --> Q[Data-quality + reconciliation + revisions]
    Q --> D[Dataset catalogue + lineage]
    D --> PIT[Point-in-time research datasets]
  end
  subgraph L5[Layer 5 research]
    PIT --> X[Experiment DAG: manifest, nodes, cache, run ledger]
    X --> S[Studies: a few complete empirical programmes]
    S --> G[Benchmark policy + evidence gates]
    G --> PR[Promotion]
  end
  subgraph L4[Layer 4 decisions]
    PR --> PF[Portfolio construction]
    PF --> EX[Execution simulation only]
  end
  subgraph L3[Layer 3 models]
    M[Section 30 mathematical models, microstructure, stat-learning, time-series]
  end
  M --> X
  M --> V
  subgraph L7[Layer 7 interface]
    V[Viz blocks with origin + calc descriptor] --> UI[Existing workspaces]
  end
  G --> V
  PF --> V
  EX --> V
```

FILL (A): node-by-node description of the data infrastructure; (B): DAG node types, caching, run ledger; owners of each box and the package names.

## 2. Package placement and layering (scripts/check_architecture.py LAYERS)

Layers: 0 foundation, 1 mathematics, 2 data and contracts, 3 models, 4 decisions, 5 research, 6 orchestration, 7 interface. A package imports from its layer or lower; the import-cycle ratchet in `config/architecture_baseline.json` may only shrink.

| New or changed component | Layer | Rule |
|---|---|---|
| Section 30 pure maths (stochastic control, games, rare-event, optimisation kernels) | 1 (`control`, `probability`, `numerics`) | no imports from data/research layers |
| Section 30 pricing and rate/credit models | 3 (`derivatives` or a new `rates` package, decision D2) | accept a discount callable / Protocol, never import `swaps` (layer 4); `swaps` supplies the adapter |
| Viz block builders and the origin schema | server side in 3 for model blocks, 7 for route glue; schema module at layer 0 (`utils`) | the schema has no dependency on any domain package |
| Data platform (FILL A) | 2 | FILL: new package names must be added to LAYERS in the same commit, otherwise the checker reports "unmapped" |
| Experiment DAG, studies (FILL B) | 5-6 | studies call into DAG; DAG calls gates; gates never import studies |

Every new package is added to LAYERS in the same commit; `python scripts/check_architecture.py` must show no finding outside the baseline and `tests/test_architecture.py` must pass. Existing module-level cycle:
`alphalab, derivatives, distributional, equity, forecast, fundamentals, ml, models, portfolio, signals` (from the checker); new Phase II modules must not join it (import lazily or invert the dependency).

## 3. Benchmark and evidence gates at every DAG entry point (binding)

The central registry `src/benchmarks/policy.py` defines four tiers (`TIERS = library, exploratory, formal, promotion`) and two research modes (`RESEARCH_MODES = formal, exploratory`; formal is the default). Rules for every node type that fits a model, estimates a parameter, produces a signal, or scores a strategy:

1. A DAG node carries a `policy_id` (or `none` with a declared reason `library`). A node without either FAILS manifest validation.
2. Formal runs refuse without a recorded, matching, untampered benchmark ladder (fail closed); exploratory runs are allowed only with `research_mode: "exploratory"`, produce `validation_status: "unvalidated"`, and cannot feed promotion; `QUANT_BENCHMARK_GATE=enforce` removes the exploratory mode on every route including the DAG runner.
3. A node's output inherits the weakest tier of its inputs: a formal node cannot consume an exploratory output without a recorded re-validation; promotion consumes only formal outputs.
4. Library execution (Section 30 models run from the Mathematical Lab) is tier 1: no certificate, labelled synthetic or analytical, never promotable (mirrors the existing mathlib policy row).
5. Negative results are persisted in the run ledger and cannot be deleted by a re-run.
6. The DAG runner calls `policy.research_mode`, `policy.find_record`, `policy.evaluate` rather than re-implementing gate logic (single enforcement point). FILL (B): node taxonomy and the exact call sites; a test must enumerate every node type and assert it is gated.

## 4. Temporal integrity and provenance (binding)

Point-in-time datasets only for formal studies (`src/research/universe_pit.py`, `src/research/datalayer.py`, `src/research/contracts.py` are the starting points); every artefact carries a content hash, source, as-of and revision id; protected holdouts are never
accessed, frozen or evaluated without separate explicit owner authorisation; the consumed NVDA/MU holdout is never reused. FILL (A): hash chain and lineage format.

## 5. No live trading, no real orders (binding)

No Phase II component may import a brokerage client, hold credentials for order submission, or expose a route that submits an order. Execution components are simulators (`execution_sim`, `algo`, `backtest`, `microstructure`). Enforcement: a test scans `src/` for
broker SDK imports and order-submission route names and fails on a hit; an architecture rule forbids network clients in layers 3-5 except through the data providers of layer 2; the DAG has no node type named order/submit/route-live. FILL (B): list the node
types and the test name.

## 6. Visualisation integration (Section 31)

Every number shown comes from a server calculation; each viz block carries `origin` (analytical, synthetic or empirical) and `calc` (function key, validated parameters, seed or dataset id). The shared block pathway (`blocks.js` DRAW registry and `Q.chartCard`) is the only
way workspaces draw Phase II charts. Proof of genuine calculation: payload recomputation test, browser-vs-payload test, static lint with a positive control (see `audit_s31.md` section 3).

## 7. Cross-cutting interfaces to fix at consolidation (FILL)

* Dataset contract object passed from the data platform to studies and DAG (fields: id, version, as_of, lineage hash, PIT flag).
* Run-ledger schema and its relation to `src/research/store.py` and `src/research_db`.
* Origin object schema (kind, source id, method key, seed or dataset id, as-of), shared by the DAG output and viz blocks.
* Error taxonomy (refusal vs failure) so the UI shows blocked, unavailable-data and partial-result states (S22.0.14).

## 8. Verification hooks

`scripts/check_architecture.py` (layering), `tests/test_architecture.py`, `scripts/phase2_tracker.py check`, `scripts/tracker.py check` (must remain 0 problems), registry staleness guards, the gate-coverage enumeration test (section 3.6), the no-broker scan (section 5).
