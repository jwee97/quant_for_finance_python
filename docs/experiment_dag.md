# Experiment DAG specification (Phase II section 25, WS-O1)

Rows: P25.01.01 (typed DAG spec), P25.01.02 (deterministic schedule), P25.01.03 (typed component contracts), P25.02.01 (strict configuration validation). Status: **Implemented, unverified**. This wave is the
*specification side*: a spec can be validated, hashed, scheduled and tier-labelled; **nothing is executed**. The executor, cache, manifest, sweeps and run-time gate resolution are later rows
(P25.01.04, P25.02.02-04, P25.03-P25.06).

## Entry points (one validator)
* library: `src.experiment.validate_spec(spec_or_json_text, registry=None) -> Verdict`
* API (read-only): `POST /api/experiment/validate {spec}`, `GET /api/experiment/components`
* CLI: `python -m src.experiment validate SPEC.json` (exit 0 valid, 1 invalid, 2 unreadable), `python -m src.experiment components`

All three return the same verdict object (`tests/test_experiment_config.py::test_api_cli_and_library_return_the_same_verdict`). No UI is added in this wave (the rows' UI layer stays `no`; any UI belongs in the
existing Research workspace, OD-07).

## Spec format (`spec_version` 1)
JSON data only: nodes (`id`, `kind`, `component`, `config`, `gate`, optional `inputs`/`outputs`), edges `{"from": "node.port", "to": "node.port"}`, `root_seed`, `name`, `notes`. Components are looked up by name in the
node-type table (`src/experiment/registry.py`); nothing is imported or evaluated from a spec, and callables or non-JSON values are refused. Duplicate JSON keys, NaN and Infinity are refused in text.

Refusals (each names the node or key; all issues are returned, up to 100): `unknown_key`, `missing_key`, `type`, `range`, `date`, `non_finite`, `choice`, `size`, `duplicate_id`, `unknown_component`, `kind_mismatch`,
`port_mismatch`, `missing_gate`, `gate_mismatch`, `dangling_edge`, `dangling_input`, `multiple_producers`, `duplicate_edge`, `type_mismatch`, `cycle` (the cycle is printed `a -> b -> c -> a`),
`formal_not_implemented`, `taint_conflict`, `exploratory_unavailable`. Limits: 500 nodes, 5000 edges, 1 MB, nesting depth 8.

## Schedule (P25.01.02)
Kahn levels: level k holds the nodes whose longest path from a source has length k; a level is an antichain (parallel-safe). Ids are sorted inside a level, so the schedule depends on the set of nodes and edges only
(100 permutations tested; compared with `networkx.topological_generations` on Hypothesis-generated DAGs; random cyclic graphs are always detected and the reported cycle follows real edges). The schedule hash
covers the spec hash. Kahn (1962) is cited as UNVERIFIED REFERENCE (not re-read).

## Typed contracts (P25.01.03)
A port type is a name of `research.contracts.CONTRACTS` (not `Provenance`) or the record `ExperimentReport` consumed by the existing adapters. Edges join equal types only (tested over all 12x12 type pairs); an adapter
component names the existing `research.adapters` function it wraps (checked at registration). `registry.check_output(type, value)` re-validates a contract object (timestamps, provenance) and is meant to be called
by the executor on every node output; **that run-time invocation is not implemented yet** (no executor).

## Gates and tiers (architecture section 3, partly)
Every node type is registered with exactly one of a `policy_id` resolvable in `benchmarks.policy` or a library reason (a sentence); registration fails otherwise, and a node must restate its component's gate. A
gated component has an explicit `research_mode` (formal default). At validation the registry's own rules are applied (no re-implementation, `src/benchmarks/policy.py` untouched): `runner_status == "not_implemented"`
refuses formal; `policy.research_mode` removes exploratory under `QUANT_BENCHMARK_GATE=enforce`. Output tier: `formal > exploratory > library`; a policy-gated node makes a claim, a library node passes on the weakest
claim-bearing input tier, a library source is unclaimed; a formal node consuming an exploratory claim is refused. Interpretation to confirm: the weakest-tier rule applies to claim-bearing inputs only (read literally, every
data source would make all downstream nodes `library`). Run-time resolution immediately before each node (`find_record`, `evaluate`) and taint persistence are P25.06.01-02.

## Identity (OD-05 principle)
Four distinct fields: `dataset_hash`, `spec_hash` (computed here, `dag-v1:` + SHA-256 of the canonical spec without `name`/`notes`), `execution_fingerprint` (function defined in `identity.py`: spec hash, node id, input
artifact hashes, code revision, dependency versions, seed, research tier, policy version; every part changes it) and `artifact_hash`. `framework.ExperimentManager.spec_hash` is unchanged.

## Configuration validation (P25.02.01)
Built on the existing validators rather than beside them: `ml.param_schema.Setting`/`effective_params` (numbers, menus, model settings), `research.context.TICKER`, `utils.timeparse.parse_time`,
`research.contracts.FILL_CONVENTIONS`, `portfolio.nco.OBJECTIVES`. Stricter than the form validators on purpose: null and blank are refused, switches are JSON booleans, text is not stripped, unknown keys always refused.
Defaults are filled and recorded in the canonical config (0.0 and 0 are one value). The existing validators (`validate_params`, `validate_context`, `Config`, `route_schemas`, `PipelineSpec.from_dict`) keep
their behaviour and callers; they are not yet routed through this module (see limitations).

## Node-type table in this wave (13 components, none runnable)
`data.snapshot`, `data.ml_experiment_report`, `features.build`, `forecast.ml_neural` (policy `ml.forward_return.neural`), `forecast.factor_mlp`, `forecast.tsfm`, `forecast.distribution_neural`, `forecast.graph`
(policy not_implemented), `risk.historical`, `portfolio.construct`, `execution.simulate` (a simulator, no orders), `adapter.artifact_from_report`, `adapter.manifest_from_experiment`. Scenarios, GNN, hedging, neural SDE,
PINN and deep RL components, and wrappers binding `run()` to existing functions, are P25.01.04.

## Tests
`tests/test_experiment_dag.py`, `tests/test_experiment_config.py`, `tests/test_architecture.py::test_the_experiment_package_is_mapped_at_the_orchestration_layer_and_joins_no_cycle`.
