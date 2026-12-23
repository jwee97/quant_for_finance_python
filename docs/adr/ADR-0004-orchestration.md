# ADR-0004: Native in-repo experiment DAG (OD-06)

Status: Accepted (owner, 23 December); the specification side is merged (`src/experiment`, layer 6, rows P25.01.01/.02.01 Implemented - unverified, `docs/experiment_dag.md`).

## Decision

The orchestrator is a small in-repo DAG (cycle detection, Kahn levels, typed ports, per-node policy gating). No Airflow, Prefect or Dagster. Determinism claims are limited to the backends that are tested (the executor rows P25.04.* will name them); a claim about a backend that is not exercised by a test is not made.

## Why

Single-host research; an external engine would add a second source of lineage truth (audit S25 row 24) and a dependency tree that the owner declined. `networkx` is used only as an independent oracle in tests (`pytest.importorskip("networkx")`); it is imported by `src/fundamentals/lab/graph.py` but is NOT declared in `pyproject.toml` or `requirements.txt` (finding, readiness section 6).

## Consequences

Policy enforcement happens inside each node (`PHASE_II_ARCHITECTURE.md` section 3); the DAG is not a bypass of the benchmark registry. The cache key is the execution fingerprint of ADR-0003.
