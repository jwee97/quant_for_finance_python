# ADR-0003: Four separate identities and a versioned `spec_hash` (OD-05)

Status: Principle approved by the owner (23 December). The exact change to `framework.ExperimentManager.spec_hash` is NOT approved: the owner required the complete original proposal first. That proposal is `PHASE_II_WAVE1_READINESS.md` section 2; this record summarises it and is superseded by it on any difference.

## Context

`ExperimentManager.spec_hash` hashes the strategy specification together with `data_key = bundle.name|shape|first date|last date|data_version`. For a bundle without an underlying `MarketData`, `data_version` is `name-shape-digest`, where the digest is the sum of `hash_pandas_object` over the LAST 250 PRICE ROWS only (`src/framework/data.py::MarketBundle.as_market`). An older price, a restated high/low/volume value, a different macro series, a changed investable mask or a changed release lag leaves the key unchanged, and a stored run is then reused as if it had been computed on the new data. The reuse test also ignores code revision, dependency versions and the benchmark-policy version.

## Decision

* Four hashes with four meanings, never merged: `dataset_hash` (canonical contents and schema of the inputs), `spec_hash` (canonical specification only, no data), `execution_fingerprint` (spec hash, dataset hashes, config fingerprint, code revision, dependency versions, seeds, research tier, policy version), `artifact_hash` (content of a produced artifact). `src/experiment/identity.py` already defines the field names and the fingerprint function for the DAG.
* `spec_hash` is versioned: v1 (the current definition) is kept for every stored run and is never rewritten; v2 is written for new runs next to v1. Reuse of a stored run is decided by the v2 execution fingerprint only; a v1 row is never served as a cache hit to a v2 request.
* The trial count for the deflated Sharpe ratio keeps counting v1 and v2 hashes as separate trials (it can over-count, never under-count).

## Alternatives rejected

Migrating stored runs to v2 (OD-05 option b): the data contents of stored v1 runs are unknown, so a v2 identifier cannot be computed honestly.

## Gate

Stage 0 (additive columns and dual write, behaviour unchanged) may be proposed only after the owner approves the complete proposal. Stage 1 (the reuse decision switches to v2 behind a flag) needs the mutation tests of the proposal and independent verification.
