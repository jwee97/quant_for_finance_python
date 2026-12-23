# ADR-0008: Layer-2 Protocols implemented by higher-layer packages; new package `dataplatform` (OD-24)

Status: Accepted in principle (owner, 23 December); exact `LAYERS` diff in `PHASE_II_WAVE1_READINESS.md` section 5.

## Context

`DatasetVersions` and `BitemporalStore` live in `src/research` (layer 6). A layer-2 data platform cannot import them, and moving them is a refactor of rows that are Verified (S05.1.01, S05.1.02, S05.1.04, S05.1.13).

## Decision

* New pure-data and registry code goes into a new layer-2 package `dataplatform`: temporal contract types, provider registry, rights registry, raw store, schema versions, and the Protocols (`DatasetStore`, `AsOfReader`) that describe what the stores offer.
* `research` implements the Protocols with the existing, verified classes (no relocation, no behaviour change).
* `experiment` stays at layer 6 (merged); `rates` is layer 3 (ADR-0007).
* Safety rule against import cycles, derived from the import graph (not from intent): a new package may import at module level only packages that cannot reach the existing module-level cycle `alphalab, derivatives, distributional, equity, forecast, fundamentals, ml, models, portfolio, signals`. Today `marketdata` CAN reach it (through `derivatives`), so `dataplatform` must not import `marketdata`; `marketdata` may import `dataplatform`. A package on a new package's allowlist never imports it back.
* CP-05 (catalogue and lineage): the catalogue lists the single-parent chain and lineage is a multi-parent graph with code-hash edges; removing the catalogue-to-lineage edge must lose no lineage guarantee, shown by a test that reconstructs every lineage fact from the lineage store alone.

## Gate

The `LAYERS` edit and the first file of each package go in one commit, with `tests/test_architecture.py` extended by a test of the same shape as the existing `experiment` test and the simulation of the readiness document green.

## Status of the new packages (tip dbe4533)

`dataplatform: 2` is already in `LAYERS` (merged). Its module-level imports are `utils` and `data` only; `marketdata` and `instruments` are imported lazily inside functions, so the module-level cycle is unchanged (checked by `scripts/phase2_readiness.py`, which also shows that a module-level `marketdata` import would join the cycle). Because of the lazy imports `dataplatform` does belong to the much larger deferred-import cycle; that is recorded and unchanged. Only `rates` (layer 3, ADR-0007) still needs a `LAYERS` entry; the exact diff is generated in the readiness document.
