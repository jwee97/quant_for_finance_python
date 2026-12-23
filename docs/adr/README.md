# Architecture decision records (Phase II)

Each record states one decision taken by the owner on 23 December (the Phase II owner decision record, `CLAUDE.md`), the design that follows from it, what was rejected, and the checks that must pass before the decision may be implemented. A record is "Accepted in principle" when the owner approved the direction and the implementation is still gated; nothing here marks any requirement Verified, and no record authorises a change to verified code without migration and regression evidence.

| Record | Decision | Owner decision | Gate before implementation |
|---|---|---|---|
| [ADR-0001](ADR-0001-temporal-contract.md) | Canonical temporal contract with documented bridge adapters | OD-01 | contract module and tests before any adapter; no change to verified S05 code |
| [ADR-0002](ADR-0002-immutable-raw-store.md) | Parallel immutable raw store; `MarketStore` stays the operational view | OD-02 | fixture-based migration tests before any `MarketStore` schema change |
| [ADR-0003](ADR-0003-dataset-and-experiment-identity.md) | Four separate hashes; versioned `spec_hash` | OD-05 (principle approved; exact change gated) | owner approval of the complete proposal in `PHASE_II_WAVE1_READINESS.md` section 2 |
| [ADR-0004](ADR-0004-orchestration.md) | Native in-repo experiment DAG | OD-06 | already merged for the specification side (`src/experiment`) |
| [ADR-0005](ADR-0005-data-rights-registry.md) | Dataset-level rights registry; unknown is denied | OD-09 | registry and gate before any export or publication path is guarded |
| [ADR-0006](ADR-0006-columnar-storage.md) | pyarrow/Parquet only | OD-13 | none beyond the existing dependency |
| [ADR-0007](ADR-0007-rates-package.md) | New layer-3 `rates` package | OD-15 | exact `LAYERS` diff approved with the first file |
| [ADR-0008](ADR-0008-package-placement.md) | Layer-2 Protocols implemented by higher-layer packages; new package `dataplatform` | OD-24 | exact `LAYERS` diff approved with the first file; cycle simulation green |
| [ADR-0009](ADR-0009-baseline-policies.md) | Identity separation (implemented, unverified) and a PROPOSAL for baseline-forecaster policy entries | OD-05 / consolidated directive | policy-registry task is separate and serialised; `policy.py` untouched here |
| [ADR-0010](ADR-0010-tier-inheritance-operator-floor.md) | Weakest-tier inheritance for claim-bearing inputs; separate verdict fields; cache keyed on the effective policy | consolidated directive Part B | implemented, unverified; independent verification |
