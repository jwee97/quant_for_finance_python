# ADR-0007: New layer-3 `rates` package (OD-15)

Status: Accepted in principle (owner, 23 December); the exact `LAYERS` diff is generated in `PHASE_II_WAVE1_READINESS.md` section 5 and must be approved with the first file.

## Context

`assets/short_rate.py` (Vasicek, CIR) is in `assets`, layer 6. Hull-White and HJM need a discount callable and must not import `swaps` (layer 4); a layer-6 home would force layer-3 and layer-4 users to import upward.

## Decision

A new package `src/rates` at layer 3. It takes a discount-factor callable or Protocol; `swaps` supplies the adapter. Vasicek and CIR are reused, not rewritten: `assets/short_rate.py` re-exports from `rates` (a re-export does not change behaviour; regression test on the existing outputs). Module-level imports of `rates` are limited to `utils, references, numerics, probability, stats, econometrics, control`. None of them reaches the existing module-level cycle, so the cycle is not joined (simulation in the readiness document). A layer-3 package that imports `derivatives`, `models`, `equity`, `forecast` or `signals` at module level WOULD join the cycle (negative control in the same simulation) and is forbidden; use a deferred import or a Protocol.

## Consequences

`rates` is Wave 7 work (P30.6.*); Wave 1 only prepares the `LAYERS` entry. No existing import changes in Wave 1.
