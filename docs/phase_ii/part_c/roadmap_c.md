# Roadmap for Sections 30 and 31 (part C)

Dependency order is from the `depends_on` column of `requirements_c.csv`. Cross-part dependencies (Section 24 data, Section 25 orchestration, benchmark gates) are listed as "X:" notes because part A and B IDs were not visible
when this was written; the consolidation step must convert them to real IDs.

## Workstreams

| WS | Content | Rows | Safe to run in parallel with |
|---|---|---|---|
| WS-C0 | Process gates: model dossier checker, reference registry (P30.12.01-02) | 2 | all (do first, small) |
| WS-C1 | Stochastic processes, short-rate, HW, HJM, LMM, swaptions (P30.1.*, P30.6.*) | 7 | WS-C2, C5 |
| WS-C2 | Control, games (P30.2.*, P30.5.*) | 6 | WS-C1, C4, C5 |
| WS-C3 | Credit and exotics (P30.7.*, P30.8.*, P30.1.03) | 11 | C2, C4, C5 (C3 credit waits for C1 hazard/CIR) |
| WS-C4 | Numerical pricing, rare events, optimisation (P30.3.*, P30.9.*-P30.11.*) | 12 | C1, C2, C5 |
| WS-C5 | Viz framework (P31.1.*) | 7 | all maths workstreams |
| WS-C6 | Viz panels (P31.2-P31.13) | 13 | after P31.1.01/.02/.03 land |

Shared files (registry, `mathlib_api.py`, `blocks.js`, `options_lab_api.py`) must be touched only through the marked `slot:` lines of `WORKSTREAM_BRIEF.md`; tracker updates travel as `tracking/updates/*.json` for the ORIGINAL tracker and
as phase-II update files for `scripts/phase2_tracker.py apply`.

## Dependency-ordered sequence

Wave 0 (no dependencies, immediately parallel): P30.12.01, P30.12.02, P31.1.01, P30.1.01, P30.2.01, P30.3.03, P30.6.01 (pointer: S18.0.28), P30.10.01, P30.11.01, P30.8.01, P30.8.02, P30.7.01, P30.9.02, P30.9.03.
Wave 1: P31.1.02, P31.1.03 (needs P31.1.01), P30.6.02 (needs P30.6.01), P30.3.01, P30.2.02, P30.5.01 (needs P30.2.01), P30.9.01, P30.10.02, P30.7.02, P30.8.05 (needs P30.8.01).
Wave 2: P31.1.04-.07, P31.2.01, P31.3.01, P31.4.01, P31.5.01, P31.6.01 (all need P31.1.01 and P31.1.03 for the proof), P30.6.03 (needs P30.6.02), P30.3.02, P30.5.02, P30.2.03, P30.7.03, P30.7.05, P30.8.03, P30.8.04.
Wave 3: P31.5.02, P31.7.01, P31.8.01, P31.9.01, P31.10.01, P31.11.01, P31.12.01, P31.13.01 (needs P30.2.01 and the framework), P30.6.04, P30.6.05, P30.7.04, P30.10.03, P30.10.04, P30.11.02, P30.1.02, P30.1.03.
Blocked/never before data: P30.6.06 (vol-cube data), any empirical calibration.

Original rows that Section 30 depends on and that must be finished by their own remediation queue first (not duplicated here): S17.1.04, S17.7.09/10 (verify before extending), S17.7.06-08 (MFG/MFC/strategic execution: implement under the original IDs; P30.5.* games may reuse their solvers),
S17.8.01 (multivariate EVT), S16.0.28 (pricing validation) and S18.0.28 (rates in the portfolio lab).

## Priority rationale

P0: gates that make everything else checkable (dossier checker, viz schema, fail-closed origin badge, genuine-calculation proof). P1: connect what exists (control, short-rate), verify before extending (American unification, rare-event diagnostics),
and the visual panels that cost little. P2/P3: new models in order of financial relevance to the platform (rates and credit exposure, exotics) and verification cost (heavy: LMM, SLV, BSDE last).

## Design decisions needing the owner (also in the final report)

* D1: Are P30.5 differential games new scope or part of S17.7.08 (strategic execution)? Chosen here: new scope for generic LQ games, execution game as an application that reuses S17.7.08 solvers.
* D2: Where do core rate models live? Options: keep in `assets` (layer 6), or create `src/rates` at layer 3 with the `assets` module re-exporting. Recommend the second; needs the owner to approve a new package and layer entry in `scripts/check_architecture.py`.
* D3: Whether S17.7.06-08 are to be implemented at all in Phase II. They are in the original denominator and remain there.
* D4: Which reference list policy: references marked UNVERIFIED must be verified at implementation time (P30.12.02).
* D5: Data source for rates/credit volatility (Blocked rows): ask the owner whether to ingest a licensed quote set or keep synthetic-only.
* D6: Merge S31 framework rows into S22.0.13/14 as acceptance criteria (zero overlap) or keep as new counted rows (current choice, with explicit `new_scope_over_original`).
* D7: Whether `hypothesis` is permitted as a test dependency for property-based tests (S21.0.01 evaluated it; confirm it is installed).
