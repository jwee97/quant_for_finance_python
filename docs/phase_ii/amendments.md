# Phase II requirement amendment register

Phase II rows live in `tracking/phase_ii_requirements.csv`; their planning text is pinned to the merged source documents by `tests/test_phase2_consolidate.py` (committed CSV == merge). An amendment of a row's wording is therefore recorded HERE and in the row's `limitations`, with the superseded wording kept verbatim. The denominator (270 counted Phase II rows) and the row identity do not change. The original 474-row register has its own file, `docs/spec_amendments.md`.

## A2-001 — P24.14.01: the "explicit override logged" clause is superseded

- **Authority**: owner consolidated directive of 2026-12-23, Part B (licence gate): "remove/amend the P24.14.01 override"; OD-09 ("unknown = denied; unknown rights block redistribution/export"); the owner rule "an operator override must not manufacture missing redistribution rights".
- **Recorded**: 2026-12-24, by the gate-stage implementer (not independently verified).
- **Superseded wording (verbatim, from the acceptance criteria)**: "export of a flagged dataset needs explicit override logged."
- **Replacement wording**: "an export, bundle, publication or share of a dataset whose redistribution right is not an explicit, verified `yes` is REFUSED; no operator or configuration override can turn a missing right into a granted one. The only ways to resume are (a) a verified provider licence row (terms read, clause cited, reviewer recorded) or (b) a written grant from the rights holder recorded in the registry. A refusal is logged. Internal, non-exporting workflows are evaluated against their own operation (retention, internal research, transformation) and are not blocked by an unconfirmed redistribution right."
- **What did not change**: the rest of the acceptance criteria (each bundled `data/raw` file has a licence record; unknown licence is flagged `redistribution unknown` and listed in KNOWN_LIMITATIONS); the requirement text; the dependency P24.01.02; the row status.
- **Implementation consequence**: no override parameter exists in `src/dataplatform/gate.py`, `src/dataplatform/gate_stages.py` or `RawStore.export_bundle`; `tests/test_verify_phase2_gatestage.py` asserts it by signature inspection and by an adversarial call (an `override`/`force`/`reason` keyword is a `TypeError`).
- **Verification status**: NOT independently verified. Stage 4 of the staged enforcement (independent gate verification) must check this amendment against the code.
