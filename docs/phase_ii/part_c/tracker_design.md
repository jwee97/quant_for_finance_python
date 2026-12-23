# Tracker design: tracking/phase_ii_requirements.csv and scripts/phase2_tracker.py

Implemented in this branch: `scripts/phase2_tracker.py` and `tests/test_phase2_tracker.py` (6 tests, passing). The CSV and the rendering `PHASE_II_IMPLEMENTATION_TRACKER.md` are created at consolidation by importing the part fragments.

## Denominator

Separate from the 474 rows. Counted rows = rows whose status is not `Covered by original`. A requirement that duplicates an original ID is a pointer row: status `Covered by original`, `overlaps_original` lists the original IDs, never counted,
never verifiable here (verify the original row). A counted row that overlaps an original must record `new_scope_over_original: <reason>` in its text or limitations; the checker enforces it.

## Columns

Planning (16, exactly the fragment format): `id, section, subsection, text, acceptance_criteria, classification, overlaps_original, existing_modules, existing_tests, depends_on, references, verification_methods, data_requirements, workstream, priority, status`.
Tracking (12): the eight verification layers `backend, api, ui, unit_test, integration_test, numerical, empirical, docs` plus `files, tests, evidence, limitations`. List cells use `;` for ids, `,` for file paths.

## Commands

`import FILE.csv` (merge a part fragment: new ids added, manual columns kept, a changed planning cell is reported in `limitations` as "re-review"); `summary`; `check`; `set ID STATUS [...]` (refuses Verified); `apply FILE.json [--allow-verified]` (same JSON
shape as `tracker.py apply`; `match` is a regex on the id or text; refuses to verify a covered row); `render`.

## Verified rules (same as scripts/tracker.py)

Verified / Existing - verified need all eight layers `yes` or `n/a` (reason in limitations), non-empty evidence naming a command and result, non-empty tests, and every `files`/`tests` path must exist. Only an independent verification pass may
use `--allow-verified`. Additional Phase II checks: unique ids of form `P<section>.<sub>.<nn>`; classification in the seven allowed values; priority P0-P3 on counted rows; `depends_on` and `overlaps_original` resolve (the latter against
`tracking/requirements.csv`, read only); Blocked needs a reason.

## Isolation guarantees

The tool never opens `tracking/requirements.csv` for writing (a test asserts the source has no write call and that file hashes are unchanged after import/render); `python scripts/tracker.py check` stays at 0 problems (verified: 0 problem(s) in 474 rows).

## Consolidation steps

1. `python scripts/phase2_tracker.py import docs/phase_ii/part_a/requirements_a.csv` (and part B, part C `requirements_c.csv`); resolve duplicate ids between parts and cross-part `depends_on`.
2. `python scripts/phase2_tracker.py check` and `render`; commit CSV and tracker md.
3. Convert BLOCKED_DATA_OR_DEPENDENCY rows to status `Blocked` with the reason (the import keeps 'Not started').
4. Add the phase2 tests and tracker to the staleness guards if the owner wants them in the baseline (decision for the owner).

Dry-run of the part C import into a scratch location: 71 rows imported (58 counted, 13 covered), `check` 0 problems, `render` ok.
