# WORKSTREAM_BRIEF — how a parallel workstream works in this repository

You are one of several specialised workstreams working **in parallel, each in its own git worktree**, on `MASTER_SPEC.md`. Read, in order: `CLAUDE.md` (owner's permanent instructions: authoritative),
`MASTER_SPEC.md` (your sections), `AUDIT_REPORT.md`, `KNOWN_LIMITATIONS.md`, `docs/sequential_evidence.md` and the **reference vertical slice** you must imitate: `src/validation/sequential.py`,
`sequential_sim.py`, `src/webapp/sequential_api.py`, `src/webapp/static/evidence_sequential.js`, `tests/test_sequential_evidence*.py`, `tests/test_webapp_sequential_evidence_browser.py`.

## Non-negotiable standards (from the owner)
Extend before adding: inspect what already exists (the audit lists candidates; verify them, do not duplicate). Mathematical correctness over speed; research validity over attractive results. No placeholders, no
fabricated data/results/references (verify every bibliographic detail with WebSearch before writing it down; write "not verified" otherwise), no weakened tests, no hidden limitations. Point-in-time: a quantity at
time t uses information available at t (tests must rewrite the future to prove it); filtered ≠ smoothed. Distinguish synthetic, historical, replicated and prospective evidence in code, API payloads, UI and docs.
Prediction ≠ causation. The protected test/forward segments of ML experiments are read only through evaluation plans; endpoints read train/validation only.

## What "done" means for each requirement (a vertical slice)
1. Backend in a **new module** (or an extension of an existing one without changing its behaviour) with docstrings stating assumptions, formulas and references.
2. Tests, written against analytical benchmarks / known solutions / limiting cases / parameter recovery / invalid inputs / extreme values / reproducibility (seeded) / PSD or constraint checks where relevant /
   finite-difference or quadrature identities where relevant. Statistical guarantees are checked by simulation through Wilson intervals (see `tests/test_sequential_evidence.py::_ok`).
3. An API part (new file `src/webapp/<name>_api.py`, class with `get_routes()`/`post_routes()`, strict validated bodies, replies through `common.envelope` + `payload.clean`, no NaN in JSON, sources labelled
   `platform`/`user_file`/`simulated`). Capped sizes so a request answers in seconds; anything longer must be a job (`app.submit_task`).
4. UI: integrate into an **existing workspace** (find the page that fits; mount a card through a small hook in that page's script as `evidence.js` does) or, if the spec names a lab that does not exist, a
   new card on the nearest existing page. New script file `src/webapp/static/<name>.js`. Charts via the platform's `C.line`/`Q.chartCard`/ECharts helpers; every control works; loading/empty/error/partial states;
   assumptions and references displayed beside results; synthetic demonstrations labelled as such.
5. Browser test (Playwright/Chromium is installed; copy the fixture pattern from `tests/test_webapp_sequential_evidence_browser.py`).
6. Documentation `docs/<name>.md` (math, assumptions, limitations, references actually verified) and a row in `RESEARCH_REGISTRY.md` for every paper used (verified/not verified; "implemented from the paper's formulas,
   not replicated" unless you really reproduced published numbers).
7. Tracker update (below). Do **not** claim *Verified*: implementers set *Implemented — unverified*; an independent pass later verifies.

## Shared files: slots (do not edit anything else shared)
Only these shared lines may be edited, and only your own slot (replace the marker line `# slot:<yours>` / `<!-- slot:<yours> -->`; keep the blank lines around it):
* `src/webapp/api.py`: `# slot:<yours>` → e.g. `from .covariance_api import CovarianceApi; extra_parts.append(CovarianceApi(self, ml))`
* `src/webapp/server.py`: `# slot:<yours>` → `FILES.update({"covariance_lab.js": JS})`
* `src/webapp/static/index.html`: `<!-- slot:<yours> -->` → `<script src="/static/covariance_lab.js"></script>`
* the one existing page script you hook into (e.g. `regime.js`), with a minimal, behaviour-preserving edit. Two workstreams must not hook the same page: if the page you need is another workstream's, mount your card
  on a different page and say so in your report.
Never edit `tracking/requirements.csv`, `IMPLEMENTATION_TRACKER.md`, `CLAUDE.md`, `MASTER_SPEC.md`, other workstreams' files or any existing test (unless a test legitimately encodes a changed contract: then explain).
New dependencies: none unless already installed and justified (`pip list`); no network installs.

## Tracker updates
Write `tracking/updates/<yourname>.json`: a list of `{"section": "S08", "match": "<regex matching the start of the requirement text in tracking/requirements.csv>", "status": "Implemented — unverified" | "In progress" | "Blocked",
"files": [...], "tests": [...], "evidence": "<command and its result>", "limitations": "<what is not done / assumptions>", "references": "RESEARCH_REGISTRY.md R..", "layers": {"backend":"yes","api":"yes","ui":"yes","unit_test":"yes",
"integration_test":"yes","numerical":"yes","empirical":"n/a","docs":"yes"}}`. Test it: `python scripts/tracker.py apply tracking/updates/<yourname>.json` then `git checkout tracking/requirements.csv` (the lead applies it after
merging). Cover **every** bullet of your sections, including honest `Not started`/`Blocked` entries with the reason (use status "Blocked" only for genuine data/dependency blocks, say what is missing).

## Running tests
Fast and targeted: `python -m pytest <your files> -q -p no:cacheprovider -o addopts=""` (a background baseline of the whole suite uses CPU; do not run the whole suite). Run neighbouring existing tests for any
existing file you touched. Commit in logical, reversible commits on your worktree branch with message trailers:
`Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>` and `Claude-Session: https://claude.ai/code/session_01DSSeu1FozHnuA5rm1CsBZd`. Do not push; do not merge; do not open PRs.

## Report back (your final message)
Branch name and last commit; files added/changed; tests run with exact counts; every requirement ID-level outcome; what was **not** done and why; numerical findings worth knowing (including any failure of an expectation:
report it, do not hide it); anything you could not verify (references, data). Keep it factual and under ~500 words.
