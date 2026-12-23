# Baseline failures caused by the environment

Tests that fail on this machine because an optional dependency is not installed. They are listed so that a clean full run can be told apart from a run with a real defect; they are **not** hidden. `scripts/run_baseline.py --report` reads the same list from `reports/baseline/known_environmental.json` (every entry carries a reason and evidence) and shows these tests as `known-environmental`, never as passed.

Environment of the baseline: Python 3.13.18, numpy 2.5.3, pandas 3.0.5, scipy 1.18.1, torch 2.16.0, gymnasium 1.4.0 (stable-baselines3 and sb3-contrib 2.9.2 are importable and the SB3 tests run), pytest 9.1.1.

| Test | Missing | Evidence | Can it be installed under the owner decisions? |
|---|---|---|---|
| `tests/test_fund_extraction.py::test_ocr_is_tried_only_for_pages_without_a_text_layer_and_unavailable_ocr_is_said_only_then` | `pymupdf` (the fixture `tests/fixtures/real_like.py` imports it to draw a PDF) | `ModuleNotFoundError: No module named 'pymupdf'` | Not covered by OD-12/OD-13. `pymupdf` is declared only in the optional extra `fundamentals-extras` (pyproject.toml, requirements-fundamentals-extras.txt). It is AGPL-licensed: an owner decision on adding it (and on the licence) is needed. Not installed. |
| `tests/test_fund_support.py::test_the_stored_runs_show_synthetic_evidence_only_and_no_format_is_demonstrated_on_real_filings` | `pymupdf` | `src/fundamentals/importer/support.py` reports `pdf_text` as `blocked` (`blocked_by: ['pymupdf']`); the test expects `demonstrated_on_synthetic_only` | as above |
| `tests/test_fund_support.py::test_five_verified_heldout_real_filings_are_needed_to_call_a_format_demonstrated[True-5-demonstrated_on_real_filings]` | `pymupdf` | `blocked` instead of `demonstrated_on_real_filings` | as above |
| `tests/test_fund_support.py::test_five_verified_heldout_real_filings_are_needed_to_call_a_format_demonstrated[True-4-demonstrated_on_synthetic_only]` | `pymupdf` | `blocked` instead of `demonstrated_on_synthetic_only` | as above |
| `tests/test_fund_support.py::test_five_verified_heldout_real_filings_are_needed_to_call_a_format_demonstrated[False-8-demonstrated_on_synthetic_only]` | `pymupdf` | `blocked` instead of `demonstrated_on_synthetic_only` | as above |

Also unavailable here, and not the cause of any failure in the 7824925 baseline: `tesseract` (OCR executable), `docling` and `streamlit`; tests that need them skip, or the support matrix reports the format `blocked`. No pretrained model weights are downloaded (no model-hub access is authorised): the Chronos and TimesFM tests replace the pretrained pipeline with a stub and need only the benchmark ladder, which they now record.

Not environmental, although they looked it: `test_deep_models` (6), `test_gradient_diagnostics_families` sb3 (2) and the recovery/causal/bundle/isolation families (lstm, gcn, ppo, ae, nbeats, ...) failed because the benchmark gate (default `enforce`, S14.0.27) found no recorded ladder for the data they train on; the fixes are the `recorded_benchmark_ladder` / `benchmark_ladder` fixtures in those tests (the gate stays on).

## Resolution (Dec 23, owner directive: PyMuPDF approved)

`pymupdf` 1.28.x (import `pymupdf`/`fitz`, MuPDF 1.28.7) was installed with `pip install pymupdf` under the consolidated owner directive (Part D, section 22). The five tests above were re-run: `python -m pytest tests/test_fund_extraction.py tests/test_fund_support.py -q -o addopts=""` -> 25 passed in 10.21 s (Python 3.13.18). `reports/baseline/known_environmental.json` is now empty. Installing the dependency does not verify any requirement; the fundamentals rows keep their own verification status. `tesseract`, `docling` and `streamlit` remain unavailable (not the cause of any baseline failure).
