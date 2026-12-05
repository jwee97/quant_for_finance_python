# VERIFICATION_REPORT

State: session 2. **No independent verification pass (specification §25) has completed yet; no requirement is marked Verified.** Everything below is the implementer's own evidence. Section 6's 20 rows are *Implemented — unverified* pending the adversarial pass.

## Commands executed and results
| Command | Result |
|---|---|
| `python -m pytest tests/test_sequential_evidence.py -q -o addopts=""` | 39 passed (analytical identities, predictability, Ville/coverage/FDR/type-I simulations, invalid inputs, violated assumptions) |
| `python -m pytest tests/test_sequential_evidence_api.py -q -o addopts=""` | 15 passed (validation, protected segments refused, real prospective ledger with 60 settled and 15 replayed commitments, simulations capped and reproducible) |
| `python -m pytest tests/test_webapp_sequential_evidence_browser.py -q -o addopts=""` | 7 passed (Chromium: every mode runs from its controls, errors shown on the page, assumptions displayed, only train/validation offered) |
| combined run of the three files | 61 passed in 33.6 s |
| `python scripts/run_sequential_simulations.py` | wrote `reports/sequential_simulations.json` in 12.4 s (seed 2026) |
| `python scripts/tracker.py check` | 0 problems in 474 rows |
| earlier in this branch (previous assignment, still current): allocation/FX/ML API/browser/research suites | 430 + 69 tests passed (commits e8613ad, 4123a1c) |

## Baseline of the existing suite
`python -m pytest tests -q -p no:cacheprovider -n 4 -o addopts=""` → `reports/baseline/pytest_baseline_full.log`. It was started before any change to `src/` in this session and was **still running** when this report was
written (about half of the progress dots, no failure marker so far). Because source files were edited while it ran, treat it as a run on a tree that changed under it; any failure it reports must be re-run alone before being
attributed to either side. The log committed with this report is an **in-progress snapshot** (about 56% of the progress dots, no failure marker, run still going at commit time); the final result is to be appended here by the next session by re-running or reading `reports/baseline/pytest_baseline_full.log`.

## What the evidence supports
* The sequential methods behave as their guarantees say under their assumptions (peeking: t-test 40.4% false positives, e-process 2.6%, confidence sequence 0%; ES/VaR e-backtests type I 1.7–3.0%, power 96–98% at a 20% volatility understatement) and as documented when assumptions fail (AR(1) 21.7%; clipped skewed series 96%).
* Online FDR: LORD++/SAFFRON at 0.059 (s.e. 0.002) for α = 0.1 on independent streams; SAFFRON 0.109 (s.e. 0.015) on correlated streams (independence assumption fails; not distinguishable from nominal); e-LOND valid and conservative.
## What it does not support
* Any statement about a market, a strategy or alpha: the simulations are synthetic and the only ledger exercised was simulated.
* Verification of rows other than section 6: 69 rows are "Existing — unverified"; 384 are "Not started".

## Baseline of the pre-existing suite (resumable runner), session 2 log
* `python scripts/run_baseline.py --chunk-size 12 --workers 2` (results in `reports/baseline/status.csv`, per-chunk logs in `reports/baseline/chunks/`; `--report` prints totals). Totals are whatever `--report` prints at the time; at the time of writing 35 of the chunks were recorded with 0 failures, and the run was still in progress.
* **One failure, attributed (not a regression):** chunk 029 (default xdist distribution) failed `tests/test_ml_statistical_cli.py::test_diagnostics_print_three_sharpe_intervals_matched_benchmarks_and_the_policy_items` ("no policy item is read: no policy is adopted"). The test depends on the policy adopted by an earlier test of the same module through a module-scoped fixture; under xdist's default `load` distribution the tests of one module can land on different workers, each with its own fixture. The file is untouched by this work (last change: commit a2b6d2f), and the file passes (4 passed) when run in one process. The runner now passes `--dist loadfile` so a module stays on one worker; the first failing log is kept at `reports/baseline/failed_first_runs/029_default_dist.txt` and chunk 029 was re-run under `loadfile`. Chunks run before this change used the default distribution and passed.
* **Pre-existing failures, attributed against commit 4123a1c (the start of this work), run in a clean worktree of that commit:**
  * `tests/test_webapp_models_browser.py::test_the_fit_ranks_the_models_draws_the_smiles_and_says_what_it_fitted` fails there and here: the provenance label of a fit to a simulated chain reads "Synthetic" where the test expects "Simulated: a model" or "Mixed sources" (assertion at line 61). Not caused by this work; the label vocabulary and the test disagree.
  * `tests/test_webapp_ml_models_browser.py::test_every_setting_of_a_model_is_on_the_form_and_a_form_left_alone_sends_no_setting_at_all` fails there and here ("the form posted nothing", line 211).
  Both are recorded as known failing tests of the pre-existing suite (not fixed, not weakened, not hidden).
* **Load-sensitive:** `tests/test_webapp_covariance_browser.py::test_a_method_that_needs_more_assets_is_refused_on_the_page_not_swallowed` failed once in a baseline chunk (second banner text read before it updated) and passes alone (1 passed, 40 s). Also seen intermittently under load: the Network card's supply-chain test (fixed by the network fixer's change of the banner class) and a Regime Lab card timeout (guard added in regime.js; 3 + 2 clean runs after).
* **Further browser failures in later chunks (048, 049), all load-sensitive, none reproducible in isolation on a quiet machine:** `test_webapp_research_browser.py::test_a_network_trained_in_the_page_shows_its_epochs_live_and_is_kept_in_the_training_history` (job still "running" when read), `test_webapp_training_browser.py::test_the_gradient_views_survive_a_reload`, `...::test_a_run_without_diagnostics_says_so_instead_of_drawing_empty_charts` and `test_webapp_workspaces_browser.py::test_a_form_that_cannot_run_is_not_sent`. Chunk 048 took 18 minutes (machine shared with up to five agents). Run alone, the first, second and fourth pass (3 passed); the third failed in one batched isolated run (loaded machine) and then passed twice alone (8.5 s each) and at commit 4123a1c (10.7 s). That test waits for any `.hint` element, which also matches the page's "Reading the gradient diagnostics…" loading hint, so it is racy by construction. These failures remain in `reports/baseline/status.csv` as recorded; chunks 045-049 should be re-run on a quiet machine for a clean total before any "baseline green" statement is made.
