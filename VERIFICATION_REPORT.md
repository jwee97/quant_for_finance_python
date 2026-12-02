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
