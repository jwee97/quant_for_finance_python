# Software-blocker reassessment after the dependency installs (Dec 24)

Environment: Python 3.13.18, numpy 2.5.3, pandas 3.0.5, scipy 1.18.1 (versions of every package: `docs/dependency_install_log.md`, `docs/dependency_compatibility.md`, `constraints-py313.txt`). Rule applied: a status changes only when the actual blocking condition is gone, and then at most to *Not started* or *Implemented — unverified*; an installed library is never the sole verification oracle and never makes a row Verified. Effect classes: **full** (blocker gone), **partial**, **feasibility** (the work can now be done, but no row condition changed), **oracle** (an independent reference for verification), **unchanged** (empirical/data/governance blocker remains).

| Row | Was | Dependency effect | Result |
|---|---|---|---|
| P29.7.03 wavelets (DWT/SWT/MODWT) | Blocked (dependency vs native decision) | PyWavelets 1.10.0 installed and approved: **full** for the blocker; **oracle** for DWT and SWT; only partial oracle for MODWT (pywt has none; a-trous SWT differs by 2^(-j/2) scaling and convention) | **Blocked -> Not started** (proposal `tracking/updates/fix_phase2_deps.json`, applied to the CSV). Causal vs non-causal boundary handling must be documented (non-causal extension leaks the future). |
| P29.9.05 Chronos/TimesFM zero-shot | Blocked (weights, package) | chronos-forecasting 3.0.0, timesfm 3.0.2 installed: **partial** (package part gone). Weights never downloaded | **Stays Blocked** (limitation text corrected). Needs recorded version/checksum/cutoff/contamination before any download; post-cutoff evaluation only. |
| P28.3.04 Model-X knockoffs | Not started | knockpy 1.3.5: **oracle** (not the implementation; row asks for an own equicorrelated/min-variance-reconstructability construction) | unchanged |
| P29.3.04 TVP-SV-VAR (own Gibbs) | Not started | PyMC 6.5.1 / NumPyro 0.23 / ArviZ 1.4 installed: **feasibility** and an **oracle** for posterior checks (row text "no PyMC/NumPyro installed" is obsolete; row still asks for an own sampler) | unchanged |
| P30.11.01 ADMM/proximal toolbox | Not started | cvxpy 1.10, OSQP 1.1.3, Clarabel 0.11.1, SCS 3.4: **oracle** (solutions of the constrained problems) | unchanged |
| P30.11.02 CMA-ES calibration | Not started | cma 4.6.0: **feasibility / reference** (row compares against scipy calibrations) | unchanged |
| P30.6.02-.05 Hull-White, swaptions/caplets, HJM, LMM | Not started | QuantLib 1.44.1: **oracle** (HullWhite, JamshidianSwaptionEngine, Gaussian1dSwaptionEngine, Black/BachelierCapFloorEngine present; the Python module has no LiborForwardModel, so P30.6.05 has no QuantLib oracle) | unchanged |
| P30.6.06 calibration to market vols | Blocked (no vol cube) | none | **unchanged** (empirical/data blocker; synthetic recovery only) |
| P30.7.01-.05 credit | Not started | QuantLib hazard/CDS engines (MidPointCdsEngine, PiecewiseFlatHazardRate): **oracle** for P30.7.02; none needed for others | unchanged |
| P30.9.01-.03 ADI, COS, Brownian-bridge QMC | Not started | QuantLib FdHestonVanillaEngine: **oracle** for P30.9.01; SciPy qmc exists; no COS reference library (analytical/Black-Scholes only) | unchanged |
| P28.8.03 simulation harness | Verified | none | unchanged |
| P24.09.01 columnar event store | Not started | pyarrow 27, DuckDB 2.0.1, Polars 2.2: **feasibility** | unchanged; real tick data absent (synthetic only; real order-book acquisition deferred) |
| P25.01.02-.04 DAG | In progress / Not started | networkx 3.7 already used; the open items are a manifest, an executor and component wrappers, not a library | unchanged |
| 5 PDF tests (`tests/test_fund_extraction.py`, `tests/test_fund_support.py`) | environmental failures | PyMuPDF **2.3 (MuPDF 1.28.7)**, pdfplumber 0.11.10 | **passed**: 25 passed in 1.53 s (re-run 2026-12-24, OMP/MKL/OPENBLAS=1). Installing the package verifies no fundamentals row. |
| DuckDB-gated tests (PitStore, research adapters; notes in S14.0.05 etc. say "duckdb not installed") | skipped | duckdb 2.0.1 | `tests/test_fund_pitstore.py test_research_adapters.py test_section5_fix5f.py test_fund_import_api.py`: 108 passed, 0 skipped. Row evidence text is historical; no status changed (independent verification is what is missing). |

## Torch/OpenMP failures that pass alone and fail in the suite (root cause)

Not reproducible as a crash here, but two real hazards were isolated:

1. **Five independent GNU OpenMP runtimes in one process** (`python scripts/openmp_runtimes.py`): `torch/lib/libgomp.so.1`, `scikit_learn.libs/libgomp-*.so`, `xgboost.libs/libgomp-*.so`, and the system `/usr/lib/x86_64-linux-gnu/libgomp.so.1` (lightgbm). They are all libgomp, not Intel libiomp, so `KMP_DUPLICATE_LIB_OK` does nothing for them and must not be used.
2. **libgomp is not fork-safe.** After torch has started its thread pool, a `fork()` child hangs in its first parallel region. Measured (torch 2.16, 4 cores): hangs with OMP_NUM_THREADS=4; **also hangs with OMP_NUM_THREADS=1 when MKL_NUM_THREADS=4**; completes only when OMP, MKL and OPENBLAS threads are all 1. `tests/conftest.py` defaults all of OMP/MKL/OPENBLAS/NUMEXPR to 4, so any fork-based child in a suite run (multiprocessing fork, ray, joblib loky is spawn-like and safe) after a torch test is exposed; run alone the same test does not fork after torch and passes.

Remedy (hygiene, no env hack): run the baseline with `python scripts/run_baseline.py --pin-env` (sets OMP/OPENBLAS/MKL=1) or use the `spawn` start method for child processes. Guard: `tests/test_dependency_hygiene.py` (forked child after torch completes with all three pinned; compat script finds no violated bound; constraints file pins the core versions; runtime listing is machine-readable). The three-pin finding is also in the docstring of `scripts/openmp_runtimes.py`.

Limits: the in-suite error was not captured in any stored log (`reports/baseline` has no OpenMP message), so the link between this hazard and the earlier suite failures is a diagnosis, not a reproduction.
