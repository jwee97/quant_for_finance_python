# Dependency install log (owner directive Part D, Dec 23)

Environment: Python 3.13.18, linux; numpy 2.5.3, scipy 1.18.1, pandas 3.0.5, pyarrow 27.0.0, duckdb 2.0.1, torch 2.16.0 (CPU), hypothesis 6.177.1, networkx 3.7, pymupdf installed beforehand. `pip freeze` had 168 lines before batch 1 and 260 lines after batch 10; none of numpy, scipy, pandas, pyarrow, torch, scikit-learn, statsmodels or matplotlib changed version in any batch (the test `test_numpy_pandas_scipy_torch_were_not_changed_by_the_installs` and `reports/dependency_environment.json` record the final versions).

No model weights were downloaded, no model-hub call was made (`HF_HUB_OFFLINE=1` for batch 10 and its regression run; no `~/.cache/huggingface` directory exists), no market data was downloaded, nothing paid was used, and `src/` was not changed.

## Procedure per package and per batch

1. `pip freeze > freeze_before_<batch>.txt` (a restore point).
2. `pip index versions <pkg>` (what the index offers) and `pip install --dry-run --report <file> <pkg>` (what the resolver would install on Python 3.13 with the installed numpy 2.5 / pandas 3 / scipy 1.18). A package whose dry run would change an installed version of numpy, pandas, scipy, torch, scikit-learn, statsmodels, pyarrow, matplotlib, arch, hmmlearn, lightgbm, xgboost, networkx, joblib, pydantic, sympy, duckdb, hypothesis, pytest or pymupdf is NOT installed in the main environment.
3. `pip install <the batch's installable packages>` (one command per batch; the script falls back to one command per package if the batch fails; it never was needed).
4. `python -c 'import <module>; print(version)'` per package, then `pip check`.
5. The regression subset on a clean checkout of the branch tip (single process): `OMP_NUM_THREADS=1 PYTHONHASHSEED=0 python -m pytest tests/test_architecture.py tests/test_engineering_docs.py tests/test_time_parse_guard.py tests/test_phase2_readiness.py tests/test_baseline_fix_guards.py tests/test_dataplatform_identity.py tests/test_experiment_dag.py tests/test_covariance_exact.py tests/test_portfolio_allocators.py tests/test_dataplatform_rawstore.py -q -o addopts='' -p no:cacheprovider`.

Baseline before batch 1: the five directive files: 159 passed (2 m 13 s); with the five nearby files: 331 passed (3 m 38 s). `pip check` before batch 1: `torch 2.16.0 has requirement nvidia-nccl-cu13==2.32.3; platform_system == "Linux", but you have nvidia-nccl-cu13 2.32.7.` (pre-existing).

**Expected failures in every batch.** Two tests of `tests/test_engineering_docs.py` compare the committed dependency report and the architecture document with the installed environment (`test_the_committed_dependency_report_matches_the_script_for_everything_that_is_not_a_timing`, `test_the_architecture_and_dependency_numbers_in_the_document_are_the_ones_the_scripts_compute_now`). They fail as soon as any specification package is installed, because the documents describe the old environment. This is the staleness guard doing its job; it is cleared by regenerating the report (`python scripts/engineering_dependencies.py`) and updating the count sentence in `docs/engineering_architecture.md`, which is part of this work, and the final run below is fully green. Every other test passed in every batch (329 of 331), apart from the one flake in batch 5.

## Batch 1 (research infrastructure)

* Requested: pydantic, polars, joblib, sympy.
* Installed by this batch: polars. Already installed before: pydantic, joblib, sympy. Blocked by the dry run (would change a protected package): none.
* Command: `pip install polars`
* Versions before -> after, new distributions (including dependencies): polars 2.2.0, polars-runtime-32 2.2.0. Changed existing distributions (as reported by the script): none.
* `pip check` after: torch 2.16.0 has requirement nvidia-nccl-cu13==2.32.3; platform_system == "Linux", but you have nvidia-nccl-cu13 2.32.7.
* Regression subset: 329 passed, 2 expected-stale documentation tests.

## Batch 2 (numerical / optimisation)

* Requested: cvxpy, osqp, clarabel, scs, cma, POT.
* Installed by this batch: cvxpy, osqp, clarabel, scs, cma, POT. Already installed before: none. Blocked by the dry run (would change a protected package): none.
* Command: `pip install cvxpy osqp clarabel scs cma POT`
* Versions before -> after, new distributions (including dependencies): clarabel 0.11.1, cma 4.6.0, cvxpy 1.10.0, highspy 1.16.1, osqp 1.1.3, pot 0.9.7.post1, qdldl 0.1.9.post1, scs 3.4.0, sparsediffpy 0.10.0. Changed existing distributions (as reported by the script): none.
* `pip check` after: torch 2.16.0 has requirement nvidia-nccl-cu13==2.32.3; platform_system == "Linux", but you have nvidia-nccl-cu13 2.32.7.
* Regression subset: 329 passed, 2 expected-stale documentation tests.

## Batch 3 (statistics / econometrics)

* Requested: statsmodels, arch, scikit-learn, linearmodels, ruptures, shap, optuna, mapie.
* Installed by this batch: linearmodels, ruptures, shap, optuna, mapie. Already installed before: statsmodels, arch, scikit-learn. Blocked by the dry run (would change a protected package): none.
* Command: `pip install linearmodels ruptures shap optuna mapie`
* Versions before -> after, new distributions (including dependencies): alembic 1.20.1, colorlog 6.12.0, linearmodels 7.1, mako 1.4.3, mapie 1.6.0, optuna 5.1.0, pyhdfe 0.2.1, ruptures 1.1.10, shap 0.54.1, slicer 0.0.8, sqlalchemy 2.1.10. Changed existing distributions (as reported by the script): none.
* `pip check` after: torch 2.16.0 has requirement nvidia-nccl-cu13==2.32.3; platform_system == "Linux", but you have nvidia-nccl-cu13 2.32.7.
* Regression subset: 329 passed, 2 expected-stale documentation tests.

## Batch 4 (time series)

* Requested: PyWavelets, sktime, statsforecast, mlforecast, darts, pykalman, hmmlearn.
* Installed by this batch: PyWavelets, darts, pykalman. Already installed before: hmmlearn. Blocked by the dry run (would change a protected package): sktime, statsforecast, mlforecast.
* Command: `pip install PyWavelets darts pykalman`
* Versions before -> after, new distributions (including dependencies): darts 0.48.1, holidays 0.111, llvmlite 0.50.0, nfoursid 1.0.2, numba 0.68.1, pykalman 0.11.2, pyod 3.6.10, pywavelets 1.10.0, scikit-base 0.13.2, xarray 2026.12.0. Changed existing distributions (as reported by the script): none.
* `pip check` after: torch 2.16.0 has requirement nvidia-nccl-cu13==2.32.3; platform_system == "Linux", but you have nvidia-nccl-cu13 2.32.7.
* Regression subset: 329 passed, 2 expected-stale documentation tests.

## Batch 5 (visualisation)

* Requested: matplotlib, plotly, bokeh, gudhi, ripser, pyvista.
* Installed by this batch: plotly, bokeh, gudhi, ripser, pyvista. Already installed before: matplotlib. Blocked by the dry run (would change a protected package): none.
* Command: `pip install plotly bokeh gudhi ripser pyvista`
* Versions before -> after, new distributions (including dependencies): bokeh 3.10.2, cyclopts 5.9.0, deprecated 3.0.1, docstring-parser 0.18.0, gudhi 3.13.0, markdown-it-py 4.4.0, mdurl 0.1.2, persim 0.4.3, plotly 7.2.0, pooch 1.9.0, pyvista 0.49.3, pyvista-validation 0.2.2, rich 15.0.0, rich-rst 2.2.0, ripser 0.7.1, scooby 0.12.1, tornado 6.6.2, vtk 9.7.3, xyzservices 2026.9.1. Changed existing distributions (as reported by the script): none.
* `pip check` after: torch 2.16.0 has requirement nvidia-nccl-cu13==2.32.3; platform_system == "Linux", but you have nvidia-nccl-cu13 2.32.7.
* Regression subset: 328 passed, 2 expected-stale documentation tests, 1 failure of a hypothesis property test that is not related to the batch (see log); the rawstore file rerun alone: 20 passed.

## Batch 6 (high performance)

* Requested: numba, ray, jax, jaxlib.
* Installed by this batch: ray, jax, jaxlib. Already installed before: numba. Blocked by the dry run (would change a protected package): none.
* Command: `pip install ray jax jaxlib`
* Versions before -> after, new distributions (including dependencies): jax 0.12.2, jaxlib 0.12.2, ml-dtypes 0.7.0, msgpack 1.2.4, opt-einsum 3.4.0, ray 2.61.0. Changed existing distributions (as reported by the script): none.
* `pip check` after: torch 2.16.0 has requirement nvidia-nccl-cu13==2.32.3; platform_system == "Linux", but you have nvidia-nccl-cu13 2.32.7.
* Regression subset: 329 passed, 2 expected-stale documentation tests.

## Batch 7 (deep / continuous-time)

* Requested: torchdiffeq, torchsde, torchcde, gpytorch, lightgbm, xgboost.
* Installed by this batch: torchdiffeq, torchsde, torchcde, gpytorch. Already installed before: lightgbm, xgboost. Blocked by the dry run (would change a protected package): none.
* Command: `pip install torchdiffeq torchsde torchcde gpytorch`
* Versions before -> after, new distributions (including dependencies): gpytorch 1.15.2, linear-operator 0.6.2, torchcde 0.2.5, torchdiffeq 0.2.5, torchsde 0.2.6, trampoline 0.1.2. Changed existing distributions (as reported by the script): none.
* `pip check` after: No broken requirements found.
* Regression subset: 329 passed, 2 expected-stale documentation tests.

## Batch 8 (Bayesian)

* Requested: pymc, numpyro, arviz, knockpy, skfolio.
* Installed by this batch: pymc, numpyro, arviz, knockpy, skfolio. Already installed before: none. Blocked by the dry run (would change a protected package): none.
* Command: `pip install pymc numpyro arviz knockpy skfolio`
* Versions before -> after, new distributions (including dependencies): arviz 1.4.0, arviz-base 1.4.0, arviz-plots 1.4.0, arviz-stats 1.4.0, better-optimize 0.5.1, cachetools 7.3.6, cvxpy-base 1.10.0, cython 3.3.2, jlc-choldate 0.4, knockpy 1.3.5, lazy-loader 0.6, multipledispatch 1.0.0, numpyro 0.23.0, pymc 6.5.1, pytensor 3.4.1, skfolio 1.18.0, xarray-einstats 0.11.0. Changed existing distributions (as reported by the script): none.
* `pip check` after: No broken requirements found.
* Regression subset: 329 passed, 2 expected-stale documentation tests.

## Batch 9 (QuantLib)

* Requested: QuantLib.
* Installed by this batch: QuantLib. Already installed before: none. Blocked by the dry run (would change a protected package): none.
* Command: `pip install QuantLib`
* Versions before -> after, new distributions (including dependencies): quantlib 1.44.1. Changed existing distributions (as reported by the script): none.
* `pip check` after: No broken requirements found.
* Regression subset: 329 passed, 2 expected-stale documentation tests.

## Batch 10 (foundation packages (software only))

* Requested: chronos-forecasting, timesfm.
* Installed by this batch: chronos-forecasting. Already installed before: timesfm. Blocked by the dry run (would change a protected package): none.
* Command: `pip install chronos-forecasting`
* Versions before -> after, new distributions (including dependencies): accelerate 1.16.0, annotated-doc 0.0.7, chronos-forecasting 3.0.0, einops 0.8.2, kernels 0.19.3, regex 2026.12.19, shellingham 1.5.4, tokenizers 0.23.3, tomlkit 0.15.3, transformers 5.27.1, typer 0.29.5. Changed existing distributions (as reported by the script): none.
* `pip check` after: No broken requirements found.
* Regression subset: 329 passed, 2 expected-stale documentation tests (HF_HUB_OFFLINE=1).

### Notes on individual batches

* Batch 3: optuna also brought SQLAlchemy 2.1.10, alembic 1.20.1, Mako 1.4.3 and colorlog 6.12.0. `src/ops/hpo.py` guards the import of optuna; the hpo/tuning tests were run after the last batch (below).
* Batch 4: **sktime, statsforecast and mlforecast were NOT installed in the main environment.** The dry runs showed that sktime 1.3.0 would replace scikit-learn 1.10.0 with 1.9.1, and statsforecast 2.1.1 and mlforecast 1.1.0 would replace pandas 3.0.5 with 2.3.3. They were installed in a separate virtual environment, `/home/user/venvs/ts-pandas2` (pandas 2.3.3, numpy 2.5.5, scikit-learn 1.9.1, scipy 1.18.1, statsmodels 0.15.0; `pip check`: no broken requirements), where a NaiveForecaster forecast, a StatsForecast Naive forecast and an MLForecast LinearRegression forecast ran. Recipe: `requirements-timeseries-pandas2.txt`. darts 0.48.1 installed in the main environment and brought numba 0.68.1 and llvmlite 0.50.0 (so numba was already present when batch 6 ran), pyod, shap, xarray and holidays; it imports and forecasts on pandas 3.
* Batch 5: pyvista 0.49.3 installed with vtk 9.7.3. The first off-screen render ended in a segmentation fault (exit 139: no EGL, OSMesa or X display). `apt-get update` and `apt-get install -y libegl1 libosmesa6 libgl1` (system libraries, outside Python) fixed it: `Plotter(off_screen=True).screenshot(return_img=True)` returned a 768 x 1024 x 3 image. Without those libraries a render kills the interpreter, so the test only builds a mesh. In this batch one test failed that is not related to the batch: `tests/test_dataplatform_rawstore.py::test_property_no_secret_appears_in_any_stored_file`: hypothesis generated the secret `terms_ur`, a substring of the stored key `terms_url`, which the raw store refuses by design. It passed in 4 of 4 fresh reruns (hypothesis database removed) and in the other nine batches; it is a rare pre-existing defect of the property test (the generated secret should avoid substrings of the stored field names), recorded here and not fixed.
* Batch 6: ray wrote `~/.ray/auth_token` on first start; local mode only (a remote task returned 42); jax is CPU only; a fork warning appears when ray and jax run in one process.
* Batch 7: the resolver moved nvidia-nccl-cu13 from 2.32.7 to 2.32.3, the exact version torch 2.16.0 requires; this cleared the one pre-existing `pip check` warning. lightgbm 4.7.0 and xgboost 3.5.0 were already installed.
* Batch 8: skfolio depends on `cvxpy-base`, which installs the same `cvxpy` module directory (version 1.10.0, identical to the installed cvxpy 1.10.0); `pip check` stayed clean and cvxpy still solved with CLARABEL. Uninstall cvxpy, cvxpy-base and skfolio together. pymc sampled (g++ compiles the C code), numpyro NUTS ran on CPU jax, knockpy imported (it brought Cython 3.3.2 and jlc-choldate), arviz is the 1.x API.
* Batch 9: QuantLib 1.44.1; `ql.blackFormula(Call, 100, 100, 0.2)` = 7.9656, equal to the closed form. The Python module has no `LiborForwardModel`.
* Batch 10: chronos-forecasting 3.0.0 (with transformers 5.27.1, tokenizers 0.23.3, accelerate 1.16.0, einops 0.8.2, kernels 0.19.3, typer, rich); timesfm 3.0.2 was already installed. Only imports and class resolution were run (`from chronos import ChronosBoltPipeline`); `from_pretrained` was never called, and the existing wrapper `src/strategies/deep.py` is unchanged.

## Packages installed in no environment

None of the approved packages was left out; sktime, statsforecast and mlforecast live only in the separate virtual environment. `ecos` (GPLv3, an optional extra of cvxpy) was never installed. pip ran as root, which pip warns about; nothing else was installed system-wide except the three apt libraries named in batch 5.

## After the last batch

After batch 10 the deliverables were generated and the committed reports were regenerated with `python scripts/engineering_dependencies.py` (which now also writes `reports/dependency_environment.json`). Final runs, on the real tree, one worker, `OMP_NUM_THREADS=1 PYTHONHASHSEED=0 HF_HUB_OFFLINE=1`:

* The directive's five files, the five nearby files and the new `tests/test_dependency_environment.py`: **400 passed** (331 + 69), 4 m 04 s. The two documentation-staleness tests pass again.
* A wider subset that exercises the newly importable packages (`test_hpo_search`, `test_ml_optuna`, `test_ml_search`, `test_tuning`, `test_tune_study`, `test_vendor_libs`, `test_fund_extraction` (PDF), `test_deep_models`, `test_ops`, and the engineering verification files `test_verify_engineering_static/round2/round3/sweep/bench/jobs`): **275 passed, 2 skipped, 1 xfailed, 1 failed** in 8 m 48 s. The failure, `tests/test_verify_engineering_round2.py::test_docs_numbers_audit_json_and_mkdocs_nav_after_the_fix` (`17 functions use` the cache decorators, the document says 16), is **pre-existing**: it fails identically on a clean checkout of the branch tip with the same environment (the count in `docs/engineering_architecture.md` section on caching drifted after other merges); it is unrelated to any package and was not changed here.
* `tests/test_verification_coverage.py` and `tests/test_observatory.py`: 48 passed; `python scripts/verification_coverage.py`: OK, 0 regressions (13,343 tests scanned, +24).
* `pip check`: No broken requirements found.
* The new test file imports every installed approved package in one fresh interpreter and skips a package that is not installed, so an environment without the extras stays green.
