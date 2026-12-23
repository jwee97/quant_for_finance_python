"""Registry of the scientific dependencies approved by the owner directive (Part D, Dec 23): what each package is for, which pyproject group declares it, whether it is a production
candidate or only an independent reference, where it was verified to work, and which Phase II / original requirement rows it helps (a classification only; no tracker status is changed here).

Everything in this module is DATA. Nothing is installed by it and nothing is measured by it: ``scripts/engineering_dependencies.py`` reads it, adds the installed version of the running
environment, and renders ``docs/engineering_dependencies.md``, ``reports/dependency_environment.json``. The recorded verification results (versions tested, commands, test counts per batch)
live in ``reports/dependency_verification.json`` (written from the install log, see ``docs/dependency_install_log.md``); they are evidence of what was run on the day, not live measurements.

Roles
  production-core        already a core dependency of the platform (declared in ``dependencies``)
  production-optional    may be imported by library code behind a guard once a requirement row needs it; never a core dependency
  reference-only         an independent oracle for tests and verification (OD-12): never imported by ``src``
  test-only              a test dependency
  software-only          the package is installed, but its model weights are NOT (owner directive: no weights, no model-hub downloads)
"""

from __future__ import annotations

# group -> (pyproject extra name, one-line description). ``core`` is the ``dependencies`` list and is not an extra.
GROUPS: dict[str, tuple[str, str]] = {
    "core": ("-", "the base install (pyproject `dependencies`): only what the library code imports at module level or guards"),
    "research-infra": ("research-infra", "research infrastructure: typed schemas, columnar frames (interchange only), joblib, symbolic algebra"),
    "econometrics": ("econometrics", "statistics, econometrics, time series, conformal and attribution tools (main environment: pandas 3)"),
    "optimisation": ("optimisation", "convex and derivative-free optimisation, optimal transport, knockoffs and portfolio-construction libraries"),
    "bayesian": ("bayesian", "probabilistic programming and posterior diagnostics"),
    "deep-learning": ("deep-learning", "torch-based continuous-time models, Gaussian processes and gradient boosting"),
    "hpc": ("hpc", "JIT compilation, distributed tasks and accelerator-style array programs"),
    "visualisation": ("visualisation", "static and interactive figures, topological data analysis, 3D meshes"),
    "document-processing": ("document-processing", "PDF, Excel and table extraction for the fundamentals importers"),
    "reference-verification": ("reference-verification", "independent numerical oracles used only by tests and verification (OD-12)"),
    "testing": ("testing", "test dependencies (pytest, xdist, hypothesis)"),
    "fundamentals-extras": ("fundamentals-extras", "the existing extra of the fundamentals importers and the point-in-time store (unchanged)"),
    "foundation": ("foundation", "foundation-model SOFTWARE (chronos-forecasting, timesfm, transformers); no weights are installed or downloaded"),
}

# One entry per approved distribution: (batch, distribution, import name, role, purpose, supported environments, compatibility limitations).
# ``group`` is the pyproject extra that declares it ("core" = base dependencies; packages that appear in several groups are listed once under the first).
APPROVED: list[dict] = [
    # (1) research infrastructure
    {"batch": 1, "dist": "pydantic", "import": "pydantic", "group": "research-infra", "role": "production-optional", "purpose": "typed request/record schemas with JSON Schema", "envs": "main (py3.13, numpy 2.5, pandas 3)", "limits": "OD-10 defers adoption: hand-written validators stay; coercion rules differ from src/webapp/typed.py (strict mode required)"},
    {"batch": 1, "dist": "polars", "import": "polars", "group": "research-infra", "role": "production-optional", "purpose": "lazy columnar scans for event storage; independent reader of Parquet partitions", "envs": "main", "limits": "OD-13: never a required dependency; pandas 3 stays the platform frame; conversion at the boundary only"},
    {"batch": 1, "dist": "joblib", "import": "joblib", "group": "core", "role": "production-core", "purpose": "parallel map and result caching", "envs": "main", "limits": "none observed"},
    {"batch": 1, "dist": "sympy", "import": "sympy", "group": "research-infra", "role": "reference-only", "purpose": "symbolic closed forms as an oracle for derivations (e.g. Ito corrections, moment formulas)", "envs": "main", "limits": "pulled in by torch already; symbolic simplification is slow for large expressions"},
    # (2) numerical / optimisation
    {"batch": 2, "dist": "cvxpy", "import": "cvxpy", "group": "optimisation", "role": "reference-only", "purpose": "convex-program modelling language; independent reference for native QP/ADMM solvers", "envs": "main (cvxpy 1.10 + clarabel, osqp, scs, highspy)", "limits": "ecos (GPLv3) is NOT installed and must not be; skfolio additionally installs cvxpy-base, which shares the cvxpy module directory (same version 1.10.0): uninstall both together"},
    {"batch": 2, "dist": "osqp", "import": "osqp", "group": "optimisation", "role": "reference-only", "purpose": "ADMM quadratic-program solver (oracle for P30.11.01)", "envs": "main", "limits": "ADMM tolerance semantics: moderate precision by design"},
    {"batch": 2, "dist": "clarabel", "import": "clarabel", "group": "optimisation", "role": "reference-only", "purpose": "interior-point conic solver (high-precision oracle)", "envs": "main", "limits": "none observed"},
    {"batch": 2, "dist": "scs", "import": "scs", "group": "optimisation", "role": "reference-only", "purpose": "first-order conic solver (SDP-capable oracle)", "envs": "main", "limits": "low default accuracy"},
    {"batch": 2, "dist": "cma", "import": "cma", "group": "optimisation", "role": "reference-only", "purpose": "CMA-ES reference for the native derivative-free optimiser (P30.11.02)", "envs": "main", "limits": "none observed"},
    {"batch": 2, "dist": "POT", "import": "ot", "group": "optimisation", "role": "reference-only", "purpose": "optimal transport (Wasserstein distances, Sinkhorn) as an oracle for native transport code", "envs": "main", "limits": "import name is `ot`"},
    # (3) statistics / econometrics
    {"batch": 3, "dist": "statsmodels", "import": "statsmodels", "group": "core", "role": "production-core", "purpose": "regression, time-series and tests", "envs": "main", "limits": "none observed"},
    {"batch": 3, "dist": "arch", "import": "arch", "group": "core", "role": "production-core", "purpose": "GARCH-family volatility models", "envs": "main", "limits": "none observed"},
    {"batch": 3, "dist": "scikit-learn", "import": "sklearn", "group": "core", "role": "production-core", "purpose": "estimators and preprocessing", "envs": "main", "limits": "sktime 1.3 requires scikit-learn<1.10 (see sktime)"},
    {"batch": 3, "dist": "linearmodels", "import": "linearmodels", "group": "econometrics", "role": "reference-only", "purpose": "panel and instrumental-variable regression as an oracle (OD-12: no Phase II row needs it yet; installed under the Part D approval)", "envs": "main", "limits": "needs a specific justification before any use in src"},
    {"batch": 3, "dist": "ruptures", "import": "ruptures", "group": "econometrics", "role": "reference-only", "purpose": "offline change-point detection (PELT, binary segmentation) as an oracle for native BOCPD / change-point code", "envs": "main", "limits": "needs a specific justification before any use in src"},
    {"batch": 3, "dist": "shap", "import": "shap", "group": "econometrics", "role": "production-optional", "purpose": "Shapley attributions for tree/linear models", "envs": "main", "limits": "slicer pulled in; heavy on large models"},
    {"batch": 3, "dist": "optuna", "import": "optuna", "group": "econometrics", "role": "production-optional", "purpose": "hyper-parameter search (src/ops/hpo.py already guards the import)", "envs": "main", "limits": "installs SQLAlchemy, alembic, Mako; the existing declared extra 'ml-tuning' is unchanged"},
    {"batch": 3, "dist": "mapie", "import": "mapie", "group": "econometrics", "role": "reference-only", "purpose": "conformal prediction library as an oracle for native conformal intervals", "envs": "main", "limits": "none observed"},
    # (4) time series
    {"batch": 4, "dist": "PyWavelets", "import": "pywt", "group": "econometrics", "role": "reference-only", "purpose": "DWT/MODWT reference for native wavelet code (P29.7.03, P29.7.04)", "envs": "main", "limits": "pywt.__version__ reports 1.8.0 in the 1.10.0 wheel; use importlib.metadata for the version"},
    {"batch": 4, "dist": "sktime", "import": "sktime", "group": "-", "role": "reference-only", "purpose": "unified time-series forecasting interface (reference)", "envs": "SEPARATE VENV /home/user/venvs/ts-pandas2 only", "limits": "NOT in the main environment: sktime 1.3.0 requires scikit-learn<1.10 (the main environment has 1.10.0): the dry run would downgrade it"},
    {"batch": 4, "dist": "statsforecast", "import": "statsforecast", "group": "-", "role": "reference-only", "purpose": "fast classical forecasters (ARIMA, ETS, Theta) as references", "envs": "SEPARATE VENV /home/user/venvs/ts-pandas2 only", "limits": "NOT in the main environment: statsforecast 2.1.1 requires pandas<3 (the dry run would downgrade pandas 3.0.5 to 2.3.3)"},
    {"batch": 4, "dist": "mlforecast", "import": "mlforecast", "group": "-", "role": "reference-only", "purpose": "feature-engineered machine-learning forecasting (reference)", "envs": "SEPARATE VENV /home/user/venvs/ts-pandas2 only", "limits": "NOT in the main environment: requires pandas<3 (as statsforecast)"},
    {"batch": 4, "dist": "darts", "import": "darts", "group": "econometrics", "role": "reference-only", "purpose": "forecasting library with classical and neural models (reference)", "envs": "main", "limits": "pulls numba, llvmlite, pyod, xarray, shap, holidays; imports cleanly on pandas 3 in the smoke test, wider use not exercised"},
    {"batch": 4, "dist": "pykalman", "import": "pykalman", "group": "econometrics", "role": "reference-only", "purpose": "Kalman filter and smoother oracle for native state-space code", "envs": "main", "limits": "used as an oracle only"},
    {"batch": 4, "dist": "hmmlearn", "import": "hmmlearn", "group": "core", "role": "production-core", "purpose": "hidden Markov models (regime code)", "envs": "main", "limits": "none observed"},
    # (5) visualisation
    {"batch": 5, "dist": "matplotlib", "import": "matplotlib", "group": "core", "role": "production-core", "purpose": "static figures", "envs": "main", "limits": "none observed"},
    {"batch": 5, "dist": "plotly", "import": "plotly", "group": "visualisation", "role": "production-optional", "purpose": "interactive figures; source of the optional vendored plotly.min.js", "envs": "main", "limits": "the web application still ships ECharts; plotly is only used by the 3D surface when its bundle is vendored"},
    {"batch": 5, "dist": "bokeh", "import": "bokeh", "group": "visualisation", "role": "production-optional", "purpose": "interactive figures (server-free HTML export)", "envs": "main", "limits": "installs tornado"},
    {"batch": 5, "dist": "gudhi", "import": "gudhi", "group": "visualisation", "role": "reference-only", "purpose": "persistent homology (Rips/alpha complexes) as an oracle for topological features", "envs": "main", "limits": "none observed"},
    {"batch": 5, "dist": "ripser", "import": "ripser", "group": "visualisation", "role": "reference-only", "purpose": "fast Vietoris-Rips persistent homology (oracle)", "envs": "main", "limits": "installs persim"},
    {"batch": 5, "dist": "pyvista", "import": "pyvista", "group": "visualisation", "role": "production-optional", "purpose": "3D meshes and surfaces", "envs": "main, headless only with the system libraries libegl1, libosmesa6, libgl1 (apt)", "limits": "WITHOUT those system libraries an off-screen render CRASHES the interpreter (segmentation fault, exit 139); mesh construction works without them; installs vtk (large)"},
    # (6) high performance
    {"batch": 6, "dist": "numba", "import": "numba", "group": "hpc", "role": "production-optional", "purpose": "JIT compilation of hot loops; installed first as a dependency of darts (batch 4)", "envs": "main (numba 0.68, llvmlite 0.50)", "limits": "two code paths (JIT and pure) must stay bit-identical; compile latency"},
    {"batch": 6, "dist": "ray", "import": "ray", "group": "hpc", "role": "production-optional", "purpose": "distributed tasks (the existing 'distributed' extra already names ray)", "envs": "main (local mode only tested)", "limits": "writes ~/.ray/auth_token on first start; cluster mode not exercised; fork warnings with jax in the same process"},
    {"batch": 6, "dist": "jax", "import": "jax", "group": "hpc", "role": "production-optional", "purpose": "autodiff and XLA compilation; backend of numpyro", "envs": "main, CPU only", "limits": "no accelerator tested; second tensor framework beside torch"},
    {"batch": 6, "dist": "jaxlib", "import": "jaxlib", "group": "hpc", "role": "production-optional", "purpose": "jax runtime", "envs": "main, CPU only", "limits": "version must equal jax"},
    # (7) deep / continuous-time
    {"batch": 7, "dist": "torchdiffeq", "import": "torchdiffeq", "group": "deep-learning", "role": "production-optional", "purpose": "neural ODE solvers", "envs": "main (torch 2.16 CPU)", "limits": "installing torch-dependent packages moved nvidia-nccl-cu13 from 2.32.7 to 2.32.3, which is what torch 2.16 requires (it cleared a pre-existing `pip check` warning)"},
    {"batch": 7, "dist": "torchsde", "import": "torchsde", "group": "deep-learning", "role": "production-optional", "purpose": "SDE solvers for neural SDEs", "envs": "main", "limits": "installs trampoline"},
    {"batch": 7, "dist": "torchcde", "import": "torchcde", "group": "deep-learning", "role": "production-optional", "purpose": "neural controlled differential equations", "envs": "main", "limits": "none observed"},
    {"batch": 7, "dist": "gpytorch", "import": "gpytorch", "group": "deep-learning", "role": "production-optional", "purpose": "Gaussian-process models on torch", "envs": "main", "limits": "installs linear_operator"},
    {"batch": 7, "dist": "lightgbm", "import": "lightgbm", "group": "deep-learning", "role": "production-optional", "purpose": "gradient boosting (declared extra 'boosting')", "envs": "main", "limits": "none observed"},
    {"batch": 7, "dist": "xgboost", "import": "xgboost", "group": "deep-learning", "role": "production-optional", "purpose": "gradient boosting (declared extra 'boosting')", "envs": "main", "limits": "none observed"},
    # (8) Bayesian
    {"batch": 8, "dist": "pymc", "import": "pymc", "group": "bayesian", "role": "reference-only", "purpose": "NUTS and variational inference; reference posteriors for native samplers", "envs": "main (pytensor with g++ compiles; numba 0.68)", "limits": "first sample compiles C code (needs g++); installs pytensor, arviz 1.x"},
    {"batch": 8, "dist": "numpyro", "import": "numpyro", "group": "bayesian", "role": "reference-only", "purpose": "NUTS on jax", "envs": "main, CPU", "limits": "needs jax (batch 6)"},
    {"batch": 8, "dist": "arviz", "import": "arviz", "group": "bayesian", "role": "reference-only", "purpose": "ESS, R-hat and posterior diagnostics (oracle for native diagnostics)", "envs": "main", "limits": "arviz 1.x modular API (arviz-base, arviz-stats, arviz-plots); the 0.x API differs"},
    {"batch": 8, "dist": "knockpy", "import": "knockpy", "group": "optimisation", "role": "reference-only", "purpose": "model-X knockoffs oracle for native knockoff code (P28.3.04)", "envs": "main", "limits": "installs Cython and jlc-choldate; uses the installed cvxpy"},
    {"batch": 8, "dist": "skfolio", "import": "skfolio", "group": "optimisation", "role": "reference-only", "purpose": "portfolio-optimisation library on scikit-learn/cvxpy as an oracle", "envs": "main", "limits": "installs cvxpy-base (shares the cvxpy module directory, same version)"},
    # (9) QuantLib
    {"batch": 9, "dist": "QuantLib", "import": "QuantLib", "group": "reference-verification", "role": "reference-only", "purpose": "independent pricing of rates, credit and equity-derivative products (oracle for P30.6, P30.7, P30.9)", "envs": "main", "limits": "SWIG bindings; no LiborForwardModel in the Python module; none of this is imported by src"},
    # (10) foundation software
    {"batch": 10, "dist": "chronos-forecasting", "import": "chronos", "group": "foundation", "role": "software-only", "purpose": "Chronos pipeline CODE; weights are not downloaded (existing wrapper src/strategies/deep.py is unchanged)", "envs": "main (installs transformers 5.27, tokenizers, accelerate, einops)", "limits": "from_pretrained would download weights from the Hugging Face hub: forbidden by the owner directive and not called; tests skip unless weights are cached"},
    {"batch": 10, "dist": "timesfm", "import": "timesfm", "group": "foundation", "role": "software-only", "purpose": "TimesFM code; weights are not downloaded", "envs": "main (3.0.2 was already installed)", "limits": "same as chronos-forecasting"},
]

# Packages that were already installed and are not in the approved list but are part of the dependency groups (document processing, testing, infrastructure).
SUPPORT: list[dict] = [
    {"dist": "networkx", "import": "networkx", "group": "core", "role": "production-core", "purpose": "graphs (the experiment DAG and the fundamentals graph lab import it at module level)", "limits": "was imported but undeclared; declared in `dependencies` by this work"},
    {"dist": "python-dateutil", "import": "dateutil", "group": "core", "role": "production-core", "purpose": "date parsing in src/utils/timeparse.py (module-level import)", "limits": "was imported but undeclared (arrives through pandas); declared explicitly"},
    {"dist": "threadpoolctl", "import": "threadpoolctl", "group": "core", "role": "production-core", "purpose": "thread-pool limits in src/mathlib/demo_extras.py", "limits": "was imported but undeclared (arrives through scikit-learn); declared explicitly"},
    {"dist": "pymupdf", "import": "pymupdf", "group": "document-processing", "role": "production-optional", "purpose": "PDF text and layout (the environmental PDF tests)", "limits": "installed before this task"},
    {"dist": "pdfplumber", "import": "pdfplumber", "group": "document-processing", "role": "production-optional", "purpose": "PDF table extraction", "limits": "installed here; declared in the document-processing group"},
    {"dist": "openpyxl", "import": "openpyxl", "group": "document-processing", "role": "production-optional", "purpose": "Excel workbooks", "limits": "installed here; declared in the document-processing group"},
    {"dist": "pyarrow", "import": "pyarrow", "group": "core", "role": "production-core", "purpose": "Parquet and Arrow", "limits": "none observed"},
    {"dist": "duckdb", "import": "duckdb", "group": "fundamentals-extras", "role": "production-optional", "purpose": "analytic reads of the point-in-time store (declared extra 'fundamentals-extras')", "limits": "OD-13: never a required dependency"},
    {"dist": "hypothesis", "import": "hypothesis", "group": "testing", "role": "test-only", "purpose": "property-based tests (OD-11)", "limits": "pinned; four test modules import it unconditionally"},
    {"dist": "pytest", "import": "pytest", "group": "testing", "role": "test-only", "purpose": "test runner", "limits": "none observed"},
    {"dist": "pytest-xdist", "import": "xdist", "group": "testing", "role": "test-only", "purpose": "parallel test runs", "limits": "none observed"},
]

CLASSIFICATIONS = ("fully resolves blocker", "partially resolves blocker", "improves feasibility", "independent verification oracle", "empirical blocker unchanged")

# Requirement rows (Phase II ids and original ids) -> packages and a classification. A classification only: NO tracker status is changed by this work.
REQUIREMENT_MAP: list[dict] = [
    {"id": "P29.7.03", "packages": ["PyWavelets"], "classes": ["partially resolves blocker", "independent verification oracle"],
     "note": "The row is Blocked on an owner decision about dependency versus native implementation. PyWavelets 1.10.0 is installed (the dependency half of the decision is met) and is the reference oracle for the native DWT/MODWT; the native implementation, its Percival-Walden identity tests and the independent verification are still to be done, so the row is not resolved."},
    {"id": "P28.3.04", "packages": ["knockpy", "cvxpy", "clarabel", "scs"], "classes": ["independent verification oracle"],
     "note": "The row requires a native construction without cvxpy. knockpy is an oracle for the exchangeability and FDR checks; cvxpy with clarabel or scs can check the SDP knockoff construction that the native code deliberately avoids."},
    {"id": "P29.3.04", "packages": ["pymc", "numpyro", "jax", "arviz"], "classes": ["improves feasibility", "independent verification oracle"],
     "note": "The row asks for an own Gibbs sampler. PyMC and NumPyro give reference posteriors on a small TVP-VAR and arviz gives ESS and R-hat as an oracle for the native diagnostics; the sampler itself still has to be written, and the compute cost stays high."},
    {"id": "P29.9.05", "packages": ["chronos-forecasting", "timesfm", "transformers", "torch"], "classes": ["partially resolves blocker", "empirical blocker unchanged"],
     "note": "The software is importable (chronos-forecasting 3.0.0, timesfm 3.0.2). The blocker also names weights and hub access: no weights are installed or downloaded (owner directive), so no zero-shot forecast can be produced and the empirical part stays blocked."},
    {"id": "P30.11.01", "packages": ["cvxpy", "osqp", "clarabel", "scs"], "classes": ["independent verification oracle", "improves feasibility"],
     "note": "ADMM and proximal operators are native work. cvxpy with osqp, clarabel and scs are independent references for the lasso and simplex-projection results and for the failure-status cases."},
    {"id": "P30.11.02", "packages": ["cma"], "classes": ["independent verification oracle", "improves feasibility"],
     "note": "The native CMA-ES can be compared with the reference implementation on Rastrigin and on the Heston calibration."},
    {"id": "P30.6.*", "packages": ["QuantLib", "sympy"], "classes": ["independent verification oracle", "empirical blocker unchanged"],
     "note": "QuantLib is an oracle for Vasicek, CIR, Hull-White (ql.HullWhite), Black-76 caplets and swaptions (ql.BlackCapFloorEngine, ql.BlackSwaptionEngine, ql.Gaussian1dSwaptionEngine, ql.JamshidianSwaptionEngine) and G2. The Python module has no LiborForwardModel, so the LMM row (P30.6.05) has no QuantLib oracle here. P30.6.06 (calibration to market volatilities) stays blocked: no cap/floor or swaption volatility data and no free source."},
    {"id": "P30.7.*", "packages": ["QuantLib", "sympy"], "classes": ["independent verification oracle"],
     "note": "QuantLib has hazard-rate curves and a CDS engine (ql.PiecewiseFlatHazardRate, ql.MidPointCdsEngine), an oracle for the reduced-form rows (P30.7.02, and the CDS leg of P30.7.05). Merton, Black-Cox and the Gaussian copula have closed forms that sympy and scipy check; QuantLib has no oracle for them."},
    {"id": "P30.9.*", "packages": ["QuantLib", "numba"], "classes": ["independent verification oracle", "improves feasibility"],
     "note": "QuantLib has ql.FdHestonVanillaEngine (ADI finite differences, P30.9.01), ql.COSHestonEngine (COS, P30.9.02) and Monte Carlo engines (P30.9.03/.05 cross-checks); numba can make the native PDE and Monte Carlo loops fast enough to run the cross-validation matrix. Sobol sequences come from scipy.stats.qmc."},
    {"id": "P28.8.03", "packages": ["numba", "ray", "joblib", "jax"], "classes": ["improves feasibility"],
     "note": "Large simulation studies (size, power, coverage over many seeds) can be run in parallel (joblib already, ray optionally) and the inner loops compiled (numba); determinism claims remain limited to the tested backends (OD-06)."},
    {"id": "P24.09.01", "packages": ["pyarrow", "polars"], "classes": ["improves feasibility", "independent verification oracle"],
     "note": "pyarrow (already declared) is the writer; polars lazy scans are an independent reader that checks partition pruning and dtype round trips. Real tick data remain unavailable: the row is synthetic-only."},
    {"id": "P25.01.*", "packages": ["networkx", "joblib", "ray", "pydantic"], "classes": ["improves feasibility"],
     "note": "OD-06: a native in-repo DAG. networkx (now declared) is its graph backend; joblib is the local executor; ray is an optional executor and pydantic an optional schema layer (OD-10 defers adoption). No orchestration framework was installed."},
    {"id": "PDF tests", "packages": ["pymupdf"], "classes": ["fully resolves blocker"],
     "note": "The environmental PDF tests need PyMuPDF; it was installed before this task (the repository's last commit records 25 passed). pdfplumber and openpyxl are declared in the document-processing group and installed here."},
]
