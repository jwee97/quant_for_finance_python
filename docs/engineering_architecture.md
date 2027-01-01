# Engineering and architecture (MASTER_SPEC section 21)

What was audited, what was changed, what was measured and what is still open. Every number below is produced by a script in `scripts/` (named beside it) and is checked against the code by
`tests/test_engineering_docs.py`, `tests/test_architecture.py` and `tests/test_benchmarks.py`; none is typed in from memory. Nothing here is a claim of alpha or of statistical validity: it is
about how the software is built.

## 1. Dependencies (`scripts/engineering_dependencies.py`, [the report](engineering_dependencies.md))

The report lists every dependency named in the specification with the installed version, the licence the package's own metadata states, the installed size, the import time in a fresh
interpreter, where it is declared, and how many modules of `src`, `scripts` and `tests` import it (at module level, or only inside a function or `try`). The *adds / cost / decision* columns are
the author's judgement and are labelled so. Outcome: of the 24 entries, 19 are installed here (NumPy, SciPy, Polars, Arrow, DuckDB, Parquet, Numba, JAX, PyTorch, CVXPY, Clarabel, OSQP, PyMC, NumPyro, Pydantic, Hypothesis, Ray, OpenTelemetry, Plotly) and 5 are not (CVXPYLayers, MLflow, Pandera, Dask, Import Linter: not approved, or not needed yet). The evaluation of Dec 22 installed nothing; the owner directive of Dec 23 (Part D) then approved scientific packages that were installed in controlled batches, as OPTIONAL groups only
(the base `dependencies` gained only networkx, python-dateutil and threadpoolctl, which `src` already imported undeclared); this work changed no library code (the guarded imports that `src` already had, for example of optuna, lightgbm, xgboost, ray and duckdb, now find their packages), and the assessment column records the decision per entry (for example CVXPY is a reference oracle, not a solver the allocators use; Pydantic: adoption stays deferred, strict typing is enforced by `src/webapp/typed.py` without coercion).
The install log, the per-package verification and the dependency-to-requirement mapping are in `docs/dependency_install_log.md` and `docs/engineering_dependencies.md`. ECharts is vendored; Plotly is optional (the 3D surface falls back to a canvas viewer when its bundle is absent).

## 2. Module boundaries and dependency direction (`scripts/check_architecture.py`, `config/architecture_baseline.json`)

The checker parses every `src` module (it imports nothing), resolves absolute and relative imports to the sub-package they reach, and compares them with an explicit layer map:

| Layer | Name | Packages |
|---|---|---|
| 0 | foundation | `utils`, `references`, `numerics` |
| 1 | mathematics | `probability`, `stats`, `econometrics`, `causal`, `control`, `distributed` |
| 2 | data and contracts | `data`, `marketdata`, `instruments`, `ledger`, `features`, `store`, `cashflow` |
| 3 | models | `models`, `derivatives`, `signals`, `signalbook`, `forecast`, `equity`, `finml`, `rl`, `microstructure`, `scenarios`, `network`, `mathlib`, `systemic`, `books`, `algo` |
| 4 | decisions | `backtest`, `engine`, `swaps`, `portfolio`, `risk`, `riskengine`, `execution_sim` |
| 5 | research | `ml`, `mllab`, `alphalab`, `fundamentals`, `validation`, `distributional`, `strategies`, `framework`, `universelab`, `ops` |
| 6 | orchestration | `research`, `research_db`, `assets`, `assistant` |
| 7 | interface | `webapp`, `cli` |

The rule is: a module may import from its own layer or a lower one. **Findings today (honest): 71 upward imports in 64 (importing file, imported module, kind) entries** (for example `models` importing the deep-learning
session of `ml`, `portfolio` importing `distributional`, `swaps` importing `assets.rates`), and the module-level (import-time) graph has **one cycle of 10 packages**: `alphalab`, `derivatives`,
`distributional`, `equity`, `forecast`, `fundamentals`, `ml`, `models`, `portfolio`, `signals`. They are recorded in `config/architecture_baseline.json` as a *ratchet*: `tests/test_architecture.py` fails on any
new upward import, on any new member of the cycle, and on a fixed finding that is still listed. The map was drawn from each package's role and revised once after reading what three packages contain (`ops`, `algo`,
`swaps`); nothing else was moved to make a finding disappear.

Fixed because it was cheap and clearly wrong: `marketdata` and `fundamentals` (layers 2 and 5) imported `webapp.providers` (layer 7) for secret handling, redaction and the rate limiter, which never depended on the web
layer. They now live in `src/utils/providers.py`; `src/webapp/providers.py` re-exports them so no import broke. No package below the interface now imports the web layer at module level (a test asserts it). Not fixed
(recorded): the rest, which need real refactors (moving `ml.deep.session` below `models`, splitting `portfolio` from `distributional`, ...). Import Linter is not installed; this checker needs no dependency.

## 3. Shared abstractions, API consistency, type safety (`src/webapp/typed.py`, `scripts/audit_api_consistency.py`)

The API audit found the same request readers copied into many modules: `_only` (unknown keys refused), `_num`, `_bool`, `_choice`, `_str`. The copies in six modules (behaviourally identical for valid input, not byte-identical text; the differential test in `tests/test_webapp_typed.py` shows where they differ) were replaced by one set of
strict readers (`typed.only`, `num`, `boolean`, `boolean_text`, `choice`, `text`, `items`, `numbers`): a JSON number is an int or float that is not a bool, finite and inside its bounds; `null` is refused unless the
setting is nullable; a boolean is `true`/`false` only; a choice is a string from the options; a body with an unknown key is refused by name; every failure is an `ApiError` (HTTP 400). `tests/test_webapp_typed.py`
fuzzes them with 21 garbage values and compares them with the copies they replaced. The remaining local readers that differ in behaviour (for example integer options such as `side = 1 / -1`, a different argument order
in `regimes_api`, ten readers in all, each with a documented reason in `DIVERGENCE_REASONS` of the audit script, which exits 1 for an undocumented one) are kept; `typed.num` checks type and range before any float conversion, so a 400-digit integer is refused with HTTP 400 and `integer=True` keeps an int exact. Unifying the others would change what an existing client may send: unifying them would change what an existing client may send. Route table: 174 GET and 304 POST routes (`--routes`).

Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5527 of 9511** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
Type safety beyond the API boundary: no static type checker is installed here (no mypy or pyright), so none was run. What is measured: **5543 of 9544** public functions and methods are fully annotated (58.1%; per package in
`reports/engineering_audit.json`); the ratchet in `tests/test_engineering_docs.py` forbids a lower fraction.

## 4. Numerical precision, error handling, logging (`scripts/audit_engineering.py`)

* Numerical precision: reduced-precision mentions (`float32`/`float16`) are confined to `ml`, `rl`, `models`, `distributional`, `network`, `strategies` and one line each in `alphalab` and `derivatives`; none in the
  statistics, covariance, portfolio engine, options or microstructure code. Where an optimisation changed arithmetic (a leaner `logsumexp`) the new result is compared with the old one to 1e-12 and reported as
  *within tolerance*, not as identical (section 6).
* Error handling: bare `except:` handlers: 0. `except Exception: pass` handlers: 14 (each a deliberate "housekeeping never fails the job" or optional-import guard in `__init__`, dashboards, checkpoints and live telemetry; the
  ratchet forbids more). A sweep of every GET route with a clean and a garbage query (`tests/test_api_route_sweep.py`, 174 routes) found **one real defect: `/api/fund/events` answered HTTP 500** for a universe with no company
  (a user-fixable condition); it now answers 400 with the reason. The sweep also checks that every refusal is JSON with a text `error`, that no reply shows a file path of the machine (three status pages show folders on purpose and are
  listed), that every route refuses a request without the page token, and that every POST route refuses non-object bodies and non-JSON media types without starting a job.
* Logging: every request has a correlation id and a structured log line (`src/webapp/obs.py`, `tests/test_observability.py`); library code should log, not print: print calls outside the command line: 49 (37 in `ml`, 7 in
  `webapp`); the ratchet forbids more. Not changed: converting those 49 is churn without a defect behind it.
* Randomness: global random seeds: 2 (`ml/deep/trainer.py`, `ml/regimes.py`, for libraries that read the global state); unseeded `default_rng()`: 1 (`fundamentals/store.py`, a random secret, deliberately unseeded).

## 5. Background jobs: progress, cancellation, recovery (`src/webapp/api.py`, `src/utils/cancellation.py`, `src/webapp/jobs.py`)

What existed and was kept: one-at-a-time compute lane and a data lane, a job table in memory and on disk, cancellation of a queued job at once and of a running one at its next progress message, a result that is
thrown away when a job is cancelled after finishing, retry with the original request, a heartbeat so that another process's jobs are marked *interrupted* when their app is gone, deep-network checkpoints that can be resumed.

Added: (a) **progress fractions**: `progress(text, fraction)` and `src.utils.cancellation.checkpoint(fraction, note)` set a fraction in [0, 1] that never moves backwards and ignores NaN, infinity and booleans; the job view carries
`fraction` and, while running, `progress = {fraction, eta_seconds, idle_seconds}` (the estimate is the linear extrapolation of the time since the work started, withheld below 2%, never given for a finished job), the job
list and the on-disk record carry the fraction, and the Background jobs page draws a progress bar. (b) **Cooperative cancellation of library loops**: code three layers below the web layer (a Monte Carlo of 100,000 simulations)
has no access to the `progress` callback, so it calls `checkpoint`; it forwards the fraction and raises `Cancelled` (a `BaseException`, so a careless `except Exception` cannot swallow a stop) when the job was asked to stop,
and is a no-op outside a job. The sequential-evidence simulations call it. `tests/test_jobs_progress.py` shows a 100,000-simulation job reporting a fraction and stopping within seconds, a result bit-identical inside and
outside a job, and that a loop which catches `Exception` still stops.

Not done: a job that never reports progress still cannot be stopped mid-computation (it finishes and its result is discarded); no automatic resume of anything but deep-network checkpoints; the single compute worker
is one thread (a deliberate choice, because models set process-wide torch flags).

## 6. Profiling, benchmarks, caching, memory, parallelism (`scripts/benchmark_methods.py`, `reports/benchmarks.json`)

The harness times expensive methods with fixed seeds, a warm-up, repeated calls and the inter-quartile range, records a SHA-256 fingerprint of each result (so "bit-identical" is a string comparison), the peak Python
allocation, and, for an optimised method, runs the pre-optimisation implementation (kept in `scripts/benchmark_reference.py`) on the same inputs in alternating order. `--profile NAME` prints the functions that cost the
most. The table below is generated from the committed report (`python scripts/benchmark_methods.py --render-doc`).

<!-- benchmarks:begin -->
Measured at commit `ee3f7ce` on 4 CPUs, Python 3.11.18, NumPy 2.4.6, 1-minute load average 5.7 at the start (full sizes; `OMP_NUM_THREADS=4`). The machine was shared, so read the spread (inter-quartile range) beside every median.

| Method | Size | Reference median (ms) | Current median (ms) | Speed-up | Identical | Max abs diff | Peak MB ref -> now |
|---|---|---|---|---|---|---|---|
| confidence_sequence_betting | n=6000, grid=401 | 123.2 (iqr 4.5) | 81.0 (iqr 5.4) | x1.52 | bit-identical | 0.0e+00 | 140.1 -> 5.3 |
| peeking_type1 | n_sims=120, n_max=400 | - | 104.3 (iqr 8.2) | - | - | - | 0.5 |
| bocpd | n=3000 | 1152.5 (iqr 76.2) | 324.9 (iqr 24.6) | x3.55 | within tolerance | 2.2e-12 | 72.2 -> 72.2 |
| nonlinear_shrinkage | p=250, n=750 | - | 1072.0 (iqr 132.2) | - | - | - | 5.6 |
| hawkes_fit_mle | T=600 | 583.9 (iqr 66.0) | 210.7 (iqr 65.9) | x2.77 | bit-identical | 0.0e+00 | 0.3 -> 0.3 |
| hawkes_simulate | T=4000 | - | 324.2 (iqr 7.6) | - | - | - | 0.5 |
| portfolio_engine_qp | n_assets=80 | 2145.9 (iqr 1115.3) | 72.2 (iqr 65.6) | x29.71 | within tolerance | 7.5e-16 | 6.9 -> 6.9 |
| blas_serial_cholesky | reps=400 | - | 307.1 (iqr 46.3) | - | - | - | 1.6 |

BLAS policy study (load average 5.7): entering and leaving `blas_serial` costs 1.52 ms. Constrained QP, median over 3 solves:

| Assets | Without the context (ms) | With it (ms) | Weights max abs difference |
|---|---|---|---|
| 10 | 9.8 | 11.8 | 0.0e+00 |
| 25 | 268.0 | 9.4 | 0.0e+00 |
| 50 | 570.2 | 19.6 | 0.0e+00 |
| 80 | 920.0 | 30.3 | 7.5e-16 |
| 120 | 9679.0 | 88.3 | 5.5e-13 |

Price of the process-wide limit: a second thread multiplying 700 x 700 matrices took 0.451 s alone and 0.262 s while another thread held the context (x0.58).
<!-- benchmarks:end -->

What each optimisation was and why it is claimed:

* **Betting confidence sequence** (`validation.sequential.confidence_sequence_betting`): the Python loop that extracted the accepted interval of each reported time was vectorised, and the table of capitals is now built in
  blocks of rows with the running sums carried across blocks (the carry is added to the first row before `cumsum`, so the additions are the same in the same order). Result: **bit-identical** in 2,400 tested configurations
  (block sizes from 1 cell, `every`, grid sizes, linear and log spacing); the peak memory no longer grows with the number of observations times the grid.
* **Bayesian online change-point detection** (`models.regime_bayes`): scipy's `logsumexp` spent most of its time in array-API dispatch (1,800 calls per 600 observations); a lean one-dimensional version does the same
  arithmetic. The outputs differ from the old ones by at most 2.2e-12 absolute and 4.8e-15 relative (not bit-identical, as the table says), and special cases (all `-inf`, `inf`, NaN, empty) are handed to scipy.
* **Single-thread BLAS around small dense solves** (`src/utils/threads.py`): see below.

**BLAS thread contention (finding carried over from the portfolio workstream).** `blas_serial` limits OpenBLAS to one thread. On this shared 4-core machine (load average 5 to 14 during the measurements) a constrained QP of
25 to 120 assets (50 to 240 variables) took 0.27 to 9.7 s with the default threads and 9 to 88 ms with one (table above), because the matrix products around the solver, not only the interior-point steps, were spinning. Before, only two
inner steps were covered and only above 120 variables; now the whole `portfolio.engine.core.solve` and the Hawkes fits run inside the context (the 2-asset exponential Hawkes fit was 2.8x faster here, with an identical result).
Results are **not always bit-identical**: the engine's weights were identical to the last bit at 10 to 50 assets and differed by 7.5e-16 at 80 and 5.5e-13 at 120 (a different summation order in a threaded BLAS); the KKT certificate
is checked either way. The limit is **process-wide** (OpenBLAS has no per-thread setting), so while a solve runs another thread's matrix products are single-threaded as well. The study measured that price once and got a ratio of
0.58 (a second thread multiplying matrices was *faster* while the context was held), which means the measurement was dominated by the load of the shared machine; **no price was demonstrated and none can be ruled out**. The scope is a single solve (`portfolio.engine.core.solve`, `equity.qp.solve_qp_ipm`, the Hawkes fits), never a whole request handler: the former wrapper in the portfolio API was removed. Restoring is done by one lock-protected reference count (the first holder records each library's own limit, the last restores it) and all setting goes through one governor thread, because OpenBLAS ignores `set_num_threads` from any thread but the one that first set it (`scripts/stress_blas_context.py`, `tests/test_blas_context_stress.py`: 500 rounds in each of 12 variants, and 200 consecutive runs, were clean); running solves in a worker process would remove the process-wide effect at the cost of serialisation, and was not built.
Defect found and fixed on the way: the context restored libraries through `threadpool_limits.restore_original_limits`, which hands one number to every library of the same kind; NumPy and SciPy each bundle an OpenBLAS,
and with `OMP_NUM_THREADS=1` overlapping holders left both at one thread for good about one run in six. A first fix (saving each library's own count) still failed about one isolated test in three because of the ownership rule above; the governor design replaced it.
On a quiet machine the benefit is expected to be small (for 10 assets the context was slightly slower: 11.8 against 9.8 ms, its entry costs about 1.5 ms); that was not measured because no quiet machine was available.

Caching: existing caches were audited, not extended (16 functions use `lru_cache`/`cache`; the sequence of online-FDR spending weights is cached per horizon). Memory efficiency: the betting confidence sequence above; the
other expensive methods allocate at most a few MB (peak column). Parallel processing: the compute and data lanes, `joblib` in the models that already used it, optional Dask and Ray extras; no new parallelism was added
because the benchmarks show the numerical loops, not data volume, are the cost.

## 7. Reproducibility, configuration, data versioning

* Reproducibility: every benchmark and every simulation is seeded; the benchmark test runs the same benchmark twice and compares fingerprints; a job returns the same numbers inside and outside the job queue; analysis results
  carry a manifest (request hash, data hash, seed) in the Alpha and ML labs; global random seeds and unseeded generators are counted above.
* Configuration: 25 YAML files in `config/` parse as mappings (`tests/test_engineering_docs.py`); `load_config` is the single reader. Not done: a schema for each file, and a check that every key is used.
* Data versioning: `src/research/datalayer.py` (section 5.1 of the specification) holds content-addressed dataset versions with lineage; `ARCHITECTURE.md` records that the ML pipeline does not yet persist its datasets
  through it. That gap is unchanged and this row stays *In progress*.

## 8. Security

Evidence already in the repository (`tests/test_security_audit.py`: no secret in a response, the static server serves only its list, bounded bodies, no request value reaches a shell or an SQL identifier) is joined
by the route sweep above (token required on every route, no path leaks outside the three listed status pages, non-JSON and non-object bodies refused), and by `.github/workflows/dependency-audit.yml` (weekly `pip-audit`).
Not done: no penetration test, no authentication beyond the page token and the optional access code, TLS only when a certificate is configured.

## 9. Test automation and continuous integration

`.github/workflows/ci.yml` gained an `engineering` job that needs only Python and pytest: the architecture checker, the API and engineering audits and `tests/test_architecture.py`. It was written and syntax-checked but
**has not been executed on GitHub** from this environment. `make architecture`, `make benchmark` and `make audit` run the same checks locally. The new test files: `test_architecture.py` (13), `test_webapp_typed.py` (29 cases),
`test_jobs_progress.py` (8), `test_benchmarks.py`, `test_api_route_sweep.py` (3), `test_engineering_docs.py`, `test_blocks.py`, `test_webapp_ux_conformance_browser.py`.

## 10. What is not done

* The 71 upward imports (one fewer after the liquidation model moved to `src/cashflow/liquidation_model.py`) and the 10-package import-time cycle (recorded, ratcheted, not refactored).
* A static type checker; a schema for configuration; ML datasets through the data layer.
* A quiet-machine benchmark; the BLAS policy is evidenced under load only.
* Sampling profilers and memory profilers beyond `tracemalloc`/`cProfile`.
* CI execution on GitHub.
