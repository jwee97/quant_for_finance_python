"""Dependency evaluation report (MASTER_SPEC section 21, first bullet): ``python scripts/engineering_dependencies.py`` writes ``docs/engineering_dependencies.md`` and
``reports/engineering_dependencies.json`` from the ACTUAL environment and source tree.

Measured here (reproducible by this script, on this machine):
  * installed version and licence from ``importlib.metadata`` (the licence is whatever the package's own metadata says; blank when it says nothing);
  * whether the package is declared in ``pyproject.toml`` (base or extra) or a ``requirements*.txt`` file, and where;
  * which modules of ``src`` / ``scripts`` / ``tests`` import it (AST scan; deferred and guarded imports counted separately from module-level ones);
  * import time in a fresh interpreter (median of 3) and the size of the installed files.
NOT measured (the author's assessment, labelled as such in the report): what the package would add and what it would cost, and the decision. Nothing is installed by this script; a package that is
not installed shows ``not installed`` and no measurement. The assessments are recorded in :data:`ASSESSMENT` so that they are reviewable in the diff, not hidden in prose.
"""

from __future__ import annotations

import argparse
import ast
import json
import statistics
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# (spec name, PyPI distribution(s), import name)
SPEC_DEPENDENCIES: list[tuple[str, tuple[str, ...], str]] = [
    ("NumPy", ("numpy",), "numpy"), ("SciPy", ("scipy",), "scipy"), ("Polars", ("polars",), "polars"), ("Arrow", ("pyarrow",), "pyarrow"), ("DuckDB", ("duckdb",), "duckdb"),
    ("Parquet", ("pyarrow",), "pyarrow.parquet"), ("Numba", ("numba",), "numba"), ("JAX", ("jax", "jaxlib"), "jax"), ("PyTorch", ("torch",), "torch"), ("CVXPY", ("cvxpy",), "cvxpy"),
    ("Clarabel", ("clarabel",), "clarabel"), ("OSQP", ("osqp",), "osqp"), ("CVXPYLayers", ("cvxpylayers",), "cvxpylayers"), ("PyMC", ("pymc",), "pymc"), ("NumPyro", ("numpyro",), "numpyro"),
    ("MLflow", ("mlflow",), "mlflow"), ("Pandera", ("pandera",), "pandera"), ("Pydantic", ("pydantic",), "pydantic"), ("Hypothesis", ("hypothesis",), "hypothesis"), ("Ray", ("ray",), "ray"),
    ("Dask", ("dask",), "dask"), ("OpenTelemetry", ("opentelemetry-api", "opentelemetry-sdk"), "opentelemetry"), ("Import Linter", ("import-linter",), "importlinter"), ("Plotly", ("plotly",), "plotly"),
]
# Context packages that the assessments refer to (installed or not, reported the same way).
CONTEXT_DEPENDENCIES: list[tuple[str, tuple[str, ...], str]] = [
    ("pandas", ("pandas",), "pandas"), ("joblib", ("joblib",), "joblib"), ("scikit-learn", ("scikit-learn",), "sklearn"), ("statsmodels", ("statsmodels",), "statsmodels"), ("Optuna", ("optuna",), "optuna"),
    ("pytest-xdist", ("pytest-xdist",), "xdist"), ("Playwright", ("playwright",), "playwright"), ("ruff", ("ruff",), "ruff"), ("mypy", ("mypy",), "mypy"), ("pip-audit", ("pip-audit",), "pip_audit"),
]

# The author's assessment per spec dependency: what it would add, what it would cost, and the decision. This is judgement, not measurement; it is shown labelled as such. "Decision" is about THIS code
# base as it is today. Where the package is already installed the decision says whether the code uses it.
ASSESSMENT: dict[str, dict[str, str]] = {
    "NumPy": {"adds": "the array core of every numerical module", "cost": "none: already the foundation", "decision": "keep (required)"},
    "SciPy": {"adds": "linear algebra, optimisation, special functions, distributions, sparse matrices", "cost": "none: already required", "decision": "keep (required)"},
    "Polars": {"adds": "multi-threaded columnar frames; lazy query plans; lower memory than pandas for wide joins", "cost": "a second DataFrame API next to pandas (pandas 3 is used in every module and every test); conversions at each boundary; no measured bottleneck in this code base that a frame library would remove", "decision": "do not add: no measured need (see reports/benchmarks.json: the expensive methods are numerical loops, not frame operations)"},
    "Arrow": {"adds": "columnar interchange and the Parquet engine", "cost": "none: already required (pyarrow>=14) for Parquet in the market-data layer", "decision": "keep (required)"},
    "DuckDB": {"adds": "SQL over Parquet/CSV without loading a file whole", "cost": "an embedded database engine; a second query language over the same files", "decision": "keep as the optional fundamentals extra it is; do not promote to a base requirement"},
    "Parquet": {"adds": "typed columnar files with metadata (used by the market-data store)", "cost": "none beyond Arrow", "decision": "keep (required, through pyarrow)"},
    "Numba": {"adds": "JIT compilation of hot scalar loops (Hawkes likelihood, tree recursions, path simulation loops)", "cost": "a heavy dependency pinned to NumPy versions; compile latency on first call; two code paths (JIT and pure) to keep bit-identical; tracebacks harder to read", "decision": "do not add: the benchmark shows which loops are slow; vectorised NumPy was used where bit-identical (see benchmarks); revisit if a loop stays above 1 s after vectorisation"},
    "JAX": {"adds": "automatic differentiation and XLA compilation (differentiable hedging, variational inference)", "cost": "a second tensor framework beside PyTorch (already required); large wheels; accelerator configuration", "decision": "do not add: PyTorch already provides autograd for every differentiable model here"},
    "PyTorch": {"adds": "autograd and the deep-learning models", "cost": "the largest dependency by far (see size below)", "decision": "keep (required: models, differentiable hedging, training monitor); imports are deferred so that pages not using it do not pay the import time"},
    "CVXPY": {"adds": "a modelling language for convex programs with a checked DCP rule set; many solvers behind one interface", "cost": "a dependency tree (solvers) and a modelling layer; the platform's allocators solve small QPs with SciPy and its own active-set / projected solvers, which are tested against closed forms", "decision": "do not add now: no allocator in the code base needs a constraint class the current solvers cannot represent; re-evaluate when a cone or SDP constraint is needed"},
    "Clarabel": {"adds": "interior-point conic solver (default CVXPY solver)", "cost": "only useful together with CVXPY", "decision": "do not add (see CVXPY)"},
    "OSQP": {"adds": "fast ADMM solver for QPs with warm starts", "cost": "another solver with its own tolerance semantics; precision lower than an interior-point method by design", "decision": "do not add (see CVXPY); solver feasibility is already checked in the portfolio tests"},
    "CVXPYLayers": {"adds": "differentiable convex optimisation layers (decision-focused learning)", "cost": "needs CVXPY and PyTorch or JAX; DPP-compliant problems only", "decision": "do not add: no model here trains through a solver layer"},
    "PyMC": {"adds": "MCMC/NUTS and variational inference with a probabilistic-programming language", "cost": "a large dependency stack (PyTensor/compilers); long compile times; sampling cost; reproducibility depends on the backend", "decision": "do not add: the Bayesian models here (BOCPD, hierarchical shrinkage, conjugate and Laplace/Gibbs samplers) are implemented directly and tested against closed-form posteriors"},
    "NumPyro": {"adds": "NUTS on JAX", "cost": "needs JAX (see above)", "decision": "do not add"},
    "MLflow": {"adds": "experiment tracking server, model registry UI", "cost": "a server process and a second metadata store next to ops.store / ml.registry (which already hash datasets and runs); remote-tracking security surface", "decision": "do not add: the platform's own registry already records run ids as hash(spec, data, config)"},
    "Pandera": {"adds": "declarative DataFrame schemas", "cost": "a second validation layer; the data layer already validates and quarantines (research.datalayer, ml.provenance)", "decision": "do not add"},
    "Pydantic": {"adds": "typed request models with automatic validation and JSON schema", "cost": "a migration of ~40 hand-written validators whose error messages are tested; behaviour changes (coercion rules differ: Pydantic coerces '1' to 1 unless strict)", "decision": "do not add: strict typing is provided by src/webapp/typed.py (no coercion, bool is not a number); see docs/engineering_architecture.md"},
    "Hypothesis": {"adds": "property-based testing with shrinking", "cost": "a development dependency; slower tests unless bounded; flaky-test management (deadlines)", "decision": "candidate dev dependency, not installed here; property checks are written as seeded randomised tests (tests/test_properties_*.py style) until it is available"},
    "Ray": {"adds": "distributed task execution across machines", "cost": "a cluster runtime; serialisation constraints; heavy install", "decision": "keep as the optional 'distributed' extra (src/distributed); not needed on one machine where joblib and the job pool suffice"},
    "Dask": {"adds": "out-of-core and distributed dataframes/arrays", "cost": "scheduler and graph overhead; no dataset here exceeds memory", "decision": "keep as the optional 'distributed' extra only"},
    "OpenTelemetry": {"adds": "standard traces/metrics export (OTLP)", "cost": "SDK and exporter dependencies; a collector to receive anything", "decision": "do not add: request correlation ids, a structured request log and per-job telemetry already exist (src/webapp/obs.py); an exporter can be written against the same records if a collector appears"},
    "Import Linter": {"adds": "declarative import contracts checked in CI", "cost": "a dev dependency; contract syntax separate from the code", "decision": "not installed; its role is covered by scripts/check_architecture.py (layer map + ratcheting baseline, no dependency)"},
    "Plotly": {"adds": "3D surfaces and interactive scientific charts", "cost": "a ~3.5 MB bundle; the app already ships ECharts", "decision": "optional only (as built): the 3D volatility surface uses it when static/vendor/plotly.min.js is present (scripts/vendor_libs.py copies it from a pip install) and falls back to a canvas viewer otherwise"},
}
ECHARTS_NOTE = "ECharts (vendored in src/webapp/static/vendor, Apache-2.0) is the charting library of every workspace; it is a browser asset, not a Python dependency"


def _distribution(names: tuple[str, ...]):
    for n in names:
        try:
            return metadata.distribution(n)
        except metadata.PackageNotFoundError:
            continue
    return None


def _licence(dist) -> str:
    md = dist.metadata
    expr = md.get("License-Expression")
    if expr:
        return expr.strip()
    lic = (md.get("License") or "").strip()
    if lic and len(lic) < 60 and "\n" not in lic:
        return lic
    for c in md.get_all("Classifier") or []:
        if c.startswith("License ::"):
            return c.split("::")[-1].strip()
    return "not stated in package metadata"


def _size_mb(dist) -> float:
    total = 0
    for f in dist.files or []:
        try:
            p = Path(dist.locate_file(f))
            if p.is_file():
                total += p.stat().st_size
        except OSError:
            continue
    return round(total / 1e6, 1)


def _import_seconds(module: str, runs: int = 3) -> float | None:
    times = []
    for _ in range(runs):
        t = time.perf_counter()
        r = subprocess.run([sys.executable, "-c", f"import {module}"], capture_output=True, timeout=180)
        if r.returncode != 0:
            return None
        times.append(time.perf_counter() - t)
    return round(statistics.median(times), 2)


def declared_in(root: Path) -> dict[str, list[str]]:
    """distribution name (lower, '-' normalised) -> where it is declared."""
    out: dict[str, list[str]] = {}

    def add(raw: str, where: str):
        name = raw.strip().split("#")[0].strip()
        if not name or name.startswith(("-", "git+", "http")):
            return
        for sep in (">=", "==", "<=", "~=", "<", ">", "[", ";", " "):
            name = name.split(sep)[0]
        out.setdefault(name.strip().lower().replace("_", "-"), []).append(where)

    py = root / "pyproject.toml"
    if py.exists():
        section = None
        for line in py.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s.startswith("["):
                section = s
                continue
            if section == "[project]" and s.startswith("dependencies"):
                section = "[project.dependencies]"
                continue
            if section in ("[project.dependencies]", "[project.optional-dependencies]"):
                if s.startswith("]"):
                    section = "[project]" if section == "[project.dependencies]" else section
                    continue
                if s.startswith('"') and section == "[project.dependencies]":
                    add(s.strip('",'), "pyproject base")
                elif "=" in s and "[" in s:
                    extra = s.split("=")[0].strip()
                    for item in s.split("[", 1)[1].rsplit("]", 1)[0].split(","):
                        add(item.strip().strip('"'), f"pyproject extra '{extra}'")
    for req in sorted(root.glob("requirements*.txt")):
        for line in req.read_text(encoding="utf-8").splitlines():
            add(line, req.name)
    return out


_SCAN_CACHE: dict[Path, dict[str, dict[str, list[str]]]] = {}


def _scan(base: Path) -> dict[str, dict[str, list[str]]]:
    """Every file under ``base`` parsed ONCE: top-level package name -> {"top": [files importing it at module level], "deferred": [files importing it only inside a function or a try block]}."""
    if base in _SCAN_CACHE:
        return _SCAN_CACHE[base]
    table: dict[str, dict[str, list[str]]] = {}
    for p in sorted(base.rglob("*.py")):
        if "__pycache__" in p.parts:
            continue
        try:
            tree = ast.parse(p.read_text(encoding="utf-8"))
        except (SyntaxError, UnicodeDecodeError):
            continue
        per_file: dict[str, str] = {}

        def visit(node, depth):
            for child in ast.iter_child_nodes(node):
                d = depth + (1 if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Try)) else 0)
                names = []
                if isinstance(child, ast.Import):
                    names = [a.name.split(".")[0] for a in child.names]
                elif isinstance(child, ast.ImportFrom) and not child.level and child.module:
                    names = [child.module.split(".")[0]]
                for n in names:
                    kind = "deferred" if depth > 0 else "top"
                    if per_file.get(n) != "top":
                        per_file[n] = kind
                visit(child, d)

        visit(tree, 0)
        rel = str(p.relative_to(ROOT))
        for n, kind in per_file.items():
            table.setdefault(n, {"top": [], "deferred": []})[kind].append(rel)
    _SCAN_CACHE[base] = table
    return table


def import_users(import_name: str, roots: list[Path]) -> dict:
    """Files that import ``import_name`` (top-level package) split by where and how."""
    top = import_name.split(".")[0]
    result: dict[str, dict] = {}
    for base in roots:
        found = _scan(base).get(top, {"top": [], "deferred": []})
        result[base.name] = {"module_level": found["top"], "deferred_or_guarded": found["deferred"]}
    return result


def collect(measure: bool = True) -> dict:
    declared = declared_in(ROOT)
    roots = [ROOT / "src", ROOT / "scripts", ROOT / "tests"]
    rows = []
    for group, entries in (("specification", SPEC_DEPENDENCIES), ("context", CONTEXT_DEPENDENCIES)):
        for label, dists, imp in entries:
            dist = _distribution(dists)
            users = import_users(imp, roots)
            decl = sorted({w for d in dists for w in declared.get(d.lower(), [])})
            row = {
                "group": group, "name": label, "distribution": dists[0], "import": imp,
                "installed": dist is not None, "version": dist.version if dist else None, "licence": _licence(dist) if dist else None,
                "installed_mb": _size_mb(dist) if dist else None,
                "import_seconds": (_import_seconds(imp.split(".")[0]) if (dist is not None and measure) else None),
                "declared_in": decl,
                "used_by": {k: {"module_level": len(v["module_level"]), "deferred_or_guarded": len(v["deferred_or_guarded"]),
                                "examples": (v["module_level"] + v["deferred_or_guarded"])[:4]} for k, v in users.items()},
                "assessment": ASSESSMENT.get(label) if group == "specification" else None,
            }
            rows.append(row)
    return {"python": sys.version.split()[0], "platform": sys.platform, "measured": measure, "echarts": ECHARTS_NOTE, "rows": rows}


def render(data: dict) -> str:
    lines = [
        "# Dependency evaluation (MASTER_SPEC section 21)", "",
        "Generated by `python scripts/engineering_dependencies.py` from the environment it ran in (Python " + data["python"] + ", " + data["platform"] + "). Nothing is installed by the script. Versions, licences, sizes,",
        "import times and the importing modules are **measured**; the columns *adds / cost / decision* are the **author's assessment**, written in `ASSESSMENT` in the script so they can be reviewed and disputed.",
        "A licence cell reads \"not stated in package metadata\" when the package's own metadata does not say; it is not looked up elsewhere.", "",
        "## Specification list", "",
        "| Dependency | Installed | Licence (metadata) | Size MB | Import s | Declared in | Imported by (src modules: top-level / deferred) | Tests / scripts |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in data["rows"]:
        if r["group"] != "specification":
            continue
        u = r["used_by"]
        lines.append("| {name} | {inst} | {lic} | {size} | {imp} | {decl} | {src} | {ts} |".format(
            name=r["name"], inst=r["version"] or "no", lic=(r["licence"] or "-").replace("|", "/")[:70], size=r["installed_mb"] if r["installed_mb"] is not None else "-",
            imp=r["import_seconds"] if r["import_seconds"] is not None else "-", decl=", ".join(r["declared_in"]) or "no",
            src=f'{u["src"]["module_level"]} / {u["src"]["deferred_or_guarded"]}', ts=f'{u["tests"]["module_level"] + u["tests"]["deferred_or_guarded"]} / {u["scripts"]["module_level"] + u["scripts"]["deferred_or_guarded"]}'))
    lines += ["", "## Assessment (author's judgement; not measured)", "", "| Dependency | What it would add | What it would cost | Decision |", "|---|---|---|---|"]
    for r in data["rows"]:
        a = r["assessment"]
        if a:
            lines.append(f'| {r["name"]} | {a["adds"]} | {a["cost"]} | {a["decision"]} |')
    lines += ["", "## Context packages the assessments refer to", "", "| Package | Installed | Licence | Size MB | Import s | Declared in | Imported by src (top-level / deferred) |", "|---|---|---|---|---|---|---|"]
    for r in data["rows"]:
        if r["group"] == "context":
            u = r["used_by"]["src"]
            lines.append(f'| {r["name"]} | {r["version"] or "no"} | {(r["licence"] or "-")[:60]} | {r["installed_mb"] if r["installed_mb"] is not None else "-"} | {r["import_seconds"] if r["import_seconds"] is not None else "-"} | {", ".join(r["declared_in"]) or "no"} | {u["module_level"]} / {u["deferred_or_guarded"]} |')
    absent = [r["name"] for r in data["rows"] if r["group"] == "specification" and not r["installed"]]
    used_missing = [r["name"] for r in data["rows"] if r["group"] == "specification" and not r["installed"] and (r["used_by"]["src"]["module_level"] + r["used_by"]["src"]["deferred_or_guarded"])]
    lines += ["", "## Findings", "",
              f"* Not installed here ({len(absent)} of {sum(1 for r in data['rows'] if r['group'] == 'specification')} specification entries): {', '.join(absent)}.",
              f"* Of those, imported somewhere in `src` (guarded or deferred, so the feature degrades instead of failing): {', '.join(used_missing) or 'none'}.",
              "* " + data["echarts"] + ".", "* No package was installed or added to a requirements file by this work."]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-measure", action="store_true", help="skip the import-time measurement")
    ap.add_argument("--out-md", type=Path, default=ROOT / "docs" / "engineering_dependencies.md")
    ap.add_argument("--out-json", type=Path, default=ROOT / "reports" / "engineering_dependencies.json")
    args = ap.parse_args(argv)
    data = collect(measure=not args.no_measure)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(data, indent=1), encoding="utf-8")
    args.out_md.write_text(render(data), encoding="utf-8")
    print(f"wrote {args.out_md} and {args.out_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
