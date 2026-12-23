"""The engineering reports are reproducible from the code (MASTER_SPEC section 21): the dependency report names every dependency of the specification and agrees with the environment, nothing the
specification lists was added to the requirements, and the static audit numbers quoted in docs/engineering_architecture.md are the ones the audit script computes now (with ratchets that must not get worse)."""

from __future__ import annotations

import importlib.metadata as md
import json
import re
from pathlib import Path

from scripts import audit_engineering as ae
from scripts import engineering_dependencies as ed

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "engineering_architecture.md"


def test_the_dependency_report_covers_every_dependency_of_the_specification_and_the_installed_state_is_real():
    data = ed.collect(measure=False)
    spec_rows = {r["name"]: r for r in data["rows"] if r["group"] == "specification"}
    wanted = {"NumPy", "SciPy", "Polars", "Arrow", "DuckDB", "Parquet", "Numba", "JAX", "PyTorch", "CVXPY", "Clarabel", "OSQP", "CVXPYLayers", "PyMC", "NumPyro", "MLflow", "Pandera", "Pydantic", "Hypothesis", "Ray",
              "Dask", "OpenTelemetry", "Import Linter", "Plotly"}
    assert wanted <= set(spec_rows)
    for name, r in spec_rows.items():
        try:
            version = md.version(r["distribution"])
        except md.PackageNotFoundError:
            version = None
        assert r["version"] == version, name
        assert r["assessment"] and all(r["assessment"][k] for k in ("adds", "cost", "decision")), name
    assert "ECharts" in data["echarts"]


def test_no_dependency_of_the_specification_that_is_not_already_a_requirement_was_added():
    """'Do not install indiscriminately': none of the specification's optional packages is a BASE requirement. The owner directive of Dec 23 (Part D) installed the approved ones as OPTIONAL groups
    (pyproject `[project.optional-dependencies]`, requirements-<group>.txt); the base `dependencies` list and requirements.txt must still not contain them."""
    import tomllib
    base_txt = (ROOT / "requirements.txt").read_text(encoding="utf-8").lower()
    base_deps = [d.lower() for d in tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["dependencies"]]
    added = ["polars", "numba", "jax", "cvxpy", "clarabel", "osqp", "cvxpylayers", "pymc", "numpyro", "mlflow", "pandera", "pydantic", "hypothesis", "opentelemetry", "import-linter", "plotly"]
    for name in added:
        assert not re.search(rf"^\s*{re.escape(name)}\b", base_txt, re.M), name
        assert not any(re.match(rf"{re.escape(name)}\b", d) for d in base_deps), name


def test_the_committed_dependency_report_matches_the_script_for_everything_that_is_not_a_timing():
    committed = json.loads((ROOT / "reports" / "engineering_dependencies.json").read_text(encoding="utf-8"))
    now = ed.collect(measure=False)
    key = lambda d: {r["name"]: (r["installed"], r["version"], r["declared_in"], r["assessment"]) for r in d["rows"]}      # noqa: E731
    assert key(committed) == key(now), "docs/engineering_dependencies.md is stale: run python scripts/engineering_dependencies.py"
    doc = (ROOT / "docs" / "engineering_dependencies.md").read_text(encoding="utf-8")
    for r in now["rows"]:
        if r["group"] == "specification":
            assert f"| {r['name']} |" in doc


def test_the_audit_numbers_in_the_architecture_document_are_the_ones_the_script_computes_now():
    now = ae.audit()
    doc = DOC.read_text(encoding="utf-8")
    a = now["annotation"]
    assert f"{a['fully_annotated_public_functions']} of {a['public_functions']}" in doc
    assert f"print calls outside the command line: {now['print_calls_outside_cli']['total']}" in doc
    assert f"`except Exception: pass` handlers: {now['hidden_errors']['except_exception_pass']['count']}" in doc
    assert f"global random seeds: {now['randomness']['global_seed']['count']}" in doc


def test_ratchets_the_static_audit_must_not_get_worse():
    now = ae.audit()
    assert now["annotation"]["fraction"] >= 0.575
    assert now["print_calls_outside_cli"]["total"] <= 49
    assert now["hidden_errors"]["bare_except"]["count"] == 0
    assert now["hidden_errors"]["except_exception_pass"]["count"] <= 14
    assert now["randomness"]["global_seed"]["count"] <= 2
    assert now["randomness"]["unseeded_default_rng"]["count"] <= 1


def test_every_yaml_configuration_file_parses_and_is_a_mapping():
    import yaml
    for p in sorted((ROOT / "config").glob("*.yaml")):
        data = yaml.safe_load(p.read_text(encoding="utf-8"))
        assert isinstance(data, dict) or data is None, p.name


def test_the_architecture_and_dependency_numbers_in_the_document_are_the_ones_the_scripts_compute_now():
    from scripts import check_architecture as ca
    report = ca.analyse(ca.build_edges(), packages=ca.packages_of(ca.ROOT / "src"))
    doc = DOC.read_text(encoding="utf-8")
    pairs = len(ca.violation_keys(report))
    assert f"{len(report['upward'])} upward imports in {pairs} (importing file, imported module, kind) entries" in doc
    cyc = report["cycles_module_level"]
    assert len(cyc) == 1 and f"one cycle of {len(cyc[0])} packages" in doc
    rows = [r for r in ed.collect(measure=False)["rows"] if r["group"] == "specification"]
    installed = [r["name"] for r in rows if r["installed"]]
    assert f"of the 24 entries, {len(installed)} are installed here" in doc.replace("\n", " ") and len(rows) == 24
    for name in installed:
        assert name in doc


def test_the_benchmark_tables_in_the_document_are_the_ones_the_committed_report_renders():
    from scripts import benchmark_methods as bm
    report = json.loads((ROOT / "reports" / "benchmarks.json").read_text(encoding="utf-8"))
    doc = DOC.read_text(encoding="utf-8")
    block = doc[doc.index(bm.BEGIN) + len(bm.BEGIN): doc.index(bm.END)].strip()
    assert block == bm.render_table(report).strip(), "run python scripts/benchmark_methods.py --render-doc"
    for r in report["benchmarks"]:
        if "reference" in r:
            assert r["within_tolerance"], r["name"]


def test_the_committed_audit_report_and_the_free_data_guide_are_current():
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    committed = json.loads((root / "reports" / "engineering_audit.json").read_text())
    now = ae.audit()
    assert committed["annotation"]["public_functions"] == now["annotation"]["public_functions"]
    assert committed["annotation"]["fully_annotated_public_functions"] == now["annotation"]["fully_annotated_public_functions"]
    assert "src/webapp/providers.py" not in (root / "docs" / "free_data.md").read_text()
    assert "engineering_architecture.md" in (root / "mkdocs.yml").read_text()
