"""The scientific dependencies approved by the owner directive (Part D): the declared groups, the registry, the recorded environment and the smoke imports.

Nothing here needs an extra package to PASS: an import or a functional check is skipped when its package is not installed (CI without the extras stays green). The tests that compare the committed
reports with the environment use the same rule as the other dependency report tests: they describe the environment the reports were generated in. No test downloads a model, reads the network or
instantiates a foundation model (chronos-forecasting and timesfm are imported only; ``from_pretrained`` is never called).
"""

from __future__ import annotations

import csv
import importlib.metadata as md
import importlib.util
import json
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from scripts import dependency_registry as reg
from scripts import engineering_dependencies as ed

ROOT = Path(__file__).resolve().parents[1]
PYPROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
EXTRAS = PYPROJECT["optional-dependencies"]


def _norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _req_name(spec: str) -> str:
    return _norm(re.split(r"[<>=!~;\[ ]", spec.strip(), maxsplit=1)[0])


def _installed(dist: str) -> str | None:
    try:
        return md.version(dist)
    except md.PackageNotFoundError:
        return None


# ------------------------------------------------------------------------------------------------------------------------------- the registry
def test_every_registry_entry_has_a_known_group_a_known_role_and_no_duplicates():
    roles = {"production-core", "production-optional", "reference-only", "software-only", "test-only"}
    seen = set()
    for e in reg.APPROVED + reg.SUPPORT:
        assert e["role"] in roles, e["dist"]
        assert e["group"] in reg.GROUPS or e["group"] == "-", e["dist"]
        assert e["purpose"] and e["limits"], e["dist"]
        assert _norm(e["dist"]) not in seen, e["dist"]
        seen.add(_norm(e["dist"]))
    # the ten batches of the directive are all present, in order
    assert sorted({e["batch"] for e in reg.APPROVED}) == list(range(1, 11))
    approved = {_norm(e["dist"]) for e in reg.APPROVED}
    for name in ("pydantic", "polars", "joblib", "sympy", "cvxpy", "osqp", "clarabel", "scs", "cma", "pot", "statsmodels", "arch", "scikit-learn", "linearmodels", "ruptures", "shap", "optuna", "mapie",
                 "pywavelets", "sktime", "statsforecast", "mlforecast", "darts", "pykalman", "hmmlearn", "matplotlib", "plotly", "bokeh", "gudhi", "ripser", "pyvista", "numba", "ray", "jax", "jaxlib",
                 "torchdiffeq", "torchsde", "torchcde", "gpytorch", "lightgbm", "xgboost", "pymc", "numpyro", "arviz", "knockpy", "skfolio", "quantlib", "chronos-forecasting", "timesfm"):
        assert name in approved, name


def test_the_requirement_map_uses_known_classes_names_only_the_listed_rows_and_changes_no_status():
    allowed = {"P29.7.03", "P28.3.04", "P29.3.04", "P29.9.05", "P30.11.01", "P30.11.02", "P30.6.*", "P30.7.*", "P30.9.*", "P28.8.03", "P24.09.01", "P25.01.*", "PDF tests"}
    assert {m["id"] for m in reg.REQUIREMENT_MAP} == allowed
    rows = {r["id"]: r for r in csv.DictReader((ROOT / "tracking" / "phase_ii_requirements.csv").open(encoding="utf-8"))}
    for m in reg.REQUIREMENT_MAP:
        assert m["classes"] and set(m["classes"]) <= set(reg.CLASSIFICATIONS), m["id"]
        assert m["packages"] and m["note"]
        if m["id"] != "PDF tests":
            prefix = m["id"].rstrip("*")
            assert any(i.startswith(prefix) for i in rows), m["id"]
    # the blocked rows are described as blocked: a package never claims a status
    wavelets = next(m for m in reg.REQUIREMENT_MAP if m["id"] == "P29.7.03")
    assert "not resolved" in wavelets["note"] and "Verified" not in wavelets["classes"]
    foundation = next(m for m in reg.REQUIREMENT_MAP if m["id"] == "P29.9.05")
    assert "empirical blocker unchanged" in foundation["classes"]
    assert rows["P29.7.03"]["status"] == "Blocked" and rows["P29.9.05"]["status"] == "Blocked" and rows["P30.6.06"]["status"] == "Blocked"


# ---------------------------------------------------------------------------------------------------------- pyproject groups and requirement files
def test_every_registry_package_is_declared_in_its_group_and_the_unresolvable_ones_in_none():
    for e in reg.APPROVED + reg.SUPPORT:
        name = _norm(e["dist"])
        if e["group"] == "-":
            assert not any(name == _req_name(s) for specs in EXTRAS.values() for s in specs), f"{name} is declared although it cannot share the main environment"
            continue
        specs = [_req_name(s) for s in PYPROJECT["dependencies"]] if e["group"] == "core" else [_req_name(s) for s in EXTRAS[reg.GROUPS[e["group"]][0]]]
        assert name in specs, (name, e["group"])


def test_the_groups_of_the_directive_exist_as_extras_and_as_requirement_files():
    for g, (extra, _) in reg.GROUPS.items():
        if g == "core":
            continue
        assert extra in EXTRAS, extra
    for g in ("research-infra", "econometrics", "optimisation", "bayesian", "deep-learning", "hpc", "visualisation", "document-processing", "reference-verification", "testing"):
        f = ROOT / f"requirements-{g}.txt"
        assert f.exists(), f
        in_file = {_req_name(line) for line in f.read_text(encoding="utf-8").splitlines() if line.strip() and not line.startswith(("#", "-"))}
        in_extra = {_req_name(s) for s in EXTRAS[g]}
        assert in_file == in_extra, (g, in_file ^ in_extra)
    sep = (ROOT / "requirements-timeseries-pandas2.txt").read_text(encoding="utf-8")
    assert all(n in sep for n in ("sktime", "statsforecast", "mlforecast")) and "SEPARATE" in sep


def test_core_dependencies_gained_only_what_the_library_code_already_imports_and_hypothesis_is_a_pinned_test_dependency():
    core = {_req_name(s) for s in PYPROJECT["dependencies"]}
    assert {"networkx", "python-dateutil", "threadpoolctl"} <= core
    for heavy in ("polars", "numba", "jax", "cvxpy", "pymc", "pydantic", "hypothesis", "torch", "plotly", "ray", "quantlib"):
        assert heavy not in core, heavy
    for extra in ("testing", "dev"):
        pins = [s for s in EXTRAS[extra] if _req_name(s) == "hypothesis"]
        assert pins and all("==" in s for s in pins), extra
    # every third-party package that src imports at module level is declared somewhere (base or an extra)
    declared = core | {_req_name(s) for specs in EXTRAS.values() for s in specs}
    top = ed._scan(ROOT / "src")
    dist_of = {"yaml": "pyyaml", "sklearn": "scikit-learn", "dateutil": "python-dateutil", "bs4": "beautifulsoup4", "PIL": "pillow", "fitz": "pymupdf", "charset_normalizer": "charset-normalizer"}
    skip = set(sys.stdlib_module_names) | {"src", "__future__", "experiments", "pytest", "paddleocr", "rapidocr_onnxruntime", "surya", "docling", "anthropic", "ngboost", "sb3_contrib", "stable_baselines3", "gymnasium", "chronos", "timesfm", "PIL"}
    for mod, where in top.items():
        if mod in skip or not where["top"]:
            continue
        assert _norm(dist_of.get(mod, mod)) in declared, f"{mod} is imported at module level by {where['top'][:2]} but declared nowhere"


def test_installed_versions_satisfy_the_declared_constraints():
    from packaging.requirements import Requirement
    bad = []
    for specs in list(EXTRAS.values()) + [PYPROJECT["dependencies"]]:
        for s in specs:
            r = Requirement(s)
            if r.marker is not None and not r.marker.evaluate():
                continue
            v = _installed(r.name)
            if v is not None and not r.specifier.contains(v, prereleases=True):
                bad.append((s, v))
    assert not bad, bad


def test_no_group_is_an_all_extra_that_could_install_a_gpl_solver():
    for specs in EXTRAS.values():
        for s in specs:
            assert "[all" not in s and _req_name(s) != "ecos", s
    assert _installed("ecos") is None


# --------------------------------------------------------------------------------------------------------------- committed reports match the environment
def test_the_committed_environment_report_matches_the_environment_it_describes():
    committed = json.loads((ROOT / "reports" / "dependency_environment.json").read_text(encoding="utf-8"))
    data = ed.collect(measure=False)
    now = ed.environment_report(data)
    assert committed == json.loads(json.dumps(now)), "reports/dependency_environment.json is stale: run python scripts/engineering_dependencies.py"
    assert set(committed["packages"]) == {e["dist"] for e in reg.APPROVED}


def test_the_dependency_document_lists_every_approved_package_and_every_mapped_requirement():
    doc = (ROOT / "docs" / "engineering_dependencies.md").read_text(encoding="utf-8")
    assert "Dependency to requirement mapping" in doc and "Separate virtual environments" in doc and "Incompatibilities and removals" in doc
    for e in reg.APPROVED + reg.SUPPORT:
        assert f"| {e['dist']} |" in doc, e["dist"]
    for m in reg.REQUIREMENT_MAP:
        assert f"| {m['id']} |" in doc, m["id"]
    log = (ROOT / "docs" / "dependency_install_log.md").read_text(encoding="utf-8")
    for n in range(1, 11):
        assert f"Batch {n} " in log, n


def test_the_recorded_verification_covers_every_approved_package_and_records_the_removals():
    ver = json.loads((ROOT / "reports" / "dependency_verification.json").read_text(encoding="utf-8"))
    assert set(ver["packages"]) >= {e["dist"] for e in reg.APPROVED}
    assert [b["batch"] for b in ver["batches"]] == list(range(1, 11))
    assert any("sktime" in i["package"] for i in ver["incompatibilities"]) and any("statsforecast" in i["package"] for i in ver["incompatibilities"])
    assert ver["separate_venvs"] and "ts-pandas2" in ver["separate_venvs"][0]["path"]
    # after every batch the only `pip check` line ever reported was the pre-existing torch / nvidia-nccl one, and it disappeared in batch 7
    for b in ver["batches"]:
        assert all("nvidia-nccl-cu13" in line or line == "No broken requirements found." for line in b["pip_check"]), b["batch"]


def test_numpy_pandas_scipy_torch_were_not_changed_by_the_installs():
    ver = json.loads((ROOT / "reports" / "dependency_environment.json").read_text(encoding="utf-8"))
    core = ver["core"]
    for name in ("numpy", "pandas", "scipy", "torch"):
        assert core[name] == _installed(name), name


# ------------------------------------------------------------------------------------------------------------------------------ smoke imports
_APPROVED_IMPORTS = {e["dist"]: e["import"] for e in reg.APPROVED if e["group"] != "-"}


@pytest.fixture(scope="module")
def import_results() -> dict:
    """Import every installed approved package in ONE fresh interpreter (heavy stacks such as jax and ray are kept out of the test process). Offline: no model hub access."""
    todo = {d: m for d, m in _APPROVED_IMPORTS.items() if _installed(d) is not None}
    code = (
        "import importlib, json, sys\nres = {}\nfor dist, mod in json.loads(sys.argv[1]).items():\n    try:\n        importlib.import_module(mod)\n        res[dist] = 'ok'\n"
        "    except BaseException as e:\n        res[dist] = type(e).__name__ + ': ' + str(e)[:200]\nprint(json.dumps(res))\n"
    )
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "OMP_NUM_THREADS": "1"}
    out = subprocess.run([sys.executable, "-c", code, json.dumps(todo)], capture_output=True, text=True, timeout=600, env=env, cwd="/tmp")
    assert out.returncode == 0, out.stderr[-500:]
    return json.loads(out.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("dist", sorted(_APPROVED_IMPORTS))
def test_approved_package_imports_when_installed(dist, import_results):
    if _installed(dist) is None:
        pytest.skip(f"{dist} is not installed here")
    assert import_results[dist] == "ok", import_results[dist]


def test_importing_the_foundation_packages_downloads_no_weights_and_creates_no_hub_cache(import_results):
    for dist in ("chronos-forecasting", "timesfm"):
        if _installed(dist) is None:
            pytest.skip(f"{dist} is not installed here")
        assert import_results[dist] == "ok"
    if os.environ.get("HF_HOME") is None and Path("~/.cache/huggingface/hub").expanduser().exists():
        # an existing cache is the owner's business; what must hold is that no chronos / timesfm model directory was created by this work
        names = [p.name for p in Path("~/.cache/huggingface/hub").expanduser().iterdir()]
        assert not any("chronos" in n.lower() or "timesfm" in n.lower() for n in names)


def test_the_installed_numerics_were_not_downgraded_next_to_the_scientific_packages():
    np = pytest.importorskip("numpy")
    assert tuple(int(x) for x in np.__version__.split(".")[:2]) >= (2, 0)
    pd = pytest.importorskip("pandas")
    assert int(pd.__version__.split(".")[0]) >= 2


# ------------------------------------------------------------------------------------------------------------- small functional checks (no network)
def test_cvxpy_solvers_agree_on_a_small_qp_and_ecos_is_absent():
    cp = pytest.importorskip("cvxpy")
    import numpy as np
    x = cp.Variable(2)
    prob = cp.Problem(cp.Minimize(cp.sum_squares(x - np.array([1.0, 2.0]))), [x >= 0, cp.sum(x) == 1])
    sols = {}
    for solver in ("CLARABEL", "OSQP", "SCS"):
        if solver not in cp.installed_solvers():
            continue
        prob.solve(solver=solver)
        sols[solver] = x.value.copy()
    assert "CLARABEL" in sols
    for v in sols.values():
        np.testing.assert_allclose(v, [0.0, 1.0], atol=1e-3)
    assert "ECOS" not in cp.installed_solvers()


def test_cma_minimises_a_sphere():
    cma = pytest.importorskip("cma")
    es = cma.CMAEvolutionStrategy(2 * [1.0], 0.5, {"verbose": -9, "seed": 1})
    es.optimize(lambda v: float(sum(t * t for t in v)), iterations=80)
    assert es.result.fbest < 1e-6


def test_pot_earth_mover_distance_of_identical_marginals_on_a_symmetric_cost_is_zero():
    """In a subprocess: importing POT imports jax when it is installed, and jax sets process-wide environment variables that the isolation guard of conftest.py forbids a test to leave behind."""
    if _installed("POT") is None:
        pytest.skip("POT is not installed here")
    code = "import numpy as np, ot; print(ot.emd2([0.5, 0.5], [0.5, 0.5], np.array([[0.0, 1.0], [1.0, 0.0]])))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300, cwd="/tmp")
    assert out.returncode == 0, out.stderr[-400:]
    assert float(out.stdout.strip().splitlines()[-1]) == pytest.approx(0.0)


def test_pywavelets_haar_decomposition_matches_the_hand_computation_and_reconstructs_exactly():
    pywt = pytest.importorskip("pywt")
    import numpy as np
    x = np.arange(8.0)
    a, d = pywt.wavedec(x, "haar", level=1)
    np.testing.assert_allclose(a[:2], [(0 + 1) / np.sqrt(2), (2 + 3) / np.sqrt(2)])
    np.testing.assert_allclose(d, np.full(4, -1 / np.sqrt(2)))
    np.testing.assert_allclose(pywt.waverec([a, d], "haar"), x, atol=1e-12)


def test_quantlib_black_formula_equals_the_closed_form_independent_of_the_platform_code():
    ql = pytest.importorskip("QuantLib")
    from math import erf, sqrt
    s = k = 100.0
    sig = 0.2
    d1 = sig / 2.0
    n = lambda v: 0.5 * (1 + erf(v / sqrt(2)))      # noqa: E731
    closed = s * n(d1) - k * n(d1 - sig)
    assert ql.blackFormula(ql.Option.Call, k, s, sig) == pytest.approx(closed, rel=1e-9)


def test_sympy_confirms_the_ito_correction_of_geometric_brownian_motion():
    sp = pytest.importorskip("sympy")
    mu, sigma, t = sp.symbols("mu sigma t", positive=True)
    # E[exp(mu t + sigma W_t - sigma^2 t / 2)] = exp(mu t): the lognormal mean with the Ito correction
    mean_log = mu * t - sigma ** 2 * t / 2
    var_log = sigma ** 2 * t
    assert sp.simplify(sp.exp(mean_log + var_log / 2) - sp.exp(mu * t)) == 0


def test_ripser_finds_the_loop_of_a_circle_and_polars_roundtrips_a_frame():
    np = pytest.importorskip("numpy")
    ripser = pytest.importorskip("ripser")
    th = np.linspace(0, 2 * np.pi, 30, endpoint=False)
    dgms = ripser.ripser(np.c_[np.cos(th), np.sin(th)])["dgms"]
    life = dgms[1][:, 1] - dgms[1][:, 0]
    assert len(life) >= 1 and life.max() > 1.0
    pl = pytest.importorskip("polars")
    df = pl.DataFrame({"a": [1, 2, 3], "b": [0.5, 1.5, 2.5]})
    assert df.select((pl.col("a") * pl.col("b")).sum()).item() == pytest.approx(0.5 + 3.0 + 7.5)


def test_pyvista_builds_a_mesh_without_rendering_a_render_needs_system_libraries():
    pv = pytest.importorskip("pyvista")
    sphere = pv.Sphere()
    assert sphere.n_points > 100 and sphere.area == pytest.approx(3.1255, rel=1e-3)


def test_pip_check_reports_no_broken_requirements():
    out = subprocess.run([sys.executable, "-m", "pip", "check"], capture_output=True, text=True, timeout=120)
    if "No module named pip" in out.stderr:
        pytest.skip("pip is not available")
    assert out.returncode == 0, out.stdout[-800:]


def test_the_separate_virtual_environment_for_the_pandas_two_packages_works_when_it_exists():
    py = Path("/home/user/venvs/ts-pandas2/bin/python")
    if not py.exists():
        pytest.skip("the separate virtual environment is not on this machine")
    out = subprocess.run([str(py), "-c", "import pandas, sktime, statsforecast, mlforecast; print(pandas.__version__)"], capture_output=True, text=True, timeout=300, cwd="/tmp")
    assert out.returncode == 0, out.stderr[-400:]
    assert out.stdout.strip().startswith("2.")
    # and the main environment must not have them: they would have downgraded pandas
    for d in ("sktime", "statsforecast", "mlforecast"):
        assert importlib.util.find_spec(d) is None, d
