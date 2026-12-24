"""The task-specific benchmark policies on the real routes (owner decision 1): distributional MDN / ProbabilisticNN, the network GNN, deep hedging, the mathlib neural SDE, ``ml_factor_model`` mlp, the Chronos / TimesFM guard,
the Scenarios generators and the ``/api/ml/benchmark-policies`` report.

Formal (the default) runs the policy's baselines on the same partition and returns the verdict; ``research_mode: "exploratory"`` is an explicit opt-in that labels the output ``unvalidated``; the operator floor removes it; a
policy without a runner refuses a formal run. A failed benchmark is returned and stored, not raised. Real (small) runs; nothing is stubbed except background-job scheduling."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from src.benchmarks import policy as pol
from src.webapp.api import ApiError
from tests.ml_helpers import make_bundle
from tests.test_webapp_assets_ml import _app, _safe, wait

warnings.filterwarnings("ignore")


@pytest.fixture()
def app(tmp_path, monkeypatch):
    monkeypatch.delenv("QUANT_BENCHMARK_GATE", raising=False)
    monkeypatch.setenv("QUANT_APP_ROOT", str(tmp_path))
    bundle = make_bundle(n_assets=6, n=1500, seed=3, alpha=0.0, macro=False)
    return _app(tmp_path, lambda config: bundle, root=tmp_path)


def run(app, path, body, timeout=900.0):
    res = app.extra_post[path](body)
    if "job" in res and not ({"data_kind", "validation_status"} & set(res)):
        job = wait(app, res, timeout)
        assert job["status"] == "done", job.get("error")
        return _safe(job["result"])
    return _safe(res)


def events(app):
    return pol.read(app.root, pol.EVENTS)


# ---------------------------------------------------------------------------------------------------------------- network GNN
GNN = {"n_dates": 300, "n_assets": 10, "epochs": 25, "hidden": 8, "seed": 0}


def test_gnn_formal_returns_the_benchmark_verdict_per_graph_model_and_stores_it(app):
    out = run(app, "/api/network/gnn", {**GNN, "models": ["mlp", "gcn"]})
    st = out["benchmark_policy"]["gcn"]
    assert out["validation_status"] in (pol.PASSED, pol.FAILED) and st["policy"] == "network.gnn" and st["source"] == "simulated"
    assert st["promotion_eligible"] is False and not pol.promotion_check(st)[0]                              # a simulated task never makes a model promotion-eligible
    assert set(st["baselines"]) >= {"ridge_own", "mlp_no_graph", "ridge_neighbour_mean"}
    assert len(pol.read(app.root)) == 1 and pol.read(app.root)[0]["verdict"] in ("passed", "failed")


def test_gnn_exploratory_is_labelled_unvalidated_and_stores_no_record(app):
    out = run(app, "/api/network/gnn", {**GNN, "models": ["gcn"], "research_mode": "exploratory"})
    assert out["validation_status"] == "unvalidated" and out["benchmark_policy"]["promotion_eligible"] is False and "UNVALIDATED" in out["benchmark_policy"]["label"]
    assert pol.read(app.root) == [] and events(app)[-1]["tier"] == "exploratory"


def test_gnn_without_a_graph_model_is_library_execution_and_needs_no_certificate(app):
    out = run(app, "/api/network/gnn", {**GNN, "models": ["mlp"]})
    assert "benchmark_policy" not in out and pol.read(app.root) == []


def test_gnn_bad_research_mode_is_a_400_and_the_operator_floor_removes_the_exploratory_mode(app, monkeypatch):
    with pytest.raises(ApiError):
        app.extra_post["/api/network/gnn"]({**GNN, "research_mode": "yes"})
    monkeypatch.setenv("QUANT_BENCHMARK_GATE", "enforce")
    with pytest.raises(ApiError, match="QUANT_BENCHMARK_GATE=enforce"):
        app.extra_post["/api/network/gnn"]({**GNN, "models": ["gcn"], "research_mode": "exploratory"})
    assert run(app, "/api/network/gnn", {**GNN, "models": ["gcn"]})["validation_status"] in (pol.PASSED, pol.FAILED)      # formal stays available under the floor


# ---------------------------------------------------------------------------------------------------------------- distributional
WF = {"source": "simulated", "n_obs": 1100, "horizon": 5, "stride": 5, "min_train": 600, "refit_every": 100, "seed": 0}


def test_distributional_formal_walkforward_benchmarks_the_neural_model_against_the_four_baselines(app):
    out = run(app, "/api/distribution/walkforward", {**WF, "models": ["mdn"], "evidence": False})
    assert out["validation_status"] in (pol.PASSED, pol.FAILED) and "mdn" in str(out["benchmark_policy"])
    rec = pol.read(app.root)[-1]
    assert rec["policy"] == "dist.mdn_pnn" and {"constant_normal", "constant_student_t", "historical", "vol_scaled_normal"} <= set(rec["baselines"])
    assert rec["partition"]["n_eval"] >= 10 and rec["source"] == "simulated"


def test_distributional_exploratory_and_other_neural_variants(app):
    out = run(app, "/api/distribution/walkforward", {**WF, "models": ["mdn"], "research_mode": "exploratory", "evidence": False})
    assert out["validation_status"] == "unvalidated" and not pol.promotion_check(out["benchmark_policy"])[0]
    with pytest.raises(ApiError, match="no formal benchmark runner"):                                          # a neural model on a variant without a runner is refused in formal mode
        app.extra_post["/api/distribution/worlds"]({"world": "hetero", "models": ["mdn"], "n_train": 400, "n_test": 400})
    w = run(app, "/api/distribution/worlds", {"world": "hetero", "models": ["mdn"], "n_train": 400, "n_test": 400, "research_mode": "exploratory"})
    assert w["validation_status"] == "unvalidated"


def test_distributional_non_neural_models_need_no_certificate(app):
    out = run(app, "/api/distribution/walkforward", {**WF, "models": ["constant_normal", "constant_student_t"], "evidence": False})
    assert "benchmark_policy" not in out and "validation_status" not in out
    w = run(app, "/api/distribution/worlds", {"world": "hetero", "models": ["constant_normal"], "n_train": 400, "n_test": 400})
    assert "validation_status" not in w


# ---------------------------------------------------------------------------------------------------------------- deep hedging
HEDGE = {"kind": "deep", "K": 100, "T": 0.25, "sigma": 0.2, "cost_bps": 20, "steps": 8, "iterations": 10, "batch": 256, "risk_aversion": 1.0, "seed": 0}


def test_deep_hedging_formal_is_benchmarked_against_no_hedge_and_delta_and_is_never_promotable(app):
    out = run(app, "/api/optionslab/hedging", HEDGE)
    st = out["benchmark_policy"]
    assert out["validation_status"] in (pol.PASSED, pol.FAILED) and st["policy"] == "hedging.deep" and st["promotion_eligible"] is False
    rec = pol.read(app.root)[-1]
    assert {"none", "delta"} <= set(rec["baselines"]) and rec["candidate"]["cvar95_loss"] is not None and rec["source"] == "simulated"


def test_deep_hedging_exploratory_is_labelled(app):
    out = run(app, "/api/optionslab/hedging", {**HEDGE, "research_mode": "exploratory"})
    assert out["validation_status"] == "unvalidated" and pol.read(app.root) == []


# ---------------------------------------------------------------------------------------------------------------- mathlib neural SDE: library demo vs research use
def test_neural_sde_on_generated_paths_is_library_execution_and_on_your_series_needs_the_exploratory_opt_in():
    from src.mathlib import catalog, registry
    import importlib
    import src.webapp.mathlib_api  # noqa: F401  - the web API layer installs the benchmark-policy research-mode resolver into the neural-SDE demo

    for m in catalog.DEMO_MODULES:
        importlib.import_module("src.mathlib." + m)
    fn = registry.METHODS["calculus.neural_sde"]["fn"]
    series = list(np.cumsum(np.random.default_rng(0).standard_normal(400)) * 0.1)
    base = {"model": "ou", "kappa": 2.0, "theta": 0.5, "sigma": 0.6, "paths": 2, "steps": 300, "dt": 0.1, "epochs": 50, "hidden": 4, "seed": 0, "x": []}
    demo = fn({**base, "research_mode": "formal"})
    assert demo["source"] == "simulated" and demo["validation_status"] == "unvalidated" and "library demonstration" in demo["benchmark_policy"]
    with pytest.raises(ValueError, match="sde.neural"):
        fn({**base, "x": series, "research_mode": "formal"})
    out = fn({**base, "x": series, "research_mode": "exploratory"})
    assert out["validation_status"] == "unvalidated" and out["source"] == "user_file"


# ---------------------------------------------------------------------------------------------------------------- policy-defined, runner-less architectures
@pytest.mark.parametrize("pid", sorted({"sde.neural", "pinn", "graph.forecast", "rl.deep"}))
def test_a_policy_without_a_runner_refuses_formal_and_labels_exploratory(app, pid):
    with pytest.raises(ValueError, match="NOT implemented"):
        pol.gate_inline(app.root, pid, {}, "/test")
    assert pol.gate_inline(app.root, pid, {"research_mode": "exploratory"}, "/test") == "exploratory"
    st = pol.exploratory_status(pid)
    assert st["validation_status"] == "unvalidated" and st["runner_status"] == "not_implemented"


# ---------------------------------------------------------------------------------------------------------------- ml_factor_model mlp and the Chronos / TimesFM guard
def test_factor_mlp_is_refused_without_a_ladder_and_a_ridge_factor_model_is_not(app, monkeypatch):
    from src.strategies.factor_models import MLFactorModel

    data = app.builder.default_bundle()
    monkeypatch.setattr("src.mllab.gate.app_root", lambda: app.root)
    with pytest.raises(ValueError, match="benchmark ladder"):
        MLFactorModel(kind="mlp").score(data)


def test_tsfm_guard_refuses_without_a_ladder_naming_the_baselines(app, monkeypatch):
    from src.strategies import deep

    class Fake:
        name, horizon = "chronos", 21

    data = app.builder.default_bundle()
    monkeypatch.setattr("src.mllab.gate.app_root", lambda: app.root)
    with pytest.raises(ValueError, match="benchmark ladder"):
        deep._tsfm_guard(Fake(), data)


# ---------------------------------------------------------------------------------------------------------------- scenarios
def test_scenarios_formal_run_benchmarks_a_learned_generator_and_exploratory_labels_it(app, monkeypatch):
    pytest.importorskip("torch")
    from src.scenarios import report

    monkeypatch.setattr(report, "PRESETS", {**report.PRESETS, "wgan_gp": {"steps": 30, "hidden": 8, "layers": 1, "latent": 4}})
    body = {"generators": ["bootstrap", "wgan_gp"], "horizon": 5, "n": 100, "seed": 0}
    out = run(app, "/api/scenarios/run", {**body, "research_mode": "exploratory"})
    assert out["validation_status"] == "unvalidated" and pol.read(app.root) == []
    formal = run(app, "/api/scenarios/run", body)
    assert formal["validation_status"] in (pol.PASSED, pol.FAILED) and pol.read(app.root)[-1]["policy"] == "scenario.generative"
    assert {"bootstrap", "copula"} <= set(pol.read(app.root)[-1]["baselines"])
    plain = run(app, "/api/scenarios/run", {"generators": ["bootstrap"], "horizon": 5, "n": 100, "seed": 0})            # a classical generator needs no certificate
    assert "validation_status" not in plain


# ---------------------------------------------------------------------------------------------------------------- report route
# RETIRED (S14.0.27 fixer, Dec 24): premise superseded: the API status of the discrepancy is now the A-001 amendment, no longer awaiting approval. Re-baselined in tests/test_s14027_fixer_rebaseline.py; the assertions below are kept unedited as the record of the old premise.
@pytest.mark.skip(reason="RETIRED: the API status of the discrepancy is now the A-001 amendment, no longer awaiting approval; see tests/test_s14027_fixer_rebaseline.py")
def test_the_benchmark_policies_route_lists_coverage_targets_and_events(app):
    rep = _safe(app.extra_get["/api/ml/benchmark-policies"]({}))
    assert {p["policy"] for p in rep["policies"]} >= {"dist.mdn_pnn", "scenario.generative", "network.gnn", "hedging.deep"}
    assert [t["target"] for t in rep["targets"]] == ["excess_ret", "rank", "riskadj", "resid_ret", "sector_ret"]
    assert rep["spec_discrepancy"]["status"].startswith("AWAITING OWNER APPROVAL")
    run(app, "/api/network/gnn", {**GNN, "models": ["gcn"], "research_mode": "exploratory"})
    rep = _safe(app.extra_get["/api/ml/benchmark-policies"]({}))
    assert any(e["policy"] == "network.gnn" and e["tier"] == "exploratory" for e in rep["events"])


def test_the_gate_status_route_points_at_the_policy_registry(app):
    st = _safe(app.extra_get["/api/ml/benchmark-gate"]({}))
    assert st["policy_registry"] == "/api/ml/benchmark-policies" and "excess_ret" in st["target_families"] and "sector_ret" in st["target_families"]


# ---------------------------------------------------------------------------------------------------------------- bypass found by the coverage audit: assets.option_models.hedge_report (CLI `quant models`, /api/models)
def test_the_models_hedge_report_judges_its_deep_hedger_against_no_hedge_and_delta_and_is_never_promotable():
    pytest.importorskip("torch")
    from src.assets import option_models as om

    spec = {"S": 100.0, "K": 100.0, "T": 0.25, "call": True, "expiry": "2030-01-01", "dte": 91}
    inputs = {"r": 0.0, "q": 0.0, "sigma": 0.2, "cost": 0.002, "steps": 8, "ra": 1.0, "paths": 600, "seed": 0}
    monkey = om.DEEP_HEDGE
    saved = dict(monkey)
    monkey.update(iterations=6, min_iterations=6, batch=128)
    try:
        data, _w, _n = om.hedge_report("t", spec, inputs)
    finally:
        monkey.clear()
        monkey.update(saved)
    deep = data["deep"]
    assert deep["validation_status"] in (pol.PASSED, pol.FAILED, pol.UNVALIDATED) and deep["benchmark_policy"]["promotion_eligible"] is False
    assert not pol.promotion_check(deep["benchmark_policy"])[0]


def test_the_scenarios_cli_labels_an_exploratory_learned_generator_and_refuses_it_under_the_operator_floor(tmp_path, monkeypatch, capsys):
    """Bypass found by the coverage audit: ``quant scenarios`` called ``report.run`` with no policy at all."""
    pytest.importorskip("torch")
    import pandas as pd

    from src.cli import main
    from src.scenarios import report

    monkeypatch.setattr(report, "PRESETS", {**report.PRESETS, "wgan_gp": {"steps": 20, "hidden": 8, "layers": 1, "latent": 4}})
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2018-01-01", periods=800)
    prices = pd.DataFrame(100 * np.cumprod(1 + 0.01 * rng.standard_normal((800, 2)), axis=0), index=idx, columns=["X0", "X1"])
    path = tmp_path / "p.csv"
    prices.to_csv(path)
    monkeypatch.setenv("QUANT_APP_ROOT", str(tmp_path))
    monkeypatch.delenv("QUANT_BENCHMARK_GATE", raising=False)
    argv = ["scenarios", "X0", "X1", "--prices", str(path), "--generators", "bootstrap", "wgan_gp", "--horizon", "5", "--n", "100"]
    assert main(argv + ["--research-mode", "exploratory"]) == 0
    assert "unvalidated" in capsys.readouterr().err
    monkeypatch.setenv("QUANT_BENCHMARK_GATE", "enforce")
    assert main(argv + ["--research-mode", "exploratory"]) == 2
    assert "QUANT_BENCHMARK_GATE=enforce" in capsys.readouterr().err


def test_neural_sde_demo_without_an_installed_resolver_refuses_a_user_series_fail_closed():
    pytest.importorskip("torch")
    from src.mathlib import demo_nsde, registry

    fn = registry.METHODS["calculus.neural_sde"]["fn"]
    series = list(np.cumsum(np.random.default_rng(0).standard_normal(400)) * 0.1)
    base = {"model": "ou", "kappa": 2.0, "theta": 0.5, "sigma": 0.6, "paths": 2, "steps": 300, "dt": 0.1, "epochs": 50, "hidden": 4, "seed": 0, "x": series}
    saved = demo_nsde._research_mode_resolver                                                     # noqa: SLF001
    demo_nsde.set_research_mode_resolver(None)
    try:
        for mode in ("formal", "exploratory"):
            with pytest.raises(ValueError, match="no research-mode resolver"):
                fn({**base, "research_mode": mode})
        assert fn({**base, "x": [], "research_mode": "formal"})["source"] == "simulated"          # the generated-path library demonstration needs no gate
    finally:
        demo_nsde.set_research_mode_resolver(saved)


def test_mathlib_package_does_not_import_the_benchmarks_package():
    import ast, pathlib
    root = pathlib.Path(__file__).resolve().parents[1] / "src" / "mathlib"
    for f in root.glob("*.py"):
        for n in ast.walk(ast.parse(f.read_text())):
            names = [n.module or ""] if isinstance(n, ast.ImportFrom) else [a.name for a in n.names] if isinstance(n, ast.Import) else []
            assert not any("benchmarks" in x for x in names), f
