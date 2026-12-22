"""Round-4 independent verification of the S14.0.27 gate fixes: kinds are collected from ensemble members, nested settings and kinds lists; the request scope (_gated) applies request-level modes to every sub-step;
every response that trains a network carries the gate status; refusals are logged. Bypasses are tried through the real /api routes (job submission stubbed: nothing is trained, no protected segment, saved
experiment or holdout is read), at the library guard, and through new spellings of the same model."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.ml.config import experiment_config
from src.mllab import gate as bg
from src.webapp.api import ApiError
from tests.gate_helpers import default_bundle_prices, record_real_ladder
from tests.ml_helpers import make_bundle
from tests.test_webapp_assets_ml import _app

DS = {"horizon": 42, "target": "fwd_ret_42"}


def M(kind, **params):
    return {"kind": kind, "params": params}


@pytest.fixture(scope="module")
def bundle():
    return make_bundle(n_assets=9, n=1600, seed=3, alpha=0.0, macro=False)


@pytest.fixture()
def app(tmp_path, bundle, monkeypatch):
    monkeypatch.delenv("QUANT_BENCHMARK_GATE", raising=False)
    a = _app(tmp_path, lambda config: bundle, root=tmp_path)
    monkeypatch.setattr(a, "submit_task", lambda label, work, kind="task", lane="compute": {"job": "stub", "label": label})
    return a


def _events(app):
    p = Path(app.root) / "mllab" / "gate_events.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


# ------------------------------------------------------------------------------------------------------------------ what the collector sees
@pytest.mark.parametrize("members,expected", [
    ("lstm,ridge", {"lstm"}), (" lstm , ridge ", {"lstm"}), ("ridge,gcn", {"gcn"}), ("lstm,gat,ridge", {"lstm", "gat"}), ("ridge,lasso", set()),
])
def test_model_kinds_reads_ensemble_member_strings_and_lists(members, expected):
    assert set(bg.neural_in(bg.model_kinds(M("model_ensemble", members=members)))) == expected
    assert set(bg.neural_in(bg.model_kinds(M("model_ensemble", members=members.replace(" ", "").split(","))))) == expected


def test_model_kinds_reads_nested_models_kinds_lists_and_any_depth():
    assert bg.neural_in(bg.model_kinds({"kinds": ["ridge", "lstm"]})) == ["lstm"]
    assert bg.neural_in(bg.model_kinds({"kind": "x", "params": {"a": {"b": {"c": {"kind": "gcn"}}}}})) == ["gcn"]
    assert bg.neural_in(bg.model_kinds({"kind": "ridge", "params": {"base": "tcn"}})) == ["tcn"]
    assert bg.neural_in(bg.model_kinds([{"kind": "ridge"}, {"kind": "vae"}])) == ["vae"]
    assert bg.neural_in(bg.model_kinds({"kind": "x", "params": {"l1": {"l2": {"l3": {"l4": {"l5": {"l6": {"l7": {"kind": "lstm"}}}}}}}}})) == []      # depth is capped at 6 (nothing in the platform nests that deep)


# ------------------------------------------------------------------------------------------------------------------ new spellings of the same model
@pytest.mark.parametrize("model", [M("model_ensemble", members="lstm,ridge"), M("model_ensemble", members=" lstm , ridge "), M("model_ensemble", members="ridge,gcn"), M("model_ensemble", members="gat,ridge,lasso")])
def test_plain_and_spaced_ensemble_members_are_refused_under_the_floor_and_under_request_enforce(app, monkeypatch, model):
    with pytest.raises(ApiError, match="benchmark"):
        app.extra_post["/api/ml/train"]({"model": model, "dataset": DS, "benchmark_gate": "enforce"})
    monkeypatch.setenv("QUANT_BENCHMARK_GATE", "enforce")
    with pytest.raises(ApiError, match="benchmark"):
        app.extra_post["/api/ml/train"]({"model": model, "dataset": DS})


@pytest.mark.parametrize("model", [M("model_ensemble", members="LSTM,ridge"), M("model_ensemble", members=["lstm", "ridge"]), M("model_ensemble", members="model_ensemble,ridge"), M("stable_select", base="lstm"),
                                   M("stable_select", base="gcn"), M("lstm ", ), M("LSTM")])
def test_case_variants_lists_nested_ensembles_and_neural_stable_select_bases_are_refused_by_the_schema(app, model):
    with pytest.raises(ApiError):
        app.extra_post["/api/ml/train"]({"model": model, "dataset": DS})


@pytest.mark.parametrize("members", ["lstm[epochs=1],ridge", "ridge,gcn[hidden=8]", "ridge,patchtst[d_model=16;epochs=1]"])
def test_a_neural_ensemble_member_with_settings_is_covered_by_the_gate_route(app, monkeypatch, members):
    monkeypatch.setenv("QUANT_BENCHMARK_GATE", "enforce")
    with pytest.raises(ApiError, match="benchmark"):
        app.extra_post["/api/ml/train"]({"model": M("model_ensemble", members=members), "dataset": DS})


@pytest.mark.parametrize("members", ["lstm[epochs=1],ridge", "ridge,gcn[hidden=8]"])
def test_a_neural_ensemble_member_with_settings_is_covered_by_the_library_guard(app, monkeypatch, members):
    monkeypatch.setenv("QUANT_BENCHMARK_GATE", "enforce")
    with pytest.raises(ValueError, match="operator requires"):
        bg.guard(experiment_config({"model": M("model_ensemble", members=members), "dataset": DS}))


# ------------------------------------------------------------------------------------------------------------------ request scope, visibility, logging
@pytest.mark.parametrize("path,body", [
    ("/api/ml/train", {"model": M("lstm"), "dataset": DS, "checkpointing": False}),
    ("/api/ml/train", {"model": M("model_ensemble", members="ridge,gcn"), "dataset": DS}),
    ("/api/ml/tune", {"model": M("lstm"), "dataset": DS, "n_trials": 4}),
    ("/api/ml/features/study", {"model": M("gru"), "dataset": DS}),
    ("/api/ml/simulate", {"model": M("lstm"), "dataset": DS}),
    ("/api/ml/compare-strategies", {"models": [M("lstm"), M("ridge")], "dataset": DS}),
    ("/api/ml/search", {"kinds": ["lstm", "ridge"], "n_random": 2, "n_bayes": 0, "dataset": DS}),
])
def test_under_flag_every_route_that_trains_a_network_returns_the_gate_status(app, path, body, monkeypatch):
    monkeypatch.setenv("QUANT_BENCHMARK_GATE", "flag")                                                   # explicit opt-in: the default policy is enforce
    res = app.extra_post[path](body)
    g = res.get("benchmark_gate") or (res.get("training_run") or {}).get("benchmark_gate")
    assert g and g["status"] == "missing" and (g.get("warning") or any(b.get("warning") for b in g.get("builds", []))), (path, res)
    assert _events(app)[-1]["status"] == "missing"


def test_a_comparison_of_several_networks_lists_every_build_and_the_worst_status(app, monkeypatch):
    monkeypatch.setenv("QUANT_BENCHMARK_GATE", "flag")                                                   # explicit opt-in: the default policy is enforce
    res = app.extra_post["/api/ml/compare-strategies"]({"models": [M("lstm"), M("gcn"), M("ridge")], "dataset": DS})
    g = res["benchmark_gate"]
    assert g["status"] == "missing" and {b["kind"] for b in g.get("builds", [g])} >= {"lstm", "gcn"}
    assert not any(e["kind"] == "ridge" for e in _events(app))


def test_a_non_neural_request_has_no_gate_block_and_no_events(app):
    res = app.extra_post["/api/ml/train"]({"model": M("ridge"), "dataset": DS})
    assert "benchmark_gate" not in res and not (res.get("training_run") or {}).get("benchmark_gate") and _events(app) == []


def test_request_level_modes_apply_to_every_sub_step_of_search_and_comparison(app):
    for path, body in (("/api/ml/search", {"kinds": ["lstm"], "n_random": 2, "n_bayes": 0, "dataset": DS}), ("/api/ml/compare-strategies", {"models": [M("lstm"), M("ridge")], "dataset": DS})):
        with pytest.raises(ApiError, match="benchmark"):
            app.extra_post[path]({**body, "benchmark_gate": "enforce"})
        with pytest.raises(ApiError, match="benchmark_override"):
            app.extra_post[path]({**body, "benchmark_gate": "off"})
        ok = app.extra_post[path]({**body, "benchmark_gate": "off", "benchmark_override": "reproducing a published architecture"})
        assert ok["benchmark_gate"]["status"] == "overridden" and ok["benchmark_gate"]["override"] == "reproducing a published architecture"
    rows = _events(app)
    assert any(r["status"] == "overridden" and r["override"] == "reproducing a published architecture" for r in rows)


def test_refused_attempts_are_logged_with_route_mode_kind_horizon_and_reason(app, monkeypatch):
    for path, body in (("/api/ml/train", {"model": M("lstm"), "dataset": DS}), ("/api/ml/tune", {"model": M("gcn"), "dataset": DS, "n_trials": 4}), ("/api/ml/search", {"kinds": ["tcn"], "n_random": 2, "n_bayes": 0, "dataset": DS}),
                       ("/api/ml/compare-strategies", {"models": [M("vae"), M("ridge")], "dataset": DS})):
        with pytest.raises(ApiError):
            app.extra_post[path]({**body, "benchmark_gate": "enforce"})
    rows = [r for r in _events(app) if r["status"] == "refused"]
    assert len(rows) >= 4 and all(r["mode"] == "enforce" and isinstance(r["horizon"], int) and r["reason"] and r["route"] and r["at"] for r in rows)
    assert all(r["horizon"] == 42 for r in rows if "vae" not in r["kind"])                    # the comparison's row is judged in the horizon test below
    assert {"lstm", "gcn", "tcn", "vae"} <= {k for r in rows for k in r["kind"].split("+")}
    monkeypatch.setenv("QUANT_BENCHMARK_GATE", "enforce")
    with pytest.raises(ValueError):
        bg.guard(experiment_config({"model": M("lstm"), "dataset": DS}))
    assert _events(app)[-1]["route"] == "ml.experiments.run_experiment" and _events(app)[-1]["status"] == "refused"


def test_search_with_neural_kinds_is_refused_up_front_under_the_floor_and_a_matching_ladder_lets_it_through(app, monkeypatch):
    """The fixer's change to my test (refuse up front instead of every trial failing in the library guard) is a strict improvement: the request is refused before a job exists, and it is logged."""
    monkeypatch.setenv("QUANT_BENCHMARK_GATE", "enforce")
    body = {"kinds": ["lstm", "gcn"], "n_random": 2, "n_bayes": 0, "generations": 0, "dataset": DS}
    with pytest.raises(ApiError, match="benchmark"):
        app.extra_post["/api/ml/search"](body)
    assert _events(app)[-1]["status"] == "refused" and _events(app)[-1]["route"] == "/api/ml/search"
    record_real_ladder(app.root, (42,), prices=app.builder.default_bundle().prices)
    ok = app.extra_post["/api/ml/search"](body)
    assert ok["job"] == "stub" and ok["benchmark_gate"]["status"] == "satisfied"
    record_real_ladder(app.root, (21,), prices=app.builder.default_bundle().prices)
    with pytest.raises(ApiError):                                                        # a ladder at another horizon is not enough
        app.extra_post["/api/ml/search"]({**body, "dataset": {"horizon": 63, "target": "fwd_ret_63"}})


def test_the_horizon_of_the_gate_is_the_requests_target_suffix_when_no_horizon_is_sent(app, monkeypatch):
    monkeypatch.setenv("QUANT_BENCHMARK_GATE", "enforce")
    record_real_ladder(app.root, (21,), prices=app.builder.default_bundle().prices)
    body = {"kinds": ["lstm"], "n_random": 2, "n_bayes": 0, "dataset": {"target": "fwd_ret_21"}}
    assert app.extra_post["/api/ml/search"](body)["benchmark_gate"]["status"] == "satisfied"
    with pytest.raises(ApiError):
        app.extra_post["/api/ml/search"]({**body, "dataset": {"target": "fwd_ret_5"}})


def test_resume_warm_and_restart_are_gated_and_logged(app, monkeypatch):
    monkeypatch.setenv("QUANT_BENCHMARK_GATE", "flag")                                                   # explicit opt-in: the default policy is enforce
    first = app.extra_post["/api/ml/train"]({"model": M("gru"), "dataset": DS, "run_id": "r4-resume"})
    (Path(first["training_run"]["dir"]) / "metrics.jsonl").write_text("")
    monkeypatch.setenv("QUANT_BENCHMARK_GATE", "enforce")
    n = len([r for r in _events(app) if r["status"] == "refused"])
    for mode in ("restart", "resume", "warm"):
        with pytest.raises(ApiError, match="benchmark|cannot lower"):
            app.extra_post["/api/training/resume"]({"id": "r4-resume", "mode": mode})
    assert len([r for r in _events(app) if r["status"] == "refused"]) >= n + 1


@pytest.mark.parametrize("h", [5, 42])
def test_compare_strategies_checks_the_ladder_at_the_horizon_the_models_are_trained_at(app, monkeypatch, h):
    monkeypatch.setenv("QUANT_BENCHMARK_GATE", "enforce")
    record_real_ladder(app.root, (21,), prices=app.builder.default_bundle().prices)
    with pytest.raises(ApiError, match="benchmark"):
        app.extra_post["/api/ml/compare-strategies"]({"models": [M("lstm"), M("ridge")], "dataset": {"horizon": h, "target": f"fwd_ret_{h}"}})
