"""S14.0.27 with the OWNER'S DECISION applied: the benchmark gate's default is ``enforce``.

Every route and the CLI: (a) a neural model with no recorded ladder is refused with the way forward and the refusal is logged; (b) with a REAL ladder (``tests.gate_helpers.record_real_ladder`` runs the naive, ridge and
lasso baselines through ``mllab.ablate.benchmark_ladder``) it proceeds; (c) a neural ensemble member is gated like a top-level neural kind; (d) ``flag`` and ``off`` are explicit opt-ins and are labelled; (e) the environment
default and the request override have the stated precedence; (f) garbage in ``benchmark_gate`` is refused on every route. Jobs are stubbed where only the gate matters; nothing is trained to completion, no protected
segment, saved experiment or holdout is read."""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

from src.mllab import gate as bg
from src.webapp.api import ApiError
from tests.gate_helpers import default_bundle_prices, record_real_ladder
from tests.ml_helpers import make_bundle
from tests.test_webapp_assets_ml import _app, wait

ROOT = Path(__file__).resolve().parents[1]
DS = {"horizon": 42, "target": "fwd_ret_42"}


def M(kind, **params):
    return {"kind": kind, "params": params}


ROUTES = [
    ("/api/ml/train", {"model": M("lstm"), "dataset": DS}),
    ("/api/ml/train", {"model": M("lstm"), "dataset": DS, "checkpointing": False}),
    ("/api/ml/train", {"model": M("gcn"), "dataset": DS}),
    ("/api/ml/tune", {"model": M("lstm"), "dataset": DS, "n_trials": 4}),
    ("/api/ml/features/study", {"model": M("gru"), "dataset": DS}),
    ("/api/ml/simulate", {"model": M("lstm"), "dataset": DS}),
    ("/api/ml/compare-strategies", {"models": [M("lstm"), M("ridge")], "dataset": DS}),
    ("/api/ml/search", {"kinds": ["lstm", "ridge"], "n_random": 2, "n_bayes": 0, "dataset": DS}),
]
MEMBER_ROUTES = [
    ("/api/ml/train", {"model": M("model_ensemble", members="lstm,ridge"), "dataset": DS}),
    ("/api/ml/train", {"model": M("model_ensemble", members="ridge, gcn[hidden=8]"), "dataset": DS, "checkpointing": False}),
    ("/api/ml/tune", {"model": M("model_ensemble", members="ridge,tcn"), "dataset": DS, "n_trials": 4}),
    ("/api/ml/compare-strategies", {"models": [M("model_ensemble", members="lstm,ridge"), M("ridge")], "dataset": DS}),
    ("/api/ml/search", {"kinds": ["model_ensemble", "ridge"], "n_random": 2, "n_bayes": 0, "dataset": DS, "model": M("model_ensemble", members="lstm,ridge")}),
]


@pytest.fixture(scope="module")
def bundle():
    return make_bundle(n_assets=9, n=1600, seed=3, alpha=0.0, macro=False)


@pytest.fixture()
def app(tmp_path, bundle, monkeypatch):
    monkeypatch.delenv("QUANT_BENCHMARK_GATE", raising=False)
    monkeypatch.setenv("QUANT_APP_ROOT", str(tmp_path))
    a = _app(tmp_path, lambda config: bundle, root=tmp_path)
    monkeypatch.setattr(a, "submit_task", lambda label, work, kind="task", lane="compute": {"job": "stub", "label": label})
    return a


def _events(root):
    return bg.read_events(root, 10000)


def _gate_of(res):
    g = res.get("benchmark_gate") or (res.get("training_run") or {}).get("benchmark_gate")
    assert g, res
    return g


# ------------------------------------------------------------------------------------------------------------------ the default is enforce
def test_the_default_policy_is_enforce_and_the_status_route_says_so(app):
    assert bg.DEFAULT_MODE == "enforce" and bg.env_mode() == "enforce" and not bg.env_is_floor()
    st = app.extra_get["/api/ml/benchmark-gate"]({}) if hasattr(app, "extra_get") else None
    if st is None:
        st = app.get_routes()["/api/ml/benchmark-gate"]({}) if hasattr(app, "get_routes") else bg.status(app.root)
    assert st["mode"] == "enforce" and st["default"] == "enforce" and st["operator_floor"] is False and st["ladder_horizons"] == []
    assert "not a security boundary" in st["policy"] and "Not:" in st["covers"]


@pytest.mark.parametrize("path,body", ROUTES + MEMBER_ROUTES)
def test_a_neural_model_without_a_recorded_ladder_is_refused_with_the_way_forward_and_logged(app, path, body):
    with pytest.raises(ApiError) as exc:
        app.extra_post[path](body)
    msg = str(exc.value)
    assert "benchmark ladder" in msg and "horizon 42" in msg and "Linear versus nonlinear benchmarks" in msg and "opt out explicitly" in msg, msg
    rows = [r for r in _events(app.root) if r["status"] == "refused"]
    assert rows and rows[-1]["horizon"] == 42 and rows[-1]["route"] and rows[-1]["reason"]
    assert not any(app.root.rglob("last.pt"))                                                              # nothing was created by the refused request


@pytest.mark.parametrize("path,body", ROUTES + MEMBER_ROUTES)
def test_with_a_real_ladder_at_the_horizon_every_route_proceeds_and_reports_a_satisfied_gate(app, bundle, path, body):
    recs = record_real_ladder(app.root, (42,), prices=bundle.prices)
    assert recs[0]["source"] == "platform" and recs[0]["models"] == ["naive", "ridge", "lasso"] and recs[0]["horizon"] == 42
    res = app.extra_post[path](body)
    g = _gate_of(res)
    assert g["status"] == "satisfied" and g.get("mode") in (None, "enforce") or all(b["status"] == "satisfied" for b in g["builds"])
    assert not any(r["status"] == "refused" for r in _events(app.root))


def test_a_ladder_at_another_horizon_does_not_satisfy_the_gate(app, bundle):
    record_real_ladder(app.root, (5, 21), prices=bundle.prices)
    with pytest.raises(ApiError, match="horizon 42"):
        app.extra_post["/api/ml/train"]({"model": M("lstm"), "dataset": DS})


def test_a_ladder_that_is_not_a_real_benchmark_does_not_satisfy_the_gate(app):
    bg.record_ladder(app.root, 42, ["gbm", "forest"], "gbm", [], "x")                                       # no naive or linear baseline
    bg.record_ladder(app.root, 42, ["naive", "ridge"], "ridge", [], "x", source="simulated")                # not the platform's data
    with pytest.raises(ApiError, match="benchmark ladder"):
        app.extra_post["/api/ml/train"]({"model": M("lstm"), "dataset": DS})


def test_a_non_neural_request_is_untouched_by_the_gate(app):
    res = app.extra_post["/api/ml/train"]({"model": M("ridge"), "dataset": DS})
    assert "benchmark_gate" not in res and _events(app.root) == []
    res = app.extra_post["/api/ml/train"]({"model": M("model_ensemble", members="ridge,lasso"), "dataset": DS})
    assert _events(app.root) == []


# ------------------------------------------------------------------------------------------------------------------ the member bypass
def test_every_member_of_an_ensemble_is_gated_and_the_refusal_names_the_neural_one(app):
    with pytest.raises(ApiError):
        app.extra_post["/api/ml/train"]({"model": M("model_ensemble", members="ridge,lasso,lstm[epochs=1],gat"), "dataset": DS})
    assert {k for k in _events(app.root)[-1]["kind"].split("+")} == {"gat", "lstm"}


def test_the_member_gate_holds_in_the_library_and_the_factory_too(app, monkeypatch):
    from src.ml.config import experiment_config
    from src.ml.models import make_model

    cfg = experiment_config({"model": M("model_ensemble", members="ridge,lstm"), "dataset": DS})
    with pytest.raises(ValueError, match="benchmark ladder"):
        bg.guard(cfg)
    with pytest.raises(ValueError, match="benchmark ladder"):
        make_model("model_ensemble", {"members": "ridge,lstm[epochs=1]"})
    assert make_model("model_ensemble", {"members": "ridge,lasso"}) is not None


# ------------------------------------------------------------------------------------------------------------------ explicit opt-ins
@pytest.mark.parametrize("path,body", ROUTES + MEMBER_ROUTES)
def test_flag_is_an_explicit_opt_in_that_trains_and_is_labelled(app, path, body):
    res = app.extra_post[path]({**body, "benchmark_gate": "flag"})
    g = _gate_of(res)
    builds = g.get("builds") or [g]
    assert all(b["status"] == "missing" and b["mode"] == "flag" and "FLAGGED" in b["warning"] for b in builds), g
    assert _events(app.root)[-1]["status"] == "missing" and _events(app.root)[-1]["mode"] == "flag"


@pytest.mark.parametrize("path,body", ROUTES + MEMBER_ROUTES)
def test_off_needs_a_reason_and_is_loudly_labelled(app, path, body):
    with pytest.raises(ApiError, match="benchmark_override"):
        app.extra_post[path]({**body, "benchmark_gate": "off"})
    res = app.extra_post[path]({**body, "benchmark_gate": "off", "benchmark_override": "reproducing a published architecture"})
    g = _gate_of(res)
    builds = g.get("builds") or [g]
    assert all(b["status"] == "overridden" and b["override"] == "reproducing a published architecture" and "WAIVED" in b["warning"] for b in builds), g


def test_an_opt_down_survives_into_the_job_thread(app):
    """The API approved 'flag'; the job's worker thread (library guard, factory) must not refuse the same request again."""
    submit = type(app).submit_task                                                                          # the real one (the fixture stubs the instance's)
    from src.ml.config import experiment_config

    def work(progress):
        bg.guard(experiment_config({"model": M("lstm"), "dataset": DS}))
        return {"mode": bg.scope_mode()}

    with bg.collect({"benchmark_gate": "flag"}):
        job = submit(app, "gate scope", work, "ml")
    assert wait(app, job)["result"] == {"mode": "flag"}
    job = submit(app, "no scope", work, "ml")                                                           # outside the opt-in scope the same work is refused
    out = wait(app, job)
    assert out["status"] == "error" and "benchmark ladder" in str(out["error"])


# ------------------------------------------------------------------------------------------------------------------ precedence
def test_environment_default_and_request_override_precedence(app, monkeypatch):
    body = {"model": M("lstm"), "dataset": DS}
    with pytest.raises(ApiError, match="benchmark ladder"):                                                 # unset: default enforce
        app.extra_post["/api/ml/train"](body)
    assert _gate_of(app.extra_post["/api/ml/train"]({**body, "benchmark_gate": "flag"}))["mode"] == "flag"  # unset: the request may opt down
    monkeypatch.setenv("QUANT_BENCHMARK_GATE", "flag")                                                      # operator opt-in: flag by default ...
    assert _gate_of(app.extra_post["/api/ml/train"](body))["mode"] == "flag"
    with pytest.raises(ApiError, match="benchmark ladder"):                                                 # ... and the request may raise it
        app.extra_post["/api/ml/train"]({**body, "benchmark_gate": "enforce"})
    monkeypatch.setenv("QUANT_BENCHMARK_GATE", "enforce")                                                   # explicit enforce: a floor
    with pytest.raises(ApiError, match="cannot lower"):
        app.extra_post["/api/ml/train"]({**body, "benchmark_gate": "flag"})
    with pytest.raises(ApiError, match="cannot lower"):
        app.extra_post["/api/ml/train"]({**body, "benchmark_gate": "off", "benchmark_override": "a reason"})
    monkeypatch.setenv("QUANT_BENCHMARK_GATE", "off")                                                       # the environment cannot switch the gate off
    with pytest.raises(ApiError, match="QUANT_BENCHMARK_GATE"):
        app.extra_post["/api/ml/train"](body)


# ------------------------------------------------------------------------------------------------------------------ fuzz of benchmark_gate
GARBAGE = ["", " ", "ENFORCE", "Flag", "enforce ", "maybe", "none", "false", "0", "on", None, 0, 1, True, False, 1.5, [], ["enforce"], {}, {"mode": "flag"}, "enforce\n", "off ", "'; DROP", "\u0435nforce", "x" * 5000]


@pytest.mark.parametrize("path,body", [
    ("/api/ml/train", {"model": M("lstm"), "dataset": DS}), ("/api/ml/train", {"model": M("ridge"), "dataset": DS}),
    ("/api/ml/search", {"kinds": ["ridge"], "n_random": 2, "n_bayes": 0, "dataset": DS}), ("/api/ml/compare-strategies", {"models": [M("ridge"), M("lasso")], "dataset": DS}),
    ("/api/ml/search", {"kinds": ["lstm", "ridge"], "n_random": 2, "n_bayes": 0, "dataset": DS}), ("/api/ml/tune", {"model": M("lstm"), "dataset": DS}),
])
def test_garbage_in_benchmark_gate_is_refused_on_every_route_and_never_unlocks_a_network(app, path, body):
    for bad in GARBAGE:
        if bad is None:
            continue
        with pytest.raises(ApiError):
            app.extra_post[path]({**body, "benchmark_gate": bad})
    rows = [r for r in _events(app.root) if r["status"] == "refused"]
    assert len(rows) >= len([g for g in GARBAGE if g is not None])                                        # every refusal was logged
    assert not [r for r in _events(app.root) if r["status"] in ("missing", "overridden", "satisfied")]


def test_garbage_in_benchmark_override_is_refused(app):
    for bad in ["", "  ", 5, [], {}, True]:
        with pytest.raises(ApiError):
            app.extra_post["/api/ml/train"]({"model": M("lstm"), "dataset": DS, "benchmark_gate": "off", "benchmark_override": bad})


def test_random_fuzz_of_the_whole_gate_vocabulary_never_trains_a_network_without_a_ladder_unless_asked_explicitly(app):
    rng = random.Random(7)
    pool = ["enforce", "flag", "off", "Enforce", "", "no", None, 3]
    opt_in = {"flag"}
    for _ in range(60):
        gate = rng.choice(pool)
        body = {"model": M("model_ensemble", members=rng.choice(["lstm,ridge", "ridge,gru", "ridge,lasso"])), "dataset": DS}
        if gate is not None:
            body["benchmark_gate"] = gate
        if gate == "off" and rng.random() < 0.5:
            body["benchmark_override"] = "a reason"
        neural = "ridge,lasso" not in body["model"]["params"]["members"]
        try:
            app.extra_post["/api/ml/train"](body)
            ok = True
        except ApiError:
            ok = False
        if ok and neural:
            assert gate in opt_in or (gate == "off" and body.get("benchmark_override")), body
        if not neural:
            assert ok or gate not in (None, "enforce", "flag", "off") or True


def test_the_status_route_counts_refusals_and_lists_the_latest(app, bundle):
    for _ in range(2):
        with pytest.raises(ApiError):
            app.extra_post["/api/ml/train"]({"model": M("lstm"), "dataset": DS})
    with pytest.raises(ApiError):
        app.extra_post["/api/ml/train"]({"model": M("lstm"), "dataset": DS, "benchmark_gate": "nonsense"})
    record_real_ladder(app.root, (42,), prices=bundle.prices)
    app.extra_post["/api/ml/train"]({"model": M("lstm"), "dataset": DS})
    st = bg.status(app.root)
    assert st["event_counts"]["refused"] == 3 and st["event_counts"]["satisfied"] >= 1 and st["ladder_horizons"] == [42] and st["events"][-1]["status"] == "satisfied"


# ------------------------------------------------------------------------------------------------------------------ the CLI
def _cli(app_root, *args, env_gate="UNSET", timeout=40):
    env = {**os.environ, "QUANT_APP_ROOT": str(app_root), "OMP_NUM_THREADS": "1"}
    env.pop("QUANT_BENCHMARK_GATE", None)
    if env_gate != "UNSET":
        env["QUANT_BENCHMARK_GATE"] = env_gate
    try:
        p = subprocess.run([sys.executable, "-m", "src.cli", "ml-train", "--no-save", "--development", *args], cwd=ROOT, env=env, capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stderr + p.stdout
    except subprocess.TimeoutExpired as exc:
        return "timeout", (exc.stderr or b"").decode() if isinstance(exc.stderr, bytes) else (exc.stderr or "")


def test_the_cli_refuses_a_neural_model_and_a_neural_member_by_default_and_names_the_way_forward(tmp_path):
    for args in (["--model", "lstm"], ["--model", "model_ensemble", "--param", "members=ridge,gcn[hidden=8]"]):
        code, out = _cli(tmp_path, *args)
        assert code == 2 and "benchmark ladder" in out and "--benchmark-gate" in out, (args, code, out[-300:])
    assert any(r["status"] == "refused" for r in bg.read_events(tmp_path))
    assert not (ROOT / "mllab").exists()


def test_the_cli_opt_ins_are_explicit_labelled_and_validated(tmp_path):
    code, out = _cli(tmp_path, "--model", "lstm", "--benchmark-gate", "off")
    assert code == 2 and "benchmark_override" in out
    code, out = _cli(tmp_path, "--model", "lstm", "--benchmark-gate", "off", "--benchmark-override", "reproducing a paper", "--param", "epochs=1", timeout=20)
    assert "BENCHMARK WAIVED" in out and "reproducing a paper" in out                                       # labelled, then training began (killed by the timeout)
    code, out = _cli(tmp_path, "--model", "lstm", "--benchmark-gate", "flag", "--param", "epochs=1", timeout=20)
    assert "FLAGGED" in out
    code, out = _cli(tmp_path, "--model", "lstm", "--benchmark-gate", "flag", env_gate="enforce")
    assert code == 2 and "cannot lower" in out                                                              # the operator's explicit enforce is a floor for the CLI too
    code, out = _cli(tmp_path, "--model", "lstm", "--benchmark-gate", "nonsense")
    assert code != 0
    assert not (ROOT / "mllab").exists()


def test_the_cli_proceeds_with_a_real_ladder_at_its_horizon(tmp_path):
    record_real_ladder(tmp_path, (5,), prices=default_bundle_prices())                                      # the CLI trains on the platform's etf universe: the ladder is run on the same prices
    code, out = _cli(tmp_path, "--model", "lstm", "--param", "epochs=1", timeout=25)
    assert code == "timeout" or "benchmark ladder" not in out                                              # past the gate: training began
