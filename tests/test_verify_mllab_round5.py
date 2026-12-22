"""Round-5 independent verification of the S14.0.27 gate: the member grammar against the platform's own parser, the factory backstop (ml.models.make_model), compare-strategies at three horizons, the CLI by hand
(subprocess with a timeout, a temporary app root: nothing is written to the repository), side effects and overhead of guard_model on non-neural and flag-mode paths. No network is trained to completion; no
protected segment, saved experiment or holdout is read."""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import pytest

from src.ml.config import experiment_config
from src.ml.ensemble_models import parse_members
from src.ml.models import make_model
from src.mllab import gate as bg
from src.webapp.api import ApiError
from tests.gate_helpers import default_bundle_prices, record_real_ladder
from tests.ml_helpers import make_bundle
from tests.test_webapp_assets_ml import _app

ROOT = Path(__file__).resolve().parents[1]
DS = {"horizon": 42, "target": "fwd_ret_42"}


def M(kind, **params):
    return {"kind": kind, "params": params}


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
    p = Path(root) / "mllab" / "gate_events.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


# ------------------------------------------------------------------------------------------------------------------ the member grammar against the platform's own parser
def test_the_gates_member_reading_never_misses_a_neural_member_the_platform_parser_accepts():
    rng = random.Random(5)
    kinds = ["lstm", "gru", "tcn", "gcn", "gat", "vae", "autoencoder", "patchtst", "nbeats", "nhits", "itransformer", "dlinear", "tft", "ppo", "sac", "recurrent_ppo", "ridge", "lasso", "random_forest", "hist_gb", "model_ensemble", "LSTM", "lstm2"]
    sets = ["", "[epochs=1]", "[a=1;b=2.5]", "[x=a,b]", "[ ]", " [epochs=1] ", "[a=[1,2]]", "[a=1", "]", "[[a=1]]", "[a=1][b=2]", "[epochs=1;hidden=8;layers=2]"]
    seps = [",", " , ", ",,", ", ", ",\n", ""]
    neural = bg.neural_kinds()
    accepted = missed = 0
    for _ in range(20000):
        parts = [rng.choice(kinds) + rng.choice(sets) for _ in range(rng.randint(1, 4))]
        s = rng.choice(seps).join(parts)
        try:
            parsed = parse_members(s)
        except Exception:
            continue
        accepted += 1
        missed += bool({k for k, _ in parsed} & neural - set(bg.neural_in(bg._member_kinds(s))))
    assert accepted > 3000 and missed == 0, (accepted, missed)


@pytest.mark.parametrize("text", ["lstm[epochs=1],ridge", "ridge,gcn[hidden=8]", "ridge , patchtst [d_model=16;epochs=1] ", "lstm[x=a,b],ridge", "ridge,lstm[", "lstm[epochs=1,ridge", "recurrent_ppo,ridge", "sac[a=1],ridge"])
def test_every_spelling_with_a_neural_member_is_seen(text):
    assert bg.neural_in(bg._member_kinds(text)), text
    assert bg.neural_in(bg.model_kinds({"kind": "model_ensemble", "params": {"members": text}}))
    assert bg.neural_in(bg.model_kinds({"kind": "model_ensemble", "params": {"members": [t for t in text.split(",")]}})) or "[" in text


def test_rl_agents_are_now_covered_kinds():
    assert {"ppo", "sac", "recurrent_ppo"} <= bg.neural_kinds()


# ------------------------------------------------------------------------------------------------------------------ the strict xfails of round 4, flipped
@pytest.mark.parametrize("members", ["lstm[epochs=1],ridge", "ridge,gcn[hidden=8]", "ridge,patchtst[d_model=16;epochs=1]"])
def test_bracketed_neural_members_are_refused_at_the_route_the_library_guard_and_the_factory(app, monkeypatch, members):
    monkeypatch.setenv("QUANT_BENCHMARK_GATE", "enforce")
    with pytest.raises(ApiError, match="benchmark"):
        app.extra_post["/api/ml/train"]({"model": M("model_ensemble", members=members), "dataset": DS})
    with pytest.raises(ValueError, match="operator requires"):
        bg.guard(experiment_config({"model": M("model_ensemble", members=members), "dataset": DS}))
    with pytest.raises(ValueError, match="operator requires"):
        make_model("model_ensemble", {"members": members})


@pytest.mark.parametrize("h,accepted", [(5, False), (21, True), (42, False)])
def test_compare_strategies_checks_the_ladder_at_the_horizon_the_models_train_at(app, monkeypatch, h, accepted):
    monkeypatch.setenv("QUANT_BENCHMARK_GATE", "enforce")
    record_real_ladder(app.root, (21,), prices=app.builder.default_bundle().prices)
    body = {"models": [M("lstm"), M("ridge")], "dataset": {"horizon": h, "target": f"fwd_ret_{h}"}}
    if accepted:
        res = app.extra_post["/api/ml/compare-strategies"](body)
        assert res["job"] == "stub" and res["benchmark_gate"]["status"] == "satisfied" and res["benchmark_gate"]["horizon"] == 21
    else:
        with pytest.raises(ApiError, match="benchmark"):
            app.extra_post["/api/ml/compare-strategies"](body)
        assert _events(app.root)[-1]["horizon"] == h and _events(app.root)[-1]["status"] == "refused"


def test_compare_strategies_without_a_dataset_uses_the_default_horizon_consistently(app, monkeypatch):
    monkeypatch.setenv("QUANT_BENCHMARK_GATE", "enforce")
    record_real_ladder(app.root, (21,), prices=app.builder.default_bundle().prices)
    assert app.extra_post["/api/ml/compare-strategies"]({"models": [M("lstm"), M("ridge")]})["benchmark_gate"]["status"] == "satisfied"


# ------------------------------------------------------------------------------------------------------------------ the factory backstop
NEURAL = ["lstm", "gru", "tcn", "patchtst", "itransformer", "dlinear", "nbeats", "nhits", "tft", "autoencoder", "vae", "gcn", "gat"]


@pytest.mark.parametrize("kind", NEURAL)
def test_the_factory_refuses_every_neural_kind_under_enforce_and_logs_it_once(app, monkeypatch, kind):
    monkeypatch.setenv("QUANT_BENCHMARK_GATE", "enforce")
    before = len(_events(app.root))
    with pytest.raises(ValueError, match="operator requires"):
        make_model(kind, {})
    rows = _events(app.root)[before:]
    assert len(rows) == 1 and rows[0]["route"] == "ml.models.make_model" and rows[0]["status"] == "refused" and kind in rows[0]["kind"]


def test_with_a_ladder_at_any_horizon_the_factory_builds_and_the_horizon_check_stays_at_the_experiment(app, monkeypatch):
    monkeypatch.setenv("QUANT_BENCHMARK_GATE", "enforce")
    record_real_ladder(app.root, (63,), prices=app.builder.default_bundle().prices)
    assert make_model("lstm", {"epochs": 1}) is not None and make_model("model_ensemble", {"members": "lstm[epochs=1],ridge"}) is not None
    with pytest.raises(ValueError, match="operator requires"):
        bg.guard(experiment_config({"model": M("lstm"), "dataset": {"horizon": 5, "target": "fwd_ret_5"}}))               # the experiment guard IS horizon-specific


def test_the_factory_does_not_touch_non_neural_models_nor_flag_mode(app, monkeypatch):
    monkeypatch.setenv("QUANT_BENCHMARK_GATE", "flag")                                                   # explicit opt-in: the default policy is enforce
    for env in (None, "flag", "enforce"):
        if env:
            monkeypatch.setenv("QUANT_BENCHMARK_GATE", env)
        for k in ("ridge", "lasso", "random_forest", "hist_gb", "kalman"):
            assert make_model(k, {}) is not None
        assert make_model("model_ensemble", {"members": "ridge,lasso"}) is not None
    monkeypatch.setenv("QUANT_BENCHMARK_GATE", "flag")
    assert make_model("lstm", {"epochs": 1}) is not None and make_model("model_ensemble", {"members": "lstm[epochs=1],ridge"}) is not None       # flag: nothing is refused, nothing is logged here
    assert _events(app.root) == []
    assert not (ROOT / "mllab").exists()


def test_guard_model_overhead_is_negligible_in_flag_mode_and_small_in_enforce(app, monkeypatch):
    def timed(env, n=1500):
        if env:
            monkeypatch.setenv("QUANT_BENCHMARK_GATE", env)
        else:
            monkeypatch.delenv("QUANT_BENCHMARK_GATE", raising=False)
        t0 = time.perf_counter()
        for _ in range(n):
            make_model("ridge", {})
        return (time.perf_counter() - t0) / n
    off, flag, enf = timed(None), timed("flag"), timed("enforce")
    assert flag < off * 3 + 5e-5 and enf < 5e-4, (off, flag, enf)                                          # microseconds per call


def test_an_invalid_environment_value_fails_loudly_even_for_non_neural_models_by_design(app, monkeypatch):
    """Recorded behaviour: guard_model reads the mode first, so a misconfigured QUANT_BENCHMARK_GATE breaks every make_model call (ridge included). It fails loudly rather than silently disabling the floor."""
    monkeypatch.setenv("QUANT_BENCHMARK_GATE", "bogus")
    with pytest.raises(ValueError, match="QUANT_BENCHMARK_GATE"):
        make_model("ridge", {})


def test_a_refused_api_request_leaves_exactly_one_event(app, monkeypatch):
    monkeypatch.setenv("QUANT_BENCHMARK_GATE", "enforce")
    with pytest.raises(ApiError):
        app.extra_post["/api/ml/train"]({"model": M("model_ensemble", members="lstm[epochs=1],gcn"), "dataset": DS})
    assert len([r for r in _events(app.root) if r["status"] == "refused"]) == 1


# ------------------------------------------------------------------------------------------------------------------ the CLI by hand
def _cli(app_root, *args, timeout=40, ladder_horizon=None):
    env = {**os.environ, "QUANT_BENCHMARK_GATE": "enforce", "QUANT_APP_ROOT": str(app_root), "OMP_NUM_THREADS": "1"}
    try:
        p = subprocess.run([sys.executable, "-m", "src.cli", "ml-train", "--no-save", "--development", *args], cwd=ROOT, env=env, capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stderr + p.stdout
    except subprocess.TimeoutExpired:
        return "timeout", ""


def test_the_cli_is_refused_without_a_ladder_for_plain_and_bracketed_models_and_proceeds_with_one(tmp_path):
    for args in (["--model", "lstm"], ["--model", "model_ensemble", "--param", "members=lstm[epochs=1],ridge"], ["--model", "model_ensemble", "--param", "members= ridge , gcn [hidden=8] "]):
        code, out = _cli(tmp_path, *args)
        assert code == 2 and "operator requires" in out, (args, code, out[-200:])
    record_real_ladder(tmp_path, (21,), prices=default_bundle_prices())
    code, out = _cli(tmp_path, "--model", "lstm")
    assert code == 2 and "operator requires" in out                                                   # the CLI trains at horizon 5: a ladder at 21 is not enough
    record_real_ladder(tmp_path, (5,), prices=default_bundle_prices())
    code, out = _cli(tmp_path, "--model", "lstm", "--param", "epochs=1", timeout=25)
    assert code == "timeout" or (code != 2 or "operator requires" not in out)                          # past the gate: training began (killed by the timeout)
    assert any(r["route"] == "ml.experiments.run_experiment" and r["status"] == "refused" for r in _events(tmp_path))
    assert not (ROOT / "mllab").exists()
