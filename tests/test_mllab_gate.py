"""The benchmark gate for neural architectures (S14.0.27): a deep model is trained through training_api.prepare, which asks mllab.gate whether a benchmark ladder exists on the platform data at the same
horizon. Default mode flags (backward compatible), 'enforce' refuses, 'off' needs a recorded reason."""

from __future__ import annotations

import json

import pytest

from src.mllab import gate as bg
from src.webapp import training_api as ta
from src.webapp.api import ApiError
from tests.gate_helpers import default_prices, record_real_ladder

OVER = {"model": {"kind": "lstm", "params": {}}, "dataset": {"horizon": 21}}


def test_a_ladder_needs_two_models_one_of_them_a_baseline_on_the_platform_at_the_same_horizon(tmp_path):
    assert bg.find(tmp_path, 21) is None
    bg.record_ladder(tmp_path, 21, ["gbm", "forest"], "gbm", [], "h")                           # no naive or linear baseline: not a benchmark ladder
    assert bg.find(tmp_path, 21) is None
    bg.record_ladder(tmp_path, 5, ["naive", "ridge"], "ridge", ["ridge"], "h")                  # another horizon
    assert bg.find(tmp_path, 21) is None
    bg.record_ladder(tmp_path, 21, ["naive", "ridge", "gbm"], "ridge", ["ridge"], "h", source="simulated")      # simulated data says nothing about the platform's data
    assert bg.find(tmp_path, 21) is None
    bg.record_ladder(tmp_path, 21, ["naive", "naive"], "naive", [], "h", dataset=bg.ladder_dataset(default_prices(), 21))      # the same rung twice is not a ladder
    assert bg.find(tmp_path, 21) is None
    bg.record_ladder(tmp_path, 21, ["naive", "ridge"], "ridge", [], "h")                        # a legacy record (no dataset identity) does not count
    assert bg.find(tmp_path, 21) is None
    rec = bg.record_ladder(tmp_path, 21, ["naive", "ridge", "gbm"], "ridge", ["ridge"], "h", dataset=bg.ladder_dataset(default_prices(), 21))
    assert bg.find(tmp_path, 21)["models"] == rec["models"] and bg.find(tmp_path, 21)["best"] == "ridge"


def test_default_mode_flags_a_missing_ladder_and_records_it_with_the_run(tmp_path, monkeypatch):
    monkeypatch.setenv("QUANT_BENCHMARK_GATE", "flag")                                                   # explicit opt-in: the default policy is enforce
    run = ta.prepare(tmp_path, json.loads(json.dumps(OVER)), {"run_id": "gate-flag"}, "/api/ml/train", "t")
    g = run["benchmark_gate"]
    assert g["mode"] == "flag" and g["status"] == "missing" and "FLAGGED" in g["warning"]
    saved = json.loads(next(tmp_path.rglob("request.json")).read_text())
    assert saved["benchmark_gate"]["status"] == "missing"                                       # the saved request says the network was trained without a benchmark


def test_enforce_refuses_without_a_ladder_and_accepts_after_one_is_recorded(tmp_path):
    with pytest.raises(ApiError, match="no benchmark ladder"):
        ta.prepare(tmp_path, json.loads(json.dumps(OVER)), {"run_id": "gate-enf", "benchmark_gate": "enforce"}, "/api/ml/train", "t")
    assert not list(tmp_path.rglob("gate-enf"))                                                  # nothing was created by the refused request
    record_real_ladder(tmp_path, (21,))
    run = ta.prepare(tmp_path, json.loads(json.dumps(OVER)), {"run_id": "gate-enf", "benchmark_gate": "enforce"}, "/api/ml/train", "t")
    assert run["benchmark_gate"]["status"] == "satisfied" and run["benchmark_gate"]["ladder"]["best"] in run["benchmark_gate"]["ladder"]["models"]


def test_off_needs_a_recorded_reason_and_bad_values_are_refused(tmp_path):
    with pytest.raises(ApiError, match="benchmark_override"):
        ta.prepare(tmp_path, json.loads(json.dumps(OVER)), {"run_id": "gate-off", "benchmark_gate": "off"}, "/api/ml/train", "t")
    run = ta.prepare(tmp_path, json.loads(json.dumps(OVER)), {"run_id": "gate-off", "benchmark_gate": "off", "benchmark_override": "reproducing a published architecture"}, "/api/ml/train", "t")
    assert run["benchmark_gate"]["status"] == "overridden" and run["benchmark_gate"]["override"] == "reproducing a published architecture"
    for bad in ({"benchmark_gate": "maybe"}, {"benchmark_gate": 1}, {"benchmark_override": ""}, {"benchmark_override": 5}):
        with pytest.raises(ApiError):
            ta.prepare(tmp_path, json.loads(json.dumps(OVER)), {"run_id": "gate-bad", **bad}, "/api/ml/train", "t")


def test_a_non_neural_model_is_not_gated(tmp_path):
    assert ta.prepare(tmp_path, {"model": {"kind": "ridge", "params": {}}}, {"benchmark_gate": "enforce"}, "/api/ml/train", "t") is None


def test_the_environment_is_a_floor_the_request_cannot_lower_but_may_raise(tmp_path, monkeypatch):
    monkeypatch.setenv("QUANT_BENCHMARK_GATE", "enforce")
    with pytest.raises(ApiError):
        ta.prepare(tmp_path, json.loads(json.dumps(OVER)), {"run_id": "gate-env"}, "/api/ml/train", "t")                                    # no ladder: refused by the environment
    for lower in ({"benchmark_gate": "flag"}, {"benchmark_gate": "off", "benchmark_override": "a reason"}):
        with pytest.raises(ApiError, match="operator"):
            ta.prepare(tmp_path, json.loads(json.dumps(OVER)), {"run_id": "gate-env2", **lower}, "/api/ml/train", "t")
    record_real_ladder(tmp_path, (21,))
    assert ta.prepare(tmp_path, json.loads(json.dumps(OVER)), {"run_id": "gate-env3", "benchmark_gate": "enforce"}, "/api/ml/train", "t")["benchmark_gate"]["status"] == "satisfied"
    monkeypatch.setenv("QUANT_BENCHMARK_GATE", "flag")
    assert ta.prepare(tmp_path, json.loads(json.dumps(OVER)), {"run_id": "gate-env4", "benchmark_gate": "enforce"}, "/api/ml/train", "t")["benchmark_gate"]["mode"] == "enforce"      # the request may raise
    monkeypatch.setenv("QUANT_BENCHMARK_GATE", "maybe")
    with pytest.raises(ApiError, match="QUANT_BENCHMARK_GATE"):
        ta.prepare(tmp_path, json.loads(json.dumps(OVER)), {"run_id": "gate-env5"}, "/api/ml/train", "t")


def test_checkpointing_false_and_the_graph_networks_do_not_skip_the_gate(tmp_path, monkeypatch):
    monkeypatch.setenv("QUANT_BENCHMARK_GATE", "flag")                                                   # explicit opt-in: the default policy is enforce
    for body_extra, kind in (({"checkpointing": False}, "lstm"), ({}, "gcn"), ({}, "gat")):
        over = {"model": {"kind": kind, "params": {}}, "dataset": {"horizon": 21}}
        with pytest.raises(ApiError, match="no benchmark ladder"):
            ta.prepare(tmp_path, over, {"run_id": "gate-x", "benchmark_gate": "enforce", **body_extra}, "/api/ml/train", "t")
    refused = [json.loads(x) for x in (tmp_path / "mllab" / "gate_events.jsonl").read_text().splitlines()]
    assert [r["status"] for r in refused] == ["refused"] * 3 and [r["kind"] for r in refused] == ["lstm", "gcn", "gat"]          # refused attempts are logged too
    assert ta.prepare(tmp_path, {"model": {"kind": "gcn", "params": {}}, "dataset": {"horizon": 21}}, {"run_id": "gate-y"}, "/api/ml/train", "t") is None          # flag mode: not a checkpointed deep run, but the build is logged
    ev = [json.loads(x) for x in (tmp_path / "mllab" / "gate_events.jsonl").read_text().splitlines()]
    assert ev[-1]["kind"] == "gcn" and ev[-1]["status"] == "missing" and ev[-1]["mode"] == "flag"


def test_the_library_choke_point_applies_the_operator_floor(tmp_path, monkeypatch):
    monkeypatch.setenv("QUANT_BENCHMARK_GATE", "flag")                                                   # explicit opt-in: the default policy is enforce
    cfg = {"model": {"kind": "lstm"}, "dataset": {"horizon": 21}}
    bg.guard(cfg)                                                                                          # flag (default): no refusal in the library
    monkeypatch.setenv("QUANT_BENCHMARK_GATE", "enforce")
    bg.configure(tmp_path)
    with pytest.raises(ValueError, match="operator"):
        bg.guard(cfg)
    bg.guard({"model": {"kind": "ridge"}, "dataset": {"horizon": 21}})                                    # non-neural: never gated
    record_real_ladder(tmp_path, (21,))
    bg.guard(cfg)


def test_model_kinds_finds_ensemble_members_and_nested_models_to_any_depth():
    assert bg.model_kinds({"kind": "ridge", "params": {}}) == {"ridge"}
    assert bg.model_kinds({"kind": "model_ensemble", "params": {"members": "ridge, lstm:default,gcn"}}) == {"model_ensemble", "ridge", "lstm", "gcn"}
    assert bg.model_kinds({"kind": "model_ensemble", "params": {"members": ["ridge", "tcn"]}}) >= {"tcn"}
    nested = {"kind": "meta", "params": {"inner": {"kind": "model_ensemble", "params": {"members": "gru,ridge"}}, "base": "lasso"}}
    assert bg.neural_in(bg.model_kinds(nested)) == ["gru"]
    assert bg.neural_in(bg.model_kinds({"kinds": ["ridge", "lstm", "gat"]})) == ["gat", "lstm"]
    assert bg.neural_in(bg.model_kinds(None)) == [] and bg.body_kinds("not a dict") == []


def test_enforce_logs_a_refusal_with_its_reason_and_gathers_the_record_for_the_response(tmp_path):
    body = {"benchmark_gate": "enforce"}
    with bg.collect(body) as recs:
        with pytest.raises(ValueError, match="no benchmark ladder"):
            bg.enforce(tmp_path, 21, ["lstm", "ridge"], body, "/api/ml/x")
        assert recs == []                                                                                   # a refusal is not a build
        out = bg.enforce(tmp_path, 21, ["tcn"], {"benchmark_gate": "flag"}, "/api/ml/y")                    # the scope's request-level mode applies unless the step names its own: here the step says flag
        assert out["status"] == "missing" and recs[0]["kind"] == "tcn" and recs[0]["warning"]
    rows = [json.loads(x) for x in (tmp_path / "mllab" / "gate_events.jsonl").read_text().splitlines()]
    assert rows[0]["status"] == "refused" and rows[0]["kind"] == "lstm" and rows[0]["reason"] and rows[0]["route"] == "/api/ml/x"
    assert rows[1]["status"] == "missing" and rows[1]["route"] == "/api/ml/y"
    assert bg.enforce(tmp_path, 21, ["ridge"], {}, "r") is None                                             # nothing neural: nothing logged
    with bg.collect({"benchmark_gate": "enforce"}):
        with pytest.raises(ValueError):
            bg.enforce(tmp_path, 21, ["lstm"], {}, "/api/ml/z")                                             # the enclosing request's enforce reaches a sub-step that names no mode
    s = bg.summarise([{"status": "satisfied", "kind": "a"}, {"status": "missing", "kind": "b", "warning": "w"}])
    assert s["status"] == "missing" and s["warning"] == "w" and len(s["builds"]) == 2 and bg.summarise([]) is None


def test_the_library_guard_sees_ensemble_members_and_logs_its_refusal(tmp_path, monkeypatch):
    monkeypatch.setenv("QUANT_BENCHMARK_GATE", "enforce")
    bg.configure(tmp_path)
    with pytest.raises(ValueError, match="operator"):
        bg.guard({"model": {"kind": "model_ensemble", "params": {"members": "ridge,lstm"}}, "dataset": {"horizon": 21}})
    bg.guard({"model": {"kind": "model_ensemble", "params": {"members": "ridge,lasso"}}, "dataset": {"horizon": 21}})
    rows = [json.loads(x) for x in (tmp_path / "mllab" / "gate_events.jsonl").read_text().splitlines()]
    assert rows[-1]["status"] == "refused" and rows[-1]["kind"] == "lstm"


def test_member_grammar_with_bracketed_settings_is_read_like_the_platforms_own_parser(tmp_path):
    from src.ml.ensemble_models import parse_members

    for text in ("lstm[epochs=1],ridge", "ridge,gcn[hidden=8]", "ridge,patchtst[d_model=16;epochs=1]", " lstm [ epochs = 1 ] , ridge", "ridge, tcn[a=1;b=2], lasso[alpha=0.1]", "lstm[epochs=1"):
        mine = bg.model_kinds({"kind": "model_ensemble", "params": {"members": text}})
        try:
            theirs = {k for k, _ in parse_members(text)}
            assert mine - {"model_ensemble"} == theirs, text                                                # the same kinds as the platform's parser reads
        except ValueError:
            assert bg.neural_in(mine) == ["lstm"]                                                           # unreadable text is still not a way past the gate: the neural kind before the bracket is seen
    assert bg.neural_in(bg.model_kinds({"kind": "model_ensemble", "params": {"members": ["ridge", "gat[hidden=4]"]}})) == ["gat"]


def test_the_factory_backstop_refuses_a_neural_model_or_member_under_the_floor_and_logs_it(tmp_path, monkeypatch):
    from src.ml.models import make_model

    bg.configure(tmp_path)
    make_model("ridge", {})                                                                                  # flag (default): nothing is checked
    monkeypatch.setenv("QUANT_BENCHMARK_GATE", "enforce")
    make_model("ridge", {})
    for kind, params in (("lstm", {}), ("model_ensemble", {"members": "lstm[epochs=1],ridge"}), ("model_ensemble", {"members": "ridge,gcn[hidden=8]"})):
        with pytest.raises(ValueError, match="operator requires"):
            make_model(kind, params)
    rows = [json.loads(x) for x in (tmp_path / "mllab" / "gate_events.jsonl").read_text().splitlines()]
    assert [r["status"] for r in rows] == ["refused"] * 3 and rows[0]["route"] == "ml.models.make_model"
    record_real_ladder(tmp_path, (5,))                                      # a ladder at any horizon opens the factory; the horizon-specific check is made earlier
    make_model("model_ensemble", {"members": "ridge,lasso"})


def test_the_ladder_record_is_found_by_the_library_and_cli_through_the_app_root(tmp_path, monkeypatch):
    monkeypatch.setattr(bg, "ROOT", None)
    monkeypatch.delenv("QUANT_APP_ROOT", raising=False)
    from src.utils.config import project_root

    assert bg.app_root() == project_root()                                                                   # the web app's own default root
    monkeypatch.setenv("QUANT_APP_ROOT", str(tmp_path))
    assert bg.app_root() == tmp_path
    record_real_ladder(tmp_path, (21,))
    monkeypatch.setenv("QUANT_BENCHMARK_GATE", "enforce")
    bg.guard({"model": {"kind": "lstm"}, "dataset": {"horizon": 21}})                                        # the CLI (no web app) satisfies the gate through the same record
    with pytest.raises(ValueError):
        bg.guard({"model": {"kind": "lstm"}, "dataset": {"horizon": 5}})
    monkeypatch.setattr(bg, "ROOT", tmp_path / "elsewhere")                                                  # a configured root (the web app) wins over the environment
    assert bg.app_root() == tmp_path / "elsewhere"


def test_saved_experiment_style_reruns_cannot_build_a_neural_member_under_the_floor(tmp_path, monkeypatch):
    """multiseed, retraining, simulation and frozen evaluation call run_experiment (the library guard) and make_model (the factory): a synthetic bundle, no saved experiment, no protected segment is read."""
    from src.ml import multiseed
    from tests.ml_helpers import make_bundle

    bundle = make_bundle(n_assets=8, n=700, seed=1, alpha=0.0, macro=False)
    bg.configure(tmp_path)
    monkeypatch.setenv("QUANT_BENCHMARK_GATE", "enforce")
    over = {"model": {"kind": "model_ensemble", "params": {"members": "ridge,lstm[epochs=1]"}}, "dataset": {"horizon": 5, "target": "fwd_ret_5"}}
    with pytest.raises(Exception, match="operator requires"):
        multiseed.run_seeds(over, [1, 2, 3], bundle=bundle, save=False)
    rows = [json.loads(x) for x in (tmp_path / "mllab" / "gate_events.jsonl").read_text().splitlines()]
    assert rows and all(r["status"] == "refused" and r["kind"] == "lstm" for r in rows)
