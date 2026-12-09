"""The benchmark gate for neural architectures (S14.0.27): a deep model is trained through training_api.prepare, which asks mllab.gate whether a benchmark ladder exists on the platform data at the same
horizon. Default mode flags (backward compatible), 'enforce' refuses, 'off' needs a recorded reason."""

from __future__ import annotations

import json

import pytest

from src.mllab import gate as bg
from src.webapp import training_api as ta
from src.webapp.api import ApiError

OVER = {"model": {"kind": "lstm", "params": {}}, "dataset": {"horizon": 21}}


def test_a_ladder_needs_two_models_one_of_them_a_baseline_on_the_platform_at_the_same_horizon(tmp_path):
    assert bg.find(tmp_path, 21) is None
    bg.record_ladder(tmp_path, 21, ["gbm", "forest"], "gbm", [], "h")                           # no naive or linear baseline: not a benchmark ladder
    assert bg.find(tmp_path, 21) is None
    bg.record_ladder(tmp_path, 5, ["naive", "ridge"], "ridge", ["ridge"], "h")                  # another horizon
    assert bg.find(tmp_path, 21) is None
    bg.record_ladder(tmp_path, 21, ["naive", "ridge", "gbm"], "ridge", ["ridge"], "h", source="simulated")      # simulated data says nothing about the platform's data
    assert bg.find(tmp_path, 21) is None
    rec = bg.record_ladder(tmp_path, 21, ["naive", "ridge", "gbm"], "ridge", ["ridge"], "h")
    assert bg.find(tmp_path, 21)["models"] == rec["models"] and bg.find(tmp_path, 21)["best"] == "ridge"


def test_default_mode_flags_a_missing_ladder_and_records_it_with_the_run(tmp_path):
    run = ta.prepare(tmp_path, json.loads(json.dumps(OVER)), {"run_id": "gate-flag"}, "/api/ml/train", "t")
    g = run["benchmark_gate"]
    assert g["mode"] == "flag" and g["status"] == "missing" and "FLAGGED" in g["warning"]
    saved = json.loads(next(tmp_path.rglob("request.json")).read_text())
    assert saved["benchmark_gate"]["status"] == "missing"                                       # the saved request says the network was trained without a benchmark


def test_enforce_refuses_without_a_ladder_and_accepts_after_one_is_recorded(tmp_path):
    with pytest.raises(ApiError, match="no benchmark ladder"):
        ta.prepare(tmp_path, json.loads(json.dumps(OVER)), {"run_id": "gate-enf", "benchmark_gate": "enforce"}, "/api/ml/train", "t")
    assert not list(tmp_path.rglob("gate-enf"))                                                  # nothing was created by the refused request
    bg.record_ladder(tmp_path, 21, ["naive", "ridge"], "ridge", [], "h")
    run = ta.prepare(tmp_path, json.loads(json.dumps(OVER)), {"run_id": "gate-enf", "benchmark_gate": "enforce"}, "/api/ml/train", "t")
    assert run["benchmark_gate"]["status"] == "satisfied" and run["benchmark_gate"]["ladder"]["best"] == "ridge"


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
    bg.record_ladder(tmp_path, 21, ["naive", "ridge"], "ridge", [], "h")
    assert ta.prepare(tmp_path, json.loads(json.dumps(OVER)), {"run_id": "gate-env3", "benchmark_gate": "enforce"}, "/api/ml/train", "t")["benchmark_gate"]["status"] == "satisfied"
    monkeypatch.setenv("QUANT_BENCHMARK_GATE", "flag")
    assert ta.prepare(tmp_path, json.loads(json.dumps(OVER)), {"run_id": "gate-env4", "benchmark_gate": "enforce"}, "/api/ml/train", "t")["benchmark_gate"]["mode"] == "enforce"      # the request may raise
    monkeypatch.setenv("QUANT_BENCHMARK_GATE", "maybe")
    with pytest.raises(ApiError, match="QUANT_BENCHMARK_GATE"):
        ta.prepare(tmp_path, json.loads(json.dumps(OVER)), {"run_id": "gate-env5"}, "/api/ml/train", "t")


def test_checkpointing_false_and_the_graph_networks_do_not_skip_the_gate(tmp_path):
    for body_extra, kind in (({"checkpointing": False}, "lstm"), ({}, "gcn"), ({}, "gat")):
        over = {"model": {"kind": kind, "params": {}}, "dataset": {"horizon": 21}}
        with pytest.raises(ApiError, match="no benchmark ladder"):
            ta.prepare(tmp_path, over, {"run_id": "gate-x", "benchmark_gate": "enforce", **body_extra}, "/api/ml/train", "t")
    assert (tmp_path / "mllab" / "gate_events.jsonl").exists() is False                                      # refused requests are not events of a build (nothing was built)
    assert ta.prepare(tmp_path, {"model": {"kind": "gcn", "params": {}}, "dataset": {"horizon": 21}}, {"run_id": "gate-y"}, "/api/ml/train", "t") is None          # flag mode: not a checkpointed deep run, but the build is logged
    ev = [json.loads(x) for x in (tmp_path / "mllab" / "gate_events.jsonl").read_text().splitlines()]
    assert ev[-1]["kind"] == "gcn" and ev[-1]["status"] == "missing" and ev[-1]["mode"] == "flag"


def test_the_library_choke_point_applies_the_operator_floor(tmp_path, monkeypatch):
    cfg = {"model": {"kind": "lstm"}, "dataset": {"horizon": 21}}
    bg.guard(cfg)                                                                                          # flag (default): no refusal in the library
    monkeypatch.setenv("QUANT_BENCHMARK_GATE", "enforce")
    bg.configure(tmp_path)
    with pytest.raises(ValueError, match="operator"):
        bg.guard(cfg)
    bg.guard({"model": {"kind": "ridge"}, "dataset": {"horizon": 21}})                                    # non-neural: never gated
    bg.record_ladder(tmp_path, 21, ["naive", "ridge"], "ridge", [], "h")
    bg.guard(cfg)
