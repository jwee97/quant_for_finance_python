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


def test_the_environment_sets_the_default_mode(tmp_path, monkeypatch):
    monkeypatch.setenv("QUANT_BENCHMARK_GATE", "enforce")
    with pytest.raises(ApiError):
        ta.prepare(tmp_path, json.loads(json.dumps(OVER)), {"run_id": "gate-env"}, "/api/ml/train", "t")
    run = ta.prepare(tmp_path, json.loads(json.dumps(OVER)), {"run_id": "gate-env2", "benchmark_gate": "flag"}, "/api/ml/train", "t")        # the request wins over the environment
    assert run["benchmark_gate"]["mode"] == "flag"
