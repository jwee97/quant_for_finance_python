"""INDEPENDENT re-verification (round 2) of S14.0.27 vs amended A-001: which USER-FACING surfaces show an unvalidated neural result with its label? Synthetic data only; no protected holdout.
Strict xfail pins fail under ``--runxfail`` for the stated reason; controls pass."""
from __future__ import annotations

import json
import os
import warnings

import numpy as np
import pandas as pd
import pytest

from src.framework import bundle_from_prices, load_library
from src.mllab import gate
from src.utils.config import load_config

ENV = "QUANT_BENCHMARK_GATE"
MODEL = {"name": "deep_window", "params": {"kind": "fnn", "min_train": 504, "refit_every": 252, "max_epochs": 1, "patience": 1}}


@pytest.fixture()
def root(tmp_path, monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    monkeypatch.setenv("QUANT_APP_ROOT", str(tmp_path))
    prior = gate.ROOT
    gate.configure(tmp_path)
    warnings.filterwarnings("ignore")
    yield tmp_path
    gate.ROOT = prior


def _bundle():
    load_library()
    rng = np.random.default_rng(5)
    n = 1400
    idx = pd.bdate_range("2012-01-01", periods=n)
    px = pd.DataFrame(100 * np.cumprod(1 + rng.normal(0.0003, 0.01, (n, 5)), axis=0), index=idx, columns=list("ABCDE"))
    return bundle_from_prices(px, volume=pd.DataFrame(rng.uniform(1e6, 5e6, px.shape), index=idx, columns=px.columns), high=px * 1.005, low=px * 0.995, asset_class={c: "equity" for c in px.columns}, name="r2s")


def test_control_run_strategy_payload_is_labelled(root, monkeypatch):
    from src.assets.strategy_runs import run_strategy
    monkeypatch.setenv(ENV, "flag")
    out = run_strategy(_bundle(), load_config(), "deep_window", dict(MODEL["params"]))
    assert out["validation_status"] == "unvalidated" and out["validation"]["promotion_eligible"] is False
    assert any("UNVALIDATED" in w for w in out["warnings"])


def test_control_run_strategy_non_neural_has_no_label_noise(root):
    from src.assets.strategy_runs import run_strategy
    out = run_strategy(_bundle(), load_config(), "xs_momentum", {})
    assert out["validation_status"] == "no_gated_model"


def test_every_production_run_strategy_caller_names_only_non_neural_models():
    """Why the missing UI label for run_strategy is not reachable: every in-repo caller passes a fixed non-neural rule. If this list grows a neural model the web label becomes a literal gap."""
    import re
    from pathlib import Path
    from src.assets import crypto_analytics as ca, futures_analytics as fa
    from src.ops import store
    boards = []
    for mod, attr in ((ca, "CRYPTO_SIGNAL_BOARD"), (fa, "SIGNAL_BOARD")):
        b = getattr(mod, attr, None)
        boards.append(b)
        for row in (b.values() if isinstance(b, dict) else b or []):
            model = row.get("model") if isinstance(row, dict) else None
            assert model not in store.NEURAL_STRATEGIES
    assert any(boards)


@pytest.mark.xfail(strict=True, reason="PIN R2-1: POST /api/backtest (App.submit -> webapp.payload) with QUANT_BENCHMARK_GATE=flag trains a deep_window network opted down (a Python RuntimeWarning only), but the result payload the page renders contains no validation_status / unvalidated label or warning: the main web backtest shows an unvalidated neural strategy indistinguishable from a validated one (amended text: outputs are labelled unvalidated)")
def test_pin_the_main_backtest_route_payload_carries_the_unvalidated_label(tmp_path, monkeypatch):
    """POST /api/backtest (App.submit -> payload.py): with QUANT_BENCHMARK_GATE=flag a neural forecaster trains opted down, but the result payload that the page renders carries no validation label at all."""
    from src.webapp.api import App
    from src.webapp.universe import TickerStore, UniverseBuilder
    from tests.app_roots import isolated_root
    from tests.test_webapp import _default, _fetch, _wait
    monkeypatch.setenv(ENV, "flag")
    monkeypatch.setenv("QUANT_APP_ROOT", str(tmp_path))
    config = load_config()
    app = App(config, builder=UniverseBuilder(config, TickerStore(tmp_path / "prices", fetch=_fetch), default_loader=_default), root=isolated_root(tmp_path / "root", config))
    job = app.submit({"models": [{"name": "deep_window", "params": MODEL["params"]}], "allocator": "forecast_stack"})["job"]
    view = _wait(app, job, 600)
    assert view["status"] == "done", view
    assert "result" in view and view["result"], sorted(view)
    txt = json.dumps(view["result"], default=str).lower()
    assert "unvalidated" in txt, "the backtest result carries no 'unvalidated' label"


@pytest.mark.xfail(strict=True, reason="PIN R2-2: GET /api/ml/experiments (ML Lab leaderboard, the platform strategy-selection surface for ML experiments) ranks by Sharpe and carries no benchmark / validation status per row, although benchmark_status.json records unvalidated; the ExperimentManager leaderboard was fixed for the same defect (round-1 L1) but this twin was not")
def test_pin_the_ml_lab_leaderboard_rows_carry_the_benchmark_status(tmp_path):
    """GET /api/ml/experiments (registry.leaderboard -> leaderboard_payload) ranks ML experiments by Sharpe. An experiment whose neural network trained opted down has benchmark_status.json 'unvalidated' on disk, but the rows carry no such field."""
    import inspect
    from src.ml import visualization
    src = inspect.getsource(visualization.leaderboard_payload)
    from src.webapp import ml_api
    api_src = inspect.getsource(ml_api)
    seg = api_src[api_src.index("def experiments(self, q"):api_src.index("def experiment(self, q")]
    assert "benchmark" in src.lower() or "validation_status" in seg or "benchmark" in seg.lower(), "neither the leaderboard payload nor the route reads the benchmark status of an experiment"
