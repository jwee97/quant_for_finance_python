"""S14.0.27 round 8: the ladder record survives a truncated last line, the gate root does not leak between modules (tests/gate_leak_helper_*.py), and the backtest's ``deep_window`` forecaster is behind the same
ladder rule as the ML experiment path (default ``enforce``; ``flag`` is an explicit opt-out)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.framework import MODELS, bundle_from_prices, load_library
from src.mllab import gate
from tests.gate_helpers import default_prices, record_real_ladder

load_library()


def _bundle(n=1500, k=5, seed=4):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2005-01-03", periods=n)
    r = rng.normal(0.0002, 0.01, (n, k))
    return bundle_from_prices(pd.DataFrame(100 * np.cumprod(1 + r, axis=0), index=idx, columns=[f"A{i}" for i in range(k)]), name="g8")


@pytest.fixture(scope="module")
def bundle():
    return _bundle()


def _model():
    return MODELS.create("deep_window", kind="nbeats", min_train=900, max_epochs=2)


def test_record_ladder_ends_a_truncated_last_line_before_appending(tmp_path):
    px = default_prices()
    p = tmp_path / "mllab" / "ladders.jsonl"
    p.parent.mkdir(parents=True)
    p.write_bytes(b'{"at": "2020-01-01", "source": "platform", "hori')                                  # a write cut short, no newline
    record_real_ladder(tmp_path, (5,), prices=px)
    recs = gate.read_records(tmp_path)
    assert len(recs) == 1 and gate.is_ladder(recs[0]) and recs[0]["horizon"] == 5
    assert p.read_bytes().endswith(b"\n") and p.read_bytes().count(b"\n") == 2


def test_record_ladder_does_not_add_a_blank_line_to_a_clean_file(tmp_path):
    px = default_prices()
    record_real_ladder(tmp_path, (5,), prices=px)
    record_real_ladder(tmp_path, (21,), prices=px)
    raw = (tmp_path / "mllab" / "ladders.jsonl").read_text()
    assert raw.count("\n") == 2 and "\n\n" not in raw and [json.loads(x)["horizon"] for x in raw.splitlines()] == [5, 21]


def test_deep_window_is_refused_without_a_ladder(bundle):
    with pytest.raises(ValueError, match="benchmark ladder"):
        _model().forecast(bundle)
    ev = gate.read_events(gate.app_root())
    assert ev and ev[-1]["status"] == "refused" and ev[-1]["route"] == "strategies.deep_window"


def test_deep_window_is_unlocked_by_a_ladder_run_on_its_prices(bundle, benchmark_ladder):
    benchmark_ladder(horizons=(21,), prices=bundle.prices)
    f = _model().forecast(bundle).mean
    assert f.stack().dropna().size > 0


def test_a_ladder_on_other_prices_or_another_horizon_does_not_unlock_deep_window(bundle, benchmark_ladder):
    benchmark_ladder(horizons=(5,), prices=bundle.prices)                                                    # wrong horizon
    with pytest.raises(ValueError, match="horizon 21"):
        _model().forecast(bundle)
    benchmark_ladder(horizons=(21,), prices=_bundle(seed=99).prices)                                         # same tickers, different history
    with pytest.raises(ValueError, match="fingerprint"):
        _model().forecast(bundle)
    benchmark_ladder(horizons=(21,), prices=default_prices())                                                # other universe
    with pytest.raises(ValueError, match="universe|fingerprint"):
        _model().forecast(bundle)


def test_flag_mode_is_the_explicit_opt_out_for_deep_window(bundle, monkeypatch):
    monkeypatch.setenv("QUANT_BENCHMARK_GATE", "flag")
    assert _model().forecast(bundle).mean.stack().dropna().size > 0


def test_the_status_route_lists_deep_window_as_covered():
    assert "deep_window" in gate.status(gate.app_root())["covers"].split("Not:")[0]
