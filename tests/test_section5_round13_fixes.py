"""Round-13 fixes that the verifier's pins do not cover: the differential battery, the sampled flag refusals, the legitimate values that must keep working after the guards, and the equal-time cases of the ten
records that now refuse a swapped order."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).parent


def test_the_round_13_differential_battery_matches_the_tree_before_the_round():
    from tests.time_round13_battery import run

    recorded = json.loads((HERE / "time_round13_tip_battery.json").read_text())
    now = run(recorded)
    assert set(now) == set(recorded), sorted(set(recorded) ^ set(now))[:10]
    different = {k: (str(recorded[k])[:60], str(now[k])[:60]) for k in recorded if str(recorded[k]) != str(now[k])}      # str: a NaN is not equal to itself
    assert not different, f"a legitimate baseline call changed or was refused after the guards: {different}"


def _flag_calls():
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2021-01-04", periods=300)
    ret = pd.DataFrame(rng.normal(0, .01, (300, 6)), idx, [f"A{i}" for i in range(6)])
    spot = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, .01, 300))), idx)
    from src.algo.blackbox import simulate_pair_trading
    from src.derivatives.volstrat import signal_predictiveness
    from src.ml.signals import extra_lag
    from src.network.factors import rolling_pca_residuals
    from src.portfolio.engine.methods import estimate_inputs
    return [
        ("horizon", lambda v: estimate_inputs(ret, horizon=v), 21),
        ("step", lambda v: rolling_pca_residuals(ret, k=2, window=120, step=v, min_assets=3), 21),
        ("latency", lambda v: simulate_pair_trading(days=3, bars=60, window=20, latency=v), 1),
        ("horizon", lambda v: signal_predictiveness(spot.pct_change(), spot, v, min_obs=20), 5),
        ("days", lambda v: extra_lag(ret, v), 2),
    ]


@pytest.mark.parametrize("i", range(5))
def test_a_flag_is_refused_as_a_count_at_the_sampled_callables(i):
    name, call, good = _flag_calls()[i]
    call(good)                                                                                  # the valid call works
    with pytest.raises(ValueError, match=name):
        call(True)
    with pytest.raises(ValueError, match=name):
        call(-1)


def test_zero_stays_allowed_where_it_is_documented():
    from src.signals.alpha_engine import matured_ic
    from src.stats.regression import rolling_ols

    idx = pd.bdate_range("2021-01-04", periods=60)
    rng = np.random.default_rng(0)
    sig, fwd = pd.DataFrame(rng.normal(size=(60, 6)), idx), pd.DataFrame(rng.normal(size=(60, 6)), idx)
    assert matured_ic(sig, fwd, 0).shape == (60,)                                              # horizon 0: the IC of the same day
    y = pd.Series(rng.normal(size=60), idx)
    X = pd.DataFrame(rng.normal(size=(60, 2)), idx, columns=["a", "b"])
    assert rolling_ols(y, X, window=20)["params"].shape[0] == 60
    with pytest.raises(ValueError, match="window"):
        rolling_ols(y, X, window=0)


def test_equal_times_stay_valid_in_the_ten_records_and_a_swap_does_not():
    from src.assets.provenance import Provenance
    from src.fundamentals.importer.ir import Fact
    from src.instruments.master import IdentifierAssertion, InstrumentMasterError
    from src.marketdata.models import BarsRequest
    from src.research.pipeline import StageRecord
    from src.utils.dates import DateWindow

    day = pd.Timestamp("2024-03-04")
    assert DateWindow("w", day, day).start == DateWindow("w", day, day).end                       # a one-day inclusive window
    assert BarsRequest("X", start="2024-03-04", end="2024-03-04").end == "2024-03-04"
    assert BarsRequest("X", start="", end="2024-03-04").start == "" and BarsRequest("X", start="2024-03-04").end is None
    assert StageRecord("data", "a", day, recorded_at=day).recorded_at == day
    assert Fact("c", 1.0, period_end="2024-03-04", period_start="2024-03-04").period_start == "2024-03-04"
    IdentifierAssertion(1, "i", "ticker", "X", "N", "2024-03-04", "2024-03-04", "2024-03-01")
    IdentifierAssertion(1, "i", "ticker", "X", "N", "2024-03-04", None, "2024-03-01")
    with pytest.raises(InstrumentMasterError):
        IdentifierAssertion(1, "i", "ticker", "X", "N", "2024-03-05", "2024-03-04", "2024-03-01")
    Provenance("k", "s", observed_at="2024-03-04 10:30", as_of="2024-03-04")                    # a bare as-of date is the close of that day
    Provenance("k", "s", observed_at="2024-03-04 10:30", as_of="2024-03-04 10:30")
    with pytest.raises(ValueError, match="observed_at"):
        Provenance("k", "s", observed_at="2024-03-05 10:30", as_of="2024-03-04")


def test_the_development_overlap_is_refused_before_training_and_a_search_without_a_registry_reads_the_guard_registry(tmp_path):
    from src.ml import experiments as xe, registry as rg, research_controls as rc
    from tests.ml_helpers import make_bundle
    from tests.test_ml_holdout_controls import BASE, plan_for_data
    import copy

    bundle = make_bundle(6, 1300, seed=21, alpha=1.0)
    reg = rg.Registry(tmp_path / "ml")
    plan_for_data(reg, bundle)
    cfg = copy.deepcopy(BASE)
    cfg["split"] = {**cfg["split"], "validation_fraction": 0.55, "test_fraction": 0.0, "forward_fraction": 0.0}
    for kw in ({"registry": reg}, {"registry": None, "guard_registry": reg}):
        with pytest.raises(xe.ExperimentError, match="protects"):
            xe.run_experiment(cfg, bundle=bundle, explain=False, robustness=False, stop_after="validation", save=False, **kw)
    ok = xe.run_experiment(copy.deepcopy(BASE), bundle=bundle, registry=reg, explain=False, robustness=False, stop_after="validation", save=False)
    assert ok.report["holdout"]["status"] == "development" and rc is not None
