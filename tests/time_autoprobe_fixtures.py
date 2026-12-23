"""Reviewed fixtures for the automatic probe (``tests/time_autoprobe.py``): the NON-time arguments (and, where the generic value does not fit, the valid time arguments) that make a baseline call of a point-in-time
sensitive function succeed, so that the bad-value battery can be run against it. A fixture builds FRESH objects on every call (a function may mutate its input). Key: ``module:qualname`` without the ``src.`` prefix.
A function without a fixture is probed only when the generic builder (defaults and annotation-driven dummies) works; the rest is listed in ``tests/time_autoprobe_skipped.txt``."""
from __future__ import annotations

import numpy as np
import pandas as pd

IDX = pd.bdate_range("2030-01-02", periods=300)


def _frame(cols=("A", "B", "C", "D", "E", "F"), n=300, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.normal(0, 0.01, (n, len(cols))), index=IDX[:n], columns=list(cols))


def _labels() -> pd.DataFrame:
    pos = np.arange(0, 200)
    return pd.DataFrame({"t0": IDX[pos], "t1": IDX[np.minimum(pos + 5, 299)]})


def _vintages() -> pd.DataFrame:
    return pd.DataFrame({"reference_date": ["2030-01-02", "2030-01-02", "2030-02-01"], "available_at": ["2030-01-20", "2030-02-10", "2030-03-01"], "value": [1.0, 1.1, 2.0], "vintage": [0, 1, 0]})


def _events() -> pd.DataFrame:
    return pd.DataFrame({"timestamp": IDX[:12], "instrument_id": ["X"] * 12, "event_type": ["quote"] * 12, "bid": [1.0] * 12, "ask": [1.1] * 12})


FIXTURES = {
    "ml.intervals:label_ends": lambda: {"positions": np.arange(30)},
    "ml.intervals:label_frame": lambda: {"dates": IDX[:60], "positions": np.arange(30)},
    "ml.intervals:purged_kfold_rows": lambda: {"positions": np.arange(100), "horizon": 3},
    "alphalab.ic:lagged_ic": lambda: {"signal": _frame(seed=1), "returns": _frame(seed=2), "lags": (1, 2, 3)},
    "ml.splitters:purged_kfold_splits": lambda: {"n": 300, "n_splits": 5},
    "ml.splitters:embargoed_split": lambda: {"n": 300, "test_fraction": 0.2},
    "ml.splitters:walk_forward_splits": lambda: {"n": 300, "first_test": 150, "step": 30},
    "ml.splitters:cpcv_splits": lambda: {"n": 300, "n_groups": 6, "n_test_groups": 2},
    "validation.cpcv:cpcv_splits": lambda: {"n": 300},
    "ops.cv:cpcv_splits": lambda: {"n": 300},
    "ops.cv:purged_kfold": lambda: {"n": 300},
    "validation.walk_forward:purged_kfold_indices": lambda: {"index": IDX},
    "ml.targets:forward_vol": lambda: {"returns": _frame(), "h": 10},
    "ml.targets:forward_return": lambda: {"prices": (1 + _frame()).cumprod(), "h": 5},
    "ml.targets:forward_drawdown": lambda: {"prices": (1 + _frame()).cumprod(), "h": 5},
    "ml.targets:label_end": lambda: {"dates": IDX[:100], "trading_dates": IDX, "horizon": 5},
    "ml.transfer:label_end": lambda: {"dates": IDX[:100], "trading_dates": IDX, "horizon": 5},
    "ml.notrade:decision_dates": lambda: {"index": IDX, "frequency": "monthly"},
    "research.integrity:overlapping_labels": lambda: {"n_dates": 200, "horizon": 5, "train_positions": np.arange(100), "test_positions": np.arange(110, 150)},
    "network.leadlag:lagged_cross_correlation": lambda: {"x": _frame().to_numpy()},
    "validation.permutation:lagged_pair": lambda: {"x": _frame()["A"], "y": _frame(seed=3)["A"]},
    "validation.permutation:circular_shift_test": lambda: {"values": np.random.default_rng(0).normal(size=300), "flag": np.random.default_rng(1).random(300) > 0.5, "n_shifts": 50},
    "execution_sim.settlement:settlement_lag": lambda: {"asset_class": "equity"},
    "data.health:check_point_in_time": lambda: {"period_end": pd.Series(IDX[:5]), "available": pd.Series(IDX[10:15])},
    "alphalab.combine:signal_corr_known": lambda: {"zs": {"a": _frame(seed=1), "b": _frame(seed=2)}, "upto": 200},
    "ml.pit:known_value": lambda: {"records": _vintages(), "reference_date": "2030-01-02", "at": "2030-03-01"},
    "ml.pit:vintage_asof": lambda: {"records": _vintages(), "decision": "us_equity", "decision_dates": IDX[:40]},
    "ml.sessions:known_on": lambda: {"release_instants": pd.DatetimeIndex(["2030-01-20", "2030-02-10"]), "values": pd.Series([1.0, 2.0]), "decision": "us_equity", "decision_dates": IDX[:40]},
    "ml.sessions:release_known": lambda: {"release": pd.DatetimeIndex(["2030-01-20", "2030-02-10"]), "decision": "us_equity", "decision_dates": IDX[:40]},
    "ml.sessions:decision_instants": lambda: {"decision": "us_equity", "dates": IDX[:40]},
    "ml.sessions:information_lag": lambda: {"session": "us_equity", "decision": "us_equity"},
    "research.datalayer:align_asof": lambda: {"series": {"a": pd.DataFrame({"available_at": ["2030-01-02", "2030-01-10"], "value": [1.0, 2.0]})}, "decision_times": ["2030-01-05", "2030-01-12"]},
    "alphalab.registry:pit_violations": lambda: {"panel": _frame(), "info_times": pd.DataFrame(_frame().index.to_numpy()[:, None].repeat(6, 1), index=IDX, columns=list("ABCDEF"))},
    "marketdata.contracts:stale_flags": lambda: {"events": _events()},
    "portfolio.dynamic_covariance:walk_forward_dynamic_covariance": lambda: {"returns": _frame(n=300), "origins": IDX[250:260], "min_train": 200, "models": ("ogarch",)},
}
