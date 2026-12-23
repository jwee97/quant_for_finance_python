"""Count / time-parameter sweep for the Wave 3 inference modules (see tests/test_time_parse_sweep_phase2.py for the pattern).

The Wave 3 functions take NO timestamps (they take loss arrays, counts and seeds), so the time sweep has nothing to probe; this file proves it by introspection with the sweep's own regex, and probes every
count-like parameter (a horizon, a number of bootstrap draws, a training length, a replication count, a worker count, a seed) with the values the project's count guard exists for: flags, negative, fractional, NaN,
infinite, text, so none of them reaches a loop bound or an allocation (``utils.numeric.checked_counts``)."""
from __future__ import annotations

import importlib
import inspect
import warnings

import numpy as np
import pytest

from tests import test_time_parse_sweep as sw

warnings.filterwarnings("ignore")
MODULES = ["dm_tests", "dependent_resampling", "model_confidence_set", "testing_frontdoor", "assumption_registry", "selection_leakage", "simulation_harness", "inference_adapter", "inference_studies"]
X = np.random.default_rng(0).standard_normal(120)
A, B = X ** 2, np.roll(X, 1) ** 2
L = np.random.default_rng(1).standard_normal((60, 3)) ** 2
XM = np.random.default_rng(2).standard_normal((100, 4))
YM = XM[:, 0] + np.random.default_rng(3).standard_normal(100)


def _toy(rng):
    return {"x": True}


from src.validation import dependent_resampling as dr          # noqa: E402
from src.validation import dm_tests as dm                      # noqa: E402
from src.validation import model_confidence_set as mc         # noqa: E402
from src.validation import selection_leakage as sl            # noqa: E402
from src.validation import simulation_harness as sh           # noqa: E402

PROBES = {
    ("dm_tests.diebold_mariano", "horizon"): lambda v: dm.diebold_mariano(A, B, horizon=v),
    ("dm_tests.clark_west", "horizon"): lambda v: dm.clark_west(X, X * 0, 0.1 * X + 0.01, horizon=v),
    ("dm_tests.giacomini_white", "horizon"): lambda v: dm.giacomini_white(A, B, None, horizon=v),
    ("dependent_resampling.dependent_interval", "n_boot"): lambda v: dr.dependent_interval(X, n_boot=v),
    ("dependent_resampling.dependent_interval", "seed"): lambda v: dr.dependent_interval(X, n_boot=20, seed=v),
    ("dependent_resampling.bootstrap_distribution", "n_boot"): lambda v: dr.bootstrap_distribution(X, n_boot=v),
    ("dependent_resampling.bootstrap_means", "n_boot"): lambda v: dr.bootstrap_means(L, n_boot=v),
    ("dependent_resampling.resample_indices", "n"): lambda v: dr.resample_indices(v),
    ("dependent_resampling.wild_multipliers", "n"): lambda v: dr.wild_multipliers(v),
    ("dependent_resampling.ljung_box", "max_lag"): lambda v: dr.ljung_box(X, max_lag=v),
    ("model_confidence_set.model_confidence_set", "n_boot"): lambda v: mc.model_confidence_set(L, n_boot=v),
    ("model_confidence_set.model_confidence_set", "seed"): lambda v: mc.model_confidence_set(L, n_boot=20, seed=v),
    ("selection_leakage.selection_leakage_test", "n_train"): lambda v: sl.selection_leakage_test(sl.clean_screen, XM, YM, v),
    ("selection_leakage.selection_leakage_test", "n_scrambles"): lambda v: sl.selection_leakage_test(sl.clean_screen, XM, YM, 60, n_scrambles=v),
    ("simulation_harness.run_study", "n_reps"): lambda v: sh.run_study("t", _toy, v),
    ("simulation_harness.run_study", "seed"): lambda v: sh.run_study("t", _toy, 5, seed=v),
    ("simulation_harness.run_study", "n_jobs"): lambda v: sh.run_study("t", _toy, 5, n_jobs=v),
}
BAD = [True, False, -1, 0, 1.5, float("nan"), float("inf"), -float("inf"), "3", np.bool_(True), 2 ** 70]


def test_wave3_modules_have_no_time_like_parameters():
    """Introspection with the sweep's regex: nothing here takes a timestamp, so no probe is owed; a future time parameter fails this test until it is probed."""
    found = []
    for m in MODULES:
        mod = importlib.import_module(f"src.validation.{m}")
        for name, fn in inspect.getmembers(mod, inspect.isfunction):
            if name.startswith("_") or fn.__module__ != mod.__name__:
                continue
            for p in inspect.signature(fn).parameters:
                if sw.TIME_PARAM.search(p):
                    found.append(f"{m}.{name}|{p}")
    assert not found, found


@pytest.mark.parametrize("key", sorted(PROBES))
def test_control_the_probe_accepts_a_valid_count(key):
    ok = {"horizon": 2, "n_boot": 50, "seed": 3, "n": 50, "max_lag": 3, "n_train": 60, "n_scrambles": 2, "n_reps": 5, "n_jobs": 1}[key[1]]
    PROBES[key](ok)


@pytest.mark.parametrize("key", sorted(PROBES))
def test_every_count_refuses_flags_negative_fractional_nan_infinite_and_text(key):
    for bad in BAD:
        if key[1] in ("seed", "max_lag") and isinstance(bad, int) and not isinstance(bad, bool) and bad == 0:
            continue                                                   # zero is a valid seed / lag floor where non-negative is the rule
        if key[1] == "seed" and isinstance(bad, int) and not isinstance(bad, bool) and bad == 2 ** 70:
            continue                                                   # a huge integer is a valid seed (numpy accepts arbitrary-size entropy)
        with pytest.raises(ValueError):
            PROBES[key](bad)
