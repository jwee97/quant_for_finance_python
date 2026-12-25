"""Wave 4c (defect D3): the causality harness is an EXPLICIT opt-in; uncovered() scans every Forecaster subclass; a planted class fails until registered or exempted with a reason."""
import numpy as np
import pandas as pd
import pytest

from src.forecast import causality as C
from src.forecast import protocol as P
from src.forecast.base import Forecast, Forecaster, History
from src.forecast.registry import METHODS

SLOW = ("gp_returns", "gp_drift", "gp_price", "analog", "hmm", "heston", "sv_kalman", "pdv")


def make(n=900, seed=1):
    r = np.random.default_rng(seed).normal(0, 0.01, (n, 3))
    idx = pd.bdate_range("2017-01-02", periods=n)
    h = History(100 * np.exp(np.cumsum(r[:, 0])), idx)
    return h, pd.DataFrame(r[:, 1:], index=idx, columns=["a", "b"]), r


def test_nothing_uncovered_now_and_baselines_net_are_registered():
    assert C.uncovered() == []
    assert {"drift", "ar_bic", "ridge_ar", "net"} <= set(C.CAUSALITY_REGISTRY)


def test_harness_passes_every_registered_model():
    h, panel, r = make(900, 1)
    lv = pd.DataFrame(np.cumsum(r[:, 1:], axis=1), index=h.index, columns=["a", "b"])
    for name, fac in C.CAUSALITY_REGISTRY.items():
        if name in P.ADAPTERS:
            res = C.check_causality(fac, h, 700, lv if name == "vecm" else panel, (1, 5), 40, 0)
        elif name in METHODS and (METHODS[name].heavy or name in SLOW):
            continue
        else:
            res = C.check_causality(fac, h, 700, None, (1, 5), 40, 0)
        assert res["passed"], (name, res)


def test_a_planted_new_forecaster_class_is_listed_until_registered_or_exempted():
    class Planted(Forecaster):
        name, min_history = "planted_x", 50

        def fit(self, h, horizons):
            return {}

        def predict(self, state, h, horizons, n, rng):
            return Forecast(np.zeros((n, max(horizons))))
    scope = ("src.", __name__)
    key = f"{__name__}.{Planted.__qualname__}"
    assert key in C.uncovered(scope)
    C.register("planted_x", lambda p: Planted(), Planted)
    try:
        assert key not in C.uncovered(scope)
    finally:
        C.CAUSALITY_REGISTRY.pop("planted_x")
        C.REGISTERED_CLASSES.pop("planted_x")
    assert key in C.uncovered(scope)
    with pytest.raises(ValueError):
        C.exempt(Planted, "  ")
    C.exempt(Planted, "test double")
    try:
        assert key not in C.uncovered(scope)
    finally:
        C.EXEMPT.pop(Planted)


def test_a_subclass_of_an_existing_class_is_also_found():
    class Child(P.NetForecaster):
        pass
    assert f"{__name__}.{Child.__qualname__}" in C.uncovered(("src.", __name__))


def test_methods_entry_added_later_is_not_auto_registered():
    class New(Forecaster):
        name, min_history = "late_method", 50

        def fit(self, h, horizons):
            return {}

        def predict(self, state, h, horizons, n, rng):
            return Forecast(np.zeros((n, max(horizons))))
    METHODS["late_method"] = New()
    try:
        assert "late_method" in C.uncovered() and "late_method" not in C.CAUSALITY_REGISTRY
    finally:
        METHODS.pop("late_method")


def test_exemptions_carry_reasons_and_negative_control_still_fails():
    assert all(r.strip() for r in C.EXEMPT.values())
    h, panel, _ = make()
    assert not C.check_causality(lambda p: C.LeakyCentredSmoother(p), h, 700, panel)["passed"]


def test_exempt_garch_levy_base_passes_the_harness_anyway():
    from src.forecast.stochvol import GarchLevy
    h, _, _ = make()
    assert C.check_causality(lambda p: GarchLevy(), h, 700, None, (1, 5), 40, 0)["passed"]
