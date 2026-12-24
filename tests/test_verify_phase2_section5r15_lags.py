"""Section 5 round 15 (independent verifier): negative lag / horizon / lookback in packages the round-14 fixer did not cover (models, risk, engine, swaps). Found with the blind harness
(tests/verify_r14_blind_harness.py, 884 callables of assets, derivatives, distributional, engine, equity, econometrics, instruments, ledger, microstructure, models, network, risk, riskengine, swaps, systemic).

A negative overlap horizon is silently clamped to 'no overlap' (the t-statistic or standard error is the one for non-overlapping observations: look-ahead by overlap) and a negative lookback turns ``hist[-lookback:]`` into
``hist[abs(lookback):]`` (a window that grows with history instead of the last n values). Controls assert the positive behaviour; the pins are strict xfails that fail under --runxfail for the stated reason."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.models import regression as reg

RNG = np.random.default_rng(15)
IDX = pd.date_range("2020-01-01", periods=300, freq="B")
X = pd.DataFrame({"x": RNG.normal(size=300)}, index=IDX)
Y = pd.Series(0.2 * X["x"] + RNG.normal(size=300), index=IDX)
IC = pd.Series(RNG.normal(0.03, 0.1, 300), index=IDX)


def test_control_a_positive_horizon_changes_the_hac_lags_and_the_adjusted_t_statistic():
    assert reg.newey_west_lags(21) == 20 and reg.newey_west_lags(1) == 0
    a, b = reg.ic_summary(IC, horizon=1), reg.ic_summary(IC, horizon=21)
    assert a != b


def _same_as_horizon_one(fn):
    return fn(-5) == fn(1)


@pytest.mark.xfail(strict=True, reason="CLAMP-TO-ONE: models.regression.ic_summary(horizon=-5) uses max(horizon, 1): the result is IDENTICAL to horizon=1 (the overlap correction is switched off, the t-statistic is inflated) with no refusal")
def test_pin_ic_summary_refuses_a_negative_horizon():
    with pytest.raises((ValueError, TypeError)):
        reg.ic_summary(IC, horizon=-5)


@pytest.mark.xfail(strict=True, reason="CLAMP-TO-ZERO: models.regression.newey_west_lags(-5) == newey_west_lags(0) == 0 (max(int(horizon) - 1, 0)): a negative horizon is read as no overlap, no refusal")
def test_pin_newey_west_lags_refuses_a_negative_horizon():
    with pytest.raises((ValueError, TypeError)):
        reg.newey_west_lags(-5)


@pytest.mark.xfail(strict=True, reason="CLAMP-TO-ZERO: models.regression.ols_hac(horizon=-5) fits the same HAC covariance as horizon=1 (0 overlap lags); no refusal")
def test_pin_ols_hac_refuses_a_negative_horizon():
    with pytest.raises((ValueError, TypeError)):
        reg.ols_hac(Y, X, horizon=-5)


@pytest.mark.xfail(strict=True, reason="CLAMP-TO-ZERO: models.regression.compare_standard_errors(horizon=-5) runs with the horizon-1 overlap correction; no refusal")
def test_pin_compare_standard_errors_refuses_a_negative_horizon():
    with pytest.raises((ValueError, TypeError)):
        reg.compare_standard_errors(Y, X, horizon=-5)


def _lookback_cases():
    from src.engine.risk import PortfolioRisk
    from src.engine.strategies.basis import BasisStrategy
    from src.swaps.strategies import CurveTradeStrategy, TenorBasisStrategy
    return {
        "PortfolioRisk": lambda v: PortfolioRisk(lookback=v),
        "BasisStrategy": lambda v: BasisStrategy("S", "D", lookback=v),
        "CurveTradeStrategy": lambda v: CurveTradeStrategy(lookback=v),
        "TenorBasisStrategy": lambda v: TenorBasisStrategy(lookback=v),
    }


@pytest.mark.parametrize("name", ["PortfolioRisk", "BasisStrategy", "CurveTradeStrategy", "TenorBasisStrategy"])
def test_control_a_zero_or_positive_lookback_constructs(name):
    _lookback_cases()[name](60)


@pytest.mark.parametrize("name", [pytest.param(n, marks=pytest.mark.xfail(strict=True, reason=f"NEGATIVE-LOOKBACK: {n}(lookback=-5) constructs: the window is read as hist[-lookback:] = hist[5:] (a window that grows with "
                                               "history) instead of being refused")) for n in ("PortfolioRisk", "BasisStrategy", "CurveTradeStrategy", "TenorBasisStrategy")])
def test_pin_a_negative_lookback_is_refused_at_construction(name):
    with pytest.raises((ValueError, TypeError)):
        _lookback_cases()[name](-5)


@pytest.mark.xfail(strict=True, reason="NEGATIVE-LOOKBACK: risk.var.compare_var_methods(lookback=-5, min_lookback=-5) is accepted (rolling window from the future side of the sample is not defined); no refusal")
def test_pin_compare_var_methods_refuses_negative_lookbacks():
    from src.risk.var import compare_var_methods
    r = pd.Series(RNG.normal(0, 0.01, 600), index=pd.date_range("2018-01-01", periods=600, freq="B"))
    with pytest.raises((ValueError, TypeError)):
        compare_var_methods(r, lookback=-5, min_lookback=-5)
