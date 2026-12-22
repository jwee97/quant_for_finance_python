"""S10.0.18: ``forecast_kind = "distribution"`` of the allocation run() consumes the distribution (``src/ml/alloc_distribution.py``).

Numerical reference: an independent brute-force optimum of the mean-CVaR programme (no scipy, no cvxpy: a fine grid over the one free weight and the exact Rockafellar-Uryasev tail average); point in time:
rewriting every return after the decision leaves the earlier weights bit-identical; refusals: assets, order, horizon, availability, units, shape, non-finite values."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.ml import alloc_distribution as dist
from src.ml import portfolio_alloc as pa
from tests.test_portfolio_allocation import panel, score_of, signal

H = 5
N = 330


def _returns(n=N, k=3, seed=1):
    return panel(vols=(0.01,) * k, seed=seed, n=n)


def _panel(r, tail=False, S=200, seed=0, mean=0.01, model="density-v1", horizon=H, available=None, assets=None):
    rng = np.random.default_rng(seed)
    n, k = len(r), r.shape[1]
    b = rng.standard_normal((n, S, k)) * 0.03
    if tail:                                                                       # asset 0: a 8% chance of -20%
        crash = rng.random((n, S)) < 0.08
        b[..., 0] = np.where(crash, -0.20, b[..., 0])
    b = b - b.mean(axis=1, keepdims=True) + mean                                   # the SAME mean (exactly) in every row and asset, whatever the tail
    return dist.DistributionPanel(r.index, tuple(assets or r.columns), horizon, b, model, r.index if available is None else available)


def _sig(allocator="cvar", **kw):
    return signal(allocator, forecast_kind="distribution", risk_aversion=10.0, **kw)


def _run(r, p, allocator="cvar", **kw):
    return pa.run(score_of(r, [0.01] * r.shape[1]), r, None, _sig(allocator, **kw), distribution=p)


# ------------------------------------------------------------------------------------------------ the distribution is read
def test_same_mean_fatter_left_tail_gives_a_different_more_defensive_allocation():
    r = _returns()
    thin, _ = _run(r, _panel(r, tail=False))
    fat, log = _run(r, _panel(r, tail=True))
    assert np.allclose(_panel(r, False).mean_frame().to_numpy(), _panel(r, True).mean_frame().to_numpy(), atol=1e-12), "the two distributions have the same mean"
    assert fat.iloc[-1]["S0"] < thin.iloc[-1]["S0"] - 0.10, (fat.iloc[-1].to_dict(), thin.iloc[-1].to_dict())
    assert abs(fat.iloc[-1].sum() - 1.0) < 1e-6
    rec = [x for x in log["records"] if x.get("weights")][-1]
    assert rec["distribution"]["source"] == "panel" and rec["distribution"]["n_scenarios"] == 200 and "scenarios (tail and dependence)" in rec["distribution"]["consumed_by_allocator"]
    assert log["distribution"]["model_version"] == "density-v1" and log["distribution"]["origin"] == "simulated"


def test_the_old_flat_mean_behaviour_is_gone():
    """The opposite of the former pin: a distribution is not flattened to its mean any more."""
    with pytest.raises(pa.AllocationError, match="not a point forecast"):
        pa.to_expected_return(pd.DataFrame({"a": [0.01]}), "distribution")
    r = _returns()
    w_ret, _ = pa.run(score_of(r, [0.01] * 3), r, None, signal("cvar", forecast_kind="return", risk_aversion=10.0))
    w_dist, _ = _run(r, _panel(r, tail=True))
    assert not np.allclose(w_ret.iloc[-1].to_numpy(), w_dist.iloc[-1].to_numpy(), atol=1e-3), "a return forecast and a distribution with the same mean are different decisions"


def test_covariance_allocator_reads_the_predictive_covariance():
    r = _returns()
    p = _panel(r, tail=False, seed=3)
    scale = p.samples.copy()
    scale[..., 1] = (scale[..., 1] - 0.01) * 4 + 0.01                              # asset 1 is four times as uncertain in the distribution; the trailing returns say nothing of it
    q = dist.DistributionPanel(r.index, p.assets, H, scale, "density-v2", r.index)
    w, log = _run(r, q, "mean_variance")
    assert w.iloc[-1]["S1"] < w.iloc[-1]["S0"] - 0.1 and w.iloc[-1]["S1"] < w.iloc[-1]["S2"] - 0.1
    rec = [x for x in log["records"] if x.get("weights")][-1]
    assert "predictive covariance" in rec["distribution"]["consumed_by_allocator"]
    flat, _ = pa.run(score_of(r, [0.01] * 3), r, None, signal("mean_variance", forecast_kind="return", risk_aversion=10.0))
    assert abs(flat.iloc[-1]["S1"] - flat.iloc[-1]["S0"]) < 0.1, "with a return forecast the same trailing returns give no such tilt"


def test_an_allocator_that_reads_neither_scenarios_nor_covariance_is_labelled_so():
    r = _returns()
    _, log = _run(r, _panel(r), "equal_weight")
    rec = [x for x in log["records"] if x.get("weights")][-1]
    assert rec["distribution"]["consumed_by_allocator"][0].startswith("nothing")


# ------------------------------------------------------------------------------------------------ numerical reference
def _cvar(losses, alpha):
    """Exact Rockafellar-Uryasev CVaR: min over zeta of zeta + E[(L - zeta)+]/(1 - alpha), at the sample points (the minimum of a piecewise-linear convex function sits at a knot)."""
    return min(z + np.maximum(losses - z, 0.0).mean() / (1.0 - alpha) for z in losses)


def test_cvar_book_equals_an_independent_brute_force_optimum():
    r = _returns(k=2)
    p = _panel(r, tail=True, S=150, seed=5, mean=0.004)
    w, log = pa.run(score_of(r, [0.004, 0.004]), r, None, _sig("cvar", cvar_alpha=0.9), distribution=p)
    i = (len(r) - 1) // H * H                                                      # the last decision row (a decision every h = 5 rows; the book is held between them)
    dev = p.samples[i] - p.samples[i].mean(axis=0)
    mu = p.samples[i].mean(axis=0)
    kappa, alpha = 10.0 / 2.0, 0.9
    best, best_a = math.inf, None
    for a in np.linspace(0.0, 1.0, 2001):
        wv = np.array([a, 1.0 - a])
        val = -float(mu @ wv) + kappa * _cvar(-(dev @ wv), alpha)
        if val < best:
            best, best_a = val, a
    assert abs(w.iloc[-1]["S0"] - best_a) < 2e-3, (w.iloc[-1].to_dict(), best_a)
    wv = w.iloc[-1].to_numpy()
    mine = -float(mu @ wv) + kappa * _cvar(-(dev @ wv), alpha)
    assert abs(mine - best) < 1e-6


# ------------------------------------------------------------------------------------------------ point in time
def test_rewriting_returns_after_the_decision_leaves_the_weights_bit_identical():
    r = _returns(n=360)
    cut = 300
    p = _panel(r, tail=True, S=120, seed=2)
    base, _ = _run(r, p)
    r2 = r.copy()
    r2.iloc[cut + 1:] = np.random.default_rng(9).standard_normal(r2.iloc[cut + 1:].shape) * 0.2
    s2 = p.samples.copy()
    s2[cut + 1:] = _panel(r, tail=False, S=120, seed=77).samples[cut + 1:]                  # and the distributions issued after the decision are rewritten too
    p2 = dist.DistributionPanel(p.index, p.assets, H, s2, p.model_version, p.available_at)
    changed, _ = _run(r2, p2)
    pd.testing.assert_frame_equal(base.iloc[:cut + 1], changed.iloc[:cut + 1], check_exact=True)
    assert not base.iloc[cut + 1:].equals(changed.iloc[cut + 1:]), "the control: the later weights do move"


def test_model_error_distribution_is_point_in_time_too():
    r = _returns(n=360)
    cut = 300
    sc = score_of(r, [0.0] * 3)
    base, log = pa.run(sc, r, None, _sig("cvar"))
    r2 = r.copy()
    r2.iloc[cut + 1:] = np.random.default_rng(9).standard_normal(r2.iloc[cut + 1:].shape) * 0.2
    changed, _ = pa.run(sc, r2, None, _sig("cvar"))
    pd.testing.assert_frame_equal(base.iloc[:cut + 1], changed.iloc[:cut + 1], check_exact=True)
    assert log["distribution"]["source"] == "model_errors" and "not a density model" in log["distribution"]["note"]


def test_model_error_distribution_sees_a_fatter_left_tail():
    n = 700
    rng = np.random.default_rng(4)
    base = rng.standard_normal((n, 2)) * 0.01

    def book(fat):
        x = base.copy()
        if fat:
            crash = rng.random(n) < 0.05
            x[:, 0] = np.where(crash, -0.08, x[:, 0] * 0.3)
        else:
            x[:, 0] = x[:, 0] * 1.0
        r = pd.DataFrame(x, index=pd.bdate_range("2018-01-01", periods=n), columns=["S0", "S1"])
        w, _ = pa.run(score_of(r, [0.0, 0.0]), r, None, _sig("cvar"))
        return w.iloc[-1]["S0"]

    assert book(True) < book(False) - 0.05


# ------------------------------------------------------------------------------------------------ refusals
def _refused(p, text, r=None, sig=None, **kw):
    r = _returns() if r is None else r
    with pytest.raises(pa.AllocationError, match=text):
        pa.run(score_of(r, [0.01] * r.shape[1]), r, None, sig or _sig(), distribution=p, **kw)


def test_misaligned_inputs_are_refused_not_repaired():
    r = _returns()
    good = _panel(r)
    _refused(_panel(r, horizon=10), "10 trading days but the allocation's forecast horizon is 5")
    _refused(good, "forecast is for 7 trading days", sig=_sig(forecast_horizon=7))
    perm = dist.DistributionPanel(r.index, ("S1", "S0", "S2"), H, good.samples, "m", r.index)
    _refused(perm, "another ORDER")
    _refused(_panel(r, assets=("S0", "S1", "X9")), "allocation's are")
    short = dist.DistributionPanel(r.index[:-1], good.assets, H, good.samples[:-1], "m", r.index[:-1])
    _refused(short, "one row per decision date")
    late = r.index.copy().to_series()
    late.iloc[40] = r.index[41]
    _refused(_panel(r, available=pd.DatetimeIndex(late)), "became available at.*look-ahead")
    _refused(good, "model 'density-v1' but model_version 'other' was expected", expect_model_version="other")
    _refused(good, "holding window", sig=_sig(holding_days=10))
    with pytest.raises(pa.AllocationError, match="would be ignored"):
        pa.run(score_of(r, [0.01] * 3), r, None, signal("cvar", forecast_kind="return"), distribution=good)


@pytest.mark.parametrize("mutate, text", [
    (lambda s: np.where(np.arange(s.size).reshape(s.shape) == 7, np.nan, s), "finite"),
    (lambda s: np.where(np.arange(s.size).reshape(s.shape) == 7, np.inf, s), "finite"),
    (lambda s: np.where(np.arange(s.size).reshape(s.shape) == 7, -1.5, s), "log return or a percentage"),
    (lambda s: s[:, :50], "at least 100 scenarios"),
    (lambda s: s[0], "dates, scenarios, assets"),
])
def test_bad_scenario_arrays_are_refused_at_construction(mutate, text):
    r = _returns(n=40)
    good = _panel(r, S=120)
    with pytest.raises(dist.DistributionError, match=text):
        dist.DistributionPanel(r.index, good.assets, H, mutate(good.samples), "m", r.index)


def test_units_scale_origin_and_version_are_validated():
    r = _returns(n=40)
    s = _panel(r, S=120).samples
    for kw, text in (({"unit": "log_return"}, "unit must be"), ({"scale": "percent"}, "scale one of"), ({"origin": "real"}, "origin must be"), ({"model_version": " "}, "model_version"), ({"horizon": 0}, "horizon")):
        args = {"index": r.index, "assets": ("S0", "S1", "S2"), "horizon": H, "samples": s, "model_version": "m", "available_at": r.index, **kw}
        with pytest.raises(dist.DistributionError, match=text):
            dist.DistributionPanel(**args)


def test_panel_with_an_fx_context_is_refused():
    r = _returns()
    with pytest.raises(pa.AllocationError, match="exchange-rate context"):
        pa.run(score_of(r, [0.01] * 3), r, None, _sig(), fx=pa.fxm.FxContext.__new__(pa.fxm.FxContext), distribution=_panel(r))


def test_from_margins_uses_the_engines_copula_routine():
    from src.distributional.predictive import Normal

    idx = pd.bdate_range("2020-01-01", periods=3)
    margins = [[Normal([0.01], [0.02]), Normal([0.0], [0.05])] for _ in idx]
    p = dist.DistributionPanel.from_margins(idx, ("A", "B"), margins, np.array([[1.0, 0.8], [0.8, 1.0]]), 5, "normal-v1", n=400, seed=1)
    assert p.samples.shape == (3, 400, 2) and abs(p.samples[0, :, 0].mean() - 0.01) < 0.005
    assert np.corrcoef(p.samples[0].T)[0, 1] > 0.6
    with pytest.raises(dist.DistributionError, match="one list of margins"):
        dist.DistributionPanel.from_margins(idx, ("A", "B"), margins[:2], None, 5, "m", n=400)
