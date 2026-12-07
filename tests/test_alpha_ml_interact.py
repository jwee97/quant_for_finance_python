"""S13.0.11-12: nonlinear factor interactions (Fama-MacBeth product term, dependent double sort, Friedman H) and factor timing (walk-forward OOS R^2, Clark-West, timing strategy)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.alphalab import interact as it


def _panel(rng, T=500, N=80):
    idx = pd.bdate_range("2016-01-01", periods=T)
    cols = [f"A{i}" for i in range(N)]
    mk = lambda: pd.DataFrame(rng.standard_normal((T, N)), index=idx, columns=cols)   # noqa: E731
    return mk(), mk(), mk()


def test_pure_product_world_shows_interaction_and_no_main_effects():
    rng = np.random.default_rng(0)
    a, b, e = _panel(rng)
    fwd = 0.25 * a * b + e
    r = it.interaction_study(a, b, fwd)
    fm = r["fama_macbeth"]
    assert fm["a_x_b"]["t"] > 8 and fm["a_x_b"]["mean"] > 0
    assert abs(fm["a"]["t"]) < 3.2 and abs(fm["b"]["t"]) < 3.2
    assert r["double_sort"]["contrast"]["t"] > 4 and r["agree"]
    # the sign of the dependence of a's spread on b is the sign of the product term
    assert r["double_sort"]["spread_a_when_b_high"]["mean"] > 0 > r["double_sort"]["spread_a_when_b_low"]["mean"]


def test_additive_world_has_no_interaction_and_false_positive_rate_is_nominal():
    rng = np.random.default_rng(1)
    a, b, e = _panel(rng)
    r = it.interaction_study(a, b, 0.15 * a + 0.15 * b + e)
    assert r["fama_macbeth"]["a"]["t"] > 5 and r["fama_macbeth"]["b"]["t"] > 5
    assert abs(r["fama_macbeth"]["a_x_b"]["t"]) < 3.2
    fp, reps = 0, 120
    for k in range(reps):
        rr = np.random.default_rng(50 + k)
        a, b, e = _panel(rr, T=120, N=40)
        fp += abs(it.interaction_study(a, b, 0.2 * a + e)["fama_macbeth"]["a_x_b"]["t"]) > 1.96
    assert fp / reps < 0.11, fp / reps


def test_interaction_study_validates_and_is_point_in_time():
    rng = np.random.default_rng(2)
    a, b, e = _panel(rng, T=200)
    f = 0.2 * a * b + e
    with pytest.raises(ValueError):
        it.interaction_study(a.iloc[:10], b.iloc[:10], f.iloc[:10])
    with pytest.raises(ValueError):
        it.interaction_study(a, b, f, n_bins=1)
    base = it.interaction_study(a.iloc[:150], b.iloc[:150], f.iloc[:150])
    a2, b2, f2 = a.copy(), b.copy(), f.copy()
    a2.iloc[150:] = 99.0; b2.iloc[150:] = -3.0; f2.iloc[150:] = 7.0
    same = it.interaction_study(a2.iloc[:150], b2.iloc[:150], f2.iloc[:150])
    assert base["fama_macbeth"]["a_x_b"] == same["fama_macbeth"]["a_x_b"]


def test_friedman_h2_closed_forms():
    rng = np.random.default_rng(3)
    X = rng.standard_normal((3000, 3))
    additive = it.friedman_h2(lambda Z: Z[:, 0] + 2 * Z[:, 1] - Z[:, 2], X, 0, 1, n_sub=60)
    assert additive["h2"] < 1e-12
    product = it.friedman_h2(lambda Z: Z[:, 0] * Z[:, 1], X, 0, 1, n_sub=120)
    assert product["h2"] > 0.8
    mixed = it.friedman_h2(lambda Z: Z[:, 0] + Z[:, 1] + Z[:, 0] * Z[:, 1], X, 0, 1, n_sub=150)
    assert abs(mixed["h2"] - 1 / 3) < 0.1                                    # Var(x1 x2) / Var(x1 + x2 + x1 x2) = 1/3 for independent standard normals
    irrelevant = it.friedman_h2(lambda Z: Z[:, 0] * Z[:, 1], X, 0, 2, n_sub=60)
    assert irrelevant["h2"] < 0.35 and irrelevant["h2"] < product["h2"]
    with pytest.raises(ValueError):
        it.friedman_h2(lambda Z: Z[:, 0], X, 1, 1)


def _factor_world(rng, n, b):
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = 0.7 * x[t - 1] + np.sqrt(1 - 0.49) * rng.standard_normal()
    r = np.zeros(n)
    r[1:] = 0.01 * (b * x[:-1] + rng.standard_normal(n - 1))
    idx = pd.bdate_range("2010-01-04", periods=n)
    return pd.Series(r, index=idx), pd.Series(x, index=idx, name="x")


def test_factor_timing_finds_planted_predictability():
    rng = np.random.default_rng(4)
    f, x = _factor_world(rng, 3500, 0.15)
    r = it.factor_timing(f, x)
    pop_r2 = 0.15 ** 2 / (0.15 ** 2 + 1)
    assert 0.3 * pop_r2 < r["oos_r2"] < 1.2 * pop_r2, (r["oos_r2"], pop_r2)
    assert r["clark_west"]["p_value"] < 0.01
    assert r["timing"]["sharpe_net"] > r["static"]["sharpe"]


def test_factor_timing_negative_control_is_not_fooled():
    r2, rej, reps = [], 0, 80
    for k in range(reps):
        rng = np.random.default_rng(200 + k)
        f, x = _factor_world(rng, 900, 0.0)
        out = it.factor_timing(f, x, min_train=250)
        r2.append(out["oos_r2"])
        rej += out["clark_west"]["p_value"] < 0.05
    assert np.mean(r2) < 0.0                                                  # estimation noise makes the model worse than the mean
    assert rej / reps < 0.12, rej / reps


def test_factor_timing_is_point_in_time_and_sign_restriction_works():
    rng = np.random.default_rng(5)
    f, x = _factor_world(rng, 1500, 0.15)
    a = it.factor_timing(f, x)
    f2, x2 = f.copy(), x.copy()
    f2.iloc[1000:] = rng.standard_normal(500) * 5
    x2.iloc[1000:] = rng.standard_normal(500) * 9
    b = it.factor_timing(f2, x2)
    pd.testing.assert_series_equal(a["forecasts"]["model"].iloc[:1001], b["forecasts"]["model"].iloc[:1001])
    pd.testing.assert_series_equal(a["net_returns"].iloc[:1000], b["net_returns"].iloc[:1000])
    wrong = it.factor_timing(f, x, expected_sign={"x": -1})
    assert wrong["coefficients_last"]["x"] == 0.0 and abs(wrong["oos_r2"]) < 0.01     # slope set to zero: the forecast is the intercept (about the mean)
    right = it.factor_timing(f, x, expected_sign={"x": 1})
    assert right["oos_r2"] > 0.5 * a["oos_r2"]
    with pytest.raises(ValueError):
        it.factor_timing(f.iloc[:100], x.iloc[:100])
