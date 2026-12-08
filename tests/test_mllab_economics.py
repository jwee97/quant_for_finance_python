"""S14.09-11: regime-conditioned evaluation, economic loss functions, utility-aware training (the exact OLS identity, caps and costs, controls)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.mllab import core as cm
from src.mllab import economics as ec


def test_utility_training_equals_ols_over_gamma_sigma2_exactly_when_quadratic():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((2000, 4))
    y = X @ np.array([0.3, -0.2, 0.0, 0.1]) + rng.standard_normal(2000)
    for gamma in (1.0, 5.0, 20.0):
        r = ec.train_utility(X, y, gamma)
        s2 = y.var()
        assert np.allclose(r["beta"], np.linalg.lstsq(X, y, rcond=None)[0] / (gamma * s2), atol=1e-12)
        g = ec._objective(r["beta"] + 1e-5, X, y, None, gamma, s2, 0.0, None) - ec._objective(r["beta"], X, y, None, gamma, s2, 0.0, None)
        assert g > 0                                                                      # a perturbation lowers the utility: this is the maximiser
    # the iterative optimiser reaches the same point when forced to iterate (a cap so large it never binds)
    forced = ec.train_utility(X, y, 5.0, cap=1e6)
    assert np.allclose(forced["beta"], ec.train_utility(X, y, 5.0)["beta"], atol=2e-4)


def test_cap_and_cost_change_the_solution_in_the_expected_direction():
    rng = np.random.default_rng(1)
    nd, na = 300, 10
    X = np.zeros((nd, na, 3))
    X[0] = rng.standard_normal((na, 3))
    for t in range(1, nd):
        X[t] = 0.95 * X[t - 1] + np.sqrt(1 - 0.95 ** 2) * rng.standard_normal((na, 3))
    Xf = X.reshape(-1, 3)
    y = 0.25 * Xf[:, 0] + rng.standard_normal(len(Xf))
    base = ec.train_utility(Xf, y, 5.0, cap=1.0, W_shape=(nd, na))
    costly = ec.train_utility(Xf, y, 5.0, cost=0.05, cap=1.0, W_shape=(nd, na))
    assert np.linalg.norm(costly["beta"]) < np.linalg.norm(base["beta"])                  # a cost on trading shrinks the position
    ols = base["ols_over_gamma_sigma2"]
    u_ols = -ec._objective(ols, Xf, y, (nd, na), 5.0, y.var(), 0.0, 1.0)
    assert base["utility"] >= u_ols - 1e-9                                                  # the optimiser is at least as good as the OLS point under its own objective
    with pytest.raises(ValueError):
        ec.train_utility(Xf, y, 5.0, cost=0.01)


def test_economic_scores_hand_computed():
    idx = pd.MultiIndex.from_product([pd.bdate_range("2020-01-01", periods=2), ["a", "b"]], names=["date", "asset"])
    pred = pd.Series([2.0, -1.0, 1.0, 1.0], index=idx)
    y = pd.Series([1.0, -1.0, -1.0, 2.0], index=idx)
    s2 = y.var()
    s = ec.economic_scores(pred, y, gamma=1.0, cost_bps=0.0, cap=100.0, sigma2=s2)
    w = 100 * np.tanh(pred / s2 / 100)
    assert s["mse"] == pytest.approx(np.mean((pred - y) ** 2)) and s["mae"] == pytest.approx(np.mean(np.abs(pred - y)))
    assert s["directional"] == pytest.approx(np.mean(np.abs(y) * (np.sign(pred) != np.sign(y))))          # one wrong sign (asset a, date 2): |y| = 1, averaged over 4 rows
    assert s["utility"] == pytest.approx(np.mean(w * y - 0.5 * s2 * w ** 2))
    cost = ec.economic_scores(pred, y, gamma=1.0, cost_bps=100.0, cap=100.0, sigma2=s2)
    dw = np.abs(np.array([w.iloc[2] - w.iloc[0], w.iloc[3] - w.iloc[1]]))
    assert s["utility"] - cost["utility"] == pytest.approx(0.01 * dw.sum() / 4)


def test_losses_can_rank_models_differently():
    """A forecaster with the smaller squared error is not necessarily the one that earns more: a shrunken forecast has lower MSE and the same ranking, an over-confident one the reverse."""
    p = cm.simulate_panel(n_assets=40, n_days=500, truth="linear", strength=0.3, seed=2)
    pred = cm.walk_forward(p, lambda: cm.make_model("ridge"), None, 200, 50)
    shrunk, loud = pred * 0.3, pred * 40.0
    a, b = ec.economic_scores(shrunk, p.y, 5.0, 5.0, 1.0), ec.economic_scores(loud, p.y, 5.0, 5.0, 1.0)
    assert a["mse"] < b["mse"]
    assert cm.daily_ic(shrunk, p.y).mean() == pytest.approx(cm.daily_ic(loud, p.y).mean())             # the same ranking
    assert a["utility"] != b["utility"]


def test_utility_training_with_heavy_costs_lowers_turnover_and_does_not_lose_net_utility():
    p = cm.simulate_panel(n_assets=30, n_days=600, n_features=4, n_true=2, truth="linear", strength=0.2, phi_x=0.8, seed=3)
    r = ec.utility_comparison(p, gamma=5.0, cost_bps=60.0, cap=0.5, first_test=250, step=70)
    assert r["utility_trained"]["turnover"] < r["mse_trained"]["turnover"]
    assert r["utility_trained"]["utility"] >= r["mse_trained"]["utility"] - 2e-4
    # no costs, no cap binding: the two trainings give the same forecast direction (the exact identity), so the same IC
    z = ec.utility_comparison(p, gamma=5.0, cost_bps=0.0, cap=1e3, first_test=250, step=70)
    assert z["ic_utility"] == pytest.approx(z["ic_mse"], abs=1e-6)


def test_regime_ic_finds_a_state_dependent_forecaster_and_not_otherwise():
    rng = np.random.default_rng(4)
    T, N = 900, 30
    idx = pd.bdate_range("2016-01-01", periods=T)
    mi = pd.MultiIndex.from_product([idx, [f"a{i}" for i in range(N)]], names=["date", "asset"])
    state = pd.Series(np.zeros(T), index=idx)
    for t in range(1, T):
        state.iloc[t] = 0.9 * state.iloc[t - 1] + rng.standard_normal()
    pred = pd.Series(rng.standard_normal(T * N), index=mi)
    slope = np.where(state.shift(1).fillna(0).to_numpy() > 0, 0.4, 0.0)
    y = pd.Series(np.repeat(slope, N) * pred.to_numpy() + rng.standard_normal(T * N), index=mi)
    r = ec.regime_ic(pred, y, state, 2)
    assert r["bins"]["mean_ic"].iloc[1] > r["bins"]["mean_ic"].iloc[0] + 0.1 and r["top_minus_bottom"]["t"] > 4
    flat = pd.Series(0.2 * pred.to_numpy() + rng.standard_normal(T * N), index=mi)
    f = ec.regime_ic(pred, flat, state, 2)
    assert abs(f["top_minus_bottom"]["t"]) < 3.2
