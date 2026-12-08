"""S13.0.13-18: factor crowding (comomentum), independent bets across alphas, alpha turnover, break-even costs and capacity. Closed forms, simulation checks, point-in-time tests and controls."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize_scalar

from src.alphalab import capacity as cap
from src.alphalab import crowding as cr
from src.alphalab import economics as ec
from src.alphalab.world import simulate_alpha_world


# ------------------------------------------------------------------------------------------------------------- comomentum
def _crowded_returns(rng, T=500, N=60, group=18, lam=0.0):
    f = rng.standard_normal(T)
    e = rng.standard_normal((T, N))
    R = 0.01 * e
    R[:, :group] += 0.01 * lam * f[:, None]
    idx = pd.bdate_range("2018-01-01", periods=T)
    cols = [f"A{i}" for i in range(N)]
    sig = pd.DataFrame(np.tile(np.r_[np.linspace(1, 2, group), np.linspace(-0.5, 0.5, N - group)], (T, 1)), index=idx, columns=cols)   # the first `group` assets are the winners
    return pd.DataFrame(R, index=idx, columns=cols), sig


def test_comomentum_recovers_equicorrelation_of_the_crowded_group():
    lam = 1.0
    R, sig = _crowded_returns(np.random.default_rng(0), lam=lam)
    out = cr.comomentum(R, sig, window=250, share=0.3, step=25)
    rho = lam ** 2 / (1 + lam ** 2)                                           # corr of two assets sharing a unit-loading factor with unit idiosyncratic noise
    assert abs(out["winner"].mean() - rho) < 0.04, out["winner"].mean()
    assert abs(out["loser"].mean()) < 0.03 and abs(out["all"].mean()) < 0.06
    assert out["excess_winner"].mean() > 0.35


def test_comomentum_negative_control_and_point_in_time():
    R, sig = _crowded_returns(np.random.default_rng(1), lam=0.0)
    out = cr.comomentum(R, sig, window=250, share=0.3, step=25)
    assert abs(out["winner"].mean()) < 0.03 and abs(out["excess_winner"].mean()) < 0.04
    a = cr.comomentum(R, sig, window=120, step=10)
    R2 = R.copy()
    R2.iloc[300:] = np.random.default_rng(9).standard_normal(R2.iloc[300:].shape) * 0.05
    b = cr.comomentum(R2, sig, window=120, step=10)
    pd.testing.assert_frame_equal(a.loc[a.index <= R.index[299]], b.loc[b.index <= R.index[299]])
    assert (out["percentile_winner"].dropna().between(0, 1)).all()
    with pytest.raises(ValueError):
        cr.comomentum(R, sig, share=0.9)
    with pytest.raises(ValueError):
        cr.comomentum(R.iloc[:20], sig.iloc[:20], window=250)


# ------------------------------------------------------------------------------------------------------------- bets
def _streams(rng, K, rho, T=40000, mu=0.05):
    f = rng.standard_normal(T)
    X = np.sqrt(rho) * f[:, None] + np.sqrt(1 - rho) * rng.standard_normal((T, K))
    return pd.DataFrame(0.01 * X + mu * 0.01 / np.sqrt(252) * 3, columns=[f"a{i}" for i in range(K)])


@pytest.mark.parametrize("rho", [0.0, 0.5, 0.9])
def test_alpha_bets_closed_form_equicorrelation(rho):
    K = 4
    out = cr.alpha_bets(_streams(np.random.default_rng(2), K, rho))
    target = K / (1 + (K - 1) * rho)                                          # K^2 / sum C for an equicorrelated matrix
    assert out["n_effective"] == pytest.approx(target, rel=0.03)
    assert out["n_implied_by_ir"] == pytest.approx(target, rel=0.2)           # holds when every stream has the same IR; sample IRs differ a little
    assert out["enb_equal_risk"] >= 1.0 and out["enb_equal_risk"] <= K + 1e-9
    assert out["ir_best_in_sample"] >= out["ir_equal_risk"] - 1e-9


def test_alpha_bets_identical_streams_are_one_bet_and_inputs_validated():
    x = pd.Series(np.random.default_rng(3).standard_normal(500) * 0.01)
    out = cr.alpha_bets(pd.DataFrame({"a": x, "b": x, "c": x * 2}))
    assert out["n_effective"] == pytest.approx(1.0, abs=1e-9)
    with pytest.raises(ValueError):
        cr.alpha_bets(pd.DataFrame({"a": x}))


# ------------------------------------------------------------------------------------------------------------- turnover
@pytest.mark.parametrize("phi", [0.0, 0.5, 0.9])
def test_signal_book_turnover_matches_ar1_closed_form(phi):
    w = simulate_alpha_world(n_assets=300, n_days=400, betas=(0.0,), phi=(phi,), seed=7)
    rep = ec.turnover_report(w["signals"]["signal_0"], w["returns"])
    assert rep["turnover_per_period"] == pytest.approx(np.sqrt((1 - phi) / 2), rel=0.04)
    assert rep["ar1_implied_turnover"] == pytest.approx(np.sqrt((1 - phi) / 2), rel=0.1)    # the rank (Spearman) autocorrelation is close to, not equal to, phi
    if phi > 0:
        phi_hat = 2 * np.sin(np.pi * rep["rank_autocorrelation"][1] / 6)            # the AR(1) coefficient implied by the rank autocorrelation (bivariate normal)
        assert rep["position_half_life"] == pytest.approx(np.log(0.5) / np.log(phi_hat))
        assert rep["position_half_life"] == pytest.approx(np.log(0.5) / np.log(phi), rel=0.12)
    assert rep["turnover_per_year"] == pytest.approx(rep["turnover_per_period"] * 252)


def test_signal_book_is_dollar_neutral_gross_one_lagged_and_point_in_time():
    w = simulate_alpha_world(n_assets=50, n_days=200, betas=(0.1,), phi=(0.8,), seed=8)
    b = ec.signal_book(w["signals"]["signal_0"], w["returns"], lag=1)
    W = b["weights"].dropna(how="all")
    assert np.allclose(W.sum(axis=1), 0, atol=1e-10) and np.allclose(W.abs().sum(axis=1), 1, atol=1e-10)
    R2 = w["returns"].copy()
    R2.iloc[120:] = 0.5
    b2 = ec.signal_book(w["signals"]["signal_0"], R2, lag=1)
    pd.testing.assert_series_equal(b["gross"].iloc[:119], b2["gross"].iloc[:119])
    with pytest.raises(ValueError):
        ec.signal_book(w["signals"]["signal_0"], w["returns"], lag=0)
    # a predictive signal earns more with the signal lagged one day than lagged five
    s = simulate_alpha_world(n_assets=100, n_days=1200, betas=(0.15,), phi=(0.2,), seed=9)
    g1 = ec.signal_book(s["signals"]["signal_0"], s["returns"], lag=1)["gross"].mean()
    g5 = ec.signal_book(s["signals"]["signal_0"], s["returns"], lag=5)["gross"].mean()
    assert g1 > 3 * g5 > 0 or g1 > g5 + 0.0005


# ------------------------------------------------------------------------------------------------------------- break-even cost
def test_breakeven_cost_exact_for_constant_series_and_t_target():
    n = 500
    idx = pd.bdate_range("2020-01-01", periods=n)
    g = pd.Series(0.0004, index=idx)
    tau = pd.Series(0.1, index=idx)
    r = ec.breakeven_cost(g, tau, n_boot=20)
    assert r["breakeven_bps"] == pytest.approx(40.0, abs=1e-9)                # 0.0004 / 0.1 = 0.004 = 40 bp per unit traded
    assert r["grid"].loc[0.0, "ann_return"] == pytest.approx(0.0004 * 252)
    # with noise: the net mean is zero at the break-even cost and the t-target cost is lower
    rng = np.random.default_rng(1)
    g2 = pd.Series(0.0004 + 0.003 * rng.standard_normal(n * 4), index=pd.bdate_range("2010-01-01", periods=n * 4))
    t2 = pd.Series(0.1 + 0.02 * rng.random(n * 4), index=g2.index)
    r2 = ec.breakeven_cost(g2, t2, n_boot=100)
    assert r2["breakeven_bps"] == pytest.approx(1e4 * g2.mean() / t2.mean())
    assert r2["ci95_bootstrap_bps"][0] < r2["breakeven_bps"] < r2["ci95_bootstrap_bps"][1]
    if r2["cost_for_t_bps"] is not None:
        assert r2["cost_for_t_bps"] < r2["breakeven_bps"]
        net = g2 - r2["cost_for_t_bps"] * 1e-4 * t2
        assert net.mean() / (net.std() / np.sqrt(len(net))) == pytest.approx(2.0, rel=0.05)
    with pytest.raises(ValueError):
        ec.breakeven_cost(g.iloc[:10], tau.iloc[:10])
    with pytest.raises(ValueError):
        ec.breakeven_cost(g, tau * 0)


def test_breakeven_cost_for_a_noise_alpha_is_not_significant():
    rng = np.random.default_rng(2)
    idx = pd.bdate_range("2010-01-01", periods=1000)
    g = pd.Series(0.003 * rng.standard_normal(1000), index=idx)
    r = ec.breakeven_cost(g, pd.Series(0.2, index=idx), n_boot=50)
    assert r["cost_for_t_bps"] is None or r["cost_for_t_bps"] < abs(r["breakeven_bps"])
    assert r["ci95_bootstrap_bps"][0] < 0 < r["ci95_bootstrap_bps"][1]


# ------------------------------------------------------------------------------------------------------------- capacity
def test_capacity_closed_form_matches_numerical_solutions():
    g, T, c, k = 0.08, 6.0, 0.0005, 2e-6
    out = ec.capacity_closed_form(g, T, c, k, floor_share=0.5)
    net = lambda A: g - T * (c + k * np.sqrt(A))                                # noqa: E731
    assert net(out["A0"]) == pytest.approx(0.0, abs=1e-12)
    assert net(out["A_floor"]) == pytest.approx(0.5 * g, abs=1e-12)
    res = minimize_scalar(lambda a: -a * net(a), bounds=(1.0, out["A0"]), method="bounded", options={"xatol": 1e-3})
    assert out["A_star"] == pytest.approx(res.x, rel=1e-3)
    assert out["profit_at_A_star"] == pytest.approx(-res.fun, rel=1e-6)
    # no capacity when the linear cost alone exceeds the alpha
    dead = ec.capacity_closed_form(0.01, 10.0, 0.002, 1e-6)
    assert dead["A0"] is None
    for bad in ((0, 1, 0, 1), (0.1, 0, 0, 1), (0.1, 1, 0, 0)):
        with pytest.raises(ValueError):
            ec.capacity_closed_form(*bad)


def test_kappa_from_market_reproduces_the_existing_impact_cost_model():
    """cost per year of constant daily trades q = T/252 of the capital in one asset, from alphalab.capacity.impact_cost, equals T kappa sqrt(A) with kappa from the closed form."""
    sigma, adv, T, A = 0.02, 5e9, 8.0, 3e8
    n = 252
    idx = pd.bdate_range("2021-01-01", periods=n)
    trades = pd.DataFrame({"x": np.full(n, T / 252)}, index=idx)
    daily = cap.impact_cost(trades, A, pd.DataFrame({"x": np.full(n, sigma)}, index=idx), pd.DataFrame({"x": np.full(n, adv)}, index=idx), c=1.0)
    kappa = ec.kappa_from_market(sigma, adv, T)
    assert daily.sum() == pytest.approx(T * kappa * np.sqrt(A), rel=1e-12)
    with pytest.raises(ValueError):
        ec.kappa_from_market(0.0, adv, T)
