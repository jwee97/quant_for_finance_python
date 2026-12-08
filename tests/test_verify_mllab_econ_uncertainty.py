"""Independent verification of the ML Lab economic losses, utility-aware training, regime-conditioned evaluation, uncertainty calibration, disagreement and ensemble diversity (S14.0.09-14)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from scipy.optimize import minimize

from src.mllab import core as cm
from src.mllab import economics as ec
from src.mllab import uncertainty as un


def _idx(T, N, start="2020-01-01"):
    return pd.MultiIndex.from_product([pd.bdate_range(start, periods=T), [f"a{i:02d}" for i in range(N)]], names=["date", "asset"])


# ------------------------------------------------------------------------------------------------------------------ economic losses
def test_economic_scores_match_an_independent_loop_implementation():
    rng = np.random.default_rng(0)
    T, N = 30, 6
    idx = _idx(T, N)
    y = pd.Series(rng.standard_normal(T * N) * 0.02, index=idx)
    pred = pd.Series(0.3 * y.to_numpy() + rng.standard_normal(T * N) * 0.01, index=idx)
    gamma, bps, cap = 5.0, 10.0, 0.7
    got = ec.economic_scores(pred, y, gamma, bps, cap)
    s2 = float(y.var())
    P, Y = pred.to_numpy().reshape(T, N), y.to_numpy().reshape(T, N)
    W = cap * np.tanh(P / (gamma * s2) / cap)
    dW = np.vstack([np.zeros((1, N)), np.abs(np.diff(W, axis=0))])
    U = W * Y - 0.5 * gamma * s2 * W ** 2 - bps * 1e-4 * dW
    assert got["utility"] == pytest.approx(U.mean(), rel=1e-12)
    assert got["mse"] == pytest.approx(np.mean((P - Y) ** 2), rel=1e-12)
    assert got["mae"] == pytest.approx(np.mean(np.abs(P - Y)), rel=1e-12)
    assert got["directional"] == pytest.approx(np.mean(np.abs(Y) * (np.sign(P) != np.sign(Y))), rel=1e-12)
    assert got["gross_return"] == pytest.approx((W * Y).mean(), rel=1e-12)
    assert got["turnover"] == pytest.approx(dW.mean(), rel=1e-12)
    book = (W * Y - bps * 1e-4 * dW).mean(axis=1)
    assert got["sharpe"] == pytest.approx(book.mean() / book.std(ddof=1) * np.sqrt(252), rel=1e-10)


def test_squared_error_and_utility_can_rank_models_differently():
    """A shrunken forecast has the larger MSE (it misses the scale) but earns the same rank IC; utility at the right scale differs by construction: the lab's claim that losses re-rank models."""
    rng = np.random.default_rng(1)
    idx = _idx(200, 20)
    sig = rng.standard_normal(len(idx))
    y = pd.Series(0.02 * (0.3 * sig + rng.standard_normal(len(idx))), index=idx)
    good = pd.Series(0.02 * 0.3 * sig, index=idx)
    big = good * 6.0
    a, b = ec.economic_scores(good, y, 5.0, 0.0, 1.0), ec.economic_scores(big, y, 5.0, 0.0, 1.0)
    assert a["mse"] < b["mse"] and a["utility"] > b["utility"]
    a2, b2 = ec.economic_scores(good, y, 5.0, 0.0, 10.0), ec.economic_scores(good * 0.2, y, 5.0, 0.0, 10.0)
    assert cm.score(good, y)["ic"] == pytest.approx(cm.score(good * 0.2, y)["ic"], abs=1e-12)
    assert a2["utility"] > b2["utility"]


# ------------------------------------------------------------------------------------------------------------------ utility training
def test_utility_training_without_cap_or_cost_is_ols_over_gamma_sigma2_exactly():
    rng = np.random.default_rng(2)
    X = rng.standard_normal((600, 4))
    y = X @ np.array([0.3, -0.2, 0.0, 0.1]) + rng.standard_normal(600)
    gamma = 7.0
    s2 = float(y.var())
    out = ec.train_utility(X, y, gamma, s2)
    ols = np.linalg.lstsq(X, y, rcond=None)[0]
    assert np.allclose(out["beta"], ols / (gamma * s2), atol=1e-12)
    # independent numerical maximiser of the mean-variance utility reaches the same point
    f = lambda b: -np.mean((X @ b) * y - 0.5 * gamma * s2 * (X @ b) ** 2)                     # noqa: E731
    r = minimize(f, np.zeros(4), method="BFGS", options={"gtol": 1e-12})
    assert np.allclose(r.x, out["beta"], atol=1e-6)


def test_utility_training_with_a_cap_matches_an_independent_optimiser_and_is_not_ols():
    rng = np.random.default_rng(3)
    X = rng.standard_normal((800, 3))
    y = X @ np.array([0.6, 0.0, -0.4]) + rng.standard_normal(800)
    gamma, cap = 3.0, 0.5
    s2 = float(y.var())
    out = ec.train_utility(X, y, gamma, s2, 0.0, cap)
    f = lambda b: -np.mean(cap * np.tanh((X @ b) / cap) * y - 0.5 * gamma * s2 * (cap * np.tanh((X @ b) / cap)) ** 2)    # noqa: E731
    best = min((minimize(f, b0, method="BFGS", options={"gtol": 1e-10}) for b0 in (np.zeros(3), out["beta"], 0.1 * rng.standard_normal(3))), key=lambda r: r.fun)
    assert -f(out["beta"]) >= -best.fun - 1e-6
    assert not np.allclose(out["beta"], out["ols_over_gamma_sigma2"], rtol=0.02)
    assert out["utility"] == pytest.approx(-f(out["beta"]), rel=1e-9)


def test_utility_training_with_cost_reaches_a_stationary_point_and_beats_ols_start_in_sample():
    rng = np.random.default_rng(4)
    T, N = 150, 10
    z = rng.standard_normal((T, N, 2))
    for t in range(1, T):
        z[t] = 0.9 * z[t - 1] + np.sqrt(1 - 0.81) * z[t]
    X = z.reshape(-1, 2)
    y = X @ np.array([0.05, 0.02]) + rng.standard_normal(T * N)
    gamma, s2, cost = 2.0, float(y.var()), 0.05
    out = ec.train_utility(X, y, gamma, s2, cost, 2.0, (T, N))
    u = lambda b: np.mean(2.0 * np.tanh(X @ b / 2.0) * y - 0.5 * gamma * s2 * (2.0 * np.tanh(X @ b / 2.0)) ** 2) - cost * np.mean(np.abs(np.diff((2.0 * np.tanh(X @ b / 2.0)).reshape(T, N), axis=0)))   # noqa: E731
    assert u(out["beta"]) >= u(out["ols_over_gamma_sigma2"]) - 1e-9
    h = 1e-5
    g = np.array([(u(out["beta"] + h * e) - u(out["beta"] - h * e)) / (2 * h) for e in np.eye(2)])
    assert np.linalg.norm(g) < 5e-4 * max(1.0, abs(u(out["beta"])) * 100)
    with pytest.raises(ValueError):
        ec.train_utility(X, y, gamma, s2, cost, 2.0, None)


def test_utility_training_gives_no_gain_when_nothing_binds_and_cost_is_the_only_difference():
    """Claim in the lab: the only reasons utility training differs from squared-error training are a cap and a cost. With neither the walk-forward utility-trained and OLS-trained positions coincide."""
    p = cm.simulate_panel(20, 400, 4, 3, "linear", strength=0.2, seed=5)
    r = ec.utility_comparison(p, gamma=5.0, cost_bps=0.0, cap=1e6, first_test=160, step=42)
    a, b = r["mse_trained"], r["utility_trained"]
    assert a["utility"] == pytest.approx(b["utility"], rel=1e-6, abs=1e-9)
    assert r["ic_mse"] == pytest.approx(r["ic_utility"], abs=1e-9)


# ------------------------------------------------------------------------------------------------------------------ point in time of the evaluation
@pytest.mark.xfail(strict=True, reason="DEFECT (minor): economic_scores sizes positions with sigma2 = the variance of the labels over the WHOLE evaluated sample, so a position at date t depends on labels realised after t; "
                                       "rewriting later labels changes the scale of every earlier position. utility_comparison's 'positions() recovers the trained position exactly' holds only when the evaluation variance equals the training variance.")
def test_economic_scores_position_scale_does_not_use_labels_realised_after_the_decision():
    rng = np.random.default_rng(6)
    T, N = 100, 8
    idx = _idx(T, N)
    y = pd.Series(rng.standard_normal(T * N) * 0.02, index=idx)
    pred = pd.Series(0.2 * y.to_numpy() + rng.standard_normal(T * N) * 0.01, index=idx)
    y2 = y.copy()
    y2.iloc[50 * N:] *= 4.0                                           # rewrite the future
    both = ec.economic_scores(pred, y2, 5.0, 10.0, 1.0)
    base = ec.economic_scores(pred, y, 5.0, 10.0, 1.0)
    assert both["sigma2"] == pytest.approx(base["sigma2"], rel=1e-12)


def test_regime_ic_bins_use_only_the_past_of_the_state():
    """The state at date t enters the bin of date t+lag by its expanding quantile; rewriting the state after a cut cannot move any bin assignment before it."""
    rng = np.random.default_rng(7)
    p = cm.simulate_panel(20, 500, 4, 3, "linear", strength=0.4, seed=8)
    pred = cm.walk_forward(p, lambda: cm.make_model("ridge"), None, 200, 42)
    ic = cm.daily_ic(pred, p.y)
    st = pd.Series(rng.standard_normal(len(ic)), index=ic.index)
    a = ec.regime_ic(pred, p.y, st, 3, 1)
    st2 = st.copy()
    st2.iloc[250:] = rng.standard_normal(len(st2) - 250) * 50 + 100
    from src.alphalab.signal_eval import conditional_ic
    full = conditional_ic(ic, st, 3, 1, 1, 60)
    cut_ic, cut_st = ic.iloc[:250], st.iloc[:250]
    short = conditional_ic(cut_ic, cut_st, 3, 1, 1, 60)
    short2 = conditional_ic(cut_ic, st2.iloc[:250], 3, 1, 1, 60)
    assert short["bins"].equals(short2["bins"])
    assert set(a["bins"].columns) == set(full["bins"].columns)


def test_regime_ic_finds_a_regime_dependent_signal():
    """A world where the model works only when the state is high: the top bin IC exceeds the bottom bin IC with a significant t."""
    rng = np.random.default_rng(9)
    T, N = 900, 25
    idx = _idx(T, N)
    state_d = pd.Series(np.cumsum(rng.standard_normal(T)) * 0.1 + np.sin(np.arange(T) / 40.0) * 2, index=idx.levels[0] if False else pd.bdate_range("2020-01-01", periods=T))
    sig = rng.standard_normal((T, N))
    on = (state_d.rolling(5, min_periods=1).mean().shift(1).bfill() > state_d.expanding().median().shift(1).bfill()).to_numpy()[:, None]
    y = pd.Series((np.where(on, 0.5, 0.0) * sig + rng.standard_normal((T, N))).reshape(-1), index=idx)
    pred = pd.Series(sig.reshape(-1), index=idx)
    res = ec.regime_ic(pred, y, state_d.rolling(5, min_periods=1).mean(), 2, 1, lag=1, min_history=60)
    assert res["top_minus_bottom"]["difference"] > 0.05 and res["top_minus_bottom"]["t"] > 3


# ------------------------------------------------------------------------------------------------------------------ ensemble diversity and disagreement
def test_ambiguity_decomposition_is_exact_to_1e12_for_arbitrary_members_and_weights():
    rng = np.random.default_rng(10)
    n = 5000
    y = pd.Series(rng.standard_normal(n))
    members = {f"m{i}": y + rng.standard_normal(n) * (0.5 + i * 0.3) + rng.standard_normal() for i in range(4)}
    for w in (None, [0.1, 0.2, 0.3, 0.4], [5, 1, 1, 3]):
        d = un.ensemble_diversity(members, y, w)
        assert d["identity_gap"] < 1e-12
        ww = np.full(4, 0.25) if w is None else np.asarray(w, float) / np.sum(w)
        F = np.column_stack([members[k] for k in members])
        fbar = F @ ww
        assert d["ensemble_mse"] == pytest.approx(np.mean((fbar - y.to_numpy()) ** 2), rel=1e-12)
        assert d["ambiguity"] == pytest.approx(np.mean(((F - fbar[:, None]) ** 2) @ ww), rel=1e-12)
        assert d["mean_member_mse"] - d["ambiguity"] == pytest.approx(d["ensemble_mse"], abs=1e-12)


def test_equicorrelated_ensemble_error_matches_the_closed_form_and_diversity_not_count_buys_accuracy():
    rng = np.random.default_rng(11)
    n, M = 200000, 5
    y = pd.Series(rng.standard_normal(n))
    for rho in (0.0, 0.5, 0.9):
        common = rng.standard_normal(n)
        preds = {f"m{i}": y + np.sqrt(rho) * common + np.sqrt(1 - rho) * rng.standard_normal(n) for i in range(M)}
        d = un.ensemble_diversity(preds, y)
        assert d["ensemble_mse"] == pytest.approx(un.equicorrelated_ensemble_mse(1.0, rho, M), rel=0.02)
        assert d["mean_error_correlation"] == pytest.approx(rho, abs=0.01)
    assert un.equicorrelated_ensemble_mse(1.0, 0.9, 1000) > 0.9
    assert un.equicorrelated_ensemble_mse(2.0, 0.0, 4) == pytest.approx(0.5)


def test_disagreement_is_informative_only_when_error_scale_follows_the_spread():
    rng = np.random.default_rng(12)
    T, N = 150, 30
    idx = _idx(T, N)
    n = T * N
    truth = pd.Series(rng.standard_normal(n), index=idx)
    scale = np.exp(rng.standard_normal(n) * 0.7)                       # a row-level uncertainty
    informative = {f"m{i}": truth + scale * rng.standard_normal(n) for i in range(4)}
    flat = {f"m{i}": truth + rng.standard_normal(n) * 1.0 for i in range(4)}
    for k in informative:
        informative[k] = pd.Series(informative[k].to_numpy(), index=idx)
        flat[k] = pd.Series(flat[k].to_numpy(), index=idx)
    y = truth + 0.0 * truth
    d1, d2 = un.disagreement(informative, y), un.disagreement(flat, y)
    assert d1["corr_with_error"] > 0.25 and abs(d2["corr_with_error"]) < 0.08
    assert d1["ic_by_tercile"][0] > d1["ic_by_tercile"][2]            # models agree: the ensemble ranks better there
    with pytest.raises(ValueError):
        un.disagreement({"only": informative["m0"]}, y)


# ------------------------------------------------------------------------------------------------------------------ interval calibration
def _gauss_world(T=800, N=40, shock_from=None, factor=1.0, seed=0):
    rng = np.random.default_rng(seed)
    idx = _idx(T, N)
    sg = np.ones(T)
    if shock_from is not None:
        sg[shock_from:] = factor
    pred = pd.Series(rng.standard_normal(T * N), index=idx)
    y = pd.Series(pred.to_numpy() + (rng.standard_normal((T, N)) * sg[:, None]).reshape(-1), index=idx)
    return pred, y


def test_static_gaussian_and_rolling_conformal_cover_the_claimed_level_in_a_stable_world():
    pred, y = _gauss_world()
    r = un.interval_report(pred, y, 1, 0.9, 126)
    z = stats.norm.ppf(0.95)
    assert r["gaussian"]["coverage"] == pytest.approx(2 * stats.norm.cdf(z * r["sigma_static"] / np.sqrt(np.mean((y - pred) ** 2))) - 1, abs=0.02)
    assert r["gaussian"]["coverage"] == pytest.approx(0.9, abs=0.02) and r["conformal"]["coverage"] == pytest.approx(0.9, abs=0.02)
    assert r["gaussian"]["wilson"][0] < r["gaussian"]["coverage"] < r["gaussian"]["wilson"][1]


def test_after_a_2p5x_volatility_shock_static_coverage_is_the_closed_form_and_conformal_recovers():
    pred, y = _gauss_world(T=900, shock_from=450, factor=2.5, seed=1)
    r = un.interval_report(pred, y, 1, 0.9, 126, n_blocks=5)
    z = stats.norm.ppf(0.95)
    closed = 2 * stats.norm.cdf(z / 2.5) - 1                             # P(|N(0, 2.5^2)| < z)
    assert r["gaussian"]["by_block"][-1] == pytest.approx(closed, abs=0.02)
    assert r["gaussian"]["by_block"][0] > 0.85
    assert r["conformal"]["by_block"][-1] == pytest.approx(0.9, abs=0.03)
    # the conformal interval lags a shock: the block that contains it under-covers (reported honestly, measure it)
    cs = r["coverage_series"]["conformal"]
    just_after = cs.iloc[(450 - 60):(450 - 60) + 20]
    assert just_after.mean() < 0.85


def test_interval_report_only_uses_residuals_whose_labels_had_ended_rewrite_the_future():
    pred, y = _gauss_world(T=400, N=20, seed=2)
    h, i0 = 5, 250
    base = un.interval_report(pred, y, h, 0.9, 100)["coverage_series"]
    dates = pd.DatetimeIndex(sorted(y.index.get_level_values(0).unique()))
    y2 = y.copy()
    mask = (y.index.get_level_values(0) > dates[i0 - h]) & (y.index.get_level_values(0) < dates[i0])   # dates i-h+1 .. i-1: labels not yet ended at date i
    y2[mask] = y2[mask] * 50
    new = un.interval_report(pred, y2, h, 0.9, 100)["coverage_series"]
    assert new["conformal"].loc[dates[i0]] == base["conformal"].loc[dates[i0]]
    assert new["gaussian"].loc[dates[i0]] == base["gaussian"].loc[dates[i0]]
    # with horizon 1 the same rewrite does move the interval of date i0 (the rewritten residuals are now usable): the guard is what protects it
    other = un.interval_report(pred, y2, 1, 0.9, 100)["coverage_series"]
    win = slice(dates[i0], dates[i0 + 3])
    assert not np.array_equal(other["conformal"].loc[win].to_numpy(), base["conformal"].loc[win].to_numpy())
    # everything strictly before the first rewritten date is identical
    early = base.index < dates[i0 - h + 1]
    assert np.array_equal(base["conformal"][early].to_numpy(), new["conformal"][early].to_numpy())


def test_pit_is_uniform_for_a_calibrated_forecaster_and_not_for_overdispersed_outcomes():
    rng = np.random.default_rng(13)
    idx = _idx(200, 30)
    pred = pd.Series(rng.standard_normal(len(idx)), index=idx)
    ok = pred + rng.standard_normal(len(idx))
    bad = pred + 2.5 * rng.standard_normal(len(idx))
    a, b = un.pit_uniformity(pred, ok, 1.0), un.pit_uniformity(pred, bad, 1.0)
    assert a["p_value"] > 0.001 and abs(a["central_50_share"] - 0.5) < 0.03
    assert b["p_value"] < 1e-6 and b["central_50_share"] < 0.3


def test_empirical_bayes_interval_undercoverage_is_hyperparameter_uncertainty_not_a_formula_error():
    """The documented 91.5% coverage of the nominal-95% interval: with the TRUE hyper-parameters the same formula covers 95% (so the posterior sd formula is right); with moment estimates of tau^2 and mu_0
    (15 signals) it falls to about 91%, and using the true standard errors changes nothing (so the cause is the two hyper-parameters, not the HAC se)."""
    from src.alphalab import combine as cb
    rng = np.random.default_rng(11)
    K, T, reps, tau, mu = 15, 250, 160, 0.01, 0.02
    s = 0.1 / np.sqrt(T)
    hit_est = hit_oracle = tot = 0
    for _ in range(reps):
        th = mu + tau * rng.standard_normal(K)
        ic = pd.DataFrame(th + 0.1 * rng.standard_normal((T, K)))
        t = cb.bayes_ic(ic, n_draws=10)["table"]
        hit_est += int(((th >= t.ci95_low) & (th <= t.ci95_high)).sum())
        est = ic.mean().to_numpy()
        B = s ** 2 / (s ** 2 + tau ** 2)
        pm, sd = B * mu + (1 - B) * est, np.sqrt((1 - B) * s ** 2)
        hit_oracle += int(((th >= pm - 1.96 * sd) & (th <= pm + 1.96 * sd)).sum())
        tot += K
    assert hit_oracle / tot == pytest.approx(0.95, abs=0.015)
    assert hit_est / tot < 0.935 and hit_est / tot > 0.88
