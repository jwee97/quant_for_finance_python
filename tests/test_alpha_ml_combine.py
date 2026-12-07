"""S13.0.19-21: alpha combination (optimal IC weights), Bayesian alpha weighting (empirical Bayes, local level), regime-conditioned weighting. Closed forms, simulations with Wilson-style coverage checks,
point-in-time rewrite-the-future tests, positive and negative controls."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.alphalab import combine as cb
from src.alphalab import signal_eval as se
from src.alphalab.world import hmm_filter, simulate_alpha_world
from src.models.regression import cross_sectional_ic

C3 = np.array([[1.0, 0.6, 0.6], [0.6, 1.0, 0.3], [0.6, 0.3, 1.0]])
BETA = np.array([0.30, 0.10, 0.0])


def _gaussian_world(seed=0, T=700, N=150, sigma=1.0):
    rng = np.random.default_rng(seed)
    L = np.linalg.cholesky(C3)
    Z = rng.standard_normal((T, N, 3)) @ L.T
    idx = pd.bdate_range("2015-01-01", periods=T)
    cols = [f"A{i}" for i in range(N)]
    y = Z @ BETA + sigma * rng.standard_normal((T, N))
    sig = {f"s{k}": pd.DataFrame(Z[:, :, k], index=idx, columns=cols) for k in range(3)}
    return sig, pd.DataFrame(y, index=idx, columns=cols)


def test_optimal_weights_are_the_regression_coefficients_and_ic_formula():
    rho = C3 @ BETA / np.sqrt(BETA @ C3 @ BETA + 1.0)
    w = cb.optimal_ic_weights(C3, rho)
    assert np.allclose(w, BETA / np.abs(BETA).sum(), atol=1e-12)               # C^-1 rho is proportional to beta
    pop = np.sqrt(BETA @ C3 @ BETA / (BETA @ C3 @ BETA + 1.0))
    assert cb.combined_ic(C3, rho, w) == pytest.approx(pop, rel=1e-12)
    assert cb.combined_ic(C3, rho, w) == pytest.approx(np.sqrt(rho @ np.linalg.solve(C3, rho)), rel=1e-12)
    rng = np.random.default_rng(0)
    best = max(cb.combined_ic(C3, rho, rng.standard_normal(3)) for _ in range(5000))
    assert best <= cb.combined_ic(C3, rho, w) + 1e-12
    assert cb.combined_ic(C3, rho, rho) < cb.combined_ic(C3, rho, w)           # IC weighting is suboptimal for correlated signals
    assert cb.combined_ic(C3, rho, np.ones(3)) < cb.combined_ic(C3, rho, w)


def test_walk_forward_optimal_beats_ic_and_equal_weighting_and_matches_closed_form():
    sig, fwd = _gaussian_world(1)
    wf = cb.walk_forward_combination(sig, fwd, horizon=1, min_history=250, refit_every=21, ridge=0.0)
    s = wf["summary"]
    pop_opt = np.sqrt(BETA @ C3 @ BETA / (BETA @ C3 @ BETA + 1.0))
    assert abs(s.loc["optimal", "mean_ic"] - pop_opt) < 0.02
    assert s.loc["optimal", "mean_ic"] > s.loc["ic", "mean_ic"] > 0 and s.loc["optimal", "mean_ic"] > s.loc["equal", "mean_ic"]
    last = wf["weights"]["optimal"].dropna().iloc[-1].to_numpy()
    assert np.allclose(last, BETA / np.abs(BETA).sum(), atol=0.12)
    assert s.loc["optimal", "mean_ic"] >= s.loc["s0", "mean_ic"] - 1e-3         # at least as good as the best single signal (it is s0 + extras)
    assert s.loc["s2", "mean_ic"] < s.loc["s0", "mean_ic"]


def test_walk_forward_is_point_in_time_and_uses_horizon_lag():
    sig, fwd = _gaussian_world(2, T=520, N=60)
    a = cb.walk_forward_combination(sig, fwd, horizon=5, min_history=250, refit_every=21)
    cut = 400
    sig2 = {k: v.copy() for k, v in sig.items()}
    fwd2 = fwd.copy()
    for v in sig2.values():
        v.iloc[cut:] = 9.0 * np.random.default_rng(1).standard_normal(v.iloc[cut:].shape)
    fwd2.iloc[cut:] = 7.0 * np.random.default_rng(2).standard_normal(fwd2.iloc[cut:].shape)
    b = cb.walk_forward_combination(sig2, fwd2, horizon=5, min_history=250, refit_every=21)
    for m in a["weights"]:
        pd.testing.assert_frame_equal(a["weights"][m].iloc[:cut], b["weights"][m].iloc[:cut])
    # a weight set at refit date r must not use the IC of dates r-horizon+1 .. r (their windows are not complete at r)
    r = 271
    ic_full = cb.ic_matrix(sig, fwd)
    expect = ic_full.iloc[: r - 5 + 1].mean().to_numpy()
    w_ic = a["weights"]["ic"].iloc[r].to_numpy()
    assert np.allclose(w_ic, expect / np.abs(expect).sum())
    with pytest.raises(ValueError):
        cb.walk_forward_combination({"a": sig["s0"]}, fwd)
    with pytest.raises(ValueError):
        cb.walk_forward_combination(sig, fwd, methods=("magic",), min_history=250)


def test_bayes_ic_closed_forms_and_limits():
    rng = np.random.default_rng(0)
    T, K = 400, 8
    ic = pd.DataFrame(rng.standard_normal((T, K)) * 0.1 + np.linspace(0.0, 0.07, K))
    r = cb.bayes_ic(ic)
    t = r["table"]
    B = t["se"] ** 2 / (t["se"] ** 2 + r["tau2"])
    assert np.allclose(t["shrinkage"], B)
    assert np.allclose(t["posterior_mean"], B * r["mu0"] + (1 - B) * t["estimate"])
    assert np.allclose(t["posterior_sd"], np.sqrt((1 - B) * t["se"] ** 2))
    assert r["tau2"] == pytest.approx(max(0.0, t["estimate"].var(ddof=1) - (t["se"] ** 2).mean()))
    assert (t["posterior_mean"] - r["mu0"]).abs().le((t["estimate"] - r["mu0"]).abs() + 1e-15).all()   # shrinks towards the grand mean
    assert t["p_best"].sum() == pytest.approx(1.0) and t["p_best"].idxmax() == K - 1
    # huge true heterogeneity: nearly no shrinkage; none: full pooling
    wide = pd.DataFrame(rng.standard_normal((T, 5)) * 0.1 + np.array([-3.0, -1.0, 0.0, 1.0, 3.0]))
    assert cb.bayes_ic(wide)["table"]["shrinkage"].max() < 1e-3
    # no true heterogeneity: the method-of-moments tau^2 is zero about half of the time and small otherwise, so the average shrinkage is high
    shr = [cb.bayes_ic(pd.DataFrame(rng.standard_normal((T, 8)) * 0.1 + 0.03))["table"]["shrinkage"].mean() for _ in range(60)]
    assert np.mean(shr) > 0.75
    with pytest.raises(ValueError):
        cb.bayes_ic(ic.iloc[:, :2])


def test_bayes_ic_reduces_error_has_nominal_coverage_and_tames_the_winners_curse():
    rng = np.random.default_rng(3)
    K, T, reps = 15, 250, 300
    se_mse, raw_mse, hits, total, bias_raw, bias_eb = [], [], 0, 0, [], []
    for _ in range(reps):
        theta = 0.02 + 0.01 * rng.standard_normal(K)
        ic = pd.DataFrame(theta + 0.1 * rng.standard_normal((T, K)))
        r = cb.bayes_ic(ic, n_draws=10)["table"]
        raw_mse.append(np.mean((r["estimate"].to_numpy() - theta) ** 2))
        se_mse.append(np.mean((r["posterior_mean"].to_numpy() - theta) ** 2))
        hits += int(((theta >= r["ci95_low"]) & (theta <= r["ci95_high"])).sum())
        total += K
        j = int(r["estimate"].to_numpy().argmax())
        bias_raw.append(r["estimate"].iloc[j] - theta[j])
        bias_eb.append(r["posterior_mean"].iloc[j] - theta[j])
    assert np.mean(se_mse) < 0.9 * np.mean(raw_mse)
    cover = hits / total
    assert 0.90 <= cover <= 0.975, cover                                        # measured about 0.915: ignoring the hyper-parameter uncertainty makes the intervals a little too narrow (documented)
    assert np.mean(bias_raw) > 0.002 and abs(np.mean(bias_eb)) < 0.5 * np.mean(bias_raw)    # the best-looking signal's raw mean overstates its true IC; the posterior mean much less


def test_bayes_weights_and_local_level_limits():
    assert np.allclose(cb.bayes_weights([0.02, 0.04, -0.02]), np.array([0.02, 0.04, -0.02]) / 0.08)
    w = cb.bayes_weights([0.03, 0.02], C3[:2, :2], ridge=0.0)
    assert np.allclose(w, np.linalg.solve(C3[:2, :2], [0.03, 0.02]) / np.abs(np.linalg.solve(C3[:2, :2], [0.03, 0.02])).sum())
    rng = np.random.default_rng(1)
    x = pd.Series(0.05 + 0.1 * rng.standard_normal(300))
    f0 = cb.local_level_filter(x, state_var=0.0)
    assert np.allclose(f0["mean"], x.expanding().mean())
    assert f0["var"].iloc[-1] == pytest.approx(x.var(ddof=1) / 300, rel=1e-3)
    ffast = cb.local_level_filter(x, obs_var=1e-8, state_var=1.0)
    assert np.allclose(ffast["mean"].iloc[5:], x.iloc[5:], atol=1e-3)
    # drifting truth: the filter with state noise beats the running mean
    theta = np.cumsum(0.01 * rng.standard_normal(600)) + 0.05
    y = pd.Series(theta + 0.1 * rng.standard_normal(600))
    err_run = np.mean((cb.local_level_filter(y, state_var=0.0)["mean"].to_numpy()[100:] - theta[100:]) ** 2)
    err_ll = np.mean((cb.local_level_filter(y, obs_var=0.01, state_var=1e-4)["mean"].to_numpy()[100:] - theta[100:]) ** 2)
    assert err_ll < 0.6 * err_run


def _regime_setup(seed, T=1000, N=40, flip=True):
    b = (0.08, -0.08) if flip else (0.04, 0.04)
    w = simulate_alpha_world(n_assets=N, n_days=T, betas=(b[0], 0.0, 0.0), phi=(0.5, 0.5, 0.5), regime_betas={0: b}, regime_stay=(0.97, 0.97), regime_obs_noise=0.6, seed=seed)
    ll = np.column_stack([-(w["obs"].to_numpy() - s) ** 2 / (2 * 0.6 ** 2) for s in (0, 1)])
    probs = pd.DataFrame(hmm_filter(ll, (0.97, 0.97)), index=w["obs"].index, columns=["r0", "r1"])
    return w, probs


def test_regime_weights_beat_unconditional_when_the_signal_flips_sign_with_the_regime():
    w, probs = _regime_setup(0)
    ic = cb.ic_matrix(w["signals"], w["forward"], "pearson")
    rw = cb.regime_weights(ic, probs, horizon=1, min_history=250)
    comb_reg = cb.apply_weights(w["signals"], rw["weights"])
    comb_base = cb.apply_weights(w["signals"], rw["base"])
    ic_reg = cross_sectional_ic(comb_reg, w["forward"], "pearson", 8).dropna()
    ic_base = cross_sectional_ic(comb_base, w["forward"], "pearson", 8).dropna()
    both = pd.concat([ic_reg, ic_base], axis=1).dropna()
    diff = both.iloc[:, 0] - both.iloc[:, 1]
    h = se.hac_mean(diff.to_numpy(), 0)
    assert ic_reg.mean() > 0.03 and h["t"] > 4 and ic_reg.mean() > ic_base.mean() + 0.02
    th = rw["theta_last"]
    assert th.loc["r0", "signal_0"] > 0.02 > -0.02 > th.loc["r1", "signal_0"]      # the regime-specific IC has the planted sign in each regime


def test_regime_weights_negative_control_random_probabilities_do_not_help():
    fp, reps = 0, 30
    for k in range(reps):
        w, _ = _regime_setup(100 + k, T=700, N=30, flip=False)
        rng = np.random.default_rng(k)
        p = rng.random(len(w["obs"]))
        probs = pd.DataFrame({"r0": p, "r1": 1 - p}, index=w["obs"].index)
        ic = cb.ic_matrix(w["signals"], w["forward"], "pearson")
        rw = cb.regime_weights(ic, probs, min_history=250)
        d = (cross_sectional_ic(cb.apply_weights(w["signals"], rw["weights"]), w["forward"], "pearson", 8) - cross_sectional_ic(cb.apply_weights(w["signals"], rw["base"]), w["forward"], "pearson", 8)).dropna()
        fp += se.hac_mean(d.to_numpy(), 0)["t"] > 1.96
    assert fp / reps < 0.2, fp / reps


def test_regime_weights_are_point_in_time():
    w, probs = _regime_setup(1, T=600, N=30)
    ic = cb.ic_matrix(w["signals"], w["forward"], "pearson")
    a = cb.regime_weights(ic, probs, horizon=3, min_history=250)
    ic2, p2 = ic.copy(), probs.copy()
    ic2.iloc[400:] = 5.0
    p2.iloc[400:] = 0.5
    b = cb.regime_weights(ic2, p2, horizon=3, min_history=250)
    pd.testing.assert_frame_equal(a["weights"].iloc[:400], b["weights"].iloc[:400])
    # probabilities are filtered: the filter's value at t is unchanged by observations after t
    obs = w["obs"]
    ll = np.column_stack([-(obs.to_numpy() - s) ** 2 / (2 * 0.6 ** 2) for s in (0, 1)])
    f1 = hmm_filter(ll, (0.97, 0.97))
    ll2 = ll.copy()
    ll2[300:] = ll2[300:][::-1]
    f2 = hmm_filter(ll2, (0.97, 0.97))
    assert np.allclose(f1[:300], f2[:300])
    # a regime without enough past mass falls back to the unconditional mean
    lab = cb.pit_state_labels(w["obs"], 2, 60)
    assert lab.iloc[:60].isna().all().all() and set(lab.dropna().to_numpy().ravel()) <= {0.0, 1.0}
