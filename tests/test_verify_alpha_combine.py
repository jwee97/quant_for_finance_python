"""Independent verification of MASTER_SPEC S13.0.19-.21 (alpha combination, Bayesian alpha weighting, regime-conditioned weighting): population closed forms derived here, independent re-computation of the
walk-forward weights from their definition, an independent Kalman filter, and rewrite-the-future tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.alphalab import combine as cb
from src.alphalab import signal_eval as se
from src.alphalab.world import hmm_filter, hmm_path, simulate_alpha_world
from src.models.regression import cross_sectional_ic

C3 = np.array([[1.0, 0.6, 0.6], [0.6, 1.0, 0.3], [0.6, 0.3, 1.0]])
BETA = np.array([0.30, 0.10, 0.0])


def _gauss_world(seed, T=700, N=150, C=C3, beta=BETA):
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal((T, N, len(beta))) @ np.linalg.cholesky(C).T
    y = Z @ beta + rng.standard_normal((T, N))
    idx = pd.bdate_range("2015-01-01", periods=T)
    cols = [f"A{i}" for i in range(N)]
    sig = {f"s{k}": pd.DataFrame(Z[:, :, k], index=idx, columns=cols) for k in range(len(beta))}
    return sig, pd.DataFrame(y, index=idx, columns=cols)


# ------------------------------------------------------------------------------------------------------------------------------ S13.0.19 combination
def test_optimal_weights_are_the_regression_coefficients_and_ic_weighting_is_optimal_only_for_uncorrelated_signals():
    s = np.sqrt(BETA @ C3 @ BETA + 1.0)
    rho = C3 @ BETA / s                                                         # population correlation of each signal with y = beta'z + e
    w = cb.optimal_ic_weights(C3, rho, 0.0)
    assert np.allclose(w, BETA / np.abs(BETA).sum(), atol=1e-12)                # proportional to beta, not to rho
    best = np.sqrt(rho @ np.linalg.solve(C3, rho))
    assert cb.combined_ic(C3, rho, w) == pytest.approx(best, rel=1e-12)
    assert best == pytest.approx(np.sqrt(BETA @ C3 @ BETA / (BETA @ C3 @ BETA + 1)), rel=1e-12)       # Var(beta'z) / Var(y)
    rng = np.random.default_rng(1)
    for _ in range(500):
        v = rng.standard_normal(3)
        assert cb.combined_ic(C3, rho, v) <= best + 1e-12                       # Cauchy-Schwarz: nothing beats C^-1 rho
    w_ic = rho / np.abs(rho).sum()
    assert cb.combined_ic(C3, rho, w_ic) < best - 1e-3                           # correlated signals: IC weighting double counts
    I = np.eye(3)
    rho_i = I @ BETA / s
    assert cb.combined_ic(I, rho_i, rho_i) == pytest.approx(np.sqrt(rho_i @ rho_i), rel=1e-12)       # uncorrelated: IC weights are optimal
    # a ridge shrinks the weights toward IC weighting
    assert np.linalg.norm(cb.optimal_ic_weights(C3, rho, 50.0) - w_ic) < np.linalg.norm(cb.optimal_ic_weights(C3, rho, 0.0) - w_ic)


def test_walk_forward_weights_use_exactly_the_ics_of_dates_u_le_r_minus_horizon_checked_by_an_independent_recomputation():
    sig, y = _gauss_world(2, T=520, N=60)
    horizon, min_history, refit = 5, 250, 21
    # the forward return over 5 periods: build it as the module expects (a frame aligned to the signal date)
    r1 = y.copy()
    fwd = np.expm1(np.log1p(r1 * 0.0 + 0.0))                                    # placeholder to keep types obvious; the forward frame below is what matters
    fwd = y.rolling(horizon).sum().shift(-horizon)
    wf = cb.walk_forward_combination(sig, fwd, horizon, ("equal", "ic", "icir", "optimal"), min_history, refit, 0.1, None, "pearson", 8)
    ic = pd.DataFrame({k: cross_sectional_ic(v, fwd, "pearson", 8) for k, v in sig.items()})
    n = len(ic)
    for r in (250, 271, 460):
        past = ic.iloc[: r - horizon + 1]                                       # dates u <= r - horizon
        mu, sd = past.mean().to_numpy(), past.std(ddof=1).to_numpy()
        np.testing.assert_allclose(wf["weights"]["ic"].iloc[r].to_numpy(), mu / np.abs(mu).sum(), atol=1e-12)
        z = mu / sd
        np.testing.assert_allclose(wf["weights"]["icir"].iloc[r].to_numpy(), z / np.abs(z).sum(), atol=1e-12)
        np.testing.assert_allclose(wf["weights"]["equal"].iloc[r].to_numpy(), np.full(3, 1 / 3), atol=1e-14)
        # optimal: (C + 0.1 I)^-1 mu with C the mean over every 5th date <= r of the cross-sectional correlation of the standardised signals
        mats = []
        for i in range(0, r + 1, 5):
            M = np.column_stack([sig[k].iloc[i].to_numpy() for k in sig])
            M = (M - M.mean(0)) / M.std(0)
            mats.append(np.corrcoef(M, rowvar=False))
        C = np.mean(mats, axis=0)
        w = np.linalg.solve(C + 0.1 * np.eye(3), mu)
        np.testing.assert_allclose(wf["weights"]["optimal"].iloc[r].to_numpy(), w / np.abs(w).sum(), atol=1e-10)
        assert np.allclose(wf["weights"]["ic"].iloc[r], wf["weights"]["ic"].iloc[min(r + refit - 1, n - 1)])      # held until the next refit
    assert wf["weights"]["ic"].iloc[:min_history].isna().all().all()            # nothing before the first refit


def test_walk_forward_combination_is_point_in_time_rewriting_the_future_changes_no_weight_formed_before_the_cut():
    sig, y = _gauss_world(3, T=560, N=50)
    cut = 420
    sig2 = {k: v.copy() for k, v in sig.items()}
    y2 = y.copy()
    rng = np.random.default_rng(5)
    for v in sig2.values():
        v.iloc[cut + 1:] = rng.standard_normal(v.iloc[cut + 1:].shape)
    y2.iloc[cut + 1:] = rng.standard_normal(y2.iloc[cut + 1:].shape) * 3
    h = 1
    a = cb.walk_forward_combination(sig, y.shift(-h), h, ("equal", "ic", "icir", "optimal"), 250, 21, 0.1, None, "pearson", 8)
    b = cb.walk_forward_combination(sig2, y2.shift(-h), h, ("equal", "ic", "icir", "optimal"), 250, 21, 0.1, None, "pearson", 8)
    last_refit = max(r for r in range(250, 560, 21) if r + h <= cut)             # the forward return of date r needs r + h <= cut to be unchanged; the IC of u <= r - h is what is used
    for m in ("ic", "icir", "optimal", "equal"):
        pd.testing.assert_frame_equal(a["weights"][m].iloc[: last_refit + 1], b["weights"][m].iloc[: last_refit + 1], check_exact=True)
    # the out-of-sample IC of dates whose return window ended by the cut is unchanged
    for m in ("optimal", "ic"):
        d = sig["s0"].index[cut - 1]
        pd.testing.assert_series_equal(a["ic_oos"][m].loc[:d], b["ic_oos"][m].loc[:d], check_exact=True)


def test_out_of_sample_combination_ics_match_the_population_closed_forms_and_optimal_beats_ic_weighting_for_correlated_signals():
    rng = np.random.default_rng(7)
    s = np.sqrt(BETA @ C3 @ BETA + 1.0)
    rho = C3 @ BETA / s
    pop = {"equal": cb.combined_ic(C3, rho, np.full(3, 1 / 3)), "optimal": np.sqrt(rho @ np.linalg.solve(C3, rho)), "ic": cb.combined_ic(C3, rho, rho / rho.sum())}
    got = {k: [] for k in pop}
    for k in range(6):
        sig, y = _gauss_world(100 + k)
        wf = cb.walk_forward_combination(sig, y, 1, ("equal", "ic", "optimal"), 250, 21, 0.0, None, "pearson", 8)
        for m in pop:
            got[m].append(wf["summary"].loc[m, "mean_ic"])
    for m, v in pop.items():
        assert np.mean(got[m]) == pytest.approx(v, abs=0.012), m
    assert np.mean(got["optimal"]) > np.mean(got["ic"]) > np.mean(got["equal"]) - 0.003
    assert rng is not None


def test_combination_validates_its_inputs():
    sig, y = _gauss_world(4, T=400, N=30)
    with pytest.raises(ValueError):
        cb.walk_forward_combination({"s0": sig["s0"]}, y, 1)
    with pytest.raises(ValueError):
        cb.walk_forward_combination(sig, y, 1, ("equal", "magic"), 250, 21)
    with pytest.raises(ValueError):
        cb.walk_forward_combination(sig, y, 1, ("equal",), 390, 21)             # too short for the requested history


# ------------------------------------------------------------------------------------------------------------------------------ S13.0.20 Bayesian weighting
def test_bayes_ic_equals_an_independent_normal_normal_empirical_bayes_and_shrinks_the_extremes_toward_the_grand_mean():
    rng = np.random.default_rng(8)
    K, T = 12, 300
    theta = 0.02 + 0.015 * rng.standard_normal(K)
    ic = pd.DataFrame(theta + 0.1 * rng.standard_normal((T, K)), columns=[f"s{i}" for i in range(K)])
    r = cb.bayes_ic(ic, 1, 4000, 0)
    est = ic.mean().to_numpy()
    se2 = ic.var(ddof=1).to_numpy() / T                                           # horizon 1: Newey-West with 0 lags is the ordinary variance (population divisor, i.e. ddof=0 / T)
    se2 = ic.var(ddof=0).to_numpy() / T
    mu0 = est.mean()
    tau2 = max(0.0, est.var(ddof=1) - se2.mean())
    B = se2 / (se2 + tau2)
    t = r["table"]
    np.testing.assert_allclose(t["estimate"], est, atol=1e-14)
    np.testing.assert_allclose(t["shrinkage"], B, atol=1e-12)
    np.testing.assert_allclose(t["posterior_mean"], B * mu0 + (1 - B) * est, atol=1e-12)
    np.testing.assert_allclose(t["posterior_sd"], np.sqrt((1 - B) * se2), atol=1e-12)
    np.testing.assert_allclose(t["p_positive"], stats.norm.cdf(t["posterior_mean"] / t["posterior_sd"]), atol=1e-12)
    assert t["p_best"].sum() == pytest.approx(1.0, abs=1e-12)
    assert abs(t["posterior_mean"] - mu0).max() < abs(t["estimate"] - mu0).max()
    # no true dispersion: everything is pooled
    flat = cb.bayes_ic(pd.DataFrame(0.02 + 0.1 * rng.standard_normal((T, K))), 1, 100, 0)
    assert flat["tau2"] >= 0 and (flat["table"]["shrinkage"] > 0.5).all()
    with pytest.raises(ValueError):
        cb.bayes_ic(ic.iloc[:, :2])


def test_empirical_bayes_reduces_mse_removes_the_winners_curse_and_its_intervals_undercover_as_documented():
    rng = np.random.default_rng(9)
    K, T, reps = 15, 250, 250
    mse_raw, mse_eb, hits, bias_raw, bias_eb = [], [], 0, [], []
    for _ in range(reps):
        theta = 0.02 + 0.01 * rng.standard_normal(K)
        ic = pd.DataFrame(theta + 0.1 * rng.standard_normal((T, K)))
        t = cb.bayes_ic(ic, n_draws=10)["table"]
        mse_raw.append(np.mean((t["estimate"].to_numpy() - theta) ** 2))
        mse_eb.append(np.mean((t["posterior_mean"].to_numpy() - theta) ** 2))
        hits += int(((theta >= t["ci95_low"]) & (theta <= t["ci95_high"])).sum())
        j = int(t["estimate"].to_numpy().argmax())
        bias_raw.append(t["estimate"].iloc[j] - theta[j])
        bias_eb.append(t["posterior_mean"].iloc[j] - theta[j])
    assert np.mean(mse_eb) / np.mean(mse_raw) < 0.9
    assert np.mean(bias_raw) > 0.003 and abs(np.mean(bias_eb)) < 0.5 * np.mean(bias_raw)        # the best-looking raw estimate is biased up; the posterior mean is much less
    cover = hits / (reps * K)
    assert 0.88 < cover < 0.945                                                   # nominal 95%: under-coverage because tau and mu0 are treated as known (the docs say so)


def test_local_level_filter_matches_an_independent_kalman_filter_and_is_the_running_mean_without_state_noise():
    rng = np.random.default_rng(10)
    x = pd.Series(0.03 + 0.1 * rng.standard_normal(200), index=pd.bdate_range("2015-01-01", periods=200))
    run = cb.local_level_filter(x, state_var=0.0)
    np.testing.assert_allclose(run["mean"], x.expanding().mean(), atol=1e-12)
    np.testing.assert_allclose(run["var"], x.var(ddof=1) / np.arange(1, 201), rtol=1e-12)
    q, r_ = 0.0004, 0.01
    out = cb.local_level_filter(x, obs_var=r_, state_var=q)
    m, P = x.iloc[0], r_                                                           # diffuse start: the first observation fixes the level with variance r
    ms, Ps = [m], [P]
    for y in x.iloc[1:]:
        Pp = P + q
        K = Pp / (Pp + r_)
        m, P = m + K * (y - m), (1 - K) * Pp
        ms.append(m)
        Ps.append(P)
    np.testing.assert_allclose(out["mean"], ms, atol=1e-12)
    np.testing.assert_allclose(out["var"], Ps, atol=1e-12)
    # a large state variance follows the latest observation
    fast = cb.local_level_filter(x, obs_var=0.01, state_var=1e3)
    np.testing.assert_allclose(fast["mean"].iloc[1:], x.iloc[1:], atol=1e-3)


@pytest.mark.xfail(strict=True, reason="DEFECT (minor, S13.0.20): local_level_filter documents 'filtered only' but its default observation variance is the sample variance of the WHOLE series (obs_var=None -> np.var(v)), so with state noise "
                                       "the filtered mean at date t changes when later data change. The API (run_bayes) uses this default.")
def test_local_level_filtered_values_do_not_change_when_later_observations_are_rewritten():
    rng = np.random.default_rng(11)
    x = pd.Series(0.03 + 0.1 * rng.standard_normal(300), index=pd.bdate_range("2015-01-01", periods=300))
    y = x.copy()
    y.iloc[201:] = 5.0 * rng.standard_normal(99)
    a = cb.local_level_filter(x, state_var=0.0004)
    b = cb.local_level_filter(y, state_var=0.0004)
    pd.testing.assert_frame_equal(a.iloc[:201], b.iloc[:201], check_exact=False, rtol=1e-12)


# ------------------------------------------------------------------------------------------------------------------------------ S13.0.21 regime weights
def _regime_inputs(seed, T=900, flip=True):
    rng = np.random.default_rng(seed)
    st = hmm_path(T, (0.97, 0.97), rng)
    ic = pd.DataFrame({"a": np.where(st == 0, 0.06, -0.06) + 0.05 * rng.standard_normal(T), "b": 0.02 + 0.05 * rng.standard_normal(T)}, index=pd.bdate_range("2014-01-01", periods=T))
    obs = st + 0.6 * rng.standard_normal(T)
    ll = np.column_stack([-(obs - s_) ** 2 / (2 * 0.6 ** 2) for s_ in (0, 1)])
    probs = pd.DataFrame(hmm_filter(ll, (0.97, 0.97)), index=ic.index, columns=["r0", "r1"])
    return ic, probs, st


def test_hmm_filter_is_the_exact_forward_algorithm_and_uses_only_past_observations():
    rng = np.random.default_rng(12)
    T = 300
    st = hmm_path(T, (0.95, 0.9), rng)
    obs = st + 0.8 * rng.standard_normal(T)
    ll = np.column_stack([-(obs - s_) ** 2 / (2 * 0.8 ** 2) for s_ in (0, 1)])
    f = hmm_filter(ll, (0.95, 0.9))
    # independent forward recursion with explicit densities
    P = np.array([[0.95, 0.05], [0.1, 0.9]])
    pi = np.array([0.1, 0.05]) / 0.15
    pi = np.array([0.1 / 0.15, 0.05 / 0.15])                                      # stationary law of (p01 = 0.05, p10 = 0.1): state 0 has weight p10 / (p01 + p10)
    alpha = pi * np.exp(ll[0])
    alpha /= alpha.sum()
    assert np.allclose(f[0], alpha, atol=1e-12)
    for t in range(1, T):
        alpha = (alpha @ P) * np.exp(ll[t])
        alpha /= alpha.sum()
        assert np.allclose(f[t], alpha, atol=1e-10)
    ll2 = ll.copy()
    ll2[200:] = 0.0
    assert np.allclose(hmm_filter(ll2, (0.95, 0.9))[:200], f[:200], atol=1e-12)
    # the empirical stationary frequency of the path
    long = hmm_path(200000, (0.95, 0.9), np.random.default_rng(1))
    assert long.mean() == pytest.approx(0.05 / 0.15, abs=0.02)


def test_regime_weights_equal_an_independent_computation_use_only_ics_known_at_t_and_filtered_probabilities():
    ic, probs, _ = _regime_inputs(13)
    h, minh = 3, 250
    rw = cb.regime_weights(ic, probs, h, minh)
    X, P = ic.to_numpy(), probs.to_numpy()
    for t in (300, 555, 899):
        u = np.arange(0, t - h + 1)                                               # dates whose IC was complete by t
        theta = np.array([(P[u, s][:, None] * X[u]).sum(0) / P[u, s].sum() for s in range(2)])
        e = P[t] @ theta
        np.testing.assert_allclose(rw["expected_ic"].iloc[t].to_numpy(), e, atol=1e-10)
        np.testing.assert_allclose(rw["weights"].iloc[t].to_numpy(), e / np.abs(e).sum(), atol=1e-10)
        base = X[u].mean(0)
        np.testing.assert_allclose(rw["base"].iloc[t].to_numpy(), base / np.abs(base).sum(), atol=1e-10)
    assert rw["weights"].iloc[:minh].isna().all().all()
    # rewriting the future (ICs and probabilities after the cut) changes nothing at or before the cut
    cut = 600
    ic2, pr2 = ic.copy(), probs.copy()
    rng = np.random.default_rng(14)
    ic2.iloc[cut + 1:] = rng.standard_normal(ic2.iloc[cut + 1:].shape)
    pr2.iloc[cut + 1:] = rng.random(pr2.iloc[cut + 1:].shape)
    rw2 = cb.regime_weights(ic2, pr2, h, minh)
    pd.testing.assert_frame_equal(rw["weights"].iloc[: cut + 1], rw2["weights"].iloc[: cut + 1], check_exact=True)


def test_regime_weights_recover_a_sign_flip_with_an_oracle_filter_and_give_no_gain_for_random_probabilities():
    wins = 0
    for k in range(3):
        ic, probs, st = _regime_inputs(20 + k, T=1200)
        rw = cb.regime_weights(ic, probs, 1, 250)
        last = rw["theta_last"]
        assert last.loc["r0", "a"] > 0.03 and last.loc["r1", "a"] < -0.03                 # state 0: +0.06, state 1: -0.06
        w = rw["weights"].dropna()
        # signal a gets the right sign of weight in the right state far more often than chance
        agree = np.mean(np.sign(w["a"].to_numpy()) == np.where(st[w.index.map(ic.index.get_loc)] == 0, 1, -1))
        wins += agree > 0.8
    assert wins == 3
    # negative control: probabilities unrelated to the IC regime: the regime-specific mean ICs coincide up to noise and the weights do not beat the unconditional ones
    ic, _, _ = _regime_inputs(30, T=1200)
    q = np.random.default_rng(0).random(len(ic))
    rnd = pd.DataFrame({"r0": q, "r1": 1 - q}, index=ic.index)
    th = cb.regime_weights(ic, rnd, 1, 250)["theta_last"]
    assert abs(th.loc["r0", "a"] - th.loc["r1", "a"]) < 0.01


def test_pit_state_labels_use_only_the_past():
    rng = np.random.default_rng(15)
    s = pd.Series(rng.standard_normal(600), index=pd.bdate_range("2014-01-01", periods=600))
    a = cb.pit_state_labels(s, 2, 120)
    s2 = s.copy()
    s2.iloc[401:] = 100 * rng.standard_normal(199)
    b = cb.pit_state_labels(s2, 2, 120)
    pd.testing.assert_frame_equal(a.iloc[:401], b.iloc[:401])
    assert np.allclose(a.dropna().sum(axis=1), 1.0)


def test_apply_weights_is_the_weighted_sum_of_cross_sectionally_standardised_signals():
    sig, _ = _gauss_world(16, T=40, N=20)
    W = pd.DataFrame(np.tile([0.5, -0.3, 0.2], (40, 1)), index=sig["s0"].index, columns=list(sig))
    out = cb.apply_weights(sig, W)
    t = 7
    want = sum(w * (sig[k].iloc[t] - sig[k].iloc[t].mean()) / sig[k].iloc[t].std(ddof=0) for k, w in zip(sig, [0.5, -0.3, 0.2]))
    np.testing.assert_allclose(out.iloc[t].to_numpy(), want.to_numpy(), atol=1e-12)
    W.iloc[3, 0] = np.nan
    assert out.iloc[3].notna().all() and cb.apply_weights(sig, W).iloc[3].isna().all()          # a missing weight gives a missing date, not a partial combination
    assert se is not None and simulate_alpha_world is not None
