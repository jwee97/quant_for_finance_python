"""Wave 4v: INDEPENDENT verification of P29.2.02 state-space / Kalman part (after Wave 4g marginalised interior gaps).

Oracles: (a) a hand-coded numpy Kalman filter + Rauch-Tung-Striebel smoother written here (scalar local level, and a matrix version for regression); (b) statsmodels
UnobservedComponents / MLEModel at the SAME parameters. The production code under test is src/econometrics/statespace.py. Synthetic data only; nothing here is empirical.
"""
import numpy as np
import pandas as pd
import pytest
from statsmodels.tsa.statespace.mlemodel import MLEModel
from statsmodels.tsa.statespace.structural import UnobservedComponents

import src.econometrics.statespace as S


def UC(y, spec):
    """statsmodels UnobservedComponents with the SAME approximate-diffuse prior variance (1e7) as the production code, so any difference is not a prior-constant artefact."""
    m = UnobservedComponents(y, spec)
    m.initialize_approximate_diffuse(1e7)
    return m


def IDX(n):
    return pd.date_range("2018-01-01", periods=n, freq="D")


# ------------------------------------------------------------------------------------------------------------------ hand-coded oracles
def np_local_level(y, s2e, s2h, P0=1e7, burn=1):
    """Textbook scalar local-level Kalman filter + RTS smoother; NaN skips the update. Returns loglik (first `burn` steps excluded), predicted a, predicted P, filtered a, smoothed a."""
    n = len(y)
    ap, Pp, af, Pf = np.empty(n), np.empty(n), np.empty(n), np.empty(n)
    a, P, ll = 0.0, P0, 0.0
    for t in range(n):
        ap[t], Pp[t] = a, P
        if np.isfinite(y[t]):
            F = P + s2e
            v = y[t] - a
            K = P / F
            a, P = a + K * v, P - K * P
            if t >= burn:
                ll += -0.5 * (np.log(2 * np.pi) + np.log(F) + v * v / F)
        af[t], Pf[t] = a, P
        P = P + s2h                                                                     # next prediction (a unchanged: random walk)
    sm = af.copy()
    for t in range(n - 2, -1, -1):                                                       # RTS: J = Pf_t / Pp_{t+1}
        J = Pf[t] / Pp[t + 1]
        sm[t] = af[t] + J * (sm[t + 1] - ap[t + 1])
    return ll, ap, Pp, af, sm


def np_regression(y, X, s2e, q, P0, burn):
    """Random-walk-coefficient regression y_t = x_t' b_t + e_t with Q = q^2 s2e I, NaN in y skips the update. Returns loglik, filtered b, predicted b."""
    n, k = X.shape
    a, P = np.zeros(k), P0.copy()
    Q = np.eye(k) * s2e * q * q
    ll, fb, pb = 0.0, np.empty((n, k)), np.empty((n, k))
    for t in range(n):
        pb[t] = a
        if np.isfinite(y[t]):
            z = X[t]
            F = z @ P @ z + s2e
            v = y[t] - z @ a
            K = P @ z / F
            a = a + K * v
            P = P - np.outer(K, z @ P)
            if t >= burn:
                ll += -0.5 * (np.log(2 * np.pi) + np.log(F) + v * v / F)
        fb[t] = a
        P = P + Q
    return ll, fb, pb


def make_series(n=250, seed=5, gaps=(), frac=None, head=0, tail=0, lvl=0.3, noise=1.0):
    rng = np.random.default_rng(seed)
    x = np.cumsum(rng.normal(0, lvl, n)) + rng.normal(0, noise, n)
    if frac is not None:
        gaps = rng.choice(np.arange(1, n - 1), int(frac * n), replace=False)
    x[list(gaps)] = np.nan
    if head:
        x[:head] = np.nan
    if tail:
        x[-tail:] = np.nan
    return pd.Series(x, index=IDX(n))


SCENARIOS = {
    "interior_runs": dict(gaps=(20, 21, 22, 90, 150, 151)),
    "head_tail_interior": dict(gaps=(30, 31, 120), head=5, tail=3),
    "long_run": dict(gaps=tuple(range(60, 85))),
    "half_missing": dict(frac=0.5),
    "gap_at_step_1": dict(gaps=(1,)),
    "gap_at_step_2": dict(gaps=(1, 2, 3)),
}


# ------------------------------------------------------------------------------------------------------------------ local level
@pytest.mark.parametrize("name", list(SCENARIOS))
def test_local_level_with_gaps_equals_hand_oracle_and_statsmodels_at_fitted_params(name):
    s = make_series(**SCENARIOS[name])
    r = S.local_level(s)
    first, last = s.first_valid_index(), s.last_valid_index()
    core = s.loc[first:last]
    assert r.filtered.index.equals(core.index) and r.smoothed.index.equals(core.index)             # only the edges are trimmed, interior gaps stay on the axis
    y = core.to_numpy()
    s2e, s2h = r.params["sigma2_eps"], r.params["sigma2_eta"]
    ll, ap, Pp, af, sm = np_local_level(y, s2e, s2h, burn=1)
    assert abs(r.loglik - ll) < 1e-6                                                    # marginal likelihood equals the hand-coded one (burn = 1 time step)
    assert np.allclose(r.filtered["level"], af, atol=1e-6)
    assert np.allclose(r.smoothed["level"], sm, atol=1e-5)
    uc = UC(y, "llevel")
    assert abs(r.loglik - uc.loglike([s2e, s2h])) < 1e-4
    res = uc.smooth([s2e, s2h])
    assert np.allclose(r.smoothed["level"], res.smoothed_state[0], atol=1e-4)
    # one-step-ahead forecasts (predicted state = forecast of y_t from data < t), including on the gap dates
    f = r.model.filter(y, 1)
    assert np.allclose(f.predicted_state[:, 0], ap, atol=1e-6)
    assert np.allclose(f.predicted_state[:, 0][1:], res.forecasts[0][1:], atol=1e-4)
    # multi-step forecast mean from the last observation equals the statsmodels forecast
    assert np.allclose(r.forecast(5), res.forecast(5), atol=1e-4)
    assert np.isfinite(r.loglik)


# RETIRED (Wave 4h): this test compares the LLT likelihood with statsmodels at an ABSOLUTE prior variance of 1e7. The owner-mandated unit-invariance fix replaces the absolute prior by
# 1e7 * (sd^2 + mean^2) of the data, and with an unresolved diffuse state beyond the burn-in the likelihood depends on the prior by construction, so the old absolute constant is no longer the
# production premise. Replacement with the same scenarios, tolerances and oracle (statsmodels with the production prior supplied via initialize_known): tests/test_ts_wave4h_statespace_units.py.
@pytest.mark.skip(reason="RETIRED Wave 4h: premise (absolute 1e7 prior) superseded by the unit-invariant prior; replaced in tests/test_ts_wave4h_statespace_units.py")
@pytest.mark.parametrize("name", ["interior_runs", "half_missing", "gap_at_step_2", "long_run"])
def test_local_linear_trend_with_gaps_equals_statsmodels_and_the_likelihood_burn_is_two_time_steps(name):
    s = make_series(**SCENARIOS[name])
    r = S.local_linear_trend(s)
    y = s.loc[s.first_valid_index():s.last_valid_index()].to_numpy()
    p = [r.params["sigma2_eps"], r.params["sigma2_level"], r.params["sigma2_slope"]]
    uc = UC(y, "lltrend")
    assert uc.ssm.loglikelihood_burn == 2                                                # statsmodels' own convention: the burn is TIME steps (k_states), not observations
    assert abs(r.loglik - uc.loglike(p)) < 1e-3
    res = uc.smooth(p)
    assert np.allclose(r.smoothed["level"], res.smoothed_state[0], atol=1e-3)
    assert np.allclose(r.smoothed["slope"], res.smoothed_state[1], atol=1e-3)
    assert np.allclose(r.filtered["level"], res.filtered_state[0], atol=1e-3)
    assert np.allclose(r.forecast(4), res.forecast(4), atol=1e-3)


# RETIRED (Wave 4h): this test compares the LLT likelihood with statsmodels at an ABSOLUTE prior variance of 1e7. The owner-mandated unit-invariance fix replaces the absolute prior by
# 1e7 * (sd^2 + mean^2) of the data, and with an unresolved diffuse state beyond the burn-in the likelihood depends on the prior by construction, so the old absolute constant is no longer the
# production premise. Replacement with the same scenarios, tolerances and oracle (statsmodels with the production prior supplied via initialize_known): tests/test_ts_wave4h_statespace_units.py.
@pytest.mark.skip(reason="RETIRED Wave 4h: premise (absolute 1e7 prior) superseded by the unit-invariant prior; replaced in tests/test_ts_wave4h_statespace_units.py")
def test_burn_in_counts_time_steps_so_a_missing_value_inside_the_burn_shortens_the_likelihood():
    """Convention check against statsmodels: with y_1 missing and burn=2, the informative likelihood excludes steps 0,1 (one observation lost)."""
    s = make_series(gaps=(1,))
    y = s.to_numpy()
    r = S.local_linear_trend(s)
    p = [r.params["sigma2_eps"], r.params["sigma2_level"], r.params["sigma2_slope"]]
    uc2 = UC(y, "lltrend")
    f = r.model.filter(y, 2)
    assert f.n_obs_used == len(y) - 2 - 0                                                # step 1 skipped by marginalisation but inside the burn anyway
    assert abs(f.loglik - uc2.loglike(p)) < 1e-3
    f0 = r.model.filter(y, 0)
    assert f0.loglik != pytest.approx(f.loglik, abs=1e-3)                                # the burn convention is not cosmetic


def test_fit_is_a_maximum_not_worse_than_statsmodels_optimum_and_gap_free_series_unchanged_by_the_gap_code():
    s = make_series(gaps=(20, 21, 90, 150))
    r = S.local_level(s)
    uc = UC(s.to_numpy(), "llevel")
    fit = uc.fit(disp=False, method="lbfgs")
    assert r.loglik >= fit.llf - 1e-3                                                    # production optimum is at least as high as the oracle optimum
    assert abs(r.loglik - fit.llf) < 5e-2
    dense = make_series(gaps=())
    rd = S.local_level(dense)
    llD, *_ = np_local_level(dense.to_numpy(), rd.params["sigma2_eps"], rd.params["sigma2_eta"])
    assert abs(rd.loglik - llD) < 1e-6 and len(rd.filtered) == 250


def test_gap_dates_have_prediction_but_no_innovation_and_variance_grows_across_the_gap():
    s = make_series(gaps=tuple(range(100, 110)))
    r = S.local_level(s)
    f = r.model.filter(s.to_numpy(), 1)
    assert np.isnan(f.innovations[100:110]).all() and np.isfinite(f.innovations[:100]).all()
    pv = f.predicted_cov[100:111, 0, 0]
    assert np.all(np.diff(pv) > 0)                                                        # uncertainty accumulates by exactly sigma2_eta per missing step
    assert np.allclose(np.diff(pv), r.params["sigma2_eta"], rtol=1e-6)
    sm = r.model.smooth(s.to_numpy(), 1)["smoothed_cov"][:, 0, 0]
    assert sm[105] > sm[50]                                                              # smoothed variance is larger in the gap than in dense data


def test_smoother_covariance_equals_hand_rts_covariance_with_gaps():
    s = make_series(gaps=(30, 31, 32, 100))
    y = s.to_numpy()
    r = S.local_level(s)
    s2e, s2h = r.params["sigma2_eps"], r.params["sigma2_eta"]
    # independent: statsmodels smoothed state variance
    res = UC(y, "llevel").smooth([s2e, s2h])
    ours = r.model.smooth(y, 1)["smoothed_cov"][:, 0, 0]
    assert np.allclose(ours[2:], res.smoothed_state_cov[0, 0][2:], rtol=1e-4, atol=1e-6)


# ------------------------------------------------------------------------------------------------------------------ recovery
@pytest.mark.parametrize("fn,truth,n,frac", [("local_level", (1.0, 0.25), 200, 0.2), ("local_linear_trend", (1.0, 0.25, 0.01), 300, 0.1)])
def test_parameter_recovery_200_replications_with_gaps_and_monte_carlo_se(fn, truth, n, frac):
    """DGP simulated here (not the production simulator). ML is consistent: the mean over 200 replications must be within 4 MC standard errors of the truth
    for the LEVEL/eps variances (log-scale average is used because the sampling distribution of a variance is skewed), and the 95% smoothed-level band must cover near nominal."""
    reps, est, cover = 200, [], []
    for rep in range(reps):
        rng = np.random.default_rng(1000 + rep)
        if fn == "local_level":
            mu = np.cumsum(rng.normal(0, np.sqrt(truth[1]), n))
        else:
            slope = np.cumsum(rng.normal(0, np.sqrt(truth[2]), n))
            mu = np.cumsum(slope + rng.normal(0, np.sqrt(truth[1]), n))
        y = mu + rng.normal(0, np.sqrt(truth[0]), n)
        miss = rng.choice(np.arange(5, n - 5), int(frac * n), replace=False)
        yg = y.copy()
        yg[miss] = np.nan
        r = getattr(S, fn)(pd.Series(yg, index=IDX(n)))
        est.append(list(r.params.values()))
        sm = r.model.smooth(yg, 1 if fn == "local_level" else 2)
        sd = np.sqrt(sm["smoothed_cov"][:, 0, 0])
        inside = np.abs(sm["smoothed_state"][:, 0] - mu) <= 1.96 * sd
        cover.append(inside[10:].mean())
    est = np.array(est)
    k = len(truth)
    for j in range(k):
        m, se = est[:, j].mean(), est[:, j].std(ddof=1) / np.sqrt(reps)
        med = np.median(est[:, j])
        if j < 2:                                                                       # eps and level variances: identified well
            assert abs(m - truth[j]) < 4 * se + 0.03 * truth[j], (fn, j, m, se)
            assert 0.5 * truth[j] < med < 1.8 * truth[j], (fn, j, med)
        else:                                                                           # slope variance: weakly identified at n=300; only a gross-error check
            assert 0.1 * truth[j] < med < 10 * truth[j], (fn, j, med)
    assert 0.88 <= np.mean(cover) <= 0.995, np.mean(cover)                              # smoothed-level interval coverage near nominal (parameters estimated)


# ------------------------------------------------------------------------------------------------------------------ regression
def _reg_data(n=220, seed=3, x_gaps=(), y_gaps=(), k=2):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, k))
    b = np.cumsum(rng.normal(0, 0.05, (n, k)), axis=0) + np.array([1.0, -0.5][:k])
    y = (X * b).sum(1) + rng.normal(0, 0.5, n)
    Xd = pd.DataFrame(X, index=IDX(n), columns=[f"x{i}" for i in range(k)])
    yd = pd.Series(y, index=IDX(n))
    for g in x_gaps:
        Xd.iloc[g, 0] = np.nan
    for g in y_gaps:
        yd.iloc[g] = np.nan
    return yd, Xd, b


@pytest.mark.parametrize("xg,yg", [((40, 41, 100), ()), ((), (40, 41, 100)), ((10, 11, 12), (11, 70, 71))])
def test_time_varying_regression_gap_in_regressor_or_response_equals_hand_oracle_and_statsmodels(xg, yg):
    y, X, _ = _reg_data(x_gaps=xg, y_gaps=yg)
    r = S.time_varying_regression(y, X, add_constant=False)
    assert len(r["filtered"]) == len(y) and r["filtered"].index.equals(y.index)
    k = 2
    s2e, q = r["sigma2"], r["q"]
    Xv = np.nan_to_num(X.to_numpy(), nan=0.0)
    yv = y.to_numpy().copy()
    yv[~np.isfinite(X.to_numpy()).all(1)] = np.nan                                      # a missing regressor makes the date unobserved
    P0 = np.eye(k) * 1e3 * float(np.var(yv[np.isfinite(yv)] - Xv[np.isfinite(yv)] @ np.linalg.lstsq(Xv[np.isfinite(yv)], yv[np.isfinite(yv)], rcond=None)[0])) / Xv[np.isfinite(yv)].var(axis=0).mean()
    ll, fb, pb = np_regression(yv, Xv, s2e, q, P0, burn=k)
    assert abs(r["loglik"] - ll) < 1e-5
    assert np.allclose(r["filtered"].to_numpy(), fb, atol=1e-6)
    # statsmodels with the SAME design/time-varying Z and the same P0 (approximate diffuse is not the same P0, so we compare at moderate tolerance via a known init)
    class TVR(MLEModel):
        def __init__(self, endog, Z):
            super().__init__(endog, k_states=k, k_posdef=k, loglikelihood_burn=k)
            self["design"] = Z.T[None, :, :]
            self["transition"] = np.eye(k)
            self["selection"] = np.eye(k)
            self.initialize_known(np.zeros(k), P0)

        def update(self, params, **kw):
            params = super().update(params, **kw)
            self["obs_cov", 0, 0] = params[0]
            self["state_cov"] = np.eye(k) * params[0] * params[1] ** 2

    m = TVR(yv, Xv)
    assert abs(m.loglike([s2e, q]) - r["loglik"]) < 1e-5
    assert np.allclose(m.smooth([s2e, q]).filtered_state.T, r["filtered"].to_numpy(), atol=1e-6)
    # on dates with a missing input the filtered coefficient equals the previous one (state carried forward) and the std does not shrink
    bad = np.flatnonzero(~np.isfinite(yv))
    for t in bad:
        assert np.allclose(r["filtered"].iloc[t], r["filtered"].iloc[t - 1]) and np.all(r["filtered_std"].iloc[t] >= r["filtered_std"].iloc[t - 1] - 1e-12)


def test_time_varying_regression_recovers_a_random_walk_beta_over_200_replications():
    err, reps = [], 200
    for rep in range(reps):
        y, X, b = _reg_data(n=150, seed=500 + rep, k=1, x_gaps=(30, 31, 90))
        r = S.time_varying_regression(y, X, add_constant=False)
        err.append(float(np.mean((r["smoothed"]["x0"].to_numpy()[20:] - b[20:, 0]) ** 2)))
        assert r["q"] > 0 and np.isfinite(r["sigma2"])
    err = np.array(err)
    ols_err = []
    for rep in range(reps):
        y, X, b = _reg_data(n=150, seed=500 + rep, k=1, x_gaps=(30, 31, 90))
        ok = X["x0"].notna().to_numpy()
        bh = np.linalg.lstsq(X["x0"].to_numpy()[ok, None], y.to_numpy()[ok], rcond=None)[0][0]
        ols_err.append(float(np.mean((bh - b[20:, 0]) ** 2)))
    ols_err = np.array(ols_err)
    se = err.std(ddof=1) / np.sqrt(reps)
    assert err.mean() < 0.03 and se < 0.003                                              # smoothed MSE ~0.015 against a wander variance of ~0.36 (estimation noise of the signal is the remainder)
    assert err.mean() + 4 * se < 0.5 * ols_err.mean()                                    # and clearly better than the constant-beta OLS on a drifting-beta DGP


def test_all_missing_and_no_overlap_are_refused():
    y, X, _ = _reg_data(n=30)
    with pytest.raises(ValueError):
        S.time_varying_regression(y * np.nan, X)
    Xn = X.copy()
    Xn.iloc[:15, 0] = np.nan
    yn = y.copy()
    yn.iloc[15:] = np.nan
    with pytest.raises(ValueError):
        S.time_varying_regression(yn, Xn)
    with pytest.raises(ValueError):
        S.local_linear_trend(pd.Series(np.nan, index=IDX(10)))


# ------------------------------------------------------------------------------------------------------------------ hedge ratio
def _pair(n=400, seed=2, beta=1.5, alpha=2.0):
    rng = np.random.default_rng(seed)
    x = np.cumsum(rng.normal(0, 1, n)) + 100
    e = np.zeros(n)
    for t in range(1, n):
        e[t] = 0.7 * e[t - 1] + rng.normal(0, 0.5)
    ix = IDX(n)
    return pd.Series(alpha + beta * x + e, index=ix), pd.Series(x, index=ix), e


def test_hedge_ratio_recovers_constant_cointegrating_beta_and_spread_is_stationary():
    y, x, e = _pair()
    h = S.kalman_hedge_ratio(y, x)
    assert abs(h["beta"].iloc[-1] - 1.5) < 0.05 and abs(h["beta"].iloc[100:].mean() - 1.5) < 0.05
    sp = h["spread"].dropna()
    assert sp.std() < 3 * np.std(e) and abs(sp.autocorr(1)) < 0.95                      # spread does not wander like the random-walk legs
    assert np.isnan(h["spread"].iloc[0])                                                 # uses the PREVIOUS date's coefficients: undefined at the first date


def test_hedge_ratio_on_gap_dates_spread_nan_and_beta_carried_forward():
    y, x, _ = _pair()
    yg = y.copy()
    yg.iloc[[50, 51, 200]] = np.nan
    h = S.kalman_hedge_ratio(yg, x)
    assert len(h["beta"]) == len(y)
    assert h["spread"].iloc[[50, 51, 200]].isna().all() and h["spread"].drop(h["spread"].index[[0, 50, 51, 200]]).notna().all()
    assert h["beta"].iloc[50] == pytest.approx(h["beta"].iloc[49]) and h["beta"].iloc[51] == pytest.approx(h["beta"].iloc[49])


def test_spread_uses_only_previous_dates_coefficients():
    y, x, _ = _pair(n=120)
    h = S.kalman_hedge_ratio(y, x, q=0.01)
    t = 70
    manual = y.iloc[t] - h["alpha"].iloc[t - 1] - h["beta"].iloc[t - 1] * x.iloc[t]
    assert h["spread"].iloc[t] == pytest.approx(manual, abs=1e-12)


def test_library_level_filter_is_exactly_causal_with_fixed_parameters():
    """StateSpace.filter with fixed matrices: rewriting y after t cannot change filtered/predicted states up to t (strict equality). The SMOOTHER is allowed to move (negative control)."""
    s = make_series(n=300, gaps=(40, 41, 150))
    y = s.to_numpy().copy()
    m = S.StateSpace([[1.0]], [[1.0]], [[0.9]], [[0.2]], P0=[[1e7]])
    y2 = y.copy()
    y2[200:] = np.random.default_rng(0).normal(0, 30, 100)
    f1, f2 = m.filter(y, 1), m.filter(y2, 1)
    assert np.array_equal(f1.filtered_state[:200], f2.filtered_state[:200]) and np.array_equal(f1.predicted_state[:201], f2.predicted_state[:201])
    s1, s2 = m.smooth(y, 1)["smoothed_state"], m.smooth(y2, 1)["smoothed_state"]
    assert np.abs(s1[:200] - s2[:200]).max() > 1e-3                                       # the smoother uses the future: labelled non-causal, and it does move


def _scrambled(y, x, cut):
    rng = np.random.default_rng(0)
    y2, x2 = y.copy(), x.copy()
    y2.iloc[cut:] = rng.normal(0, 50, len(y) - cut)
    x2.iloc[cut:] = rng.normal(0, 50, len(x) - cut)
    return y2, x2


def test_pin_hedge_ratio_with_fixed_q_does_not_change_past_beta_when_the_future_changes():
    y, x, _ = _pair()
    y2, x2 = _scrambled(y, x, 300)
    a, b = S.kalman_hedge_ratio(y, x, q=0.01), S.kalman_hedge_ratio(y2, x2, q=0.01)
    assert np.abs(a["beta"].iloc[:300] - b["beta"].iloc[:300]).max() < 1e-9


def test_hedge_ratio_with_maximum_likelihood_q_is_not_causal_in_its_hyperparameters_documented_limit():
    """Quantified limitation (not a pin: in-sample ML of hyper-parameters is the documented design, but the label 'causal' holds only conditional on them). A point-in-time hedge ratio
    must refit at each origin: the refit-on-prefix output is the legitimate one and equals the prefix computation exactly."""
    y, x, _ = _pair()
    y2, x2 = _scrambled(y, x, 300)
    a, b = S.kalman_hedge_ratio(y, x), S.kalman_hedge_ratio(y2, x2)
    leak = np.abs(a["beta"].iloc[:300] - b["beta"].iloc[:300]).max()
    assert leak > 1e-4                                                                    # the leak is real and measurable (about 2e-2 here)
    assert a["q"] != pytest.approx(b["q"], rel=1e-3)                                      # because the ML q differs
    p1 = S.kalman_hedge_ratio(y.iloc[:300], x.iloc[:300])
    p2 = S.kalman_hedge_ratio(y2.iloc[:300], x2.iloc[:300])
    assert np.array_equal(p1["beta"].to_numpy(), p2["beta"].to_numpy())                   # refit on the prefix: the future is gone, output identical


# ------------------------------------------------------------------------------------------------------------------ hard numerics
@pytest.mark.parametrize("c,off", [(1.0, 0.0), (1e-3, 0.0), (1e-3, 1.0)])
def test_moderate_scale_and_shift_leave_filtered_and_smoothed_levels_equal_to_the_exact_diffuse_oracle(c, off):
    s = make_series(gaps=(30, 31, 100))
    z = s * c + off
    r = S.local_level(z)
    p = [r.params["sigma2_eps"], r.params["sigma2_eta"]]
    m = UnobservedComponents(z.to_numpy(), "llevel")
    m.ssm.initialize_diffuse()                                                            # statsmodels EXACT diffuse initialisation: independent of any prior constant
    res = m.smooth(p)
    sd = float(z.std())
    assert np.abs(r.smoothed["level"].to_numpy() - res.smoothed_state[0]).max() < 1e-3 * sd
    assert np.isfinite(r.loglik)


# RETIRED (Wave 4h) as a pin: the production fix passed the pin's cases (100, 5000) and (1e3, 0) but the (1e-6, 0) case compares against statsmodels exact diffuse smoothing with its DEFAULT
# tolerance (1e-19), which treats the 1e-12-scale innovation variance as numerically zero: the oracle itself is off by 18 percent of the sd at that scale (statsmodels at scale 1e-6 differs from
# statsmodels at scale 1 rescaled by 1.8e-1; with ssm.tolerance = 1e-40 it agrees with production to 2.5e-8). Replacement with the same three cases and the oracle tolerance lowered:
# tests/test_ts_wave4h_statespace_units.py::test_rescaling_and_shifting_leaves_standardised_output_unchanged.
@pytest.mark.skip(reason="RETIRED Wave 4h: (1e-6) case oracle defective at default tolerance; replaced in tests/test_ts_wave4h_statespace_units.py")
@pytest.mark.parametrize("c,off", [(100.0, 5000.0), (1e3, 0.0), (1e-6, 0.0)])
def test_pin_local_level_diffuse_prior_is_not_invariant_to_data_units(c, off):
    s = make_series(gaps=(30, 31, 100))
    z = s * c + off
    r = S.local_level(z)
    p = [r.params["sigma2_eps"], r.params["sigma2_eta"]]
    m = UnobservedComponents(z.to_numpy(), "llevel")
    m.ssm.initialize_diffuse()
    res = m.smooth(p)
    assert np.abs(r.smoothed["level"].to_numpy() - res.smoothed_state[0]).max() < 1e-3 * float(z.std())


def test_huge_variance_ratio_both_directions_and_constant_segments_stay_finite_and_match_oracle():
    rng = np.random.default_rng(8)
    for s2e, s2h in ((1e-8, 1.0), (1.0, 1e-8), (1e-6, 1e6)):
        m = S.StateSpace([[1.0]], [[1.0]], [[s2e]], [[s2h]], P0=[[1e7]])
        y = np.cumsum(rng.normal(0, np.sqrt(s2h), 150)) + rng.normal(0, np.sqrt(s2e), 150)
        y[[20, 21, 70]] = np.nan
        f = m.filter(y, 1)
        ll, ap, Pp, af, sm = np_local_level(y, s2e, s2h)
        assert np.isfinite(f.loglik) and abs(f.loglik - ll) < 1e-6 * max(1.0, abs(ll))
        assert np.allclose(f.filtered_state[:, 0], af, rtol=1e-6, atol=1e-8 * max(1, np.abs(af).max()))
        assert np.isfinite(m.smooth(y, 1)["smoothed_state"]).all()
    seg = np.r_[np.full(60, 3.0), np.full(60, 3.0) + rng.normal(0, 1e-3, 60), np.full(60, 3.0)]
    seg[[10, 11]] = np.nan
    r = S.local_level(pd.Series(seg, index=IDX(180)))
    assert np.isfinite(r.loglik) and np.isfinite(r.smoothed.to_numpy()).all()
    assert abs(r.smoothed["level"].iloc[0] - 3.0) < 1e-2


def test_outlier_inflates_innovation_and_filter_recovers_and_matches_oracle():
    s = make_series(gaps=(40,))
    s.iloc[100] += 50.0
    r = S.local_level(s)
    f = r.model.filter(s.to_numpy(), 1)
    z = f.innovations[:, 0] / np.sqrt(f.innovation_var[:, 0, 0])
    assert np.nanargmax(np.abs(z)) == 100 and abs(z[100]) > 5
    ll, *_ = np_local_level(s.to_numpy(), r.params["sigma2_eps"], r.params["sigma2_eta"])
    assert abs(r.loglik - ll) < 1e-6


def test_constant_series_is_refused_not_silently_fitted():
    for fn in (S.local_level, S.local_linear_trend):
        with pytest.raises(Exception) as ei:
            fn(pd.Series(2.0, index=IDX(100)))
        assert not isinstance(ei.value, (KeyboardInterrupt,))                           # raises (LinAlgError today; ARIMA raises ValueError: inconsistent type recorded in the report)


# ------------------------------------------------------------------------------------------------------------------ shared gate / public API
def _bad_indices(n):
    ix = IDX(n)
    return {"descending": ix[::-1], "duplicate": ix[:-1].append(ix[:1]).sort_values().append(ix[-1:]) if False else pd.DatetimeIndex(list(ix[:-1]) + [ix[-2]]), "shuffled": ix[np.random.default_rng(0).permutation(n)]}


@pytest.mark.parametrize("kind", ["descending", "duplicate", "shuffled"])
def test_every_public_fit_function_refuses_a_non_monotone_time_index(kind):
    n = 60
    rng = np.random.default_rng(1)
    bad = _bad_indices(n)[kind]
    y = pd.Series(np.cumsum(rng.normal(size=n)), index=bad)
    X = pd.DataFrame({"x": rng.normal(size=n)}, index=bad)
    good_y = pd.Series(np.cumsum(rng.normal(size=n)), index=IDX(n))
    good_X = pd.DataFrame({"x": rng.normal(size=n)}, index=IDX(n))
    for call in (lambda: S.local_level(y), lambda: S.local_linear_trend(y), lambda: S.time_varying_regression(y, good_X),
                 lambda: S.time_varying_regression(good_y, X), lambda: S.kalman_hedge_ratio(y, X["x"]), lambda: S.kalman_hedge_ratio(good_y, X["x"])):
        with pytest.raises(ValueError, match="strictly increasing|missing dates"):
            call()
    # positive control: the same data with a valid index runs
    assert len(S.local_level(good_y).filtered) == n


def test_statespace_class_validates_steps_and_forecast_matches_analytic_local_level_variance():
    m = S.StateSpace([[1.0]], [[1.0]], [[0.8]], [[0.2]], P0=[[1e7]])
    s = make_series(gaps=(10, 11))
    f = m.filter(s.to_numpy(), 1)
    fc = m.forecast(f, 6)
    P = f.filtered_cov[-1, 0, 0]
    expected_var = np.array([P + 0.2 * h + 0.8 for h in range(1, 7)])                      # analytic: P_t|t + h*sigma_eta^2 + sigma_eps^2
    assert np.allclose(fc["var"], expected_var, rtol=1e-10)
    assert np.allclose(fc["mean"], f.filtered_state[-1, 0])
    for bad in (0, -1, 2.5):
        with pytest.raises(Exception):
            m.forecast(f, bad)


# RETIRED (Wave 4h): its last assertion compares the production likelihood with statsmodels at the absolute prior variance 1e7; the production prior is now 1e7 * (sd^2 + mean^2) of the data (unit
# invariance). The documented limit itself (a gap inside the diffuse window makes the likelihood depend on the prior constant) is unchanged; the production-prior comparison is
# tests/test_ts_wave4h_statespace_units.py::test_burn_in_counts_time_steps_with_the_production_prior and the kappa dependence test there.
@pytest.mark.skip(reason="RETIRED Wave 4h: absolute-1e7 premise superseded; replaced in tests/test_ts_wave4h_statespace_units.py")
def test_gap_inside_the_diffuse_window_makes_the_likelihood_depend_on_the_prior_constant_documented_limit():
    """With the approximate diffuse prior the likelihood of a series whose burn-in window contains a gap depends on kappa (log kappa term), as in statsmodels: an exact diffuse
    likelihood would not. Production and statsmodels agree at the same kappa (above); across kappa they move together by 0.5*log(10) per unresolved diffuse direction."""
    s = make_series(gaps=(1,))
    y = s.to_numpy()
    r = S.local_linear_trend(s)
    p = [r.params["sigma2_eps"], r.params["sigma2_level"], r.params["sigma2_slope"]]
    a, b = UnobservedComponents(y, "lltrend"), UC(y, "lltrend")                          # statsmodels default kappa 1e6 vs 1e7
    d = b.loglike(p) - a.loglike(p)
    assert abs(d + 0.5 * np.log(10)) < 0.05
    assert abs(r.loglik - b.loglike(p)) < 1e-3
    dense = make_series(gaps=(40,))                                                       # no gap in the window: kappa-free to numerical precision
    q = S.local_linear_trend(dense)
    pq = [q.params["sigma2_eps"], q.params["sigma2_level"], q.params["sigma2_slope"]]
    assert abs(UC(dense.to_numpy(), "lltrend").loglike(pq) - UnobservedComponents(dense.to_numpy(), "lltrend").loglike(pq)) < 1e-3
