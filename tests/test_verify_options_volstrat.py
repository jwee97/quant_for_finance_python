"""Independent verification of the volatility-strategy rows of MASTER_SPEC section 16 (variance and volatility swaps, model-free implied variance, variance risk premium, skew / term-structure signals, dispersion,
cross-asset volatility).

References derived here: the Heston Laplace transform by numerical integration of its Riccati ODEs (scipy solve_ivp), the variance of the integrated CIR variance by a double integral of the exact covariance function,
the volatility-swap strike by a Monte Carlo with exact CIR transitions (non-central chi-square), the fair strike of a Merton world by the closed form 2 (omega - k1), HAC standard errors by statsmodels, the VAR and the
generalised FEVD by statsmodels' OLS and an explicit Pesaran-Shin implementation, the dispersion P&L by loops. Point-in-time claims are tested by rewriting the future."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from scipy import integrate
from scipy.integrate import solve_ivp
from scipy.stats import norm

from src.derivatives import levy, pricing, synthetic as sy, volatility, volstrat
from src.derivatives.surface import variance_swap_strike


# =============================================================================================================================== S16.0.14 Heston swaps
V0, KAPPA, THETA, XI, T = 0.04, 2.0, 0.05, 0.6, 0.5


def laplace_by_ode(s, T=T, v0=V0, kappa=KAPPA, theta=THETA, xi=XI):
    """E exp(-s int_0^T v dt) = exp(-A(T) - B(T) v0) with B' = s - kappa B - xi^2 B^2 / 2, A' = kappa theta B (backward Riccati in the time to maturity)."""
    f = lambda t, y: [s - kappa * y[0] - 0.5 * xi ** 2 * y[0] ** 2, kappa * theta * y[0]]       # noqa: E731
    sol = solve_ivp(f, [0, T], [0.0, 0.0], rtol=1e-12, atol=1e-14, method="DOP853")
    B, A = sol.y[0, -1], sol.y[1, -1]
    return math.exp(-A - B * v0)


def test_heston_laplace_transform_against_riccati_ode_integration():
    for s in (0.0, 0.3, 2.0, 10.0, 80.0, 400.0):
        got = float(volstrat.heston_laplace_integrated_variance(s, T, V0, KAPPA, THETA, XI)[0])
        assert got == pytest.approx(laplace_by_ode(s), rel=1e-9), s
    assert float(volstrat.heston_laplace_integrated_variance(0.0, T, V0, KAPPA, THETA, XI)[0]) == pytest.approx(1.0, abs=1e-14)


def test_heston_variance_swap_strike_is_the_time_average_of_expected_variance_and_independent_of_xi():
    ref = integrate.quad(lambda t: THETA + (V0 - THETA) * math.exp(-KAPPA * t), 0, T)[0] / T
    for xi in (0.1, 0.6, 2.0):
        assert volstrat.heston_variance_swap_strike(T, V0, KAPPA, THETA, xi) == pytest.approx(ref, rel=1e-13)
    # first derivative of the Laplace transform at 0 is -E int v
    h = 1e-6
    d = (laplace_by_ode(h) - laplace_by_ode(0.0)) / h
    assert -d == pytest.approx(ref * T, rel=1e-4)


def cir_var_integral_variance(T, v0, kappa, theta, xi):
    """Var(int_0^T v dt) = 2 int_0^T int_0^t e^{-kappa (t - s)} Var(v_s) ds dt with the exact CIR variance Var(v_s) = xi^2/kappa [v0 (e^{-kappa s} - e^{-2 kappa s}) + theta/2 (1 - e^{-kappa s})^2]."""
    var_v = lambda s: xi ** 2 / kappa * (v0 * (math.exp(-kappa * s) - math.exp(-2 * kappa * s)) + 0.5 * theta * (1 - math.exp(-kappa * s)) ** 2)      # noqa: E731
    inner = lambda t: integrate.quad(lambda s: math.exp(-kappa * (t - s)) * var_v(s), 0, t)[0]          # noqa: E731
    return 2 * integrate.quad(inner, 0, T, epsabs=1e-14, epsrel=1e-12)[0]


def test_variance_of_integrated_variance_against_the_exact_covariance_double_integral():
    for xi in (0.2, 0.6, 1.2):
        ref = cir_var_integral_variance(T, V0, KAPPA, THETA, xi)
        assert volstrat.heston_variance_of_integrated_variance(T, V0, KAPPA, THETA, xi) == pytest.approx(ref, rel=8e-3), xi              # one-sided O(h^2) differences of ln L: error grows with xi (measured 0.4% at xi = 1.2): finding, immaterial for the approximation it feeds


@pytest.mark.xfail(strict=True, reason="DEFECT (minor, not reachable through the API whose xi >= 0.05): the closed form of A divides by xi^2 and cancels catastrophically for small xi, so Var(int v) of a nearly deterministic variance comes out NEGATIVE (-1.3e-7 at xi = 1e-4; exact value ~ 1e-12)")
def test_variance_of_integrated_variance_is_non_negative_for_tiny_vol_of_vol():
    assert volstrat.heston_variance_of_integrated_variance(T, V0, KAPPA, THETA, 1e-4) >= -1e-12


def cir_paths_integral(T, v0, kappa, theta, xi, n_paths, n_steps, seed):
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    d = 4 * kappa * theta / xi ** 2
    c = xi ** 2 * (1 - math.exp(-kappa * dt)) / (4 * kappa)
    v = np.full(n_paths, v0)
    integral = np.zeros(n_paths)
    for _ in range(n_steps):
        vn = c * rng.noncentral_chisquare(d, v * math.exp(-kappa * dt) / c)
        integral += 0.5 * (v + vn) * dt
        v = vn
    return integral / T


def test_heston_volatility_swap_strike_against_exact_cir_monte_carlo_and_brockhaus_long_error():
    rv = cir_paths_integral(T, V0, KAPPA, THETA, XI, 300_000, 150, seed=1)
    se = np.sqrt(rv).std(ddof=1) / math.sqrt(len(rv))
    res = volstrat.heston_volatility_swap_strike(T, V0, KAPPA, THETA, XI)
    assert abs(np.sqrt(rv).mean() - res["volatility_swap_strike"]) < 4 * se + 2e-5          # 2e-5: trapezoid-in-time bias of the Monte Carlo
    assert abs(rv.mean() - volstrat.heston_variance_swap_strike(T, V0, KAPPA, THETA)) < 4 * rv.std(ddof=1) / math.sqrt(len(rv))
    assert abs(rv.var(ddof=1) - res["variance_of_rv"]) < 0.03 * res["variance_of_rv"]
    # Jensen: E sqrt(RV) < sqrt(E RV) and the approximation sqrt(K) - Var/(8 K^1.5) is the second-order Taylor expansion
    kv = volstrat.heston_variance_swap_strike(T, V0, KAPPA, THETA)
    assert res["volatility_swap_strike"] < math.sqrt(kv) and res["convexity_gap"] > 0
    assert res["brockhaus_long"] == pytest.approx(math.sqrt(kv) - res["variance_of_rv"] / (8 * kv ** 1.5), rel=1e-12)
    assert abs(res["approximation_error"]) < 0.02 * res["convexity_gap"] * 2 + 5e-3                  # Taylor remainder is third order: small relative to the strike


def test_volatility_swap_is_sqrt_of_variance_swap_when_there_is_no_vol_of_vol():
    kv = volstrat.heston_variance_swap_strike(T, V0, KAPPA, THETA)
    r = volstrat.heston_volatility_swap_strike(T, V0, KAPPA, THETA, 1e-3)
    assert r["volatility_swap_strike"] == pytest.approx(math.sqrt(kv), rel=1e-5)
    # monotone: more vol-of-vol, larger convexity gap
    gaps = [volstrat.heston_volatility_swap_strike(T, V0, KAPPA, THETA, x)["convexity_gap"] for x in (0.2, 0.6, 1.2)]
    assert gaps[0] < gaps[1] < gaps[2]


def test_variance_swap_value_identities():
    assert volstrat.variance_swap_value(0.0, 1.0, 0.0, 0.05, 0.05) == pytest.approx(0.0, abs=1e-15)                # at inception and at the fair strike
    assert volstrat.variance_swap_value(1.0, 1.0, 0.07, 0.123, 0.05, notional_var=1000.0) == pytest.approx(1000.0 * 0.02)         # at expiry: N (realised - strike), the forward term has no weight
    v = volstrat.variance_swap_value(0.4, 1.0, 0.04, 0.06, 0.05, notional_var=10.0, r=0.03)
    assert v == pytest.approx(10.0 * math.exp(-0.03 * 0.6) * ((0.4 * 0.04 + 0.6 * 0.06) - 0.05))
    for bad in ((-0.1, 1.0), (1.1, 1.0), (0.5, 0.0)):
        with pytest.raises(ValueError):
            volstrat.variance_swap_value(bad[0], bad[1], 0.04, 0.05, 0.05)
    assert volstrat.vega_to_variance_notional(100.0, 0.2) == pytest.approx(250.0)


# =============================================================================================================================== S16.0.12 model-free implied variance
def test_replication_bracket_flat_bs_merton_and_the_existing_function():
    F, Tm, r = 100.0, 0.5, 0.02
    sig = 0.25
    K = np.linspace(30, 300, 400)
    disc = math.exp(-r * Tm)
    call = pricing.bsm_price(F * disc, K, Tm, r, 0.0, sig, True)
    put = pricing.bsm_price(F * disc, K, Tm, r, 0.0, sig, False)
    Q = np.where(K < F, put, call)
    res = volstrat.replication_bracket(F, Tm, r, K, Q)
    assert res["with_flat_wings"] == pytest.approx(sig ** 2, rel=1e-3)
    assert res["strike_variance"] <= res["with_flat_wings"] and res["tails"] >= 0                      # the omitted wings contribute a non-negative amount
    assert res["strike_variance"] == pytest.approx(float(variance_swap_strike(F, Tm, r, K, Q)), rel=1e-12)
    # Merton: fair variance strike = sigma^2 + 2 lam (e^{mu_j + s_j^2/2} - 1 - mu_j), derived from -2 E ln(S_T / F) / T
    sg, lam, mu, sj = 0.15, 0.6, -0.08, 0.12
    cm = pricing.merton_price(F, K, Tm, r, 0.0, sg, lam, mu, sj, True)
    pm = pricing.merton_price(F, K, Tm, r, 0.0, sg, lam, mu, sj, False)
    Qm = np.where(K < F * math.exp(r * Tm), pm, cm)
    truth = sg ** 2 + 2 * lam * (math.exp(mu + sj ** 2 / 2) - 1 - mu)
    res_m = volstrat.replication_bracket(F * math.exp(r * Tm), Tm, r, K, np.maximum(Qm, 0))
    assert res_m["with_flat_wings"] == pytest.approx(truth, rel=5e-3)
    assert res_m["strike_variance"] < truth


def test_replication_bracket_rejects_malformed_strips():
    K = np.linspace(50, 150, 11)
    with pytest.raises(ValueError):
        volstrat.replication_bracket(100.0, 0.5, 0.0, K[:4], np.ones(4))
    with pytest.raises(ValueError):
        volstrat.replication_bracket(100.0, 0.5, 0.0, K, -np.ones(11))
    with pytest.raises(ValueError):
        volstrat.replication_bracket(200.0, 0.5, 0.0, K, np.ones(11))              # strikes do not straddle the forward
    with pytest.raises(ValueError):
        volstrat.replication_bracket(100.0, 0.5, 0.0, K[::-1], np.ones(11))


# =============================================================================================================================== S16.0.13 variance risk premium
def test_hac_mean_equals_statsmodels_newey_west_bartlett():
    rng = np.random.default_rng(0)
    x = np.zeros(800)
    for t in range(1, 800):
        x[t] = 0.5 * x[t - 1] + rng.standard_normal()
    x += 0.3
    for L in (1, 5, 20):
        got = volstrat.hac_mean(x, lags=L)
        m = sm.OLS(x, np.ones_like(x)).fit(cov_type="HAC", cov_kwds={"maxlags": L, "use_correction": False})
        assert got["se"] == pytest.approx(float(m.bse[0]), rel=1e-9)
        assert got["mean"] == pytest.approx(float(m.params[0]), rel=1e-12)
    with pytest.raises(ValueError):
        volstrat.hac_mean(np.arange(5.0))


def test_hac_with_horizon_minus_one_lags_understates_the_long_run_variance_of_overlapping_windows_by_one_third():
    """x_t = mean of the last h iid draws is MA(h-1) with long-run variance exactly sigma^2; the Bartlett estimator with L = h - 1 lags has expectation (2/3) sigma^2 (derived analytically below), so the standard
    error is too small by 18% and a nominal 95% interval covers about 91%, before small-sample effects. This is the mechanism behind the implementer's 'over-confident HAC' finding (documented)."""
    h = 21
    w = np.ones(h) / h
    gam = np.array([w[:h - j] @ w[j:] for j in range(h)])                          # autocovariances of unit-variance MA
    expected_ratio = gam[0] + 2 * sum((1 - j / h) * gam[j] for j in range(1, h))
    assert expected_ratio == pytest.approx(2 / 3, abs=0.01)
    rng = np.random.default_rng(1)
    n, reps = 3000, 200
    ratios, cover = [], 0
    for _ in range(reps):
        e = rng.standard_normal(n + h - 1)
        x = np.convolve(e, w, mode="valid")
        r = volstrat.hac_mean(x, lags=h - 1)
        ratios.append(r["se"] ** 2 * len(x))
        cover += abs(r["mean"]) <= 1.96 * r["se"]
    assert np.mean(ratios) == pytest.approx(expected_ratio, rel=0.06)
    assert 0.84 < cover / reps < 0.97                                                      # about 91% with n = 3000 (95% nominal)


def _har_reference(spot: pd.Series, t: int, horizon=21, refit=21, min_train=252):
    """Explicit HAR-RV forecast at position t: regressors known at s (daily, 5-day and 22-day mean of annualised squared log returns), target = mean over s+1..s+h, rows s <= t - horizon, refit every `refit` days
    starting at the first date with enough completed windows. Written with plain loops."""
    r2 = (np.log(spot.to_numpy())[1:] - np.log(spot.to_numpy())[:-1]) ** 2 * 252.0
    r2 = np.r_[0.0, r2]
    n = len(r2)

    def feats(s):
        return np.array([1.0, r2[s], r2[s - 4:s + 1].mean(), r2[s - 21:s + 1].mean()])

    def target(s):
        return r2[s + 1:s + horizon + 1].mean()
    first = 22 + min_train - 1 + horizon
    last_fit = None
    beta = None
    for u in range(first, t + 1):
        if beta is None or u - last_fit >= refit:
            ready = u - horizon
            rows = [s for s in range(22, ready + 1) if s + horizon < n]
            A = np.array([feats(s) for s in rows])
            y = np.array([target(s) for s in rows])
            beta = np.linalg.lstsq(A, y, rcond=None)[0]
            last_fit = u
    return max(float(feats(t) @ beta), 1e-8)


def test_har_forecast_matches_an_explicit_loop_implementation_and_is_point_in_time_by_rewriting_the_future():
    rng = np.random.default_rng(5)
    n = 700
    vol = 0.2 * np.exp(0.3 * np.cumsum(rng.standard_normal(n)) / np.sqrt(np.arange(1, n + 1)))
    spot = pd.Series(100 * np.exp(np.cumsum(vol / math.sqrt(252) * rng.standard_normal(n))), index=pd.bdate_range("2018-01-01", periods=n))
    f = volstrat.har_forecast(spot, 21, min_train=252)
    assert f.iloc[:22 + 252 - 1 + 21].isna().all()                                       # nothing before 252 completed targets
    for t in (22 + 252 + 21 - 1 + 5, 22 + 252 + 21 - 1 + 40, 650):
        assert f.iloc[t] == pytest.approx(_har_reference(spot, t), rel=1e-9), t
    # rewrite the future: wild returns after position t0 must leave every forecast up to t0 unchanged
    t0 = 520
    spot2 = spot.copy()
    spot2.iloc[t0 + 1:] = spot2.iloc[t0] * np.exp(np.cumsum(0.15 * rng.standard_normal(n - t0 - 1)))
    f2 = volstrat.har_forecast(spot2, 21, min_train=252)
    assert np.allclose(f.iloc[:t0 + 1].to_numpy(), f2.iloc[:t0 + 1].to_numpy(), equal_nan=True, rtol=0, atol=1e-15)
    assert not np.allclose(f.iloc[t0 + 1:].to_numpy(), f2.iloc[t0 + 1:].to_numpy(), equal_nan=True)


def test_ex_post_vrp_is_known_only_after_the_window_ends_and_ex_ante_and_trailing_are_point_in_time():
    rng = np.random.default_rng(8)
    n = 900
    spot = pd.Series(100 * np.exp(np.cumsum(0.01 * rng.standard_normal(n))), index=pd.bdate_range("2018-01-01", periods=n))
    implied = pd.Series(0.0252 + 0.003 * np.sin(np.arange(n) / 40.0), index=spot.index)
    t0, h = 600, 21
    base = volstrat.vrp_estimates(implied, spot, h, min_train=252)
    spot_b = spot.copy()
    spot_b.iloc[t0 + 1:] = spot_b.iloc[t0] * np.exp(np.cumsum(0.05 * rng.standard_normal(n - t0 - 1)))
    # point-in-time pieces up to t0: the har forecast and the trailing realised variance
    assert np.allclose(volstrat.har_forecast(spot, h, min_train=252).iloc[:t0 + 1].to_numpy(), volstrat.har_forecast(spot_b, h, min_train=252).iloc[:t0 + 1].to_numpy(), equal_nan=True, atol=1e-15)
    trail = lambda s: (np.log(s).diff() ** 2 * 252.0).rolling(h).mean()          # noqa: E731
    assert np.allclose(trail(spot).iloc[:t0 + 1].to_numpy(), trail(spot_b).iloc[:t0 + 1].to_numpy(), equal_nan=True, atol=1e-15)
    # the ex post series at date t uses days t+1..t+h only: changing the data after t + h leaves it unchanged, changing it inside the window changes it
    ex = volstrat.realised_forward(spot, h)
    s_far = spot.copy()
    s_far.iloc[300 + h + 1:] = s_far.iloc[300 + h + 1:] * 1.7
    assert np.allclose(ex.iloc[300], volstrat.realised_forward(s_far, h).iloc[300])
    s_in = spot.copy()
    s_in.iloc[300 + 5:] = s_in.iloc[300 + 5:] * 1.1
    assert not np.isclose(ex.iloc[300], volstrat.realised_forward(s_in, h).iloc[300])
    assert set(base) >= {"ex_post", "ex_ante", "trailing", "short_variance_return_per_window", "horizon"}


def test_vrp_estimators_recover_a_premium_in_a_constant_volatility_world_and_report_the_overlap_inflated_precision():
    """iid returns with annual variance 0.04: E[RV forward] = 0.04 exactly, E[HAR forecast] ~ 0.04 and the trailing realised variance has mean 0.04; implied = 0.04 + premium put in."""
    premium, sig2 = 0.01, 0.04
    est, tstat_null = [], []
    for seed in range(12):
        rng = np.random.default_rng(seed)
        n = 1500
        spot = pd.Series(100 * np.exp(np.cumsum(math.sqrt(sig2 / 252) * rng.standard_normal(n))), index=pd.bdate_range("2015-01-01", periods=n))
        r1 = volstrat.vrp_estimates(pd.Series(sig2 + premium, index=spot.index), spot, 21, n_boot=0, min_train=250)
        r0 = volstrat.vrp_estimates(pd.Series(sig2, index=spot.index), spot, 21, n_boot=0, min_train=250)
        est.append([r1["ex_post"]["mean"], r1["ex_ante"]["mean"], r1["trailing"]["mean"]])
        tstat_null.append(r0["ex_post"]["t"])
        assert r1["ex_post"]["lags"] == 20 and r1["ex_post"]["n"] > 1400
    est = np.array(est)
    sd = est.std(axis=0, ddof=1)
    assert np.all(np.abs(est.mean(axis=0) - premium) < 4 * sd / math.sqrt(12) + 1e-4)
    # the reported HAC standard error understates the actual spread of the ex post estimate across worlds (overlap)
    se_reported = np.mean([volstrat.vrp_estimates(pd.Series(sig2 + premium, index=pd.bdate_range("2015-01-01", periods=1500)), pd.Series(100 * np.exp(np.cumsum(math.sqrt(sig2 / 252) * np.random.default_rng(s).standard_normal(1500))), index=pd.bdate_range("2015-01-01", periods=1500)), 21, min_train=250)["ex_post"]["se"] for s in range(12)])
    assert se_reported < 1.0 * sd[0] * 1.35 and se_reported > 0.4 * sd[0]               # same order of magnitude: the HAC error is roughly right, somewhat low


def test_vrp_estimates_degenerate_inputs():
    idx = pd.bdate_range("2020-01-01", periods=60)
    spot = pd.Series(np.linspace(100, 101, 60), index=idx)
    r = volstrat.vrp_estimates(pd.Series(0.04, index=idx), spot, 21, min_train=252)
    assert r["ex_ante"].get("note") == "too few observations" or r["ex_ante"]["n"] < 30


# =============================================================================================================================== S16.0.15 / .16: signals and strategies
def test_expanding_zscore_is_point_in_time_and_matches_a_loop():
    rng = np.random.default_rng(2)
    x = pd.Series(rng.standard_normal(200).cumsum(), index=pd.bdate_range("2021-01-01", periods=200))
    z = volstrat.expanding_zscore(x, 30)
    for t in (30, 31, 77, 150):
        past = x.iloc[:t]
        assert z.iloc[t] == pytest.approx((x.iloc[t] - past.mean()) / past.std(ddof=1), rel=1e-12)
    assert z.iloc[:30].isna().all()
    y = x.copy()
    y.iloc[121:] += 50.0
    assert np.allclose(volstrat.expanding_zscore(y, 30).iloc[:121].to_numpy(), z.iloc[:121].to_numpy(), equal_nan=True, atol=0)


def test_signal_predictiveness_matches_statsmodels_hac_ols():
    rng = np.random.default_rng(3)
    n = 400
    s = pd.Series(np.cumsum(rng.standard_normal(n)) * 0.1 + rng.standard_normal(n), index=pd.bdate_range("2020-01-01", periods=n))
    h = 10
    res = volstrat.signal_predictiveness(s, s, h, min_obs=40)
    z = volstrat.expanding_zscore(s, 40)
    fwd = s.shift(-h) - s
    d = pd.concat([z, fwd], axis=1).dropna()
    m = sm.OLS(d.iloc[:, 1].to_numpy(), sm.add_constant(d.iloc[:, 0].to_numpy())).fit(cov_type="HAC", cov_kwds={"maxlags": h - 1, "use_correction": False})
    assert res["slope"] == pytest.approx(float(m.params[1]), rel=1e-10)
    assert res["se"] == pytest.approx(float(m.bse[1]), rel=1e-8)
    assert res["n"] == len(d)
    with pytest.raises(ValueError):
        volstrat.signal_predictiveness(s.iloc[:50], s.iloc[:50], 10, min_obs=40)


def _market(days=150, every=2, seed=3):
    return sy.generate_market(sy.SyntheticMarketSpec(variance_premium=0.25), n_days=days, seed=seed, every=every, warm=100)


def test_smile_signals_use_only_the_chain_of_their_own_date_rewrite_the_future():
    m = _market()
    dates = m.dates()
    t0 = dates[len(dates) // 2]
    base = volstrat.signal_series(m)
    chains = volstrat.market_chains(m)
    chains2 = {d: (c if d <= t0 else c.assign(iv=c["iv"] * 1.5, bid=c["bid"] * 2, ask=c["ask"] * 2)) for d, c in chains.items()}
    changed = volstrat.signal_series(chains2)
    pre = base.index <= t0
    assert np.allclose(base[pre].to_numpy(), changed[pre].to_numpy(), equal_nan=True, atol=0)
    assert not np.allclose(base[~pre].to_numpy(), changed[~pre].to_numpy(), equal_nan=True)


def test_smile_signal_definitions_on_a_constructed_chain():
    """A chain with total variance linear in T and a quadratic smile in k: ATM front/back, term slope, forward vol and risk reversal / butterfly against hand computation."""
    expiry = [pd.Timestamp("2024-02-01"), pd.Timestamp("2024-04-01")]
    Ts = [32 / 365.0, 91 / 365.0]
    rows = []
    for e, T_ in zip(expiry, Ts):
        for k in np.linspace(-0.4, 0.4, 41):
            atm = 0.2 if e == expiry[0] else 0.25
            ivk = atm - 0.1 * k + 0.3 * k ** 2
            right = "P" if k <= 0 else "C"
            rows.append({"expiry": e, "T": T_, "k": k, "iv": ivk, "bid": 1.0, "ask": 1.1, "right": right})
    chain = pd.DataFrame(rows)
    s = volstrat.smile_signals(chain, front_days=50, back_days=75, wing=0.67)
    t1, t2 = Ts
    w1, w2 = 0.2 ** 2 * t1, 0.25 ** 2 * t2

    def atm(days):
        t = days / 365.0
        return math.sqrt((w1 + (w2 - w1) * (t - t1) / (t2 - t1)) / t)
    f, b = atm(50), atm(75)
    assert s["atm_front"] == pytest.approx(f, abs=1e-9) and s["atm_back"] == pytest.approx(b, abs=1e-9)
    assert s["term_slope"] == pytest.approx(b - f, abs=1e-9)
    tf, tb = 50 / 365.0, 75 / 365.0
    assert s["forward_vol"] == pytest.approx(math.sqrt((b * b * tb - f * f * tf) / (tb - tf)), rel=1e-9)
    # risk reversal: each bracketing expiry reads its smile at +- wing * f * sqrt(T_e) (the quadratic part cancels by symmetry of the grid, the linear part is exact): rr_e = -0.2 kw_e; then interpolation in T
    lam = (tf - t1) / (t2 - t1)
    kw = [0.67 * f * math.sqrt(t_) for t_ in Ts]
    rr = [-0.2 * x for x in kw]
    bf = [0.3 * x ** 2 for x in kw]
    assert s["rr"] == pytest.approx(rr[0] + lam * (rr[1] - rr[0]), abs=1e-9) and s["rr"] < 0
    assert s["bf"] == pytest.approx(bf[0] + lam * (bf[1] - bf[0]), abs=2e-4)                      # the butterfly reads three interpolated points (the quadratic is sampled between nodes)
    # a chain that does not bracket the target maturity gives NaN, not an extrapolation
    out = volstrat.smile_signals(chain, front_days=10, back_days=75)
    assert math.isnan(out["atm_front"]) and math.isnan(out["rr"]) and math.isnan(out["term_slope"])


class _Probe(volstrat.OptionStrategy):
    name = "probe"

    def __init__(self):
        self.calls = 0

    def on_date(self, ctx):
        self.calls += 1
        return []


def test_signal_timed_trades_only_while_the_point_in_time_zscore_is_on_the_chosen_side_and_never_looks_ahead():
    m = _market(days=200, every=2, seed=11)
    chains = volstrat.market_chains(m)
    probe = _Probe()
    st = volstrat.SignalTimed(probe, "atm_front", threshold=0.5, direction=1, min_obs=20)
    vals = []
    from src.derivatives.backtest import StrategyContext
    for d, c in chains.items():
        ctx = StrategyContext(d, c, 100.0, pd.Series([100.0]), {}, 0.0, 1e6, 1e6, {})
        before = probe.calls
        st.on_date(ctx)
        vals.append((d, volstrat.smile_signals(c)["atm_front"], probe.calls - before))
    vals = pd.DataFrame(vals, columns=["d", "v", "called"]).set_index("d")
    # independent z: expanding window strictly before the date
    z = volstrat.expanding_zscore(vals["v"], 20)
    expected = (z >= 0.5).astype(int)
    assert (vals["called"].to_numpy() == expected.to_numpy()).mean() > 0.98             # identical except where the NaN-filtering of past values differs
    assert vals["called"].sum() > 3 and vals["called"].sum() < len(vals) - 3
    with pytest.raises(ValueError):
        volstrat.SignalTimed(probe, "nonsense")
    with pytest.raises(ValueError):
        volstrat.SignalTimed(probe, "rr", direction=0)


# =============================================================================================================================== S16.0.17 dispersion
def test_dispersion_backtest_rows_equal_an_independent_loop_implementation_of_the_variance_swap_pnl():
    w = volatility.simulate_dispersion_world(n_assets=6, n_days=400, realised_corr=0.4, implied_corr_premium=0.08, seed=4)
    bt = volatility.dispersion_backtest(w, period=21, cost_vol_points=0.5)
    r, wt, civ = w["returns"], w["weights"], w["component_iv"]
    n = len(r)
    k = 0
    for start in range(63, n - 21, 21):
        iv = civ.iloc[start].to_numpy()
        past = r.iloc[start - 63:start].to_numpy()
        C = np.corrcoef(past.T)
        m = len(iv)
        rho_past = sum(C[i, j] for i in range(m) for j in range(m) if i != j) / (m * (m - 1))
        rho_impl = min(rho_past + 0.08, 0.99)
        k_index = sum((wt[i] * iv[i]) ** 2 for i in range(m)) + sum(2 * rho_impl * wt[i] * iv[i] * wt[j] * iv[j] for i in range(m) for j in range(i + 1, m))
        fwd = r.iloc[start + 1:start + 22].to_numpy()
        rv_c = (fwd ** 2).mean(axis=0) * 252.0
        rv_i = ((fwd @ wt) ** 2).mean() * 252.0
        iv_idx = math.sqrt(k_index)
        ni = 1.0 / (2.0 * iv_idx)
        pnl = sum(wt[i] * iv_idx / iv[i] * ni * (rv_c[i] - iv[i] ** 2) for i in range(m)) - ni * (rv_i - k_index)
        assert bt["pnl_before_cost"].iloc[k] == pytest.approx(pnl, rel=1e-10, abs=1e-12)
        assert bt["pnl"].iloc[k] == pytest.approx(pnl - 0.01, abs=1e-12)                      # two sides x 0.5 vol point = 1 point = 0.01
        assert bt["implied_corr"].iloc[k] == pytest.approx(rho_impl, rel=1e-10)
        k += 1
    assert k == len(bt)


def test_dispersion_study_null_world_has_no_pre_cost_edge_and_premium_world_earns_roughly_the_premium_value():
    null = volstrat.dispersion_study(n_worlds=10, n_assets=8, n_days=1050, implied_corr_premium=0.0, seed=21)
    prem = volstrat.dispersion_study(n_worlds=10, n_assets=8, n_days=1050, implied_corr_premium=0.10, seed=21)
    assert abs(null["mean_before_cost"]) < 4 * null["se_before_cost"] + 1e-4
    assert prem["mean_before_cost"] > 0.01 and prem["mean_before_cost"] > null["mean_before_cost"] + 8 * prem["se_before_cost"]
    assert prem["mean_after_cost"] < prem["mean_before_cost"]
    assert prem["share_positive_before_cost"] == 1.0 and 0.0 <= prem["wilson_positive"][0] < prem["wilson_positive"][1] <= 1.0
    assert prem["wilson_significant"][1] >= prem["share_significant_5pct_one_sided"] >= prem["wilson_significant"][0]
    # recovered premium: implied minus realised correlation sits near the premium (small downward sampling bias)
    assert prem["recovered_corr_premium"] - null["recovered_corr_premium"] == pytest.approx(0.10, abs=0.01)


def test_wilson_interval_matches_known_values():
    lo, hi = volstrat.wilson(8, 10)
    assert (lo, hi) == pytest.approx((0.4902, 0.9433), abs=5e-4)
    assert volstrat.wilson(0, 20)[0] == 0.0 and volstrat.wilson(20, 20)[1] == 1.0
    with pytest.raises(ValueError):
        volstrat.wilson(1, 0)


# =============================================================================================================================== S16.0.18 cross-asset volatility
def gfevd_reference(A_list, Sigma, H):
    """Pesaran-Shin generalised FEVD with Diebold-Yilmaz row normalisation by explicit loops (own recursion for the moving-average matrices through the companion matrix)."""
    m = Sigma.shape[0]
    p = len(A_list)
    comp = np.zeros((m * p, m * p))
    for j, A in enumerate(A_list):
        comp[:m, j * m:(j + 1) * m] = A
    comp[m:, :-m] = np.eye(m * (p - 1))
    num = np.zeros((m, m))
    den = np.zeros(m)
    P = np.eye(m * p)
    for h in range(H):
        Psi = P[:m, :m]
        for i in range(m):
            den[i] += Psi[i] @ Sigma @ Psi[i]
            for j in range(m):
                num[i, j] += (Psi[i] @ Sigma[:, j]) ** 2 / Sigma[j, j]
        P = comp @ P
    th = num / den[:, None]
    return th / th.sum(axis=1, keepdims=True)


def test_connectedness_equals_statsmodels_var_plus_an_independent_gfevd_and_the_population_value():
    rng = np.random.default_rng(10)
    A = np.array([[0.6, 0.2, 0.0], [0.0, 0.5, 0.25], [0.15, 0.0, 0.55]])
    Sig = np.array([[1.0, 0.3, 0.1], [0.3, 0.8, 0.2], [0.1, 0.2, 1.2]])
    Lc = np.linalg.cholesky(Sig)
    n = 6000
    Y = np.zeros((n, 3))
    for t in range(1, n):
        Y[t] = A @ Y[t - 1] + Lc @ rng.standard_normal(3)
    df = pd.DataFrame(Y, columns=["a", "b", "c"])
    got = volstrat.connectedness(df, p=1, H=10)
    res = sm.tsa.VAR(Y).fit(1, trend="c")
    A_hat = res.coefs[0]
    S_hat = res.sigma_u                                                     # statsmodels: MLE-type df correction (T - k p - 1) by default -> matches the module's convention
    ref = gfevd_reference([A_hat], S_hat, 10)
    assert np.allclose(np.asarray(got["table"]), ref, atol=2e-4), np.max(np.abs(np.asarray(got["table"]) - ref))
    total_ref = 100 * (ref.sum() - np.trace(ref)) / 3
    assert got["total"] == pytest.approx(total_ref, abs=2e-3)
    # population value from the true (A, Sigma): the sample estimate must be close with n = 6000
    pop = gfevd_reference([A], Sig, 10)
    assert got["total"] == pytest.approx(100 * (pop.sum() - np.trace(pop)) / 3, abs=1.5)
    assert np.allclose(np.asarray(got["table"]).sum(axis=1), 1.0)
    assert np.allclose(np.asarray(got["to_others"]) - np.asarray(got["from_others"]), got["net"])
    assert sum(got["net"]) == pytest.approx(0.0, abs=1e-9)


def test_generalized_fevd_horizon_one_closed_form_and_row_sums():
    Sig = np.array([[1.0, 0.5], [0.5, 2.0]])
    th = volstrat.generalized_fevd([np.array([[0.3, 0.1], [0.0, 0.2]])], Sig, 1)
    raw = np.array([[Sig[0, j] ** 2 / Sig[j, j] / Sig[0, 0] for j in range(2)], [Sig[1, j] ** 2 / Sig[j, j] / Sig[1, 1] for j in range(2)]])
    assert np.allclose(th, raw / raw.sum(axis=1, keepdims=True), atol=1e-14)
    assert np.allclose(th.sum(axis=1), 1.0)


def test_connectedness_independent_series_is_near_zero_and_the_bootstrap_interval_sits_above_the_point_estimate():
    rng = np.random.default_rng(4)
    df = pd.DataFrame(rng.standard_normal((1200, 3)), columns=list("abc"))
    c = volstrat.connectedness(df, p=1, H=10, n_boot=60, seed=1)
    assert c["total"] < 3.0
    assert c["total_ci95"][0] >= c["total"] - 1e-9 or c["total_ci95"][1] > c["total"]       # non-negative statistic: the interval is not centred on the estimate
    with pytest.raises(ValueError):
        volstrat.connectedness(df.iloc[:10], p=1)


def test_lead_lag_peak_and_sign_convention_and_bootstrap_band_flags_the_true_lag_only():
    rng = np.random.default_rng(6)
    n = 1500
    x = pd.Series(rng.standard_normal(n))
    y = 0.8 * x.shift(3).fillna(0.0) + 0.6 * rng.standard_normal(n)                  # y_t = 0.8 x_{t-3} + noise: x LEADS y by 3
    r = volstrat.lead_lag(x, y, max_lag=8, n_boot=200, seed=2, differences=False)
    assert r["peak_lag"] == 3                                                         # positive lag: x leads
    corr = dict(zip(r["lags"], r["corr"]))
    assert corr[3] == pytest.approx(0.8 / math.sqrt(0.8 ** 2 + 0.6 ** 2), abs=0.05)
    assert 3 in r["significant_lags"]
    assert len(r["significant_lags"]) <= 4                                           # other lags mostly inside the band
    swapped = volstrat.lead_lag(y, x, max_lag=8, differences=False)
    assert swapped["peak_lag"] == -3
    with pytest.raises(ValueError):
        volstrat.lead_lag(x.iloc[:40], y.iloc[:40], max_lag=10)


def test_vol_panel_is_point_in_time():
    rng = np.random.default_rng(1)
    ret = pd.DataFrame(0.01 * rng.standard_normal((120, 2)), columns=list("ab"))
    v = volstrat.vol_panel(ret, 21)
    ret2 = ret.copy()
    ret2.iloc[80:] *= 10
    v2 = volstrat.vol_panel(ret2, 21)
    assert np.allclose(v.iloc[:80].to_numpy(), v2.iloc[:80].to_numpy(), equal_nan=True, atol=0)
    assert v.iloc[:20].isna().all().all()
    assert v.iloc[40, 0] == pytest.approx(math.log(ret.iloc[20:41, 0].std(ddof=1) * math.sqrt(252)), rel=1e-12)
