"""Variance and volatility swaps, model-free variance, the variance risk premium, skew / term-structure / dispersion strategies, cross-asset volatility (MASTER_SPEC S16.0.12 - S16.0.18).

References that are independent of the code under test: ODE integration of the Riccati equations and a Monte Carlo of the CIR variance (exact non-central chi-square transitions) for the Heston
Laplace transform and the volatility swap; the closed-form log-contract strike of Levy models (``2 (omega - k1)``); Black-Scholes (``sigma^2``); known data-generating processes with a premium
put in; the exact VAR forecast-error variance formulas at horizon one."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import solve_ivp

from src.derivatives import levy
from src.derivatives import synthetic as sy
from src.derivatives import volstrat as vs
from src.derivatives.backtest import OptionBacktester
from src.derivatives.pricing import bsm_price
from src.derivatives.strategies import RiskReversal
from src.derivatives.surface import SSVISurface, variance_swap_strike

PAR = dict(T=0.5, v0=0.04, kappa=2.0, theta=0.05, xi=0.6)


def _cir_mc(n=300_000, m=100, seed=0, **p):
    rng = np.random.default_rng(seed)
    T, v0, ka, th, xi = (p[k] for k in ("T", "v0", "kappa", "theta", "xi"))
    dt = T / m
    v = np.full(n, v0)
    I = np.zeros(n)
    d, c = 4 * ka * th / xi ** 2, xi ** 2 * (1 - math.exp(-ka * dt)) / (4 * ka)
    for _ in range(m):
        vn = c * rng.noncentral_chisquare(d, v * math.exp(-ka * dt) / c)
        I += 0.5 * (v + vn) * dt
        v = vn
    return I


# ----------------------------------------------------------------------------------------------------------------- Heston swaps
def test_heston_laplace_transform_matches_the_riccati_odes_and_the_first_moments():
    T, v0, ka, th, xi = (PAR[k] for k in ("T", "v0", "kappa", "theta", "xi"))
    for s in (0.5, 3.0, 20.0):
        sol = solve_ivp(lambda t, y: [s - ka * y[0] - 0.5 * xi ** 2 * y[0] ** 2, ka * th * y[0]], [0, T], [0, 0], rtol=1e-12, atol=1e-14)
        assert vs.heston_laplace_integrated_variance(s, T, v0, ka, th, xi)[0] == pytest.approx(math.exp(-sol.y[1, -1] - sol.y[0, -1] * v0), rel=1e-9)
    assert vs.heston_laplace_integrated_variance(0.0, T, v0, ka, th, xi)[0] == pytest.approx(1.0)
    h = 1e-6
    mean = -(vs.heston_laplace_integrated_variance(h, T, v0, ka, th, xi)[0] - 1.0) / h
    assert mean == pytest.approx(T * vs.heston_variance_swap_strike(T, v0, ka, th), rel=1e-4)


def test_heston_variance_swap_strike_limits_and_independence_of_xi():
    assert vs.heston_variance_swap_strike(1.0, 0.04, 2.0, 0.04) == pytest.approx(0.04)              # v0 = theta: flat
    assert vs.heston_variance_swap_strike(1e-6, 0.09, 2.0, 0.04) == pytest.approx(0.09, rel=1e-4)    # T -> 0: the spot variance
    assert vs.heston_variance_swap_strike(200.0, 0.09, 2.0, 0.04) == pytest.approx(0.04, rel=5e-3)   # T -> infinity: the long-run variance
    assert vs.heston_variance_swap_strike(0.5, 0.04, 2.0, 0.05, 0.1) == vs.heston_variance_swap_strike(0.5, 0.04, 2.0, 0.05, 3.0)


def test_heston_variance_of_integrated_variance_and_volatility_swap_against_monte_carlo():
    I = _cir_mc(**PAR)
    rv = I / PAR["T"]
    assert vs.heston_variance_of_integrated_variance(**PAR) / PAR["T"] ** 2 == pytest.approx(rv.var(), rel=0.02)
    vol = vs.heston_volatility_swap_strike(**PAR)
    se = np.sqrt(rv).std() / math.sqrt(len(rv))
    assert abs(vol["volatility_swap_strike"] - np.sqrt(rv).mean()) < 4 * se + 2e-5
    assert vol["convexity_gap"] > 0.01                                                      # Jensen: E sqrt < sqrt E, here by 7%
    assert abs(vol["approximation_error"]) < 0.02 * vol["volatility_swap_strike"]            # Brockhaus-Long to within 2% of the strike here (observed: 1.4%)


def test_volatility_swap_convexity_gap_grows_with_vol_of_vol_and_vanishes_without_it():
    gaps = [vs.heston_volatility_swap_strike(0.5, 0.04, 2.0, 0.05, xi)["convexity_gap"] for xi in (0.05, 0.3, 0.6, 1.0)]
    assert gaps[0] < 5e-4 and all(b > a for a, b in zip(gaps, gaps[1:]))
    v = vs.heston_volatility_swap_strike(0.5, 0.0625, 2.0, 0.0625, 0.02)                    # nearly deterministic variance 0.0625: E sqrt(RV) = 0.25
    assert v["volatility_swap_strike"] == pytest.approx(0.25, rel=2e-4)


def test_variance_swap_mark_to_market_identities():
    K = 0.04
    assert vs.variance_swap_value(0.0, 1.0, 0.0, K, K) == pytest.approx(0.0)                        # struck at the fair forward: worth nothing
    assert vs.variance_swap_value(1.0, 1.0, 0.09, 0.0, K, 2.0) == pytest.approx(2.0 * (0.09 - K))    # at expiry: notional x (realised - strike)
    assert vs.variance_swap_value(0.5, 1.0, 0.09, 0.04, 0.04) == pytest.approx(0.5 * 0.05)           # half realised high, half still fair
    assert vs.variance_swap_value(0.0, 2.0, 0.0, 0.06, 0.04, 1.0, r=0.05) == pytest.approx(math.exp(-0.1) * 0.02)
    assert vs.vega_to_variance_notional(1000.0, 0.2) == pytest.approx(2500.0)
    for bad in ((-0.1, 1.0), (1.1, 1.0), (0.0, 0.0)):
        with pytest.raises(ValueError):
            vs.variance_swap_value(bad[0], bad[1], 0.04, 0.04, 0.04)
    with pytest.raises(ValueError):
        vs.vega_to_variance_notional(1.0, 0.0)


# ----------------------------------------------------------------------------------------------------------- model-free variance
def _strip(sigma, F=100.0, T=0.5, r=0.02, lo=20.0, hi=250.0, n=400):
    K = np.linspace(lo, hi, n)
    call = bsm_price(F * math.exp(-r * T), K, T, r, 0.0, sigma, True)
    put = bsm_price(F * math.exp(-r * T), K, T, r, 0.0, sigma, False)
    return K, np.where(K < F, put, call), F, T, r


def test_replication_of_a_flat_volatility_world_is_sigma_squared_and_converges_quadratically():
    sigma = 0.25
    errs = []
    for n in (240, 480, 960):
        K, Q, F, T, r = _strip(sigma, lo=15.0, hi=400.0, n=n)
        errs.append(abs(vs.replication_bracket(F, T, r, K, Q)["with_flat_wings"] - sigma ** 2))
    assert errs[-1] < 3e-5 and errs[0] > errs[1] > errs[2]            # (coarser strips are not monotone: the position of K0 against the forward adds an O(dK^2) term of either sign)
    K, Q, F, T, r = _strip(sigma, lo=15.0, hi=400.0, n=400)
    base = vs.replication_bracket(F, T, r, K, Q)
    assert base["strike_variance"] == pytest.approx(variance_swap_strike(F, T, r, K, Q), rel=1e-12)       # the platform's existing function, same formula
    assert abs(base["strike_variance"] - sigma ** 2) < 1e-4


def test_a_narrow_strip_underestimates_and_flat_wings_repair_it():
    sigma = 0.25
    K, Q, F, T, r = _strip(sigma, lo=80.0, hi=125.0, n=120)
    r_ = vs.replication_bracket(F, T, r, K, Q)
    assert r_["strike_variance"] < sigma ** 2 - 1e-3                                       # the omitted wings carry variance
    assert r_["tails"] > 0 and abs(r_["with_flat_wings"] - sigma ** 2) < 1.5e-4          # exact here because the world really is flat in the wings
    assert all(w == pytest.approx(sigma, rel=1e-3) for w in r_["wing_vols"])


def test_replication_matches_the_closed_form_of_a_levy_model_through_fourier_prices():
    from src.derivatives import fourier
    mer = levy.Merton(sigma=0.15, lam=0.6, mu_j=-0.08, sigma_j=0.12)
    T, F = 0.5, 100.0
    K = np.linspace(10.0, 600.0, 900)
    call = fourier.price(mer, F, K, T, call=True)
    put = call - (F - K)
    Q = np.where(K < F, put, call)
    exact = 2.0 * (mer.omega() - mer.cumulants()[0])
    got = vs.replication_bracket(F, T, 0.0, K, np.maximum(Q, 0.0))
    assert got["with_flat_wings"] == pytest.approx(exact, rel=6e-3)


def test_replication_validates_inputs():
    K, Q, F, T, r = _strip(0.2, n=50)
    for args in ((F, T, r, K[:3], Q[:3]), (F, -1.0, r, K, Q), (200000.0, T, r, K, Q), (F, T, r, K[::-1], Q[::-1]), (F, T, r, K, -Q)):
        with pytest.raises(ValueError):
            vs.replication_bracket(*args)


def test_vix_style_index_on_the_synthetic_market_matches_model_free_variance_of_its_own_surface():
    """The platform's CBOE-style index against the log-contract of the SSVI surface that generated the quotes (roughvol.model_free_total_variance), an independent route."""
    from src.derivatives import roughvol as rv
    from src.derivatives.volatility import _bracketing_expiries
    spec = sy.SyntheticMarketSpec(quote_noise=0.0, min_spread=0.01, spread_pct=0.0005)
    m = sy.generate_market(spec, n_days=6, seed=2, every=1)
    d = m.dates()[-1]
    ch = m.chain(d)
    front, nxt = _bracketing_expiries(ch, 30.0)
    from src.derivatives.surface import vix_style_index
    idx = vix_style_index(ch[ch["expiry"] == front], ch[ch["expiry"] == nxt], 30.0) / 100.0
    var = float(m.underlying.loc[d, "var"])
    surf = sy.surface_from_spec(spec, var, [float((front - d).days / 365.0), float((nxt - d).days / 365.0)])
    parts = []
    for e in (front, nxt):
        T = (e - d).days / 365.0
        parts.append((T, rv.model_free_total_variance(lambda k, t: surf.w(k, t), T)["total_variance"]))
    (t1, w1), (t2, w2) = parts
    t = 30.0 / 365.0
    truth = math.sqrt(((w1 * (t2 - t) / (t2 - t1)) + (w2 * (t - t1) / (t2 - t1))) / t)
    assert idx == pytest.approx(truth, rel=0.03)


# ------------------------------------------------------------------------------------------------------------ variance risk premium
def _world(seed, n=1600, premium=0.0, horizon=21):
    spec = sy.SyntheticMarketSpec()
    und = sy.simulate_underlying(spec, n, seed=seed)
    v = und["var"].to_numpy()
    k, th = spec.kappa_p, spec.theta_p
    # exact conditional expectation of the average variance over the next `horizon` days under P (the CIR mean), plus the premium: the implied variance of a world whose only mispricing is `premium`
    h = horizon / 252.0
    ev = th + (v - th) * (1 - math.exp(-k * h)) / (k * h)
    # jumps add their variance to the realised variance: add the exact expected jump variance per unit time
    jump_var = spec.jump_intensity * (spec.jump_mean ** 2 + spec.jump_std ** 2)
    return pd.Series(ev + jump_var + premium, index=und.index), und["spot"]


def test_har_forecast_is_point_in_time():
    _, spot = _world(1, 900)
    base = vs.har_forecast(spot, 21, min_train=200)
    cut = 600
    mod = spot.copy()
    rng = np.random.default_rng(0)
    mod.iloc[cut:] = mod.iloc[cut:] * np.exp(np.cumsum(0.05 * rng.standard_normal(len(mod) - cut)))        # rewrite the future
    other = vs.har_forecast(mod, 21, min_train=200)
    assert base.iloc[:cut].equals(other.iloc[:cut]) or np.allclose(base.iloc[:cut].fillna(-1), other.iloc[:cut].fillna(-1), atol=0)
    assert np.isfinite(base.iloc[400:]).all() and base.iloc[:200].isna().all()
    assert not np.allclose(base.iloc[cut + 10:].fillna(-1), other.iloc[cut + 10:].fillna(-1))              # (the rewrite is not a no-op)


def test_har_forecast_beats_the_unconditional_mean_on_a_persistent_variance_world():
    _, spot = _world(3, 2400)
    har = vs.har_forecast(spot, 21, min_train=300)
    tgt = vs.realised_forward(spot, 21)
    d = pd.concat([har, tgt], axis=1, keys=["f", "y"]).dropna()
    d = d.iloc[300:]
    mse_har = float(((d["f"] - d["y"]) ** 2).mean())
    mse_mean = float(((d["y"].expanding(100).mean().shift(21) - d["y"]) ** 2).dropna().mean())
    assert mse_har < mse_mean


def test_vrp_estimators_recover_a_known_premium_and_have_roughly_nominal_coverage():
    pi = 0.01
    hits, hits0, t0 = 0, 0, 0
    n = 30
    est = []
    for seed in range(n):
        iv, spot = _world(seed, 1500, premium=pi)
        r = vs.vrp_estimates(iv, spot, 21, min_train=250)["ex_post"]
        est.append(r["mean"])
        hits += int(abs(r["mean"] - pi) <= 1.96 * r["se"])
        iv0, _ = _world(seed, 1500, premium=0.0)
        r0 = vs.vrp_estimates(iv0, spot, 21, min_train=250)["ex_post"]
        t0 += int(abs(r0["t"]) > 1.96)
    lo, hi = vs.wilson(hits, n)
    assert np.mean(est) == pytest.approx(pi, abs=0.003)                                    # unbiased for the premium that was put in
    assert hi >= 0.9                                                                         # the HAC interval is not significantly over-confident ...
    assert lo > 0.65                                                                         # ... nor wildly: 95% nominal with overlapping 21-day windows and n = 1500 reaches about 80-95%
    assert t0 / n < 0.25                                                                     # the null world (premium 0) is rejected at 5% in at most a modest share of worlds (finite-sample HAC)


def test_vrp_ex_ante_uses_only_the_past_and_trailing_matches_its_definition():
    iv, spot = _world(5, 900, premium=0.0)
    full = vs.vrp_estimates(iv, spot, 21, min_train=200)
    assert set(full) >= {"ex_post", "ex_ante", "trailing", "short_variance_return_per_window", "horizon"}
    trail = (np.log(spot).diff() ** 2 * 252.0).rolling(21).mean()
    assert full["trailing"]["mean"] == pytest.approx((iv - trail).dropna().mean(), rel=1e-12)
    # the short-variance Sharpe is computed on non-overlapping windows
    assert full["short_variance_return_per_window"]["n"] == len((iv - vs.realised_forward(spot, 21)).dropna().iloc[::21])
    boot = vs.vrp_estimates(iv, spot, 21, n_boot=100, seed=1, min_train=200)["ex_post"]
    assert boot["ci95_bootstrap"][0] < boot["mean"] < boot["ci95_bootstrap"][1]


def test_hac_mean_matches_iid_standard_error_for_iid_data_and_widens_for_ar1():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(4000)
    assert vs.hac_mean(x)["se"] == pytest.approx(1 / math.sqrt(4000), rel=0.15)
    y = np.zeros(4000)
    for i in range(1, 4000):
        y[i] = 0.8 * y[i - 1] + rng.standard_normal()
    h = vs.hac_mean(y, lags=30)
    assert h["se"] > 2.0 * y.std() / math.sqrt(4000)                                      # theory for AR(1): sqrt((1 + phi)/(1 - phi)) = 3
    with pytest.raises(ValueError):
        vs.hac_mean(np.arange(5.0))


def test_wilson_interval():
    lo, hi = vs.wilson(50, 100)
    assert lo == pytest.approx(0.4038, abs=1e-3) and hi == pytest.approx(0.5962, abs=1e-3)
    assert vs.wilson(0, 10)[0] == 0.0 and vs.wilson(10, 10)[1] == 1.0
    with pytest.raises(ValueError):
        vs.wilson(1, 0)


# ------------------------------------------------------------------------------------------------- smile signals and strategies
@pytest.fixture(scope="module")
def market():
    spec = sy.SyntheticMarketSpec(quote_noise=0.002)
    return spec, sy.generate_market(spec, n_days=260, seed=3, every=2, warm=100)


def test_smile_signals_recover_the_generating_surface(market):
    spec, m = market
    d = m.dates()[-1]
    while d not in m._by_date:
        d -= pd.Timedelta(days=1)
    sig = vs.smile_signals(m.chain(d))
    var = float(m.underlying.loc[d, "var"])
    s30 = sy.surface_from_spec(spec, var, [30 / 365.0])
    s90 = sy.surface_from_spec(spec, var, [90 / 365.0])
    iv30 = float(np.sqrt(s30.w(0.0, 30 / 365.0) / (30 / 365.0)))
    iv90 = float(np.sqrt(s90.w(0.0, 90 / 365.0) / (90 / 365.0)))
    assert sig["atm_front"] == pytest.approx(iv30, abs=0.004) and sig["atm_back"] == pytest.approx(iv90, abs=0.004)
    kw = 0.67 * iv30 * math.sqrt(30 / 365.0)
    rr_true = float(np.sqrt(s30.w(kw, 30 / 365.0) / (30 / 365.0)) - np.sqrt(s30.w(-kw, 30 / 365.0) / (30 / 365.0)))
    assert sig["rr"] == pytest.approx(rr_true, abs=0.006) and sig["rr"] < 0                 # negative skew by construction (rho = -0.7)
    assert sig["term_slope"] == pytest.approx(sig["atm_back"] - sig["atm_front"])


def test_expanding_zscore_is_point_in_time():
    rng = np.random.default_rng(0)
    x = pd.Series(rng.standard_normal(300).cumsum())
    z = vs.expanding_zscore(x, 30)
    y = x.copy()
    y.iloc[200:] += 50.0
    z2 = vs.expanding_zscore(y, 30)
    assert np.allclose(z.iloc[:200].fillna(0), z2.iloc[:200].fillna(0), atol=0) and z.iloc[:30].isna().all()
    assert abs(z2.iloc[200]) > 3                                                          # the jump at 200 is judged against the past only


def test_signal_timed_strategy_is_point_in_time_and_trades_less_than_the_untimed_one():
    spec = sy.SyntheticMarketSpec()
    short = sy.generate_market(spec, n_days=200, seed=7, every=2, warm=100)
    long = sy.generate_market(spec, n_days=260, seed=7, every=2, warm=100)
    s_short, s_long = vs.SignalTimed(RiskReversal(), "rr", 0.0, 1, min_obs=20), vs.SignalTimed(RiskReversal(), "rr", 0.0, 1, min_obs=20)
    bt1 = OptionBacktester(vs.market_chains(short), short.underlying["spot"], 1e6)
    bt2 = OptionBacktester(vs.market_chains(long), long.underlying["spot"], 1e6)
    r1 = bt1.run(s_short)
    r2 = bt2.run(s_long)
    n = len(s_short.z_history)
    assert n > 40 and np.allclose(np.nan_to_num(s_short.z_history), np.nan_to_num(s_long.z_history[:n]), atol=1e-12)        # the signal on a date does not depend on later dates
    common = r1.equity.index
    assert np.allclose(r1.equity.to_numpy(), r2.equity.reindex(common).to_numpy(), atol=1e-6)                           # the whole path up to the cut is identical
    base = bt1.run(RiskReversal())
    assert len(r1.trades) <= len(base.trades)


def test_signal_timed_validates_arguments():
    with pytest.raises(ValueError):
        vs.SignalTimed(RiskReversal(), "nonsense")
    with pytest.raises(ValueError):
        vs.SignalTimed(RiskReversal(), "rr", direction=0)


def test_signal_predictiveness_finds_a_planted_mean_reversion_and_nothing_in_noise():
    rng = np.random.default_rng(4)
    n = 1500
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = 0.97 * x[t - 1] + rng.standard_normal() * 0.1
    s = pd.Series(x, index=pd.bdate_range("2015-01-01", periods=n))
    r = vs.signal_predictiveness(s, s, 10, min_obs=60)                                       # an AR(1) level mean-reverts: the forward CHANGE falls with the z-score
    assert r["slope"] < 0 and r["t"] < -3
    noise = pd.Series(rng.standard_normal(n), index=s.index)
    other = pd.Series(rng.standard_normal(n), index=s.index)
    r0 = vs.signal_predictiveness(noise, other.cumsum(), 10, min_obs=60)
    assert abs(r0["t"]) < 3.0
    with pytest.raises(ValueError):
        vs.signal_predictiveness(s.iloc[:40], s.iloc[:40], 10, min_obs=30)


# ------------------------------------------------------------------------------------------------------------------ dispersion
def test_dispersion_null_world_has_no_edge_and_a_premium_world_does():
    null = vs.dispersion_study(n_worlds=8, n_days=1050, implied_corr_premium=0.0, seed=1)
    prem = vs.dispersion_study(n_worlds=8, n_days=1050, implied_corr_premium=0.10, seed=1)
    assert abs(null["recovered_corr_premium"]) < 0.02
    assert abs(null["mean_before_cost"]) < 3.5 * null["se_before_cost"] + 1e-4
    assert prem["recovered_corr_premium"] == pytest.approx(0.10, abs=0.02)
    assert prem["mean_before_cost"] > 0 and prem["mean_before_cost"] > 5 * prem["se_before_cost"]
    assert prem["share_significant_5pct_one_sided"] >= 0.75 and null["share_significant_5pct_one_sided"] <= 0.5
    assert prem["mean_after_cost"] < prem["mean_before_cost"]                                    # costs always reduce the P&L


# ------------------------------------------------------------------------------------------------------------ cross-asset volatility
def _var1(A, Sigma, n, seed):
    rng = np.random.default_rng(seed)
    m = len(A)
    L = np.linalg.cholesky(Sigma)
    Y = np.zeros((n, m))
    for t in range(1, n):
        Y[t] = A @ Y[t - 1] + L @ rng.standard_normal(m)
    return Y


def test_var_fit_recovers_coefficients_and_fevd_matches_the_horizon_one_closed_form():
    A = np.array([[0.5, 0.2], [0.0, 0.4]])
    S = np.array([[1.0, 0.3], [0.3, 1.5]])
    Y = _var1(A, S, 6000, 1)
    fit = vs.fit_var(Y, 1)
    assert np.allclose(fit["A"][0], A, atol=0.04) and np.allclose(fit["Sigma"], S, atol=0.1)
    th = vs.generalized_fevd([A], S, 1)                                                   # H = 1: Psi_0 = I, theta_ij = (sigma_ij^2 / sigma_jj) / sigma_ii, then row-normalised
    raw = np.array([[S[i, j] ** 2 / S[j, j] / S[i, i] for j in range(2)] for i in range(2)])
    assert np.allclose(th, raw / raw.sum(axis=1, keepdims=True), atol=1e-12)
    assert np.allclose(th.sum(axis=1), 1.0)


def test_connectedness_is_near_zero_for_independent_series_and_large_for_a_coupled_system():
    Yi = _var1(np.diag([0.6, 0.5, 0.4]), np.eye(3), 3000, 2)
    ind = vs.connectedness(pd.DataFrame(Yi, columns=list("abc")), p=1, H=10, n_boot=60, seed=1)
    assert ind["total"] < 8.0 and ind["total_ci95"][1] < 8.0 and ind["total_ci95"][0] >= ind["total"] - 1e-9        # the bootstrap of a non-negative statistic sits above a near-zero estimate
    A = np.array([[0.4, 0.4, 0.0], [0.0, 0.4, 0.4], [0.4, 0.0, 0.4]])
    Yc = _var1(A, np.eye(3), 3000, 3)
    cou = vs.connectedness(pd.DataFrame(Yc, columns=list("abc")), p=1, H=10)
    theory = vs.generalized_fevd([A], np.eye(3), 10)
    assert cou["total"] == pytest.approx(100.0 * (theory.sum() - np.trace(theory)) / 3, abs=3.0) and cou["total"] > 20.0
    assert abs(sum(cou["net"])) < 1e-8                                # net transmission sums to zero by construction


def test_lead_lag_detects_a_planted_lead_and_the_bootstrap_band_covers_noise():
    rng = np.random.default_rng(6)
    n = 1500
    x = rng.standard_normal(n)
    y = np.r_[np.zeros(3), x[:-3]] * 0.7 + 0.7 * rng.standard_normal(n)                    # y_t = 0.7 x_{t-3} + noise: x leads by 3
    lx = pd.Series(x.cumsum() * 0.0 + x)
    r = vs.lead_lag(pd.Series(x), pd.Series(y), 8, n_boot=0, differences=False)
    assert r["peak_lag"] == 3 and r["corr"][8 + 3] > 0.4
    noise = vs.lead_lag(pd.Series(rng.standard_normal(n)), pd.Series(rng.standard_normal(n)), 8, n_boot=150, seed=1, differences=False)
    assert len(noise["significant_lags"]) <= 3                                             # at most a few of 17 lags at the 5% level by chance
    assert 3 in vs.lead_lag(pd.Series(x), pd.Series(y), 8, n_boot=150, seed=1, differences=False)["significant_lags"]
    with pytest.raises(ValueError):
        vs.lead_lag(pd.Series(x[:20]), pd.Series(y[:20]), 8)


def test_vol_panel_is_point_in_time():
    rng = np.random.default_rng(0)
    ret = pd.DataFrame(0.01 * rng.standard_normal((300, 3)), columns=list("abc"))
    base = vs.vol_panel(ret, 21)
    ret2 = ret.copy()
    ret2.iloc[200:] *= 5
    assert np.allclose(base.iloc[:200].fillna(0), vs.vol_panel(ret2, 21).iloc[:200].fillna(0), atol=0)
    assert np.allclose(np.exp(base.iloc[50]), ret.iloc[30:51].std(ddof=1) * math.sqrt(252))
