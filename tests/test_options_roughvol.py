"""Forward variance, rough Bergomi, rough Heston, volatility of volatility (MASTER_SPEC S16.0.07 - S16.0.10).

Independent references: closed-form Heston and Merton variance-swap strikes, the Heston characteristic function of ``levy.Heston`` (alpha = 1 limit of the rough Heston Riccati equation), direct
numerical quadrature of the Volterra covariance, the closed form ``E_{1/2}(-x) = e^{x^2} erfc(x)`` of the Mittag-Leffler function, ``pricing.sabr_vol`` (Hagan) for the smile inversion, exact
fractional Brownian motion for the Hurst estimator, and an independent plain Euler simulation of the lognormal stochastic-volatility model for the H = 1/2 rough Bergomi limit."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import integrate, special

from src.derivatives import fourier, levy
from src.derivatives import roughvol as rv
from src.derivatives.pricing import bsm_price, sabr_vol
from src.derivatives.surface import ssvi_total_variance


# ------------------------------------------------------------------------------------------------------------ forward variance
def test_model_free_total_variance_of_a_flat_surface_and_of_heston():
    sig, T = 0.25, 0.75
    r = rv.model_free_total_variance(lambda k, t: sig ** 2 * t + 0 * np.asarray(k, float), T)
    assert r["total_variance"] == pytest.approx(sig ** 2 * T, rel=2e-5)
    assert r["truncation_bound"] >= r["total_variance"]
    he = levy.Heston(v0=0.04, kappa=2.0, theta=0.05, xi=0.5, rho=-0.7)
    T = 0.5
    k = np.linspace(-2.5, 2.5, 801)
    ivs = fourier.implied_vols(he, 1.0, np.exp(k), T)
    ok = np.isfinite(ivs)
    got = rv.model_free_total_variance(lambda kk, tt: np.interp(kk, k[ok], ivs[ok] ** 2 * T), T, k_half_width=2.5, n=2001)
    exact = T * (0.05 + (0.04 - 0.05) * (1 - math.exp(-2.0 * T)) / (2.0 * T))              # E[int v]/1 for Heston
    assert got["total_variance"] == pytest.approx(exact, rel=2e-4)
    assert got["total_variance"] <= got["truncation_bound"] <= got["total_variance"] * 1.001


def test_model_free_total_variance_of_a_levy_model_is_two_times_omega_minus_first_cumulant():
    """Independent closed form: for ANY Levy model ``-2 E ln(S_T/F) = 2 T (omega - k1)``; Merton: sigma^2 + 2 lam (e^{m + d^2/2} - 1 - m) per unit time."""
    mer = levy.Merton(sigma=0.15, lam=0.6, mu_j=-0.08, sigma_j=0.12)
    lam, m, d, s = 0.6, -0.08, 0.12, 0.15
    exact_rate = s ** 2 + 2 * lam * (math.exp(m + 0.5 * d * d) - 1.0 - m)
    k1 = mer.cumulants()[0]
    assert 2.0 * (mer.omega() - k1) == pytest.approx(exact_rate, rel=1e-10)
    T = 0.5
    k = np.linspace(-3.0, 3.0, 1201)
    ivs = fourier.implied_vols(mer, 1.0, np.exp(k), T)
    ok = np.isfinite(ivs)
    got = rv.model_free_total_variance(lambda kk, tt: np.interp(kk, k[ok], ivs[ok] ** 2 * T), T, k_half_width=3.0, n=2401)
    assert got["total_variance"] == pytest.approx(exact_rate * T, rel=2e-3)


def test_forward_variance_curve_recovers_heston_and_flags_calendar_arbitrage():
    v0, kappa, theta = 0.04, 2.0, 0.05
    T = np.array([0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0])
    W = T * theta + (v0 - theta) * (1 - np.exp(-kappa * T)) / kappa
    c = rv.forward_variance_curve(T, W)
    t = np.linspace(0.12, 1.9, 40)
    assert np.allclose(c["xi0"](t), theta + (v0 - theta) * np.exp(-kappa * t), atol=5e-4)
    assert not c["repaired"] and c["negative_intervals"] == []
    bad = rv.forward_variance_curve([0.25, 0.5, 1.0], [0.02, 0.05, 0.04])               # total variance falls from 0.5 to 1.0
    assert bad["repaired"] and bad["negative_intervals"][0]["from"] == 0.5 and bad["negative_intervals"][0]["forward_variance"] < 0
    assert np.all(bad["xi0"](np.linspace(0.01, 1.2, 50)) >= -1e-12)                     # the repaired curve is usable


@pytest.mark.parametrize("T,W", [([1.0], [0.04]), ([1.0, 0.5], [0.04, 0.02]), ([0.5, 1.0], [0.04, -0.01]), ([0.5, 1.0], [0.04, float("nan")])])
def test_forward_variance_curve_refuses_bad_inputs(T, W):
    with pytest.raises(ValueError):
        rv.forward_variance_curve(T, W)


# ------------------------------------------------------------------------------------------------------------------ rough Bergomi
@pytest.mark.parametrize("H", [0.07, 0.2, 0.5, 0.8])
def test_volterra_covariance_matches_numerical_quadrature(H):
    a = H - 0.5
    for s, t in ((0.1, 0.9), (0.3, 0.8), (0.5, 0.52)):
        q = integrate.quad(lambda u: 2 * H * (s - u) ** a * (t - u) ** a, 0, s, limit=400)[0]
        assert float(rv.volterra_cov(s, t, H)) == pytest.approx(q, rel=1e-7)
        assert float(rv.volterra_cov(t, s, H)) == pytest.approx(q, rel=1e-7)           # symmetric
    assert float(rv.volterra_cov(0.7, 0.7, H)) == pytest.approx(0.7 ** (2 * H), rel=1e-12)
    q = integrate.quad(lambda u: math.sqrt(2 * H) * (0.6 - u) ** a, 0, 0.4)[0]           # Cov(W~_t, W_s) for s < t
    assert float(rv.volterra_w_cov(0.6, 0.4, H)) == pytest.approx(q, rel=1e-9)


def test_simulation_reproduces_the_covariance_and_E_V_equals_xi0():
    rb = rv.RoughBergomi(0.1, 1.5, -0.7, 0.04)
    sim = rb.simulate(1.0, 50, 200_000, seed=3)
    # the log-variance process: E V_t = xi0(t) up to the Monte Carlo error (V is lognormal with a heavy right tail for eta = 1.5: allow 3 standard errors)
    V_t = sim["mean_V"]
    se = 0.04 * np.sqrt(np.exp(1.5 ** 2 * sim["grid"][1:] ** 0.2) - 1.0) / math.sqrt(200_000)
    assert np.all(np.abs(V_t[1:] - 0.04) < 4 * se + 1e-5)
    # E int V dt = int xi0 (the variance-swap fair value of the model, an identity of the construction)
    assert sim["int_v"][:, -1].mean() == pytest.approx(0.04 * 1.0, rel=0.01)
    # exact joint covariance: sample covariance of (x) is not tested directly; the Cholesky factor reproduces the matrix to round-off
    grid = sim["grid"]
    L = rb._chol(grid)
    m = len(grid) - 1
    t = grid[1:]
    cov = np.zeros((2 * m, 2 * m))
    cov[:m, :m] = rv.volterra_cov(t[:, None], t[None, :], 0.1)
    cov[m:, m:] = np.minimum(t[:, None], t[None, :])
    cov[:m, m:] = rv.volterra_w_cov(t[:, None], t[None, :], 0.1)
    cov[m:, :m] = cov[:m, m:].T
    assert np.max(np.abs(L @ L.T - cov)) < 1e-9


def test_rbergomi_with_zero_vol_of_vol_is_black_scholes_with_the_integrated_forward_variance():
    xi0 = lambda t: 0.04 + 0.04 * np.asarray(t, float)         # noqa: E731  (an upward sloping forward variance curve)
    rb = rv.RoughBergomi(0.1, 1e-6, -0.6, xi0)
    T = 0.5
    total = 0.04 * T + 0.02 * T * T
    r = rb.price(np.array([0.9, 1.0, 1.1]), T, n_steps=50, n_paths=40_000, seed=5)
    bs = np.array([float(bsm_price(1.0, K, 1.0, 0.0, 0.0, math.sqrt(total), True)) for K in (0.9, 1.0, 1.1)])
    # discretisation: the left-point rule integrates a linear curve with an O(dt) bias of 0.5% of the total; plus Monte Carlo error
    assert np.all(np.abs(r["price"] - bs) < 5 * r["se"] + 4e-4)


def test_rbergomi_H_half_matches_an_independent_euler_simulation_of_the_lognormal_sv_model():
    """H = 1/2: W~ = W and V_t = xi0 exp(eta W_t - eta^2 t / 2), the classical lognormal-variance model; the reference is a plain Euler simulation of the 2-d SDE that uses different random numbers."""
    eta, rho, xi0, T = 1.2, -0.6, 0.04, 0.5
    rb = rv.RoughBergomi(0.5, eta, rho, xi0)
    K = np.array([0.9, 1.0, 1.1])
    r = rb.price(K, T, n_steps=100, n_paths=200_000, seed=11)
    n, m = 400_000, 200
    dt = T / m
    rng = np.random.default_rng(1234)
    S = np.zeros(n)
    lnv = np.full(n, math.log(xi0))
    for _ in range(m):
        zw, zp = rng.standard_normal(n), rng.standard_normal(n)
        v = np.exp(lnv)
        S += -0.5 * v * dt + np.sqrt(v * dt) * (rho * zw + math.sqrt(1 - rho ** 2) * zp)
        lnv += eta * math.sqrt(dt) * zw - 0.5 * eta ** 2 * dt
    ST = np.exp(S)
    ref = np.array([np.maximum(ST - k, 0).mean() for k in K])
    ref_se = np.array([np.maximum(ST - k, 0).std() / math.sqrt(n) for k in K])
    assert np.all(np.abs(r["price"] - ref) < 4 * np.hypot(r["se"], ref_se) + 5e-4)


def test_conditional_monte_carlo_agrees_with_plain_path_simulation_and_has_lower_variance():
    rb = rv.RoughBergomi(0.1, 1.2, -0.8, 0.04)
    sim = rb.simulate(0.5, 60, 100_000, seed=21)
    cond = rb.price_from(sim, 60, [1.0], call=True)
    # plain MC of the same paths: add the independent Brownian motion explicitly
    rng = np.random.default_rng(22)
    v = (1 - rb.rho ** 2) * sim["int_v"][:, 60]
    ST = np.exp(sim["x"][:, 60] - sim["x"][:, 60].mean() * 0) * 1.0
    ST = ST / ST.mean() * np.exp(-0.5 * v + np.sqrt(v) * rng.standard_normal(v.size))
    ST = ST / ST.mean()
    plain = np.maximum(ST - 1.0, 0)
    assert abs(cond["price"][0] - plain.mean()) < 4 * math.hypot(cond["se"][0], plain.std() / math.sqrt(plain.size))
    assert cond["se"][0] < 0.85 * plain.std() / math.sqrt(plain.size)            # conditioning on the path removes the independent Brownian noise (about 30% less error here)


def test_atm_skew_scales_like_T_to_the_H_minus_half_for_rough_and_is_flat_for_H_half():
    out = {}
    for H in (0.1, 0.5):
        rb = rv.RoughBergomi(H, 1.5, -0.7, 0.04)
        sim = rb.simulate(0.5, 100, 150_000, seed=1)
        out[H] = rv.atm_skew_term_structure(sim, rb, [10, 20, 40, 60, 80, 100])["loglog_slope"]
    assert out[0.1] == pytest.approx(0.1 - 0.5, abs=0.12)             # observed about -0.36 against the theoretical -0.4 (finite-T and discretisation effects)
    assert abs(out[0.5]) < 0.1
    assert out[0.1] < out[0.5] - 0.25


def test_rbergomi_is_reproducible_and_validates_inputs():
    rb = rv.RoughBergomi(0.2, 1.0, -0.5, 0.04)
    a = rb.price([1.0], 0.25, n_steps=20, n_paths=2000, seed=4)["price"]
    b = rb.price([1.0], 0.25, n_steps=20, n_paths=2000, seed=4)["price"]
    c = rb.price([1.0], 0.25, n_steps=20, n_paths=2000, seed=5)["price"]
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    for bad in (dict(H=0.0, eta=1, rho=0), dict(H=1.0, eta=1, rho=0), dict(H=0.1, eta=-1, rho=0), dict(H=0.1, eta=1, rho=1.0)):
        with pytest.raises(ValueError):
            rv.RoughBergomi(bad["H"], bad["eta"], bad["rho"], 0.04)
    with pytest.raises(ValueError):
        rv.RoughBergomi(0.1, 1, 0, -0.04)
    with pytest.raises(ValueError):
        rb.simulate(-1.0, 20, 100)
    with pytest.raises(ValueError):
        rb.simulate(1.0, 5000, 100)
    with pytest.raises(ValueError):
        rv.RoughBergomi(0.1, 1, 0, lambda t: -np.ones_like(np.asarray(t, float))).simulate(1.0, 10, 100)


# ------------------------------------------------------------------------------------------------------------------ rough Heston
def test_mittag_leffler_closed_forms():
    x = np.array([0.0, 0.3, 1.0, 3.0, 8.0])
    assert np.allclose(rv.mittag_leffler(1.0, -x), np.exp(-x), atol=1e-12)
    assert np.allclose(rv.mittag_leffler(0.5, -x), np.exp(x ** 2) * special.erfc(x), atol=1e-8)       # E_{1/2}(-x) = e^{x^2} erfc(x)
    big = np.array([20.0, 40.0])
    assert np.allclose(rv.mittag_leffler(0.5, -big), special.erfcx(big), rtol=2e-3)       # asymptotic branch; erfcx(x) = e^{x^2} erfc(x) = E_{1/2}(-x)


def test_rough_heston_with_alpha_one_is_heston():
    rh = rv.RoughHeston(0.04, 2.0, 0.05, 0.5, -0.7, 0.5)
    he = levy.Heston(v0=0.04, kappa=2.0, theta=0.05, xi=0.5, rho=-0.7)
    a = np.array([0.3, 1.0, 3.0, 8.0]) - 0.5j
    err = [np.max(np.abs(rh.cf(a, 1.0, n) - he.cf_centered(a, 1.0))) for n in (50, 100, 200)]
    assert err[2] < 2e-5 and err[0] > err[1] > err[2]
    assert err[0] / err[1] == pytest.approx(4.0, rel=0.35)               # second-order convergence of the scheme in the smooth case
    K = np.array([0.8, 0.9, 1.0, 1.1, 1.3])
    assert np.allclose(rh.call_prices(K, 1.0, n_steps=200), fourier.price(he, 1.0, K, 1.0, call=True), atol=2e-5)


@pytest.mark.parametrize("H", [0.1, 0.3, 0.5])
def test_rough_heston_is_a_martingale_and_cf_is_a_cf(H):
    rh = rv.RoughHeston(0.04, 1.5, 0.06, 0.4, -0.7, H)
    assert abs(rh.cf(np.array([-1j]), 1.0, 100)[0] - 1.0) < 1e-12              # E S_T = F: h(-i) = 0 exactly
    u = np.linspace(0.1, 20, 15)
    assert np.all(np.abs(rh.cf(u, 0.5, 200)) <= 1.0 + 1e-9)                  # |phi(u)| <= 1
    assert np.allclose(rh.cf(-u, 0.5, 200), np.conj(rh.cf(u, 0.5, 200)), atol=1e-12)    # Hermitian symmetry


def test_rough_heston_mean_variance_agrees_with_the_riccati_solution_through_E_log_S():
    """Two independent routes to ``E[ln(S_T/F)] = -1/2 int_0^T E V_t dt``: the Mittag-Leffler mean and the derivative at 0 of the Riccati characteristic function."""
    for H in (0.1, 0.3):
        rh = rv.RoughHeston(0.04, 1.5, 0.06, 0.4, -0.7, H)
        T, eps = 1.0, 1e-3
        ph = rh.cf(np.array([eps, -eps]), T, 400)
        EX = ((np.log(ph[0]) - np.log(ph[1])) / (2j * eps)).real
        tt = np.linspace(0, T, 4001)
        assert EX == pytest.approx(-0.5 * np.trapezoid(rh.mean_variance(tt), tt), abs=2e-6)
    rh = rv.RoughHeston(0.04, 1.5, 0.06, 0.4, -0.7, 0.1)
    m = rh.mean_variance(np.array([0.0, 1e-6, 5.0]))
    assert m[0] == pytest.approx(0.04) and abs(m[1] - 0.04) < 1e-3 and 0.04 < m[2] < 0.06 + 1e-9        # starts at v0 and relaxes to theta


def test_rough_heston_adams_scheme_converges_and_the_zero_vol_of_vol_limit_is_black_scholes():
    rh = rv.RoughHeston(0.04, 1.5, 0.06, 0.4, -0.7, 0.1)
    K = np.array([0.9, 1.0, 1.1])
    c = [rh.call_prices(K, 0.5, n_steps=n) for n in (100, 200, 400, 800)]
    d = [np.max(np.abs(c[i] - c[-1])) for i in range(3)]
    assert d[0] > d[1] > d[2] and d[2] < 3e-4
    # nu -> 0: deterministic variance with mean m(t): Black-Scholes with total variance int m
    rz = rv.RoughHeston(0.04, 1.5, 0.06, 1e-5, -0.7, 0.1)
    T = 0.5
    tt = np.linspace(0, T, 4001)
    total = float(np.trapezoid(rz.mean_variance(tt), tt))
    bs = np.array([float(bsm_price(1.0, k, 1.0, 0.0, 0.0, math.sqrt(total / 1.0), True)) for k in K])
    bs = np.array([float(bsm_price(1.0, k, T, 0.0, 0.0, math.sqrt(total / T), True)) for k in K])
    assert np.allclose(rz.call_prices(K, T, n_steps=200), bs, atol=2e-5)


def test_rough_heston_put_call_parity_and_no_arbitrage_of_the_prices():
    rh = rv.RoughHeston(0.04, 1.5, 0.06, 0.4, -0.7, 0.1)
    K = np.linspace(0.7, 1.4, 15)
    c = rh.call_prices(K, 0.5, n_steps=200)
    assert np.all(c >= np.maximum(1 - K, 0) - 1e-6) and np.all(np.diff(c) < 0)
    second = np.diff(c, 2) / np.diff(K)[:-1] ** 2
    assert np.all(second > -1e-3)                                           # convex in the strike (a positive density)


def test_rough_heston_has_a_steeper_short_maturity_skew_than_the_smooth_model():
    k = np.array([-0.04, 0.04])
    K = np.exp(k)
    out = {}
    for H in (0.1, 0.5):
        rh = rv.RoughHeston(0.04, 1.0, 0.04, 0.35, -0.7, H)
        sk = []
        for T in (0.25, 1.0):
            iv = rh.implied_vols(K, T, n_steps=400, n_u=240, u_max=200.0)
            sk.append(abs((iv[1] - iv[0]) / 0.08))
        out[H] = sk[0] / sk[1]
    assert out[0.1] > 1.4 * out[0.5]                                       # observed 2.21 against 1.30 (theory: 4^0.4 = 1.74 against 1)                                       # the skew term structure explodes faster as T -> 0 for rough volatility


def test_rough_heston_validates_inputs():
    for args in ((0.0, 1, 0.04, 0.4, -0.5, 0.1), (0.04, -1, 0.04, 0.4, -0.5, 0.1), (0.04, 1, 0.04, 0.0, -0.5, 0.1), (0.04, 1, 0.04, 0.4, 1.0, 0.1), (0.04, 1, 0.04, 0.4, -0.5, 0.0), (0.04, 1, 0.04, 0.4, -0.5, 0.6)):
        with pytest.raises(ValueError):
            rv.RoughHeston(*args)


# --------------------------------------------------------------------------------------------------------- vol of vol (implied)
def test_smile_expansion_inverts_hagans_formula_for_beta_one():
    alpha, nu, rho = 0.2, 0.8, -0.5
    kk = np.linspace(-0.1, 0.1, 21)
    iv = np.array([sabr_vol(1.0, math.exp(x), 1e-4, alpha, 1.0, rho, nu) for x in kk])
    r = rv.vol_of_vol_from_smile(kk, iv, window=0.1)
    assert r["valid"] and r["vol_of_vol"] == pytest.approx(nu, rel=0.02) and r["rho"] == pytest.approx(rho, abs=0.02) and r["atm_vol"] == pytest.approx(alpha, rel=1e-3)
    assert r["skew"] == pytest.approx(rho * nu / 2, rel=0.05)           # the cubic term of the smile biases the quadratic fit's slope by about 3%


def test_smile_inversion_on_heston_gives_the_short_maturity_skew_and_a_model_dependent_vol_of_vol():
    he = levy.Heston(v0=0.04, kappa=2.0, theta=0.05, xi=0.5, rho=-0.7)
    kk = np.linspace(-0.1, 0.1, 21)
    iv = fourier.implied_vols(he, 1.0, np.exp(kk), 0.05)
    r = rv.vol_of_vol_from_smile(kk, iv, window=0.1)
    assert r["skew"] == pytest.approx(-0.7 * 0.5 / (4 * math.sqrt(0.04)), rel=0.15)        # small-time Heston skew rho xi / (4 sqrt(v0)) (to the O(T) accuracy)
    assert 0.7 < r["vol_of_vol"] < 1.4 and r["valid"]
    assert r["vol_of_vol"] < 0.5 / (2 * math.sqrt(0.04))             # the lognormal-SV equivalent vol-of-vol is BELOW xi/(2 sqrt(v0)): the curvature of Heston differs from the lognormal model (a documented model dependence)


def test_smile_inversion_refuses_too_few_points_and_flags_an_invalid_smile():
    with pytest.raises(ValueError):
        rv.vol_of_vol_from_smile([0.0, 0.01], [0.2, 0.2])
    kk = np.linspace(-0.1, 0.1, 21)
    r = rv.vol_of_vol_from_smile(kk, 0.2 - 3.0 * kk ** 2, window=0.1)       # a frowning smile: negative curvature, nu^2 < 0
    assert not r["valid"]


# ---------------------------------------------------------------------------------------------------------- vol of vol (realised)
def _ou_returns(nu_annual, n_days, seed, kappa_annual=4.0, base=0.01):
    rng = np.random.default_rng(seed)
    dt = 1 / 252
    x = np.zeros(n_days)
    for t in range(1, n_days):
        x[t] = x[t - 1] * (1 - kappa_annual * dt) + nu_annual * math.sqrt(dt) * rng.standard_normal()
    sig = base * np.exp(x)
    return sig * rng.standard_normal(n_days), sig


def test_realised_vol_of_vol_removes_the_sampling_noise_of_squared_returns():
    nu, w = 1.2, 21
    ret, sig = _ou_returns(nu, 252 * 150, seed=3)
    rv21 = np.convolve(ret ** 2, np.ones(w) / w, mode="valid")
    est = rv.realised_vol_of_vol(rv21, w, n_boot=200, seed=1)
    # the log-variance moves at 2 nu (variance = sigma^2): vol-of-vol OF VARIANCE is 2 nu; naive is biased up by the noise
    assert est["naive"] > est["vol_of_vol"]
    assert est["vol_of_vol"] == pytest.approx(2 * nu, rel=0.15)           # residual bias: mean reversion within a window
    assert est["ci95"][0] < est["vol_of_vol"] < est["ci95"][1]


def test_realised_vol_of_vol_is_zero_for_constant_volatility_after_the_noise_correction():
    rng = np.random.default_rng(8)
    ret = 0.01 * rng.standard_normal(252 * 40)
    rv21 = np.convolve(ret ** 2, np.ones(21) / 21, mode="valid")
    est = rv.realised_vol_of_vol(rv21, 21)
    assert est["naive"] > 1.0 and est["vol_of_vol"] < 0.35 * est["naive"]       # without the correction a constant-volatility world appears to have vol-of-vol above 1
    with pytest.raises(ValueError):
        rv.realised_vol_of_vol(rv21[:50], 21)
    with pytest.raises(ValueError):
        rv.realised_vol_of_vol(-rv21, 21)


@pytest.mark.parametrize("H", [0.1, 0.3, 0.5])
def test_hurst_estimator_recovers_exact_fractional_brownian_motion(H):
    est = [rv.estimate_hurst(rv.simulate_fbm(H, 1500, seed=s))["H"] for s in range(4)]
    assert np.mean(est) == pytest.approx(H, abs=0.04)


def test_hurst_estimate_collapses_towards_zero_when_the_log_volatility_proxy_is_noisy():
    x = rv.simulate_fbm(0.3, 1500, seed=2)
    clean = rv.estimate_hurst(x)["H"]
    noisy = rv.estimate_hurst(x + 2.0 * np.random.default_rng(0).standard_normal(x.size))["H"]
    assert clean == pytest.approx(0.3, abs=0.05) and noisy < 0.5 * clean                # the known artefact: roughness is manufactured by measurement noise
    with pytest.raises(ValueError):
        rv.estimate_hurst(np.arange(10.0))
    with pytest.raises(ValueError):
        rv.simulate_fbm(1.2, 100)
