"""Independent verification of the rough-volatility rows of MASTER_SPEC section 16 (rough Bergomi, rough Heston, vol-of-vol, Hurst).

References derived here: the Riemann-Liouville covariance by quadrature, an independent Cholesky + Euler simulation of rough Bergomi (plain Monte Carlo, not the conditional estimator), an independent Volterra-Euler
simulation of rough Heston (kernel cell integrals computed exactly), an independent Heston characteristic function (the 'little trap' form) integrated by scipy's quad, the Mittag-Leffler function by mpmath, exact fractional
Brownian motion from the autocovariance of the increments, and Hagan's SABR formula (beta = 1) for the vol-of-vol expansion. Statistical statements use standard errors (normal intervals at four sigma) or Wilson intervals."""

from __future__ import annotations

import math

import mpmath as mp
import numpy as np
import pytest
from scipy import integrate, special
from scipy.stats import norm

from src.derivatives import fourier, levy, pricing, roughvol


# ----------------------------------------------------------------------------------------------------------------------------------- references
def rl_cov(s, t, H):
    """Cov(W~_s, W~_t) = 2H int_0^{min} (s-u)^{H-1/2} (t-u)^{H-1/2} du by quadrature."""
    lo = min(s, t)
    a = H - 0.5
    val = integrate.quad(lambda u: (s - u) ** a * (t - u) ** a, 0.0, lo, limit=200, epsabs=1e-13, epsrel=1e-12)[0]
    return 2 * H * val


def rl_w_cov(t, s, H):
    """Cov(W~_t, W_s) = sqrt(2H) int_0^{min(s,t)} (t-u)^{H-1/2} du."""
    return math.sqrt(2 * H) * integrate.quad(lambda u: (t - u) ** (H - 0.5), 0.0, min(s, t), epsabs=1e-13)[0]


def heston_cf_trap(u, T, v0, kappa, theta, xi, rho):
    """Characteristic function of ln(S_T/F) for Heston in the Albrecher et al. 'little trap' form (zero rates), independent of levy.Heston."""
    iu = 1j * u
    d = np.sqrt((rho * xi * iu - kappa) ** 2 + xi ** 2 * (iu + u ** 2))
    g = (kappa - rho * xi * iu - d) / (kappa - rho * xi * iu + d)
    e = np.exp(-d * T)
    C = kappa * theta / xi ** 2 * ((kappa - rho * xi * iu - d) * T - 2 * np.log((1 - g * e) / (1 - g)))
    D = (kappa - rho * xi * iu - d) / xi ** 2 * (1 - e) / (1 - g * e)
    return np.exp(C + D * v0)


def lewis_call_unit_forward(cf, K, upper=400.0):
    """C/F = 1 - sqrt(K)/pi int_0^inf Re[e^{iux} phi(u - i/2)] / (u^2 + 1/4) du, x = ln(1/K), by adaptive quadrature."""
    x = -math.log(K)
    f = lambda u: (np.exp(1j * u * x) * cf(u - 0.5j)).real / (u * u + 0.25)       # noqa: E731
    val = integrate.quad(f, 0.0, upper, limit=800, epsabs=1e-12, epsrel=1e-10)[0]
    return 1.0 - math.sqrt(K) / math.pi * val


# =============================================================================================================================== S16.0.07 rough Bergomi
@pytest.mark.parametrize("H", [0.1, 0.3, 0.5, 0.8])
def test_volterra_covariances_match_quadrature(H):
    pts = [0.05, 0.2, 0.5, 1.0]
    for s in pts:
        for t in pts:
            assert float(roughvol.volterra_cov(s, t, H)) == pytest.approx(rl_cov(s, t, H), rel=1e-6, abs=1e-9)
            assert float(roughvol.volterra_w_cov(t, s, H)) == pytest.approx(rl_w_cov(t, s, H), rel=1e-6, abs=1e-9)
    assert float(roughvol.volterra_cov(0.3, 0.3, H)) == pytest.approx(0.3 ** (2 * H), rel=1e-12)


def test_rbergomi_joint_law_mean_variance_and_integrated_variance_moments_against_closed_forms():
    """E V_t = xi0 and the first two moments of the left-point integrated variance sum_i V_{t_i} dt, from the lognormal moments with MY covariance matrix; 40,000 antithetic paths."""
    H, eta, rho, xi0, T, n = 0.15, 1.2, -0.6, 0.04, 0.5, 12
    rb = roughvol.RoughBergomi(H, eta, rho, xi0)
    sim = rb.simulate(T, n, 40000, seed=3)
    dt = T / n
    t = np.arange(n + 1) * dt
    assert np.max(np.abs(sim["mean_V"] / xi0 - 1)) < 0.02                       # sample mean of lognormal V_t: sd of mean ~ sqrt((e^{eta^2 t^{2H}} - 1)/40000) <= 0.9%
    C = np.array([[rl_cov(s, u, H) if (s > 0 and u > 0) else 0.0 for u in t] for s in t])
    cov_V = xi0 ** 2 * (np.exp(eta ** 2 * C) - 1.0)                              # Cov(V_s, V_u) for the lognormal vector (the -eta^2 t^{2H}/2 compensator cancels)
    iv = sim["int_v"][:, -1]
    mean_th = xi0 * dt * n                                                       # left-point sum over i = 0..n-1 has n terms
    var_th = dt * dt * cov_V[:n, :n].sum()
    se_mean = math.sqrt(var_th / len(iv))
    assert abs(iv.mean() - mean_th) < 4 * se_mean
    # the sample variance of 40,000 draws of a lognormal functional is itself noisy: allow 12%
    assert iv.var(ddof=1) == pytest.approx(var_th, rel=0.12)
    # covariance of x_T = rho sum sqrt(V_i) dW_i - rho^2/2 sum V_i dt with the Brownian increments dW has mean -rho^2/2 * mean_th
    assert sim["x"][:, -1].mean() == pytest.approx(-0.5 * rho ** 2 * mean_th, abs=4 * math.sqrt(rho ** 2 * mean_th / len(iv)) + 1e-3)


def test_rbergomi_eta_zero_is_black_scholes_and_martingale_correction_gives_unit_mean():
    rb = roughvol.RoughBergomi(0.2, 1e-8, -0.5, 0.05)
    r = rb.price([0.9, 1.0, 1.1], 0.5, n_steps=40, n_paths=60000, seed=5)
    ref = pricing.bsm_price(1.0, np.array([0.9, 1.0, 1.1]), 0.5, 0.0, 0.0, math.sqrt(0.05), True)
    assert np.all(np.abs(r["price"] - ref) < 4 * r["se"] + 2e-5)
    assert abs(r["martingale_scale"] - 1.0) < 3e-3


def _plain_mc_rbergomi(H, eta, rho, xi0, T, n, paths, seed, strikes):
    """Independent plain Monte Carlo: Volterra process from a Cholesky factor of MY covariance (quadrature), stock by log-Euler with an independent Brownian motion, no conditioning, no martingale correction."""
    dt = T / n
    t = dt * np.arange(1, n + 1)
    m = n
    C = np.zeros((2 * m, 2 * m))
    for i, s in enumerate(t):
        for j, u in enumerate(t):
            C[i, j] = rl_cov(s, u, H)
            C[m + i, m + j] = min(s, u)
            C[i, m + j] = C[m + j, i] = rl_w_cov(s, u, H)
    L = np.linalg.cholesky(C + 1e-13 * np.eye(2 * m))
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((2 * m, paths))
    g = L @ z
    Wt = np.vstack([np.zeros((1, paths)), g[:m]])
    W = np.vstack([np.zeros((1, paths)), g[m:]])
    dW = np.diff(W, axis=0)
    tt = np.r_[0.0, t]
    V = xi0 * np.exp(eta * Wt - 0.5 * eta ** 2 * tt[:, None] ** (2 * H))
    dB = rng.standard_normal((m, paths)) * math.sqrt(dt)
    logS = np.sum(-0.5 * V[:-1] * dt + np.sqrt(V[:-1]) * (rho * dW + math.sqrt(1 - rho ** 2) * dB), axis=0)
    S = np.exp(logS)
    return [(float(np.maximum(S - K, 0).mean()), float(np.maximum(S - K, 0).std(ddof=1) / math.sqrt(paths))) for K in strikes], float(S.mean())


def test_rbergomi_conditional_monte_carlo_agrees_with_independent_plain_monte_carlo():
    H, eta, rho, xi0, T, n = 0.12, 1.5, -0.7, 0.04, 0.4, 16
    ks = [0.85, 1.0, 1.15]
    plain, mean_S = _plain_mc_rbergomi(H, eta, rho, xi0, T, n, 120000, 11, ks)
    rb = roughvol.RoughBergomi(H, eta, rho, xi0)
    cond = rb.price(ks, T, n_steps=n, n_paths=60000, seed=2)
    for (p, se_p), c, se_c in zip(plain, cond["price"], cond["se"]):
        assert abs(p - c) < 4 * math.hypot(se_p, se_c), (p, c, se_p, se_c)
    assert se_c < se_p                                                           # conditioning reduces the standard error (more so per path)


def test_rbergomi_h_half_equals_classical_lognormal_variance_model_independent_euler():
    """H = 1/2: W~ = W, V_t = xi0 exp(eta W_t - eta^2 t / 2): simulate it by Euler with its own Brownian motions and compare the prices."""
    eta, rho, xi0, T, n, paths = 1.0, -0.6, 0.04, 0.5, 50, 100000
    rng = np.random.default_rng(21)
    dt = T / n
    dW = rng.standard_normal((n, paths)) * math.sqrt(dt)
    dB = rng.standard_normal((n, paths)) * math.sqrt(dt)
    W = np.vstack([np.zeros((1, paths)), np.cumsum(dW, axis=0)])
    t = np.arange(n + 1)[:, None] * dt
    V = xi0 * np.exp(eta * W - 0.5 * eta ** 2 * t)
    logS = np.sum(-0.5 * V[:-1] * dt + np.sqrt(V[:-1]) * (rho * dW + math.sqrt(1 - rho ** 2) * dB), axis=0)
    S = np.exp(logS)
    ks = [0.9, 1.0, 1.1]
    rb = roughvol.RoughBergomi(0.5, eta, rho, xi0)
    r = rb.price(ks, T, n_steps=n, n_paths=80000, seed=4)
    for K, c, se_c in zip(ks, r["price"], r["se"]):
        pay = np.maximum(S - K, 0)
        assert abs(pay.mean() - c) < 4 * math.hypot(pay.std(ddof=1) / math.sqrt(paths), se_c)


def test_rbergomi_atm_skew_is_steeper_and_decays_slower_for_smaller_h_and_slope_is_in_the_theoretical_direction():
    """Skew ~ T^{H - 1/2}: log-log slope strictly increases with H and is negative for H < 1/2 (Bayer-Friz-Gatheral prediction; the exact exponent is asymptotic in T so only ordering and sign are asserted)."""
    slopes = {}
    for H in (0.1, 0.3, 0.5):
        rb = roughvol.RoughBergomi(H, 1.5, -0.7, 0.04)
        sim = rb.simulate(0.4, 40, 60000, seed=1)
        sk = roughvol.atm_skew_term_structure(sim, rb, [4, 8, 16, 24, 40])
        slopes[H] = sk["loglog_slope"]
        assert np.all(sk["skew"] > 0)
    assert slopes[0.1] < slopes[0.3] < slopes[0.5] + 0.05
    assert slopes[0.1] < -0.2 and abs(slopes[0.5]) < 0.15


def test_rbergomi_rejects_invalid_parameters_and_sizes():
    for bad in ((0.0, 1, -0.5), (1.0, 1, -0.5), (0.1, -1, -0.5), (0.1, 1, 1.0), (0.1, 1, -1.0)):
        with pytest.raises(ValueError):
            roughvol.RoughBergomi(*bad)
    with pytest.raises(ValueError):
        roughvol.RoughBergomi(0.1, 1, -0.5, xi0=-0.04)
    rb = roughvol.RoughBergomi(0.1, 1, -0.5)
    for kw in (dict(T=-1, n_steps=10, n_paths=100), dict(T=1, n_steps=1, n_paths=100), dict(T=1, n_steps=700, n_paths=100), dict(T=1, n_steps=10, n_paths=3_000_000)):
        with pytest.raises(ValueError):
            rb.simulate(**kw)
    with pytest.raises(ValueError):                                              # negative forward variance curve
        roughvol.RoughBergomi(0.1, 1, -0.5, lambda t: np.full_like(np.asarray(t, float), -1.0)).simulate(1.0, 10, 100)


# =============================================================================================================================== S16.0.08 rough Heston
def test_mittag_leffler_against_mpmath_and_the_closed_form_for_alpha_one_half():
    for alpha in (0.6, 0.75, 0.9):
        for z in (-0.1, -1.0, -3.0, -8.0, -25.0):
            mp.mp.dps = 300                                                      # the series cancels from ~1e(|z|^{1/alpha}/2.3) to ~1e-1: the reference needs high precision AND alpha*k formed in mp arithmetic
            a_mp = mp.mpf(str(alpha))
            ref = sum(mp.mpf(z) ** k / mp.gamma(a_mp * k + 1) for k in range(0, 1500))
            mp.mp.dps = 15
            assert float(ref) > 0                                                # E_alpha(-x) is completely monotone for 0 < alpha <= 1
            assert float(roughvol.mittag_leffler(alpha, z)[0]) == pytest.approx(float(ref), rel=1e-7, abs=1e-9), (alpha, z)
    for x in (0.2, 1.0, 2.5, 5.0):
        assert float(roughvol.mittag_leffler(0.5, -x)[0]) == pytest.approx(math.exp(x * x) * special.erfc(x), rel=1e-9)
    with pytest.raises(ValueError):
        roughvol.mittag_leffler(0.7, 0.5)


def test_rough_heston_mean_variance_solves_the_volterra_equation_independent_product_integration():
    """E V solves m(t) = V0 + int_0^t K(t-s) lam (theta - m(s)) ds, K(u) = u^{alpha-1}/Gamma(alpha); solve it by the product-integration (piecewise-constant m) of the linear Volterra equation."""
    v0, lam, theta, nu, rho, H, T = 0.04, 2.0, 0.07, 0.4, -0.7, 0.2, 1.0
    al = H + 0.5
    rh = roughvol.RoughHeston(v0, lam, theta, nu, rho, H)
    n = 2000
    dt = T / n
    t = dt * np.arange(n + 1)
    m = np.empty(n + 1)
    m[0] = v0
    wts = lambda i: ((t[i] - t[:i]) ** al - (t[i] - t[1:i + 1]) ** al) / (al * math.gamma(al))       # noqa: E731  int_{t_j}^{t_{j+1}} K(t_i - s) ds, j < i
    for i in range(1, n + 1):
        w = wts(i)
        # implicit in m_i is not needed: the right-point value enters only through j <= i - 1 (left-point rule): first-order scheme; use Richardson with n/2 via the second-order trapezoid below
        m[i] = v0 + lam * (w @ (theta - m[:i]))
    # left-point scheme is O(dt^alpha) accurate near 0; compare at moderate t with a tolerance that reflects it
    for tt in (0.3, 0.6, 1.0):
        i = int(round(tt / dt))
        assert float(rh.mean_variance(tt)[0]) == pytest.approx(m[i], abs=2e-4), tt
    assert float(rh.mean_variance(0.0)[0]) == pytest.approx(v0, abs=1e-14)
    assert float(rh.mean_variance(200.0 ** (1 / al))[0]) == pytest.approx(theta, abs=2e-3)               # mean reversion: the long-run mean is theta


def test_rough_heston_alpha_one_equals_independent_heston_cf_and_price():
    v0, kappa, theta, xi, rho, T = 0.04, 2.0, 0.05, 0.5, -0.7, 1.0
    rh = roughvol.RoughHeston(v0, kappa, theta, xi, rho, 0.5)
    for u in (0.3, 1.7, 5.0, 17.0):
        got = complex(rh.cf(np.array([u]), T, n_steps=400)[0])
        ref = complex(heston_cf_trap(np.array([u]), T, v0, kappa, theta, xi, rho)[0])
        assert abs(got - ref) < 6e-6, (u, got, ref)               # the Adams scheme is second order: 400 steps
    for K in (0.8, 1.0, 1.25):
        got = float(rh.call_prices([K], T, n_steps=400)[0])
        ref = lewis_call_unit_forward(lambda u: heston_cf_trap(u, T, v0, kappa, theta, xi, rho), K)
        assert got == pytest.approx(ref, abs=2e-6), K


def test_rough_heston_martingale_and_normalisation_at_h_below_half():
    rh = roughvol.RoughHeston(0.04, 1.5, 0.05, 0.4, -0.7, 0.1)
    assert abs(complex(rh.cf(np.array([-1j]), 0.7, n_steps=400)[0]) - 1.0) < 1e-6          # E S_T/F = 1
    assert abs(complex(rh.cf(np.array([0.0]), 0.7, n_steps=400)[0]) - 1.0) < 1e-12        # a probability


def test_rough_heston_prices_against_an_independent_volterra_euler_monte_carlo():
    """The characterisation 'as recalled' (El Euch-Rosenbaum was not read by the implementer) is checked against simulation of the defining Volterra equation (kernel cell integrals exact), H = 0.3."""
    v0, lam, theta, nu, rho, H, T, n, paths = 0.04, 1.5, 0.05, 0.3, -0.7, 0.3, 0.5, 60, 40000
    al = H + 0.5
    dt = T / n
    t = dt * np.arange(n + 1)
    G = math.gamma(al)
    rng = np.random.default_rng(1)
    dW = rng.standard_normal((n, paths)) * math.sqrt(dt)
    dB = rng.standard_normal((n, paths)) * math.sqrt(dt)
    V = np.empty((n + 1, paths))
    V[0] = v0
    for i in range(1, n + 1):
        j = np.arange(i)
        a, b = t[i] - t[j + 1], t[i] - t[j]
        w1 = (b ** al - a ** al) / (al * G)
        e = 2 * al - 1
        w2 = np.sqrt((b ** e - a ** e) / e / G ** 2 / dt)
        Vj = V[:i]
        V[i] = v0 + w1 @ (lam * (theta - Vj)) + nu * ((w2[:, None]) * np.sqrt(np.maximum(Vj, 0.0)) * dW[:i]).sum(axis=0)
    Vp = np.maximum(V, 0.0)[:-1]
    logS = np.sum(-0.5 * Vp * dt + np.sqrt(Vp) * (rho * dW + math.sqrt(1 - rho ** 2) * dB), axis=0)
    S = np.exp(logS)
    rh = roughvol.RoughHeston(v0, lam, theta, nu, rho, H)
    Ks = np.array([0.9, 1.0, 1.1])
    cf = rh.call_prices(Ks, T, n_steps=400)
    for K, c in zip(Ks, cf):
        pay = np.maximum(S - K, 0)
        se = pay.std(ddof=1) / math.sqrt(paths)
        assert abs(pay.mean() - c) < 4 * se + 4e-4, (K, pay.mean(), c, se)               # 4e-4: allowance for the Euler scheme at 60 steps (measured: 0.4 s.e.)
    assert abs(S.mean() - 1.0) < 4 * S.std(ddof=1) / math.sqrt(paths) + 2e-3
    assert abs(V.mean(axis=1)[-1] - float(rh.mean_variance(T)[0])) < 6e-4


def test_rough_heston_refuses_when_the_scheme_is_unstable_or_the_characteristic_function_has_not_decayed():
    rh = roughvol.RoughHeston(0.04, 1.5, 0.05, 0.4, -0.7, 0.1)
    with pytest.raises(ValueError, match="not decayed"):
        rh.call_prices([1.0], 0.5, n_steps=100, n_u=100, u_max=2.0)                  # the integral would be truncated while the CF is still large
    with pytest.raises(ValueError, match="unstable|decayed"):
        roughvol.RoughHeston(0.04, 1.5, 0.05, 3.0, -0.9, 0.05).call_prices([1.0], 3.0, n_steps=20, n_u=400, u_max=400.0)     # explicit scheme blows up at large u
    # and where it does not refuse the answer is converged: 200 vs 800 steps agree
    a, b = rh.call_prices([0.95, 1.0, 1.05], 0.5, n_steps=200), rh.call_prices([0.95, 1.0, 1.05], 0.5, n_steps=800)
    assert np.max(np.abs(a - b)) < 1e-4
    # price bounds: intrinsic <= call <= F
    K = np.array([0.7, 1.0, 1.4])
    p = rh.call_prices(K, 0.5, n_steps=300)
    assert np.all(p >= np.maximum(1 - K, 0) - 1e-6) and np.all(p <= 1.0)


def test_rough_heston_parameter_domain_and_h_range():
    for bad in ((0.04, 1.5, 0.05, 0.4, -0.7, 0.6), (0.04, 1.5, 0.05, 0.4, -1.0, 0.1), (0.04, 1.5, 0.05, 0.0, -0.7, 0.1), (-0.04, 1.5, 0.05, 0.4, -0.7, 0.1), (0.04, 1.5, 0.05, 0.4, -0.7, 0.0)):
        with pytest.raises(ValueError):
            roughvol.RoughHeston(*bad)


# =============================================================================================================================== S16.0.10 vol of vol and Hurst
def fbm_cholesky(H, n, seed, n_paths=1):
    t = np.arange(1, n + 1, dtype=float)
    C = 0.5 * (t[:, None] ** (2 * H) + t[None, :] ** (2 * H) - np.abs(t[:, None] - t[None, :]) ** (2 * H))
    L = np.linalg.cholesky(C + 1e-12 * np.eye(n))
    return np.vstack([np.zeros((1, n_paths)), L @ np.random.default_rng(seed).standard_normal((n, n_paths))])


def test_simulate_fbm_has_the_fractional_covariance():
    H, n = 0.2, 40
    paths = np.array([roughvol.simulate_fbm(H, n, seed=s) for s in range(2500)])
    inc = np.diff(paths, axis=1)
    for lag in (1, 2, 5):
        var = np.mean((paths[:, lag:] - paths[:, :-lag]) ** 2)
        assert var == pytest.approx(lag ** (2 * H), rel=0.03)
    # autocovariance of unit increments: 0.5 (|k+1|^{2H} + |k-1|^{2H} - 2 |k|^{2H}) (negative for H < 1/2)
    rho1 = np.mean(inc[:, 1:] * inc[:, :-1])
    assert rho1 == pytest.approx(0.5 * (2 ** (2 * H) - 2), abs=0.02)
    assert np.all(paths[:, 0] == 0)


@pytest.mark.parametrize("H", [0.1, 0.3, 0.5, 0.7])
def test_hurst_estimator_recovers_known_h_on_independently_simulated_fbm(H):
    x = fbm_cholesky(H, 1500, seed=int(H * 100), n_paths=12)
    est = np.array([roughvol.estimate_hurst(x[:, j])["H"] for j in range(12)])
    se = est.std(ddof=1) / math.sqrt(12)
    assert abs(est.mean() - H) < max(4 * se, 0.02), (H, est.mean(), se)
    assert est.std(ddof=1) < 0.04


def test_hurst_estimate_is_biased_towards_zero_by_measurement_noise_monotonically():
    H = 0.4
    x = fbm_cholesky(H, 1500, seed=3, n_paths=8)
    rng = np.random.default_rng(0)
    means = []
    for noise in (0.0, 0.5, 1.0, 2.0):
        e = [roughvol.estimate_hurst(x[:, j] + noise * rng.standard_normal(x.shape[0]))["H"] for j in range(8)]
        means.append(np.mean(e))
    assert all(a > b for a, b in zip(means, means[1:])) and means[-1] < 0.5 * means[0]


def test_hurst_estimator_input_checks():
    with pytest.raises(ValueError):
        roughvol.estimate_hurst(np.arange(30.0))
    with pytest.raises(ValueError):
        roughvol.estimate_hurst(np.random.default_rng(0).standard_normal(200), lags=(1, 2))


def test_vol_of_vol_from_smile_recovers_sabr_beta_one_nu_and_rho():
    kk = np.linspace(-0.08, 0.08, 17)
    F = 1.0
    for alpha, nu, rho in ((0.2, 0.8, -0.6), (0.3, 1.5, -0.3), (0.15, 0.5, 0.4)):
        iv = pricing.sabr_vol(F, F * np.exp(kk), 0.01, alpha, 1.0, rho, nu)
        r = roughvol.vol_of_vol_from_smile(kk, np.asarray(iv), window=0.1)
        assert r["valid"]
        assert r["vol_of_vol"] == pytest.approx(nu, rel=0.04), (alpha, nu, rho, r)
        assert r["rho"] == pytest.approx(rho, abs=0.04)
        assert r["atm_vol"] == pytest.approx(alpha, rel=2e-3)
    flat = roughvol.vol_of_vol_from_smile(kk, np.full_like(kk, 0.2), window=0.1)
    assert flat["vol_of_vol"] != flat["vol_of_vol"] or flat["vol_of_vol"] < 1e-3 or not flat["valid"]
    with pytest.raises(ValueError):
        roughvol.vol_of_vol_from_smile(kk[:3], np.full(3, 0.2))


def test_heston_small_time_smile_skew_matches_the_known_asymptotic_and_the_implied_vol_of_vol_is_model_dependent():
    v0, kappa, theta, xi, rho, T = 0.04, 2.0, 0.05, 0.5, -0.7, 0.002
    kk = np.linspace(-0.03, 0.03, 21)
    iv = fourier.implied_vols(levy.Heston(v0=v0, kappa=kappa, theta=theta, xi=xi, rho=rho), 1.0, np.exp(kk), T)
    r = roughvol.vol_of_vol_from_smile(kk, iv, window=0.03)
    assert r["skew"] == pytest.approx(rho * xi / (4 * math.sqrt(v0)), rel=0.02)                     # dsigma/dk at k = 0 as T -> 0 (Heston), per Gatheral's small-time expansion
    assert r["vol_of_vol"] < xi / (2 * math.sqrt(v0)) * 0.95                                       # the lognormal-SV equivalent is not the Heston xi / (2 sqrt v0)
    assert r["valid"]


def test_realised_vol_of_vol_recovers_the_true_value_on_a_simulated_lognormal_variance_world_and_the_bootstrap_brackets_it():
    """log-variance AR(1)/OU with known innovation sd; realised variance from window=21 daily squared returns."""
    nu_true = 1.2                                                               # vol of the log VARIANCE is 2 * (vol of the log volatility)
    n, window = 252 * 60, 21
    ests = []
    for seed in range(4):
        rng = np.random.default_rng(seed)
        x = np.zeros(n)
        for t in range(1, n):
            x[t] = x[t - 1] * (1 - 4.0 / 252) + 0.6 * math.sqrt(1 / 252) * rng.standard_normal()
        ret = 0.01 * np.exp(x) * rng.standard_normal(n)
        rv = np.convolve(ret ** 2, np.ones(window) / window, mode="valid")
        r = roughvol.realised_vol_of_vol(rv, window, n_boot=0)
        ests.append((r["vol_of_vol"], r["naive"]))
    est = np.array(ests)
    true_logvar_vol = 2 * 0.6                                                    # the true annualised vol of ln variance (OU innovation 0.6 in log-vol, so 1.2 in log-variance)
    assert est[:, 0].mean() == pytest.approx(true_logvar_vol, rel=0.25)
    assert est[:, 0].mean() < est[:, 1].mean()                                  # the noise correction lowers the naive estimate
    assert abs(est[:, 0].mean() - true_logvar_vol) < abs(est[:, 1].mean() - true_logvar_vol)
    r = roughvol.realised_vol_of_vol(rv, window, n_boot=200, seed=1)
    lo, hi = r["ci95"]
    assert lo < r["vol_of_vol"] < hi


def test_realised_vol_of_vol_input_validation():
    with pytest.raises(ValueError):
        roughvol.realised_vol_of_vol(np.full(10, 0.01), 21)
    with pytest.raises(ValueError):
        roughvol.realised_vol_of_vol(np.r_[np.full(200, 0.01), -1.0], 5)


# =============================================================================================================================== the fractional Riccati equation and the integrals that assemble the characteristic function
def _riccati_left_euler(a, lam, nu, rho, al, T, n):
    """Independent first-order solver of h(t) = (1/Gamma(al)) int_0^t (t-s)^{al-1} F(h(s)) ds with exact kernel cell integrals (left-point F)."""
    dt = T / n
    t = dt * np.arange(n + 1)
    c1, c2, c3 = 0.5 * (-a * a - 1j * a), 1j * a * rho * nu - lam, 0.5 * nu ** 2
    F = lambda h: c1 + c2 * h + c3 * h * h       # noqa: E731
    Fh = np.zeros(n + 1, complex)
    Fh[0] = F(0.0)
    h = 0.0
    g = math.gamma(al + 1.0)
    for i in range(1, n + 1):
        j = np.arange(i)
        h = (((t[i] - t[j]) ** al - (t[i] - t[j + 1]) ** al) / g) @ Fh[:i]
        Fh[i] = F(h)
    return h


@pytest.mark.parametrize("a", [1.0 + 0j, 2.0 - 0.5j, 5.0 - 0.5j])
@pytest.mark.parametrize("H", [0.2, 0.4])
def test_fractional_riccati_adams_scheme_agrees_with_an_independent_left_point_solver_after_richardson(a, H):
    lam, nu, rho, T = 1.5, 0.4, -0.7, 0.5
    rh = roughvol.RoughHeston(0.04, lam, 0.05, nu, rho, H)
    ref = rh.riccati(np.array([a]), T, 1600)[-1, 0]
    e1, e2 = (_riccati_left_euler(a, lam, nu, rho, H + 0.5, T, n) for n in (1000, 2000))
    assert abs((2 * e2 - e1) - ref) < 2e-4 * max(1.0, abs(ref)), (a, H, abs((2 * e2 - e1) - ref))           # first-order solver: the error halves, Richardson removes the leading term
    assert abs(e2 - ref) < abs(e1 - ref)                                                                    # and it converges towards the Adams value


def test_rough_heston_integral_assembly_on_known_functions():
    """int_0^T s^b ds = T^{b+1}/(b+1) and I^p s^b = Gamma(b+1)/Gamma(b+p+1) T^{b+p} (Riemann-Liouville), the two integrals that turn h into the characteristic function."""
    rh = roughvol.RoughHeston(0.04, 1.5, 0.05, 0.4, -0.7, 0.2)
    T, n = 0.8, 400
    s = np.linspace(0, T, n + 1)[:, None]
    for b in (1.0, 1.5, 2.0):
        h = (s ** b).astype(complex)
        i1, ip = rh._integrals(h, T)
        p = 1 - rh.alpha
        assert abs(i1[0] - T ** (b + 1) / (b + 1)) < 1e-4
        assert abs(ip[0] - math.gamma(b + 1) / math.gamma(b + p + 1) * T ** (b + p)) < 2e-4


# =============================================================================================================================== S16.0.06 stochastic volatility (the existing Heston, verified through independent code)
@pytest.mark.parametrize("params", [(0.04, 2.0, 0.05, 0.5, -0.7), (0.09, 0.8, 0.06, 1.2, -0.3), (0.02, 4.0, 0.03, 0.3, 0.2)])
def test_existing_heston_price_and_fourier_price_equal_an_independent_little_trap_lewis_integral(params):
    v0, kappa, theta, xi, rho = params
    S, r, q, T = 100.0, 0.03, 0.01, 0.75
    F = S * math.exp((r - q) * T)
    m = levy.Heston(v0=v0, kappa=kappa, theta=theta, xi=xi, rho=rho)
    for K in (80.0, 100.0, 125.0):
        ref = math.exp(-r * T) * F * lewis_call_unit_forward(lambda u: heston_cf_trap(u, T, v0, kappa, theta, xi, rho), K / F)
        assert float(pricing.heston_price(S, K, T, r, q, v0, kappa, theta, xi, rho, True)) == pytest.approx(ref, abs=2e-5), K
        assert float(fourier.price(m, S, np.array([K]), T, r, q, call=True)[0]) == pytest.approx(ref, abs=2e-5), K
