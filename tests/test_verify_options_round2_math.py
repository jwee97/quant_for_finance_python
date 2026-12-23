"""Independent mathematical re-verification of section 16 (Options and Volatility Lab), round 2b.

Every reference below is written here (own Black formula from ``math.erf``, own analytic SVI derivatives, own Fang-Oosterlee COS Heston pricer with the original Heston 1993 characteristic function,
own exact CIR sampler by the non-central chi-square law, own Gauss-Hermite expectations, own LP via scipy for tiny martingale transport problems). None of them calls the implementation's helper that is
being checked. All evidence is SIMULATED / closed form: the platform holds no option quotes, so no test here is, or can stand in for, historical empirical evidence.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import integrate, optimize, special

from src.derivatives import arbfree, hedging, modelrisk, pricing, roughvol, surface, volstrat, costs, levy, greeks
from src.derivatives import calibration as cal


# ============================================================================================================= independent references
def N(x):
    return 0.5 * (1.0 + special.erf(np.asarray(x, float) / math.sqrt(2.0)))


def bs_call(F, K, T, s, df=1.0):
    """Black (forward) call on forward F, discount factor df; own formula."""
    F, K = np.asarray(F, float), np.asarray(K, float)
    v = s * math.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * v * v) / v
    return df * (F * N(d1) - K * N(d1 - v))


def svi_w(k, a, b, rho, m, s):
    return a + b * (rho * (k - m) + np.sqrt((k - m) ** 2 + s * s))


def svi_g_analytic(k, a, b, rho, m, s):
    """Gatheral g(k) with ANALYTIC first and second derivatives of the raw SVI slice."""
    w = svi_w(k, a, b, rho, m, s)
    r = np.sqrt((k - m) ** 2 + s * s)
    w1 = b * (rho + (k - m) / r)
    w2 = b * s * s / r ** 3
    return (1 - k * w1 / (2 * w)) ** 2 - w1 ** 2 / 4 * (1 / w + 0.25) + w2 / 2


VOGT = (-0.0410, 0.1331, 0.3060, 0.3586, 0.4153)          # Gatheral-Jacquier (2014) example: known butterfly arbitrage (g < 0 near k = -0.5)


def heston_cf_1993(u, T, v0, kappa, theta, xi, rho):
    """E exp(i u (ln S_T - ln F)) in the Albrecher et al. 'little trap' form, written from the Riccati solution (own)."""
    u = np.asarray(u, complex)
    b = kappa - 1j * rho * xi * u
    d = np.sqrt(b * b + xi * xi * (u * u + 1j * u))
    g2 = (b - d) / (b + d)
    e = np.exp(-d * T)
    D = (b - d) / xi ** 2 * (1 - e) / (1 - g2 * e)
    C = kappa * theta / xi ** 2 * ((b - d) * T - 2 * np.log((1 - g2 * e) / (1 - g2)))
    return np.exp(C + D * v0)


def heston_cos_call(F, K, T, v0, kappa, theta, xi, rho, df=1.0, Nn=4096, L=20.0):
    """Fang-Oosterlee (2008) COS price of a call on forward F (own implementation). Truncation range from the exact mean and a generous variance proxy of ln(S_T/F)."""
    ev = theta * T + (v0 - theta) * (1 - math.exp(-kappa * T)) / kappa              # E int v dt
    x0 = math.log(F / K)
    c2 = ev + xi ** 2 * T * max(theta, v0) + 1e-3
    a, b = x0 - 0.5 * ev - L * math.sqrt(c2), x0 - 0.5 * ev + L * math.sqrt(c2)
    k = np.arange(Nn)
    u = k * math.pi / (b - a)
    phi_y = np.exp(1j * u * x0) * heston_cf_1993(u, T, v0, kappa, theta, xi, rho)
    c, d = 0.0, b
    arg_d, arg_c = u * (d - a), u * (c - a)
    chi = (np.cos(arg_d) * math.exp(d) - np.cos(arg_c) * math.exp(c) + u * (np.sin(arg_d) * math.exp(d) - np.sin(arg_c) * math.exp(c))) / (1 + u ** 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        psi = np.where(k == 0, d - c, (np.sin(arg_d) - np.sin(arg_c)) / np.where(k == 0, 1.0, u))
    Vk = 2.0 / (b - a) * K * (chi - psi)
    wgt = np.ones(Nn)
    wgt[0] = 0.5
    return float(df * np.sum(wgt * np.real(phi_y * np.exp(-1j * u * a)) * Vk))


def cir_exact_paths(v0, kappa, theta, xi, T, n_steps, n_paths, rng):
    """Exact CIR transition by the scaled non-central chi-square law; returns the variance on the grid (n_paths, n_steps + 1)."""
    dt = T / n_steps
    ed = math.exp(-kappa * dt)
    c = xi ** 2 * (1 - ed) / (4 * kappa)
    df = 4 * kappa * theta / xi ** 2
    v = np.empty((n_paths, n_steps + 1))
    v[:, 0] = v0
    for i in range(n_steps):
        nc = v[:, i] * ed / c
        v[:, i + 1] = c * rng.noncentral_chisquare(df, nc)
    return v


# ====================================================================================================================== GROUP 1
def test_g1_butterfly_g_matches_analytic_derivatives_and_vogt_example_has_arbitrage():
    k = np.linspace(-3, 3, 1201)
    ref = svi_g_analytic(k, *VOGT)
    num = arbfree.butterfly_g(lambda kk, T: svi_w(kk, *VOGT), k, 1.0)                      # finite-difference g of the implementation
    assert np.max(np.abs(num - ref)) < 5e-5
    d = arbfree.svi_diagnostics(VOGT, 1.0)
    assert d["min_g"] < -0.01 and not d["butterfly_free_on_grid"]                          # the classic example: g < 0 near k = -0.5
    assert abs(d["min_g"] - ref.min()) < 5e-4


@pytest.mark.parametrize("seed", range(3))
def test_g1_density_from_g_is_positive_and_integrates_to_one_for_g_positive_slices(seed):
    rng = np.random.default_rng(100 + seed)
    done = 0
    while done < 4:
        b, rho, m, s = rng.uniform(0.02, 0.4), rng.uniform(-0.8, 0.8), rng.uniform(-0.3, 0.3), rng.uniform(0.05, 0.5)
        a = rng.uniform(0.0, 0.05)
        p = (a, b, rho, m, s)
        kk = np.linspace(-12, 12, 24001)
        g = svi_g_analytic(kk, *p)
        if g.min() < 0 or b * (1 + abs(rho)) >= 2:
            continue
        done += 1
        w = surface.svi_total_variance(kk, *p)
        dens = surface.risk_neutral_density(lambda x, T: surface.svi_total_variance(x, *p), 1.0, kk)
        # independent density: g / sqrt(2 pi w) exp(-d2^2/2), own formula
        d2 = -kk / np.sqrt(w) - np.sqrt(w) / 2
        ref = g / np.sqrt(2 * np.pi * w) * np.exp(-0.5 * d2 ** 2)
        assert np.max(np.abs(dens.to_numpy()[50:-50] - ref[50:-50])) < 2e-4 * max(1, ref.max())
        assert (ref >= 0).all()
        mass = np.trapezoid(ref, kk)
        assert abs(mass - 1) < 2e-3                                                          # integrates to one (tails beyond |k| = 12 negligible)
        assert abs(np.trapezoid(ref * np.exp(kk), kk) - 1) < 5e-3                             # E[S_T / F] = 1 (martingale)


def test_g1_breeden_litzenberger_recovers_lognormal_density_and_flags_butterfly_arbitrage():
    F, T, s = 1.0, 0.5, 0.3
    K = np.linspace(0.3, 3.0, 541)
    C = bs_call(F, K, T, s)
    bl = arbfree.breeden_litzenberger(K, C, F)
    Ki = bl["strikes"]
    v = s * math.sqrt(T)
    pdf = np.exp(-0.5 * ((np.log(Ki) + 0.5 * v * v) / v) ** 2) / (Ki * v * math.sqrt(2 * math.pi))
    assert np.max(np.abs(bl["density"] - pdf)) < 5e-4
    assert abs(bl["mass"] - 1) < 5e-3 and abs(bl["mean"] - 1) < 5e-3 and bl["n_negative"] == 0
    # a non-convex quote set (one call price bumped up by 0.01) creates a negative density = butterfly arbitrage in the quotes, and every violation is flagged
    C2 = C.copy()
    C2[270] += 0.01
    bad = arbfree.breeden_litzenberger(K, C2, F)
    assert bad["n_negative"] >= 1 and bad["min_density"] < 0
    # adversarial inputs: unsorted strikes, NaN, too few points
    with pytest.raises(ValueError):
        arbfree.breeden_litzenberger(K[::-1], C[::-1], F)
    with pytest.raises(ValueError):
        arbfree.breeden_litzenberger(K, np.where(np.arange(len(K)) == 3, np.nan, C), F)
    with pytest.raises(ValueError):
        arbfree.breeden_litzenberger(K[:4], C[:4], F)


def test_g1_surface_diagnostics_flag_calendar_crossing_and_price_space_agrees_with_total_variance_space():
    k = np.linspace(-1.5, 1.5, 301)
    good = lambda kk, T: surface.svi_total_variance(kk, 0.01 * T, 0.1, -0.3, 0.0, 0.3)
    d = arbfree.diagnose_surface([0.25, 0.5, 1.0], good, k)
    assert d["calendar_free_on_grid"] and d["butterfly_free_on_grid"]
    # crossing: the long slice has a lower wing -> calendar arbitrage visible in BOTH w-space and price space
    cross = lambda kk, T: surface.svi_total_variance(kk, 0.04 * (1 if T < 0.6 else 0.9), 0.1 + (0.05 if T < 0.6 else 0.0), -0.3, 0.0, 0.3)
    dc = arbfree.diagnose_surface([0.5, 1.0], cross, k)
    assert not dc["calendar_free_on_grid"] and dc["worst_calendar"] < 0
    assert min(r.get("calendar_min_dc", 0.0) for r in dc["per_expiry"]) < 0
    # independent price-space check: undiscounted forward call must be non-decreasing in T at fixed k
    c1 = bs_call(1.0, np.exp(k), 0.5, 1.0) * 0 + 0
    w1, w2 = cross(k, 0.5), cross(k, 1.0)
    f = lambda w: N((-k + w / 2) / np.sqrt(w)) - np.exp(k) * N((-k - w / 2) / np.sqrt(w))
    assert (f(w2) - f(w1)).min() < 0
    with pytest.raises(ValueError):
        arbfree.diagnose_surface([1.0, 0.5], good, k)                                          # unsorted expiries
    with pytest.raises(ValueError):
        arbfree.diagnose_surface([0.0, 0.5], good, k)                                          # expiry 0


def test_g1_ssvi_sufficient_conditions_never_admit_arbitrage_for_gamma_in_unit_interval_and_missing_upper_bound_only_matters_outside_it():
    k = np.linspace(-4, 4, 4001)
    rng = np.random.default_rng(5)
    n_free = n_viol_found = 0
    for _ in range(300):
        gam, rho, eta = rng.uniform(0.01, 0.99), rng.uniform(-0.99, 0.99), rng.uniform(0.05, 3.0)
        th = np.sort(rng.uniform(0.01, 2.0, 3))
        r = surface.ssvi_arbitrage_free(th, rho, eta, gam)
        w = np.array([surface.ssvi_total_variance(k, t, rho, eta, gam) for t in th])
        cal_ok = np.diff(w, axis=0).min() >= -1e-10
        if r["calendar"]:
            n_free += 1
            assert cal_ok                                                                      # for gamma in (0,1) the theorem's upper bound is automatic
        thm = arbfree.ssvi_calendar_theorem(th, rho, lambda x: surface.ssvi_phi(x, eta, gam))
        assert thm["free"] == cal_ok or abs(np.diff(w, axis=0).min()) < 1e-9                    # the iff theorem agrees with brute force
        if r["butterfly"]:                                                                      # sufficient condition => g >= 0 on a grid (own analytic g through finite differences of ssvi w)
            for t in th:
                g = arbfree.butterfly_g(lambda kk, T: surface.ssvi_total_variance(kk, t, rho, eta, gam), np.linspace(-3, 3, 601), 1.0)
                assert np.nanmin(g) > -1e-6
    assert n_free > 100
    # outside the paper's domain (gamma < 0) the legacy check accepts a surface that is calendar-arbitrageable; the theorem function catches it
    th, rho, eta, gam = [0.06596151143892111, 0.08586428384396705, 1.4948103552519514], -0.9562264454449619, 2.1320858607494313, -0.5262388731745609
    legacy = surface.ssvi_arbitrage_free(th, rho, eta, gam)
    w = np.array([surface.ssvi_total_variance(k, t, rho, eta, gam) for t in th])
    assert np.diff(w, axis=0).min() < -1e-6 and legacy["calendar"] is True                  # documented legacy gap (KNOWN_LIMITATIONS / arbfree docstring)
    assert not arbfree.ssvi_calendar_theorem(th, rho, lambda x: surface.ssvi_phi(x, eta, gam))["free"]


def test_g1_essvi_conditions_against_own_brute_force_total_variance():
    rng = np.random.default_rng(11)
    k = np.sinh(np.linspace(-np.arcsinh(100.0), np.arcsinh(100.0), 6001))
    def w(k, th, rho, psi):                                                                     # own eSSVI/SSVI formula (Mingone restatement)
        return 0.5 * (th + rho * psi * k + np.sqrt((psi * k + th * rho) ** 2 + th * th * (1 - rho * rho)))
    nec_violated_free = suf_bad = 0
    for _ in range(600):
        t1 = (rng.uniform(0.01, 0.5), rng.uniform(-0.9, 0.9), rng.uniform(0.1, 3.0))
        t2 = (t1[0] * rng.uniform(1.0, 2.5), rng.uniform(-0.9, 0.9), rng.uniform(0.1, 3.0))
        c = arbfree.essvi_calendar_conditions(t1, t2)
        gap = (w(k, *t2) - w(k, *t1)).min()
        if not c["necessary"] and gap >= -1e-10:
            nec_violated_free += 1
        if c["sufficient"] and gap < -1e-9:
            suf_bad += 1
        # butterfly: sufficient => g >= 0 on a grid
        b = arbfree.essvi_butterfly_conditions(*t1)
        if b["sufficient"]:
            kk = np.linspace(-3, 3, 481)
            g = arbfree.butterfly_g(lambda x, T: w(x, *t1), kk, 1.0)
            assert np.nanmin(g) > -1e-5
    assert nec_violated_free == 0 and suf_bad == 0


def test_g1_put_call_parity_and_black_scholes_limits_and_adversarial_inputs():
    S, K, T, r, q, s = 100.0, 95.0, 0.75, 0.03, 0.01, 0.25
    c = float(pricing.bsm_price(S, K, T, r, q, s, True)); p = float(pricing.bsm_price(S, K, T, r, q, s, False))
    assert abs(c - p - (S * math.exp(-q * T) - K * math.exp(-r * T))) < 1e-12
    ref = bs_call(S * math.exp((r - q) * T), K, T, s, math.exp(-r * T))
    assert abs(c - float(ref)) < 1e-12
    assert abs(pricing.put_call_parity_gap(c, p, S, K, T, r, q)) < 1e-12
    # limits: vol -> 0 gives discounted intrinsic on the forward; deep ITM / OTM; huge rates
    assert abs(float(pricing.bsm_price(S, 60.0, T, r, q, 1e-8, True)) - max(S * math.exp(-q * T) - 60 * math.exp(-r * T), 0)) < 1e-6
    assert float(pricing.bsm_price(S, 1e4, T, r, q, 0.2, True)) < 1e-12 and abs(float(pricing.bsm_price(S, 1e-3, T, r, q, 0.2, True)) - (S * math.exp(-q * T) - 1e-3 * math.exp(-r * T))) < 1e-9
    big = float(pricing.bsm_price(S, K, T, 5.0, 0.0, 0.2, True))
    assert abs(big - float(bs_call(S * math.exp(5.0 * T), K, T, 0.2, math.exp(-5.0 * T)))) < 1e-9
    for bad in (dict(sigma=-0.2), dict(sigma=float("nan"))):
        v = pricing.bsm_price(S, K, T, r, q, bad["sigma"], True)
        assert not np.isfinite(v) or float(v) >= 0                                           # must not return a negative or silently wrong finite price
    t0 = float(pricing.bsm_price(S, 90.0, 0.0, r, q, 0.2, True))
    assert abs(t0 - 10.0) < 1e-9                                                              # expiry 0: intrinsic


def test_g1_constrained_svi_fit_is_feasible_by_independent_dense_check_and_reproducible_across_starts():
    k = np.linspace(-1.5, 1.5, 41)
    iv = np.sqrt(svi_w(k, *VOGT))
    fit = arbfree.fit_svi_arbfree(k, iv, 1.0, seed=1)
    p = fit.slice.params
    kd = np.linspace(-8, 8, 40001)
    assert svi_g_analytic(kd, *p).min() > -1e-9 and fit.constraints_met                      # own analytic g, much denser grid than the solver's
    assert p[1] * (1 + abs(p[2])) < 2.0                                                        # Lee
    # penalty-only fit of arbitrageable data keeps arbitrage (the reason for the constraint); the constrained fit pays a visible price in rmse
    assert fit.unconstrained_min_g < 0 and fit.rmse_vol > 1e-4                                  # data admit arbitrage (Vogt): the penalty fit stays arbitrageable, the constrained one is feasible but fits worse
    # the objective is reproduced to solver tolerance by another seed/start count: environment drift in this fit is solver-path noise, not a defect
    fit2 = arbfree.fit_svi_arbfree(k, iv, 1.0, seed=7, n_starts=8)
    assert abs(fit2.rmse_vol - fit.rmse_vol) < 1e-7 and fit2.constraints_met


def test_g1_environment_drift_of_the_committed_study_json_is_solver_noise_not_rng_or_algorithm(tmp_path):
    """The committed ``reports/options_studies.json`` was produced with an older SciPy; ``test_options_docs`` compares quick studies at 1e-9 relative. Root cause (measured): the constrained SVI fit uses SLSQP
    (scipy); under scipy 1.18 it stops at a different iterate: rmse differs by 3.3e-9 (relative 5.3e-7), min_g by 1e-8; both iterates satisfy every constraint. RNG streams (``default_rng``, PCG64) are not involved:
    the other four quick studies (essvi, localvol, swaps, mot) reproduce to 1e-9."""
    import json, pathlib, importlib.util, sys
    root = pathlib.Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root / "scripts"), str(root)]
    spec = importlib.util.spec_from_file_location("run_options_studies_r2", root / "scripts" / "run_options_studies.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    got = mod.run(["svi"])["studies"]["svi"]
    ref = json.loads((root / "reports" / "options_studies.json").read_text())["studies"]["svi"]
    for key in ("constrained_rmse_vol", "constrained_min_g"):
        assert abs(got[key] - ref[key]) < 5e-8                                              # same optimum to solver tolerance
    assert got["constraints_met"] == ref["constraints_met"] and got["active_constraints"] == ref["active_constraints"] and got["seed"] == ref["seed"]
    assert got["constrained_min_g"] > 0 and ref["constrained_min_g"] > 0


def test_g1_local_vol_matches_own_dupire_for_ssvi_and_equals_flat_vol_for_flat_surface():
    flat = lambda kk, T: 0.04 * T * np.ones_like(np.asarray(kk, float) + 0 * T)
    lv = surface.local_volatility(flat, np.array([-0.3, 0.0, 0.4]), 0.5)
    assert np.allclose(lv, 0.2, atol=1e-6)
    p = (0.04, 0.02, -0.5, 0.0, 0.3)
    wf = lambda kk, T: p[0] * T + p[1] * (p[2] * (kk) + np.sqrt(kk ** 2 + p[4] ** 2)) * T ** 0.5 + 0 * kk          # smooth surface, not nec. arbitrage-free
    k, T = np.array([-0.2, 0.0, 0.15]), 0.7
    h = 1e-4
    w, wk = wf(k, T), (wf(k + h, T) - wf(k - h, T)) / (2 * h)
    wkk = (wf(k + h, T) - 2 * w + wf(k - h, T)) / h ** 2
    wT = (wf(k, T + h) - wf(k, T - h)) / (2 * h)
    den = 1 - k * wk / w + 0.25 * (-0.25 - 1 / w + k ** 2 / w ** 2) * wk ** 2 + 0.5 * wkk
    ref = np.sqrt(wT / den)
    assert np.allclose(surface.local_volatility(wf, k, T), ref, rtol=2e-3)


def test_g1_model_free_implied_variance_replication_recovers_flat_volatility_and_total_variance():
    F, T, s = 1.0, 0.25, 0.3
    K = np.linspace(0.2, 3.0, 1401)
    Q = np.where(K < F, bs_call(F, K, T, s) - (F - K), bs_call(F, K, T, s))                  # OTM puts below, calls above (undiscounted)
    kv = surface.variance_swap_strike(F, T, 0.0, K, Q)
    assert abs(kv - s * s) < 2e-4                                                              # sigma^2 = 0.09
    br = volstrat.replication_bracket(F, T, 0.0, K, Q)
    assert abs(br["with_flat_wings"] - s * s) < 3e-5 and br["strike_variance"] <= br["with_flat_wings"] + 1e-12
    # SVI surface: model-free total variance must equal 2 * (int OTM / K^2) computed here with an own quadrature
    p = (0.02, 0.15, -0.4, 0.0, 0.25)
    kk = np.linspace(-6, 6, 6001)
    wk_ = svi_w(kk, *p)
    Kf = np.exp(kk)
    d1 = (-kk + wk_ / 2) / np.sqrt(wk_)
    call = N(d1) - Kf * N(d1 - np.sqrt(wk_))
    otm = np.where(kk < 0, call - (1 - Kf), call)
    own = 2 * np.trapezoid(otm / Kf, kk)                                                      # int OTM(K)/K^2 dK = int OTM/K dk
    mf = roughvol.model_free_total_variance(lambda x, T: svi_w(x, *p), 1.0)
    assert abs(mf["total_variance"] - own) < 2e-4
    # third route: W = -2 E[ln(S_T/F)] under the density implied by g (own formula)
    g = svi_g_analytic(kk, *p)
    dens = g / np.sqrt(2 * np.pi * wk_) * np.exp(-0.5 * (-kk / np.sqrt(wk_) - np.sqrt(wk_) / 2) ** 2)
    assert abs(-2 * np.trapezoid(kk * dens, kk) - mf["total_variance"]) < 2e-4
    # adversarial: strikes not straddling forward or unsorted
    with pytest.raises(ValueError):
        volstrat.replication_bracket(F, T, 0.0, K[K > 1.2], Q[K > 1.2])
    with pytest.raises(ValueError):
        volstrat.replication_bracket(F, T, 0.0, K[::-1], Q[::-1])


# ====================================================================================================================== GROUP 2
HESTON_SETS = [(0.04, 2.0, 0.04, 0.5, -0.7), (0.09, 1.0, 0.04, 1.0, -0.5), (0.02, 3.0, 0.05, 0.3, 0.2)]


@pytest.mark.parametrize("pr", HESTON_SETS)
@pytest.mark.parametrize("T", [0.25, 1.0, 3.0])
def test_g2_heston_fourier_paths_agree_with_independent_cos_pricer(pr, T):
    F = 100.0
    m = levy.Heston(**dict(zip(("v0", "kappa", "theta", "xi", "rho"), pr)))
    from src.derivatives import fourier
    for K in (70.0, 100.0, 140.0):
        ref = heston_cos_call(F, K, T, *pr)
        assert abs(float(fourier.price(m, F, K, T, 0.0, 0.0, True)) - ref) < 2e-6 * max(1, ref)          # Lewis path (adaptive truncation)
        assert abs(pricing.heston_price(F, K, T, 0.0, 0.0, *pr) - ref) < 2e-6 * max(1, ref)             # legacy Gil-Pelaez at moderate parameters
    # put-call parity with a rate/dividend: reuse the same COS call on the forward
    r, q = 0.03, 0.01
    Sx = F
    callp = pricing.heston_price(Sx, 95.0, T, r, q, *pr, call=True)
    putp = pricing.heston_price(Sx, 95.0, T, r, q, *pr, call=False)
    assert abs(callp - putp - (Sx * math.exp(-q * T) - 95.0 * math.exp(-r * T))) < 1e-9
    fwd = Sx * math.exp((r - q) * T)
    assert abs(callp - heston_cos_call(fwd, 95.0, T, *pr, df=math.exp(-r * T))) < 5e-6


def test_g2_heston_gil_pelaez_default_truncation_defect_negative_price_at_short_expiry_high_volvol():
    """Defect D1 (pricing.heston_price, ``upper=200`` default): at xi = 1, rho = -0.9, T = 0.02 the oscillatory tail beyond u = 200 is not negligible; the returned deep-OTM call is NEGATIVE and the ATM price
    is wrong in the 3rd digit, with no warning. The Lewis path in ``fourier`` (adaptive truncation) and my COS pricer agree with each other to 1e-9."""
    pr = (0.04, 2.0, 0.04, 1.0, -0.9)
    ref = heston_cos_call(100.0, 110.0, 0.02, *pr, Nn=8192)
    assert abs(float(levy and __import__("src.derivatives.fourier", fromlist=["x"]).price(levy.Heston(**dict(zip(("v0", "kappa", "theta", "xi", "rho"), pr))), 100.0, 110.0, 0.02, 0.0, 0.0, True)) - ref) < 1e-8
    got = pricing.heston_price(100.0, 110.0, 0.02, 0.0, 0.0, *pr)
    assert got >= 0.0 and abs(got - ref) < 1e-5, (got, ref)                                            # FAILS today: got = -0.00216


def test_g2_heston_gil_pelaez_extreme_volvol_one_year_is_now_correct_by_default_and_legacy_upper_still_wrong():
    """ROUND 3 REPLACEMENT (re-verifier). The round-2 test of this name asserted the DEFECT (default price off by > 5e-3 at this case, ``upper=200`` truncation) and failed by design once
    the fixer made the default truncation adaptive. It now asserts the CORRECTED behaviour at the same case, against two independent references (own COS and own Lewis quadrature); the explicit
    legacy ``upper=200`` still has the old truncation error (kept as a pin that the legacy path is unchanged and that ``upper=3000`` still cures it)."""
    pr = (0.02, 0.3, 0.03, 2.0, -0.8)                                                                   # Feller violated by a factor 220 (2 kappa theta = 0.018 vs xi^2 = 4)
    ref_cos = heston_cos_call(100.0, 100.0, 1.0, *pr, Nn=16384, L=25.0)
    ref_lewis = lewis_call(100.0, 100.0, 1.0, *pr)
    assert abs(ref_lewis - ref_cos) < 1e-5                                                              # two independent references (COS carries ~3e-6 truncation here)
    default = pricing.heston_price(100.0, 100.0, 1.0, 0.0, 0.0, *pr)
    assert abs(default - ref_lewis) < 1e-8 and abs(default - ref_cos) < 1e-5
    assert abs(pricing.heston_price(100.0, 100.0, 1.0, 0.0, 0.0, *pr, upper=3000.0) - ref_lewis) < 1e-8
    assert abs(pricing.heston_price(100.0, 100.0, 1.0, 0.0, 0.0, *pr, upper=200.0) - ref_lewis) > 5e-3   # legacy fixed truncation unchanged (explicit opt-in)


def lewis_call(F, K, T, v0, kappa, theta, xi, rho):
    """Lewis (2000) single-integral call price by adaptive quadrature over [0, 2e5] in 6 windows (own; independent of both the COS pricer and the Gil-Pelaez code)."""
    X = math.log(F / K)
    f = lambda u: np.real(np.exp(1j * u * X) * heston_cf_1993(u - 0.5j, T, v0, kappa, theta, xi, rho)) / (u * u + 0.25)
    tot, lo = 0.0, 0.0
    for hi in (50, 200, 1000, 5000, 2e4, 2e5):
        tot += integrate.quad(f, lo, hi, limit=1000, epsabs=1e-14, epsrel=1e-13)[0]
        lo = hi
    return F - math.sqrt(F * K) / math.pi * tot


def test_g2_round3_adaptive_heston_gil_pelaez_against_own_cos_and_lewis_on_a_grid_of_over_200_parameter_sets():
    """Re-verification of D1. 520 random parameter sets (about half survive the reference-agreement filter, >= 200 priced or refused) (T 0.02-5, strikes 30-250 % of spot depending on T, v0 1e-4-0.2, kappa 0.1-10, theta 3e-3-0.2, xi 0.1-2.8, rho incl. -0.99/-0.9/0.9 extremes,
    Feller-violating included) plus the known failing case and extreme vol-of-vol at T = 0.02..5. Reference = COS (two truncation settings) AND Lewis quadrature that agree to 1e-7 (sets where my
    own references disagree are skipped and counted). Contract: every set either prices within 2e-6 absolute of the reference, never negative, or raises ValueError (never a silent wrong value)."""
    import warnings
    rng = np.random.default_rng(11)
    sets = [(100.0, 110.0, 0.02, 0.04, 2.0, 0.04, 1.0, -0.9), (100.0, 100.0, 1.0, 0.02, 0.3, 0.03, 2.0, -0.8)]
    for _ in range(520):
        T = 10 ** rng.uniform(-1.7, 0.7)
        K = 100 * math.exp(rng.uniform(-1.0, 0.8) * (0.3 + math.sqrt(T)))
        sets.append((100.0, K, T, 10 ** rng.uniform(-4, -0.7), 10 ** rng.uniform(-1, 1.0), 10 ** rng.uniform(-2.5, -0.7), 10 ** rng.uniform(-1, 0.45),
                     float(rng.choice([rng.uniform(-0.99, 0.99), -0.99, -0.9, 0.9]))))
    for xi in (2.0, 3.0):
        for T in (0.02, 0.25, 1.0, 5.0):
            sets.append((100.0, 100.0, T, 0.04, 2.0, 0.04, xi, -0.9))
    priced = raised = skipped = 0
    worst = 0.0
    errs = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for S, K, T, v0, kappa, theta, xi, rho in sets:
            c1 = heston_cos_call(S, K, T, v0, kappa, theta, xi, rho, Nn=8192, L=12.0)
            c2 = heston_cos_call(S, K, T, v0, kappa, theta, xi, rho, Nn=16384, L=25.0)
            lw = lewis_call(S, K, T, v0, kappa, theta, xi, rho)
            if not (abs(c1 - c2) < 1e-8 and abs(c2 - lw) < 1e-7 and -1e-9 < c2 < S + 1e-9):
                skipped += 1
                continue
            try:
                p = pricing.heston_price(S, K, T, 0.0, 0.0, v0, kappa, theta, xi, rho)
            except ValueError:
                raised += 1
                continue
            assert p >= 0.0
            worst = max(worst, abs(p - lw))
            errs.append(abs(p - lw))
            priced += 1
    assert priced + raised >= 200, (priced, raised, skipped)
    assert worst < 2e-6, worst                                                                           # measured worst 1.43e-6 (= 1.4e-8 S) on a far-OTM call whose true price is 1e-14; median 3e-10, 99th pct 1.6e-7 (KNOWN LIMITATION: absolute, not relative, accuracy)
    assert np.percentile(errs, 99) < 5e-7 and np.median(errs) < 1e-8
    assert raised <= 0.15 * (priced + raised)                                                            # measured 21 of 236: short expiry with rho = +0.9 where the integrand decays too slowly


def test_g2_round3_heston_nonconvergence_and_arbitrage_guards_raise_valueerror_and_calibrate_behaviour():
    with pytest.raises(ValueError, match="not converged"):
        pricing.heston_price(100.0, 85.1365, 0.02426, 0.0, 0.0, 0.000345, 0.194, 0.1985, 0.226, 0.9)       # genuinely slow tail (rho = +0.9, T = 0.024): the explicit upper = 2e5 is not accurate either
    with pytest.raises(ValueError, match="no-arbitrage"):
        pricing.heston_price(100.0, 110.0, 0.02, 0.0, 0.0, 0.04, 2.0, 0.04, 1.0, -0.9, upper=200.0)       # legacy truncation: the old negative price is now refused instead of returned
    assert 0.0 <= pricing.heston_price(100.0, 110.0, 0.02, 0.0, 0.0, 0.04, 2.0, 0.04, 1.0, -0.9) < 1e-9     # true value 5.83e-11
    px = pricing.heston_price(100.0, [80.0, 100.0, 120.0], 0.5, 0.0, 0.0, 0.04, 2.0, 0.04, 0.5, -0.7)
    assert np.all(np.diff(px) < 0) and px[0] > 20.0                                                      # vector strikes: monotone decreasing
    # differential test against the old fixed upper=200 function on well-behaved parameters
    for T in (0.25, 1.0, 2.0):
        for K in (80.0, 100.0, 125.0):
            for pr in HESTON_SETS:
                assert abs(pricing.heston_price(100.0, K, T, 0.01, 0.0, *pr) - pricing.heston_price(100.0, K, T, 0.01, 0.0, *pr, upper=200.0)) < 5e-8
    # calibration still recovers a known parameter set (the adaptive windows cost ~1.3x: 5.4 s against 4.1 s on this 3x5 grid)
    from src.derivatives.iv import implied_vol
    strikes, exps, truth = np.array([80.0, 90.0, 100.0, 110.0, 120.0]), np.array([0.25, 0.5, 1.0]), (0.04, 1.5, 0.05, 0.6, -0.6)
    mk = np.array([implied_vol(pricing.heston_price(100.0, strikes, T, 0.0, 0.0, *truth), 100.0, strikes, T, 0.0, 0.0, True) for T in exps])
    c = pricing.heston_calibrate(100.0, strikes, exps, mk)
    assert c["rmse_vol"] < 1e-8 and abs(c["rho"] + 0.6) < 1e-4 and abs(c["xi"] - 0.6) < 1e-4
    # KNOWN LIMITATION pinned (D3, minor): from an extreme start on a very short-dated smile calibrate propagates the ValueError (the old code returned a garbage fit with rmse 1.0 silently)
    with pytest.raises(ValueError):
        pricing.heston_calibrate(100.0, np.array([85.0, 92.0, 100.0, 108.0, 115.0]), np.array([0.02, 0.05]), np.full((2, 5), 0.25) + np.array([0.03, 0.01, 0.0, -0.01, -0.02]), x0=(0.04, 2.0, 0.04, 3.0, 0.99))


def test_g2_heston_monte_carlo_martingale_price_and_euler_weak_convergence_against_cos_and_exact_moments():
    pr = (0.04, 2.0, 0.04, 0.5, -0.7)                                                               # Feller NOT satisfied (2 kappa theta = 0.16 < xi^2 = 0.25): Euler weak error is large and slow
    S0, T, r, q = 100.0, 1.0, 0.03, 0.01
    ref = heston_cos_call(S0 * math.exp((r - q) * T), 100.0, T, *pr, df=math.exp(-r * T))
    bias, se_mean, evb = {}, {}, {}
    for steps in (8, 16, 32, 64):
        prices = []
        for seed in (1, 2, 3):
            S, v = pricing.heston_simulate(S0, T, r, q, *pr, steps=steps, n_paths=200_000, seed=seed)
            disc = S[:, -1] * math.exp(-(r - q) * T)
            assert abs(disc.mean() - S0) < 4.5 * disc.std(ddof=1) / math.sqrt(len(disc))             # martingale of the discounted ex-dividend price at every step size
            pay = np.maximum(S[:, -1] - 100.0, 0.0) * math.exp(-r * T)
            prices.append(pay.mean())
            se1 = pay.std(ddof=1) / math.sqrt(len(pay))
            evb.setdefault(steps, []).append(abs(v[:, -1].mean() - (pr[2] + (pr[0] - pr[2]) * math.exp(-pr[1] * T))))
        bias[steps] = float(np.mean(prices) - ref)
        se_mean[steps] = se1 / math.sqrt(3)
    assert bias[8] > 5 * se_mean[8] and bias[8] > bias[16] > bias[32] > 0                           # a visible, monotonically shrinking weak error (3 seeds x 200k paths: seeds 1,2,3)
    assert np.mean(evb[8]) > np.mean(evb[16]) > np.mean(evb[64]) and np.mean(evb[64]) < 1.2e-3          # the first moment of the (negative-allowed) variance converges too
    assert bias[64] < 0.04 and bias[64] < bias[8] / 4                                                # at least ~first order overall (8 -> 64 steps: factor 8 in dt)


def test_g2_feller_violated_heston_simulation_stays_finite_and_prices_inside_monte_carlo_error():
    pr = (0.04, 0.5, 0.04, 1.2, -0.6)                                                               # 2 kappa theta = 0.04 < xi^2 = 1.44
    assert 2 * pr[1] * pr[2] < pr[3] ** 2
    S, v = pricing.heston_simulate(100.0, 1.0, 0.0, 0.0, *pr, steps=400, n_paths=100_000, seed=1)
    assert np.isfinite(S).all() and (S > 0).all() and np.isfinite(v).all()
    assert (v < 0).any()                                                                              # raw variance does go negative (truncation only in drift/diffusion): disclosed behaviour
    pay = np.maximum(S[:, -1] - 100.0, 0.0)
    ref = heston_cos_call(100.0, 100.0, 1.0, *pr, Nn=8192, L=20.0)
    assert abs(pay.mean() - ref) < 4.5 * pay.std(ddof=1) / math.sqrt(len(pay)) + 0.05                  # Euler bias at 400 steps near the boundary: allowance 0.05 on a price near 6


def test_g2_rough_bergomi_forward_variance_martingale_and_integrated_variance_moments_against_own_quadrature():
    H, eta, rho, xi0, T, n = 0.2, 0.6, -0.7, 0.04, 1.0, 40
    rb = roughvol.RoughBergomi(H, eta, rho, xi0)
    sim = rb.simulate(T, n, 60_000, seed=11, antithetic=True)
    t = sim["grid"]
    # E V_t = xi0 for every t (the exponent -eta^2 t^{2H}/2 is the exact variance of eta W~_t)
    V_mean = sim["mean_V"]
    assert np.max(np.abs(V_mean / xi0 - 1)) < 0.02
    # own covariance of W~ by direct quadrature: Cov(W~s, W~t) = 2H int_0^s ((s-u)(t-u))^{H-1/2} du
    a = H - 0.5
    def cov(s_, t_):
        s_, t_ = min(s_, t_), max(s_, t_)
        if s_ == t_:
            return s_ ** (2 * H)
        return 2 * H * integrate.quad(lambda u: (t_ - u) ** a, 0, s_, weight="alg", wvar=(0.0, a), limit=200)[0]      # (s-u)^a handled by the algebraic weight
    assert abs(cov(0.3, 0.9) - float(roughvol.volterra_cov(0.3, 0.9, H))) < 1e-6
    idx = n
    dt = T / n
    C = np.array([[cov(t[i], t[j]) if i and j else 0.0 for j in range(n)] for i in range(n)])             # left points t_0..t_{n-1}
    var_theory = xi0 ** 2 * dt ** 2 * np.sum(np.exp(eta ** 2 * C) - 1.0) + 0.0
    # t_0 row/col contribute (exp(0) - 1) = 0, so the formula is exact for the left-point sum
    iv = sim["int_v"][:, idx]
    assert abs(iv.mean() - xi0 * T * (1 - 0.0)) < 4.5 * iv.std(ddof=1) / math.sqrt(len(iv)) + 1e-12 and abs(iv.mean() / (xi0 * dt * n) - 1) < 0.01
    se_var = iv.var(ddof=1) * math.sqrt(2.0 / len(iv)) * 3.0                                            # generous (heavy-tailed): 3x the Gaussian standard error
    assert abs(iv.var(ddof=1) - var_theory) < max(4.5 * se_var, 0.05 * var_theory), (iv.var(ddof=1), var_theory)


def test_g2_rough_bergomi_simulated_price_is_martingale_corrected_and_converges_in_paths_with_se_scaling():
    rb = roughvol.RoughBergomi(0.1, 0.5, -0.8, 0.04)
    ses = []
    for n_paths in (5_000, 20_000, 80_000):
        out = rb.price([1.0], 0.5, n_steps=25, n_paths=n_paths, seed=3)
        ses.append(out["se"][0])
    assert 1.7 < ses[0] / ses[1] < 2.3 and 1.7 < ses[1] / ses[2] < 2.3                                  # SE ~ N^{-1/2}
    sim = rb.simulate(0.5, 25, 80_000, seed=3)
    S = np.exp(sim["x"][:, -1])
    assert abs(S.mean() - 1.0) < 4.5 * S.std(ddof=1) / math.sqrt(len(S))                                # E exp(x_T) = 1 without any correction (martingale of the simulated price)
    # ATM price positive, below the Black upper bound F, above intrinsic 0, call-put parity through the estimator on both sides
    c = rb.price_from(sim, 25, [0.9, 1.0, 1.1], 1.0, True)["price"]
    p = rb.price_from(sim, 25, [0.9, 1.0, 1.1], 1.0, False)["price"]
    assert np.all(c > 0) and np.all(c < 1)
    assert np.max(np.abs(c - p - (1.0 - np.array([0.9, 1.0, 1.1])))) < 2e-3


@pytest.mark.parametrize("H", [0.1, 0.3, 0.5, 0.7])
def test_g2_hurst_recovery_on_exact_fractional_brownian_motion_over_seeds(H):
    est = []
    for seed in range(12):
        x = roughvol.simulate_fbm(H, 1500, seed=seed)
        est.append(roughvol.estimate_hurst(x)["H"])
    est = np.array(est)
    se = est.std(ddof=1) / math.sqrt(len(est))
    assert abs(est.mean() - H) < max(4 * se, 0.03), (H, est.mean(), se)


def test_g2_fbm_covariance_matches_closed_form_and_rough_heston_mean_variance_matches_own_mittag_leffler():
    H = 0.3
    # own empirical covariance of the exact fBm simulator at three lags (many seeds): Cov(B_s, B_t) = (s^2H + t^2H - |t-s|^2H)/2
    X = np.array([roughvol.simulate_fbm(H, 40, seed=s)[[10, 20, 40]] for s in range(4000)])
    C = np.cov(X.T)
    th = lambda s, t: 0.5 * (s ** (2 * H) + t ** (2 * H) - abs(t - s) ** (2 * H))
    for (i, a), (j, b) in [((0, 10), (1, 20)), ((0, 10), (2, 40)), ((1, 20), (2, 40)), ((2, 40), (2, 40))]:
        assert abs(C[i, j] - th(a, b)) < 0.1 * th(a, b)
    m = roughvol.RoughHeston(0.09, 1.5, 0.04, 0.4, -0.6, 0.1)
    al = 0.6
    ml = lambda z: sum(z ** j / special.gamma(al * j + 1) for j in range(160))
    tt = np.array([0.1, 0.5, 1.0, 2.0])
    own = 0.04 + 0.05 * np.array([ml(-1.5 * x ** al) for x in tt])
    assert np.max(np.abs(m.mean_variance(tt) - own)) < 1e-10
    # E[X_T] = -1/2 int_0^T E V dt must equal the derivative of the characteristic function at 0 (independent consistency of the Riccati solution with the mean-variance formula)
    T, h = 1.0, 1e-4
    cfp, cfm = m.cf(np.array([h, -h]), T, 800)
    ex = float(np.imag(cfp - cfm) / (2 * h))
    own_int = integrate.quad(lambda x: 0.04 + 0.05 * ml(-1.5 * x ** al), 0, T)[0]
    assert abs(ex + 0.5 * own_int) < 2e-5
    assert abs(m.cf(-1j, T, 400)[0] - 1) < 1e-8                                                          # martingale: cf at a = -i is 1


def test_g2_rough_heston_reduces_to_heston_at_h_half_with_second_order_convergence_in_time_steps():
    pr = (0.04, 2.0, 0.04, 0.5, -0.7)
    K = np.array([0.8, 0.9, 1.0, 1.1, 1.2])
    ref = np.array([heston_cos_call(1.0, k, 1.0, *pr) for k in K])
    err = []
    for n in (25, 50, 100, 200):
        c = roughvol.RoughHeston(0.04, 2.0, 0.04, 0.5, -0.7, 0.5).call_prices(K, 1.0, 1.0, n_steps=n)
        err.append(np.max(np.abs(c - ref)))
    assert err[-1] < 2e-6
    rates = [math.log(err[i] / err[i + 1], 2) for i in range(3)]
    assert all(1.7 < r_ < 2.4 for r_ in rates), rates                                                    # Adams scheme at alpha = 1: order 2


def test_g2_rough_heston_adversarial_inputs_and_instability_is_refused_not_silent():
    for bad in (dict(v0=-0.1), dict(nu=0.0), dict(rho=1.0), dict(H=0.6), dict(H=0.0)):
        kw = dict(v0=0.04, lam=1.0, theta=0.04, nu=0.4, rho=-0.5, H=0.1)
        kw.update(bad)
        with pytest.raises(ValueError):
            roughvol.RoughHeston(**kw)
    rh = roughvol.RoughHeston(0.04, 1.0, 0.04, 1.5, -0.9, 0.05)
    out = None
    try:
        out = rh.call_prices(np.array([0.9, 1.0, 1.1]), 0.05, 1.0, n_steps=20)
    except ValueError:
        pass
    assert out is None or (np.all(np.isfinite(out)) and np.all(out >= -1e-6))                          # either refuses or returns finite non-negative prices


# ====================================================================================================================== GROUP 3
HP = dict(T=0.5, v0=0.06, kappa=2.0, theta=0.04, xi=0.6)


def _own_heston_pr(**kw):
    p = dict(HP)
    p.update(kw)
    return p


def test_g3_variance_swap_fair_strike_replication_from_priced_options_equals_analytic_closed_form():
    """Model-free replication (2/T) int OTM/K^2 dK on Heston prices computed by my COS pricer equals E[(1/T) int v dt] = theta + (v0-theta)(1-e^{-kT})/(kT) (continuous paths: exact)."""
    p = _own_heston_pr()
    F, T = 1.0, p["T"]
    analytic = p["theta"] + (p["v0"] - p["theta"]) * (1 - math.exp(-p["kappa"] * T)) / (p["kappa"] * T)
    assert abs(volstrat.heston_variance_swap_strike(T, p["v0"], p["kappa"], p["theta"], p["xi"]) - analytic) < 1e-14
    rho = -0.7
    K = np.exp(np.linspace(-3.5, 2.5, 1201))
    c = np.array([heston_cos_call(F, k, T, p["v0"], p["kappa"], p["theta"], p["xi"], rho, Nn=4096, L=24.0) for k in K])
    Q = np.where(K < F, c - (F - K), c)
    own = 2.0 / T * np.trapezoid(Q / K ** 2, K)
    assert abs(own - analytic) < 3e-4                                                                  # discretisation + truncation of the strip
    got = surface.variance_swap_strike(F, T, 0.0, K, Q)
    assert abs(got - analytic) < 3e-4
    # xi and rho do not matter for the fair VARIANCE strike (zero jumps): a different rho gives the same replication value
    c2 = np.array([heston_cos_call(F, k, T, p["v0"], p["kappa"], p["theta"], p["xi"], 0.3, Nn=4096, L=24.0) for k in K[::6]])
    K6 = K[::6]
    Q2 = np.where(K6 < F, c2 - (F - K6), c2)
    assert abs(2.0 / T * np.trapezoid(Q2 / K6 ** 2, K6) - analytic) < 2e-3


def test_g3_variance_and_volatility_swap_against_exact_cir_monte_carlo_with_standard_errors():
    p = _own_heston_pr()
    T, n = p["T"], 200
    rng = np.random.default_rng(321)
    v = cir_exact_paths(p["v0"], p["kappa"], p["theta"], p["xi"], T, n, 200_000, rng)
    rv = (T / n) * (0.5 * v[:, 0] + v[:, 1:-1].sum(axis=1) + 0.5 * v[:, -1]) / T                       # trapezoid realised variance, annualised
    kvar = volstrat.heston_variance_swap_strike(T, p["v0"], p["kappa"], p["theta"], p["xi"])
    se = rv.std(ddof=1) / math.sqrt(len(rv))
    assert abs(rv.mean() - kvar) < 4.5 * se + 2e-6
    res = volstrat.heston_volatility_swap_strike(T, p["v0"], p["kappa"], p["theta"], p["xi"])
    vol = np.sqrt(rv)
    sev = vol.std(ddof=1) / math.sqrt(len(vol))
    assert abs(vol.mean() - res["volatility_swap_strike"]) < 4.5 * sev + 5e-5                            # trapezoid bias in dt = T/200 is ~1e-6 for these parameters
    assert 0 < res["convexity_gap"] and res["volatility_swap_strike"] < math.sqrt(kvar)               # Jensen: E sqrt(RV) < sqrt(E RV) strictly for xi > 0
    # Brockhaus-Long second-order approximation: close to exact for small vol-of-vol, error ~ O(xi^4)
    errs = [abs(volstrat.heston_volatility_swap_strike(T, p["v0"], p["kappa"], p["theta"], x)["approximation_error"]) for x in (0.4, 0.2, 0.1)]
    assert 6.0 < errs[0] / errs[1] < 20.0 and 6.0 < errs[1] / errs[2] < 20.0                         # fourth order in xi: the approximation is a second-order expansion of the exact value
    assert abs(res["approximation_error"]) < 0.25 * res["convexity_gap"]
    # closed-form variance of RV against MC (own sample variance, SE of a variance ~ var sqrt(2/n) for near-Gaussian)
    var_mc = rv.var(ddof=1)
    assert abs(var_mc - res["variance_of_rv"]) < 4.5 * var_mc * math.sqrt((rv.var() and (1 + 0.5 * (np.mean(((rv - rv.mean()) / rv.std()) ** 4) - 3))) * 2 / len(rv))
    # xi -> 0: deterministic variance, vol swap strike = sqrt(var swap strike), gap -> 0 quadratically
    gaps = [volstrat.heston_volatility_swap_strike(T, p["v0"], p["kappa"], p["theta"], x)["convexity_gap"] for x in (0.4, 0.2, 0.1)]
    assert gaps[0] > gaps[1] > gaps[2] and 3.0 < gaps[0] / gaps[1] < 5.0 and 3.0 < gaps[1] / gaps[2] < 5.0     # ~ xi^2
    assert abs(volstrat.heston_volatility_swap_strike(T, p["v0"], p["kappa"], p["theta"], 1e-4)["convexity_gap"]) < 1e-7


def test_g3_variance_of_integrated_variance_and_laplace_transform_checked_against_own_ode_and_mc():
    p = _own_heston_pr()
    T = p["T"]
    # own Riccati ODE for E exp(-s int v) = exp(-A - B v0): B' = s - kappa B - xi^2 B^2 / 2, A' = kappa theta B
    for s in (0.5, 5.0, 40.0):
        sol = integrate.solve_ivp(lambda t, y: [s - p["kappa"] * y[0] - 0.5 * p["xi"] ** 2 * y[0] ** 2, p["kappa"] * p["theta"] * y[0]], [0, T], [0.0, 0.0], rtol=1e-11, atol=1e-13)
        ref = math.exp(-sol.y[1, -1] - sol.y[0, -1] * p["v0"])
        assert abs(float(volstrat.heston_laplace_integrated_variance(s, T, p["v0"], p["kappa"], p["theta"], p["xi"])[0]) - ref) < 1e-9
    rng = np.random.default_rng(99)
    v = cir_exact_paths(p["v0"], p["kappa"], p["theta"], p["xi"], T, 200, 200_000, rng)
    iv = (T / 200) * (0.5 * v[:, 0] + v[:, 1:-1].sum(axis=1) + 0.5 * v[:, -1])
    exact = volstrat.heston_variance_of_integrated_variance(T, p["v0"], p["kappa"], p["theta"], p["xi"])
    k4 = np.mean(((iv - iv.mean()) / iv.std()) ** 4)
    assert abs(iv.var(ddof=1) - exact) < 4.5 * exact * math.sqrt((k4 - 1) / len(iv))
    # limit xi -> 0 is exactly zero variance, and the value is non-negative for tiny xi (earlier implementation lost the sign)
    assert volstrat.heston_variance_of_integrated_variance(T, p["v0"], p["kappa"], p["theta"], 0.0) == 0.0
    assert volstrat.heston_variance_of_integrated_variance(T, p["v0"], p["kappa"], p["theta"], 1e-6) >= 0.0
    for bad in (dict(T=0.0), dict(kappa=0.0), dict(xi=-1.0), dict(v0=-0.01)):
        kw = dict(T=T, v0=p["v0"], kappa=p["kappa"], theta=p["theta"], xi=p["xi"])
        kw.update(bad)
        with pytest.raises(ValueError):
            volstrat.heston_variance_of_integrated_variance(**kw)


def test_g3_swap_marking_identities_and_vega_variance_notional_conversion():
    K = 0.04
    # t = 0: value = N e^{-rT} (fwd - K); zero at the fair strike
    assert abs(volstrat.variance_swap_value(0.0, 1.0, 0.0, K, K, 1.0, 0.03)) < 1e-15
    assert abs(volstrat.variance_swap_value(0.0, 1.0, 0.0, 0.05, K, 2.0, 0.03) - 2.0 * math.exp(-0.03) * 0.01) < 1e-15
    # t = T: payoff N (RV - K) undiscounted, forward irrelevant
    assert abs(volstrat.variance_swap_value(1.0, 1.0, 0.05, 123.0, K, 3.0, 0.03) - 3.0 * 0.01) < 1e-15
    # linearity in realised variance accrual: shifting the accrued variance by d changes value by N e^{-r(T-t)} (t/T) d
    a = volstrat.variance_swap_value(0.4, 1.0, 0.05, 0.04, K, 1.0, 0.02)
    b = volstrat.variance_swap_value(0.4, 1.0, 0.06, 0.04, K, 1.0, 0.02)
    assert abs((b - a) - math.exp(-0.02 * 0.6) * 0.4 * 0.01) < 1e-14
    for bad in ((1.5, 1.0), (-0.1, 1.0), (0.5, 0.0)):
        with pytest.raises(ValueError):
            volstrat.variance_swap_value(bad[0], bad[1], 0.04, 0.04, K)
    # vega notional <-> variance notional: a 1-point vol move around K_vol (d var = 2 K dvol) pays N_vega
    kvol, nv = 0.2, 100_000.0
    nvar = volstrat.vega_to_variance_notional(nv, kvol)
    assert abs(nvar * 2 * kvol * 0.01 - nv * 0.01) < 1e-9                                         # first-order: dvar = 2 K dvol, so N_var * 2 K * dvol = N_vega * dvol
    assert abs(nvar - nv / (2 * kvol)) < 1e-9
    with pytest.raises(ValueError):
        volstrat.vega_to_variance_notional(1.0, 0.0)


def test_g3_implied_correlation_dispersion_identity_and_roll_term_structure_decomposition():
    from src.derivatives import volatility
    rng = np.random.default_rng(3)
    for _ in range(50):
        n = int(rng.integers(3, 12))
        w = rng.uniform(0.05, 1.0, n); w /= w.sum()
        s = rng.uniform(0.1, 0.6, n)
        rho = rng.uniform(-0.05, 0.95)
        C = np.full((n, n), rho); np.fill_diagonal(C, 1.0)
        ws = w * s
        idx = math.sqrt(ws @ C @ ws)                                                                    # index vol with an equicorrelation matrix (own)
        assert abs(volatility.implied_correlation(idx, s, w) - rho) < 1e-10
    # dispersion worlds: null world -> premium recovered ~ 0 ; positive premium recovered
    d0 = volstrat.dispersion_study(n_worlds=6, n_assets=8, n_days=630, implied_corr_premium=0.0, seed=5)
    d1 = volstrat.dispersion_study(n_worlds=6, n_assets=8, n_days=630, implied_corr_premium=0.15, seed=5)
    assert abs(d0["recovered_corr_premium"]) < 0.03 and abs(d1["recovered_corr_premium"] - 0.15) < 0.04
    assert d1["mean_before_cost"] > d0["mean_before_cost"] and d1["mean_after_cost"] <= d1["mean_before_cost"] + 1e-12   # costs only reduce P&L
    # carry/roll: forward vol identity w_back = w_front + fv^2 (T_b - T_f)  on a flat-smile chain with known ATM vols
    import pandas as pd
    def chain(vols, days):
        rows = []
        for d, sg in zip(days, vols):
            T = d / 365.0
            for k in np.linspace(-0.5, 0.5, 21):
                rows.append(dict(expiry=pd.Timestamp("2024-01-01") + pd.Timedelta(days=d), T=T, right="P" if k <= 0 else "C", k=k, iv=sg, bid=1.0))
        return pd.DataFrame(rows)
    ch = chain([0.20, 0.22, 0.25], [20, 40, 100])
    sig = volstrat.smile_signals(ch, front_days=30.0, back_days=90.0)
    tw = lambda d: np.interp(d / 365.0, [20 / 365, 40 / 365, 100 / 365], np.array([0.20, 0.22, 0.25]) ** 2 * np.array([20, 40, 100]) / 365.0)
    # constant maturity ATM vols from linear interpolation of total variance between the bracketing expiries (own)
    w30 = (0.20 ** 2 * 20 + (0.22 ** 2 * 40 - 0.20 ** 2 * 20) * (30 - 20) / 20) / 365.0
    w90 = (0.22 ** 2 * 40 + (0.25 ** 2 * 100 - 0.22 ** 2 * 40) * (90 - 40) / 60) / 365.0
    assert abs(sig["atm_front"] - math.sqrt(w30 / (30 / 365.0))) < 1e-12 and abs(sig["atm_back"] - math.sqrt(w90 / (90 / 365.0))) < 1e-12
    assert abs(sig["term_slope"] - (sig["atm_back"] - sig["atm_front"])) < 1e-15
    assert abs(sig["forward_vol"] ** 2 * (60 / 365.0) - (w90 - w30)) < 1e-12                            # decomposition: back total variance = front + forward variance over the roll interval
    assert abs(sig["rr"]) < 1e-12 and abs(sig["bf"]) < 1e-12                                            # flat smiles: no skew, no butterfly
    # calendar arbitrage in the quotes -> forward vol is NaN, not a number
    bad = volstrat.smile_signals(chain([0.30, 0.10, 0.10], [20, 40, 100]))
    assert math.isnan(bad["forward_vol"])
    # empty or one-expiry chain -> NaN everywhere (no silent numbers)
    one = volstrat.smile_signals(chain([0.2], [20]))
    assert all(math.isnan(v) for v in one.values())


# ====================================================================================================================== GROUP 4
GH_X, GH_W = np.polynomial.hermite_e.hermegauss(120)
GH_W = GH_W / GH_W.sum()


def _bs_gamma(S, K, tau, s):
    d1 = (np.log(S / K) + 0.5 * s * s * tau) / (s * np.sqrt(tau))
    return np.exp(-0.5 * d1 * d1) / math.sqrt(2 * math.pi) / (S * s * math.sqrt(tau))


def _E_over_lognormal(fn, S0, s, t):
    """E fn(S_t) for S_t = S0 exp(-s^2 t/2 + s sqrt(t) Z) by Gauss-Hermite (zero drift)."""
    S = S0 * np.exp(-0.5 * s * s * t + s * math.sqrt(t) * GH_X)
    return float(np.sum(GH_W * fn(S)))


def test_g4_discrete_delta_hedge_error_has_zero_mean_and_variance_matching_own_closed_form_and_sqrt_n_scaling():
    S0, K, T, s = 100.0, 100.0, 0.5, 0.2
    stds = {}
    for N_ in (25, 50, 100, 200):
        res = costs.simulate_hedging(S0, K, T, 0.0, 0.0, s, 0.0, N_, 40_000, "delta", seed=11)
        dt = T / N_
        # Var ~ (1/2) s^4 dt^2 sum_i E[(Gamma_i S_i^2)^2]  (each step error ~ (1/2) Gamma S^2 s^2 dt (Z^2 - 1), Var(Z^2) = 2, steps uncorrelated)
        var_th = 0.5 * s ** 4 * dt ** 2 * sum(_E_over_lognormal(lambda S, tau=T - i * dt: (_bs_gamma(S, K, tau, s) * S * S) ** 2, S0, s, i * dt) for i in range(N_))
        assert abs(res["mean"]) < 4.5 * res["se"] + 1e-3                                              # a sold option hedged at its own price: zero expected error
        assert abs(res["std"] / math.sqrt(var_th) - 1) < 0.10, (N_, res["std"], math.sqrt(var_th))
        stds[N_] = res["std"]
    slope = np.polyfit(np.log([25, 50, 100, 200]), np.log([stds[n] for n in (25, 50, 100, 200)]), 1)[0]
    assert -0.58 < slope < -0.42                                                                       # error std ~ N^{-1/2} in the rebalance frequency (seed 11, 40k paths each: SE of each std ~0.4 %)


def test_g4_delta_hedge_without_costs_converges_exactly_for_deep_otm_and_itm_and_refuses_bad_inputs():
    # deep ITM call replicated almost exactly (gamma ~ 0); deep OTM likewise
    for K in (50.0, 200.0):
        res = costs.simulate_hedging(100.0, K, 0.5, 0.0, 0.0, 0.2, 0.0, 50, 10_000, "delta", seed=3)
        assert res["std"] < 0.01 * max(1.0, res["premium"]) + 0.01
    with pytest.raises(ValueError):
        costs.simulate_hedging(100.0, 100.0, 0.5, 0.0, 0.0, 0.2, 0.0, 50, 100, "bogus")
    with pytest.raises(ValueError):
        costs.leland_number(-0.2, 0.01, 0.001)
    with pytest.raises(ValueError):
        costs.leland_number(0.2, 0.0, 0.001)
    with pytest.raises(ValueError):
        costs.whalley_wilmott_band(100.0, 100.0, 0.5, 0.0, 0.0, 0.2, 0.001, 0.0)                    # zero risk aversion


def test_g4_expected_hedging_cost_matches_own_asymptotics_and_scales_like_inverse_sqrt_dt():
    S0, K, T, s, kap = 100.0, 100.0, 0.5, 0.2, 0.001
    got = {}
    for N_ in (25, 100):
        dt = T / N_
        res = costs.simulate_hedging(S0, K, T, 0.0, 0.0, s, kap, N_, 40_000, "delta", seed=5)
        # E cost ~ kap sqrt(2/pi) s sqrt(dt) sum_i E[S_i^2 Gamma_i] (interior trades) + boundary trades (initial purchase kap S0 delta_0, liquidation kap E[S_N delta_{N-1}])
        interior = sum(_E_over_lognormal(lambda S, tau=T - i * dt: S * S * _bs_gamma(S, K, tau, s), S0, s, i * dt) for i in range(1, N_))
        d0 = float(N((math.log(S0 / K) + 0.5 * s * s * T) / (s * math.sqrt(T))))
        bound = kap * S0 * d0 + kap * _E_over_lognormal(lambda S: S * N((np.log(S / K) + 0.5 * s * s * dt) / (s * math.sqrt(dt))), S0, s, T - dt)
        th = kap * math.sqrt(2 / math.pi) * s * math.sqrt(dt) * interior + bound
        got[N_] = res["cost"]
        assert abs(res["cost"] / th - 1) < 0.06, (N_, res["cost"], th)
    interior_ratio = (got[100] - got[25])                                                              # more rebalancing costs more
    assert interior_ratio > 0 and 1.5 < (got[100] - 0.0) / got[25] < 2.1                               # ~ sqrt(100/25) = 2 once the O(1) boundary part is added


def test_g4_leland_formulas_against_closed_forms_and_pde_and_monte_carlo():
    S, K, T, r, q, s, kap, dt = 100.0, 100.0, 0.5, 0.02, 0.0, 0.2, 0.001, 0.5 / 100
    le = 2 * math.sqrt(2 / math.pi) * kap / (s * math.sqrt(dt))                                       # Leland number with ROUND-TRIP cost 2 kap
    assert abs(costs.leland_number(s, dt, kap) - le) < 1e-14
    assert abs(costs.leland_sigma(s, dt, kap, "sell") - s * math.sqrt(1 + le)) < 1e-14 and abs(costs.leland_sigma(s, dt, kap, "buy") - s * math.sqrt(1 - le)) < 1e-14
    ref = float(bs_call(S * math.exp(r * T), K, T, s * math.sqrt(1 + le), math.exp(-r * T)))
    assert abs(costs.leland_price(S, K, T, r, q, s, kap, dt, True, "sell") - ref) < 1e-10
    assert costs.leland_price(S, K, T, r, q, s, kap, dt) > costs.leland_price(S, K, T, r, q, s, 0.0, dt) > costs.leland_price(S, K, T, r, q, s, kap, dt, side="buy")
    with pytest.raises(ValueError):
        costs.leland_sigma(s, 1e-6, 0.01, "buy")                                                     # Le >= 1: no replication for a buyer
    # nonlinear PDE for a single call: constant-gamma sign => agrees with the closed form at adjusted vol
    pde = costs.leland_pde(S, [K], [1.0], T, r, q, s, kap, dt, "sell", n_space=800, n_time=400)
    assert abs(pde["price"] - ref) < 2e-3 * ref
    # seller hedging at Leland vol gets back the costs: mean P&L ~ 0 (delta hedge at nominal vol sold at nominal price loses ~ the expected cost)
    lel = costs.simulate_hedging(S, K, T, r, q, s, kap, 100, 40_000, "leland", seed=9)
    dl = costs.simulate_hedging(S, K, T, r, q, s, kap, 100, 40_000, "delta", seed=9)
    # Leland's argument covers the INTERIOR re-hedges only; the initial purchase and the final liquidation cost kap S (delta_0 + E[S_T delta_{N-1}]/S) are not recouped: own value of that boundary cost
    d0 = float(N((math.log(S / K) + (r + 0.5 * s * s) * T) / (s * math.sqrt(T))))
    bound = kap * S * d0 + kap * S * d0 * 1.0
    assert dl["mean"] < -0.8 * dl["cost"]                                                              # unadjusted delta hedge sold at the frictionless price loses ~ its whole expected cost
    assert lel["mean"] > dl["mean"] + 0.6 * dl["cost"]                                                 # the Leland adjustment recovers the bulk
    assert abs(lel["mean"] + bound) < 4.5 * lel["se"] + 0.03, (lel["mean"], bound)                       # residual = boundary trades (measured -0.112 vs 0.11)


def test_g4_whalley_wilmott_band_against_own_formula_and_scaling_laws():
    S, K, tau, r, q, s = 100.0, 100.0, 0.5, 0.03, 0.0, 0.2
    d1 = (math.log(S / K) + (r - q + 0.5 * s * s) * tau) / (s * math.sqrt(tau))
    gam = math.exp(-0.5 * d1 * d1) / math.sqrt(2 * math.pi) / (S * s * math.sqrt(tau))
    for kap, ra in ((0.001, 1.0), (0.004, 1.0), (0.001, 4.0)):
        delta, half = costs.whalley_wilmott_band(S, K, tau, r, q, s, kap, ra)
        ref = (1.5 * math.exp(-r * tau) * kap * S * gam ** 2 / ra) ** (1 / 3)
        assert abs(float(half) - ref) < 1e-12 and abs(float(delta) - float(N(d1))) < 1e-12
    h = lambda kap, ra: float(costs.whalley_wilmott_band(S, K, tau, r, q, s, kap, ra)[1])
    assert abs(h(0.008, 1.0) / h(0.001, 1.0) - 2.0) < 1e-9 and abs(h(0.001, 8.0) / h(0.001, 1.0) - 0.5) < 1e-9          # cost^{1/3}, risk_aversion^{-1/3}
    # simulation: band strategy trades less than continuous delta and its cost is lower
    band = costs.simulate_hedging(S, K, 0.5, r, 0.0, s, 0.002, 100, 20_000, "band", risk_aversion=1.0, seed=2)
    dl = costs.simulate_hedging(S, K, 0.5, r, 0.0, s, 0.002, 100, 20_000, "delta", seed=2)
    assert band["trades"] < dl["trades"] and band["cost"] < dl["cost"]


def test_g4_delta_gamma_vega_neutral_hedge_has_zero_greeks_by_own_finite_differences_and_error_order():
    S, r, q, s = 100.0, 0.02, 0.0, 0.25
    book = [{"type": "option", "K": 100.0, "T": 0.5, "call": True, "qty": -10.0}, {"type": "option", "K": 95.0, "T": 0.5, "call": False, "qty": 5.0}]
    hedges = [{"type": "stock"}, {"type": "option", "K": 110.0, "T": 0.5, "call": True}, {"type": "option", "K": 90.0, "T": 1.0, "call": False}]
    gb = {}
    pr = lambda S_, K_, T_, v, call: float(pricing.bsm_price(S_, K_, T_, r, q, v, call))
    def total(S_, v, qty=None):
        val = sum(p["qty"] * pr(S_, p["K"], p["T"], v, p["call"]) for p in book)
        if qty is not None:
            val += qty[0] * S_ + sum(qty[j] * pr(S_, h["K"], h["T"], v, h["call"]) for j, h in zip((1, 2), hedges[1:]))
        return val
    def greeks_fd(qty):
        hS, hv = 1e-2, 1e-4
        d = (total(S + hS, s, qty) - total(S - hS, s, qty)) / (2 * hS)
        g = (total(S + hS, s, qty) - 2 * total(S, s, qty) + total(S - hS, s, qty)) / hS ** 2
        v = (total(S, s + hv, qty) - total(S, s - hv, qty)) / (2 * hv)
        return d, g, v
    d0, g0, v0 = greeks_fd(None)
    sol = hedging.solve_neutral({"delta": d0, "gamma": g0, "vega": v0}, hedges, S, r, q, s)
    d1, g1, v1 = greeks_fd(sol["quantities"])
    assert abs(d1) < 1e-4 * max(1, abs(d0)) and abs(g1) < 5e-4 * max(1, abs(g0)) and abs(v1) < 1e-3 * max(1, abs(v0)), (d1, g1, v1)
    st = hedging.static_hedge_errors(book, {"dgv": hedges, "d": hedges[:1], "dg": hedges[:2]}, S, r, q, s, vol_shock_ratio=0.0)
    lv = st["levels"]
    assert lv["d"]["order"] > 1.7 and lv["dg"]["order"] > 2.7                                          # delta: error O(shock^2); delta-gamma: O(shock^3)
    assert max(lv["dgv"]["errors"]) < max(lv["dg"]["errors"]) * 1.0001 and max(lv["dg"]["errors"]) < max(lv["d"]["errors"])
    # singular system: two identical instruments cannot neutralise two greeks
    with pytest.raises(ValueError):
        hedging.solve_neutral({"delta": 1.0, "gamma": 1.0}, [hedges[1], hedges[1]], S, r, q, s, ("delta", "gamma"))


def test_g4_hedge_mdp_dp_is_optimal_and_policy_value_consistent_and_rl_is_reported_as_far_from_dp_on_toy_budget():
    m = hedging.HedgeMDP(N=6, n_nodes=21, n_hold=7)
    dp = m.solve_dp()
    j0 = len(m.S) // 2
    v_pol = m.policy_value(dp["policy"])
    assert np.max(np.abs(v_pol[:m.N] - dp["V"][:m.N])) < 1e-9                                         # the exact value of the greedy policy IS the DP value (Bellman consistency)
    rng = np.random.default_rng(0)
    for _ in range(5):                                                                                 # any other policy is weakly worse in every state
        other = rng.integers(0, len(m.holds), size=dp["policy"].shape)
        assert np.all(m.policy_value(other)[:m.N] <= dp["V"][:m.N] + 1e-10)
    bsd = np.stack([np.argmin(np.abs(m.holds[None, :] - m.bs_delta[t][:, None]), axis=1) for t in range(m.N)])                # round-to-grid BS delta policy independent of state holding
    pol_bs = np.repeat(bsd[:, :, None], len(m.holds), axis=2)
    assert np.all(m.policy_value(pol_bs)[:m.N] <= dp["V"][:m.N] + 1e-10)
    out = hedging.rl_hedge(N=6, n_nodes=21, n_hold=7, n_rounds=30, batch=800, eval_paths=3000, seed=0)
    assert set(("value_dp", "value_q_learning", "value_error", "policy_agreement_all_states")) <= set(out)
    # negative result preserved: at a toy budget the learner is optimistic about itself and worse than DP out of sample (certainty equivalent), and agrees with DP in a minority of states
    r_ = out["rules"]
    assert out["value_q_learning"] > out["value_dp"] and out["policy_agreement_all_states"] < 0.6
    assert r_["q_learning"]["certainty_equivalent"] < r_["dp"]["certainty_equivalent"] and r_["no_hedge"]["certainty_equivalent"] < r_["dp"]["certainty_equivalent"]


def test_g4_rl_and_deep_hedging_evidence_is_labelled_simulated_in_docs_and_known_limitations():
    import pathlib
    root = pathlib.Path(__file__).resolve().parents[1]
    doc = (root / "docs" / "options_vol_lab.md").read_text().lower()
    kl = (root / "KNOWN_LIMITATIONS.md").read_text().lower()
    assert "toy" in doc and "simulated" in doc and "no option" in kl and "toy finite mdp" in kl
    assert "deep hedging" in kl and "constant volatility" in kl


# ====================================================================================================================== GROUP 5
def _own_mot_lp(xs, m1, ys, m2, f, sign):
    """Independent LP (own constraint layout, interior-point solver) for sign * E f(X, Y) over martingale couplings."""
    nx, ny = len(xs), len(ys)
    A_eq, b_eq = [], []
    for i in range(nx):                                                                                  # first marginal
        row = np.zeros((nx, ny)); row[i, :] = 1; A_eq.append(row.ravel()); b_eq.append(m1[i])
    for j in range(ny):                                                                                  # second marginal
        row = np.zeros((nx, ny)); row[:, j] = 1; A_eq.append(row.ravel()); b_eq.append(m2[j])
    for i in range(nx):                                                                                  # martingale: E[Y - x_i | X = x_i] = 0
        row = np.zeros((nx, ny)); row[i, :] = ys - xs[i]; A_eq.append(row.ravel()); b_eq.append(0.0)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    res = optimize.linprog(sign * f(X, Y).ravel(), A_eq=np.array(A_eq), b_eq=np.array(b_eq), bounds=(0, None), method="highs-ipm")
    assert res.status == 0
    return sign * res.fun


def test_g5_mot_bounds_equal_independent_lp_and_exact_hand_cases_and_dual_certificate():
    xs, m1 = np.array([0.8, 1.0, 1.2]), np.array([0.25, 0.5, 0.25])
    ys, m2 = np.array([0.6, 0.9, 1.0, 1.1, 1.4]), np.array([0.1, 0.2, 0.4, 0.2, 0.1])
    payoffs = {"abs": lambda x, y: np.abs(y - x), "cube": lambda x, y: (y - x) ** 3, "call_x_y": lambda x, y: np.maximum(y - x, 0.0) * x, "max": lambda x, y: np.maximum(x, y)}
    for name, f in payoffs.items():
        out = modelrisk.mot_bounds(f, 0.2, 0.5, 0.3, 1.0, mu1=(xs, m1), mu2=(ys, m2))
        lo, hi = _own_mot_lp(xs, m1, ys, m2, f, 1.0), _own_mot_lp(xs, m1, ys, m2, f, -1.0)
        assert abs(out["lower"]["value"] - lo) < 1e-8 and abs(out["upper"]["value"] - hi) < 1e-8, name
        assert out["lower"]["value"] <= out["upper"]["value"] + 1e-12
        assert abs(out["lower"]["value"] - out["lower"]["dual_value"]) < 1e-8 and abs(out["upper"]["value"] - out["upper"]["dual_value"]) < 1e-8     # strong duality
        assert out["lower"]["dual_violation"] < 1e-8 and out["upper"]["dual_violation"] < 1e-8
        pi = out["upper"]["coupling"]
        assert np.allclose(pi.sum(1), m1, atol=1e-10) and np.allclose(pi.sum(0), m2, atol=1e-10) and np.allclose(pi @ ys - m1 * xs, 0, atol=1e-10) and (pi >= -1e-14).all()
    # hand case 1: X = 1 a.s. -> the coupling is unique, E|Y - 1| = 0.1*0.4 + 0.2*0.1 + 0.4*0 + 0.2*0.1 + 0.1*0.4
    xs1, m11 = np.array([1.0, 1.0001]), np.array([1.0, 0.0])                                         # degenerate first marginal needs two nodes for the grid code; zero mass on the second
    h = modelrisk.mot_bounds(lambda x, y: np.abs(y - x), 0.2, 0.5, 0.3, 1.0, mu1=(xs1, m11), mu2=(ys, m2))
    assert abs(h["lower"]["value"] - 0.12) < 1e-8 and abs(h["upper"]["value"] - 0.12) < 1e-8
    # hand case 2: payoff (y - x)^2: E = Var(Y) - Var(X) for EVERY martingale coupling -> lower == upper
    v = modelrisk.mot_bounds(lambda x, y: (y - x) ** 2, 0.2, 0.5, 0.3, 1.0, mu1=(xs, m1), mu2=(ys, m2))
    var_y = float((ys ** 2) @ m2 - 1.0); var_x = float((xs ** 2) @ m1 - 1.0)
    assert abs(v["lower"]["value"] - (var_y - var_x)) < 1e-9 and abs(v["upper"]["value"] - (var_y - var_x)) < 1e-9
    # hand case 3: payoff g(y) only -> E g(Y), no freedom
    g = modelrisk.mot_bounds(lambda x, y: np.maximum(y - 1.0, 0.0) + 0 * x, 0.2, 0.5, 0.3, 1.0, mu1=(xs, m1), mu2=(ys, m2))
    assert abs(g["lower"]["value"] - float(np.maximum(ys - 1, 0) @ m2)) < 1e-9 and abs(g["upper"]["value"] - g["lower"]["value"]) < 1e-9


def test_g5_mot_bounds_black_scholes_marginals_variance_identity_ordering_and_refusals():
    out = modelrisk.mot_bounds(lambda x, y: (y - x) ** 2, 0.2, 0.25, 0.25, 1.0, n=61)
    # E (Y-X)^2 = Var Y - Var X (computed from the same discretised marginals, independent of the LP)
    assert abs(out["lower"]["value"] - (out["variances"][1] - out["variances"][0])) < 1e-8 and abs(out["upper"]["value"] - out["lower"]["value"]) < 1e-8
    # lognormal check of the discrete variances: Var S_T = F^2 (e^{s^2 T} - 1)
    assert abs(out["variances"][0] - (math.exp(0.2 ** 2 * 0.25) - 1)) < 5e-3 and abs(out["variances"][1] - (math.exp(0.25 ** 2 * 1.0) - 1)) < 5e-3
    lb = modelrisk.mot_bounds(lambda x, y: np.maximum(y - x, 0.0), 0.2, 0.25, 0.25, 1.0)             # forward-start call: bounds bracket the (model-free-bounded) values and are ordered
    assert lb["lower"]["value"] >= -1e-12 and lb["upper"]["value"] > lb["lower"]["value"] + 1e-4
    # the independent-increments (Black-Scholes) coupling is a martingale coupling of these marginals: Y/X lognormal with variance s2^2 T2 - s1^2 T1, E X = 1 => E (Y-X)^+ = Black call on that variance (own formula)
    bs_fs = float(bs_call(1.0, 1.0, 1.0, math.sqrt(0.25 ** 2 * 1.0 - 0.2 ** 2 * 0.25)))
    assert lb["lower"]["value"] - 1e-3 <= bs_fs <= lb["upper"]["value"] + 1e-3
    with pytest.raises(ValueError):
        modelrisk.mot_bounds(lambda x, y: x * y, 0.4, 1.0, 0.2, 2.0)                                  # sigma1^2 T1 > sigma2^2 T2: not in convex order
    with pytest.raises(ValueError):
        modelrisk.mot_bounds(lambda x, y: x * y, 0.2, 1.0, 0.2, 0.5)                                  # T2 <= T1
    with pytest.raises(ValueError):
        modelrisk.mot_bounds(lambda x, y: np.full_like(x, np.nan), 0.2, 0.25, 0.25, 1.0)             # non-finite payoff
    with pytest.raises(ValueError):                                                                  # marginals with different means
        modelrisk.mot_bounds(lambda x, y: x, 0.2, 0.25, 0.25, 1.0, mu1=(np.array([0.9, 1.1]), np.array([0.5, 0.5])), mu2=(np.array([0.8, 1.3]), np.array([0.5, 0.5])))


def test_g5_calibration_parameter_recovery_noise_free_and_noisy_and_stability_coverage():
    true = levy.Heston(v0=0.05, kappa=1.5, theta=0.04, xi=0.5, rho=-0.6)
    k = np.linspace(-0.3, 0.3, 9)
    q0 = modelrisk.quotes_from_model(true, 100.0, 0.01, 0.0, [0.25, 0.5, 1.0], k)
    c0 = cal.calibrate("heston", q0)
    for name, v in true.params.items():
        assert abs(c0.model.params[name] - v) < 1e-5 * max(1, abs(v)), name                         # noise-free recovery (here to 1e-8)
    assert c0.rmse < 1e-8
    # noisy: z-scores against the reported least-squares standard errors over 8 noise seeds
    z2 = {n: [] for n in true.params}
    for seed in range(8):
        qn = modelrisk.quotes_from_model(true, 100.0, 0.01, 0.0, [0.25, 0.5, 1.0], k, noise=0.002, seed=seed)
        cn = cal.calibrate("heston", qn)
        for n_, v in true.params.items():
            z2[n_].append(((cn.model.params[n_] - v) / cn.std_errors[n_]) ** 2)
    for n_, vals in z2.items():
        assert 0.15 < np.mean(vals) < 3.5, (n_, np.mean(vals))                                       # reported SEs are of the right order (8 seeds: mean chi-square(1) in a wide band)
    st = modelrisk.calibration_stability("heston", modelrisk.quotes_from_model(true, 100.0, 0.01, 0.0, [0.25, 0.5, 1.0], k, noise=0.002, seed=1), n_boot=10, seed=1)
    assert st["n_boot_ok"] == 10 and all(st["bootstrap"]["cv"][n_] < 0.25 for n_ in ("v0", "theta", "rho"))
    assert st["bootstrap"]["extrapolated_price"]["relative_sd"] < 0.1
    with pytest.raises(ValueError):
        modelrisk.calibration_stability("heston", q0, n_boot=1000)


def test_g5_misspecification_is_visible_in_fit_error_and_bounds_and_wrong_family_does_not_recover_truth():
    mt = levy.Merton(sigma=0.15, lam=0.5, mu_j=-0.1, sigma_j=0.15)
    q = modelrisk.quotes_from_model(mt, 100.0, 0.01, 0.0, [0.25, 0.5, 1.0], np.linspace(-0.3, 0.3, 9))
    right, wrong = cal.calibrate("merton", q), cal.calibrate("heston", q)
    assert right.rmse < 1e-8 and wrong.rmse > 1e-3 and wrong.rmse > 1e5 * right.rmse                 # misspecified Heston cannot fit Merton smiles exactly
    hq = modelrisk.quotes_from_model(levy.Heston(v0=0.05, kappa=1.5, theta=0.04, xi=0.5, rho=-0.6), 100.0, 0.01, 0.0, [0.25, 0.5, 1.0], np.linspace(-0.3, 0.3, 9))
    assert cal.calibrate("merton", hq).rmse > 5e-3


def test_g5_pnl_attribution_closing_identity_taylor_order_and_own_repricing():
    S0, r, q = 100.0, 0.02, 0.01
    legs = [{"K": 100.0, "T": 0.5, "call": True, "qty": -3.0}, {"K": 95.0, "T": 0.75, "call": False, "qty": 2.0}]
    s0 = [0.22, 0.25]
    def own_value(S, r_, T_shift, sig):
        return sum(l["qty"] * float(bs_call(S * math.exp((r_ - q) * (l["T"] - T_shift)), l["K"], l["T"] - T_shift, sig_i, math.exp(-r_ * (l["T"] - T_shift)))) if l["call"] else
                   l["qty"] * float(bs_call(S * math.exp((r_ - q) * (l["T"] - T_shift)), l["K"], l["T"] - T_shift, sig_i, math.exp(-r_ * (l["T"] - T_shift))) - S * math.exp(-q * (l["T"] - T_shift)) + l["K"] * math.exp(-r_ * (l["T"] - T_shift)))
                   for l, sig_i in zip(legs, sig))
    resid = {}
    for lam in (1.0, 0.5, 0.25):
        dS, dv = 4.0 * lam, 0.02 * lam
        S1, s1 = S0 + dS, [s0[0] + dv, s0[1] - dv]
        a = modelrisk.pnl_attribution(legs, S0, S1, 0.02, 0.02, q, 0.0, s0, s1, shares=1.5, costs=0.3)
        actual_own = own_value(S1, 0.02, 0.0, s1) - own_value(S0, 0.02, 0.0, s0) + 1.5 * (S1 - S0) - 0.3 - 0.0                  # dt = 0: no carry, no theta
        assert abs(a["actual"] - actual_own) < 1e-9                                                    # actual P&L reproduced by my own Black pricer
        assert abs(sum(a["components"].values()) + a["unexplained"] - a["actual"]) < 1e-12              # closing identity (exact)
        assert abs(a["explained"] + a["unexplained"] - a["actual"]) < 1e-12
        resid[lam] = abs(a["unexplained"])
    assert 6.0 < resid[1.0] / resid[0.5] < 10.5 and 6.0 < resid[0.5] / resid[0.25] < 10.5                # third-order residual (dr = 0, dt = 0)
    # components against my own finite-difference greeks
    h = 1e-3
    leg = legs[0]
    f = lambda S, sg: float(pricing.bsm_price(S, leg["K"], leg["T"], 0.02, q, sg, True))
    delta_fd = (f(S0 + h, 0.22) - f(S0 - h, 0.22)) / (2 * h)
    gamma_fd = (f(S0 + h, 0.22) - 2 * f(S0, 0.22) + f(S0 - h, 0.22)) / h ** 2
    vega_fd = (f(S0, 0.22 + 1e-5) - f(S0, 0.22 - 1e-5)) / 2e-5
    a1 = modelrisk.pnl_attribution(legs[:1], S0, S0 + 1.0, 0.02, 0.02, q, 0.0, [0.22], [0.22])
    assert abs(a1["components"]["delta"] - leg["qty"] * delta_fd) < 1e-5 and abs(a1["components"]["gamma"] - 0.5 * leg["qty"] * gamma_fd) < 1e-4
    a2 = modelrisk.pnl_attribution(legs[:1], S0, S0, 0.02, 0.02, q, 0.0, [0.22], [0.23])
    assert abs(a2["components"]["vega"] - leg["qty"] * vega_fd * 0.01) < 1e-6
    # time passing with nothing else changing: actual is theta*dt + carry; residual small and reported not forced to zero
    a3 = modelrisk.pnl_attribution(legs, S0, S0, 0.02, 0.02, q, 1.0, s0, s0)
    assert abs(a3["unexplained"]) < 5e-3 and a3["residual_share"] < 0.05 and a3["unexplained"] != 0.0
    # adversarial
    for kw in (dict(S1=-1.0), dict(sigma1=[-0.1, 0.2]), dict(dt_days=-1.0)):
        args = dict(S1=101.0, sigma1=s0, dt_days=1.0)
        args.update(kw)
        with pytest.raises(ValueError):
            modelrisk.pnl_attribution(legs, S0, args["S1"], 0.02, 0.02, q, args["dt_days"], s0, args["sigma1"])
    with pytest.raises(ValueError):
        modelrisk.pnl_attribution([{"K": 100.0, "T": 0.001, "call": True, "qty": 1.0}], S0, 101.0, 0.02, 0.02, q, 5.0, [0.2], [0.2])      # expires inside the interval
    with pytest.raises(ValueError):
        modelrisk.pnl_attribution([], S0, 101.0, 0.02, 0.02, q, 1.0, [], [])


# ====================================================================================================================== remaining rows
def test_r_forward_variance_curve_identities_and_vol_of_vol_recovery_from_known_smile_and_realised_series():
    T = np.array([0.1, 0.25, 0.5, 1.0, 2.0])
    W = 0.04 * T + 0.01 * np.sqrt(T) * T                                                              # increasing total variance
    fv = roughvol.forward_variance_curve(T, W)
    assert not fv["repaired"] and np.all(fv["xi0"](np.linspace(0.01, 2.0, 200)) >= 0)
    assert np.max(np.abs(fv["integrated"](T) - W)) < 1e-12                                              # the integral of xi0 reproduces every quoted total variance
    for row, i in zip(fv["forward_between_expiries"], range(len(T) - 1)):
        assert abs(row["forward_variance"] - (W[i + 1] - W[i]) / (T[i + 1] - T[i])) < 1e-14
    assert abs(fv["first_interval_forward"] - W[0] / T[0]) < 1e-14
    dec = roughvol.forward_variance_curve(T, np.array([0.01, 0.02, 0.019, 0.03, 0.05]))              # calendar arbitrage in the quotes
    assert dec["repaired"] and dec["negative_intervals"][0]["forward_variance"] < 0 and np.all(dec["xi0"](np.linspace(0.01, 2.0, 100)) >= 0)
    for bad in ((T[::-1], W), (T, np.where(np.arange(5) == 2, np.nan, W)), (T[:1], W[:1]), (T, -W)):
        with pytest.raises(ValueError):
            roughvol.forward_variance_curve(*bad)
    # vol-of-vol from a smile: leading-order SABR (beta = 1) smile, own z / x(z) formula, recovers (nu, rho) at second order
    def sabr(k, al, nu, rho):
        z = -(nu / al) * k
        zz = np.where(np.abs(z) < 1e-8, 1e-8, z)
        x = np.log((np.sqrt(1 - 2 * rho * zz + zz * zz) + zz - rho) / (1 - rho))
        return al * zz / x
    kk = np.linspace(-0.12, 0.12, 25)
    for nu, rho in ((0.3, -0.5), (0.6, -0.7), (1.0, -0.3)):
        o = roughvol.vol_of_vol_from_smile(kk, sabr(kk, 0.2, nu, rho))
        assert abs(o["vol_of_vol"] / nu - 1) < 0.05 and abs(o["rho"] - rho) < 0.03 and abs(o["atm_vol"] - 0.2) < 1e-3
    with pytest.raises(ValueError):
        roughvol.vol_of_vol_from_smile(kk[:3], np.full(3, 0.2))
    flat = roughvol.vol_of_vol_from_smile(kk, np.full_like(kk, 0.2))
    assert not flat["valid"]                                                                            # a flat smile admits no lognormal-SV vol-of-vol
    # realised vol-of-vol: daily simulation of an OU log-variance with KNOWN nu, 21-day rolling realised variance; 8 seeds
    for nu in (0.5, 1.0):
        est, naive = [], []
        for seed in range(8):
            rng = np.random.default_rng(seed)
            n, dt = 252 * 40, 1 / 252
            x = np.empty(n); x[0] = math.log(0.04)
            z = rng.standard_normal(n)
            for i in range(1, n):
                x[i] = x[i - 1] - 2.0 * (x[i - 1] - math.log(0.04)) * dt + nu * math.sqrt(dt) * z[i]
            ret = np.exp(0.5 * x) * math.sqrt(dt) * rng.standard_normal(n)
            c = np.cumsum(np.r_[0, ret ** 2])
            rv = (c[21:] - c[:-21]) / (21 * dt)
            o = roughvol.realised_vol_of_vol(rv, 21)
            est.append(o["vol_of_vol"]); naive.append(o["naive"])
        se = np.std(est, ddof=1) / math.sqrt(len(est))
        assert abs(np.mean(est) - nu) < 3 * se + 0.08 * nu, (nu, np.mean(est), se)
        assert np.mean(naive) > 1.5 * nu * 0.9 and np.mean(naive) > np.mean(est)                          # the uncorrected statistic is badly biased upward by estimation noise (kept as a negative control)


def test_r_hac_pit_signals_and_connectedness_against_own_implementations():
    rng = np.random.default_rng(8)
    e = rng.standard_normal(600)
    x = np.zeros(600)
    for i in range(1, 600):
        x[i] = 0.6 * x[i - 1] + e[i]
    L = 6
    xm = x - x.mean()
    lr = xm @ xm / len(x)
    for j in range(1, L + 1):
        lr += 2 * (1 - j / (L + 1)) * (xm[j:] @ xm[:-j]) / len(x)
    h = volstrat.hac_mean(x, lags=L)
    assert abs(h["se"] - math.sqrt(lr / len(x))) < 1e-14 and abs(h["mean"] - x.mean()) < 1e-14
    assert abs(volstrat.hac_mean(x, lags=0)["se"] - x.std(ddof=0) / math.sqrt(len(x))) < 1e-14          # no lags: classical SE
    assert h["se"] > volstrat.hac_mean(x, lags=0)["se"] * 1.3                                           # positive autocorrelation: HAC SE must be larger
    with pytest.raises(ValueError):
        volstrat.hac_mean(x[:5])
    # point-in-time: z-score at t is unchanged when the future is altered; and equals own expanding computation
    import pandas as pd
    s = pd.Series(np.cumsum(rng.standard_normal(300)))
    z = volstrat.expanding_zscore(s, 60)
    s2 = s.copy(); s2.iloc[200:] += 100.0
    z2 = volstrat.expanding_zscore(s2, 60)
    assert np.allclose(z.iloc[:200].dropna(), z2.iloc[:200].dropna(), atol=0, rtol=0)
    t = 150
    prev = s.iloc[:t]
    assert abs(z.iloc[t] - (s.iloc[t] - prev.mean()) / prev.std(ddof=1)) < 1e-12
    # predictiveness with a planted slope: fwd change = 0.5 z + noise  -> slope recovered, t large; null world: |t| < 3.3
    n = 1500
    sig = pd.Series(rng.standard_normal(n))
    zz = volstrat.expanding_zscore(sig, 60)
    h_ = 5
    target = pd.Series(np.zeros(n))
    fwd = 0.5 * zz.fillna(0).to_numpy() + 0.3 * rng.standard_normal(n)
    target = pd.Series(np.cumsum(np.r_[0.0, fwd[:-1]])).shift(0)                                         # target_{t+1} - target_t = fwd_t  => horizon-1 change driven by z_t
    pred = volstrat.signal_predictiveness(sig, target, 1)
    assert abs(pred["slope"] - 0.5) < 0.05 and pred["t"] > 10
    null = volstrat.signal_predictiveness(sig, pd.Series(np.cumsum(rng.standard_normal(n))), 5)
    assert abs(null["t"]) < 3.3
    # connectedness: own Pesaran-Shin GFEVD for a known VAR(1)
    A = np.array([[0.5, 0.2, 0.0], [0.0, 0.4, 0.3], [0.1, 0.0, 0.3]])
    Sig = np.array([[1.0, 0.3, 0.1], [0.3, 1.5, 0.2], [0.1, 0.2, 0.8]])
    Hh = 10
    Psi = [np.linalg.matrix_power(A, h) for h in range(Hh)]
    th = np.zeros((3, 3))
    for i in range(3):
        for j in range(3):
            th[i, j] = (1 / Sig[j, j]) * sum((Psi[h][i] @ Sig[:, j]) ** 2 for h in range(Hh)) / sum(Psi[h][i] @ Sig @ Psi[h][i] for h in range(Hh))
    th = th / th.sum(axis=1, keepdims=True)
    assert np.allclose(volstrat.generalized_fevd([A], Sig, Hh), th, atol=1e-12) and np.allclose(th.sum(axis=1), 1.0)
    # VAR recovery and independence null
    Y = np.zeros((6000, 3))
    Lc = np.linalg.cholesky(Sig)
    for i in range(1, 6000):
        Y[i] = A @ Y[i - 1] + Lc @ rng.standard_normal(3)
    f = volstrat.fit_var(Y, 1)
    assert np.max(np.abs(f["A"][0] - A)) < 0.05
    ind = pd.DataFrame(rng.standard_normal((3000, 3)), columns=list("abc"))
    c0 = volstrat.connectedness(ind, 1, 10, n_boot=30, seed=1)
    assert c0["total"] < 2.0 and c0["total_ci95"][1] < 5.0 and abs(sum(c0["net"])) < 1e-9


def test_r_joint_scenarios_cube_equals_own_full_revaluation_and_taylor_nonlinearity_is_reported():
    legs = [{"K": 100.0, "T": 0.5, "qty": -2.0, "call": True}, {"K": 90.0, "T": 0.5, "qty": 3.0, "call": False}]
    S0, sg, r, q, skew = 100.0, 0.25, 0.02, 0.0, -0.1
    out = modelrisk.joint_scenarios(legs, S0, sg, r, q, spot_shocks=(-0.1, 0.0, 0.1), vol_shocks=(-0.05, 0.0, 0.05), rate_shocks=(-0.01, 0.0, 0.01), rule="sticky_strike", skew=skew, days=7.0)
    cube = np.array(out["pnl"])
    def val(S, r_, vols, tau):
        tot = 0.0
        for l, v in zip(legs, vols):
            T_ = l["T"] - tau
            c = float(bs_call(S * math.exp((r_ - q) * T_), l["K"], T_, v, math.exp(-r_ * T_)))
            tot += l["qty"] * (c if l["call"] else c - S * math.exp(-q * T_) + l["K"] * math.exp(-r_ * T_))
        return tot
    v0 = [sg + skew * math.log(l["K"] / S0) for l in legs]
    base = val(S0, r, v0, 0.0)
    assert abs(out["base_value"] - base) < 1e-9
    for (i, s_), (j, dv), (k, dr) in [((0, -0.1), (2, 0.05), (0, -0.01)), ((2, 0.1), (0, -0.05), (2, 0.01)), ((1, 0.0), (1, 0.0), (1, 0.0))]:
        S1 = S0 * (1 + s_)
        want = val(S1, r + dr, [v + dv for v in v0], 7.0 / 365.0) - base                                # sticky strike: each strike keeps its own vol, shifted in parallel
        assert abs(cube[i, j, k] - want) < 1e-9
    sd = modelrisk.joint_scenarios(legs, S0, sg, r, q, rule="sticky_delta", skew=skew)
    ss = modelrisk.joint_scenarios(legs, S0, sg, r, q, rule="sticky_strike", skew=skew)
    assert abs(np.array(sd["pnl"])[4, 1, 1] - np.array(ss["pnl"])[4, 1, 1]) > 1e-6                    # the two smile dynamics differ after a spot move (a modelling assumption, reported as such)
    for bad in ([], [{"K": -1.0, "T": 0.5, "qty": 1.0}], [{"K": 100.0, "T": 0.5, "qty": float("nan")}]):
        with pytest.raises(ValueError):
            modelrisk.joint_scenarios(bad, S0, sg, r)
    with pytest.raises(ValueError):
        modelrisk.joint_scenarios(legs, S0, sg, r, rule="sticky_bogus")
    mc = modelrisk.joint_scenarios(legs, S0, sg, r, mc={"n": 4000, "horizon_days": 10, "vol_spot": 0.2, "vol_vol": 0.05, "vol_rate": 0.005, "corr": [[1, -0.7, 0], [-0.7, 1, 0], [0, 0, 1]], "seed": 3})["monte_carlo"]
    assert isinstance(mc, dict) and mc
    with pytest.raises(ValueError):
        modelrisk.joint_scenarios(legs, S0, sg, r, mc={"n": 100, "horizon_days": 10, "vol_spot": 0.2, "vol_vol": 0.05, "vol_rate": 0.005, "corr": [[1, 2, 0], [2, 1, 0], [0, 0, 1]], "seed": 3})   # not a correlation matrix


def test_r_pricing_validation_battery_passes_and_binomial_convergence_matches_own_crr():
    from src.derivatives import pricing_validation as pvd
    res = pvd.run_validation()
    assert res["failed"] == 0 and res["passed"] >= 26
    S, K, T, r, q, s = 100.0, 105.0, 1.0, 0.03, 0.01, 0.25
    exact = float(pricing.bsm_price(S, K, T, r, q, s, True))
    def crr(n, american=False, call=True):
        dt = T / n; u = math.exp(s * math.sqrt(dt)); d = 1 / u; p = (math.exp((r - q) * dt) - d) / (u - d); disc = math.exp(-r * dt)
        ST = S * u ** np.arange(n, -1, -1) * d ** np.arange(0, n + 1)
        V = np.maximum(ST - K, 0.0) if call else np.maximum(K - ST, 0.0)
        for i in range(n - 1, -1, -1):
            V = disc * (p * V[:-1] + (1 - p) * V[1:])
            if american:
                St = S * u ** np.arange(i, -1, -1) * d ** np.arange(0, i + 1)
                V = np.maximum(V, np.maximum(St - K, 0.0) if call else np.maximum(K - St, 0.0))
        return float(V[0])
    errs = []
    for n in (50, 100, 200, 400, 800):
        impl = float(pricing.binomial_price(S, K, T, r, q, s, True, False, n))
        assert abs(impl - crr(n)) < 1e-9                                                                # same tree as my own CRR
        errs.append(abs(impl - exact))
    assert errs[-1] < 5e-3 and errs[-1] < errs[0]
    am_put = float(pricing.binomial_price(S, K, T, r, q, s, False, True, 800))
    assert abs(am_put - crr(800, True, False)) < 1e-9
    assert am_put >= float(pricing.bsm_price(S, K, T, r, q, s, False)) - 1e-12                           # early-exercise premium >= 0
    lsm = pricing.american_lsmc(S, K, T, r, q, s, call=False, n_paths=60000, steps=50, seed=1)
    assert am_put - 4.5 * lsm["se"] - 0.05 < lsm["price"] < am_put + 4.5 * lsm["se"]                    # LSMC is a (biased-low) lower bound of the American value (60k paths, seed 1)
    assert lsm["price"] > float(pricing.bsm_price(S, K, T, r, q, s, False)) and lsm["early_exercise_premium"] > 0


def _disagreement_over_seeds(n_seeds=8, paths=6000):
    from src.derivatives import synthetic as sy
    m = sy.generate_market(sy.SyntheticMarketSpec(quote_noise=0.001), n_days=6, seed=0)
    ch = m.chain(m.dates()[-1])
    diff, lev, se = [], [], []
    for sd in range(1, n_seeds + 1):
        o = modelrisk.pricing_disagreement(ch, "barrier", models=("merton", "heston"), paths=paths, seed=sd)
        diff.append(o["prices"]["merton"] - o["prices"]["heston"]); lev.append(o["prices"]["heston"]); se.append(o["se"]["heston"])
        if sd == 1:
            first = o
    return first, np.array(diff), np.array(lev), np.array(se)


def test_r_pricing_disagreement_is_reproducible_reports_standard_errors_and_reserve_is_half_range():
    o, diff, lev, se = _disagreement_over_seeds()
    ps = o["prices"]
    assert abs(o["range"] - (max(ps.values()) - min(ps.values()))) < 1e-12 and abs(o["reserve_half_range"] - o["range"] / 2) < 1e-12
    assert all(v > 0 for v in o["se"].values()) and o["n_models"] == 2
    # seed-to-seed standard deviation of a model's price is of the order of the reported standard error (own measurement: reported SE is not too small)
    assert np.std(lev, ddof=1) < 1.3 * se.mean()
    # honesty: at 6000 paths the reported model range (0.028) is below the Monte Carlo noise (SE ~ 0.065): the range is not distinguishable from zero here
    assert o["range"] < 2 * se.mean()


def test_r_pricing_disagreement_common_seed_does_not_make_differences_less_noisy_and_the_range_se_is_correct_and_flagged():
    """ROUND 3 REPLACEMENT (re-verifier) of the strict xfail that asserted the false claim ``same seed => differences less noisy than levels``. The claim is gone from the code/UI/docs, so the pin is now
    a positive test of the NEW statement: measured over 8 seeds sd(diff)/sd(level) = 1.02 (not < 0.7), and mc_se_of_range = sqrt(se_hi^2 + se_lo^2) is an upper bound of the seed-to-seed sd of the
    difference, with range_over_mc_se and the 2-SE flag computed from it (rederived here from prices and SEs)."""
    from src.derivatives import synthetic as sy
    _, diff, lev, _ = _disagreement_over_seeds()
    assert np.std(diff, ddof=1) >= 0.7 * np.std(lev, ddof=1)
    m = sy.generate_market(sy.SyntheticMarketSpec(quote_noise=0.001), n_days=6, seed=0)
    ch = m.chain(m.dates()[-1])
    flags = []
    for sd in (1, 2, 3):
        o = modelrisk.pricing_disagreement(ch, "barrier", models=("merton", "heston"), paths=6000, seed=sd)
        ps, se = o["prices"], o["se"]
        hi, lo = max(ps, key=ps.get), min(ps, key=ps.get)
        se2 = math.hypot(se[hi], se[lo])
        assert abs(o["mc_se_of_range"] - se2) < 1e-12 and abs(o["range_over_mc_se"] - o["range"] / se2) < 1e-9
        assert o["range_distinguishable_from_mc_noise"] == (o["range"] > 2.0 * se2)
        flags.append(o["range_distinguishable_from_mc_noise"])
        assert not o["range_distinguishable_from_mc_noise"] and any("simulation noise" in w for w in o["warnings"])       # 6000 paths: range ~0.03-0.05 vs SE 0.09
        assert any("does not make a difference between two models less noisy" in n for n in o["notes"])
        assert not any("less noisy than their levels" in n and "does not" not in n for n in o["notes"])
    assert np.std(diff, ddof=1) < 1.1 * 0.0924                                                  # mc_se_of_range (mean 0.092 at 6000 paths over 12 seeds, own measurement) bounds sd(diff) = 0.049
    v = modelrisk.pricing_disagreement(ch, "vanilla", models=("merton", "heston"), paths=6000, seed=1)
    assert v["mc_se_of_range"] == 0.0 and v["range_over_mc_se"] is None                                    # deterministic rows: no noise to test against


def test_r_deep_hedging_certainty_equivalent_formula_training_determinism_and_simulated_only_comparison():
    from src.derivatives import deep_hedging as dh
    x = np.random.default_rng(1).standard_normal(5000) * 2 + 0.3
    for a in (0.1, 0.5, 2.0):
        assert abs(dh.certainty_equivalent(x, a) - (-math.log(np.mean(np.exp(-a * x))) / a)) < 1e-9
        assert dh.certainty_equivalent(x, a) <= x.mean() + 1e-12                                    # Jensen: a risk-averse CE never exceeds the mean
    S, K, T, r, q, s, kap, steps, ra = 100.0, 100.0, 0.25, 0.0, 0.0, 0.2, 0.002, 20, 0.5
    prem = float(pricing.bsm_price(S, K, T, r, q, s, True))
    pol1, h1 = dh.train(S, K, T, r, q, s, kap, steps, True, ra, prem, iterations=60, batch=1024, seed=1)
    pol2, h2 = dh.train(S, K, T, r, q, s, kap, steps, True, ra, prem, iterations=60, batch=1024, seed=1)
    assert np.allclose(h1, h2, atol=1e-9) and abs(np.mean(h1[-10:]) - np.mean(h1[:10])) < 0.05                                          # same seed => same history; NEGATIVE RESULT kept: 60 iterations do not move the training objective (-0.572 -> -0.587, batch noise), the policy starts near the band/delta rule
    paths = costs.gbm_hedging_paths(S, r - q, s, T, steps, 40_000, np.random.default_rng(99))
    ev = dh.evaluate(pol1, paths, K, T, r, q, s, kap, True, prem)
    dl = costs.simulate_hedging(S, K, T, r, q, s, kap, steps, 40_000, "delta", seed=5)
    nh = costs.simulate_hedging(S, K, T, r, q, s, kap, steps, 40_000, "none", seed=5)
    ce = lambda p: dh.certainty_equivalent(p, ra)
    assert ce(ev["pnl"]) > ce(nh["pnl"]) + 5.0                                                        # a hedge beats no hedge by a wide margin
    assert ce(ev["pnl"]) > ce(dl["pnl"])                                                              # measured on independent 40k-path samples: -0.575 vs -0.655 (SE ~0.01): SIMULATED GBM, constant vol, one seed of training
    with pytest.raises(ValueError):
        dh.train(S, K, T, r, q, s, kap, steps, True, 0.0, prem)                                       # risk aversion must be positive
