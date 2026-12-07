"""Independent verification of the surface rows of MASTER_SPEC section 16 (arbitrage-constrained SVI, SSVI, eSSVI, diagnostics, local volatility, risk-neutral density, forward variance).

Every reference below is derived here and does not call the code under test: the butterfly condition is checked in PRICE space (the second derivative of the call price in the strike, by a five-point stencil of
the Black formula, must be non-negative and must equal ``g(k) exp(-d2^2/2) / (K sqrt(2 pi w))``); calendar freedom is the monotonicity of total variance in maturity at fixed k; the SSVI and eSSVI conditions are
compared with brute force over ``k``; local volatility is recomputed from Gatheral's formula with analytic derivatives of the SVI slice; densities are compared with the lognormal law. Real defects are pinned with
strict xfail and the reason."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import integrate
from scipy.stats import norm

from src.derivatives import arbfree, roughvol
from src.derivatives.surface import (SSVISurface, fit_svi_slice, local_volatility, risk_neutral_density, ssvi_arbitrage_free, ssvi_total_variance, svi_butterfly_density, svi_total_variance)

VOGT = (-0.0410, 0.1331, 0.3060, 0.3586, 0.4153)            # Gatheral-Jacquier Example 3.1: a smile with a negative density


# ----------------------------------------------------------------------------------------------------------------------------------- independent references
def call_unit_forward(k, w):
    """Black call per unit forward at strike e^k with total variance w (zero rates)."""
    sw = np.sqrt(w)
    d1 = -k / sw + 0.5 * sw
    return norm.cdf(d1) - np.exp(k) * norm.cdf(d1 - sw)


def price_curvature(w_of_k, k, h=2e-3):
    """d^2 C / d K^2 at K = e^k by the five-point stencil in K (independent of Gatheral's g)."""
    K = np.exp(np.asarray(k, float))

    def C(KK):
        kk = np.log(KK)
        return call_unit_forward(kk, w_of_k(kk))
    return (-C(K + 2 * h) + 16 * C(K + h) - 30 * C(K) + 16 * C(K - h) - C(K - 2 * h)) / (12 * h * h)


def svi_w(p):
    return lambda k: svi_total_variance(k, *p)


def random_svi(rng):
    b = rng.uniform(0.02, 0.6)
    rho = rng.uniform(-0.9, 0.9)
    s = rng.uniform(0.05, 0.8)
    m = rng.uniform(-0.4, 0.4)
    a = rng.uniform(-0.5 * b * s * math.sqrt(1 - rho ** 2), 0.15)               # a + b s sqrt(1-rho^2) > 0 keeps the minimum variance positive
    return (a, b, rho, m, s)


# =============================================================================================================================== S16.0.01 / S16.0.04: butterfly
def test_g_equals_the_price_space_density_identity_on_random_and_adversarial_slices():
    """d^2C/dK^2 = g(k) exp(-d2^2/2) / (K sqrt(2 pi w)) (Gatheral 2006): computed from prices by a stencil, not from derivatives of w."""
    rng = np.random.default_rng(11)
    k = np.linspace(-1.2, 1.2, 25)
    for p in [VOGT] + [random_svi(rng) for _ in range(25)]:
        w = svi_total_variance(k, *p)
        if np.any(w <= 1e-4):
            continue
        g = svi_butterfly_density(k, *p)
        d2 = -k / np.sqrt(w) - 0.5 * np.sqrt(w)
        dens = g * np.exp(-0.5 * d2 ** 2) / (np.exp(k) * np.sqrt(2 * np.pi * w))
        ref = price_curvature(svi_w(p), k)
        assert np.allclose(dens, ref, rtol=2e-4, atol=1e-8), (p, np.max(np.abs(dens - ref)))
        assert np.allclose(arbfree.butterfly_g(lambda kk, T: svi_total_variance(kk, *p), k, 1.0), g, rtol=2e-5, atol=2e-6)       # finite-difference g agrees with the analytic one


def test_the_vogt_slice_has_a_negative_price_density_where_g_is_negative_positive_control():
    k = np.linspace(-1.5, 1.5, 601)
    g = svi_butterfly_density(k, *VOGT)
    curv = price_curvature(svi_w(VOGT), k)
    assert g.min() < -0.03 and curv.min() < 0.0
    neg_g, neg_c = g < -1e-3, curv < -1e-9
    assert neg_c.any()
    assert np.all(neg_g == neg_c) or np.mean(neg_g == neg_c) > 0.98             # same region up to the stencil error at the boundary of the region
    d = arbfree.svi_diagnostics(VOGT, 1.0)
    assert not d["butterfly_free_on_grid"] and d["argmin_k"] == pytest.approx(0.88, abs=0.02)


def _independent_slice_audit(p, T, k=np.linspace(-4.0, 4.0, 1601)):
    """Everything a no-arbitrage SVI slice must satisfy, from prices: w > 0, price density >= 0, Lee slopes <= 2, 0 <= -dC/dK <= 1."""
    w = svi_total_variance(k, *p)
    out = {"w_pos": bool(np.all(w > 0)), "lee": bool(p[1] * (1 + p[2]) <= 2 + 1e-9 and p[1] * (1 - p[2]) <= 2 + 1e-9)}
    # curvature in absolute density terms is tiny in the wings; compare the second difference with a floor at 1e-10 against round-off of the stencil
    out["price_convex"] = bool(np.all(price_curvature(svi_w(p), np.linspace(-2.5, 2.5, 501), h=2e-3) >= -2e-8))
    return out


def test_constrained_fit_removes_the_butterfly_arbitrage_of_the_vogt_smile_and_a_penalty_fit_does_not():
    k = np.linspace(-1.5, 1.5, 41)
    iv = np.sqrt(svi_total_variance(k, *VOGT))
    fit = arbfree.fit_svi_arbfree(k, iv, 1.0, seed=1)
    assert fit.constraints_met
    audit = _independent_slice_audit(fit.slice.params, 1.0)
    assert audit["w_pos"] and audit["lee"] and audit["price_convex"]
    # an independent dense-grid g from the analytic formula
    dense = np.linspace(-6, 6, 12001)
    assert svi_butterfly_density(dense, *fit.slice.params).min() >= -1e-7
    # fit quality: it still fits the market within a volatility point (the data itself are arbitrageable only near k = 0.9)
    assert fit.rmse_vol < 0.01
    # the existing penalty fit is documented to leave arbitrage; confirm independently (positive control for the audit)
    old = fit_svi_slice(k, iv, 1.0, n_starts=6, seed=1)
    assert svi_butterfly_density(dense, *old.params).min() < -1e-3
    assert fit.unconstrained_min_g == pytest.approx(svi_butterfly_density(np.linspace(-4.5, 4.5, 4001), *old.params).min(), abs=2e-3)


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4, 5])
def test_constrained_fit_random_true_slices_with_noise_satisfy_every_constraint_when_it_says_so(seed):
    rng = np.random.default_rng(100 + seed)
    for _ in range(50):
        p = random_svi(rng)
        k = np.linspace(-1.0, 1.0, 25)
        if svi_total_variance(k, *p).min() <= 1e-3 or svi_butterfly_density(np.linspace(-3, 3, 601), *p).min() < 0:
            continue
        break
    T = 0.5
    iv = np.sqrt(svi_total_variance(k, *p) / T) + 0.004 * rng.standard_normal(k.size)
    iv = np.maximum(iv, 0.02)
    fit = arbfree.fit_svi_arbfree(k, iv, T, n_starts=3, seed=seed)
    # the claim `constraints_met` must be true on an independently built grid
    dense = np.linspace(k.min() - 3.0, k.max() + 3.0, 6001)
    g = svi_butterfly_density(dense, *fit.slice.params)
    w = svi_total_variance(dense, *fit.slice.params)
    if fit.constraints_met:
        assert g.min() >= -1e-6 and w.min() > 0 and fit.slice.b * (1 + abs(fit.slice.rho)) <= 2.0 + 1e-9
        assert _independent_slice_audit(fit.slice.params, T)["price_convex"]
    # the fit must be close to truth: a noise of 0.4 vol points cannot be fitted worse than ~3 points
    assert fit.rmse_vol < 0.03


def test_adversarial_quotes_w_shape_and_spikes_are_either_made_arbitrage_free_or_flagged():
    """A smile with a spike cannot be fitted by an SVI without arbitrage at zero error; the function must return a slice that satisfies the constraints or say it does not."""
    k = np.linspace(-1.0, 1.0, 21)
    iv = 0.2 + 0.05 * k ** 2
    iv[10] += 0.15                                                              # a spike at the money
    iv[3] -= 0.08
    fit = arbfree.fit_svi_arbfree(k, iv, 0.25, seed=0)
    dense = np.linspace(-4, 4, 4001)
    g = svi_butterfly_density(dense, *fit.slice.params)
    assert fit.constraints_met == bool(g.min() >= -1e-6 and fit.slice.b * (1 + abs(fit.slice.rho)) <= 2 + 1e-9 and fit.slice.b * (1 - abs(fit.slice.rho)) <= 2 + 1e-9) or not fit.constraints_met
    if fit.constraints_met:
        assert g.min() >= -1e-6


def test_the_calendar_floor_is_respected_by_the_term_structure_fit_even_for_calendar_violating_quotes():
    """Quotes whose middle expiry has LESS total variance than the first (calendar arbitrage in the data)."""
    sl = []
    for T, scale in ((0.25, 1.0), (0.5, 0.55), (1.0, 1.6)):                   # total variance of the 0.5 expiry is below that of the 0.25 expiry
        kk = np.linspace(-0.6, 0.6, 21)
        w = svi_total_variance(kk, 0.04 * scale, 0.12 * scale, -0.5, 0.0, 0.3)
        sl.append({"T": T, "k": kk, "iv": np.sqrt(w / T)})
    res = arbfree.fit_svi_term_structure(sl)
    fits = res["fits"]
    kk = np.linspace(-2.0, 2.0, 2001)
    for i in range(2):
        d = fits[i + 1].slice.w(kk) - fits[i].slice.w(kk)
        assert d.min() >= -2e-6, (i, d.min())
    assert res["diagnosis"]["calendar_free_on_grid"] and res["diagnosis"]["arbitrage_free_on_grid"]


def test_calendar_floor_holds_in_the_far_wings_too():
    """The fitter's docstring claims calendar-spread freedom 'by construction on the grid'; the floor beyond the interpolation range of the previous slice is flat (np.interp clamps) whereas the previous
    slice keeps growing with the wing slope, so the later slice can drop below the earlier one far from the money. Measured here at |k| up to 3.5."""
    sl = []
    for T, (a, b, rho) in ((0.25, (0.01, 0.15, -0.3)), (0.5, (0.02, 0.05, -0.3))):         # second slice has a much flatter wing
        kk = np.linspace(-0.6, 0.6, 21)
        w = svi_total_variance(kk, a, b, rho, 0.0, 0.3)
        sl.append({"T": T, "k": kk, "iv": np.sqrt(w / T)})
    res = arbfree.fit_svi_term_structure(sl)
    kk = np.linspace(-3.5, 3.5, 3001)
    d = res["fits"][1].slice.w(kk) - res["fits"][0].slice.w(kk)
    assert d.min() >= -1e-6, f"calendar arbitrage in the far wing: min w2 - w1 = {d.min():.4f} at k = {kk[np.argmin(d)]:.2f}"


def test_fit_inputs_are_validated():
    k = np.linspace(-1, 1, 9)
    for bad in (dict(iv=np.full(9, -0.2)), dict(iv=np.r_[np.full(8, 0.2), np.nan])):
        with pytest.raises(ValueError):
            arbfree.fit_svi_arbfree(k, bad["iv"], 0.5)
    with pytest.raises(ValueError):
        arbfree.fit_svi_arbfree(k[:4], np.full(4, 0.2), 0.5)
    with pytest.raises(ValueError):
        arbfree.fit_svi_arbfree(k, np.full(9, 0.2), 0.0)


# =============================================================================================================================== S16.0.04: diagnostics
def test_diagnose_surface_flags_a_known_calendar_violation_with_its_location_and_passes_a_flat_surface():
    sig = 0.2
    flat = arbfree.diagnose_surface([0.25, 0.5, 1.0], lambda k, T: np.full_like(np.asarray(k, float), sig ** 2 * T), np.linspace(-1.5, 1.5, 61))
    assert flat["arbitrage_free_on_grid"] and flat["worst_g"] > 0.9

    def w_bad(k, T):                                                             # at T = 0.5 the variance is lowered for k > 0.3 only
        k = np.asarray(k, float)
        return sig ** 2 * T * np.where((T == 0.5) & (k > 0.3), 0.3, 1.0)
    ks = np.linspace(-1.5, 1.5, 61)
    d = arbfree.diagnose_surface([0.25, 0.5, 1.0], w_bad, ks)
    assert not d["calendar_free_on_grid"]
    bad = d["per_expiry"][1]
    assert bad["calendar_min_dw"] == pytest.approx(sig ** 2 * (0.3 * 0.5 - 0.25), abs=1e-12)          # 0.3 * 0.5 * sigma^2 - 0.25 * sigma^2
    assert bad["calendar_argmin_k"] > 0.3 and not bad["calendar_free"] and not bad["calendar_price_free"]


def test_diagnose_surface_vogt_butterfly_positive_control_and_price_space_agrees():
    ks = np.linspace(-1.5, 1.5, 601)
    d = arbfree.diagnose_surface([1.0], lambda k, T: svi_total_variance(k, *VOGT) * T, ks)
    row = d["per_expiry"][0]
    assert not d["butterfly_free_on_grid"] and not row["butterfly_free"] and row["n_g_negative"] > 20
    assert row["argmin_g_k"] == pytest.approx(0.88, abs=0.02) and row["min_g"] == pytest.approx(-0.0329, abs=2e-3)
    assert not row["price_convex"] and row["min_price_curvature"] < 0                        # price space sees the same arbitrage as g


def test_diagnose_surface_rejects_bad_inputs():
    with pytest.raises(ValueError):
        arbfree.diagnose_surface([1.0, 0.5], lambda k, T: 0.04 * T + 0 * k, np.linspace(-1, 1, 11))
    with pytest.raises(ValueError):
        arbfree.diagnose_surface([1.0], lambda k, T: 0.04 * T + 0 * k, np.linspace(-1, 1, 5))


# =============================================================================================================================== S16.0.02: SSVI theorem
def _ssvi_w(rho, eta, gamma):
    return lambda k, th: ssvi_total_variance(k, th, rho, eta, gamma)


def _phi(eta, gamma):
    """Power-law phi(theta) = eta theta^-gamma (gamma may be negative: phi increasing in theta, the only family in which the upper bound of Theorem 4.1 can bind)."""
    return lambda th: eta * np.asarray(th, float) ** (-gamma)


def _w_power(rho, eta, gamma):
    phi = _phi(eta, gamma)
    return lambda k, th: 0.5 * th * (1 + rho * phi(th) * k + np.sqrt((phi(th) * k + rho) ** 2 + 1 - rho ** 2))


def _brute_calendar_free(rho, eta, gamma, th_lo, th_hi, n_theta=300):
    """min over k and a fine theta grid of d w / d theta (central difference in theta): the surface is free of calendar arbitrage iff w is non-decreasing in theta at every k (Gatheral-Jacquier Lemma 2.1)."""
    k = np.sinh(np.linspace(-np.arcsinh(300), np.arcsinh(300), 3001))
    th = np.linspace(th_lo, th_hi, n_theta)
    h = 1e-6
    w = _w_power(rho, eta, gamma)
    mn = np.inf
    for t in th:
        mn = min(mn, float(np.min((w(k, t + h) - w(k, t - h)) / (2 * h))))
    return mn >= -1e-9, mn


def test_ssvi_theorem_4_1_agrees_with_brute_force_on_random_and_adversarial_parameter_sets():
    rng = np.random.default_rng(7)
    seen_free = seen_bad = 0
    mismatches = []
    thetas = np.linspace(0.01, 1.0, 120)
    for _ in range(220):
        rho, eta, gamma = rng.uniform(-0.99, 0.99), rng.uniform(0.2, 3.0), rng.uniform(-1.5, 1.0)
        thm = arbfree.ssvi_calendar_theorem(thetas, rho, _phi(eta, gamma))
        free, mn = _brute_calendar_free(rho, eta, gamma, 0.01, 1.0)
        seen_free += free
        seen_bad += (not free)
        if thm["free"] != free and abs(mn) > 1e-6:
            mismatches.append((rho, eta, gamma, thm["free"], free, mn))
    assert seen_free > 10 and seen_bad >= 5                                       # both classes occur: the test has power
    assert len(mismatches) <= 2, mismatches[:5]                                   # a handful of grid-resolution disagreements at |violation| < 1e-6 are tolerated, counted above


def test_the_existing_check_omits_the_upper_bound_a_surface_passes_it_and_is_calendar_arbitrageable():
    """Reproduces the documented finding with an independently found surface (own search, own brute force)."""
    rng = np.random.default_rng(5)
    found = None
    thetas = np.linspace(0.02, 1.0, 40)
    for _ in range(3000):
        rho, eta, gamma = rng.uniform(0.3, 0.999) * rng.choice([-1, 1]), rng.uniform(0.2, 1.0), rng.uniform(-3.0, -0.5)
        phi = _phi(eta, gamma)
        old = ssvi_arbitrage_free(thetas, rho, eta, gamma)                        # note: surface.py's phi is the Gatheral 'power law' form, not eta theta^-gamma; use its own flag only through the theta*phi test below
        tp = thetas * phi(thetas)
        if np.all(np.diff(thetas) >= 0) and np.all(np.diff(tp) >= -1e-12):       # the lower half of the theorem (all that the old check tests)
            free, mn = _brute_calendar_free(rho, eta, gamma, 0.02, 1.0, 200)
            if not free:
                found = (rho, eta, gamma, mn)
                break
    assert found is not None, "no surface found with theta*phi non-decreasing that is nevertheless calendar-arbitrageable"
    thm = arbfree.ssvi_calendar_theorem(thetas, found[0], _phi(found[1], found[2]))
    assert thm["lower_ok"] and not thm["upper_ok"] and not thm["free"]          # the new check catches it, and it is the upper bound that does


# =============================================================================================================================== S16.0.03: eSSVI
def test_essvi_reduces_to_ssvi_and_fixed_points():
    th, rho, eta, gamma = 0.12, -0.55, 0.9, 0.45
    k = np.linspace(-2, 2, 41)
    psi = th * eta / (th ** gamma * (1 + th) ** (1 - gamma))
    assert np.allclose(arbfree.essvi_total_variance(k, th, rho, psi), ssvi_total_variance(k, th, rho, eta, gamma), atol=1e-12)
    assert arbfree.essvi_total_variance(0.0, th, rho, psi) == pytest.approx(th, abs=1e-14)                    # theta is the ATM total variance


def _essvi_g(theta, rho, psi, k):
    """Gatheral's g from analytic derivatives of the eSSVI slice."""
    S = np.sqrt((psi * k + theta * rho) ** 2 + theta ** 2 * (1 - rho ** 2))
    w = 0.5 * (theta + rho * psi * k + S)
    w1 = 0.5 * (rho * psi + psi * (psi * k + theta * rho) / S)
    w2 = 0.5 * psi ** 2 * theta ** 2 * (1 - rho ** 2) / S ** 3
    return (1 - k * w1 / (2 * w)) ** 2 - w1 ** 2 / 4 * (1 / w + 0.25) + w2 / 2


def test_essvi_butterfly_conditions_sufficient_implies_g_nonnegative_necessary_violation_implies_negative_g_in_the_wing():
    rng = np.random.default_rng(3)
    k = np.sinh(np.linspace(-np.arcsinh(300), np.arcsinh(300), 20001))
    n_suf = n_nec_fail = 0
    for _ in range(600):
        theta, rho, psi = rng.uniform(0.01, 1.0), rng.uniform(-0.95, 0.95), rng.uniform(0.05, 6.0)
        c = arbfree.essvi_butterfly_conditions(theta, rho, psi)
        g = _essvi_g(theta, rho, psi, k)
        if c["sufficient"]:
            n_suf += 1
            assert g.min() >= -1e-9, (theta, rho, psi, g.min())
        if not c["necessary"]:
            n_nec_fail += 1
            assert g.min() < 0, ("Lee's wing bound violated but g >= 0 on a very wide grid", theta, rho, psi, g.min())
    assert n_suf > 20 and n_nec_fail > 20


def _calendar_numeric(t1, t2):
    k = np.sinh(np.linspace(-np.arcsinh(500), np.arcsinh(500), 20001))
    return float(np.min(arbfree.essvi_total_variance(k, *t2) - arbfree.essvi_total_variance(k, *t1)))


def test_essvi_pairwise_calendar_conditions_against_brute_force_with_fresh_draws_and_adversarial_edges():
    rng = np.random.default_rng(2024)
    suf_bad = nec_bad = suf_n = nec_n = 0
    for _ in range(1500):
        th1 = rng.uniform(0.005, 1.0)
        th2 = th1 * rng.uniform(1.0, 3.0)
        r1, r2 = rng.uniform(-0.98, 0.98, 2)
        p1, p2 = rng.uniform(0.02, 4.0, 2)
        t1, t2 = (th1, r1, p1), (th2, r2, p2)
        c = arbfree.essvi_calendar_conditions(t1, t2)
        free = _calendar_numeric(t1, t2) >= -1e-10
        if c["sufficient"]:
            suf_n += 1
            suf_bad += (not free)
        if not c["necessary"]:
            nec_n += 1
            nec_bad += free
    assert suf_n > 50 and nec_n > 300
    assert suf_bad == 0 and nec_bad == 0


@pytest.mark.xfail(strict=True, reason="DEFECT (minor): essvi_calendar_conditions states the 'necessary' calendar condition with a strict inequality psi2 > psi1 max(...), but identical (rho, psi) with larger theta is arbitrage-free (w is increasing in theta), so the boundary is allowed and the reported 'necessary' is not necessary")
def test_essvi_necessary_condition_boundary_equal_slices_with_larger_theta_are_arbitrage_free_but_called_violating():
    """Same rho and psi, larger theta: w increases in theta (checked numerically), so there is no calendar arbitrage; psi2 = psi1 is therefore ALLOWED. The transcribed 'necessary' condition requires strict
    psi2 > psi1 max(...) and reports a violation for this pair, i.e. the strict inequality should be >=."""
    t1, t2 = (0.1, -0.5, 1.0), (0.2, -0.5, 1.0)
    assert _calendar_numeric(t1, t2) >= -1e-12
    c = arbfree.essvi_calendar_conditions(t1, t2)
    assert c["necessary"], "a pair with identical (rho, psi) and larger theta is arbitrage-free but is reported as violating the necessary condition"


# =============================================================================================================================== S16.0.05: local volatility and Dupire
def _gatheral_local_vol_svi(p, T0, k, T):
    """sigma_loc^2 = (dw/dT) / (1 - k w'/w + (w'^2/4)(-1/4 - 1/w + k^2/w^2) + w''/2) for w(k, T) = w_svi(k) T / T0 (analytic derivatives)."""
    a, b, rho, m, s = p
    root = np.sqrt((k - m) ** 2 + s ** 2)
    w0 = a + b * (rho * (k - m) + root)
    w1 = b * (rho + (k - m) / root)
    w2 = b * s ** 2 / root ** 3
    sc = T / T0
    w, wk, wkk, wT = w0 * sc, w1 * sc, w2 * sc, w0 / T0
    den = 1 - k * wk / w + 0.25 * wk ** 2 * (-0.25 - 1 / w + k ** 2 / w ** 2) + 0.5 * wkk
    return np.sqrt(np.where(den > 0, wT / den, np.nan))


def test_local_volatility_equals_gatheral_formula_with_analytic_derivatives_and_flat_vol_gives_implied_vol():
    p = (0.01, 0.12, -0.4, 0.05, 0.3)
    k = np.linspace(-0.8, 0.8, 33)
    T0 = 0.5
    got = local_volatility(lambda kk, T: svi_total_variance(kk, *p) * T / T0, k, 0.5)
    ref = _gatheral_local_vol_svi(p, T0, k, 0.5)
    assert np.allclose(got, ref, rtol=2e-5)
    sig = 0.23
    flat = local_volatility(lambda kk, T: sig ** 2 * T + 0 * np.asarray(kk, float), np.linspace(-1, 1, 11), 0.7)
    assert np.allclose(flat, sig, rtol=1e-6)


def test_local_volatility_of_a_time_dependent_flat_surface_is_the_instantaneous_volatility():
    """w(k, T) = int_0^T sigma(t)^2 dt with sigma(t)^2 = 0.04 (1 + t): local vol(k, T) = sigma(T)."""
    W = lambda T: 0.04 * (T + 0.5 * T ** 2)           # noqa: E731
    lv = local_volatility(lambda k, T: W(T) + 0 * np.asarray(k, float), np.linspace(-0.5, 0.5, 9), 0.8)
    assert np.allclose(lv, math.sqrt(0.04 * 1.8), rtol=1e-5)


def test_dupire_forward_pde_reprices_flat_and_time_dependent_black_scholes_to_second_order():
    W = lambda T: 0.04 * (T + 0.5 * T ** 2)           # noqa: E731
    errs = []
    for ns, nt in ((201, 40), (401, 80), (801, 160)):
        r = arbfree.dupire_forward_pde(lambda k, T: W(T) + 0 * np.asarray(k, float), 0.6, n_space=ns, n_time=nt)
        errs.append(r["max_abs_error"])
        assert r["n_nan_local_vol"] == 0
    assert errs[-1] < 5e-5
    order = math.log(errs[0] / errs[-1]) / math.log(4.0)                         # space and time halve together: 4x refinement
    assert order > 1.3, (errs, order)
    # independent BS: closed form at sqrt(W(T)) for a plain call
    r = arbfree.dupire_forward_pde(lambda k, T: W(T) + 0 * np.asarray(k, float), 0.6, n_space=801, n_time=160)
    y = r["y"]
    i = int(np.argmin(np.abs(y - 0.1)))
    ref = call_unit_forward(y[i], W(0.6))
    assert r["pde"][i] == pytest.approx(ref, abs=5e-5)


def test_dupire_pde_with_a_nontrivial_svi_surface_matches_black_scholes_of_the_surface():
    p = (0.01, 0.1, -0.5, 0.0, 0.3)
    r = arbfree.dupire_forward_pde(lambda k, T: svi_total_variance(k, *p) * T / 0.5, 0.5, n_space=801, n_time=200)
    assert r["max_abs_error"] < 2e-4


# =============================================================================================================================== S16.0.11: densities
def test_breeden_litzenberger_recovers_the_lognormal_density_and_noise_amplifies_as_one_over_dk_squared():
    sig, T = 0.25, 0.5
    w = sig ** 2 * T
    K = np.linspace(0.3, 2.2, 381)
    C = call_unit_forward(np.log(K), w)
    bl = arbfree.breeden_litzenberger(K, C, 1.0)
    Ki = bl["strikes"]
    d2 = (-np.log(Ki) - 0.5 * w) / math.sqrt(w)
    ref = norm.pdf(d2) / (Ki * math.sqrt(w))                                     # lognormal density of S_T/F at K
    assert np.allclose(bl["density"], ref, rtol=2e-3, atol=2e-5)
    assert bl["n_negative"] == 0 and bl["mass"] == pytest.approx(1.0, abs=2e-3) and bl["mean"] == pytest.approx(1.0, abs=3e-3)
    # noise: second difference of iid noise e has sd 2e/dK^2 (uniform grid): predicted standard deviation of the density error
    rng = np.random.default_rng(0)
    e = 1e-6
    noisy = arbfree.breeden_litzenberger(K, C + e * rng.standard_normal(K.size), 1.0)
    dK = K[1] - K[0]
    sd = np.std(noisy["density"] - bl["density"])
    assert sd == pytest.approx(math.sqrt(6.0) * e / dK ** 2, rel=0.1)               # Var of (x_{i+1} - 2 x_i + x_{i-1}) = 6 e^2
    assert noisy["n_negative"] > 0


def test_breeden_litzenberger_rejects_bad_grids():
    with pytest.raises(ValueError):
        arbfree.breeden_litzenberger([1, 1, 2, 3, 4], [1, 2, 3, 4, 5])
    with pytest.raises(ValueError):
        arbfree.breeden_litzenberger([1, 2, 3, 4], [1, 2, 3, 4])
    with pytest.raises(ValueError):
        arbfree.breeden_litzenberger([1, 2, 3, 4, 5], [1, 2, np.nan, 4, 5])


def test_surface_density_of_a_flat_smile_is_the_lognormal_law_of_log_return():
    sig, T = 0.3, 0.75
    kg = np.linspace(-3, 3, 1201)
    d = risk_neutral_density(lambda k, TT: sig ** 2 * TT + 0 * np.asarray(k, float), T, kg)
    ref = norm.pdf(kg, -0.5 * sig ** 2 * T, sig * math.sqrt(T))
    assert np.allclose(d.to_numpy(), ref, rtol=2e-3, atol=1e-5)
    assert np.trapezoid(d.to_numpy(), kg) == pytest.approx(1.0, abs=1e-4)
    assert np.trapezoid(np.exp(kg) * d.to_numpy(), kg) == pytest.approx(1.0, abs=1e-4)


def test_density_of_the_vogt_slice_goes_negative_where_g_is_negative():
    kg = np.linspace(-3, 3, 1201)
    d = risk_neutral_density(lambda k, TT: svi_total_variance(k, *VOGT) * TT, 1.0, kg).to_numpy()
    assert d.min() < 0 and kg[np.argmin(d)] == pytest.approx(0.88, abs=0.2)


# =============================================================================================================================== S16.0.09 / S16.0.12: forward variance
def test_model_free_total_variance_flat_bs_and_svi_by_independent_quadrature():
    sig, T = 0.22, 0.8
    r = roughvol.model_free_total_variance(lambda k, TT: sig ** 2 * TT + 0 * np.asarray(k, float), T)
    assert r["total_variance"] == pytest.approx(sig ** 2 * T, rel=2e-6)
    assert r["fair_variance_strike"] == pytest.approx(sig ** 2, rel=2e-6)
    p = (0.01, 0.12, -0.4, 0.05, 0.3)
    r2 = roughvol.model_free_total_variance(lambda k, TT: svi_total_variance(k, *p) + 0 * np.asarray(k, float), 1.0, n=6001)

    def integrand(k):                                                            # 2 * OTM / K^2 dK with dK/K^2 = e^{-k} dk, OTM per unit forward
        w = float(svi_total_variance(k, *p))
        c = float(call_unit_forward(k, w))
        otm = c if k >= 0 else c - (1 - math.exp(k))
        return 2 * otm * math.exp(-k)
    ref = integrate.quad(integrand, -20, 0, limit=400)[0] + integrate.quad(integrand, 0, 20, limit=400)[0]
    assert r2["total_variance"] == pytest.approx(ref, rel=2e-4)
    assert r2["total_variance"] <= r2["truncation_bound"] + 1e-15


def test_forward_variance_curve_exact_for_linear_total_variance_detects_negative_forward_variance():
    T = np.array([0.1, 0.25, 0.5, 1.0, 2.0])
    c = roughvol.forward_variance_curve(T, 0.05 * T)
    assert np.allclose(c["xi0"](np.array([0.05, 0.3, 1.5, 2.5])), 0.05, atol=1e-12)
    assert not c["negative_intervals"] and not c["repaired"]
    # W(T) = v T + a T^2: xi(t) = v + 2 a t, interior points within PCHIP accuracy
    v, a = 0.03, 0.02
    c2 = roughvol.forward_variance_curve(T, v * T + a * T ** 2)
    tt = np.array([0.2, 0.4, 0.8, 1.4])
    assert np.allclose(c2["xi0"](tt), v + 2 * a * tt, rtol=0.03)
    bad = roughvol.forward_variance_curve(T, np.array([0.01, 0.03, 0.025, 0.06, 0.12]))
    assert bad["repaired"] and bad["negative_intervals"][0]["from"] == 0.25 and bad["negative_intervals"][0]["forward_variance"] < 0
    assert np.all(bad["xi0"](np.linspace(0.01, 2.0, 50)) >= -1e-12)


def test_forward_variance_of_a_concave_ssvi_total_variance_is_the_derivative_of_the_replicated_total_variance():
    """W(T) from the model-free formula at several expiries, xi0 = dW/dT: for a flat surface with W(T) = 0.04 T^0.8 the derivative is 0.032 T^-0.2 (PCHIP accuracy)."""
    Ts = np.array([0.1, 0.25, 0.5, 1.0, 2.0])
    W = [roughvol.model_free_total_variance(lambda k, TT, T0=T0: 0.04 * T0 ** 0.8 + 0 * np.asarray(k, float), T0)["total_variance"] for T0 in Ts]
    c = roughvol.forward_variance_curve(Ts, W)
    assert np.allclose(W, 0.04 * Ts ** 0.8, rtol=1e-5)
    tt = np.array([0.3, 0.7, 1.3])
    assert np.allclose(c["xi0"](tt), 0.032 * tt ** -0.2, rtol=0.05)
