"""A validation suite for the pricing engines of the platform (MASTER_SPEC S16.0.28): analytical solutions, independent numerical benchmarks, no-arbitrage conditions, limiting cases and convergence.

``run_validation(groups)`` runs registered checks and returns, for each, the value found, the reference, the tolerance and whether it passed; a summary counts passes. Every check compares a
priced number with an INDEPENDENT calculation (numerical quadrature of a density, a finite difference of the price, a closed form from another source, a Monte Carlo with its own standard error,
a different algorithm for the same product), never with itself. Positive controls (a check that must FAIL on a known-bad input) are included so that a silent pass is not mistaken for evidence.

No published numerical benchmark (a table from a paper) is reproduced here: none was checked against its source in this work, so the suite makes no claim of 'replication'.
"""

from __future__ import annotations

import math
import time
from typing import Callable

import numpy as np
from scipy import integrate, stats

from . import arbfree, exotics, fourier, levy, pde, pricing, roughvol
from .greeks import bsm_greeks
from .iv import implied_vol
from .surface import ssvi_total_variance, svi_total_variance

CHECKS: dict[str, dict] = {}


def check(name: str, group: str, text: str):
    def deco(fn: Callable):
        CHECKS[name] = {"name": name, "group": group, "text": text, "fn": fn}
        return fn
    return deco


def _row(value, reference, tol, mode="abs", note=""):
    err = abs(value - reference)
    rel = err / abs(reference) if reference else float("nan")
    ok = err <= tol if mode == "abs" else (rel <= tol)
    return {"value": float(value), "reference": float(reference), "error": float(err), "tolerance": float(tol), "mode": mode, "passed": bool(ok), "note": note}


def _flag(passed, value=None, note="", reference=None, tol=None):
    return {"value": value, "reference": reference, "tolerance": tol, "passed": bool(passed), "note": note}


S0, K0, T0, R0, Q0, SIG = 100.0, 105.0, 0.75, 0.03, 0.01, 0.25


# ------------------------------------------------------------------------------------------------------------- analytical
@check("bs_vs_quadrature", "analytical", "Black-Scholes call equals the discounted integral of the payoff against the lognormal density (adaptive quadrature)")
def _c1():
    mu = math.log(S0) + (R0 - Q0 - 0.5 * SIG ** 2) * T0
    sd = SIG * math.sqrt(T0)
    f = lambda x: max(math.exp(x) - K0, 0.0) * stats.norm.pdf(x, mu, sd)         # noqa: E731
    q = integrate.quad(f, mu - 12 * sd, mu + 12 * sd, points=[math.log(K0)], limit=400, epsabs=1e-13, epsrel=1e-13)[0] * math.exp(-R0 * T0)
    return _row(float(pricing.bsm_price(S0, K0, T0, R0, Q0, SIG, True)), q, 1e-10)


@check("put_call_parity", "analytical", "C - P = S e^{-qT} - K e^{-rT} on 400 random parameter sets")
def _c2():
    rng = np.random.default_rng(1)
    S = rng.uniform(20, 200, 400)
    K = S * rng.uniform(0.5, 1.8, 400)
    T = rng.uniform(0.02, 3.0, 400)
    r, q, s = rng.uniform(-0.01, 0.08, 400), rng.uniform(0.0, 0.05, 400), rng.uniform(0.05, 0.9, 400)
    gap = np.abs(pricing.put_call_parity_gap(pricing.bsm_price(S, K, T, r, q, s, True), pricing.bsm_price(S, K, T, r, q, s, False), S, K, T, r, q))
    return _row(float(gap.max()), 0.0, 1e-10, note="largest absolute gap")


@check("bs_greeks_vs_finite_differences", "analytical", "closed-form delta, gamma, vega, theta, rho, vanna and volga against central differences of the price")
def _c3():
    S, K, T, r, q, s = 100.0, 95.0, 0.6, 0.03, 0.01, 0.3
    g = bsm_greeks(S, K, T, r, q, s, True)
    P = lambda S=S, T=T, r=r, s=s: float(pricing.bsm_price(S, K, T, r, q, s, True))          # noqa: E731
    h = 1e-3
    fd = {"delta": (P(S=S + h) - P(S=S - h)) / (2 * h), "gamma": (P(S=S + h) - 2 * P() + P(S=S - h)) / h ** 2, "vega": (P(s=s + 1e-5) - P(s=s - 1e-5)) / 2e-5,
          "theta": -(P(T=T + 1e-5) - P(T=T - 1e-5)) / 2e-5, "rho": (P(r=r + 1e-6) - P(r=r - 1e-6)) / 2e-6}
    dS = lambda s_: float(bsm_greeks(S, K, T, r, q, s_, True)["delta"])        # noqa: E731
    fd["vanna"] = (dS(s + 1e-5) - dS(s - 1e-5)) / 2e-5
    vg = lambda s_: float(bsm_greeks(S, K, T, r, q, s_, True)["vega"])         # noqa: E731
    fd["volga"] = (vg(s + 1e-5) - vg(s - 1e-5)) / 2e-5
    worst = max(abs(float(g[k]) - v) / max(abs(v), 1e-8) for k, v in fd.items())
    return _row(worst, 0.0, 2e-5, note="largest relative error over the seven Greeks")


@check("implied_vol_roundtrip", "analytical", "implied volatility inverts the price on a grid of strikes, expiries and volatilities")
def _c4():
    worst = 0.0
    for s in (0.08, 0.25, 0.8):
        for T in (0.05, 1.0):
            for k in (0.7, 1.0, 1.3):
                for call in (True, False):
                    p = float(pricing.bsm_price(100, 100 * k, T, 0.02, 0.0, s, call))
                    if p < 1e-9:
                        continue
                    worst = max(worst, abs(float(implied_vol(p, 100, 100 * k, T, 0.02, 0.0, call)) - s))
    return _row(worst, 0.0, 1e-7, note="largest volatility error")


@check("merton_series_vs_fourier", "analytical", "the Merton Poisson-weighted Black-Scholes series equals the Lewis Fourier integral of its characteristic function")
def _c5():
    m = levy.Merton(sigma=0.2, lam=0.7, mu_j=-0.1, sigma_j=0.15)
    ks = np.array([80.0, 100.0, 120.0])
    a = pricing.merton_price(100.0, ks, 0.5, 0.02, 0.0, 0.2, 0.7, -0.1, 0.15, True)
    b = fourier.price(m, 100.0, ks, 0.5, 0.02, 0.0, call=True)
    return _row(float(np.max(np.abs(a - b))), 0.0, 1e-7, note="largest price difference over three strikes")


@check("heston_fourier_vs_monte_carlo", "analytical", "Heston Fourier price within four standard errors of an independent Monte Carlo (quadratic-exponential scheme, antithetic)")
def _c6():
    p = dict(v0=0.04, kappa=2.0, theta=0.05, xi=0.5, rho=-0.7)
    fo = float(pricing.heston_price(100.0, 100.0, 1.0, 0.02, 0.0, p["v0"], p["kappa"], p["theta"], p["xi"], p["rho"], True))
    paths = levy.simulate_paths(levy.Heston(**p), 100.0, 0.02, 0.0, 1.0, 100, 60_000, seed=3, antithetic=True)
    pay = np.maximum(paths[:, -1] - 100.0, 0.0) * math.exp(-0.02)
    se = float(pay.std(ddof=1) / math.sqrt(len(pay)))
    tol = 4 * se + 0.01
    return {"value": fo, "reference": float(pay.mean()), "tolerance": float(tol), "passed": bool(abs(fo - pay.mean()) < tol),
            "note": f"tolerance = 4 x Monte Carlo standard error ({se:.4f}) + 0.01 allowed for the discretisation bias of the quadratic-exponential scheme"}


@check("heston_zero_vol_of_vol_is_black_scholes", "analytical", "Heston with a vanishing volatility of variance and zero correlation equals Black-Scholes at the integrated variance (with correlation rho the first-order effect is of size rho xi)")
def _c7():
    v0, kappa, theta = 0.04, 2.0, 0.05
    T = 0.75
    kv = theta + (v0 - theta) * (1 - math.exp(-kappa * T)) / (kappa * T)
    h = float(pricing.heston_price(100.0, 105.0, T, 0.03, 0.0, v0, kappa, theta, 1e-3, 0.0, True))
    return _row(h, float(pricing.bsm_price(100.0, 105.0, T, 0.03, 0.0, math.sqrt(kv), True)), 2e-6)


@check("barrier_in_out_parity", "analytical", "knock-in + knock-out = vanilla (Reiner-Rubinstein closed forms)")
def _c8():
    out = exotics.barrier_price(100.0, 100.0, 90.0, 0.5, 0.02, 0.0, 0.25, True, "down-out")
    inn = exotics.barrier_price(100.0, 100.0, 90.0, 0.5, 0.02, 0.0, 0.25, True, "down-in")
    return _row(out + inn, float(pricing.bsm_price(100.0, 100.0, 0.5, 0.02, 0.0, 0.25, True)), 1e-10)


@check("barrier_closed_form_vs_pde", "analytical", "down-and-out call: closed form against a finite-difference solution of the same problem")
def _c9():
    ref = exotics.barrier_price(100.0, 100.0, 90.0, 0.5, 0.02, 0.0, 0.25, True, "down-out")
    got = pde.barrier(100.0, 100.0, 90.0, 0.5, 0.02, 0.0, 0.25, True, "down-out", n_space=1200, n_time=600).price
    return _row(float(got), ref, 2e-3, note="grid 1200 x 600")


@check("american_put_vs_binomial_and_perpetual", "analytical", "American put (finite differences) against a 3000-step tree; its premium is non-negative; at a very long expiry it approaches the perpetual closed form")
def _c10():
    fd = float(pde.vanilla(100.0, 100.0, 1.0, 0.05, 0.0, 0.3, False, american=True, n_space=1000, n_time=500).price)
    tree = float(pricing.binomial_price(100.0, 100.0, 1.0, 0.05, 0.0, 0.3, False, True, 3000))
    eu = float(pricing.bsm_price(100.0, 100.0, 1.0, 0.05, 0.0, 0.3, False))
    perp = exotics.perpetual_american(100.0, 100.0, 0.05, 0.0, 0.3, False)
    long = float(pde.vanilla(100.0, 100.0, 60.0, 0.05, 0.0, 0.3, False, american=True, n_space=2500, n_time=800).price)
    pv = perp["price"] if isinstance(perp, dict) else float(perp)
    ok = abs(fd - tree) < 5e-3 and fd >= eu and abs(long - pv) / pv < 0.02
    return {"value": fd, "reference": tree, "tolerance": 5e-3, "passed": bool(ok), "note": f"European {eu:.4f}; 60-year American {long:.4f} against perpetual {pv:.4f}"}


@check("digital_vs_call_spread_limit", "analytical", "cash-or-nothing digital against the limit of a call spread (minus the strike-derivative of the call)")
def _c11():
    h = 1e-4
    cs = (float(pricing.bsm_price(100.0, 100.0 - h, 0.5, 0.02, 0.0, 0.25, True)) - float(pricing.bsm_price(100.0, 100.0 + h, 0.5, 0.02, 0.0, 0.25, True))) / (2 * h)
    return _row(float(exotics.digital_price(100.0, 100.0, 0.5, 0.02, 0.0, 0.25, True, "cash")), cs, 1e-7)


# --------------------------------------------------------------------------------------------------------------- no-arbitrage
def _price_grid(model: str):
    K = np.linspace(60.0, 160.0, 41)
    Ts = [0.25, 0.5, 1.0, 2.0]
    if model == "bs":
        return K, Ts, np.array([pricing.bsm_price(100.0, K, T, 0.0, 0.0, 0.2, True) for T in Ts])
    if model == "merton":
        m = levy.Merton(sigma=0.15, lam=0.5, mu_j=-0.1, sigma_j=0.12)
    elif model == "heston":
        m = levy.Heston(v0=0.04, kappa=2.0, theta=0.05, xi=0.5, rho=-0.7)
    else:
        raise ValueError(model)
    return K, Ts, np.array([fourier.price(m, 100.0, K, T, 0.0, 0.0, call=True) for T in Ts])


for _m in ("bs", "merton", "heston"):
    def _make(m):
        @check(f"static_no_arbitrage_{m}", "no-arbitrage", f"{m}: call prices decrease and are convex in the strike, exceed intrinsic value, and do not decrease with maturity")
        def _c():
            K, Ts, C = _price_grid(m)
            slope = np.diff(C, axis=1) / np.diff(K)
            curv = np.diff(slope, axis=1)
            intr = np.maximum(100.0 - K, 0.0)
            ok = bool(np.all(slope <= 1e-9) and np.all(slope >= -1 - 1e-9) and np.all(curv >= -1e-8) and np.all(C >= intr - 1e-8) and np.all(np.diff(C, axis=0) >= -1e-8))
            return _flag(ok, float(curv.min()), f"minimum second difference of price in the strike {curv.min():.2e}; maturity monotonicity min {np.diff(C, axis=0).min():.2e}")
        return _c
    _make(_m)


@check("surface_diagnostics_have_power", "no-arbitrage", "positive control: the butterfly and calendar diagnostics flag a known bad smile (Gatheral-Jacquier Example 3.1) and pass an SSVI surface satisfying the sufficient conditions")
def _c12():
    bad = arbfree.diagnose_surface([1.0], lambda k, T: svi_total_variance(k, -0.0410, 0.1331, 0.3060, 0.3586, 0.4153) * T, np.linspace(-1.5, 1.5, 601))
    good = arbfree.diagnose_surface([0.1, 0.5, 1.0], lambda k, T: ssvi_total_variance(k, 0.04 * T / 0.25, -0.6, 0.8, 0.5), np.linspace(-1.5, 1.5, 301))
    return _flag((not bad["arbitrage_free_on_grid"]) and good["arbitrage_free_on_grid"], float(bad["worst_g"]), "the bad slice has min g = %.3f; the SSVI surface is free on the grid" % bad["worst_g"])


# ---------------------------------------------------------------------------------------------------------------- limiting cases
@check("limit_zero_volatility", "limiting", "sigma -> 0: the call tends to the discounted intrinsic value of the forward")
def _c13():
    F = S0 * math.exp((R0 - Q0) * T0)
    ref = math.exp(-R0 * T0) * max(F - K0, 0.0)
    return _row(float(pricing.bsm_price(S0, K0, T0, R0, Q0, 1e-6, True)), ref, 1e-9)


@check("limit_infinite_volatility", "limiting", "sigma -> infinity: the call tends to S e^{-qT} and the put to K e^{-rT}")
def _c14():
    c = float(pricing.bsm_price(S0, K0, T0, R0, Q0, 60.0, True))
    p = float(pricing.bsm_price(S0, K0, T0, R0, Q0, 60.0, False))
    return {"value": c, "reference": S0 * math.exp(-Q0 * T0), "tolerance": 1e-3, "passed": bool(abs(c - S0 * math.exp(-Q0 * T0)) < 1e-3 and abs(p - K0 * math.exp(-R0 * T0)) < 1e-3), "note": f"put {p:.5f}"}


@check("limit_zero_maturity_and_extreme_strikes", "limiting", "T -> 0 gives the intrinsic value; K -> 0 gives S e^{-qT}; K -> infinity gives 0")
def _c15():
    a = abs(float(pricing.bsm_price(S0, 95.0, 1e-8, R0, Q0, SIG, True)) - 5.0)
    b = abs(float(pricing.bsm_price(S0, 1e-6, T0, R0, Q0, SIG, True)) - S0 * math.exp(-Q0 * T0))
    c = float(pricing.bsm_price(S0, 1e5, T0, R0, Q0, SIG, True))
    return _flag(max(a, b, c) < 1e-4, float(max(a, b, c)), f"errors {a:.1e}, {b:.1e}, {c:.1e}")


@check("limit_rough_heston_h_half_is_heston", "limiting", "rough Heston with H = 1/2 equals Heston (price differences on five strikes)")
def _c16():
    rh = roughvol.RoughHeston(0.04, 2.0, 0.05, 0.5, -0.7, 0.5)
    he = levy.Heston(v0=0.04, kappa=2.0, theta=0.05, xi=0.5, rho=-0.7)
    K = np.array([0.8, 0.9, 1.0, 1.1, 1.3])
    return _row(float(np.max(np.abs(rh.call_prices(K, 1.0, n_steps=200) - fourier.price(he, 1.0, K, 1.0, call=True)))), 0.0, 3e-5)


@check("limit_rbergomi_zero_vol_of_vol", "limiting", "rough Bergomi with a vanishing vol-of-vol equals Black-Scholes at the integrated forward variance (within five standard errors)")
def _c17():
    rb = roughvol.RoughBergomi(0.1, 1e-6, -0.6, 0.04)
    r = rb.price([1.0], 0.5, n_steps=50, n_paths=40_000, seed=4)
    ref = float(pricing.bsm_price(1.0, 1.0, 0.5, 0.0, 0.0, math.sqrt(0.04), True))
    return {"value": float(r["price"][0]), "reference": ref, "tolerance": 5 * float(r["se"][0]), "passed": bool(abs(r["price"][0] - ref) < 5 * r["se"][0] + 1e-5), "note": f"standard error {r['se'][0]:.2e}"}


# ------------------------------------------------------------------------------------------------------------------ convergence
@check("convergence_binomial", "convergence", "CRR tree error against Black-Scholes falls at about first order in the number of steps (averaged over the odd-even oscillation)")
def _c18():
    ref = float(pricing.bsm_price(100.0, 100.0, 1.0, 0.03, 0.0, 0.25, True))
    ns = [100, 200, 400, 800, 1600]
    errs = [abs(0.5 * (pricing.binomial_price(100.0, 100.0, 1.0, 0.03, 0.0, 0.25, True, False, n) + pricing.binomial_price(100.0, 100.0, 1.0, 0.03, 0.0, 0.25, True, False, n + 1)) - ref) for n in ns]
    slope = float(np.polyfit(np.log(ns), np.log(errs), 1)[0])
    return _flag(-2.3 < slope < -0.7, slope, f"errors {['%.1e' % e for e in errs]}; observed order {-slope:.2f}")


@check("convergence_crank_nicolson", "convergence", "Crank-Nicolson (Rannacher start) vanilla price error falls at about second order")
def _c19():
    ref = float(pricing.bsm_price(100.0, 100.0, 1.0, 0.03, 0.0, 0.25, True))
    c = pde.convergence(lambda ns, nt: pde.vanilla(100.0, 100.0, 1.0, 0.03, 0.0, 0.25, True, n_space=ns, n_time=nt).price, ref, levels=(1, 2, 4, 8), base_space=100, base_time=50)
    return _flag(c["order"] > 1.5, c["order"], f"errors {['%.1e' % e for e in c['errors']]}")


@check("convergence_lewis_quadrature", "convergence", "the Fourier integral of Heston converges as the integration step is refined")
def _c20():
    he = levy.Heston(v0=0.04, kappa=2.0, theta=0.05, xi=0.5, rho=-0.7)
    steps = [0.5, 0.25, 0.1, 0.05]
    p = [float(fourier.lewis_call(he, 100.0, np.array([100.0]), 1.0, 0.02, 0.0, step=s)[0]) for s in steps]
    errs = [abs(x - p[-1]) for x in p[:-1]]
    return _flag(errs[0] > errs[1] > errs[2] - 1e-15 or errs[2] < 1e-9, errs[-1], f"differences from the finest: {['%.1e' % e for e in errs]}")


@check("convergence_monte_carlo_rate_and_coverage", "convergence", "Monte Carlo standard error falls like N^{-1/2}, its 95% interval covers the Black-Scholes price at the nominal rate (Wilson interval over 400 replications) and one large antithetic estimate (2 x 10^6 draws) lies within four standard errors of the price")
def _c21():
    from .volstrat import wilson
    ref = float(pricing.bsm_price(100.0, 100.0, 1.0, 0.0, 0.0, 0.25, True))
    rng = np.random.default_rng(5)
    hits, se_by_n = 0, {}
    for rep in range(400):
        z = rng.standard_normal(1000)
        pay = np.maximum(100.0 * np.exp(-0.5 * 0.0625 + 0.25 * z) - 100.0, 0.0)
        se = pay.std(ddof=1) / math.sqrt(1000)
        hits += int(abs(pay.mean() - ref) <= 1.96 * se)
    for n in (1000, 4000, 16000, 64000):
        z = rng.standard_normal(n)
        se_by_n[n] = float(np.maximum(100.0 * np.exp(-0.5 * 0.0625 + 0.25 * z) - 100.0, 0.0).std(ddof=1) / math.sqrt(n))
    slope = float(np.polyfit(np.log(list(se_by_n)), np.log(list(se_by_n.values())), 1)[0])
    lo, hi = wilson(hits, 400)
    # the coverage of 400 replications of 1000 draws cannot resolve a pricing error of 0.5% (the standard error of one replication is about 4.5% of the price), so a bias is also tested by ONE large
    # antithetic estimate: its standard error is about 0.07% of the price and four of them are 0.3% (power added after independent verification found that a 0.5% error passed the coverage test)
    zb = rng.standard_normal(1_000_000)
    pair = 0.5 * (np.maximum(100.0 * np.exp(-0.5 * 0.0625 + 0.25 * zb) - 100.0, 0.0) + np.maximum(100.0 * np.exp(-0.5 * 0.0625 - 0.25 * zb) - 100.0, 0.0))
    se_big = float(pair.std(ddof=1) / math.sqrt(len(pair)))
    z_big = float((pair.mean() - ref) / se_big)
    return _flag(lo <= 0.95 <= hi * 1.0001 + 0.01 and -0.6 < slope < -0.4 and abs(z_big) < 4.0, slope,
                 f"coverage {hits / 400:.3f} (Wilson {lo:.3f}-{hi:.3f}); standard-error slope {slope:.3f}; large antithetic estimate {z_big:+.2f} standard errors from the price (standard error {se_big:.4f} = {100 * se_big / ref:.2f}% of the price)")


@check("convergence_rough_heston_adams", "convergence", "the Adams scheme for the fractional Riccati equation converges as the number of steps doubles (H = 0.1)")
def _c22():
    rh = roughvol.RoughHeston(0.04, 1.5, 0.06, 0.4, -0.7, 0.1)
    K = np.array([0.9, 1.0, 1.1])
    c = [rh.call_prices(K, 0.5, n_steps=n) for n in (100, 200, 400, 800)]
    d = [float(np.max(np.abs(c[i] - c[-1]))) for i in range(3)]
    return _flag(d[0] > d[1] > d[2], d[2], f"differences from 800 steps: {['%.1e' % x for x in d]}")


@check("local_volatility_reprices_the_surface", "convergence", "the Dupire forward PDE with the surface's own local volatility reproduces the surface's Black-Scholes prices")
def _c23():
    r = arbfree.dupire_forward_pde(lambda k, T: ssvi_total_variance(k, 0.08 * T, -0.6, 1.0, 0.5), 0.5, n_space=701, n_time=200)
    return _row(r["max_abs_error"], 0.0, 3e-4, note="largest price error for |ln K/F| <= 1.5")


def run_validation(groups=None, names=None) -> dict:
    """Run the registered checks (all, those of ``groups``, or those in ``names``); each runs in its own try block so one failure of the code under test does not hide the others."""
    out, t0 = [], time.perf_counter()
    for name, c in CHECKS.items():
        if (groups and c["group"] not in groups) or (names and name not in names):
            continue
        t1 = time.perf_counter()
        try:
            r = c["fn"]()
        except Exception as exc:                              # a crash of the code under test is a failed check, reported
            r = {"value": None, "reference": None, "tolerance": None, "passed": False, "note": f"raised {type(exc).__name__}: {exc}"}
        out.append({"name": name, "group": c["group"], "text": c["text"], **r, "seconds": time.perf_counter() - t1})
    n_pass = sum(1 for r in out if r["passed"])
    return {"checks": out, "n": len(out), "passed": n_pass, "failed": len(out) - n_pass, "seconds": time.perf_counter() - t0, "groups": sorted({c["group"] for c in CHECKS.values()})}
