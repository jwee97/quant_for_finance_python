"""Arbitrage-constrained SVI, eSSVI, static-arbitrage diagnostics and a Dupire forward-PDE check of local volatility (MASTER_SPEC section 16, rows S16.0.01 - S16.0.05).

Coordinates are those of ``surface.py``: total implied variance ``w(k, T) = sigma_imp^2 T`` against log-forward-moneyness ``k = ln(K / F_T)``.

What the module adds to ``surface.py`` (which it does not change):

* ``fit_svi_arbfree``: SVI calibrated by constrained least squares in which the butterfly condition ``g(k) >= 0`` on a dense grid, the positivity of the variance, Roger Lee's wing bound
  ``b (1 +- rho) <= 2`` and (optionally) calendar monotonicity against a previously fitted shorter expiry are HARD constraints, not penalties. ``surface.fit_svi_slice`` penalises a negative
  ``g`` and can return a slice that still admits butterfly arbitrage; the report of this module says whether the constraints were met and which were active.
* ``fit_svi_term_structure``: a sequence of expiries fitted one after the other, each constrained to lie on or above the previous slice (calendar-spread freedom by construction on the grid).
* eSSVI (Hendriks and Martini 2019): ``w = (theta + rho psi k + sqrt((psi k + theta rho)^2 + theta^2 (1 - rho^2))) / 2`` with a maturity-dependent correlation ``rho(T)`` and ``psi = theta phi``;
  the pairwise calendar-spread conditions and the Gatheral-Jacquier butterfly conditions as they are stated in the literature (see the docstrings: they were read in the arXiv text of Mingone
  2022, which restates them) and a numerical check of each against the surface itself.
* ``diagnose_surface``: calendar and butterfly diagnostics of ANY total-variance surface, in total-variance space (``g(k)``, ``w(k, T2) - w(k, T1)``) and in price space (monotonicity and
  convexity of the forward-normalised call price in the strike, monotonicity in maturity), with the size and location of the worst violation.
* ``dupire_forward_pde``: the Dupire forward equation for forward call prices solved by finite differences (Crank-Nicolson after two implicit Rannacher steps) with the local volatility of a surface; if the local volatility is the surface's, the
  PDE reproduces the surface's Black-Scholes prices (the consistency check of ``surface.local_volatility``).

Assumptions: zero rates and dividends in the normalised coordinates (the forward is the numeraire-free martingale, so ``c(k, T) = N(d1) - e^k N(d2)`` is the call price per unit of forward);
no-arbitrage is checked on the grid supplied, not for every ``k`` (a violation outside the grid is invisible).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import optimize
from scipy.linalg import solve_banded
from scipy.stats import norm

from .surface import SVISlice, fit_svi_slice, local_volatility, svi_butterfly_density, svi_total_variance

LEE_SLOPE = 2.0                      # Roger Lee's moment formula: the slope of total variance in |k| is at most 2


# ------------------------------------------------------------------------------------------------------------------ price space
def forward_call(k, w):
    """Black call per unit forward, strike ``e^k``: ``N(d1) - e^k N(d2)``, ``d1 = -k / sqrt(w) + sqrt(w) / 2`` (intrinsic value as ``w -> 0``)."""
    k, w = np.broadcast_arrays(np.asarray(k, float), np.asarray(w, float))
    sw = np.sqrt(np.maximum(w, 1e-300))
    d1 = -k / sw + 0.5 * sw
    out = norm.cdf(d1) - np.exp(k) * norm.cdf(d1 - sw)
    return np.where(w > 1e-14, out, np.maximum(1.0 - np.exp(k), 0.0))


def butterfly_g(w_fun, k, T, h: float = 1e-4):
    """Gatheral's ``g(k)`` of a total-variance function by central differences (``g >= 0`` for all ``k`` is necessary for a butterfly-arbitrage-free slice).
    ``g`` is NaN where ``w <= 0``."""
    k = np.asarray(k, float)
    w0, wp, wm = w_fun(k, T), w_fun(k + h, T), w_fun(k - h, T)
    w1, w2 = (wp - wm) / (2 * h), (wp - 2 * w0 + wm) / h ** 2
    with np.errstate(invalid="ignore", divide="ignore"):
        g = (1.0 - k * w1 / (2.0 * w0)) ** 2 - w1 ** 2 / 4.0 * (1.0 / w0 + 0.25) + w2 / 2.0
    return np.where(w0 > 0, g, np.nan)


# ---------------------------------------------------------------------------------------------------------------- SVI diagnostics
def svi_wing_slopes(a, b, rho, m, s) -> dict:
    """Slopes of total variance in ``k`` as ``k -> -inf`` and ``+inf``: ``b (1 - rho)`` and ``b (1 + rho)``. Both must be at most 2 (Lee)."""
    return {"left": float(b * (1.0 - rho)), "right": float(b * (1.0 + rho))}


def svi_diagnostics(params, T: float, k_range=(-4.0, 4.0), n: int = 2001) -> dict:
    """Constraint report for one SVI slice ``(a, b, rho, m, s)``: minimum of ``g`` on a grid and where, minimum total variance, the wing slopes against Lee's bound, the parameter
    domain (``b >= 0``, ``|rho| < 1``, ``s > 0``) and the minimum-variance condition ``a + b s sqrt(1 - rho^2) >= 0``."""
    a, b, rho, m, s = (float(x) for x in params)
    k = np.linspace(*k_range, n)
    g = svi_butterfly_density(k, a, b, rho, m, s)
    w = svi_total_variance(k, a, b, rho, m, s)
    wing = svi_wing_slopes(a, b, rho, m, s)
    i = int(np.nanargmin(g)) if np.isfinite(g).any() else 0
    domain = bool(b >= 0 and abs(rho) < 1 and s > 0)
    min_var = a + b * s * np.sqrt(max(1 - rho ** 2, 0.0))
    return {"min_g": float(np.nanmin(g)), "argmin_k": float(k[i]), "butterfly_free_on_grid": bool(np.all(g >= -1e-10)), "min_w": float(w.min()), "positive_variance": bool(w.min() > 0), "wing_slopes": wing,
            "lee_ok": bool(wing["left"] <= LEE_SLOPE + 1e-12 and wing["right"] <= LEE_SLOPE + 1e-12), "domain_ok": domain, "min_variance_param": float(min_var), "grid": [float(k_range[0]), float(k_range[1]), int(n)],
            "T": float(T)}


# --------------------------------------------------------------------------------------------------------- constrained SVI fit
@dataclass
class SVIFit:
    slice: SVISlice
    rmse_vol: float                  # root-mean-square error in implied volatility (0.01 = one point)
    success: bool                    # the solver reports that its constraints are met
    constraints_met: bool            # verified independently of the solver on a denser grid
    diagnostics: dict
    active: list = field(default_factory=list)   # which constraint families bind (g on the grid, calendar, Lee wing)
    message: str = ""
    unconstrained_min_g: float = float("nan")    # g of the penalty fit ``surface.fit_svi_slice`` for the same data (does it admit arbitrage?)


def _svi_constraint_funcs(k_grid, w_floor, eps_w: float, wing_cap: float, margin_g: float):
    def cons(p):
        a, b, rho, m, s = p
        g = svi_butterfly_density(k_grid, a, b, rho, m, s) - margin_g
        w = svi_total_variance(k_grid, a, b, rho, m, s)
        out = [g, w - eps_w, [wing_cap - b * (1 + rho), wing_cap - b * (1 - rho), a + b * s * np.sqrt(max(1 - rho ** 2, 0.0))]]
        if w_floor is not None:
            out.append(w - w_floor)
        return np.concatenate([np.atleast_1d(x) for x in out])
    return cons


def fit_svi_arbfree(k, iv, T: float, weights=None, w_floor=None, floor_grid=None, n_starts: int = 4, seed: int = 0, grid_points: int = 121, k_pad: float = 3.0, wing_cap: float = 1.98,
                    margin_g: float = 1e-6) -> SVIFit:
    """SVI fit under hard no-arbitrage constraints.

    Minimises ``sum_i wt_i (sigma_model(k_i) - iv_i)^2`` (implied-volatility space, so wings are not over-weighted) over ``(a, b, rho, m, s)`` subject to
      * ``g(k_j) >= margin_g`` on a grid of ``grid_points`` points covering the data range padded by ``k_pad`` on each side (butterfly),
      * ``w(k_j) > 0``, ``b (1 +- rho) <= wing_cap`` (< 2: Lee), ``a + b s sqrt(1 - rho^2) >= 0``,
      * optionally ``w(k_j) >= w_floor(k_j)`` on ``floor_grid`` (calendar: this slice may not fall below a shorter expiry).
    SLSQP from several starts (the unconstrained fit of ``surface.fit_svi_slice`` among them); the best FEASIBLE end point is kept. If no start is feasible the least-violating one is returned with
    ``constraints_met = False``: the function never hides a failure. Constraint satisfaction is re-verified on a grid 4x denser than the one the solver saw."""
    k, iv = np.asarray(k, float), np.asarray(iv, float)
    if k.ndim != 1 or k.shape != iv.shape or len(k) < 5 or not np.all(np.isfinite(k)) or not np.all(np.isfinite(iv)) or np.any(iv <= 0) or not T > 0:
        raise ValueError("an SVI fit needs at least five finite (k, iv) pairs with positive volatilities and T > 0")
    wt = np.ones_like(k) if weights is None else np.asarray(weights, float)
    if wt.shape != k.shape or np.any(wt < 0):
        raise ValueError("weights must be non-negative, one per quote")
    wt = wt / wt.mean()
    grid = np.linspace(k.min() - k_pad, k.max() + k_pad, grid_points)
    dense = np.linspace(k.min() - k_pad, k.max() + k_pad, 4001)
    fl = None
    if w_floor is not None:
        fg = np.asarray(floor_grid if floor_grid is not None else grid, float)
        fl_vals = np.asarray(w_floor, float)
        if fg.shape != fl_vals.shape:
            raise ValueError("w_floor needs one value per point of floor_grid")
        fl = np.interp(grid, fg, fl_vals) + 1e-6
    cons = _svi_constraint_funcs(grid, fl, 1e-8, wing_cap, margin_g)
    w_mkt_scale = float(np.mean(iv ** 2 * T))

    def obj(p):
        a, b, rho, m, s = p
        w = svi_total_variance(k, a, b, rho, m, s)
        model_iv = np.sqrt(np.maximum(w, 1e-12) / T)
        return float(np.sum(wt * (model_iv - iv) ** 2)) * 1e2

    bounds = [(-1.0, max(5 * w_mkt_scale * 3, 1.0)), (1e-6, wing_cap), (-0.995, 0.995), (k.min() - 1.0, k.max() + 1.0), (1e-3, 3.0)]
    starts = []
    try:
        base = fit_svi_slice(k, iv, T, n_starts=6, seed=seed)
        starts.append(list(base.params))
        unconstrained_min_g = float(np.min(svi_butterfly_density(dense, *base.params)))
    except Exception:                                                                    # the penalty fit failing is not fatal
        unconstrained_min_g = float("nan")
    rng = np.random.default_rng(seed)
    atm = float(np.interp(0.0, k, iv ** 2 * T)) if k.min() < 0 < k.max() else w_mkt_scale
    for _ in range(max(n_starts - len(starts), 0)):
        starts.append([0.5 * atm * rng.random(), 0.02 + 0.3 * rng.random(), -0.9 + 1.6 * rng.random(), float(rng.uniform(k.min(), k.max()) * 0.5), 0.05 + 0.4 * rng.random()])
    def solve(p0, cons_fn):
        sol = optimize.minimize(obj, np.clip(p0, [b[0] for b in bounds], [b[1] for b in bounds]), method="SLSQP", bounds=bounds, constraints=[{"type": "ineq", "fun": cons_fn}],
                                options={"maxiter": 150, "ftol": 1e-12})
        viol = float(max(0.0, -np.min(cons_fn(sol.x))))
        return sol, viol

    best, best_key = None, None
    for p0 in starts:
        try:
            sol, viol = solve(p0, cons)
        except (ValueError, FloatingPointError):
            continue
        key = (viol > 1e-7, viol if viol > 1e-7 else sol.fun)                           # feasible beats infeasible; then the objective
        if best is None or key < best_key:
            best, best_key = sol, key
    if best is None:
        raise ValueError("the constrained SVI fit failed from every start")
    # cutting planes: the solver saw a grid; where the denser grid still shows g < 0 (or a calendar gap) add those points as constraints and re-solve from the incumbent
    extra = np.array([])
    for _ in range(6):
        gd = svi_butterfly_density(dense, *best.x)
        bad = dense[gd < -1e-9]
        if fl is not None:
            bad = np.r_[bad, dense[svi_total_variance(dense, *best.x) < np.interp(dense, grid, fl) - 1e-9]]
        if not bad.size:
            break
        extra = np.unique(np.r_[extra, bad[:: max(1, bad.size // 12)], dense[int(np.argmin(gd))]])
        grid2 = np.unique(np.r_[grid, extra])
        fl2 = None if fl is None else np.interp(grid2, grid, fl)
        cons2 = _svi_constraint_funcs(grid2, fl2, 1e-8, wing_cap, margin_g)
        try:
            sol, viol = solve(best.x, cons2)
        except (ValueError, FloatingPointError):
            break
        best = sol
        grid, fl, cons = grid2, fl2, cons2
    a, b, rho, m, s = (float(x) for x in best.x)
    sl = SVISlice(a, b, rho, m, s, float(T))
    sl.rmse = float(np.sqrt(np.mean((np.sqrt(np.maximum(svi_total_variance(k, a, b, rho, m, s), 1e-12) / T) - iv) ** 2)))
    diag = svi_diagnostics(best.x, T, (float(dense[0]), float(dense[-1])), len(dense))
    met = bool(diag["butterfly_free_on_grid"] and diag["positive_variance"] and diag["lee_ok"] and diag["domain_ok"] and diag["min_variance_param"] >= -1e-9)
    if fl is not None:
        floor_dense = np.interp(dense, grid, fl)
        gap = float(np.min(svi_total_variance(dense, a, b, rho, m, s) - floor_dense))
        diag["calendar_min_gap"] = gap
        met = met and gap >= -1e-7
    c = cons(best.x)
    n_g = len(grid)
    active = []
    if np.min(c[:n_g]) < 1e-5:
        active.append("butterfly g(k) >= 0")
    if np.min(c[2 * n_g:2 * n_g + 2]) < 1e-4:
        active.append("Lee wing slope")
    if fl is not None and np.min(c[2 * n_g + 3:]) < 1e-5:
        active.append("calendar floor")
    return SVIFit(sl, sl.rmse, bool(best.success), met, diag, active, str(best.message), unconstrained_min_g)


def fit_svi_term_structure(slices: list[dict], **kw) -> dict:
    """Fit expiries in increasing order, each constrained above the previous fitted slice. ``slices`` is a list of ``{"T", "k", "iv"}``. Returns the fits and a surface diagnosis."""
    order = sorted(slices, key=lambda d: d["T"])
    fits, prev = [], None
    for d in order:
        floor = None
        if prev is not None:
            kk = np.linspace(min(np.min(d["k"]), np.min(prev[0])) - 1.5, max(np.max(d["k"]), np.max(prev[0])) + 1.5, 241)
            floor = (kk, prev[1].w(kk))
        f = fit_svi_arbfree(d["k"], d["iv"], d["T"], w_floor=None if floor is None else floor[1], floor_grid=None if floor is None else floor[0], **kw)
        fits.append(f)
        prev = (np.asarray(d["k"], float), f.slice)
    surf = diagnose_surface([f.slice.T for f in fits], lambda k, T: _interp_slices(fits, k, T), np.linspace(-1.5, 1.5, 241))
    return {"fits": fits, "diagnosis": surf}


def _interp_slices(fits, k, T):
    """Total variance at ``T`` by linear interpolation in ``T`` of the fitted slices at fixed ``k`` (flat extrapolation of the variance per unit time outside the expiries)."""
    Ts = np.array([f.slice.T for f in fits])
    k = np.asarray(k, float)
    W = np.array([f.slice.w(k) for f in fits])
    T = float(T)
    if T <= Ts[0]:
        return W[0] * T / Ts[0]
    if T >= Ts[-1]:
        return W[-1] * T / Ts[-1]
    j = max(int(np.searchsorted(Ts, T)) - 1, 0)                  # T is inside the expiries here (the branches above take the ends)
    lam = (T - Ts[j]) / (Ts[j + 1] - Ts[j])
    return (1 - lam) * W[j] + lam * W[j + 1]


# ---------------------------------------------------------------------------------------------------------- surface diagnostics
def diagnose_surface(expiries, w_fun, k_grid, tol: float = 1e-9, min_prob: float = 0.0) -> dict:
    """Static-arbitrage diagnostics of a surface ``w_fun(k, T)`` at the given expiries on the log-moneyness grid ``k_grid``.

    Total-variance space: butterfly ``g(k) >= 0`` per expiry; calendar ``w(k, T_j+1) - w(k, T_j) >= 0`` for every ``k`` (Gatheral-Jacquier, Lemma 2.1: with these coordinates, absence of
    calendar-spread arbitrage is equivalent to total variance not decreasing in ``T`` at fixed ``k`` given the surface is continuous and ``w(k, 0) = 0``).
    Price space (forward-normalised call ``c(k, T)``): ``c`` decreasing in the strike with slope in ``[-1, 0]``, convex in the strike, ``c >= (1 - e^k)^+`` and increasing in maturity at fixed ``k``.
    Each entry reports the worst value and where it occurs; ``arbitrage_free_on_grid`` is the conjunction. Violations between grid points or outside the grid are not seen."""
    k = np.asarray(k_grid, float)
    Ts = [float(t) for t in expiries]
    if len(k) < 7 or any(t <= 0 for t in Ts) or sorted(Ts) != Ts:
        raise ValueError("diagnose_surface needs a grid of at least 7 points and increasing positive expiries")
    per, prev = [], None
    K = np.exp(k)
    for T in Ts:
        w = np.asarray(w_fun(k, T), float)
        g = butterfly_g(w_fun, k, T)
        c = forward_call(k, w)
        dK = np.diff(K)
        slope = np.diff(c) / dK
        curv = np.diff(slope) / (0.5 * (dK[1:] + dK[:-1]))
        ig = int(np.nanargmin(g))
        row = {"T": T, "min_g": float(np.nanmin(g)), "argmin_g_k": float(k[ig]), "n_g_negative": int(np.sum(g < -tol)), "min_w": float(w.min()),
               "price_monotone": bool(np.all(slope <= tol) and np.all(slope >= -1 - tol)), "min_price_curvature": float(curv.min()), "price_convex": bool(np.all(curv >= -1e-7)),
               "above_intrinsic": bool(np.all(c >= np.maximum(1 - K, 0) - 1e-10)),
               "butterfly_free": bool(np.nanmin(g) >= -tol and w.min() > 0)}
        if prev is not None:
            dw = w - prev["w"]
            dc = c - prev["c"]
            ic = int(np.argmin(dw))
            row.update(calendar_min_dw=float(dw.min()), calendar_argmin_k=float(k[ic]), calendar_free=bool(dw.min() >= -tol), calendar_min_dc=float(dc.min()), calendar_price_free=bool(dc.min() >= -1e-10))
        per.append(row)
        prev = {"w": w, "c": c}
    bfly = all(r["butterfly_free"] and r["price_convex"] and r["price_monotone"] and r["above_intrinsic"] for r in per)
    cal = all(r.get("calendar_free", True) and r.get("calendar_price_free", True) for r in per)
    return {"per_expiry": per, "butterfly_free_on_grid": bool(bfly), "calendar_free_on_grid": bool(cal), "arbitrage_free_on_grid": bool(bfly and cal), "grid": [float(k[0]), float(k[-1]), int(len(k))],
            "worst_g": float(min(r["min_g"] for r in per)), "worst_calendar": float(min([r.get("calendar_min_dw", 0.0) for r in per] + [0.0])),
            "note": "checked on the grid only; zero rates and dividends (forward-normalised); a surface passing here may still violate the conditions between grid points"}


# ------------------------------------------------------------------------------------------------------------------------- eSSVI
def essvi_total_variance(k, theta, rho, psi):
    """eSSVI slice (Hendriks and Martini 2019; as restated in Mingone 2022): ``w = (theta + rho psi k + sqrt((psi k + theta rho)^2 + theta^2 (1 - rho^2))) / 2``, ``psi = theta phi``.
    It equals the SSVI slice with ``phi = psi / theta``; ``rho`` may differ from slice to slice (in SSVI it is one constant)."""
    k = np.asarray(k, float)
    return 0.5 * (theta + rho * psi * k + np.sqrt((psi * k + theta * rho) ** 2 + theta ** 2 * (1.0 - rho ** 2)))


def essvi_butterfly_conditions(theta, rho, psi) -> dict:
    """Gatheral-Jacquier conditions for one slice: necessary ``psi (1 + |rho|) <= 4`` (Lee's wing bound), sufficient additionally ``psi^2 (1 + |rho|) <= 4 theta``
    (arXiv:1204.0646 Theorem 4.2 and Lemma 4.2, in the (theta, psi) form of Mingone 2022). Sufficient, not necessary: a slice may be arbitrage-free and fail the second one."""
    nec = psi * (1 + abs(rho)) <= 4.0
    suf = bool(nec and psi ** 2 * (1 + abs(rho)) <= 4.0 * theta)
    return {"necessary": bool(nec), "sufficient": suf}


def essvi_calendar_conditions(t1, t2) -> dict:
    """Pairwise calendar-spread conditions between ``(theta, rho, psi)`` of two slices ``t1`` (shorter) and ``t2``, as stated in Mingone 2022 Section 2 citing Hendriks and Martini 2019:
    NECESSARY ``theta2 > theta1`` and ``psi2 >= psi1 max((1 + rho1)/(1 + rho2), (1 - rho1)/(1 - rho2))`` (non-strict: identical (rho, psi) with a larger theta is arbitrage-free because w increases in theta, so the boundary is allowed); SUFFICIENT: the necessary conditions and ``psi2 <= (psi1 / theta1) theta2``.
    (The paper's statement of necessity-and-sufficiency was not read in full; ``check_essvi_conditions_numerically`` compares both to the surface itself.)"""
    th1, r1, p1 = t1
    th2, r2, p2 = t2
    lower = p1 * max((1 + r1) / (1 + r2), (1 - r1) / (1 - r2))
    nec = bool(th2 > th1 and p2 >= lower)
    suf = bool(nec and p2 <= p1 / th1 * th2)
    return {"necessary": nec, "sufficient": suf, "psi_lower": float(lower), "psi_upper": float(p1 / th1 * th2)}


def essvi_calendar_numeric(t1, t2, k=None) -> float:
    """The minimum over ``k`` of ``w2(k) - w1(k)``: negative means calendar arbitrage between the slices (the ground truth the conditions above are compared to)."""
    k = np.sinh(np.linspace(-np.arcsinh(400.0), np.arcsinh(400.0), 8001)) if k is None else np.asarray(k, float)
    return float(np.min(essvi_total_variance(k, *t2) - essvi_total_variance(k, *t1)))


class ESSVISurface:
    """eSSVI parameters ``(theta_i, rho_i, psi_i)`` at expiries ``T_i``; total variance between expiries by linear interpolation in ``T`` at fixed ``k`` (an assumption, checked by
    ``diagnose_surface``: no theorem is claimed for it) and proportional to ``T`` below the first expiry."""

    def __init__(self, expiries, thetas, rhos, psis):
        o = np.argsort(expiries)
        self.expiries = np.asarray(expiries, float)[o]
        self.thetas, self.rhos, self.psis = (np.asarray(x, float)[o] for x in (thetas, rhos, psis))

    def slice_w(self, i, k):
        return essvi_total_variance(k, self.thetas[i], self.rhos[i], self.psis[i])

    def w(self, k, T):
        k = np.asarray(k, float)
        T = float(T)
        Ts = self.expiries
        if T <= Ts[0]:
            return self.slice_w(0, k) * T / Ts[0]
        if T >= Ts[-1]:
            return self.slice_w(len(Ts) - 1, k) * T / Ts[-1]
        j = max(int(np.searchsorted(Ts, T)) - 1, 0)                  # T is inside the expiries here (the branches above take the ends)
        lam = (T - Ts[j]) / (Ts[j + 1] - Ts[j])
        return (1 - lam) * self.slice_w(j, k) + lam * self.slice_w(j + 1, k)

    def conditions(self) -> dict:
        b = [essvi_butterfly_conditions(t, r, p) for t, r, p in zip(self.thetas, self.rhos, self.psis)]
        c = [essvi_calendar_conditions((self.thetas[i], self.rhos[i], self.psis[i]), (self.thetas[i + 1], self.rhos[i + 1], self.psis[i + 1])) for i in range(len(self.thetas) - 1)]
        return {"butterfly_sufficient": all(x["sufficient"] for x in b), "butterfly_necessary": all(x["necessary"] for x in b), "calendar_sufficient": all(x["sufficient"] for x in c),
                "calendar_necessary": all(x["necessary"] for x in c)}


def fit_essvi(quotes: list[dict], seed: int = 0, eps: float = 1e-3) -> dict:
    """Fit eSSVI to ``quotes = [{"T", "k", "iv"}, ...]``: ``theta_i`` is the at-the-money total variance of an (unconstrained) SVI fit of the slice, made non-decreasing; ``(rho_i, psi_i)`` are
    then fitted slice by slice in implied-volatility space under the butterfly conditions (necessary and sufficient set above) and, for ``i > 0``, the pairwise calendar conditions
    against the fitted previous slice. Returns the surface, the condition report, the numerical diagnosis, the per-slice errors, and whether any constraint was infeasible."""
    order = sorted(quotes, key=lambda d: d["T"])
    thetas = []
    for d in order:
        sl = fit_svi_slice(d["k"], d["iv"], d["T"], n_starts=5, seed=seed)
        thetas.append(float(sl.w(0.0)))
    thetas = np.maximum.accumulate(np.maximum(thetas, 1e-8))
    for i in range(1, len(thetas)):
        thetas[i] = max(thetas[i], thetas[i - 1] * (1 + 1e-6))
    rhos, psis, errs, infeasible = [], [], [], []
    for i, d in enumerate(order):
        k, iv, T, th = np.asarray(d["k"], float), np.asarray(d["iv"], float), float(d["T"]), float(thetas[i])

        def obj(p, k=k, iv=iv, T=T, th=th):
            r, ps = p
            return float(np.sum((np.sqrt(np.maximum(essvi_total_variance(k, th, r, ps), 1e-12) / T) - iv) ** 2)) * 1e2

        cons = [{"type": "ineq", "fun": lambda p: 4.0 * (1 - eps) - p[1] * (1 + abs(p[0]))},
                {"type": "ineq", "fun": lambda p, th=th: 4.0 * th * (1 - eps) - p[1] ** 2 * (1 + abs(p[0]))}]
        if i > 0:
            th0, r0, p0 = thetas[i - 1], rhos[-1], psis[-1]
            cons.append({"type": "ineq", "fun": lambda p, th=th, th0=th0, r0=r0, p0=p0: p[1] - p0 * max((1 + r0) / (1 + p[0]), (1 - r0) / (1 - p[0])) * (1 + eps * 1e-2)})
            cons.append({"type": "ineq", "fun": lambda p, th=th, th0=th0, p0=p0: p0 / th0 * th * (1 - 1e-9) - p[1]})
        best = None
        for r_init in (-0.7, -0.3, 0.0, 0.3):
            for ps_init in (0.5, 1.0, 2.0):
                sol = optimize.minimize(obj, [r_init, ps_init], method="SLSQP", bounds=[(-0.995, 0.995), (1e-4, 8.0)], constraints=cons, options={"maxiter": 200, "ftol": 1e-13})
                viol = max(0.0, -min(c["fun"](sol.x) for c in cons))
                key = (viol > 1e-7, viol if viol > 1e-7 else sol.fun)
                if best is None or key < best[0]:
                    best = (key, sol)
        sol = best[1]
        if best[0][0]:
            infeasible.append(float(T))
        rhos.append(float(sol.x[0]))
        psis.append(float(sol.x[1]))
        errs.append(float(np.sqrt(np.mean((np.sqrt(np.maximum(essvi_total_variance(k, th, sol.x[0], sol.x[1]), 1e-12) / T) - iv) ** 2))))
    surf = ESSVISurface([d["T"] for d in order], thetas, rhos, psis)
    diag = diagnose_surface([d["T"] for d in order], surf.w, np.linspace(-1.5, 1.5, 301))
    return {"surface": surf, "conditions": surf.conditions(), "diagnosis": diag, "rmse_vol_per_slice": errs, "infeasible_expiries": infeasible,
            "params": [{"T": float(t), "theta": float(a), "rho": float(b), "psi": float(c)} for t, a, b, c in zip(surf.expiries, surf.thetas, surf.rhos, surf.psis)]}


def check_essvi_conditions_numerically(n: int = 4000, seed: int = 0) -> dict:
    """Draw random slice pairs and compare the stated conditions with the ground truth ``min_k (w2 - w1)``: how often is a pair that passes the SUFFICIENT test arbitrage-free (it must always
    be), and how often is a pair that violates the NECESSARY test arbitrage-ful (it must always be). Reports the counts and any counterexample found: an unexpected count is a finding about
    either the transcription of the conditions or the paper, not hidden."""
    rng = np.random.default_rng(seed)
    suf_total = suf_bad = nec_fail_total = nec_fail_free = nec_pass_total = nec_pass_not_suf_free = 0
    examples = []
    for _ in range(n):
        th1 = rng.uniform(0.01, 0.5)
        th2 = th1 * rng.uniform(0.7, 2.5)
        r1, r2 = rng.uniform(-0.95, 0.95, 2)
        p1, p2 = rng.uniform(0.05, 3.0, 2)
        t1, t2 = (th1, r1, p1), (th2, r2, p2)
        c = essvi_calendar_conditions(t1, t2)
        free = essvi_calendar_numeric(t1, t2) >= -1e-10
        if c["sufficient"]:
            suf_total += 1
            if not free:
                suf_bad += 1
                examples.append({"t1": t1, "t2": t2, "kind": "sufficient but arbitrage"})
        if not c["necessary"]:
            nec_fail_total += 1
            if free:
                nec_fail_free += 1
                examples.append({"t1": t1, "t2": t2, "kind": "necessary violated but arbitrage-free"})
        else:
            nec_pass_total += 1
            if free and not c["sufficient"]:
                nec_pass_not_suf_free += 1
    return {"pairs": n, "sufficient_pairs": suf_total, "sufficient_but_arbitrage": suf_bad, "necessary_violated_pairs": nec_fail_total, "necessary_violated_but_free": nec_fail_free,
            "necessary_pass_not_sufficient_but_free": nec_pass_not_suf_free, "necessary_pass": nec_pass_total, "counterexamples": examples[:5]}


def ssvi_calendar_theorem(thetas, rho, phi_fun) -> dict:
    """Gatheral-Jacquier Theorem 4.1 (arXiv:1204.0646, read in the arXiv text): an SSVI surface with ATM total variance ``theta_t`` is free of calendar-spread arbitrage IF AND ONLY IF
    ``theta_t`` is non-decreasing and ``0 <= d(theta phi(theta))/d theta <= (1 + sqrt(1 - rho^2)) phi(theta) / rho^2`` (upper bound infinite at ``rho = 0``). Evaluated on a grid of ``thetas``
    by central differences. NOTE: ``surface.ssvi_arbitrage_free`` checks only the lower half (``theta phi`` non-decreasing); the upper bound is missing there."""
    th = np.asarray(thetas, float)
    h = 1e-6 * np.maximum(th, 1e-6)
    psi = lambda x: x * phi_fun(x)            # noqa: E731
    d = (psi(th + h) - psi(th - h)) / (2 * h)
    upper = np.full_like(th, np.inf) if rho == 0 else (1 + np.sqrt(1 - rho ** 2)) * phi_fun(th) / rho ** 2
    return {"monotone_theta": bool(np.all(np.diff(th) >= 0)), "lower_ok": bool(np.all(d >= -1e-9)), "upper_ok": bool(np.all(d <= upper + 1e-9)), "max_dpsi": float(d.max()), "min_dpsi": float(d.min()),
            "free": bool(np.all(np.diff(th) >= 0) and np.all(d >= -1e-9) and np.all(d <= upper + 1e-9))}


# --------------------------------------------------------------------------------------------------------------- Dupire forward PDE
def dupire_forward_pde(w_fun, T: float, k_grid=None, n_time: int = 200, y_half_width: float = 3.5, n_space: int = 701) -> dict:
    """Forward call prices from the local volatility of a total-variance surface.

    With zero rates and dividends and ``y = ln K`` (forward 1), Dupire's equation is ``c_T = 1/2 sigma_loc^2(y, T) (c_yy - c_y)`` from ``c(y, 0) = (1 - e^y)^+`` (cell-averaged, so the kink does
    not pollute the first steps). It is solved on a uniform grid with a quadratically graded time grid (small first steps); the boundary values are
    ``c = 1 - e^y`` on the left and ``0`` on the right. ``sigma_loc`` comes from ``surface.local_volatility`` (Gatheral's formula); where it is undefined (butterfly arbitrage) the call is
    reported in ``n_nan`` and the nearest finite value is used. Returns the grid, the PDE prices and the Black-Scholes prices of the surface's implied volatility for comparison."""
    y = np.linspace(-y_half_width, y_half_width, n_space) if k_grid is None else np.asarray(k_grid, float)
    dy = y[1] - y[0]
    # cell-averaged initial payoff
    edges = np.r_[y - dy / 2, y[-1] + dy / 2]
    anti = lambda x: np.where(x < 0, x - np.exp(x), -1.0)         # noqa: E731  (antiderivative of (1 - e^y)^+ up to a constant, constant beyond 0)
    c = (anti(np.minimum(edges[1:], 0.0)) - anti(np.minimum(edges[:-1], 0.0))) / dy
    times = T * (np.linspace(0, 1, n_time + 1) ** 2)          # smaller steps near T = 0 where the solution is least smooth
    n_nan = 0

    def coefficients(t):
        nonlocal n_nan
        sl = local_volatility(w_fun, y, max(t, 1e-6))
        bad = ~np.isfinite(sl)
        n_nan += int(bad.sum())
        if bad.any():
            good = np.flatnonzero(~bad)
            sl = np.interp(np.arange(len(y)), good, sl[good]) if good.size else np.full(len(y), 0.2)
        a = 0.5 * sl ** 2
        return a * (1 / dy ** 2 + 0.5 / dy), -a * 2 / dy ** 2, a * (1 / dy ** 2 - 0.5 / dy)       # coefficients of c_{i-1}, c_i, c_{i+1} in the operator A c = a (c_yy - c_y)

    for i in range(n_time):
        t0, t1 = times[i], times[i + 1]
        dt = t1 - t0
        theta = 1.0 if i < 2 else 0.5                          # Rannacher start (two implicit steps), then Crank-Nicolson at the mid-time
        lo, di, up = coefficients(t1 if theta == 1.0 else 0.5 * (t0 + t1))
        rhs = c.copy()
        if theta < 1.0:
            rhs[1:-1] = c[1:-1] + (1 - theta) * dt * (lo[1:-1] * c[:-2] + di[1:-1] * c[1:-1] + up[1:-1] * c[2:])
        ab = np.zeros((3, len(y)))
        ab[0, 1:] = -theta * dt * up[:-1]
        ab[1] = 1 - theta * dt * di
        ab[2, :-1] = -theta * dt * lo[1:]
        ab[1, 0], ab[0, 1], rhs[0] = 1.0, 0.0, 1.0 - np.exp(y[0])
        ab[1, -1], ab[2, -2], rhs[-1] = 1.0, 0.0, 0.0
        c = solve_banded((1, 1), ab, rhs)
    bs = forward_call(y, w_fun(y, T))
    return {"y": y, "pde": c, "bs": bs, "max_abs_error": float(np.max(np.abs(c - bs)[np.abs(y) <= 1.5])), "n_nan_local_vol": n_nan}


# ------------------------------------------------------------------------------------------------------ risk-neutral density
def breeden_litzenberger(strikes, calls, forward: float = 1.0) -> dict:
    """Risk-neutral density of the terminal price from call prices by the second difference in the strike (Breeden and Litzenberger 1978): ``q(K) = d^2 C / d K^2`` (undiscounted calls, ``C(K) =
    E[(S_T - K)^+]``) on the interior strikes of a possibly NON-uniform grid. Returns the density at the interior strikes, the number of NEGATIVE values (each one is a butterfly arbitrage in the quotes)
    and the Riemann sum of the density against the strike spacing (about the probability mass inside the strike range) and its mean: with noisy quotes the second difference amplifies the noise by
    ``1 / dK^2``, which is why an extraction should be made from a smoothed, arbitrage-free surface (``surface.risk_neutral_density`` / ``fit_svi_arbfree``) and not from raw quotes."""
    K = np.asarray(strikes, float)
    C = np.asarray(calls, float)
    if K.ndim != 1 or K.shape != C.shape or K.size < 5 or np.any(np.diff(K) <= 0) or not np.all(np.isfinite(C)):
        raise ValueError("need at least five increasing strikes with one finite call price each")
    h1, h2 = np.diff(K)[:-1], np.diff(K)[1:]
    q = 2.0 * (C[:-2] * h2 + C[2:] * h1 - C[1:-1] * (h1 + h2)) / (h1 * h2 * (h1 + h2))        # second derivative on a non-uniform grid
    Ki = K[1:-1]
    width = 0.5 * (h1 + h2)
    return {"strikes": Ki, "density": q, "n_negative": int(np.sum(q < -1e-12)), "min_density": float(q.min()), "mass": float(np.sum(q * width)), "mean": float(np.sum(q * Ki * width)),
            "forward": float(forward)}
