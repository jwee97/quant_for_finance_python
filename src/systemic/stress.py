"""Reverse stress testing and correlation under stress (MASTER_SPEC S12.0.15, S12.0.17).

REVERSE STRESS TEST. Instead of asking "what does this scenario cost?", ask "which scenario costs ``L``, and how implausible is it?". With risk-factor shocks ``s`` (covariance ``Sigma``, Gaussian
elliptical assumption) and a portfolio loss ``loss(s)``, the most PLAUSIBLE shock that produces the loss ``L`` is the minimiser of the Mahalanobis norm ``s' Sigma^{-1} s`` subject to ``loss(s) = L``.

* Linear loss ``loss(s) = -w' s`` (``w`` the exposures, a P&L ``w's``): the closed form is ``s* = -L Sigma w / (w' Sigma w)`` with Mahalanobis distance ``L / sqrt(w' Sigma w)`` (the loss measured in standard
  deviations of the portfolio). It needs no inverse, so it holds for a singular ``Sigma`` (the shock then lies in its range).
* Quadratic (delta-gamma) loss ``loss(s) = -(d's + s' G s / 2)``: stationary points are ``u = mu (I - mu H)^{-1} g`` in the whitened coordinates ``u = L^{-1} s`` (``Sigma = L L'``, ``g = L'd``,
  ``H = L' G L``); the multiplier ``mu`` solves a scalar equation, scanned between the poles ``1/h_j`` and refined by Brent's method; the stationary point with the smallest norm is the global minimum. This
  SECULAR-EQUATION solution is independent of the numerical optimiser (SLSQP from several starts) and the two are compared.
* With bounds on the shocks (``|s_i| <= b_i``) only the numerical solver is available (no closed form); the result reports whether the bound is active.

The plausibility ``P(chi2_k >= d^2)`` is the Gaussian probability of a shock at least as far away (Mahalanobis) as the reverse-stress scenario, in the DIRECTION-FREE sense; ``plausibility_direction`` is the
one-sided probability that the portfolio loss exceeds ``L`` for the linear case. Both rest on the Gaussian assumption and say nothing about fat tails or regime changes: HYPOTHETICAL scenarios.

ENDOGENOUS CORRELATION UNDER STRESS. "Correlations rise in a crisis" mixes three different things, which this module separates:

1. SELECTION (truncation) bias: conditioning on a large negative market move lowers the conditional variance ratio of the market and so the measured correlation, even with a CONSTANT correlation
   (Forbes and Rigobon 2002 make the related point for high-volatility windows). ``truncated_correlation_normal`` gives the exact value of ``Corr(X, Y | X <= VaR_q(X))`` for a bivariate normal;
   ``conditional_correlation`` compares the sample's tail correlation with that null.
2. TAIL DEPENDENCE: a Gaussian copula has none; a Student t copula has ``lambda = 2 t_{nu+1}(-sqrt((nu+1)(1-rho)/(1+rho)))``. ``copula_joint_tail`` gives the joint lower-tail probabilities of both.
3. REGIME MIXTURES: the covariance of a calm/stress mixture (``src.portfolio.cov_advanced.regime_mixture_covariance``) is larger and more correlated than either regime's average (a variance/means effect).

The ENDOGENOUS channel of fire sales (selling pressure that makes returns co-move) is in ``src.systemic.firesale.induced_covariance``.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import integrate, optimize, stats

from .measures import SystemicError


def _sigma(cov, name="cov") -> np.ndarray:
    c = np.asarray(cov, dtype=float)
    if c.ndim != 2 or c.shape[0] != c.shape[1] or c.shape[0] < 1 or c.shape[0] > 60 or not np.all(np.isfinite(c)):
        raise SystemicError(f"{name} must be a finite square matrix of at most 60 factors")
    if not np.allclose(c, c.T, atol=1e-10 * max(1.0, np.abs(c).max())):
        raise SystemicError(f"{name} must be symmetric")
    c = 0.5 * (c + c.T)
    if np.linalg.eigvalsh(c).min() < -1e-10 * max(1.0, np.abs(c).max()):
        raise SystemicError(f"{name} is not positive semi-definite")
    return c


def _target(loss) -> float:
    if isinstance(loss, bool) or not isinstance(loss, (int, float)) or not math.isfinite(loss) or loss <= 0:
        raise SystemicError("the loss target must be a positive number")
    return float(loss)


# ---------------------------------------------------------------------------------------------------------------------------------------------- reverse stress
def reverse_stress_linear(cov, exposures, loss: float) -> dict:
    """Closed form for a linear P&L ``w's``: ``s* = -L Sigma w/(w' Sigma w)`` (see the module docstring)."""
    S, w, L = _sigma(cov), np.asarray(exposures, dtype=float), _target(loss)
    if w.shape != (S.shape[0],) or not np.all(np.isfinite(w)):
        raise SystemicError("exposures must be one finite number per factor")
    v = float(w @ S @ w)
    if v <= 1e-300:
        raise SystemicError("the portfolio has no variance in these factors (w' Sigma w = 0): no shock in their range can produce a loss")
    s = -L * (S @ w) / v
    d = L / math.sqrt(v)
    return {"method": "closed_form_linear", "shock": s, "mahalanobis": d, "loss_achieved": float(-w @ s), "portfolio_sd": math.sqrt(v), "plausibility_direction": float(stats.norm.sf(d)),
            "plausibility_radius": float(stats.chi2.sf(d * d, df=int(np.linalg.matrix_rank(S))))}


def _whiten(S: np.ndarray):
    vals, vecs = np.linalg.eigh(S)
    keep = vals > 1e-12 * max(vals.max(), 1e-300)
    return vecs[:, keep] * np.sqrt(vals[keep])                                                   # S = Lw Lw'


def reverse_stress_quadratic(cov, delta, gamma, loss: float, bounds=None, n_start: int = 12, seed: int = 0) -> dict:
    """Minimum-Mahalanobis shock with ``-(delta's + s' Gamma s/2) = L``: the secular-equation global solution (no bounds) and the SLSQP solution (always, the only one with bounds)."""
    S, d, G, L = _sigma(cov), np.asarray(delta, dtype=float), np.asarray(gamma, dtype=float), _target(loss)
    n = S.shape[0]
    if d.shape != (n,) or G.shape != (n, n) or not np.all(np.isfinite(d)) or not np.all(np.isfinite(G)) or not np.allclose(G, G.T, atol=1e-10 * max(1.0, np.abs(G).max())):
        raise SystemicError("delta must have one entry per factor and gamma must be a symmetric factor-by-factor matrix")
    Lw = _whiten(S)
    g, H = Lw.T @ d, Lw.T @ ((G + G.T) / 2) @ Lw
    pnl = lambda u: float(g @ u + 0.5 * u @ H @ u)
    out = {"method": "quadratic", "loss_target": L}
    sec_u = None
    if bounds is None:
        h, Q = np.linalg.eigh(H)
        gt = Q.T @ g

        def f(mu):
            den = 1.0 - mu * h
            return float(np.sum(mu * gt ** 2 / den + 0.5 * h * mu ** 2 * gt ** 2 / den ** 2)) + L

        hmax = float(np.abs(h).max())
        poles = np.sort(1.0 / h[np.abs(h) > 1e-14 * max(hmax, 1e-300)]) if hmax > 0 else np.array([])
        unit = 1.0 / hmax if hmax > 0 else max(L / max(np.linalg.norm(g), 1e-300), 1.0)                 # the natural scale of the multiplier
        tau = np.sinh(np.linspace(math.asinh(1e-9), math.asinh(1e9), 6001))
        pieces = []                                                                                    # (grid, is it free of poles inside?) one grid per interval between poles
        if len(poles) == 0:
            pieces.append(np.concatenate([-unit * tau[::-1], [0.0], unit * tau]))
        else:
            pieces.append(poles[0] - unit * tau[::-1])
            for a_, b_ in zip(poles[:-1], poles[1:]):
                pieces.append(0.5 * (a_ + b_) + 0.5 * (b_ - a_) * np.tanh(np.linspace(-9.0, 9.0, 3001)))
            pieces.append(poles[-1] + unit * tau)
        cands = []
        for grid in pieces:
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                den = 1.0 - grid[:, None] * h[None, :]
                vals = (grid[:, None] * gt[None, :] ** 2 / den + 0.5 * h[None, :] * grid[:, None] ** 2 * gt[None, :] ** 2 / den ** 2).sum(axis=1) + L
            ok = np.isfinite(vals)
            for i in np.where(ok[:-1] & ok[1:] & (np.sign(vals[:-1]) * np.sign(vals[1:]) < 0))[0]:
                try:
                    cands.append(optimize.brentq(f, grid[i], grid[i + 1], xtol=1e-300, rtol=1e-14, maxiter=500))
                except ValueError:
                    pass
        sols = []
        for mu in cands:
            u = Q @ (mu * gt / (1.0 - mu * h))
            sols.append((float(u @ u), u, mu))
        # Refinement next to every pole. When the linear exposure along an eigen-direction is tiny, the root lies at a distance ~ gt_p^2 from the pole 1/h_p, far below the resolution of the grid above (and
        # below floating-point spacing in mu). Work in the coordinate t = 1 - mu h_p, in which the pole itself is exact: den_k = ((h_p - h_k) + t h_k)/h_p, mu = (1 - t)/h_p, den_p = t.
        seen = set()
        for p_idx in np.where(np.abs(h) > 1e-14 * max(hmax, 1e-300))[0]:
            key = float(f"{h[p_idx]:.10e}")
            if key in seen:
                continue
            seen.add(key)
            hp = float(h[p_idx])
            for side in (-1.0, 1.0):
                t = side * np.logspace(-60, 2, 1500)
                if side < 0:
                    t = t[::-1]
                mu_t = (1.0 - t) / hp
                with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                    den = ((hp - h)[None, :] + t[:, None] * h[None, :]) / hp
                    vals = (mu_t[:, None] * gt[None, :] ** 2 / den + 0.5 * h[None, :] * mu_t[:, None] ** 2 * gt[None, :] ** 2 / den ** 2).sum(axis=1) + L

                def ft(tv, hp=hp):
                    mu_ = (1.0 - tv) / hp
                    d_ = ((hp - h) + tv * h) / hp
                    return float(np.sum(mu_ * gt ** 2 / d_ + 0.5 * h * mu_ ** 2 * gt ** 2 / d_ ** 2)) + L

                ok = np.isfinite(vals)
                for i in np.where(ok[:-1] & ok[1:] & (np.sign(vals[:-1]) * np.sign(vals[1:]) < 0))[0]:
                    try:
                        tv = optimize.brentq(ft, t[i], t[i + 1], xtol=1e-300, rtol=1e-14, maxiter=500)
                    except ValueError:
                        continue
                    mu_ = (1.0 - tv) / hp
                    d_ = ((hp - h) + tv * h) / hp
                    if np.any(d_ == 0):
                        continue
                    u = Q @ (mu_ * gt / d_)
                    if abs(-pnl(u) - L) < 1e-7 * max(1.0, L):                                            # a bracket across another pole converges to that pole, not to a root: reject it
                        sols.append((float(u @ u), u, mu_))
        if sols:
            sols.sort(key=lambda t: t[0])
            u = sols[0][1]
            sec_u = u
            out["secular"] = {"mahalanobis": math.sqrt(sols[0][0]), "multiplier": sols[0][2], "n_stationary_points": len(sols), "shock": Lw @ u, "loss_achieved": -pnl(u)}
        else:
            out["secular"] = None
    # numerical solver (the only one with bounds)
    rng = np.random.default_rng(seed)
    k = Lw.shape[1]
    cons = [{"type": "eq", "fun": lambda u: -pnl(u) - L, "jac": lambda u: -(g + H @ u)}]
    bnds = None
    if bounds is not None:
        b = np.asarray(bounds, dtype=float)
        if b.shape != (n,) or not np.all(b > 0):
            raise SystemicError("bounds must be one positive cap per factor (|shock_i| <= cap_i)")
        cons.append({"type": "ineq", "fun": lambda u, b=b: b - np.abs(Lw @ u)})                  # |s_i| <= b_i (non-smooth at 0, adequate for SLSQP at active bounds)
    best = None
    starts = ([sec_u] if sec_u is not None else []) + [-L * g / max(g @ g, 1e-300)] + [rng.standard_normal(k) * (1.0 + math.sqrt(2 * L)) for _ in range(n_start)]       # the secular solution is a warm start of the solver
    for u0 in starts:
        r = optimize.minimize(lambda u: 0.5 * float(u @ u), u0, jac=lambda u: u, constraints=cons, bounds=bnds, method="SLSQP", options={"maxiter": 400, "ftol": 1e-14})
        if r.success and abs(-pnl(r.x) - L) < 1e-7 * max(1.0, L):
            if bounds is not None and np.any(np.abs(Lw @ r.x) > np.asarray(bounds) * (1 + 1e-6)):
                continue
            if best is None or r.fun < best.fun:
                best = r
    if best is None and not out.get("secular"):
        raise SystemicError("no shock within the stated limits produces that loss (or the solver did not converge): lower the loss target or relax the bounds")
    if best is None:                                                                                         # the solver failed but the secular equation has a solution: report it, and say the solver did not converge
        out["numeric"] = None
        out["solver_converged"] = False
    else:
        out["solver_converged"] = True
        out["numeric"] = {"mahalanobis": math.sqrt(2 * float(best.fun)), "shock": Lw @ best.x, "loss_achieved": -pnl(best.x),
                          "bounds_active": bool(bounds is not None and np.any(np.abs(Lw @ best.x) > np.asarray(bounds) * (1 - 1e-6)))}
    cands_pick = ([("numeric", out["numeric"])] if out["numeric"] else []) + ([("secular", out["secular"])] if out.get("secular") else [])
    sel, pick = min(cands_pick, key=lambda c: c[1]["mahalanobis"])                                          # the better (smaller) of the two valid solutions: each satisfies the loss equation
    out["selected"] = sel
    out["shock"], out["mahalanobis"], out["loss_achieved"] = pick["shock"], pick["mahalanobis"], pick["loss_achieved"]
    out["plausibility_radius"] = float(stats.chi2.sf(out["mahalanobis"] ** 2, df=k))
    out["agreement"] = None if not (out.get("secular") and out["numeric"]) else abs(out["secular"]["mahalanobis"] - out["numeric"]["mahalanobis"])
    return out


def reverse_stress_linear_numeric(cov, exposures, loss: float, bounds=None, seed: int = 0) -> dict:
    """The same linear problem through the numerical solver (used to cross-check the closed form, and the only route with bounds)."""
    n = len(exposures)
    return reverse_stress_quadratic(cov, exposures, np.zeros((n, n)), loss, bounds, seed=seed)


# ---------------------------------------------------------------------------------------------------------------------------------------------- correlation under stress
def truncated_correlation_normal(rho: float, q: float) -> dict:
    """Bivariate normal with CONSTANT correlation ``rho``: the exact correlation of ``(X, Y)`` given ``X <= VaR_q(X)``. With ``c = z_q``, ``X`` truncated has variance ratio ``r^2 = 1 - c phi(c)/q - (phi(c)/q)^2``
    and the correlation is ``rho r / sqrt(rho^2 r^2 + 1 - rho^2)``, i.e. LOWER than ``rho`` for every ``0 < |rho| < 1`` (selection bias)."""
    if not -1 < rho < 1 or not 0 < q < 1:
        raise SystemicError("rho must be in (-1, 1) and q in (0, 1)")
    c = float(stats.norm.ppf(q))
    lam = float(stats.norm.pdf(c) / q)
    r2 = 1.0 - c * lam - lam * lam
    r = math.sqrt(r2)
    return {"unconditional": rho, "conditional": rho * r / math.sqrt(rho * rho * r2 + 1 - rho * rho), "variance_ratio_x": r2, "threshold_z": c}


def conditional_correlation(x, y, q: float = 0.05) -> dict:
    """Sample correlation overall and in the market tail ``X <= q-quantile`` (and the upper tail, for symmetry), beside the CONSTANT-correlation Gaussian null for the tail value. ``excess`` is observed minus
    that null: a positive excess is evidence beyond selection bias (it is NOT evidence of causation or of a regime change by itself). The standard error is the Fisher-z one for the tail sample."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.ndim != 1 or x.shape != y.shape or len(x) < 100 or not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise SystemicError("x and y must be equal-length finite series of at least 100 observations")
    if not 0 < q < 0.5:
        raise SystemicError("q must be in (0, 0.5)")
    if np.std(x) == 0 or np.std(y) == 0:
        raise SystemicError("a constant series has no correlation")
    rho = float(np.corrcoef(x, y)[0, 1])
    lo = x <= np.quantile(x, q)
    hi = x >= np.quantile(x, 1 - q)
    if lo.sum() < 10 or np.std(x[lo]) == 0 or np.std(y[lo]) == 0:
        raise SystemicError("too few or degenerate tail observations")
    rl = float(np.corrcoef(x[lo], y[lo])[0, 1])
    rh = float(np.corrcoef(x[hi], y[hi])[0, 1]) if hi.sum() >= 10 and np.std(x[hi]) > 0 and np.std(y[hi]) > 0 else None
    null = truncated_correlation_normal(max(min(rho, 0.9999), -0.9999), q)["conditional"]
    se = 1.0 / math.sqrt(max(int(lo.sum()) - 3, 1))
    zscore = (math.atanh(max(min(rl, 0.9999), -0.9999)) - math.atanh(max(min(null, 0.9999), -0.9999))) / se
    return {"q": q, "unconditional": rho, "lower_tail": rl, "upper_tail": rh, "n_tail": int(lo.sum()), "gaussian_constant_correlation_null": null, "excess_lower_tail": rl - null, "fisher_z_excess": zscore,
            "note": "the null assumes constant correlation and normality; a positive excess is a statistical association, not a cause"}


def forbes_rigobon_adjust(rho_conditional: float, variance_ratio: float) -> float:
    """Forbes and Rigobon's heteroskedasticity adjustment: ``rho = rho_c / sqrt(1 + delta (1 - rho_c^2))`` with ``delta = var_high/var_low - 1`` of the conditioning series (the crisis window over the calm one).
    It assumes no omitted variables or endogeneity beyond the one-factor structure of the paper; here it is applied as a formula."""
    if not -1 < rho_conditional < 1 or not variance_ratio > 0:
        raise SystemicError("rho_conditional must be in (-1, 1) and the variance ratio positive")
    return float(rho_conditional / math.sqrt(1.0 + (variance_ratio - 1.0) * (1.0 - rho_conditional ** 2)))


def copula_joint_tail(rho: float, nu: float, qs=(0.05, 0.01, 0.001)) -> dict:
    """``P(U <= q, V <= q)`` under the Gaussian copula and the Student t copula (degrees of freedom ``nu``) with the same correlation ``rho``, their ratio, and the t copula's lower tail dependence
    coefficient (the Gaussian's is 0). Independence gives ``q^2``. Computed by one-dimensional quadrature of the conditional distribution."""
    if not -1 < rho < 1 or not nu > 2 or nu > 1000:
        raise SystemicError("rho must be in (-1, 1) and nu in (2, 1000]")
    rows = []
    for q in qs:
        if not 0 < q < 0.5:
            raise SystemicError("each q must be in (0, 0.5)")
        zg, zt = float(stats.norm.ppf(q)), float(stats.t.ppf(q, nu))
        # P(U <= q, V <= q) = integral over x below the quantile of f(x) P(V <= quantile | X = x): one-dimensional and accurate in the far tail (scipy's multivariate CDF routines lose absolute accuracy there)
        s1 = math.sqrt(1 - rho * rho)
        pg = integrate.quad(lambda x: stats.norm.pdf(x) * stats.norm.cdf((zg - rho * x) / s1), -np.inf, zg, epsabs=0, epsrel=1e-10, limit=400)[0]
        pt = integrate.quad(lambda x: stats.t.pdf(x, nu) * stats.t.cdf((zt - rho * x) / math.sqrt((nu + x * x) * (1 - rho * rho) / (nu + 1)), nu + 1), -np.inf, zt, epsabs=0, epsrel=1e-10, limit=400)[0]
        rows.append({"q": q, "gaussian": pg, "student": pt, "ratio": pt / pg if pg > 0 else float("inf"), "independent": q * q, "gaussian_conditional": pg / q, "student_conditional": pt / q})
    lam = float(2 * stats.t.cdf(-math.sqrt((nu + 1) * (1 - rho) / (1 + rho)), nu + 1))
    return {"rho": rho, "nu": nu, "rows": rows, "student_lower_tail_dependence": lam, "gaussian_lower_tail_dependence": 0.0}


def regime_mixture_correlation(weights, covariances, means=None) -> dict:
    """Correlation implied by a mixture of regimes (law of total covariance; reuses ``src.portfolio.cov_advanced.regime_mixture_covariance``) beside each regime's own correlation and their
    weighted average. A mixture is more correlated than the average when the high-volatility regime carries the covariance."""
    from ..portfolio.cov_advanced import regime_mixture_covariance

    covs = [_sigma(c) for c in covariances]
    w = np.asarray(weights, dtype=float)
    if len(w) != len(covs) or len(covs) < 2 or np.any(w < 0) or abs(w.sum() - 1) > 1e-8:
        raise SystemicError("weights must be non-negative, sum to one and match at least two regime covariances")
    if len({c.shape for c in covs}) != 1:
        raise SystemicError("all regime covariances must have the same size")
    est = regime_mixture_covariance(covs, w, means)
    corr = lambda c: c / np.sqrt(np.outer(np.diag(c), np.diag(c)))
    for c in covs + [est.cov]:
        if np.any(np.diag(c) <= 0):
            raise SystemicError("every regime needs positive variances")
    return {"mixture_cov": est.cov, "mixture_corr": corr(est.cov), "regime_corr": [corr(c) for c in covs], "average_corr": sum(wi * corr(c) for wi, c in zip(w, covs)), "weights": w}
