"""Systemic-risk measures: CoVaR / DeltaCoVaR, Marginal Expected Shortfall (MES), long-run MES and SRISK (MASTER_SPEC S12.0.12, S12.0.13, S12.0.14).

Conventions. Everything is in RETURN space (a loss is a negative return); ``q`` is the lower-tail probability (0.05 = the 5% worst). ``x`` is an institution's (or any conditioning series') return and ``y`` the
system's (or the affected series') return. Reported ``*_loss`` fields are the positive loss amounts (minus the return quantile).

CoVaR (Adrian and Brunnermeier 2016): ``P(Y <= CoVaR_q | X = VaR_q(X)) = q``; DeltaCoVaR = CoVaR_q(X at its q-quantile) - CoVaR_q(X at its median). It is an ASSOCIATION between tail returns, not
a causal effect of the institution on the system; the lagged-state version conditions on the state variables you supply, held at their sample mean.

Two estimators of CoVaR from data are implemented:

* ``covar_quantreg``: the linear quantile regression ``Q_q(Y | X) = a + b X`` (a linear programme solved with HiGHS; the check-loss optimum is verified through its sub-gradient conditions in the tests);
  ``CoVaR = a + b VaR_q(X)`` and ``DeltaCoVaR = b (VaR_q(X) - median(X))``.
* ``covar_empirical``: the empirical q-quantile of Y among the observations whose X lies in a band around the conditioning level (``condition='band'``: |rank(X) - q| <= half_width, the "X = VaR" event) or
  among those with X <= VaR_q(X) (``condition='exceed'``, the "X in distress" event, whose conditional probability differs from the "X = VaR" one).

Closed forms used as benchmarks (bivariate normal and bivariate Student t with a common degrees of freedom): ``covar_normal``, ``covar_student``, ``covar_exceed_normal``, ``mes_normal``, ``mes_student``.

Marginal Expected Shortfall (Acharya, Pedersen, Philippon, Richardson 2017): ``MES_q(i) = -E[R_i | R_m <= VaR_q(R_m)]``.

SRISK (Brownlees and Engle 2017): ``SRISK_i = k D_i - (1 - k) W_i (1 - LRMES_i)`` (negative = a capital surplus; the aggregate sums the positive parts), with ``D`` book debt, ``W`` market capitalisation,
``k`` the prudential capital ratio and ``LRMES`` the expected multi-period equity loss given a market decline beyond ``C``. ``lrmes_*`` follow the paper's equations (3) (simulation) and (4) (static normal
approximation, which the paper says has a negative approximation error, exact minus approximation, so it OVERstates; it is for short horizons). The balance-sheet inputs are USER-SUPPLIED; ``k`` and the decline ``C`` are regulatory conventions
(ASSUMED, not estimated). The iid-return LRMES here is NOT the paper's GARCH-DCC model.

Implemented from the formulas of the papers, not replicated (no published number is reproduced); see RESEARCH_REGISTRY.md.
"""

from __future__ import annotations
from src.utils.numeric import checked_counts

import math

import numpy as np
from scipy import optimize, sparse, stats


class SystemicError(ValueError):
    """An input the systemic-risk code cannot work with (the API turns it into a 4xx reply)."""


def _clean(v, name: str, min_len: int = 30) -> np.ndarray:
    a = np.asarray(v, dtype=float)
    if a.ndim != 1 or len(a) < min_len:
        raise SystemicError(f"{name} must be a one-dimensional series of at least {min_len} observations")
    if not np.all(np.isfinite(a)):
        raise SystemicError(f"{name} contains a missing or infinite value; remove or fill it first")
    return a


def _pair(x, y, min_len: int = 30):
    x, y = _clean(x, "x", min_len), _clean(y, "y", min_len)
    if len(x) != len(y):
        raise SystemicError("x and y must have the same length")
    return x, y


def _q(q) -> float:
    if isinstance(q, bool) or not isinstance(q, (int, float)) or not 0.0 < q < 0.5:
        raise SystemicError("q must be a number in (0, 0.5): the lower-tail probability")
    return float(q)


# ---------------------------------------------------------------------------------------------------------------------------------------------- quantile regression
def quantile_regression(y, X, tau: float) -> np.ndarray:
    """Coefficients of the linear tau-quantile regression of ``y`` on the columns of ``X`` (an intercept is NOT added here): the minimiser of the check loss
    ``sum rho_tau(y - X b)``, ``rho_tau(u) = u (tau - 1{u<0})``, solved exactly as a linear programme ``min tau 1'u+ + (1-tau) 1'u-  s.t.  X b + u+ - u- = y``."""
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    n, p = X.shape
    c = np.concatenate([np.zeros(p), tau * np.ones(n), (1.0 - tau) * np.ones(n)])
    eye = sparse.identity(n, format="csr")
    a_eq = sparse.hstack([sparse.csr_matrix(X), eye, -eye], format="csr")
    bounds = [(None, None)] * p + [(0, None)] * (2 * n)
    res = optimize.linprog(c, A_eq=a_eq, b_eq=y, bounds=bounds, method="highs")
    if not res.success:
        raise SystemicError(f"the quantile regression did not solve: {res.message}")
    return res.x[:p]


def check_loss(y, X, b, tau: float) -> float:
    u = np.asarray(y, dtype=float) - np.asarray(X, dtype=float) @ np.asarray(b, dtype=float)
    return float(np.sum(u * (tau - (u < 0))))


# ---------------------------------------------------------------------------------------------------------------------------------------------- CoVaR estimators
def covar_quantreg(x, y, q: float = 0.05, states=None) -> dict:
    """CoVaR and DeltaCoVaR by linear quantile regression (see the module docstring). ``states`` (n x k, optional, ALREADY lagged by the caller) enter the regression and are held at their sample means."""
    x, y = _pair(x, y)
    q = _q(q)
    cols = [np.ones_like(x), x]
    smean = np.zeros(0)
    if states is not None:
        s = np.asarray(states, dtype=float)
        s = s.reshape(len(x), -1) if s.ndim == 1 else s
        if s.shape[0] != len(x) or not np.all(np.isfinite(s)):
            raise SystemicError("states must have one finite row per observation")
        cols += [s[:, j] for j in range(s.shape[1])]
        smean = s.mean(axis=0)
    X = np.column_stack(cols)
    beta = quantile_regression(y, X, q)
    var_x, med_x = float(np.quantile(x, q)), float(np.median(x))
    extra = float(beta[2:] @ smean) if len(smean) else 0.0
    tail = float(beta[0] + beta[1] * var_x + extra)
    mid = float(beta[0] + beta[1] * med_x + extra)
    return {"method": "quantile_regression", "q": q, "var_x": var_x, "median_x": med_x, "covar": tail, "covar_median_state": mid, "delta_covar": tail - mid, "covar_loss": -tail, "delta_covar_loss": -(tail - mid),
            "intercept": float(beta[0]), "slope": float(beta[1]), "state_coefficients": [float(v) for v in beta[2:]], "n": int(len(x)), "check_loss": check_loss(y, X, beta, q)}


def covar_empirical(x, y, q: float = 0.05, condition: str = "band", half_width: float | None = None) -> dict:
    """The empirical conditional version: the q-quantile of ``y`` among observations with X near its q-quantile (``band``: mid-rank probability in [q - w, q + w], default w = max(0.01, q/2)) or at/below
    it (``exceed``). The benchmark state is the band of the same width around the median of X."""
    x, y = _pair(x, y, 50)
    q = _q(q)
    if condition not in ("band", "exceed"):
        raise SystemicError("condition must be 'band' or 'exceed'")
    w = max(0.01, 0.5 * q) if half_width is None else half_width
    if isinstance(w, bool) or not isinstance(w, (int, float)) or not 0.0 < w < 0.5:
        raise SystemicError("half_width must be in (0, 0.5)")
    n = len(x)
    ranks = np.argsort(np.argsort(x, kind="mergesort"), kind="mergesort")      # ranks 0..n-1 (ties broken by position: deterministic)
    u = (ranks + 0.5) / n
    sel_tail = (u >= q - w) & (u <= q + w) if condition == "band" else x <= np.quantile(x, q)
    sel_mid = (u >= 0.5 - w) & (u <= 0.5 + w)
    if sel_tail.sum() < 5 or sel_mid.sum() < 5:
        raise SystemicError(f"too few observations in the conditioning event ({int(sel_tail.sum())} in the tail, {int(sel_mid.sum())} in the median band): use more data or a wider band")
    tail = float(np.quantile(y[sel_tail], q))
    mid = float(np.quantile(y[sel_mid], q))
    return {"method": f"empirical_{condition}", "q": q, "var_x": float(np.quantile(x, q)), "median_x": float(np.median(x)), "covar": tail, "covar_median_state": mid, "delta_covar": tail - mid, "covar_loss": -tail,
            "delta_covar_loss": -(tail - mid), "n_tail": int(sel_tail.sum()), "n_median_band": int(sel_mid.sum()), "half_width": float(w), "n": n}


def bootstrap_covar(x, y, q: float, method: str, n_boot: int, seed: int, block: int = 1, level: float = 0.95, **kw) -> dict:
    """Moving-block bootstrap (block 1 = i.i.d. pairs) percentile interval for CoVaR and DeltaCoVaR. The pairs are resampled jointly, so the dependence between them is kept."""
    x, y = _pair(x, y)
    n = len(x)
    if isinstance(n_boot, bool) or not isinstance(n_boot, int) or n_boot < 2:
        raise SystemicError("n_boot must be a whole number of at least 2 (a percentile interval and a standard error need at least two resamples; use 200 or more for a usable interval)")
    if block < 1 or block > n // 2:
        raise SystemicError("block must be between 1 and n/2")
    rng = np.random.default_rng(seed)
    fn = covar_quantreg if method == "quantreg" else covar_empirical
    cv, dc = [], []
    nb = int(math.ceil(n / block))
    for _ in range(n_boot):
        starts = rng.integers(0, n - block + 1, nb)
        idx = (starts[:, None] + np.arange(block)[None, :]).ravel()[:n]
        try:
            r = fn(x[idx], y[idx], q, **kw)
        except SystemicError:
            continue
        cv.append(r["covar"])
        dc.append(r["delta_covar"])
    if len(cv) < max(2, n_boot // 2):
        raise SystemicError("the bootstrap failed on most resamples")
    a = (1 - level) / 2
    return {"n_boot_ok": len(cv), "block": block, "level": level, "covar": [float(np.quantile(cv, a)), float(np.quantile(cv, 1 - a))], "delta_covar": [float(np.quantile(dc, a)), float(np.quantile(dc, 1 - a))],
            "covar_se": float(np.std(cv, ddof=1)), "delta_covar_se": float(np.std(dc, ddof=1))}


def rolling_covar(x, y, q: float = 0.05, window: int = 250, step: int = 5, method: str = "empirical") -> dict:
    """Point-in-time rolling CoVaR: the value at index ``t`` uses ONLY ``x[t-window+1 : t+1]`` and ``y[...]`` (tests rewrite the future and show every earlier value unchanged)."""
    x, y = _pair(x, y, 100)
    q = _q(q)
    if window < 100 or step < 1 or window > len(x):
        raise SystemicError("window must be between 100 and the series length, and step at least 1")
    idx, cv, dc = [], [], []
    for t in range(window - 1, len(x), step):
        sl = slice(t - window + 1, t + 1)
        r = covar_quantreg(x[sl], y[sl], q) if method == "quantreg" else covar_empirical(x[sl], y[sl], q)
        idx.append(t)
        cv.append(r["covar"])
        dc.append(r["delta_covar"])
    return {"index": idx, "covar": cv, "delta_covar": dc, "window": window, "step": step, "method": method}


# ---------------------------------------------------------------------------------------------------------------------------------------------- closed forms
def _check_world(sd_x, sd_y, rho):
    if not (sd_x > 0 and sd_y > 0) or not -1.0 < rho < 1.0:
        raise SystemicError("standard deviations must be positive and the correlation strictly between -1 and 1")


def covar_normal(mu_x: float, sd_x: float, mu_y: float, sd_y: float, rho: float, q: float) -> dict:
    """Bivariate normal: Y | X = x ~ N(mu_y + rho sd_y z, sd_y^2 (1 - rho^2)), z = (x - mu_x)/sd_x.
    CoVaR_q = mu_y + sd_y (rho z_q + sqrt(1 - rho^2) z_q), z_q = Phi^{-1}(q); at the median state mu_y + sd_y sqrt(1 - rho^2) z_q; DeltaCoVaR = rho sd_y z_q."""
    _check_world(sd_x, sd_y, rho)
    zq = float(stats.norm.ppf(q))
    s = math.sqrt(1 - rho * rho)
    tail, mid = mu_y + sd_y * (rho * zq + s * zq), mu_y + sd_y * s * zq
    return {"var_x": mu_x + sd_x * zq, "covar": tail, "covar_median_state": mid, "delta_covar": tail - mid}


def covar_student(mu_x: float, sd_x: float, mu_y: float, sd_y: float, rho: float, nu: float, q: float) -> dict:
    """Bivariate Student t (scale parameters ``sd_*``, common ``nu`` > 1): Y | X = x is t with nu + 1 degrees of freedom, location mu_y + rho sd_y z and scale
    sd_y sqrt((nu + z^2)(1 - rho^2)/(nu + 1)). VaR_q(X) = mu_x + sd_x t_{nu,q}."""
    _check_world(sd_x, sd_y, rho)
    if not nu > 1:
        raise SystemicError("nu must exceed 1")
    tq = float(stats.t.ppf(q, nu))
    out = {}
    for name, z in (("covar", tq), ("covar_median_state", 0.0)):
        scale = sd_y * math.sqrt((nu + z * z) * (1 - rho * rho) / (nu + 1))
        out[name] = mu_y + rho * sd_y * z + scale * float(stats.t.ppf(q, nu + 1))
    out["var_x"] = mu_x + sd_x * tq
    out["delta_covar"] = out["covar"] - out["covar_median_state"]
    return out


def covar_exceed_normal(mu_x: float, sd_x: float, mu_y: float, sd_y: float, rho: float, q: float) -> float:
    """Bivariate normal, the 'distress' event {X <= VaR_q(X)}: the c solving P(Y <= c, X <= VaR_q) = q * q (so P(Y <= c | X <= VaR_q) = q), by Brent's method on the bivariate normal CDF."""
    _check_world(sd_x, sd_y, rho)
    zq = float(stats.norm.ppf(q))
    mv = stats.multivariate_normal(mean=[0.0, 0.0], cov=[[1.0, rho], [rho, 1.0]])
    zc = optimize.brentq(lambda z: mv.cdf([zq, z]) - q * q, -12.0, 12.0, xtol=1e-13)
    return mu_y + sd_y * zc


def mes_normal(mu_y: float, sd_y: float, rho: float, q: float) -> float:
    """Bivariate normal: E[Y | X <= VaR_q(X)] = mu_y - rho sd_y phi(z_q)/q, so MES = -mu_y + rho sd_y phi(z_q)/q (X is the market, Y the institution)."""
    zq = float(stats.norm.ppf(q))
    return -mu_y + rho * sd_y * float(stats.norm.pdf(zq)) / q


def mes_student(mu_y: float, sd_y: float, rho: float, nu: float, q: float) -> float:
    """Bivariate Student t (scales, nu > 1): E[Y | X] = mu_y + rho sd_y z, and for a standard t, E[Z; Z <= c] = -f_nu(c)(nu + c^2)/(nu - 1); MES = -mu_y + rho sd_y f_nu(c)(nu + c^2)/((nu - 1) q), c = t_{nu,q}."""
    if not nu > 1:
        raise SystemicError("nu must exceed 1")
    c = float(stats.t.ppf(q, nu))
    return -mu_y + rho * sd_y * float(stats.t.pdf(c, nu)) * (nu + c * c) / ((nu - 1) * q)


# ---------------------------------------------------------------------------------------------------------------------------------------------- MES
@checked_counts(positive=('block',), whole=('block',))
def mes_empirical(market, firm, q: float = 0.05, n_boot: int = 0, seed: int = 0, block: int = 1) -> dict:
    """``MES = -mean(firm | market <= q-quantile of market)``, with the number of tail days; optional bootstrap standard error (pairs resampled jointly in blocks)."""
    m, f = _pair(market, firm, 50)
    q = _q(q)
    thr = float(np.quantile(m, q))
    sel = m <= thr
    if sel.sum() < 5:
        raise SystemicError("fewer than 5 market-tail observations: use more data or a larger q")
    out = {"q": q, "market_var": thr, "mes": float(-f[sel].mean()), "n_tail": int(sel.sum()), "n": len(m), "firm_mean_all": float(f.mean())}
    if isinstance(n_boot, bool) or not isinstance(n_boot, int) or n_boot < 0 or n_boot == 1:
        raise SystemicError("n_boot must be 0 (none) or a whole number of at least 2 (a standard error needs two resamples; use 200 or more)")
    if n_boot:
        rng = np.random.default_rng(seed)
        nb = int(math.ceil(len(m) / block))
        draws = []
        for _ in range(n_boot):
            starts = rng.integers(0, len(m) - block + 1, nb)
            idx = (starts[:, None] + np.arange(block)[None, :]).ravel()[:len(m)]
            mm, ff = m[idx], f[idx]
            s = mm <= np.quantile(mm, q)
            draws.append(-ff[s].mean())
        out["bootstrap_se"] = float(np.std(draws, ddof=1))
        out["bootstrap_interval"] = [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))]
    return out


# ---------------------------------------------------------------------------------------------------------------------------------------------- LRMES and SRISK
def _lr_check(sd_m, sd_i, rho, h, decline):
    if not (sd_m > 0 and sd_i > 0 and -1 < rho < 1 and 1 <= h <= 5000 and 0 < decline < 1):
        raise SystemicError("sd_m, sd_i > 0, |rho| < 1, 1 <= h <= 5000 and 0 < decline < 1 are required")


def lrmes_static_normal(sd_m: float, sd_i: float, rho: float, h: int, decline: float = 0.40) -> float:
    """The paper's equation (4): ``LRMES = -sqrt(h) beta E[r_m | r_m < c]`` with ``beta = rho sd_i / sd_m``, ``E[r_m | r_m < c] = -sd_m phi(c/sd_m)/Phi(c/sd_m)`` and ``c = log(1 - decline)/sqrt(h)``
    (daily log returns, zero mean). Brownlees and Engle note it has a negative approximation error (exact minus approximation: it OVERstates, conservatively for SRISK) and should be used for short horizons only. Computed in log space (phi and Phi underflow beyond ~38 sd)."""
    _lr_check(sd_m, sd_i, rho, h, decline)
    c = math.log(1.0 - decline) / math.sqrt(h)
    beta = rho * sd_i / sd_m
    e_rm = -sd_m * float(math.exp(stats.norm.logpdf(c / sd_m) - stats.norm.logcdf(c / sd_m)))          # the inverse Mills ratio in log space: phi and Phi each underflow beyond ~38 sd
    return float(-math.sqrt(h) * beta * e_rm)


def lrmes_exact_normal(sd_m: float, sd_i: float, rho: float, h: int, decline: float = 0.40, mu_m: float = 0.0, mu_i: float = 0.0) -> float:
    """The exact LRMES (equation (3) in the limit) for iid bivariate normal DAILY log returns: ``-E[exp(R_i) - 1 | R_m <= log(1 - decline)]`` for the h-day sums (normal, mean h mu, variance h sd^2).
    With ``r_i | r_m = a + b r_m + e`` (``b = rho S_i/S_m``, ``var e = S_i^2 (1 - rho^2)``): ``E[exp(r_i) | r_m <= c] = exp(M_i - b M_m + s^2/2) exp(b M_m + b^2 S_m^2/2) Phi((c - M_m - b S_m^2)/S_m)/Phi((c - M_m)/S_m)``."""
    _lr_check(sd_m, sd_i, rho, h, decline)
    Mm, Mi, Sm, Si = h * mu_m, h * mu_i, math.sqrt(h) * sd_m, math.sqrt(h) * sd_i
    b = rho * Si / Sm
    s2 = Si * Si * (1 - rho * rho)
    c = math.log(1.0 - decline)
    log_e = Mi - b * Mm + 0.5 * s2 + b * Mm + 0.5 * b * b * Sm * Sm + stats.norm.logcdf((c - Mm - b * Sm * Sm) / Sm) - stats.norm.logcdf((c - Mm) / Sm)
    return float(1.0 - math.exp(log_e))


def lrmes_simulated(sd_m: float, sd_i: float, rho: float, h: int, decline: float = 0.40, n_sim: int = 400_000, seed: int = 0, nu: float | None = None, mu_m: float = 0.0, mu_i: float = 0.0) -> dict:
    """Equation (3) by Monte Carlo for iid daily log returns (normal, or Student t with ``nu`` degrees of freedom scaled to the same standard deviations, a common mixing variable per day): simulate the
    h-day cumulative log returns, convert to arithmetic returns and average the firm's over the paths whose market return is below ``-decline``. NOT a GARCH-DCC model."""
    _lr_check(sd_m, sd_i, rho, h, decline)
    if not 1000 <= n_sim <= 4_000_000:
        raise SystemicError("n_sim must be between 1000 and 4e6")
    rng = np.random.default_rng(seed)
    chol = np.linalg.cholesky(np.array([[1.0, rho], [rho, 1.0]]))
    if nu is None:                                                                      # the h-day sum of iid normals is normal: draw it directly (exact)
        sums = (rng.standard_normal((n_sim, 2)) * math.sqrt(h)) @ chol.T
    else:
        if not nu > 2:
            raise SystemicError("nu must exceed 2 so that the standard deviation exists")
        if n_sim * h > 6_000_000:
            raise SystemicError("with Student t innovations n_sim x h must be at most 6e6 (the daily path is simulated)")
        z = rng.standard_normal((n_sim, h, 2)) @ chol.T
        w = rng.chisquare(nu, (n_sim, h, 1))
        sums = (z * np.sqrt((nu - 2.0) / w)).sum(axis=1)                               # unit variance t draws
    rm = np.exp(h * mu_m + sd_m * sums[:, 0]) - 1.0
    ri = np.exp(h * mu_i + sd_i * sums[:, 1]) - 1.0
    sel = rm < -decline
    k = int(sel.sum())
    if k < 30:
        raise SystemicError(f"only {k} simulated paths fell by {decline:.0%}: raise n_sim, the volatility or the horizon, or lower the decline")
    return {"lrmes": float(-ri[sel].mean()), "se": float(ri[sel].std(ddof=1) / math.sqrt(k)), "n_accepted": k, "n_sim": n_sim, "acceptance": k / n_sim, "seed": seed}


def srisk(equity: float, debt: float, lrmes: float, k: float = 0.08) -> dict:
    """``SRISK = k D - (1 - k) W (1 - LRMES)`` (Brownlees and Engle 2017, eq. (1)); also in the quasi-leverage form ``W [k LVG + (1 - k) LRMES - 1]`` with ``LVG = (D + W)/W``."""
    if not (equity > 0 and debt >= 0 and 0 <= lrmes <= 1 and 0 < k < 1):
        raise SystemicError("equity must be positive, debt non-negative, LRMES in [0, 1] and k in (0, 1)")
    s = k * debt - (1.0 - k) * equity * (1.0 - lrmes)
    lvg = (debt + equity) / equity
    return {"srisk": s, "srisk_leverage_form": equity * (k * lvg + (1.0 - k) * lrmes - 1.0), "quasi_leverage": lvg, "shortfall": max(s, 0.0), "in_shortfall": s > 0}


def srisk_table(firms: list[dict], k: float = 0.08) -> dict:
    """SRISK for several firms (each ``{name, equity, debt, lrmes}``), the aggregate of the POSITIVE parts and the shares (SRISK% = SRISK_i / SRISK for firms in shortfall, else 0)."""
    rows = []
    for f in firms:
        rows.append({"name": f["name"], "equity": f["equity"], "debt": f["debt"], "lrmes": f["lrmes"], **srisk(f["equity"], f["debt"], f["lrmes"], k)})
    total = sum(r["shortfall"] for r in rows)
    for r in rows:
        r["share"] = r["shortfall"] / total if total > 0 else 0.0
    return {"rows": rows, "aggregate_srisk": total, "k": k}
