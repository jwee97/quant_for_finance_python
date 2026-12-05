"""Multivariate extremes, tail dependence and conditional extremes (MASTER_SPEC 17.8): the Gumbel-Hougaard (bivariate logistic) and Student t copulas as test models with known tail dependence, rank-based estimators of
the tail-dependence coefficient, the Coles-Heffernan-Tawn measures chi and chi-bar, the Capera-Fougeres-Genest estimator of the Pickands dependence function, and the Heffernan-Tawn conditional extremes model.

Definitions
-----------
* Gumbel-Hougaard copula C(u,v) = exp(-((-ln u)^theta + (-ln v)^theta)^(1/theta)), theta >= 1: upper tail dependence lambda_U = 2 - 2^(1/theta), Kendall's tau = 1 - 1/theta, Pickands function
  A(t) = ((1-t)^theta + t^theta)^(1/theta), lambda_U = 2 (1 - A(1/2)), chi-bar = 1 (asymptotic dependence). Sampled by the Marshall-Olkin construction with a positive stable variable (Chambers-Mallows-Stuck / Kanter).
* Student t copula (correlation rho, nu d.f.): lambda = 2 t_{nu+1}(-sqrt((nu+1)(1-rho)/(1+rho))) (already in ``probability/dynamic_copula.py``, reused as the reference); the Gaussian copula has lambda = 0 and
  chi-bar = rho (asymptotic independence).
* Empirical tail dependence from ranks: lambda_hat(k) = (1/k) #{i: rank(U_i) > n-k and rank(V_i) > n-k}, a consistent estimator as k -> infinity, k/n -> 0 (and biased for finite k: it should be read against k).
  chi(u) = 2 - log C(u,u)/log u -> lambda_U; chi-bar(u) = 2 log(1-u)/log P(U>u, V>u) - 1 -> eta-type measure of the *rate*: chi-bar = 1 under asymptotic dependence and < 1 (equal to rho for the Gaussian copula) under
  asymptotic independence (Coles, Heffernan and Tawn 1999; the coefficient of tail dependence of Ledford and Tawn 1996 is related by chi-bar = 2 eta - 1).
* Pickands function A(t), t in [0,1]: for extreme-value copulas, with exponential margins E_i = -log U_i, F_i = -log V_i the variable xi_i(t) = min(E_i/(1-t), F_i/t) is exponential with rate A(t), so
  A_hat(t) = 1/mean(xi) (the ``pickands`` form) or exp(-gamma - mean(log xi)) (the Capera-Fougeres-Genest form, gamma Euler's constant); uniform margins are replaced by rank pseudo-observations. The estimator
  presumes an extreme-value copula; applied to other copulas it estimates a different object.
* Conditional extremes (Heffernan and Tawn 2004; Keef, Papastathopoulos and Tawn 2013): in Laplace margins and for X above a high threshold u, Y = a X + X^b Z with Z independent of X; (a, b, mu, sigma) are estimated by
  maximising the Gaussian working likelihood of Z ~ N(mu, sigma^2) (the standard Heffernan-Tawn working assumption), and the residuals Z are kept for simulation. a = 1, b = 0 corresponds to asymptotic dependence;
  for a Gaussian copula with correlation rho the limiting values are a = rho^2, b = 1/2 (quoted as standard; checked numerically in the tests, not read in the papers).
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.stats import rankdata

EULER_GAMMA = 0.5772156649015329


# ------------------------------------------------------------------------------------------------------------------------------------------ test models
def _positive_stable(alpha: float, n: int, rng) -> np.ndarray:
    th = rng.uniform(0, np.pi, n)
    w = rng.exponential(1.0, n)
    return np.sin(alpha * th) / np.sin(th) ** (1 / alpha) * (np.sin((1 - alpha) * th) / w) ** ((1 - alpha) / alpha)


def gumbel_copula_sample(theta: float, n: int, seed: int = 0, dim: int = 2) -> np.ndarray:
    """Marshall-Olkin sampling of the Gumbel-Hougaard copula: U_i = exp(-(E_i / V)^(1/theta)), V a positive stable variable with Laplace transform exp(-s^(1/theta)). Shape (n, dim)."""
    if theta < 1 or n < 1 or n > 2_000_000 or not 2 <= dim <= 6:
        raise ValueError("theta >= 1, 1 <= n <= 2e6, 2 <= dim <= 6")
    rng = np.random.default_rng(seed)
    if theta == 1.0:
        return rng.uniform(size=(n, dim))
    V = _positive_stable(1.0 / theta, n, rng)
    E = rng.exponential(1.0, (n, dim))
    return np.exp(-((E / V[:, None]) ** (1.0 / theta)))


def t_copula_sample(rho: float, nu: float, n: int, seed: int = 0) -> np.ndarray:
    """Bivariate Student t copula sample (uniform margins)."""
    from scipy.stats import t as t_dist
    if not -1 < rho < 1 or nu <= 0 or n < 1:
        raise ValueError("rho in (-1,1), nu > 0")
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n, 2))
    z[:, 1] = rho * z[:, 0] + np.sqrt(1 - rho ** 2) * z[:, 1]
    g = rng.chisquare(nu, n) / nu
    return t_dist.cdf(z / np.sqrt(g)[:, None], nu)


def gaussian_copula_sample(rho: float, n: int, seed: int = 0) -> np.ndarray:
    from scipy.stats import norm
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n, 2))
    z[:, 1] = rho * z[:, 0] + np.sqrt(1 - rho ** 2) * z[:, 1]
    return norm.cdf(z)


def gumbel_tail_dependence(theta: float) -> float:
    return float(2 - 2 ** (1 / theta))


def pickands_gumbel(t, theta: float):
    t = np.asarray(t, float)
    return ((1 - t) ** theta + t ** theta) ** (1 / theta)


def to_uniform(x) -> np.ndarray:
    """Rank pseudo-observations rank/(n+1) of each column."""
    x = np.asarray(x, float)
    x = x[:, None] if x.ndim == 1 else x
    return np.column_stack([rankdata(x[:, j]) / (len(x) + 1) for j in range(x.shape[1])])


# ------------------------------------------------------------------------------------------------------------------------------------------ tail dependence
def tail_dependence_empirical(u, v, k: int, upper: bool = True) -> float:
    """Rank-based estimator (1/k) sum 1{rank U > n-k, rank V > n-k} of lambda_U (or the mirror image for lambda_L)."""
    u, v = np.asarray(u, float), np.asarray(v, float)
    n = len(u)
    if len(v) != n or not 1 <= k < n:
        raise ValueError("u and v need equal length and 1 <= k < n")
    ru, rv = rankdata(u if upper else -u), rankdata(v if upper else -v)
    return float(np.mean((ru > n - k) & (rv > n - k)) * n / k)


def tail_dependence_curve(u, v, ks, upper: bool = True) -> np.ndarray:
    return np.array([tail_dependence_empirical(u, v, int(k), upper) for k in ks])


def chi_chibar(u, v, q: float = 0.95, upper: bool = True) -> dict:
    """chi(q) = 2 - log C(q,q)/log q and chi-bar(q) = 2 log(1-q)/log P(U>q, V>q) - 1 from the empirical copula at the level q (upper) or its mirror (lower)."""
    U, V = to_uniform(np.column_stack([u, v])).T
    if not upper:
        U, V = 1 - U, 1 - V
    if not 0.5 < q < 1:
        raise ValueError("q must lie in (0.5, 1)")
    c = np.mean((U <= q) & (V <= q))
    s = np.mean((U > q) & (V > q))
    if c <= 0 or s <= 0:
        raise ValueError("no joint exceedances at this level: lower q or supply more data")
    return {"chi": float(2 - np.log(c) / np.log(q)), "chibar": float(2 * np.log(1 - q) / np.log(s) - 1), "q": q, "joint_exceedances": int(round(s * len(U)))}


def _convex_minorant(t, a) -> np.ndarray:
    """Greatest convex minorant of the points (t, a) (t increasing): the lower convex hull by the monotone-chain scan, evaluated back on ``t`` by linear interpolation. It never exceeds ``a`` and is convex."""
    t, a = np.asarray(t, float), np.asarray(a, float)
    order = np.argsort(t)
    hull = []
    for i in order:
        while len(hull) >= 2:
            (t1, a1), (t2, a2) = (t[hull[-2]], a[hull[-2]]), (t[hull[-1]], a[hull[-1]])
            if (a2 - a1) * (t[i] - t1) >= (a[i] - a1) * (t2 - t1):                   # the middle point lies on or above the chord: not on the lower hull
                hull.pop()
            else:
                break
        hull.append(i)
    return np.interp(t, t[hull], a[hull])


def pickands_function(u, v, t_grid=None, method: str = "cfg") -> dict:
    """Pickands dependence function estimated from rank pseudo-observations (see the module notes). ``method`` is 'cfg' (Capera-Fougeres-Genest) or 'pickands' (the exponential-rate form); the result is the estimate on the grid
    with the endpoint constraints A(0) = A(1) = 1 imposed and the convex minorant enforced so that max(t, 1-t) <= A <= 1."""
    U, V = to_uniform(np.column_stack([u, v])).T
    E, F = -np.log(U), -np.log(V)
    t = np.linspace(0.0, 1.0, 101) if t_grid is None else np.asarray(t_grid, float)
    A = np.ones_like(t)
    for j, tj in enumerate(t):
        if tj in (0.0, 1.0):
            continue
        xi = np.minimum(E / (1 - tj), F / tj)
        A[j] = 1.0 / xi.mean() if method == "pickands" else np.exp(-EULER_GAMMA - np.mean(np.log(xi)))
    if method not in ("cfg", "pickands"):
        raise ValueError("method must be 'cfg' or 'pickands'")
    A = np.clip(A, np.maximum(t, 1 - t), 1.0)
    A = np.clip(_convex_minorant(t, A), np.maximum(t, 1 - t), 1.0)
    return {"t": t, "A": A, "lambda_upper": float(2 * (1 - np.interp(0.5, t, A))), "extremal_coefficient": float(2 * np.interp(0.5, t, A)), "method": method}


# ------------------------------------------------------------------------------------------------------------------------------------------ conditional extremes
def to_laplace(x) -> np.ndarray:
    """Empirical transformation to Laplace margins: u = rank/(n+1), then -log(2(1-u)) for u > 1/2 and log(2u) otherwise."""
    u = to_uniform(x)[:, 0]
    return np.where(u > 0.5, -np.log(2 * (1 - u)), np.log(2 * u))


def fit_conditional_extremes(x, y, threshold_quantile: float = 0.9, margins: str = "laplace") -> dict:
    """Heffernan-Tawn conditional extremes for Y | X > u: transform to Laplace margins (unless ``margins='given'``), keep the observations with X above its ``threshold_quantile`` and fit
    Y = a X + X^b Z, Z ~ N(mu, sigma^2) (working likelihood). Returns a, b, mu, sigma, the standardised residuals Z, the threshold and the number of exceedances."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) != len(y) or len(x) < 200 or not 0.5 <= threshold_quantile < 0.995:
        raise ValueError("x and y need equal length (at least 200) and a threshold quantile in [0.5, 0.995)")
    X, Y = (to_laplace(x), to_laplace(y)) if margins == "laplace" else (x, y)
    u = float(np.quantile(X, threshold_quantile))
    sel = X > u
    if sel.sum() < 40:
        raise ValueError("fewer than 40 exceedances of the threshold")
    Xe, Ye = X[sel], Y[sel]

    def nll(par):
        a, b = par
        z = (Ye - a * Xe) / Xe ** b
        mu, sd = z.mean(), max(z.std(), 1e-8)
        return float(np.sum(np.log(sd * Xe ** b)) + 0.5 * np.sum(((z - mu) / sd) ** 2))

    best = None
    for a0, b0 in ((0.5, 0.3), (0.9, 0.1), (0.1, 0.5), (0.0, 0.0)):
        res = minimize(nll, [a0, b0], bounds=[(-1.0, 1.0), (-1.0, 0.999)], method="L-BFGS-B")
        if best is None or res.fun < best.fun:
            best = res
    a, b = best.x
    z = (Ye - a * Xe) / Xe ** b
    return {"a": float(a), "b": float(b), "mu": float(z.mean()), "sigma": float(z.std()), "residuals": z, "threshold": u, "n_exceedances": int(sel.sum()), "nll": float(best.fun), "X": X, "Y": Y}


def simulate_conditional_extremes(fit: dict, x0: float, n: int = 2000, seed: int = 0) -> np.ndarray:
    """Draws of Y given X = x0 (Laplace scale, x0 above the threshold): a x0 + x0^b Z with Z resampled from the fitted residuals."""
    rng = np.random.default_rng(seed)
    return fit["a"] * x0 + x0 ** fit["b"] * rng.choice(fit["residuals"], n)


def simulate_ht_model(a: float, b: float, mu: float, sigma: float, n: int, threshold: float = 2.0, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Exact draws from the Heffernan-Tawn model in Laplace margins above ``threshold``: X = threshold + Exp(1), Y = a X + X^b Z, Z ~ N(mu, sigma^2). Returns (x, y) (only the exceedance region)."""
    rng = np.random.default_rng(seed)
    x = threshold + rng.exponential(1.0, n)
    return x, a * x + x ** b * (mu + sigma * rng.standard_normal(n))
