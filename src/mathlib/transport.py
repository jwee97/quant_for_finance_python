"""Optimal transport (MASTER_SPEC 17.3): exact one-dimensional and discrete Wasserstein distances, Sinkhorn with entropic regularisation, Wasserstein barycentres, multi-marginal Sinkhorn, martingale optimal
transport bounds, OT-based scenario reduction and distribution-shift analysis.

Definitions and what is assumed
-------------------------------
* W_p(mu, nu)^p = min over couplings pi of the integral of |x-y|^p d pi. In one dimension the optimal coupling is the monotone (quantile) one: W_p^p = int_0^1 |F_mu^-1(t) - F_nu^-1(t)|^p dt, computed exactly for
  weighted atoms (``wasserstein_1d``). ``exact_ot`` solves the discrete problem as a linear program (HiGHS) and is the reference for everything entropic.
* ``sinkhorn``: the entropic problem  min <P,C> + eps KL(P | a x b)  solved in the log domain (stable for small eps); ``reg_cost`` is its optimal value (equal to the dual <f,a> + <g,b> at convergence), ``cost`` is
  the transport cost <P,C> of the entropic plan, which converges to the LP cost as eps -> 0 (Cuturi 2013; Peyre and Cuturi 2019). The plan is dense: it is *not* a sparse optimal plan.
* ``barycenter_1d``: for p = 2 the Wasserstein barycentre has the quantile function sum_k lambda_k F_k^-1 (Agueh and Carlier 2011, the one-dimensional case). ``sinkhorn_barycenter``: fixed-support entropic
  barycentre by iterative Bregman projections (Benamou et al. 2015); the entropic blur adds variance of order eps, so it is an approximation of the exact barycentre that improves as eps -> 0.
* ``multimarginal_sinkhorn``: entropic multi-marginal OT on a dense cost tensor (size capped): the log-domain generalisation of Sinkhorn's scaling to K marginals. In one dimension with cost sum_{i<j}(x_i-x_j)^2
  the comonotone coupling is optimal, so the optimum equals sum_{i<j} W_2^2(mu_i, mu_j), which the tests use as the exact value.
* ``martingale_ot_bounds``: the discrete martingale optimal transport linear programme (Beiglboeck, Henry-Labordere and Penkner 2013): over couplings pi of the two marginals with E[Y | X = x_i] = x_i, the
  smallest and largest value of E[c(X, Y)] are model-free bounds on the price of the payoff c(S_t1, S_t2) given the two marginals (e.g. read from option prices) and a zero interest rate. A martingale coupling
  exists iff the marginals are in convex order (Strassen 1965): infeasibility is reported with the reason. The discrete marginals are an approximation of the continuous ones; the bounds are exact only for the
  discrete problem.
* ``reduce_scenarios``: Lloyd/k-means quantisation to K atoms with the cell masses as weights. For a fixed support the nearest-centre assignment is the optimal coupling, so the squared W_2 distance between
  the original and the reduced measure equals the distortion (checked against the LP in the tests); the reduced measure preserves the mean exactly. It is a heuristic for the global optimum (local minima).
* ``distribution_shift``: sliced Wasserstein-2 (the average over random directions of the one-dimensional W_2^2) and per-feature W_1 between two samples, with a *block* permutation null: the pooled sample is cut
  into contiguous blocks that are reassigned at random, which keeps short-range dependence inside blocks. It tests 'same distribution' under stationarity; a significant result locates a change, it does not
  say whether it matters for a model.
"""

from __future__ import annotations
from src.utils.numeric import checked_counts

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, vstack
from scipy.special import logsumexp

MAX_ATOMS = 400


def _prob(w, n: int, name: str) -> np.ndarray:
    w = np.full(n, 1.0 / n) if w is None else np.asarray(w, float)
    if w.shape != (n,) or np.any(w < 0) or not np.all(np.isfinite(w)) or w.sum() <= 0:
        raise ValueError(f"{name} must be {n} non-negative finite weights with a positive sum")
    return w / w.sum()


# ------------------------------------------------------------------------------------------------------------------------------------------ one dimension
def wasserstein_1d(u, v, p: float = 1.0, u_weights=None, v_weights=None) -> float:
    """Exact W_p between two weighted one-dimensional empirical measures: the integral of |F_u^-1 - F_v^-1|^p over (0,1) (p >= 1)."""
    if p < 1:
        raise ValueError("p must be at least 1")
    u, v = np.asarray(u, float), np.asarray(v, float)
    if u.ndim != 1 or v.ndim != 1 or len(u) == 0 or len(v) == 0 or not (np.all(np.isfinite(u)) and np.all(np.isfinite(v))):
        raise ValueError("u and v must be non-empty finite one-dimensional samples")
    wu, wv = _prob(u_weights, len(u), "u_weights"), _prob(v_weights, len(v), "v_weights")
    iu, iv = np.argsort(u, kind="stable"), np.argsort(v, kind="stable")
    us, vs, cu, cv = u[iu], v[iv], np.cumsum(wu[iu]), np.cumsum(wv[iv])
    cu[-1] = cv[-1] = 1.0
    t = np.unique(np.concatenate([[0.0], cu, cv]))
    mids = 0.5 * (t[1:] + t[:-1])
    qu = us[np.minimum(np.searchsorted(cu, mids, side="right"), len(us) - 1)]
    qv = vs[np.minimum(np.searchsorted(cv, mids, side="right"), len(vs) - 1)]
    return float((np.sum(np.diff(t) * np.abs(qu - qv) ** p)) ** (1.0 / p))


def gaussian_w2(m1: float, s1: float, m2: float, s2: float) -> float:
    """Closed form W_2 between N(m1, s1^2) and N(m2, s2^2): sqrt((m1-m2)^2 + (s1-s2)^2)."""
    return float(np.hypot(m1 - m2, s1 - s2))


def barycenter_1d(samples: list, weights=None, n_quantiles: int = 512) -> dict:
    """The p = 2 Wasserstein barycentre of one-dimensional samples as its quantile function: the weighted mean of the input quantile functions (Agueh and Carlier 2011, one-dimensional case)."""
    k = len(samples)
    if k < 2:
        raise ValueError("at least two samples are needed")
    lam = _prob(weights, k, "weights")
    t = (np.arange(n_quantiles) + 0.5) / n_quantiles
    q = np.stack([np.quantile(np.asarray(s, float), t, method="linear") for s in samples])
    bary = lam @ q
    return {"probabilities": t, "quantiles": bary, "mean": float(bary.mean()), "sd": float(bary.std()), "weights": lam}


# ------------------------------------------------------------------------------------------------------------------------------------------ discrete OT
def exact_ot(a, b, C) -> dict:
    """The discrete Kantorovich problem by linear programming: min <P,C> over P >= 0 with row sums a and column sums b. Returns the cost, the plan and the status."""
    C = np.asarray(C, float)
    n, m = C.shape
    if n > MAX_ATOMS or m > MAX_ATOMS or n * m > 40000:
        raise ValueError("at most 200 x 200 atoms for the exact solver")
    a, b = _prob(a, n, "a"), _prob(b, m, "b")
    rows = coo_matrix((np.ones(n * m), (np.repeat(np.arange(n), m), np.arange(n * m))), shape=(n, n * m))
    cols = coo_matrix((np.ones(n * m), (np.tile(np.arange(m), n), np.arange(n * m))), shape=(m, n * m))
    res = linprog(C.ravel(), A_eq=vstack([rows, cols]).tocsr(), b_eq=np.concatenate([a, b]), bounds=(0, None), method="highs")
    if res.status != 0:
        raise ValueError(f"the linear programme did not solve: {res.message}")
    return {"cost": float(res.fun), "plan": res.x.reshape(n, m), "status": "optimal"}


@checked_counts(positive=('max_iter',), whole=('max_iter',))
def sinkhorn(a, b, C, eps: float, tol: float = 1e-11, max_iter: int = 20000) -> dict:
    """Log-domain Sinkhorn for min_P <P,C> + eps KL(P | a x b) with marginals a, b (Cuturi 2013). ``marginal_error`` is the L1 error of the column marginal after the last row update."""
    C = np.asarray(C, float)
    n, m = C.shape
    if eps <= 0:
        raise ValueError("eps must be positive")
    if n > 1000 or m > 1000:
        raise ValueError("at most 1000 atoms per side")
    a, b = _prob(a, n, "a"), _prob(b, m, "b")
    with np.errstate(divide="ignore"):
        la, lb = np.log(a), np.log(b)
    f, g = np.zeros(n), np.zeros(m)
    err, it = np.inf, 0
    for it in range(1, max_iter + 1):
        g = -eps * logsumexp((f[:, None] - C) / eps + la[:, None], axis=0)
        f = -eps * logsumexp((g[None, :] - C) / eps + lb[None, :], axis=1)
        if it % 5 == 0 or it == 1:
            logP = (f[:, None] + g[None, :] - C) / eps + la[:, None] + lb[None, :]
            err = float(np.abs(np.exp(logsumexp(logP, axis=0)) - b).sum())
            if err < tol:
                break
    P = np.exp((f[:, None] + g[None, :] - C) / eps + la[:, None] + lb[None, :])
    kl = float(np.sum(P * (f[:, None] + g[None, :] - C)) / eps)                        # KL(P | a x b) = sum P log(P/(a b)) and log(P/(a b)) = (f + g - C)/eps
    cost = float((P * C).sum())
    return {"plan": P, "cost": cost, "reg_cost": cost + eps * kl, "dual": float(a @ f + b @ g), "kl": kl, "iterations": it, "marginal_error": err, "row_error": float(np.abs(P.sum(1) - a).sum()),
            "f": f, "g": g, "converged": err < max(tol, 1e-9)}


def sinkhorn_barycenter(hists, C, eps: float, weights=None, n_iter: int = 2000, tol: float = 1e-10) -> dict:
    """Fixed-support entropic Wasserstein barycentre by iterative Bregman projections (Benamou et al. 2015), in the log domain: u_k = a_k/(K v_k), p = prod (K^T u_k)^lambda_k, v_k = p/(K^T u_k)."""
    H = np.asarray(hists, float)
    if H.ndim != 2 or H.shape[0] < 2:
        raise ValueError("hists must be a (K >= 2, n) array")
    K, n = H.shape
    C = np.asarray(C, float)
    if C.shape != (n, n) or eps <= 0 or n > 1000:
        raise ValueError("C must be n x n for n <= 1000 and eps positive")
    H = H / H.sum(1, keepdims=True)
    lam = _prob(weights, K, "weights")
    with np.errstate(divide="ignore"):
        la = np.log(H)
    lv = np.zeros((K, n))
    lK = -C / eps
    logp = np.zeros(n)
    prev = None
    for it in range(1, n_iter + 1):
        lu = la - logsumexp(lK[None, :, :] + lv[:, None, :], axis=2)
        ltu = logsumexp(lK.T[None, :, :] + lu[:, None, :], axis=2)                       # log (K^T u_k)
        logp = lam @ ltu
        lv = logp[None, :] - ltu
        p = np.exp(logp)
        if prev is not None and np.abs(p - prev).sum() < tol:
            break
        prev = p
    p = np.exp(logp)
    return {"barycenter": p / p.sum(), "iterations": it, "mass": float(p.sum())}


# ------------------------------------------------------------------------------------------------------------------------------------------ multi-marginal
@checked_counts(positive=('max_iter',), whole=('max_iter',))
def multimarginal_sinkhorn(marginals, cost, eps: float, tol: float = 1e-10, max_iter: int = 5000) -> dict:
    """Entropic multi-marginal OT on a dense cost tensor (one axis per marginal), log domain: P = exp((sum_k f_k - C)/eps) with each f_k corrected until the k-th marginal of P equals marginal k."""
    cost = np.asarray(cost, float)
    if cost.ndim != len(marginals) or cost.ndim < 2:
        raise ValueError(f"the cost tensor needs one axis per marginal (at least two): {len(marginals)} marginals for a tensor with {cost.ndim} axes")
    ms = [_prob(m, cost.shape[i], f"marginal {i}") for i, m in enumerate(marginals)]
    if cost.size > 200_000 or eps <= 0:
        raise ValueError("at most 200000 cells and eps positive")
    fs = [np.zeros(s) for s in cost.shape]
    with np.errstate(divide="ignore"):
        lms = [np.log(m) for m in ms]

    def logP():
        L = -cost / eps
        for k, f in enumerate(fs):
            shape = [1] * cost.ndim
            shape[k] = -1
            L = L + f.reshape(shape) / eps
        return L

    err = np.inf
    for it in range(1, max_iter + 1):
        for k in range(cost.ndim):
            L = logP()
            others = tuple(i for i in range(cost.ndim) if i != k)
            lm = logsumexp(L, axis=others)
            fs[k] = fs[k] + eps * (lms[k] - lm)
        if it % 5 == 0 or it == 1:
            L = logP()
            err = max(float(np.abs(np.exp(logsumexp(L, axis=tuple(i for i in range(cost.ndim) if i != k))) - ms[k]).sum()) for k in range(cost.ndim))
            if err < tol:
                break
    P = np.exp(logP())
    return {"plan": P, "cost": float((P * cost).sum()), "marginal_error": err, "iterations": it, "converged": bool(err < max(tol, 1e-8))}


def exact_multimarginal(marginals, cost) -> float:
    """The unregularised multi-marginal problem by linear programming (small tensors only): the reference for ``multimarginal_sinkhorn``."""
    cost = np.asarray(cost, float)
    if cost.ndim != len(marginals):
        raise ValueError(f"one marginal per cost-tensor axis is needed: {len(marginals)} marginals for a tensor with {cost.ndim} axes")
    ms = [_prob(m, cost.shape[i], f"marginal {i}") for i, m in enumerate(marginals)]
    if cost.size > 4000:
        raise ValueError("at most 4000 cells for the exact multi-marginal solver")
    idx = np.indices(cost.shape).reshape(cost.ndim, -1)
    blocks = []
    for k, m in enumerate(ms):
        blocks.append(coo_matrix((np.ones(cost.size), (idx[k], np.arange(cost.size))), shape=(len(m), cost.size)))
    res = linprog(cost.ravel(), A_eq=vstack(blocks).tocsr(), b_eq=np.concatenate(ms), bounds=(0, None), method="highs")
    if res.status != 0:
        raise ValueError(f"the linear programme did not solve: {res.message}")
    return float(res.fun)


# ------------------------------------------------------------------------------------------------------------------------------------------ martingale OT
def call_price(atoms, weights, strike: float) -> float:
    return float(np.sum(np.asarray(weights) * np.maximum(np.asarray(atoms) - strike, 0.0)))


def convex_order(x, mu, y, nu, tol: float = 1e-9) -> dict:
    """Whether mu <=_cx nu (Strassen 1965: a martingale coupling exists iff this holds): equal means and call prices of mu not above those of nu at every atom of either measure."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    mu, nu = _prob(mu, len(x), "mu"), _prob(nu, len(y), "nu")
    ks = np.unique(np.concatenate([x, y]))
    gap = max(call_price(x, mu, k) - call_price(y, nu, k) for k in ks)
    mean_gap = abs(float(mu @ x - nu @ y))
    return {"holds": bool(gap <= tol and mean_gap <= tol), "max_call_excess": float(gap), "mean_gap": mean_gap}


def martingale_ot_bounds(x, mu, y, nu, payoff, tol: float = 1e-9) -> dict:
    """Smallest and largest E[payoff(X, Y)] over martingale couplings of the discrete marginals mu (atoms x) and nu (atoms y): two linear programmes (see the module notes). ``payoff(x, y)`` is vectorised."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    n, m = len(x), len(y)
    if n > 120 or m > 240:
        raise ValueError("at most 120 atoms at the first date and 240 at the second")
    mu, nu = _prob(mu, n, "mu"), _prob(nu, m, "nu")
    co = convex_order(x, mu, y, nu, tol=1e-7)
    if not co["holds"]:
        raise ValueError(f"no martingale coupling exists: the first marginal is not below the second in convex order (largest call-price excess {co['max_call_excess']:.3g}, mean gap {co['mean_gap']:.3g}); "
                         "the marginals must come from arbitrage-free option prices")
    X, Y = np.meshgrid(x, y, indexing="ij")
    c = np.asarray(payoff(X, Y), float).ravel()
    N = n * m
    rows = coo_matrix((np.ones(N), (np.repeat(np.arange(n), m), np.arange(N))), shape=(n, N))
    cols = coo_matrix((np.ones(N), (np.tile(np.arange(m), n), np.arange(N))), shape=(m, N))
    mart = coo_matrix(((Y - X).ravel(), (np.repeat(np.arange(n), m), np.arange(N))), shape=(n, N))
    A = vstack([rows, cols, mart]).tocsr()
    b = np.concatenate([mu, nu, np.zeros(n)])
    out = {}
    for name, sign in (("lower", 1.0), ("upper", -1.0)):
        res = linprog(sign * c, A_eq=A, b_eq=b, bounds=(0, None), method="highs")
        if res.status != 0:
            raise ValueError(f"the {name}-bound programme did not solve ({res.message})")
        out[name] = float(sign * res.fun)
        out[name + "_plan"] = res.x.reshape(n, m)
    out["convex_order"] = co
    return out


@checked_counts(positive=('steps1','steps2'), whole=('steps1','steps2'))
def binomial_marginals(sigma: float, t1: float, t2: float, steps1: int, steps2: int | None = None, s0: float = 1.0) -> dict:
    """Marginals of the Cox-Ross-Rubinstein martingale tree (zero rate) at two dates on one lattice: S_n = s0 u^(2k-n), up probability (1-d)/(u-d), d = 1/u, u = exp(sigma sqrt(dt)); the first date is ``steps1`` steps
    in and the second ``steps2`` (the tree's own coupling is a martingale coupling, so the marginals are in convex order by construction). Returns atoms, weights and the tree coupling's weights."""
    from math import comb
    steps2 = steps2 or int(round(steps1 * t2 / t1))
    dt = t1 / steps1
    u = np.exp(sigma * np.sqrt(dt))
    p = (1 - 1 / u) / (u - 1 / u)

    def law(n):
        k = np.arange(n + 1)
        return s0 * u ** (2 * k - n), np.array([comb(n, int(j)) * p ** j * (1 - p) ** (n - j) for j in k])

    x, mu = law(steps1)
    y, nu = law(steps2)
    return {"x": x, "mu": mu, "y": y, "nu": nu, "u": u, "p": p, "steps1": steps1, "steps2": steps2, "dt": dt}


def tree_expectation(sigma: float, t1: float, steps1: int, steps2: int, payoff, s0: float = 1.0) -> float:
    """E[payoff(S_n1, S_n2)] under the CRR martingale tree itself (the discrete Black-Scholes analogue): the model value that the MOT bounds must bracket."""
    from math import comb
    mm = binomial_marginals(sigma, t1, t1 * steps2 / steps1, steps1, steps2, s0)
    u, p, m = mm["u"], mm["p"], steps2 - steps1
    total = 0.0
    for k, (xk, wk) in enumerate(zip(mm["x"], mm["mu"])):
        j = np.arange(m + 1)
        pj = np.array([comb(m, int(i)) * p ** i * (1 - p) ** (m - i) for i in j])
        yk = s0 * u ** (2 * (k + j) - steps2)
        total += wk * float(np.sum(pj * payoff(np.full(m + 1, xk), yk)))
    return float(total)


def forward_start_call_bs(sigma: float, tau: float, k: float, s0: float = 1.0) -> float:
    """Black-Scholes (zero rate) value of the forward-start call (S_T2 - k S_T1)^+ with tau = T2 - T1: s0 [N(d1) - k N(d2)], d1 = (-ln k + sigma^2 tau/2)/(sigma sqrt(tau)), d2 = d1 - sigma sqrt(tau)."""
    from scipy.stats import norm
    d1 = (-np.log(k) + 0.5 * sigma ** 2 * tau) / (sigma * np.sqrt(tau))
    return float(s0 * (norm.cdf(d1) - k * norm.cdf(d1 - sigma * np.sqrt(tau))))


# ------------------------------------------------------------------------------------------------------------------------------------------ scenarios
@checked_counts(positive=('max_iter',), whole=('max_iter',))
def reduce_scenarios(X, K: int, weights=None, n_init: int = 5, max_iter: int = 200, seed: int = 0) -> dict:
    """Quantise weighted scenarios X (n x d) to K atoms by Lloyd's algorithm (k-means++ seeding, best of ``n_init`` runs); weights of the atoms are the cell masses. ``distortion`` equals the squared W_2 distance to the original."""
    X = np.asarray(X, float)
    if X.ndim == 1:
        X = X[:, None]
    n, d = X.shape
    if not 1 <= K <= n or n > 5000 or not np.all(np.isfinite(X)):
        raise ValueError("K must be between 1 and the number of scenarios (at most 5000, all finite)")
    w = _prob(weights, n, "weights")
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_init):
        centres = X[[rng.choice(n, p=w)]]
        for _k in range(1, K):
            d2 = ((X[:, None, :] - centres[None]) ** 2).sum(-1).min(1)
            pr = w * d2
            centres = np.vstack([centres, X[rng.choice(n, p=pr / pr.sum())] if pr.sum() > 0 else X[rng.integers(n)]])
        for _i in range(max_iter):
            lab = ((X[:, None, :] - centres[None]) ** 2).sum(-1).argmin(1)
            new = centres.copy()
            for k in range(K):
                m = lab == k
                if w[m].sum() > 0:
                    new[k] = (w[m, None] * X[m]).sum(0) / w[m].sum()
            if np.allclose(new, centres, atol=1e-12, rtol=0):
                break
            centres = new
        lab = ((X[:, None, :] - centres[None]) ** 2).sum(-1).argmin(1)
        dist = float((w * ((X - centres[lab]) ** 2).sum(1)).sum())
        if best is None or dist < best[0]:
            best = (dist, centres.copy(), lab)
    dist, centres, lab = best
    mass = np.array([w[lab == k].sum() for k in range(K)])
    keep = mass > 0
    return {"atoms": centres[keep], "weights": mass[keep], "distortion": dist, "w2": float(np.sqrt(dist)), "labels": lab}


def wasserstein_pair(X, w, Y, v, p: float = 2.0) -> float:
    """Exact W_p between two weighted point clouds in R^d by linear programming (small clouds)."""
    X, Y = np.asarray(X, float), np.asarray(Y, float)
    X, Y = (X[:, None] if X.ndim == 1 else X), (Y[:, None] if Y.ndim == 1 else Y)
    C = np.sqrt(((X[:, None, :] - Y[None]) ** 2).sum(-1)) ** p
    return float(exact_ot(w, v, C)["cost"] ** (1.0 / p))


# ------------------------------------------------------------------------------------------------------------------------------------------ distribution shift
def sliced_wasserstein(X, Y, n_projections: int = 200, p: float = 2.0, seed: int = 0) -> float:
    """Sliced Wasserstein-p distance: (mean over random unit directions of W_p^p of the projected samples)^(1/p). For N(0,I) against N(delta,I) in R^d it equals |delta|/sqrt(d) for p = 2 (in expectation over directions)."""
    X, Y = np.asarray(X, float), np.asarray(Y, float)
    X, Y = (X[:, None] if X.ndim == 1 else X), (Y[:, None] if Y.ndim == 1 else Y)
    if X.shape[1] != Y.shape[1]:
        raise ValueError("the two samples need the same number of columns")
    d = X.shape[1]
    th = np.random.default_rng(seed).standard_normal((n_projections, d))
    th /= np.linalg.norm(th, axis=1, keepdims=True)
    vals = [wasserstein_1d(X @ t, Y @ t, p) ** p for t in th]
    return float(np.mean(vals) ** (1.0 / p))


@checked_counts(positive=('block',), whole=('block',))
def distribution_shift(train, test, n_projections: int = 100, n_perm: int = 199, block: int = 1, seed: int = 0, standardise: bool = True) -> dict:
    """Sliced W_2 and per-feature W_1 between a train and a test sample, with a block-permutation null for 'same distribution'.

    Columns are standardised with the *train* mean and standard deviation (so a shift is measured in train standard deviations). ``block`` = 1 is the i.i.d. permutation; for serially dependent data use
    a block length of the order of the dependence range. p = (1 + #{null >= observed})/(1 + B).
    """
    A, B = np.asarray(train, float), np.asarray(test, float)
    A, B = (A[:, None] if A.ndim == 1 else A), (B[:, None] if B.ndim == 1 else B)
    if A.shape[1] != B.shape[1] or len(A) < 20 or len(B) < 20 or not (np.all(np.isfinite(A)) and np.all(np.isfinite(B))):
        raise ValueError("train and test need the same columns, at least 20 finite rows each")
    if standardise:
        mu, sd = A.mean(0), A.std(0)
        sd = np.where(sd > 0, sd, 1.0)
        A, B = (A - mu) / sd, (B - mu) / sd
    obs = sliced_wasserstein(A, B, n_projections, 2.0, seed)
    per = [wasserstein_1d(A[:, j], B[:, j], 1.0) for j in range(A.shape[1])]
    pooled = np.vstack([A, B])
    n, na = len(pooled), len(A)
    rng = np.random.default_rng(seed + 1)
    nb = int(np.ceil(n / block))
    starts = np.arange(nb) * block
    null = np.empty(n_perm)
    for b in range(n_perm):
        if block == 1:
            perm = rng.permutation(n)
        else:
            order = rng.permutation(nb)
            perm = np.concatenate([np.arange(starts[o], min(starts[o] + block, n)) for o in order])
        null[b] = sliced_wasserstein(pooled[perm[:na]], pooled[perm[na:]], n_projections, 2.0, seed)
    return {"sliced_w2": obs, "feature_w1": per, "p_value": float((1 + np.sum(null >= obs)) / (1 + n_perm)), "null_mean": float(null.mean()), "null_quantile_95": float(np.quantile(null, 0.95)),
            "block": block, "n_perm": n_perm, "n_train": int(na), "n_test": int(n - na)}
