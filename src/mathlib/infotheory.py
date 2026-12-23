"""Information theory for time series (MASTER_SPEC 17.4): mutual information, conditional mutual information, transfer entropy, directed information, information-theoretic feature selection and nonlinear dependence.

Estimators and what they assume
-------------------------------
* ``mutual_information_ksg`` / ``conditional_mutual_information_ksg``: the k-nearest-neighbour estimators of Kraskov, Stoegbauer and Grassberger (2004), algorithm 1 (max-norm), and the conditional version of
  Frenzel and Pompe (2007). Nonparametric; consistent for continuous variables with a density; the bias grows with dimension; samples are assumed i.i.d. (for time series the estimate is still
  consistent for the stationary marginal quantity but its standard error is not the i.i.d. one, so significance is judged by surrogates, never by an i.i.d. formula). Every column is standardised first, so the estimate is
  invariant to affine rescaling of each variable. Ties are broken with a seeded jitter of size 1e-10 of the standard deviation.
* ``mutual_information_binned``: equal-frequency (or equal-width) bins, plug-in entropies, optional Miller-Madow correction. Rank-based binning makes it exactly invariant to strictly monotone transforms.
* ``transfer_entropy``: Schreiber (2000), TE(Y->X) = I(X_{t+1} ; Y_t^{(l)} | X_t^{(k)}) with lag embedding (k and l past values spaced by ``delay``). Significance by surrogates of the **source**: circular
  shifts (keep the autocorrelation of both series, destroy their alignment) or block shuffles; an i.i.d. permutation is offered but is invalid for autocorrelated series (it is labelled so).
  TE is a statement of predictive information transfer (Wiener-Granger), not of causation or of physical information flow; a common driver or a hidden variable produces TE.
* ``directed_information_rate``: Massey (1990) directed information, estimated as the per-step rate of the finite-memory sum  (1/n) sum_i I(X_{i-m+1..i} ; Y_i | Y_{i-m..i-1})  for jointly stationary
  processes with Markov memory m. Unlike transfer entropy it includes the *contemporaneous* term x_i -> y_i. The estimator is truncated at memory m: a longer true memory is under-counted.
* ``mrmr`` / ``cmim``: greedy forward selection by minimum-redundancy maximum-relevance (Peng, Long and Ding 2005) and conditional mutual information maximisation (Fleuret 2004); both are
  pairwise-redundancy heuristics that can miss purely synergistic features (XOR). ``time_ordered_selection`` fits on the rows up to ``train_end`` only (with a purge gap equal to the label horizon) and
  ``walk_forward_selection`` repeats that on expanding windows, so a selection never sees a later row.
* ``distance_correlation`` (Szekely, Rizzo and Bakirov 2007; bias-corrected: Szekely and Rizzo 2014) and ``hsic`` (Gretton et al. 2005; unbiased estimator of Song et al. 2012; Gaussian kernel with the median
  heuristic) are zero in the population if and only if the variables are independent (HSIC: for characteristic kernels). Their permutation tests assume exchangeability; for time series use ``test='circular'``.

All entropies are in nats.
"""

from __future__ import annotations
from src.utils.numeric import checked_counts

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import digamma

MAX_N = 20000


# ------------------------------------------------------------------------------------------------------------------------------------------ helpers
def _as2d(a, name: str = "x") -> np.ndarray:
    a = np.asarray(a, float)
    if a.ndim == 1:
        a = a[:, None]
    if a.ndim != 2:
        raise ValueError(f"{name} must be one- or two-dimensional")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} contains a missing or infinite value")
    return a


def _check_pair(*arrays) -> int:
    n = len(arrays[0])
    if any(len(a) != n for a in arrays):
        raise ValueError("the variables must have the same number of observations")
    if n > MAX_N:
        raise ValueError(f"at most {MAX_N} observations")
    return n


def _standardise(a: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    sd = a.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    z = (a - a.mean(axis=0)) / sd
    return z + rng.standard_normal(z.shape) * 1e-10                      # breaks ties without moving any estimate at the reported precision


def _count_strictly_inside(tree: cKDTree, pts: np.ndarray, eps: np.ndarray) -> np.ndarray:
    r = np.nextafter(eps, 0.0)
    return tree.query_ball_point(pts, r, p=np.inf, return_length=True) - 1          # the point itself is always inside


# ------------------------------------------------------------------------------------------------------------------------------------------ KSG
def mutual_information_ksg(x, y, k: int = 4, seed: int = 0) -> float:
    """Kraskov-Stoegbauer-Grassberger estimator 1: I = psi(k) + psi(N) - <psi(n_x+1) + psi(n_y+1)> (nats). ``x`` and ``y`` may be multivariate (columns)."""
    x, y = _as2d(x, "x"), _as2d(y, "y")
    n = _check_pair(x, y)
    if not 1 <= k < n:
        raise ValueError("k must satisfy 1 <= k < n")
    rng = np.random.default_rng(seed)
    x, y = _standardise(x, rng), _standardise(y, rng)
    joint = np.hstack([x, y])
    eps = cKDTree(joint).query(joint, k + 1, p=np.inf)[0][:, k]
    nx = _count_strictly_inside(cKDTree(x), x, eps)
    ny = _count_strictly_inside(cKDTree(y), y, eps)
    return float(digamma(k) + digamma(n) - np.mean(digamma(nx + 1) + digamma(ny + 1)))


def conditional_mutual_information_ksg(x, y, z, k: int = 4, seed: int = 0) -> float:
    """Frenzel-Pompe estimator: I(X;Y|Z) = psi(k) - <psi(n_xz+1) + psi(n_yz+1) - psi(n_z+1)> with the k-th neighbour distance taken in the joint (X,Y,Z) space (max norm)."""
    x, y, z = _as2d(x, "x"), _as2d(y, "y"), _as2d(z, "z")
    n = _check_pair(x, y, z)
    if not 1 <= k < n:
        raise ValueError("k must satisfy 1 <= k < n")
    rng = np.random.default_rng(seed)
    x, y, z = _standardise(x, rng), _standardise(y, rng), _standardise(z, rng)
    joint = np.hstack([x, y, z])
    eps = cKDTree(joint).query(joint, k + 1, p=np.inf)[0][:, k]
    xz, yz = np.hstack([x, z]), np.hstack([y, z])
    nxz = _count_strictly_inside(cKDTree(xz), xz, eps)
    nyz = _count_strictly_inside(cKDTree(yz), yz, eps)
    nz = _count_strictly_inside(cKDTree(z), z, eps)
    return float(digamma(k) - np.mean(digamma(nxz + 1) + digamma(nyz + 1) - digamma(nz + 1)))


# ------------------------------------------------------------------------------------------------------------------------------------------ binned
def discretise(a, bins: int = 8, scheme: str = "quantile") -> np.ndarray:
    """Integer codes of the (possibly multivariate) variable: each column cut into at most ``bins`` bins, then the columns combined into one code per row.

    ``quantile`` (default) is *tie-aware* equal-frequency binning: all equal values fall in the same bin (a tied value is never split by its position in the array), the bin of a value is determined by the
    mid-rank of its tie group, F(x-) + p(x)/2, times ``bins``; a column with at most ``bins`` distinct values is coded by those values themselves (discrete data are handled natively). The result is exactly invariant
    to strictly monotone transformations. ``width`` uses equal-width bins on the range.
    """
    a = _as2d(a)
    if bins < 2:
        raise ValueError("bins must be at least 2")
    codes = np.zeros(len(a), dtype=np.int64)
    for j in range(a.shape[1]):
        col = a[:, j]
        if scheme == "quantile":
            uniq, inv, counts = np.unique(col, return_inverse=True, return_counts=True)
            inv = inv.reshape(-1)
            if len(uniq) <= bins:
                c = inv
            else:
                mid = (np.cumsum(counts) - counts / 2.0) / len(col)
                c = np.minimum((mid * bins).astype(np.int64), bins - 1)[inv]
        elif scheme == "width":
            lo, hi = col.min(), col.max()
            c = np.zeros(len(col), dtype=np.int64) if hi == lo else np.minimum(((col - lo) / (hi - lo) * bins).astype(np.int64), bins - 1)
        else:
            raise ValueError("scheme must be 'quantile' or 'width'")
        codes = codes * bins + c
    return np.unique(codes, return_inverse=True)[1].reshape(-1).astype(np.int64)


def _entropy_codes(codes: np.ndarray, correction: str) -> float:
    n = len(codes)
    counts = np.bincount(codes)
    counts = counts[counts > 0]
    p = counts / n
    h = float(-np.sum(p * np.log(p)))
    if correction == "miller_madow":
        h += (len(counts) - 1) / (2.0 * n)
    elif correction != "none":
        raise ValueError("correction must be 'none' or 'miller_madow'")
    return h


def entropy_discrete(codes, correction: str = "miller_madow") -> float:
    """Plug-in entropy of integer codes in nats, with the Miller-Madow correction (m-1)/(2N) (m = occupied cells) unless ``correction='none'``."""
    return _entropy_codes(np.asarray(codes, np.int64), correction)


def _joint_codes(*cs: np.ndarray) -> np.ndarray:
    return np.unique(np.stack(cs, axis=1), axis=0, return_inverse=True)[1].reshape(-1).astype(np.int64)


def mutual_information_binned(x, y, bins: int = 8, correction: str = "miller_madow", scheme: str = "quantile") -> float:
    """I(X;Y) = H(X) + H(Y) - H(X,Y) from binned data. The plug-in estimate of independent variables is biased upward by about (Kx-1)(Ky-1)/(2N); Miller-Madow removes the leading term."""
    x, y = _as2d(x, "x"), _as2d(y, "y")
    _check_pair(x, y)
    cx, cy = discretise(x, bins, scheme), discretise(y, bins, scheme)
    return _entropy_codes(cx, correction) + _entropy_codes(cy, correction) - _entropy_codes(_joint_codes(cx, cy), correction)


def conditional_mutual_information_binned(x, y, z, bins: int = 4, correction: str = "miller_madow", scheme: str = "quantile") -> float:
    """I(X;Y|Z) = H(X,Z) + H(Y,Z) - H(X,Y,Z) - H(Z) from binned data (use few bins: the cells multiply with the dimension)."""
    x, y, z = _as2d(x, "x"), _as2d(y, "y"), _as2d(z, "z")
    _check_pair(x, y, z)
    cx, cy, cz = discretise(x, bins, scheme), discretise(y, bins, scheme), discretise(z, bins, scheme)
    e = lambda *c: _entropy_codes(_joint_codes(*c) if len(c) > 1 else c[0], correction)  # noqa: E731
    return e(cx, cz) + e(cy, cz) - e(cx, cy, cz) - e(cz)


def mutual_information_gaussian(x, y) -> float:
    """Parametric MI under joint normality: 0.5 * log(det(Sx) det(Sy) / det(S)). For scalars, -0.5 log(1 - rho^2)."""
    x, y = _as2d(x, "x"), _as2d(y, "y")
    _check_pair(x, y)
    s = np.atleast_2d(np.cov(np.hstack([x, y]).T))
    dx = x.shape[1]
    ld = lambda m: np.linalg.slogdet(np.atleast_2d(m))[1]  # noqa: E731
    return float(0.5 * (ld(s[:dx, :dx]) + ld(s[dx:, dx:]) - ld(s)))


def mutual_information(x, y, method: str = "ksg", **kw) -> float:
    if method == "ksg":
        return mutual_information_ksg(x, y, **{k: v for k, v in kw.items() if k in ("k", "seed")})
    if method == "binned":
        return mutual_information_binned(x, y, **{k: v for k, v in kw.items() if k in ("bins", "correction", "scheme")})
    if method == "gaussian":
        return mutual_information_gaussian(x, y)
    raise ValueError("method must be 'ksg', 'binned' or 'gaussian'")


def gaussian_mi_from_correlation(rho: float) -> float:
    """The exact mutual information of a bivariate normal with correlation rho: -0.5 log(1 - rho^2) (nats)."""
    if not -1 < rho < 1:
        raise ValueError("rho must be strictly between -1 and 1")
    return float(-0.5 * np.log1p(-rho * rho))


def permutation_null_mi(x, y, method: str = "binned", n_perm: int = 199, seed: int = 0, shift: bool = True, **kw) -> dict:
    """Null calibration of an MI estimate: the distribution of the estimator when y is shifted circularly (default; keeps y's autocorrelation) or permuted i.i.d. (valid only for i.i.d. data)."""
    x, y = _as2d(x, "x"), _as2d(y, "y")
    n = _check_pair(x, y)
    rng = np.random.default_rng(seed)
    obs = mutual_information(x, y, method, **kw)
    null = np.empty(n_perm)
    for b in range(n_perm):
        if shift:
            yb = np.roll(y, int(rng.integers(max(2, n // 10), n - max(2, n // 10))), axis=0)
        else:
            yb = y[rng.permutation(n)]
        null[b] = mutual_information(x, yb, method, **kw)
    return {"estimate": obs, "p_value": float((1 + np.sum(null >= obs)) / (1 + n_perm)), "null_mean": float(null.mean()), "null_sd": float(null.std(ddof=1)),
            "null_quantile_95": float(np.quantile(null, 0.95)), "surrogate": "circular shift" if shift else "iid permutation", "n_perm": n_perm}


# ------------------------------------------------------------------------------------------------------------------------------------------ transfer entropy
def _te_arrays(x, y, k: int, l: int, delay: int, lag: int = 1):
    """Aligned arrays (future of x, past of y, past of x) for TE(Y->X) with prediction horizon ``lag`` (>= 1): X_{t+lag} given X_t^{(k)} and Y_t^{(l)}."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) != len(y):
        raise ValueError("x and y must have the same length")
    if min(k, l, delay, lag) < 1:
        raise ValueError("k, l, delay and lag must be at least 1")
    span = (max(k, l) - 1) * delay
    n = len(x)
    t = np.arange(span, n - lag)
    if len(t) < 30:
        raise ValueError("too few observations for this embedding")
    xf = x[t + lag][:, None]
    xp = np.stack([x[t - j * delay] for j in range(k)], axis=1)
    yp = np.stack([y[t - j * delay] for j in range(l)], axis=1)
    return xf, yp, xp


def gaussian_cmi(x, y, z) -> float:
    """I(X;Y|Z) under joint normality = 0.5 [log det Cov(resid of x on z) - log det Cov(resid of x on z,y)] (the Granger / linear transfer entropy for scalar x)."""
    x, y, z = _as2d(x), _as2d(y), _as2d(z)
    n = len(x)
    Z = np.hstack([np.ones((n, 1)), z])
    ZY = np.hstack([Z, y])

    def logdet_resid(A):
        beta = np.linalg.lstsq(A, x, rcond=None)[0]
        r = x - A @ beta
        return float(np.linalg.slogdet(r.T @ r / n)[1])

    return 0.5 * (logdet_resid(Z) - logdet_resid(ZY))


def _te_value(xf, yp, xp, method: str, k_nn: int, bins: int, seed: int) -> float:
    if method == "ksg":
        return conditional_mutual_information_ksg(xf, yp, xp, k=k_nn, seed=seed)
    if method == "binned":
        return conditional_mutual_information_binned(xf, yp, xp, bins=bins)
    if method == "gaussian":
        return gaussian_cmi(xf, yp, xp)
    raise ValueError("method must be 'ksg', 'binned' or 'gaussian'")


def transfer_entropy(source, target, k: int = 1, l: int = 1, delay: int = 1, lag: int = 1, method: str = "ksg", k_nn: int = 4, bins: int = 3, seed: int = 0) -> float:
    """Schreiber's transfer entropy TE(source -> target) = I(target_{t+lag} ; source_t^{(l)} | target_t^{(k)}) in nats; ``method`` ksg (default), binned or gaussian."""
    xf, yp, xp = _te_arrays(target, source, k, l, delay, lag)
    return _te_value(xf, yp, xp, method, k_nn, bins, seed)


def _surrogate(y: np.ndarray, kind: str, rng: np.random.Generator, min_shift: int, block: int) -> np.ndarray:
    n = len(y)
    if kind == "circular":
        return np.roll(y, int(rng.integers(min_shift, n - min_shift + 1)))
    if kind == "block":
        nb = int(np.ceil(n / block))
        order = rng.permutation(nb)
        return np.concatenate([y[b * block: min((b + 1) * block, n)] for b in order])
    if kind == "iid":
        return y[rng.permutation(n)]
    raise ValueError("surrogate must be 'circular', 'block' or 'iid'")


@checked_counts(non_negative=('delay', 'lag'), whole=('delay', 'lag'))
def transfer_entropy_test(source, target, k: int = 1, l: int = 1, delay: int = 1, lag: int = 1, method: str = "ksg", k_nn: int = 4, bins: int = 3, surrogate: str = "circular",
                          n_surrogates: int = 99, block: int | None = None, seed: int = 0) -> dict:
    """TE with a surrogate test of the null 'the source adds nothing to the prediction of the target's future beyond the target's own past'.

    The source is replaced by a circular shift of itself (at least max(10% of n, embedding span) positions) or by a block shuffle (block length ``block``, default about n^(1/3)); both keep most of the
    source's own dependence structure (the block shuffle breaks it at block joins). p = (1 + #{surrogate TE >= observed TE}) / (1 + B). The ``iid`` surrogate is **invalid** for autocorrelated series
    (it also destroys the source's own autocorrelation, so it rejects too often) and is offered for comparison only.
    """
    source, target = np.asarray(source, float), np.asarray(target, float)
    if len(source) != len(target):
        raise ValueError("source and target must have the same length")
    n = len(source)
    if n > MAX_N:
        raise ValueError(f"at most {MAX_N} observations")
    span = (max(k, l) - 1) * delay
    min_shift = max(n // 10, 2 * span + 2, 5)
    block = block or max(5, int(round(n ** (1 / 3))))
    rng = np.random.default_rng(seed)
    obs = transfer_entropy(source, target, k, l, delay, lag, method, k_nn, bins, seed)
    xf, _, xp = _te_arrays(target, source, k, l, delay, lag)
    null = np.empty(n_surrogates)
    for b in range(n_surrogates):
        s = _surrogate(source, surrogate, rng, min_shift, block)
        _, yp_s, _ = _te_arrays(target, s, k, l, delay, lag)
        null[b] = _te_value(xf, yp_s, xp, method, k_nn, bins, seed)
    return {"te": float(obs), "p_value": float((1 + np.sum(null >= obs)) / (1 + n_surrogates)), "surrogate_mean": float(null.mean()), "surrogate_sd": float(null.std(ddof=1)),
            "surrogate_quantile_95": float(np.quantile(null, 0.95)), "surrogate": surrogate, "n_surrogates": n_surrogates, "method": method, "embedding": {"k": k, "l": l, "delay": delay, "lag": lag},
            "valid_for_autocorrelated_series": surrogate != "iid", "n_used": int(n - span - lag), "effective_te": float(obs - null.mean())}


# ------------------------------------------------------------------------------------------------------------------------------------------ directed information
def directed_information_rate(x, y, memory: int = 2, method: str = "gaussian", k_nn: int = 4, bins: int = 3, seed: int = 0) -> float:
    """Massey directed information rate X -> Y with finite memory m: I( x_i, x_{i-1}, .., x_{i-m+1} ; y_i | y_{i-1}, .., y_{i-m} ) (nats per step).

    Assumes joint stationarity and that conditioning on m past values of each series is enough (Markov memory m); a longer true memory is under-counted. The sum  I(X^n -> Y^n) = sum_i I(X^i ; Y_i | Y^{i-1})
    divided by n equals this quantity for a stationary process of memory m in the limit n -> infinity (boundary terms vanish at rate 1/n). Contains the contemporaneous term (x_i -> y_i), unlike transfer
    entropy, which starts at x_{i-1}. For that reason the reverse rate ``directed_information_rate(y, x)`` is NOT a measure of reverse flow when the series are instantaneously
    related (y_i contains x_i): Massey's conservation law splits I(X^n;Y^n) into DI(X->Y) plus the *delayed* reverse term, which is ``transfer_entropy(y, x)`` for memory-1 targets. It is a
    predictive-information quantity, not a causal effect.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) != len(y):
        raise ValueError("x and y must have the same length")
    if memory < 1:
        raise ValueError("memory must be at least 1")
    t = np.arange(memory, len(x))
    if len(t) < 30:
        raise ValueError("too few observations")
    yf = y[t][:, None]
    xp = np.stack([x[t - j] for j in range(memory)], axis=1)                  # x_i ... x_{i-m+1}
    yp = np.stack([y[t - j] for j in range(1, memory + 1)], axis=1)           # y_{i-1} ... y_{i-m}
    return float(_te_value(yf, xp, yp, method, k_nn, bins, seed))


# ------------------------------------------------------------------------------------------------------------------------------------------ feature selection
def _names(names, p):
    return list(names) if names is not None else [f"x{j}" for j in range(p)]


@checked_counts(positive=('bins',), whole=('bins',))
def mrmr(X, y, n_select: int, method: str = "binned", scheme: str = "difference", bins: int = 8, k_nn: int = 4, seed: int = 0, names=None) -> dict:
    """Greedy mRMR (Peng, Long and Ding 2005): next feature maximises I(f;y) - mean_{s in S} I(f;s) (``difference``, MID) or the ratio (``quotient``, MIQ). Relevance and redundancy use binned or KSG MI."""
    X = _as2d(X, "X")
    y = np.asarray(y, float)
    n, p = X.shape
    _check_pair(X, y)
    if not 1 <= n_select <= p:
        raise ValueError("n_select must be between 1 and the number of features")
    if scheme not in ("difference", "quotient"):
        raise ValueError("scheme must be 'difference' or 'quotient'")
    if method == "binned":
        cols = [discretise(X[:, j], bins) for j in range(p)]
        cy = discretise(y, bins)

        def mi_codes(a, b):
            return _entropy_codes(a, "miller_madow") + _entropy_codes(b, "miller_madow") - _entropy_codes(_joint_codes(a, b), "miller_madow")

        rel = np.array([mi_codes(c, cy) for c in cols])
        pair = lambda i, j: mi_codes(cols[i], cols[j])  # noqa: E731
    elif method == "ksg":
        rel = np.array([mutual_information_ksg(X[:, j], y, k=k_nn, seed=seed) for j in range(p)])
        pair = lambda i, j: mutual_information_ksg(X[:, i], X[:, j], k=k_nn, seed=seed)  # noqa: E731
    else:
        raise ValueError("method must be 'binned' or 'ksg'")
    cache: dict = {}

    def red(i, j):
        key = (min(i, j), max(i, j))
        if key not in cache:
            cache[key] = pair(i, j)
        return cache[key]

    chosen = [int(np.argmax(rel))]
    scores = [float(rel[chosen[0]])]
    while len(chosen) < n_select:
        best, bs = -1, -np.inf
        for j in range(p):
            if j in chosen:
                continue
            rj = float(np.mean([red(j, s) for s in chosen]))
            sc = rel[j] - rj if scheme == "difference" else rel[j] / (rj + 1e-12)
            if sc > bs:
                best, bs = j, float(sc)
        chosen.append(best)
        scores.append(bs)
    nm = _names(names, p)
    return {"selected": chosen, "names": [nm[j] for j in chosen], "scores": scores, "relevance": rel.tolist(), "method": method, "scheme": scheme}


@checked_counts(positive=('bins',), whole=('bins',))
def cmim(X, y, n_select: int, bins: int = 4, names=None) -> dict:
    """Conditional mutual information maximisation (Fleuret 2004), binned: pick the feature whose smallest conditional information I(f;y | s), over the already chosen s, is largest."""
    X = _as2d(X, "X")
    y = np.asarray(y, float)
    n, p = X.shape
    _check_pair(X, y)
    if not 1 <= n_select <= p:
        raise ValueError("n_select must be between 1 and the number of features")
    cols = [discretise(X[:, j], bins) for j in range(p)]
    cy = discretise(y, bins)
    e = lambda *c: _entropy_codes(_joint_codes(*c) if len(c) > 1 else c[0], "miller_madow")  # noqa: E731
    rel = np.array([e(c) + e(cy) - e(c, cy) for c in cols])
    chosen = [int(np.argmax(rel))]
    scores = [float(rel[chosen[0]])]
    while len(chosen) < n_select:
        best, bs = -1, -np.inf
        for j in range(p):
            if j in chosen:
                continue
            worst = min(e(cols[j], cols[s]) + e(cy, cols[s]) - e(cols[j], cy, cols[s]) - e(cols[s]) for s in chosen)
            if worst > bs:
                best, bs = j, float(worst)
        chosen.append(best)
        scores.append(bs)
    nm = _names(names, p)
    return {"selected": chosen, "names": [nm[j] for j in chosen], "scores": scores, "relevance": rel.tolist(), "method": "cmim"}


@checked_counts(positive=('horizon',), whole=('horizon',))
def time_ordered_selection(X, y, train_end: int, n_select: int, horizon: int = 1, algorithm: str = "mrmr", names=None, **kw) -> dict:
    """Select features using only rows that are fully known at ``train_end``: row t's label looks ``horizon`` steps ahead, so rows t < train_end - horizon + 1 are used (a purge gap of ``horizon - 1`` rows).

    Nothing at or after ``train_end`` (features or labels) is read: the tests rewrite the future and check the selection is unchanged.
    """
    X = _as2d(X, "X")
    y = np.asarray(y, float)
    _check_pair(X, y)
    last = train_end - (horizon - 1)
    if last < 50 or train_end > len(y):
        raise ValueError("train_end leaves fewer than 50 usable rows or exceeds the sample")
    Xt, yt = X[:last], y[:last]
    if algorithm == "cmim":
        res = cmim(Xt, yt, n_select, names=names, **{k: v for k, v in kw.items() if k == "bins"})
    elif algorithm == "mrmr":
        res = mrmr(Xt, yt, n_select, names=names, **kw)
    else:
        raise ValueError("algorithm must be 'mrmr' or 'cmim'")
    res.update({"train_end": int(train_end), "rows_used": int(last), "purge_gap": int(horizon - 1), "algorithm": algorithm})
    return res


def walk_forward_selection(X, y, n_folds: int, n_select: int, horizon: int = 1, first_train: int | None = None, **kw) -> list[dict]:
    """Expanding-window selection: fold j selects on rows before ``train_end_j`` (purged by the label horizon) and is meant to be applied to the following block only. One record per fold."""
    X = _as2d(X, "X")
    n = len(X)
    first_train = first_train or n // 2
    if n_folds < 1 or first_train + n_folds > n:
        raise ValueError("invalid fold layout")
    ends = np.linspace(first_train, n - max(1, (n - first_train) // n_folds), n_folds).astype(int)
    out = []
    for j, e in enumerate(ends):
        r = time_ordered_selection(X, y, int(e), n_select, horizon=horizon, **kw)
        r["fold"] = j
        out.append(r)
    return out


# ------------------------------------------------------------------------------------------------------------------------------------------ nonlinear dependence
def _pdist(a: np.ndarray) -> np.ndarray:
    return np.sqrt(np.maximum(((a[:, None, :] - a[None, :, :]) ** 2).sum(-1), 0.0))


def distance_correlation(x, y, bias_corrected: bool = False) -> float:
    """Szekely-Rizzo-Bakirov distance correlation in [0, 1]; 0 in the population iff X and Y are independent (finite first moments). ``bias_corrected`` gives the U-centred (Szekely and Rizzo 2014) version, which can be slightly negative."""
    x, y = _as2d(x), _as2d(y)
    n = _check_pair(x, y)
    if n > 5000:
        raise ValueError("at most 5000 observations (the distance matrices are n x n)")
    if bias_corrected:
        if n < 4:
            raise ValueError("need at least 4 observations")

        def ucent(a):
            d = _pdist(a)
            A = d - d.sum(0, keepdims=True) / (n - 2) - d.sum(1, keepdims=True) / (n - 2) + d.sum() / ((n - 1) * (n - 2))
            np.fill_diagonal(A, 0.0)
            return A

        A, B = ucent(x), ucent(y)
        f = lambda P, Q: (P * Q).sum() / (n * (n - 3))  # noqa: E731
        vxy, vx, vy = f(A, B), f(A, A), f(B, B)
        return float(vxy / np.sqrt(vx * vy)) if vx > 0 and vy > 0 else 0.0

    def cent(a):
        d = _pdist(a)
        return d - d.mean(0, keepdims=True) - d.mean(1, keepdims=True) + d.mean()

    A, B = cent(x), cent(y)
    vxy, vx, vy = (A * B).mean(), (A * A).mean(), (B * B).mean()
    return float(np.sqrt(vxy / np.sqrt(vx * vy))) if vx > 0 and vy > 0 and vxy > 0 else 0.0


def median_bandwidth(a) -> float:
    """The median heuristic: sigma = median of the pairwise Euclidean distances between distinct points (Gretton et al. 2012)."""
    a = _as2d(a)
    d = _pdist(a)
    v = d[np.triu_indices(len(a), 1)]
    v = v[v > 0]
    return float(np.median(v)) if len(v) else 1.0


def gaussian_gram(a: np.ndarray, sigma: float) -> np.ndarray:
    return np.exp(-(_pdist(a) ** 2) / (2 * sigma ** 2))


def hsic(x, y, sigma_x: float | None = None, sigma_y: float | None = None, unbiased: bool = True) -> float:
    """Hilbert-Schmidt independence criterion with Gaussian kernels; bandwidths default to the median heuristic. ``unbiased`` is the U-statistic of Song et al. (2012) (mean zero under independence); otherwise the biased V-statistic trace(KHLH)/n^2."""
    x, y = _as2d(x), _as2d(y)
    n = _check_pair(x, y)
    if n > 4000:
        raise ValueError("at most 4000 observations")
    K, L = gaussian_gram(x, sigma_x or median_bandwidth(x)), gaussian_gram(y, sigma_y or median_bandwidth(y))
    if not unbiased:
        H = np.eye(n) - 1.0 / n
        return float(np.trace(K @ H @ L @ H) / n ** 2)
    if n < 4:
        raise ValueError("need at least 4 observations")
    np.fill_diagonal(K, 0.0)
    np.fill_diagonal(L, 0.0)
    t1 = (K * L).sum()
    t2 = K.sum() * L.sum() / ((n - 1) * (n - 2))
    t3 = 2.0 * (K.sum(1) @ L.sum(1)) / (n - 2)
    return float((t1 + t2 - t3) / (n * (n - 3)))


def dependence_test(x, y, statistic: str = "dcor", test: str = "circular", n_perm: int = 199, seed: int = 0) -> dict:
    """Permutation test of independence for dcor (bias-corrected) or hsic (unbiased). ``test='permute'`` shuffles y (exchangeable observations only); ``'circular'`` shifts y circularly by at least n/10 positions, which keeps y's autocorrelation (use it for time series).

    The pairwise-distance (or Gram) matrices are computed once: both statistics are built from matrices that are *equivariant* to relabelling the observations of y (the U-centring commutes with a permutation), so a
    permuted statistic is obtained by indexing the matrix of y with the permutation, an O(n^2) gather instead of a recomputation of the distances.
    """
    x, y = _as2d(x), _as2d(y)
    n = _check_pair(x, y)
    if statistic not in ("dcor", "hsic"):
        raise ValueError("statistic must be 'dcor' or 'hsic'")
    if test not in ("circular", "permute"):
        raise ValueError("test must be 'circular' or 'permute'")
    if n > 5000 or n < 4:
        raise ValueError("between 4 and 5000 observations")
    if statistic == "dcor":
        def ucent(a):
            d = _pdist(a)
            A = d - d.sum(0, keepdims=True) / (n - 2) - d.sum(1, keepdims=True) / (n - 2) + d.sum() / ((n - 1) * (n - 2))
            np.fill_diagonal(A, 0.0)
            return A
        M1, M2 = ucent(x), ucent(y)
        vx, vy = (M1 * M1).sum() / (n * (n - 3)), (M2 * M2).sum() / (n * (n - 3))
        scale = np.sqrt(vx * vy) if vx > 0 and vy > 0 else None

        def stat(idx):
            if scale is None:
                return 0.0
            B = M2 if idx is None else M2[np.ix_(idx, idx)]
            return float((M1 * B).sum() / (n * (n - 3)) / scale)
    else:
        K, L = gaussian_gram(x, median_bandwidth(x)), gaussian_gram(y, median_bandwidth(y))
        np.fill_diagonal(K, 0.0)
        np.fill_diagonal(L, 0.0)
        Ks, Kr = K.sum(), K.sum(1)

        def stat(idx):
            Lp = L if idx is None else L[np.ix_(idx, idx)]
            t1 = (K * Lp).sum()
            t2 = Ks * Lp.sum() / ((n - 1) * (n - 2))
            t3 = 2.0 * (Kr @ Lp.sum(1)) / (n - 2)
            return float((t1 + t2 - t3) / (n * (n - 3)))
    rng = np.random.default_rng(seed)
    obs = stat(None)
    null = np.empty(n_perm)
    for b in range(n_perm):
        idx = (np.arange(n) + int(rng.integers(max(2, n // 10), n - max(2, n // 10) + 1))) % n if test == "circular" else rng.permutation(n)
        null[b] = stat(idx)
    return {"statistic": statistic, "value": float(obs), "p_value": float((1 + np.sum(null >= obs)) / (1 + n_perm)), "null_mean": float(null.mean()), "null_quantile_95": float(np.quantile(null, 0.95)),
            "test": test, "n_perm": n_perm, "pearson_correlation": float(np.corrcoef(x[:, 0], y[:, 0])[0, 1]) if x.shape[1] == 1 and y.shape[1] == 1 else None}
