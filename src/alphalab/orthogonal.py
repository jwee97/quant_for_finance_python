"""Orthogonalisation, neutralisation, marginal contribution and redundancy of alpha signals (MASTER_SPEC 13: factor orthogonalisation, factor neutralisation, marginal alpha contribution, alpha redundancy detection).

Cross-sectional operations are done DATE BY DATE: the value on date ``t`` uses the cross-section of date ``t`` only, so no operation looks at another date (point in time by construction; tests rewrite the future).

* :func:`orthogonalise` - sequential Gram-Schmidt (order matters: the first signal is kept, each later one is what is left after projecting out the earlier ones) or symmetric (Lowdin) orthogonalisation,
  ``X (X'X)^(-1/2)``, which is the orthonormal set closest to the original in Frobenius norm and does not depend on the order.
* :func:`neutralise` - the residual of a signal regressed (weighted least squares) on continuous exposures and group dummies (sector, country), per date. The residual is exactly orthogonal to every
  exposure in the weighted inner product.
* :func:`max_sharpe_sq`, :func:`marginal_sharpe` - the squared Sharpe ratio of the best combination of K return streams is ``mu' Sigma^(-1) mu``. Adding a stream raises it by exactly ``(alpha / sigma_eps)^2``, where
  ``alpha`` and ``sigma_eps`` are the intercept and residual standard deviation of a regression of the new stream on the existing ones (an algebraic identity of the sample moments, checked to 1e-10), so
  the *marginal* value of an alpha is its intercept against the others, not its stand-alone Sharpe ratio.
* :func:`incremental_ic` - the same idea for signals: the IC of the part of a new signal that the existing signals do not explain.
* :func:`redundancy_report` - pairwise signal correlation (mean of per-date rank correlations), variance inflation factors, clusters, and the effective number of distinct signals.
"""

from __future__ import annotations
from src.utils.numeric import checked_counts, MAX_COUNT

import numpy as np
import pandas as pd
from scipy import stats
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from ..models.regression import cross_sectional_ic


def _zs(v: np.ndarray) -> np.ndarray:
    s = v.std(axis=0)
    s = np.where(s > 0, s, np.nan)
    return (v - v.mean(axis=0)) / s


def orthogonalise(signals: dict[str, pd.DataFrame], method: str = "sequential", order: list[str] | None = None, min_assets: int = 8) -> dict[str, pd.DataFrame]:
    """Orthogonalise signals cross-sectionally, date by date, on the assets where all are present. Each date's columns are first demeaned and scaled to unit variance, so the result has zero mean and unit
    variance on each date and (after the procedure) zero sample correlation between signals. ``method``: ``sequential`` (Gram-Schmidt in ``order``) or ``symmetric`` (Lowdin). A date on which the signals
    are (nearly) collinear, or with fewer than ``min_assets`` assets, is left missing."""
    if method not in ("sequential", "symmetric"):
        raise ValueError("method must be 'sequential' or 'symmetric'")
    names = list(order) if order else list(signals)
    if set(names) != set(signals) or len(names) < 2:
        raise ValueError("need at least two signals, and `order` (if given) must list each exactly once")
    idx = signals[names[0]].index
    cols = signals[names[0]].columns
    arr = np.stack([signals[n].reindex(index=idx, columns=cols).to_numpy(dtype=float) for n in names], axis=2)      # T x N x K
    out = np.full_like(arr, np.nan)
    K = len(names)
    for t in range(arr.shape[0]):
        X = arr[t]
        ok = np.isfinite(X).all(axis=1)
        if ok.sum() < max(min_assets, K + 2):
            continue
        Z = _zs(X[ok])
        if not np.isfinite(Z).all():
            continue
        n = Z.shape[0]
        if method == "sequential":
            Q = np.zeros_like(Z)
            good = True
            for k in range(K):
                v = Z[:, k].copy()
                for j in range(k):
                    v -= (Q[:, j] @ v) / (Q[:, j] @ Q[:, j]) * Q[:, j]
                nv = np.sqrt(v @ v / n)
                if nv < 1e-8 * np.sqrt(Z[:, k] @ Z[:, k] / n):
                    good = False
                    break
                Q[:, k] = v / nv
            if not good:
                continue
        else:
            G = Z.T @ Z / n
            w, U = np.linalg.eigh(G)
            if w.min() < 1e-10:
                continue
            Q = Z @ (U @ np.diag(w ** -0.5) @ U.T)
        out[t][np.ix_(ok, np.arange(K))] = Q
    return {n: pd.DataFrame(out[:, :, k], index=idx, columns=cols) for k, n in enumerate(names)}


def _design(exposures: dict[str, pd.DataFrame], groups, t, cols) -> np.ndarray | None:
    parts = [e.loc[t].reindex(cols).to_numpy(dtype=float)[:, None] for e in exposures.values() if t in e.index]
    if len(parts) != len(exposures):
        return None
    D = np.hstack(parts) if parts else np.zeros((len(cols), 0))
    if groups is not None:
        g = groups.loc[t].reindex(cols) if isinstance(groups, pd.DataFrame) else groups.reindex(cols)
        lab = g.to_numpy()
        levels = [v for v in pd.unique(lab[pd.notna(lab)])]
        dum = np.column_stack([(lab == v).astype(float) for v in levels]) if levels else np.zeros((len(cols), 0))
        dum[pd.isna(lab)] = np.nan
        D = np.hstack([D, dum])
    return D


def neutralise(signal: pd.DataFrame, exposures: dict[str, pd.DataFrame] | None = None, groups: pd.DataFrame | pd.Series | None = None, weights: pd.DataFrame | None = None, intercept: bool = True,
               min_assets: int = 8) -> pd.DataFrame:
    """The date-by-date weighted least squares residual of ``signal`` on ``exposures`` (continuous panels), ``groups`` (labels: a dates x assets frame or a per-asset Series; one dummy per label, which spans the
    intercept) and an intercept. ``weights`` (non-negative, dates x assets) are the regression weights; the residual then has zero weighted covariance with every regressor. A date with fewer assets than
    regressors + 2 is left missing; a signal that is (numerically) a combination of the regressors leaves nothing and is also left missing, never rounding noise."""
    exposures = exposures or {}
    out = pd.DataFrame(np.nan, index=signal.index, columns=signal.columns)
    for t in signal.index:
        y = signal.loc[t].to_numpy(dtype=float)
        D = _design(exposures, groups, t, signal.columns)
        if D is None:
            continue
        if intercept and groups is None:
            D = np.hstack([np.ones((len(y), 1)), D])
        w = np.ones(len(y)) if weights is None else weights.loc[t].reindex(signal.columns).to_numpy(dtype=float)
        ok = np.isfinite(y) & np.isfinite(D).all(axis=1) & np.isfinite(w) & (w > 0)
        if ok.sum() < D.shape[1] + 2 or ok.sum() < min_assets:
            continue
        sw = np.sqrt(w[ok])
        beta, *_ = np.linalg.lstsq(D[ok] * sw[:, None], y[ok] * sw, rcond=None)
        res = y[ok] - D[ok] @ beta
        if y[ok].std() > 0 and np.sqrt(np.average(res ** 2, weights=w[ok])) < 1e-9 * np.sqrt(np.average((y[ok] - np.average(y[ok], weights=w[ok])) ** 2, weights=w[ok])):
            continue
        r = np.full(len(y), np.nan)
        r[ok] = res
        out.loc[t] = r
    return out


def max_sharpe_sq(R) -> float:
    """``mu' Sigma^(-1) mu`` of the columns of ``R`` (sample mean and ddof=1 covariance): the squared Sharpe ratio, per period, of the best combination."""
    X = np.asarray(R, dtype=float)
    X = X.reshape(len(X), -1)
    mu = X.mean(axis=0)
    S = np.atleast_2d(np.cov(X, rowvar=False, ddof=1))
    if S.shape[0] == 1:
        return float(mu[0] ** 2 / S[0, 0]) if S[0, 0] > 0 else float("nan")
    lam, V = np.linalg.eigh(S)                                           # eigen-solve on the span: a duplicated or collinear stream adds nothing and must not raise (a bare LinAlgError)
    keep = lam > 1e-12 * max(lam.max(), 0.0)
    if not keep.any():
        return float("nan")
    z = V[:, keep].T @ mu
    return float((z ** 2 / lam[keep]).sum())


@checked_counts(non_negative=('hac_lags',), whole=('hac_lags',))
@checked_counts(finite=('hac_lags',), maximum={'hac_lags': MAX_COUNT})
def marginal_sharpe(existing: pd.DataFrame, new: pd.Series, hac_lags: int = 0) -> dict:
    """What a new return stream adds to the best combination of the existing ones.

    ``alpha`` and ``sigma_eps`` come from the OLS regression of ``new`` on ``existing`` (with intercept); ``gain = (alpha / sigma_eps)^2`` is EXACTLY ``SR2(existing + new) - SR2(existing)`` for the in-sample
    best combinations (identity checked in the tests, with the ddof=1 residual variance ``RSS/(T-1)``). ``t`` is the intercept's t-statistic (HAC with ``hac_lags`` lags if positive); under normal iid
    returns ``F = t^2`` is the Gibbons-Ross-Shanken statistic for one test asset. ``standalone_sr2`` is the new stream's own squared Sharpe ratio and ``mean_explained_by_existing`` the share of its mean return that its exposures to the existing streams (``beta' mean``) account for; the rest is alpha."""
    both = pd.concat([existing, new.rename("__new__")], axis=1).dropna()
    X, y = both[list(existing.columns)].to_numpy(), both["__new__"].to_numpy()
    T = len(y)
    if T < existing.shape[1] + 10:
        raise ValueError("too few overlapping observations to regress the new stream on the existing ones")
    A = np.column_stack([np.ones(T), X])
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    e = y - A @ beta
    sig2 = float(e @ e / (T - 1))
    alpha = float(beta[0])
    ss_tot = float(((y - y.mean()) ** 2).sum())
    if ss_tot <= 0 or float(e @ e) <= 1e-12 * ss_tot:
        # the new stream is numerically an exact combination of the existing ones (and a constant): the residual is rounding noise, so alpha / sigma_eps is noise over noise
        sr2e = max_sharpe_sq(both[list(existing.columns)])
        return {"alpha_per_period": 0.0, "sigma_eps": float(np.sqrt(max(sig2, 0.0))), "gain_sr2": 0.0, "t": float("nan"), "p": float("nan"), "collinear": True,
                "note": "no marginal contribution: collinear (the new stream is, to rounding error, a combination of the existing streams and an intercept)", "standalone_sr2": float(y.mean() ** 2 / y.var(ddof=1)) if y.var(ddof=1) > 0 else float("nan"),
                "mean_explained_by_existing": 1.0, "betas": dict(zip(existing.columns, map(float, beta[1:]))), "sr2_existing": sr2e, "sr2_with_new": sr2e, "n": int(T)}
    gain = alpha ** 2 / sig2
    k = A.shape[1]
    XtXi = np.linalg.pinv(A.T @ A, hermitian=True)                      # pinv: duplicated existing books (rank-deficient design) must not raise; the intercept is estimable either way
    if hac_lags > 0:
        u = A * e[:, None]
        S = u.T @ u
        for j in range(1, hac_lags + 1):
            G = u[j:].T @ u[:-j]
            S += (1 - j / (hac_lags + 1.0)) * (G + G.T)
        cov = XtXi @ S @ XtXi
    else:
        cov = XtXi * float(e @ e / (T - k))
    t = alpha / float(np.sqrt(cov[0, 0]))
    sr2_new = float(y.mean() ** 2 / y.var(ddof=1))
    return {"alpha_per_period": alpha, "sigma_eps": float(np.sqrt(sig2)), "gain_sr2": float(gain), "t": float(t), "p": float(2 * stats.t.sf(abs(t), T - k)), "standalone_sr2": sr2_new,
            "mean_explained_by_existing": float((X.mean(axis=0) @ beta[1:]) / y.mean()) if y.mean() != 0 else float("nan"), "betas": dict(zip(existing.columns, map(float, beta[1:]))), "sr2_existing": max_sharpe_sq(both[list(existing.columns)]),
            "sr2_with_new": max_sharpe_sq(both), "n": int(T), "collinear": False}


def leave_one_out(R: pd.DataFrame) -> pd.DataFrame:
    """For each stream, the squared Sharpe ratio of the best combination of all streams and of all but that one, and the loss from dropping it (its marginal contribution to the set)."""
    R = R.dropna()
    total = max_sharpe_sq(R)
    rows = {}
    for c in R.columns:
        rest = R.drop(columns=c)
        rows[c] = {"standalone_sr2": float(R[c].mean() ** 2 / R[c].var(ddof=1)), "sr2_without": max_sharpe_sq(rest) if rest.shape[1] else 0.0}
        rows[c]["marginal_sr2"] = total - rows[c]["sr2_without"]
    out = pd.DataFrame(rows).T
    out.attrs["sr2_all"] = total
    return out


def incremental_ic(new: pd.DataFrame, existing: dict[str, pd.DataFrame], forward: pd.DataFrame, min_assets: int = 8, horizon: int = 1) -> dict:
    """The rank IC of ``new`` before and after the part explained by ``existing`` signals (cross-sectional OLS, date by date) is removed, with HAC t for both, the share of the IC kept, and the mean
    cross-sectional correlation of ``new`` with the existing set (the multiple R)."""
    from .signal_eval import hac_mean

    resid = neutralise(new, existing, min_assets=min_assets)
    full = cross_sectional_ic(new, forward, "spearman", min_assets).dropna()
    left = cross_sectional_ic(resid, forward, "spearman", min_assets).dropna()
    lags = max(int(horizon) - 1, 0)
    a, b = hac_mean(full.to_numpy(), lags), hac_mean(left.to_numpy(), lags)
    r2 = []
    for t in new.index[:: max(len(new) // 200, 1)]:
        y = new.loc[t].to_numpy(dtype=float)
        D = _design(existing, None, t, new.columns)
        if D is None:
            continue
        ok = np.isfinite(y) & np.isfinite(D).all(axis=1)
        if ok.sum() > D.shape[1] + 3:
            A = np.column_stack([np.ones(ok.sum()), D[ok]])
            res = y[ok] - A @ np.linalg.lstsq(A, y[ok], rcond=None)[0]
            r2.append(1 - res.var() / y[ok].var() if y[ok].var() > 0 else np.nan)
    return {"ic_before": a, "ic_after": b, "share_kept": float(b["mean"] / a["mean"]) if a["mean"] else float("nan"), "mean_r2_on_existing": float(np.nanmean(r2)) if r2 else float("nan")}


@checked_counts(positive=('step',), whole=('step',))
def mean_signal_correlation(signals: dict[str, pd.DataFrame], method: str = "spearman", step: int = 5) -> pd.DataFrame:
    """The mean over dates (every ``step``-th) of the cross-sectional correlation matrix of the signals."""
    names = list(signals)
    idx = signals[names[0]].index
    mats = []
    for t in idx[::step]:
        M = pd.DataFrame({n: signals[n].loc[t] for n in names}).dropna()
        if len(M) >= 8:
            mats.append(M.corr(method=method).to_numpy())
    if not mats:
        raise ValueError("no date has enough assets for a signal correlation")
    return pd.DataFrame(np.nanmean(np.stack(mats), axis=0), index=names, columns=names)


def redundancy_report(signals: dict[str, pd.DataFrame], threshold: float = 0.7, method: str = "spearman") -> dict:
    """Which signals say the same thing. ``corr``: mean cross-sectional correlation; ``vif``: the diagonal of the inverse correlation matrix (``1/(1-R_k^2)``, R_k the multiple correlation of signal k with the
    rest); ``clusters``: average-linkage clusters of the distance ``1 - |corr|`` cut at ``1 - threshold``; ``effective_number``: ``K^2 / sum_ij corr_ij`` (equal-weight diversification) AFTER sign alignment: the sign of a signal is arbitrary, so a signal and its negative are the same information. Signals joined by a correlation of absolute value at least ``threshold`` (the pairs the clustering
    treats as one) are given the same sign (breadth-first over those pairs; ``sign_flipped`` lists the flipped ones), then the sum is taken; with no negative strong pair nothing is flipped and the plain formula results. Small noise correlations are never touched. It then agrees with ``clusters``/``redundant`` and the
    participation ratio of the eigenvalues; ``redundant``: signals that are not the first of a cluster of more than one."""
    C = mean_signal_correlation(signals, method)
    names = list(C.index)
    A = C.to_numpy()
    K = len(names)
    try:
        vif = np.diag(np.linalg.inv(A))
    except np.linalg.LinAlgError:
        vif = np.full(K, np.inf)
    D = 1 - np.abs(A)
    np.fill_diagonal(D, 0.0)
    D = 0.5 * (D + D.T)
    lab = fcluster(linkage(squareform(D, checks=False), "average"), t=1 - threshold, criterion="distance") if K > 1 else np.array([1])
    clusters: dict[int, list[str]] = {}
    for n, c in zip(names, lab):
        clusters.setdefault(int(c), []).append(n)
    sgn = np.ones(K)                                                         # sign alignment over strongly correlated pairs (|C| >= threshold)
    seen = np.zeros(K, bool)
    for i0 in range(K):
        if seen[i0]:
            continue
        seen[i0], queue = True, [i0]
        while queue:
            i = queue.pop()
            for j in range(K):
                if not seen[j] and abs(A[i, j]) >= threshold:
                    sgn[j] = sgn[i] * (1.0 if A[i, j] >= 0 else -1.0)
                    seen[j] = True
                    queue.append(j)
    Aal = A * np.outer(sgn, sgn)
    if Aal.sum() < K:                                                        # the equal-weight number K^2/sum would exceed K: signs are arbitrary at any correlation, so flip greedily while that raises s'Cs (a local optimum has sum >= K)
        improved = True
        while improved:
            improved = False
            for i in range(K):
                if float(sum(Aal[i, j] for j in range(K) if j != i)) < 0.0:
                    sgn[i] *= -1.0
                    Aal = A * np.outer(sgn, sgn)
                    improved = True
    ev = np.clip(np.linalg.eigvalsh(A), 0, None)
    redundant = [n for g in clusters.values() for n in g[1:]]
    return {"corr": C, "vif": pd.Series(vif, index=names), "clusters": list(clusters.values()), "effective_number": float(K ** 2 / Aal.sum()) if Aal.sum() > 0 else float("nan"), "sign_flipped": [n for n, s_ in zip(names, sgn) if s_ < 0],
            "participation_ratio": float(ev.sum() ** 2 / (ev ** 2).sum()), "redundant": redundant, "threshold": float(threshold), "n_signals": int(K)}
