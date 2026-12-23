"""Rolling, point-in-time factor residualisation (MASTER_SPEC 7: rolling factor residualisation; cross-sectional and time-series factor models).

Three families, all producing *residual returns* ``e_{i,t} = r_{i,t} - (fitted common part)`` that the network modules turn into graphs and signals:

``rolling_ts_residuals``     time-series factor model ``r_{i,t} = a_i + b_i' f_t + e_{i,t}``. The coefficients used on date ``t`` are estimated on the ``window`` rows strictly BEFORE the block
                             that contains ``t`` (the block is ``step`` rows long; ``step = 1`` refits every day), so ``e_t`` uses ``r_t, f_t`` (known at the close of ``t``) and nothing later. Estimators:
                             ``ols``; ``ridge`` (penalty ``lambda * n * var(f_k)`` on each slope); ``shrink`` (a fixed weight ``w`` towards the cross-sectional mean slope, Blume-type);
                             ``vasicek`` (Bayesian shrinkage with a weight per asset and factor, ``se_ik^2 / (se_ik^2 + tau_k^2)``, ``tau_k^2`` = cross-sectional variance of the slopes minus their mean squared error).
``cross_sectional_residuals`` the cross-sectional model of one date: ``r_t = X_t g_t + e_t`` with exposures ``X_t`` KNOWN BEFORE ``t`` (sector dummies, lagged characteristics, betas estimated on earlier data),
                             estimated by (weighted, optionally ridge) least squares across assets on each date, Fama-MacBeth style. The residual of date ``t`` is orthogonal to the exposures on that date by construction.
``rolling_pca_residuals``    statistical factors: the leading eigenvectors of the correlation matrix of the previous ``window`` rows (``k`` fixed, or chosen by Bai-Ng / Marchenko-Pastur on that window),
                             projected out of the standardised returns of the following block (Avellaneda and Lee 2010). It reproduces ``signals.pca_strategy.rolling_residuals`` exactly when the blocks agree
                             (tested), and adds ``step = 1``, loadings output and a data-driven ``k``.

Honest limits: a residual is only as good as the factor model. Betas are estimated with error (the ``shrink`` / ``vasicek`` options reduce it, they do not remove it); a time-varying exposure within a block
is not tracked; the PCA factors are rotated and relabelled from block to block. Residuals contain whatever the model leaves out, including genuine alpha and common shocks the factors do not span.
"""

from __future__ import annotations
from src.utils.numeric import checked_counts

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

ESTIMATORS = ("ols", "ridge", "shrink", "vasicek")


class FactorModelError(ValueError):
    """An input the factor models cannot use."""


@dataclass
class TsResult:
    residuals: pd.DataFrame
    fit_positions: list                                     # row positions at which a block's coefficients were fitted (the first row of each block)
    coefficients: np.ndarray                                # (n_blocks, K + 1, N): intercept first
    factor_names: list
    assets: list
    window: int
    step: int
    estimator: str
    info: dict = field(default_factory=dict)

    def betas_at(self, position: int) -> pd.DataFrame:
        """The slopes in force at row ``position`` (assets x factors)."""
        b = max(i for i, p in enumerate(self.fit_positions) if p <= position)
        return pd.DataFrame(self.coefficients[b, 1:, :].T, index=self.assets, columns=self.factor_names)

    def exposures(self) -> dict:
        """``{date: assets x factors}`` for the dates with a residual, usable as the exposures of ``cross_sectional_residuals``."""
        idx = self.residuals.index
        first = self.fit_positions[0]
        pos = np.asarray(self.fit_positions)
        block = np.searchsorted(pos, np.arange(first, len(idx)), side="right") - 1                       # the block whose coefficients are in force on each row
        frames = {b: pd.DataFrame(self.coefficients[b, 1:, :].T, index=self.assets, columns=self.factor_names) for b in np.unique(block)}
        return {idx[first + k]: frames[b] for k, b in enumerate(block)}


def _frame(x, name: str) -> pd.DataFrame:
    if isinstance(x, pd.Series):
        x = x.to_frame()
    if not isinstance(x, pd.DataFrame):
        raise FactorModelError(f"{name} must be a DataFrame")
    if not x.index.is_monotonic_increasing or x.index.has_duplicates:
        raise FactorModelError(f"the index of {name} must be strictly increasing: point in time is defined by row order, and an unsorted or duplicated index would silently redefine 'before' and 'after'")
    return x.astype(float)


def _solve(Xw: np.ndarray, Yw: np.ndarray, ridge: float) -> np.ndarray:
    """OLS / ridge for ``Y = X B`` with the intercept in column 0 (unpenalised); ridge penalty ``ridge * n * var(f_k)`` on the slopes."""
    n = len(Xw)
    G = Xw.T @ Xw
    if ridge > 0.0:
        pen = np.zeros(G.shape[0])
        pen[1:] = ridge * n * Xw[:, 1:].var(axis=0)
        G = G + np.diag(pen)
    return np.linalg.lstsq(G, Xw.T @ Yw, rcond=None)[0]


def _shrink_slopes(B: np.ndarray, Xw: np.ndarray, Yw: np.ndarray, estimator: str, w: float) -> np.ndarray:
    """Shrink the slope rows of ``B`` (``(K + 1) x N``) across assets; the intercept is then refitted so the window residual keeps a zero mean."""
    slopes = B[1:]
    if estimator == "shrink":
        weight = np.full_like(slopes, float(w))
    else:                                                                                   # vasicek
        n, p = Xw.shape
        resid = Yw - Xw @ B
        s2 = (resid ** 2).sum(axis=0) / max(n - p, 1)                                      # per asset
        inv = np.linalg.pinv(Xw.T @ Xw)
        se2 = np.outer(np.diag(inv)[1:], s2)                                               # (K, N)
        tau2 = np.maximum(slopes.var(axis=1, ddof=1) - se2.mean(axis=1), 1e-12) if slopes.shape[1] > 1 else np.full(slopes.shape[0], 1e-12)
        weight = se2 / (se2 + tau2[:, None])
    target = slopes.mean(axis=1, keepdims=True)
    new = (1.0 - weight) * slopes + weight * target
    fm, ym = Xw[:, 1:].mean(axis=0), Yw.mean(axis=0)
    out = np.empty_like(B)
    out[1:] = new
    out[0] = ym - fm @ new
    return out


def _fit_block(Yw: np.ndarray, Fw: np.ndarray, estimator: str, ridge: float, shrink: float, min_obs: int) -> tuple[np.ndarray, np.ndarray]:
    """Coefficients ``(K + 1, N)`` for a window; assets with fewer than ``min_obs`` jointly finite rows are NaN. Assets with the same missing pattern are fitted together."""
    n, N = Yw.shape
    K = Fw.shape[1]
    B = np.full((K + 1, N), np.nan)
    ok_f = np.isfinite(Fw).all(axis=1)
    mask = np.isfinite(Yw) & ok_f[:, None]
    if mask.all() and n >= max(min_obs, K + 3):                                              # the usual case: nothing missing, one group
        X = np.column_stack([np.ones(n), Fw])
        Bg = _solve(X, Yw, ridge if estimator == "ridge" else 0.0)
        if estimator in ("shrink", "vasicek") and N >= 3:
            Bg = _shrink_slopes(Bg, X, Yw, estimator, shrink)
        return Bg, np.isfinite(Bg).all(axis=0)
    patterns, inverse = np.unique(mask, axis=1, return_inverse=True)
    inverse = np.asarray(inverse).reshape(-1)
    for g in range(patterns.shape[1]):
        cols = np.flatnonzero(inverse == g)
        rows = patterns[:, g]
        if rows.sum() < max(min_obs, K + 3):
            continue
        X = np.column_stack([np.ones(rows.sum()), Fw[rows]])
        Y = Yw[np.ix_(rows, cols)]
        Bg = _solve(X, Y, ridge if estimator == "ridge" else 0.0)
        if estimator in ("shrink", "vasicek") and len(cols) >= 3:
            Bg = _shrink_slopes(Bg, X, Y, estimator, shrink)
        B[:, cols] = Bg
    return B, np.isfinite(B).all(axis=0)


@checked_counts(non_negative=('min_obs',), whole=('min_obs',))
def rolling_ts_residuals(returns: pd.DataFrame, factors: pd.DataFrame, window: int = 252, step: int = 21, estimator: str = "ols", ridge: float = 0.0, shrink: float = 0.5, min_obs: int = 60,
                          loo_column: str | None = None) -> TsResult:
    """Time-series factor residuals, coefficients from the ``window`` rows before each block of ``step`` rows (see the module docstring). ``returns`` and ``factors`` are aligned on the returns' index
    (a factor missing on a date makes that date's residual NaN).
    ``loo_column``: name of a factor column that is the equal-weight mean of ``returns``. For each asset that column is replaced by the mean of the OTHER assets. Without this, regressing every asset on the
    mean of the universe makes the residuals sum to exactly zero on every date (``sum_i beta_i = N`` for OLS), so their correlation matrix is singular and partial correlations are meaningless. Residual of ``(i, t)``: ``r_{i,t} - a_i - b_i' f_t`` with ``(a_i, b_i)`` from rows ``[s - window, s)``, ``s`` the first row of the block of ``t``."""
    if estimator not in ESTIMATORS:
        raise FactorModelError(f"estimator must be one of {ESTIMATORS}")
    R = _frame(returns, "returns")
    F = _frame(factors, "factors").reindex(R.index)
    if not (isinstance(window, (int, np.integer)) and window >= 20 and isinstance(step, (int, np.integer)) and step >= 1):
        raise FactorModelError("window must be an integer >= 20 and step an integer >= 1")
    if len(R) < window + 1:
        raise FactorModelError(f"{len(R)} rows are too few for a window of {window}")
    if F.shape[1] < 1 or F.shape[1] >= window // 3:
        raise FactorModelError("between 1 factor and window/3 factors are needed")
    if ridge < 0 or not 0.0 <= shrink <= 1.0:
        raise FactorModelError("ridge >= 0 and 0 <= shrink <= 1")
    y, f = R.to_numpy(), F.to_numpy()
    n, N = y.shape
    K = f.shape[1]
    res = np.full((n, N), np.nan)
    starts, coefs = [], []
    loo = None
    if loo_column is not None:
        if estimator in ("shrink", "vasicek"):
            raise FactorModelError("cross-asset shrinkage needs the same factors for every asset: it cannot be combined with a leave-one-out market column")
        if loo_column not in F.columns:
            raise FactorModelError(f"loo_column {loo_column!r} is not a factor column")
        k0 = list(F.columns).index(loo_column)
        tot, cnt = np.nansum(y, axis=1), np.isfinite(y).sum(axis=1).astype(float)
        if not np.allclose(f[:, k0], np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan), atol=1e-12, equal_nan=True):
            raise FactorModelError(f"the factor {loo_column!r} must be the equal-weight mean of the returns to be replaced by a leave-one-out mean")
        fin = np.isfinite(y)
        fjs = []                                                                          # the factor matrix of each asset: column k0 is the mean of the OTHER assets (built once, not per block)
        for j in range(N):
            fj = f.copy()
            own = np.where(fin[:, j], y[:, j], 0.0)
            left = cnt - fin[:, j]
            fj[:, k0] = np.where(left > 0, (tot - own) / np.maximum(left, 1), np.nan)
            fjs.append(fj)
        loo = (k0, tot, cnt, fjs)
    for s in range(window, n, step):
        e = min(s + step, n)
        if loo is None:
            B, ok = _fit_block(y[s - window:s], f[s - window:s], estimator, ridge, shrink, min_obs)
            X = np.column_stack([np.ones(e - s), f[s:e]])
            res[s:e] = y[s:e] - X @ B
        else:
            B = np.full((K + 1, N), np.nan)
            for j in range(N):
                fj = loo[3][j]
                Bj, _ = _fit_block(y[s - window:s, j:j + 1], fj[s - window:s], estimator, ridge, shrink, min_obs)
                B[:, j] = Bj[:, 0]
                res[s:e, j] = y[s:e, j] - np.column_stack([np.ones(e - s), fj[s:e]]) @ Bj[:, 0]
        starts.append(s)
        coefs.append(B)
    return TsResult(pd.DataFrame(res, index=R.index, columns=R.columns), starts, np.array(coefs), list(F.columns), list(R.columns), int(window), int(step), estimator,
                    {"n_factors": K, "ridge": ridge, "shrink": shrink, "convention": "coefficients from the window strictly before each block; residual of t uses r_t and f_t only"})


@dataclass
class CsResult:
    residuals: pd.DataFrame
    factor_returns: pd.DataFrame
    r2: pd.Series
    info: dict = field(default_factory=dict)


def group_dummies(labels: dict | pd.Series, assets: list | None = None) -> pd.DataFrame:
    """Sector / industry / asset-class membership as a 0/1 matrix (assets x groups). An asset without a label has an all-zero row (and is dropped by the cross-sectional fit), never a guessed group."""
    s = pd.Series(labels)
    if assets is not None:
        s = s.reindex(assets)
    d = pd.get_dummies(s, dtype=float)
    d[s.isna().to_numpy()] = 0.0
    return d


def cross_sectional_residuals(returns: pd.DataFrame, exposures, weights: pd.DataFrame | None = None, ridge: float = 0.0, intercept: bool = False, min_assets: int | None = None,
                              skip_zero_rows: bool = True) -> CsResult:
    """Date-by-date cross-sectional regression ``r_t = X_t g_t + e_t`` (Fama-MacBeth step).

    ``exposures``: a static DataFrame (assets x K, known before the sample, e.g. group dummies) or ``{date: DataFrame}`` (e.g. ``TsResult.exposures()``: betas estimated before each date). A date missing from
    the dict has no residual. Assets with a non-finite return or exposure on a date are left out of that date's regression and get a NaN residual. ``weights`` (dates x assets, positive) gives weighted
    least squares; an asset whose exposure row is all zero (an unlabelled asset in ``group_dummies``) is left out unless ``skip_zero_rows`` is False; ``ridge`` adds ``ridge * n_assets * I`` to ``X'WX`` (``0`` = plain least squares via the pseudo-inverse, which handles collinear dummies). With ``intercept`` a column of ones is added.
    The residual of each date satisfies ``X' W e = 0`` (tested)."""
    R = _frame(returns, "returns")
    if isinstance(exposures, pd.DataFrame):
        static = exposures.reindex(R.columns)
        get = lambda d: static
    elif isinstance(exposures, dict):
        get = lambda d: exposures.get(d)
    else:
        raise FactorModelError("exposures must be a DataFrame or a {date: DataFrame} dict")
    res = pd.DataFrame(np.nan, index=R.index, columns=R.columns)
    gcols: list = []
    gret, r2 = {}, {}
    for t, d in enumerate(R.index):
        X = get(d)
        if X is None:
            continue
        X = X.reindex(R.columns)
        r = R.iloc[t].to_numpy()
        Xv = X.to_numpy(dtype=float)
        ok = np.isfinite(r) & np.isfinite(Xv).all(axis=1)
        if skip_zero_rows:
            ok &= ~(np.nan_to_num(Xv) == 0).all(axis=1)
        if intercept:
            Xv = np.column_stack([np.ones(len(r)), Xv])
        p = Xv.shape[1]
        need = min_assets if min_assets is not None else p + 2
        if ok.sum() < max(need, p + 1):
            continue
        w = np.ones(ok.sum()) if weights is None else weights.reindex(index=[d], columns=R.columns).to_numpy()[0][ok]
        if np.any(~np.isfinite(w)) or np.any(w <= 0):
            raise FactorModelError("weights must be positive and finite")
        Xo, ro = Xv[ok], r[ok]
        A = Xo.T @ (Xo * w[:, None])
        if ridge > 0:
            A = A + ridge * ok.sum() * np.eye(p)
        g = np.linalg.pinv(A) @ (Xo.T @ (w * ro))
        e = ro - Xo @ g
        row = np.full(len(r), np.nan)
        row[ok] = e
        res.iloc[t] = row
        names = (["intercept"] if intercept else []) + list(X.columns)
        if not gcols:
            gcols = names
        gret[d] = dict(zip(names, g))
        tot = float(np.sum(w * (ro - np.average(ro, weights=w)) ** 2))
        r2[d] = 1.0 - float(np.sum(w * e ** 2)) / tot if tot > 0 else np.nan
    return CsResult(res, pd.DataFrame.from_dict(gret, orient="index").reindex(columns=gcols) if gret else pd.DataFrame(columns=gcols), pd.Series(r2, dtype=float),
                    {"convention": "exposures known before each date; residual of date t uses the cross-section of date t only", "ridge": ridge, "intercept": intercept})


@dataclass
class PcaResult:
    residuals: pd.DataFrame
    k_used: pd.Series                                       # per block start date
    loadings: dict                                          # block start position -> (assets_used, N x k) eigenvectors of the window correlation matrix
    info: dict = field(default_factory=dict)


def _choose_k(window: np.ndarray, k) -> int:
    from ..portfolio import cov_advanced as ca

    if isinstance(k, (int, np.integer)):
        return int(k)
    if k == "bai_ng":
        return max(1, int(ca.bai_ng_number_of_factors(window, kmax=min(10, window.shape[1] - 2))["k"]))
    if k == "mp":
        lam = np.sort(np.linalg.eigvalsh(np.corrcoef(window, rowvar=False)))[::-1]
        _, kk = ca.fit_noise_variance(np.clip(lam, 0, None), window.shape[1] / (len(window) - 1))
        return max(1, int(kk))
    raise FactorModelError("k must be an integer, 'bai_ng' or 'mp'")


@checked_counts(positive=('window', 'step', 'min_assets'), whole=('window', 'step', 'min_assets'))
def rolling_pca_residuals(returns: pd.DataFrame, k=3, window: int = 252, step: int = 21, min_assets: int = 5) -> PcaResult:
    """PCA residuals (Avellaneda-Lee construction). For each block of ``step`` rows starting at ``s`` the window ``[s - window, s)`` gives mean, standard deviation and the leading ``k`` eigenvectors ``V`` of
    the correlation matrix; the block's standardised returns ``z = (r - mean) / sd`` lose their projection, ``z - V V' z``, and are rescaled by ``sd``. Assets with a missing value in the window are
    left out of that block (NaN residual). ``k`` is an integer, ``'bai_ng'`` or ``'mp'`` (chosen on the window only)."""
    R = _frame(returns, "returns")
    n, N = R.shape
    if window < 30 or step < 1 or n <= window:
        raise FactorModelError("window >= 30, step >= 1 and more rows than the window are needed")
    y = R.to_numpy()
    res = np.full((n, N), np.nan)
    ks, loads = {}, {}
    for s in range(window, n, step):
        w = y[s - window:s]
        good = np.isfinite(w).all(axis=0)
        if good.sum() < max(min_assets, 3):
            continue
        wg = w[:, good]
        mu, sd = wg.mean(axis=0), wg.std(axis=0, ddof=1)
        keep = sd > 0
        if keep.sum() < max(min_assets, 3):
            continue
        cols = np.flatnonzero(good)[keep]
        wg, mu, sd = wg[:, keep], mu[keep], sd[keep]
        kk = min(_choose_k(wg, k), len(cols) - 1)
        vals, vecs = np.linalg.eigh(np.corrcoef(wg, rowvar=False))
        V = vecs[:, np.argsort(vals)[::-1][:kk]]
        e = min(s + step, n)
        z = (y[s:e][:, cols] - mu) / sd
        res[s:e, cols] = (z - (z @ V) @ V.T) * sd
        ks[R.index[s]] = kk
        loads[s] = ([R.columns[c] for c in cols], V)
    return PcaResult(pd.DataFrame(res, index=R.index, columns=R.columns), pd.Series(ks, dtype=float), loads,
                     {"k": k if not isinstance(k, (int, np.integer)) else int(k), "window": window, "step": step, "reference": "Avellaneda and Lee (2010), Quantitative Finance 10(7):761-782"})


@checked_counts(positive=('horizon',), whole=('horizon',))
def cumulative_residual(residuals: pd.DataFrame, horizon: int = 21) -> pd.DataFrame:
    """Rolling sum of residual returns over ``horizon`` rows (the 'drift away from the factor-implied path'); a date needs all of its ``horizon`` residuals."""
    return residuals.rolling(horizon, min_periods=horizon).sum()
