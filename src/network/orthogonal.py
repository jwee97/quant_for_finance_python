"""Network alpha orthogonalisation and incremental-alpha tests (MASTER_SPEC 7: network alpha orthogonalisation).

``orthogonalise_signal`` removes, date by date, the cross-sectional projection of a network signal on controls known on that date: factor exposures (betas, sector dummies), a PCA-residual baseline signal,
centrality or any other characteristic. The remainder ``u_t = s_t - Z_t (Z_t'Z_t)^+ Z_t' s_t`` satisfies ``Z_t'u_t = 0`` exactly (tested) and is what the network adds beyond the controls. The R^2 of the
projection says how much of the signal the controls already contained. Orthogonality is a statement about the cross-section of one date, not about returns: a strategy built on ``u`` can still load on
factors through its realised exposures (``factor_neutrality`` in ``compare`` measures that).

``incremental_alpha`` regresses a candidate return stream on benchmark streams: ``r_t = a + b' f_t + e_t`` with Newey-West (HAC) standard errors; ``a`` is the return the benchmarks do not explain. A
significant ``a`` is evidence of incremental alpha only under the usual caveats (linear spanning, the right benchmarks, the multiplicity of candidates tried, in-sample selection of the candidate);
it is a prediction/association statement, never causation.
"""

from __future__ import annotations

from src.utils.numeric import checked_counts

import numpy as np
import pandas as pd

from .graphs import GraphError

ANN = 252.0


def orthogonalise_signal(signal: pd.DataFrame, controls: list | None = None, exposures=None, intercept: bool = True, min_assets: int = 5) -> dict:
    """Residual of ``signal`` (dates x assets) after a cross-sectional least-squares projection on the controls of each date.

    ``controls``: DataFrames shaped like ``signal`` (e.g. a baseline signal, centrality). ``exposures``: a static ``assets x K`` DataFrame or ``{date: assets x K}``. ``intercept`` adds a column of ones
    (so the remainder has zero cross-sectional mean). Assets with a missing signal or control on a date are dropped from that date's fit and get NaN."""
    controls = controls or []
    for c in controls:
        if not isinstance(c, pd.DataFrame):
            raise GraphError("each control must be a DataFrame shaped like the signal")
    out = pd.DataFrame(np.nan, index=signal.index, columns=signal.columns)
    r2 = pd.Series(np.nan, index=signal.index)
    betas: dict = {}
    cc = [c.reindex(index=signal.index, columns=signal.columns) for c in controls]
    for t, d in enumerate(signal.index):
        cols = [c.iloc[t].to_numpy(float) for c in cc]
        if exposures is not None:
            X = exposures.get(d) if isinstance(exposures, dict) else exposures
            if X is None:
                continue
            cols += list(X.reindex(signal.columns).to_numpy(float).T)
        s = signal.iloc[t].to_numpy(float)
        Z = np.column_stack(([np.ones(len(s))] if intercept else []) + cols) if (cols or intercept) else np.zeros((len(s), 0))
        ok = np.isfinite(s) & (np.isfinite(Z).all(axis=1) if Z.shape[1] else True)
        if ok.sum() < max(min_assets, Z.shape[1] + 2):
            continue
        if Z.shape[1] == 0:
            out.iloc[t] = np.where(ok, s, np.nan)
            continue
        b = np.linalg.lstsq(Z[ok], s[ok], rcond=None)[0]
        u = np.full(len(s), np.nan)
        u[ok] = s[ok] - Z[ok] @ b
        out.iloc[t] = u
        tot = float(np.sum((s[ok] - s[ok].mean()) ** 2))
        r2.iloc[t] = 1.0 - float(np.sum(u[ok] ** 2)) / tot if tot > 0 else np.nan
        betas[d] = b
    return {"orthogonal": out, "r2": r2, "betas": betas, "mean_r2": float(r2.mean()) if r2.notna().any() else float("nan")}


@checked_counts(non_negative=('lag',), whole=('lag',))
def newey_west_se(X: np.ndarray, resid: np.ndarray, lag: int) -> np.ndarray:
    """Newey-West (Bartlett) covariance of OLS coefficients, returned as standard errors."""
    n, k = X.shape
    xu = X * resid[:, None]
    S = xu.T @ xu / n
    for l in range(1, lag + 1):
        G = xu[l:].T @ xu[:-l] / n
        S += (1.0 - l / (lag + 1.0)) * (G + G.T)
    XtXi = np.linalg.inv(X.T @ X / n)
    return np.sqrt(np.diag(XtXi @ S @ XtXi / n))


@checked_counts(non_negative=('lag',))
def incremental_alpha(stream: pd.Series, benchmarks: pd.DataFrame | None = None, lag: int | None = None) -> dict:
    """Intercept (per period and annualised) of ``stream`` on ``benchmarks`` with HAC standard errors; with no benchmarks it is the mean return test. ``p_value`` is two-sided normal."""
    from scipy import stats as sps

    y = stream.dropna()
    X = np.ones((len(y), 1))
    names = ["alpha"]
    if benchmarks is not None and benchmarks.shape[1]:
        b = benchmarks.reindex(y.index)
        keep = b.notna().all(axis=1)
        y, b = y[keep], b[keep]
        X = np.column_stack([np.ones(len(y)), b.to_numpy(float)])
        names += list(b.columns)
    n = len(y)
    if n < 30 or n <= X.shape[1] + 5:
        raise GraphError("too few observations for the regression")
    lag = int(lag if lag is not None else max(1, round(n ** (1 / 3))))
    coef = np.linalg.lstsq(X, y.to_numpy(float), rcond=None)[0]
    resid = y.to_numpy(float) - X @ coef
    se = newey_west_se(X, resid, lag)
    t = coef / se
    p = 2.0 * sps.norm.sf(np.abs(t))
    tot = float(np.sum((y.to_numpy() - y.mean()) ** 2))
    return {"alpha": float(coef[0]), "alpha_annualised": float(coef[0] * ANN), "t": float(t[0]), "p_value": float(p[0]), "se": float(se[0]), "n": n, "hac_lag": lag,
            "betas": {k: float(v) for k, v in zip(names[1:], coef[1:])}, "beta_t": {k: float(v) for k, v in zip(names[1:], t[1:])}, "r2": float(1 - resid @ resid / tot) if tot > 0 else float("nan"),
            "note": "association with the stated benchmarks only; p-values are not adjusted for the number of candidates tried"}
