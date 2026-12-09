"""Factor loadings for the factor-exposure constraints (MASTER_SPEC section 18), estimated from past data only.

A factor-exposure band ``lo <= sum_i B_ik w_i <= hi`` needs a loading ``B_ik`` of every asset on every factor. Here the loadings are the slopes of the asset's daily EXCESS return (return minus the risk-free rate of
the factor file) on the chosen factors, by ordinary least squares with an intercept, over the rows of the estimation WINDOW only. Nothing after the window's last row enters: a test rewrites every later return and
factor value and the loadings must not move. The factors are the Kenneth French daily factors cached in ``data/raw/factors`` (Mkt-RF, SMB, HML, RMW, CMA from the five-factor file and Mom from the momentum file),
loaded by :func:`src.data.factors.load_factors`.

A loading is a regression slope: an *association* over the window, not a causal exposure, it is estimated with error (the standard errors are returned) and it drifts (the bundled assets are ETFs whose holdings
change). A band on the book's loading therefore constrains the *estimated* exposure, and the realised exposure differs by the estimation error, which grows with the number of factors and shrinks with the window.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from ...data.factors import load_factors

FACTOR_NAMES = ("Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom")
FACTOR_DIR = Path(__file__).resolve().parents[3] / "data" / "raw" / "factors"


@lru_cache(maxsize=2)
def french_factors(directory: str = str(FACTOR_DIR)) -> pd.DataFrame:
    """The cached daily factors as decimal returns (Mkt-RF, SMB, HML, RMW, CMA, RF, Mom), indexed by date."""
    return load_factors(directory)


def estimate_loadings(returns: pd.DataFrame, factors: pd.DataFrame, names, min_rows: int = 120) -> dict:
    """OLS loadings of ``returns - RF`` on ``factors[names]`` over the dates the two frames share. Returns the loadings (assets x factors), their standard errors (classical), the R-squared of each asset and the
    number of rows used. Raises ``ValueError`` when fewer than ``min_rows`` dates overlap or a factor is unknown."""
    names = list(names)
    bad = [n for n in names if n not in FACTOR_NAMES]
    if bad or not names or len(set(names)) != len(names):
        raise ValueError(f"factors must be distinct names from {list(FACTOR_NAMES)}")
    idx = returns.index.intersection(factors.index)
    if len(idx) < min_rows:
        raise ValueError(f"only {len(idx)} dates are shared by the returns and the factor file (at least {min_rows} are needed)")
    R = returns.loc[idx]
    F = factors.loc[idx]
    y = R.sub(F["RF"], axis=0).to_numpy(dtype=float)
    X = np.column_stack([np.ones(len(idx)), F[names].to_numpy(dtype=float)])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = len(idx) - X.shape[1]
    s2 = (resid ** 2).sum(axis=0) / dof
    cov_x = np.linalg.inv(X.T @ X)
    se = np.sqrt(np.outer(np.diag(cov_x)[1:], s2)).T
    tot = ((y - y.mean(axis=0)) ** 2).sum(axis=0)
    r2 = 1.0 - (resid ** 2).sum(axis=0) / tot
    return {"loadings": pd.DataFrame(beta[1:].T, index=returns.columns, columns=names), "std_errors": pd.DataFrame(se, index=returns.columns, columns=names), "r2": pd.Series(r2, index=returns.columns),
            "n_rows": int(len(idx)), "first": str(idx[0].date()) if hasattr(idx[0], "date") else str(idx[0]), "last": str(idx[-1].date()) if hasattr(idx[-1], "date") else str(idx[-1])}
