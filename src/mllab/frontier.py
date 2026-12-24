"""Complexity frontiers (MASTER_SPEC 14): how much model one can afford. For a family of models ordered by complexity the frontier plots the IN-SAMPLE rank IC (fitted and scored on the first training window) against the
OUT-OF-SAMPLE rank IC (walk-forward, purged): the gap between them is the overfit, and the best complexity is where the out-of-sample curve peaks, or, by the one-standard-error rule, the SIMPLEST model whose
out-of-sample IC is within one standard error of the best (a simpler model is preferred when the data cannot tell them apart).

Complexity is measured by the effective degrees of freedom for ridge, ``df(lambda) = sum_j s_j^2 / (s_j^2 + lambda)`` with ``s_j`` the singular values of the standardised design (``p`` at ``lambda = 0``, 0 at infinity,
equal to the trace of the hat matrix: checked against the matrix in the tests), and by the natural size parameter otherwise (depth, hidden units, boosting depth, random Fourier features). The random-feature
ridge (:class:`src.ml.complexity.RandomFeatureRidge`) is included for the claim that skill can keep improving past the interpolation threshold; the platform's own studies are not a replication of that paper.
"""

from __future__ import annotations
from src.utils.numeric import checked_counts

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from . import core as cm

FAMILIES = {
    "ridge": {"grid": [1e5, 1e4, 1e3, 100.0, 10.0, 1.0, 1e-2], "label": "penalty (large = simple)"},
    "tree": {"grid": [1, 2, 3, 4, 6, 8], "label": "depth"},
    "gbm": {"grid": [1, 2, 3, 4, 6], "label": "tree depth"},
    "mlp": {"grid": [2, 4, 8, 16, 32, 64], "label": "hidden units"},
    "rff": {"grid": [4, 16, 64, 128, 256, 512], "label": "random Fourier features"},
}


def ridge_effective_df(X: np.ndarray, alpha: float) -> float:
    """``sum s^2 / (s^2 + alpha)`` for the standardised columns of ``X`` (the trace of the ridge hat matrix with the intercept removed by centring)."""
    Z = StandardScaler().fit_transform(np.asarray(X, dtype=float))
    s = np.linalg.svd(Z, compute_uv=False)
    return float(np.sum(s ** 2 / (s ** 2 + float(alpha))))


@checked_counts(positive=('step',), whole=('step',))
def complexity_frontier(panel: cm.Panel, family: str = "ridge", grid=None, first_test: int | None = None, step: int = 42, seed: int = 0) -> dict:
    """In-sample and out-of-sample rank IC along a complexity grid (ordered simple to complex). ``in_sample`` is fitted and scored on the training rows of the first walk-forward block."""
    if family not in FAMILIES:
        raise ValueError(f"family must be one of {list(FAMILIES)}")
    g = list(grid) if grid is not None else FAMILIES[family]["grid"]
    splits = cm.block_plan(len(panel.dates), panel.horizon, first_test, step)
    pos = pd.Series(np.arange(len(panel.dates)), index=panel.dates).reindex(panel.X.index.get_level_values(0)).to_numpy()
    tr = np.isin(pos, splits[0].train) & panel.y.notna().to_numpy()
    Xtr, ytr = panel.X.to_numpy(dtype=float)[tr], panel.y.to_numpy(dtype=float)[tr]
    rows = {}
    for c in g:
        est = cm.make_model(family, c, seed)
        est.fit(Xtr, ytr)
        ins = cm.score(pd.Series(est.predict(Xtr), index=panel.X.index[tr]), panel.y[tr], panel.horizon)
        oos = cm.score(cm.walk_forward(panel, lambda c=c: cm.make_model(family, c, seed), None, first_test, step), panel.y, panel.horizon)
        cx = ridge_effective_df(Xtr, c) if family == "ridge" else float(c)
        rows[c] = {"complexity": cx, "ic_in_sample": ins["ic"], "ic_out_of_sample": oos["ic"], "oos_se": oos["ic_se"], "oos_t": oos["ic_t"], "oos_r2": oos["oos_r2"], "gap": ins["ic"] - oos["ic"]}
    tab = pd.DataFrame(rows).T
    tab.index.name = FAMILIES[family]["label"]
    best = int(np.nanargmax(tab["ic_out_of_sample"].to_numpy()))
    thr = tab["ic_out_of_sample"].iloc[best] - tab["oos_se"].iloc[best]
    one_se = int(next(i for i in range(len(tab)) if tab["ic_out_of_sample"].iloc[i] >= thr))             # simplest first
    return {"table": tab, "family": family, "best_index": best, "one_se_index": one_se, "best": tab.index[best], "one_se": tab.index[one_se], "n_train_rows": int(tr.sum())}
