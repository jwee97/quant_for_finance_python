"""Leakage audits (MASTER_SPEC 14: prevent leakage via scaling, tuning, feature selection, graph construction and overlapping labels) and nested temporal validation.

Each audit runs a LEAKY and an HONEST pipeline on the same panels in which there is NOTHING to find (the label is pure noise), so any skill is an artefact: the mean out-of-sample rank IC of each pipeline over
``reps`` panels and the share of panels in which its IC looks significant (HAC t above 1.96, whose nominal rate on a null is about 5%), with Wilson intervals. An honest pipeline stays near 5%; a leaky one does not.

* ``selection``: choose the top-k of many noise features by correlation with the label on the WHOLE sample, then validate; honest: choose inside each training block.
* ``tuning``: pick the best of many candidate models (random feature subsets) by their out-of-sample score; honest: nested temporal validation, the choice made on an inner validation window carved from each
  training block (:func:`nested_tuned_walk_forward`).
* ``overlap``: a flexible model scored by shuffled K-fold on labels that overlap in time (a 10-day label shares 9 of its 10 days with its neighbour's) with persistent features; honest: purged walk-forward.
* ``graph``: features are the lagged returns of an asset's ``k`` best "leading" neighbours, the neighbours chosen from the correlation between neighbours' returns today and the asset's return tomorrow,
  estimated on the WHOLE sample; honest: on the training window only.
* ``scaling``: standardising a trending feature with full-sample statistics rather than training-block statistics. On a pure-noise label this is measured, and found harmless for a cross-sectional rank IC:
  the audit reports it as it is (a scaling leak matters when the scale itself carries information about the label, which it does not here).

The honest pipelines are what the platform's walk-forward harness does. The audits say nothing about the platform's own experiments (their leakage controls are tested where they live); they demonstrate
and quantify the mistake so that the checks have a measured size.
"""

from __future__ import annotations

from src.utils.numeric import checked_counts

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..alphalab.discover import wilson
from . import core as cm


class TopKRidge(BaseEstimator, RegressorMixin):
    """Ridge on the ``k`` features most correlated (in absolute value) with the label ON THE ROWS IT IS FITTED ON."""

    def __init__(self, k: int = 3, alpha: float = 100.0):
        self.k, self.alpha = k, alpha

    def fit(self, X, y):
        Xc, yc = X - X.mean(0), y - y.mean()
        c = np.abs(Xc.T @ yc) / (np.sqrt((Xc ** 2).sum(0)) * np.sqrt((yc ** 2).sum()) + 1e-12)
        self.idx_ = np.argsort(-c)[: self.k]
        self.model_ = Ridge(alpha=self.alpha).fit(X[:, self.idx_], y)
        return self

    def predict(self, X):
        return self.model_.predict(X[:, self.idx_])


def _t(pred: pd.Series, y: pd.Series, horizon: int) -> tuple[float, float]:
    s = cm.score(pred, y, horizon)
    return s["ic"], s["ic_t"]


def nested_tuned_walk_forward(panel: cm.Panel, candidates: dict, first_test: int | None = None, step: int = 42, inner_frac: float = 0.3) -> dict:
    """Nested temporal validation. At each walk-forward block the candidates (name -> feature-column list, ridge on them) are scored on an INNER validation window (the last ``inner_frac`` of the training dates,
    fitted on the earlier training dates less a purge of ``horizon``), the best by inner mean rank IC is refitted on the whole training block and predicts the block. The outer test block plays no part in the
    choice. Returns the predictions and which candidate was chosen at each block."""
    splits = cm.block_plan(len(panel.dates), panel.horizon, first_test, step)
    d_idx = panel.X.index.get_level_values(0)
    pos = pd.Series(np.arange(len(panel.dates)), index=panel.dates).reindex(d_idx).to_numpy()
    yv = panel.y.to_numpy(float)
    cols = list(panel.X.columns)
    pred = np.full(len(yv), np.nan)
    chosen = []
    for sp in splits:
        train = np.array(sp.train)
        cut = int(len(train) * (1 - inner_frac))
        fit_d, val_d = train[: max(cut - panel.horizon, 1)], train[cut:]
        fit_m = np.isin(pos, fit_d) & np.isfinite(yv)
        val_m = np.isin(pos, val_d) & np.isfinite(yv)
        best, best_ic = None, -np.inf
        for name, fs in candidates.items():
            ci = [cols.index(f) for f in fs]
            est = make_pipeline(StandardScaler(), Ridge(alpha=100.0)).fit(panel.X.to_numpy(float)[fit_m][:, ci], yv[fit_m])
            ic = cm.daily_ic(pd.Series(est.predict(panel.X.to_numpy(float)[val_m][:, ci]), index=panel.X.index[val_m]), panel.y[val_m]).mean()
            if ic > best_ic:
                best, best_ic = name, ic
        ci = [cols.index(f) for f in candidates[best]]
        tr = np.isin(pos, train) & np.isfinite(yv)
        te = np.isin(pos, sp.test)
        est = make_pipeline(StandardScaler(), Ridge(alpha=100.0)).fit(panel.X.to_numpy(float)[tr][:, ci], yv[tr])
        pred[te] = est.predict(panel.X.to_numpy(float)[te][:, ci])
        chosen.append(best)
    return {"pred": pd.Series(pred, index=panel.X.index), "chosen": chosen}


def _subset_candidates(cols: list, n: int, k: int, rng) -> dict:
    return {f"subset_{i}": [cols[j] for j in rng.choice(len(cols), k, replace=False)] for i in range(n)}


def _one_selection(seed: int, n_assets: int, n_days: int, n_features: int, k: int, horizon: int = 1) -> tuple:
    p = cm.simulate_panel(n_assets, n_days, n_features, 0, "null", horizon=horizon, seed=seed)
    first = int(0.5 * n_days)
    honest = cm.walk_forward(p, lambda: make_pipeline(StandardScaler(), TopKRidge(k)), None, first, 30)
    Xv, yv = p.X.to_numpy(float), p.y.to_numpy(float)
    c = np.abs((Xv - Xv.mean(0)).T @ (yv - yv.mean())) / (np.sqrt(((Xv - Xv.mean(0)) ** 2).sum(0)) * np.sqrt(((yv - yv.mean()) ** 2).sum()))
    keep = [p.X.columns[j] for j in np.argsort(-c)[:k]]                                          # chosen on ALL rows, the test rows included
    leaky = cm.walk_forward(p, lambda: make_pipeline(StandardScaler(), Ridge(alpha=100.0)), keep, first, 30)
    return _t(honest, p.y, horizon) + _t(leaky, p.y, horizon)


def _one_tuning(seed: int, n_assets: int, n_days: int, n_features: int, n_candidates: int, k: int = 3) -> tuple:
    p = cm.simulate_panel(n_assets, n_days, n_features, 0, "null", seed=seed)
    rng = np.random.default_rng(seed + 1)
    cand = _subset_candidates(list(p.X.columns), n_candidates, k, rng)
    first = int(0.5 * n_days)
    oos = {n: cm.walk_forward(p, lambda: make_pipeline(StandardScaler(), Ridge(alpha=100.0)), fs, first, 30) for n, fs in cand.items()}
    ics = {n: cm.score(v, p.y)["ic"] for n, v in oos.items()}
    best = max(ics, key=ics.get)                                                                 # chosen by the score on the very rows it is then reported on
    nested = nested_tuned_walk_forward(p, cand, first, 30)["pred"]
    return _t(nested, p.y, 1) + _t(oos[best], p.y, 1)


def _one_overlap(seed: int, n_assets: int, n_days: int, horizon: int) -> tuple:
    p = cm.simulate_panel(n_assets, n_days, 4, 0, "null", phi_x=0.97, horizon=horizon, seed=seed)
    fac = lambda: cm.make_model("tree", 8)                                                       # noqa: E731
    honest = cm.walk_forward(p, fac, None, int(0.5 * n_days), 30)
    X, y = p.X.to_numpy(float), p.y.to_numpy(float)
    d = pd.Series(np.arange(n_days), index=p.dates).reindex(p.X.index.get_level_values(0)).to_numpy()
    pred = np.full(len(y), np.nan)
    for a, b in KFold(5, shuffle=True, random_state=seed).split(np.arange(n_days)):             # shuffled folds over dates: neighbours of a test date sit in the training set
        tr, te = np.isin(d, a), np.isin(d, b)
        pred[te] = fac().fit(X[tr], y[tr]).predict(X[te])
    leaky = pd.Series(pred, index=p.X.index)
    m = honest.notna()
    return _t(honest, p.y, horizon) + _t(leaky[m], p.y[m], horizon)


def _one_graph(seed: int, n_assets: int, n_days: int, k: int = 3) -> tuple:
    rng = np.random.default_rng(seed)
    R = rng.standard_normal((n_days + 1, n_assets))                                              # iid returns: nothing leads anything
    dates = pd.bdate_range("2015-01-01", periods=n_days)
    first = int(0.5 * n_days)

    def neighbours(rows: slice):
        a, b = R[rows][:-1], R[rows][1:]                                                         # corr(r_j(t), r_i(t+1)) over the rows
        C = ((a - a.mean(0)).T @ (b - b.mean(0))) / (len(a) * a.std(0)[:, None] * b.std(0)[None, :])
        np.fill_diagonal(C, -np.inf)
        return np.argsort(-C, axis=0)[:k].T                                                      # row i: its k best leaders j

    def block_ic(nb, lo, hi):
        feat = R[lo:hi][:, nb].mean(axis=2)                                                      # (hi - lo, assets): mean of the leaders' return at t
        lab = R[lo + 1:hi + 1]
        ic = [np.corrcoef(feat[t], lab[t])[0, 1] for t in range(hi - lo)]
        return np.array(ic)
    leaky_nb = neighbours(slice(0, n_days + 1))
    ics_h, ics_l = [], []
    for lo in range(first, n_days, 30):
        hi = min(lo + 30, n_days)
        ics_h.append(block_ic(neighbours(slice(0, lo + 1)), lo, hi))                            # leaders estimated from returns up to the block's first decision only
        ics_l.append(block_ic(leaky_nb, lo, hi))
    from ..alphalab.signal_eval import hac_mean

    h, l = np.concatenate(ics_h), np.concatenate(ics_l)
    a, b = hac_mean(h, 0), hac_mean(l, 0)
    return a["mean"], a["t"], b["mean"], b["t"]


def _one_scaling(seed: int, n_assets: int, n_days: int) -> tuple:
    p = cm.simulate_panel(n_assets, n_days, 4, 0, "null", seed=seed)
    X = p.X.copy()
    t = pd.Series(np.arange(n_days), index=p.dates).reindex(X.index.get_level_values(0)).to_numpy()
    X["f0"] = X["f0"] + 0.01 * t                                                                 # a trending feature
    q = cm.Panel(X, p.y, p.horizon, p.dates, p.assets, p.truth)
    first = int(0.5 * n_days)
    honest = cm.walk_forward(q, lambda: cm.make_model("ridge"), None, first, 30)                  # the scaler is refitted on each training block
    Xs = (X - X.mean()) / X.std()                                                                # full-sample statistics, test rows included
    leaky = cm.walk_forward(cm.Panel(Xs, p.y, p.horizon, p.dates, p.assets, p.truth), lambda: make_pipeline(Ridge(alpha=100.0)), None, first, 30)
    return _t(honest, p.y, 1) + _t(leaky, p.y, 1)


KINDS = {"selection": "feature selection on the whole sample", "tuning": "choosing the best candidate on the test score", "overlap": "shuffled folds on overlapping labels", "graph": "a lead-lag graph estimated on the whole sample",
         "scaling": "full-sample standardisation"}


@checked_counts(positive=('horizon',), whole=('horizon',))
def run_audit(kind: str, reps: int = 20, n_assets: int = 20, n_days: int = 300, n_features: int = 40, k: int = 3, n_candidates: int = 12, horizon: int = 10, seed: int = 0) -> dict:
    """Run ``reps`` null panels through the honest and the leaky pipeline of ``kind`` and summarise (see the module docstring)."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {list(KINDS)}")
    rows = []
    for r in range(int(reps)):
        s = seed + 1000 * r + 7
        if kind == "selection":
            rows.append(_one_selection(s, n_assets, n_days, n_features, k))
        elif kind == "tuning":
            rows.append(_one_tuning(s, n_assets, n_days, n_features, n_candidates, k))
        elif kind == "overlap":
            rows.append(_one_overlap(s, n_assets, n_days, horizon))
        elif kind == "graph":
            rows.append(_one_graph(s, max(n_assets, 20), n_days, k))
        else:
            rows.append(_one_scaling(s, n_assets, n_days))
    A = np.array(rows, float)
    out = {"kind": kind, "what": KINDS[kind], "reps": int(reps)}
    for name, (ci, ti) in {"honest": (0, 1), "leaky": (2, 3)}.items():
        sig = int((A[:, ti] > 1.96).sum())
        out[name] = {"mean_ic": float(np.nanmean(A[:, ci])), "share_significant": sig / reps, "wilson": wilson(sig, int(reps)), "mean_t": float(np.nanmean(A[:, ti]))}
    out["inflation_ic"] = out["leaky"]["mean_ic"] - out["honest"]["mean_ic"]
    out["table"] = pd.DataFrame(A, columns=["honest_ic", "honest_t", "leaky_ic", "leaky_t"])
    return out
