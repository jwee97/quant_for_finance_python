"""Ablation and benchmark comparison (MASTER_SPEC 14: feature ablation, model ablation, linear versus nonlinear benchmark comparisons, and the rule that complex architectures must first beat meaningful benchmarks).

* :func:`feature_ablation`: what a feature group is worth, measured two ways on the SAME out-of-sample dates. (1) Refit without the group (a full walk-forward refit) and take the date-by-date difference of the
  daily rank ICs with a HAC t and a block bootstrap interval. (2) Permutation importance: keep the fitted models and shuffle the group's rows within each test date (jointly across the group's features), which
  breaks its link to the label but keeps its marginal distribution; the loss of IC is the importance. A feature with no information scores about zero on both; permutation importance of correlated features is
  shared between them, refit ablation of one of two duplicates is about zero (the other substitutes): both facts are shown, not hidden.
* :func:`model_ablation`: variants of ONE model that each remove one component (depth, boosting rounds, nonlinearity, the scaler), compared with the full model by a paired HAC test of the daily IC difference.
* :func:`benchmark_ladder`: models ordered from the simplest benchmark to the most complex; each rung is compared with the BEST SIMPLER rung (by out-of-sample IC) and a complex model "earns its complexity" only
  if the paired test says it is better, with Holm adjustment across the rungs tested. A model that cannot beat a ridge regression has no business being a deep network.
"""

from __future__ import annotations
from src.utils.numeric import checked_counts

import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline

from ..alphalab.signal_eval import block_bootstrap_indices, hac_mean
from . import core as cm


def _ic_diff_stats(a: pd.Series, b: pd.Series, horizon: int, n_boot: int, seed: int) -> dict:
    d = (a - b).dropna()
    h = hac_mean(d.to_numpy(), max(horizon - 1, 0))
    rng = np.random.default_rng(seed)
    x = d.to_numpy()
    bs = [x[block_bootstrap_indices(len(x), max(horizon, 10), rng)].mean() for _ in range(int(n_boot))] if len(x) > 20 else []
    lo, hi = (np.percentile(bs, [2.5, 97.5]) if bs else (np.nan, np.nan))
    return {"delta_ic": h["mean"], "t": h["t"], "ci95": (float(lo), float(hi)), "n": h["n"]}


@checked_counts(non_negative=('n_boot',), positive=('step',), whole=('step', 'n_boot'))
def feature_ablation(panel: cm.Panel, groups: dict[str, list], model: str = "ridge", complexity: float | None = None, first_test: int | None = None, step: int = 42, n_boot: int = 200, seed: int = 0,
                     permutation: bool = True) -> dict:
    """Refit and permutation ablation of each feature group. ``groups`` maps a name to its feature columns (every column must exist)."""
    cols = list(panel.X.columns)
    for g, fs in groups.items():
        miss = [f for f in fs if f not in cols]
        if miss or not fs:
            raise ValueError(f"group '{g}' names unknown or no features: {miss}")
    fac = lambda: cm.make_model(model, complexity, seed)                                                   # noqa: E731
    full, models = cm.walk_forward(panel, fac, None, first_test, step, return_models=True)
    ic_full = cm.daily_ic(full, panel.y)
    base = cm.score(full, panel.y, panel.horizon)
    rows, rng = {}, np.random.default_rng(seed)
    d_idx = panel.X.index.get_level_values(0)
    pos = pd.Series(np.arange(len(panel.dates)), index=panel.dates).reindex(d_idx).to_numpy()
    Xv = panel.X.to_numpy(dtype=float)
    for g, fs in groups.items():
        keep = [c for c in cols if c not in fs]
        if not keep:
            raise ValueError(f"removing group '{g}' leaves no features")
        without = cm.walk_forward(panel, fac, keep, first_test, step)
        ic_wo = cm.daily_ic(without, panel.y)
        both = pd.concat([ic_full, ic_wo], axis=1, keys=["f", "w"]).dropna()
        row = {**_ic_diff_stats(both["f"], both["w"], panel.horizon, n_boot, seed), "ic_without": float(both["w"].mean())}
        if permutation:
            gi = [cols.index(f) for f in fs]
            pp = pd.Series(np.nan, index=panel.X.index)
            for sp, est in models:
                te = np.where(np.isin(pos, sp.test))[0]
                Xte = Xv[te].copy()
                dd = d_idx[te]
                for dt in pd.unique(dd):
                    ix = np.where(dd == dt)[0]
                    perm = rng.permutation(len(ix))
                    Xte[np.ix_(ix, gi)] = Xte[np.ix_(ix[perm], gi)]
                pp.iloc[te] = est.predict(Xte)
            ic_p = cm.daily_ic(pp, panel.y)
            bp = pd.concat([ic_full, ic_p], axis=1, keys=["f", "p"]).dropna()
            ps = _ic_diff_stats(bp["f"], bp["p"], panel.horizon, n_boot, seed + 1)
            row.update({"perm_delta_ic": ps["delta_ic"], "perm_t": ps["t"], "perm_ci95": ps["ci95"]})
        rows[g] = row
    return {"full": base, "groups": pd.DataFrame(rows).T, "model": model, "n_features": len(cols), "ic_series": ic_full}


@checked_counts(positive=('step',), whole=('step',))
def model_ablation(panel: cm.Panel, variants: dict, baseline: str, first_test: int | None = None, step: int = 42, n_boot: int = 0, seed: int = 0) -> dict:
    """Walk-forward each variant (a name -> factory) and compare each with ``baseline`` by a paired HAC test on the daily IC. ``delta_ic`` is baseline minus variant: the loss from removing the component."""
    if baseline not in variants:
        raise ValueError("baseline must be one of the variants")
    preds = {k: cm.walk_forward(panel, f, None, first_test, step) for k, f in variants.items()}
    sc = {k: cm.score(p, panel.y, panel.horizon) for k, p in preds.items()}
    rows = {}
    for k, p in preds.items():
        pt = cm.paired_ic_test(preds[baseline], p, panel.y, panel.horizon) if k != baseline else {"mean_ic_difference": 0.0, "t": float("nan"), "p_two_sided": float("nan"), "n_dates": sc[k]["n_dates"]}
        rows[k] = {"ic": sc[k]["ic"], "ic_t": sc[k]["ic_t"], "oos_r2": sc[k]["oos_r2"], "loss_vs_baseline": pt["mean_ic_difference"], "paired_t": pt["t"], "paired_p": pt["p_two_sided"]}
    return {"table": pd.DataFrame(rows).T, "baseline": baseline, "preds": preds}


def component_variants(kind: str, seed: int = 0) -> tuple[dict, str]:
    """Named variants that each remove one component of the model. ``gbm``: full boosting (depth 3), additive only (depth 1: no interactions), few rounds, linear (ridge), nothing (naive).
    ``ridge``: standardised ridge, unregularised, heavily over-regularised, and no scaler."""
    from sklearn.linear_model import Ridge

    if kind == "gbm":
        return ({"gbm_full": lambda: cm.make_model("gbm", 3, seed), "gbm_additive_depth1": lambda: cm.make_model("gbm", 1, seed), "ridge_linear": lambda: cm.make_model("ridge", 100.0, seed), "naive": lambda: cm.make_model("naive")}, "gbm_full")
    if kind == "ridge":
        return ({"ridge_full": lambda: cm.make_model("ridge", 100.0), "ridge_unregularised": lambda: cm.make_model("ridge", 1e-6), "ridge_overshrunk": lambda: cm.make_model("ridge", 1e7),
                 "ridge_no_scaler": lambda: make_pipeline(Ridge(alpha=100.0)), "naive": lambda: cm.make_model("naive")}, "ridge_full")
    raise ValueError("kind must be 'gbm' or 'ridge'")


LADDER = ("naive", "ridge", "forest", "gbm", "mlp")


@checked_counts(positive=('step',), whole=('step',))
def benchmark_ladder(panel: cm.Panel, models=LADDER, first_test: int | None = None, step: int = 42, alpha: float = 0.05, complexity: dict | None = None, seed: int = 0) -> dict:
    """Walk-forward each model of ``models`` (ordered simplest to most complex) and test every rung against the best simpler one (by mean IC). ``earns_complexity`` is true when the paired test's one-sided p
    (Holm-adjusted over the rungs tested) is below ``alpha`` AND the rung's own IC is positive."""
    from ..alphalab.discover import _holm
    from scipy import stats

    cx = complexity or {}
    preds = {m: cm.walk_forward(panel, (lambda m=m: cm.make_model(m, cx.get(m), seed)), None, first_test, step) for m in models}
    sc = {m: cm.score(p, panel.y, panel.horizon) for m, p in preds.items()}
    rows, ps = {}, []
    best_so_far = models[0]
    tested = []
    for i, m in enumerate(models):
        if i == 0:
            rows[m] = {"ic": sc[m]["ic"], "ic_t": sc[m]["ic_t"], "oos_r2": sc[m]["oos_r2"], "compared_with": "", "ic_gain": float("nan"), "t": float("nan"), "p_one_sided": float("nan")}
        else:
            t = cm.paired_ic_test(preds[m], preds[best_so_far], panel.y, panel.horizon)
            p1 = float(stats.norm.sf(t["t"])) if np.isfinite(t["t"]) else 1.0
            rows[m] = {"ic": sc[m]["ic"], "ic_t": sc[m]["ic_t"], "oos_r2": sc[m]["oos_r2"], "compared_with": best_so_far, "ic_gain": t["mean_ic_difference"], "t": t["t"], "p_one_sided": p1}
            ps.append(p1)
            tested.append(m)
        if np.isfinite(sc[m]["ic"]) and sc[m]["ic"] > sc[best_so_far]["ic"]:
            best_so_far = m
    adj = _holm(np.array(ps)) if ps else np.array([])
    for m, a in zip(tested, adj):
        rows[m]["p_holm"] = float(a)
        rows[m]["earns_complexity"] = bool(a < alpha and rows[m]["ic"] > 0 and rows[m]["ic_gain"] > 0)
    rows[models[0]]["earns_complexity"] = False
    return {"table": pd.DataFrame(rows).T, "best": best_so_far, "alpha": alpha, "preds": preds}
