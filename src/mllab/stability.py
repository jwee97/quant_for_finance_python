"""Feature stability, feature-importance stability, sensitivity and adversarial robustness (MASTER_SPEC 14).

**Feature stability** (:func:`feature_stability`): the data side. The sample is cut into consecutive blocks; for each feature the PSI of every later block against the first, the standardised shift of its mean,
the persistence of the feature (lag-1 autocorrelation of an asset's own series) and the daily rank IC of the FEATURE with the label by block: a feature whose relation to the label changes sign between blocks is
unstable even if its distribution is not. Unstable features are the ones a model will mis-weight.

**Importance stability** (:func:`importance_stability`): the model side. The importance vector (absolute standardised coefficient for linear models, permutation importance on held-out dates otherwise) of a model fitted
on each of several DISJOINT blocks of dates (overlapping expanding refits would agree by construction); agreement across blocks by the mean pairwise Spearman correlation, Kendall's coefficient of concordance ``W = 12 S / (m^2 (n^3 - n))`` (m refits ranking n features; 1 = identical rankings,
about ``1/m`` for unrelated ones) and the Jaccard overlap of the top-k sets. :func:`stability_selection` is the subsampling scheme of Meinshausen and Buhlmann (2010): a lasso is fitted on many random halves of
the DATES and each feature's selection frequency reported; features above a threshold are 'stable'. Their error bound ``E[V] <= q^2 / ((2 pi - 1) p)`` (``q`` features selected per subsample, ``p`` features,
``pi`` the threshold) is quoted with its assumptions (exchangeability and a no-worse-than-random selector), which are NOT checked here.

**Sensitivity** (:func:`input_sensitivity`): the model's response to its inputs. The mean absolute central finite difference per feature (in standard-deviation units) and the first-order variance share
``Var(E[f | x_j]) / Var(f)`` from binned conditional means; for a linear model with independent standardised features the latter is ``b_j^2 / sum b^2`` (checked).

**Adversarial robustness**: for a linear forecaster ``f(x) = w'x + b`` the worst perturbation within an l_inf (l_2) ball of radius eps changes the forecast by exactly ``eps |w|_1`` (``eps |w|_2``), so the
worst-case squared error is ``(|y - f(x)| + eps |w|_1)^2`` and the smallest perturbation that flips the sign of the forecast is ``|f(x)| / |w|_1``: :func:`linear_worst_case` returns these closed forms.
:func:`attack_model` attacks any fitted model by projected gradient steps on a finite-difference gradient and by random noise of the same size, and reports the rank IC against the labels as eps grows.
Perturbations are on STANDARDISED features, so eps is in standard deviations.
"""

from __future__ import annotations
from src.utils.numeric import checked_counts

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Lasso
from sklearn.preprocessing import StandardScaler

from ..ml import drift as dr
from . import core as cm


# ------------------------------------------------------------------------------------------------------------------ feature stability
def feature_stability(panel: cm.Panel, n_blocks: int = 5) -> dict:
    d = panel.dates
    blocks = np.array_split(np.arange(len(d)), n_blocks)
    di = pd.Series(np.arange(len(d)), index=d).reindex(panel.X.index.get_level_values(0)).to_numpy()
    rows = {}
    for c in panel.X.columns:
        col = panel.X[c]
        ref = col[np.isin(di, blocks[0])]
        psis, shifts, ics = [], [], []
        for b in blocks:
            m = np.isin(di, b)
            psis.append(dr.psi(ref.to_numpy(), col[m].to_numpy()))
            shifts.append(float((col[m].mean() - ref.mean()) / (ref.std() or np.nan)))
            ic = cm.daily_ic(col[m], panel.y[m]).mean()
            ics.append(float(ic))
        W = col.unstack("asset") if isinstance(col.index, pd.MultiIndex) else col.to_frame()
        r1 = float(np.nanmean([W[a].autocorr(1) for a in W.columns[:30]]))
        sg = np.sign(np.nanmean(ics))
        rows[c] = {"max_psi_vs_first": float(np.nanmax(psis[1:])) if len(psis) > 1 else float("nan"), "max_abs_mean_shift_sd": float(np.nanmax(np.abs(shifts[1:]))) if len(shifts) > 1 else float("nan"), "persistence_lag1": r1,
                   "ic_overall": float(np.nanmean(ics)), "ic_sign_consistency": float(np.mean([np.sign(v) == sg for v in ics])) if sg != 0 else float("nan"), "ic_by_block": [round(v, 4) for v in ics]}
    return {"table": pd.DataFrame(rows).T, "n_blocks": int(n_blocks)}


# ------------------------------------------------------------------------------------------------------------------ importance stability
def kendall_w(R: np.ndarray) -> float:
    """Kendall's coefficient of concordance of an ``m x n`` matrix of values (m raters, n items), via mid-ranks and without the tie correction: ``12 S / (m^2 (n^3 - n))``, ``S`` the sum of squared deviations of
    the items' rank sums from their mean. 1 for identical rankings."""
    R = np.asarray(R, float)
    m, n = R.shape
    ranks = np.apply_along_axis(stats.rankdata, 1, R)
    rs = ranks.sum(axis=0)
    S = float(((rs - rs.mean()) ** 2).sum())
    return 12.0 * S / (m ** 2 * (n ** 3 - n))


def importance_stability(panel: cm.Panel, model: str = "ridge", complexity: float | None = None, n_blocks: int = 5, top_k: int = 3, seed: int = 0, permute: bool | None = None) -> dict:
    """Importance of each feature in models fitted on DISJOINT consecutive blocks of dates, and their agreement. (Refits of an expanding walk-forward share most of their training rows, so their importances agree
    by construction: that would overstate stability.) Within a block the first 70% of the dates (less a purge of ``horizon``) fit the model and the last 30% score it. Linear models: ``|coefficient|`` of the
    standardised features; others (or ``permute=True``): the loss of daily rank IC on the block's test dates when the feature is shuffled within date."""
    cols = list(panel.X.columns)
    d = panel.dates
    di = pd.Series(np.arange(len(d)), index=d).reindex(panel.X.index.get_level_values(0)).to_numpy()
    blocks = np.array_split(np.arange(len(d)), n_blocks)
    if min(len(b) for b in blocks) < 60:
        raise ValueError("blocks of fewer than 60 dates: use fewer blocks or more dates")
    linear = model in ("ridge", "lasso", "enet")
    use_perm = (not linear) if permute is None else permute
    Xv, yv = panel.X.to_numpy(float), panel.y.to_numpy(float)
    d_idx = panel.X.index.get_level_values(0)
    rng = np.random.default_rng(seed)
    imp = []
    for blk in blocks:
        cut = int(0.7 * len(blk))
        tr = np.isin(di, blk[: max(cut - panel.horizon, 1)]) & np.isfinite(yv)
        te = np.where(np.isin(di, blk[cut:]))[0]
        est = cm.make_model(model, complexity, seed).fit(Xv[tr], yv[tr])
        if not use_perm:
            imp.append(np.abs(np.asarray(est[-1].coef_, float).ravel()))
            continue
        base = cm.daily_ic(pd.Series(est.predict(Xv[te]), index=panel.X.index[te]), panel.y.iloc[te]).mean()
        v = []
        for j in range(len(cols)):
            Xp = Xv[te].copy()
            dd = d_idx[te]
            for dt in pd.unique(dd):
                ix = np.where(dd == dt)[0]
                Xp[ix, j] = Xp[ix[rng.permutation(len(ix))], j]
            v.append(base - cm.daily_ic(pd.Series(est.predict(Xp), index=panel.X.index[te]), panel.y.iloc[te]).mean())
        imp.append(np.array(v))
    M = np.vstack(imp)
    sp_corr = [stats.spearmanr(M[i], M[j]).statistic for i in range(len(M)) for j in range(i + 1, len(M))]
    tops = [set(np.argsort(-r)[:top_k]) for r in M]
    jac = [len(tops[i] & tops[j]) / len(tops[i] | tops[j]) for i in range(len(M)) for j in range(i + 1, len(M))]
    return {"importance": pd.DataFrame(M, columns=cols), "mean_pairwise_spearman": float(np.nanmean(sp_corr)), "kendall_w": kendall_w(M), "mean_top_k_jaccard": float(np.mean(jac)), "n_blocks": int(len(M)),
            "method": "permutation importance on each block's test dates" if use_perm else "absolute standardised coefficient", "mean_importance": pd.Series(M.mean(axis=0), index=cols)}


def stability_selection(panel: cm.Panel, alpha: float = 0.05, n_subsamples: int = 50, frac: float = 0.5, threshold: float = 0.7, seed: int = 0) -> dict:
    """Selection frequency of each feature by a lasso fitted on ``n_subsamples`` random subsets of the DATES (``frac`` of them, drawn without replacement; rows of a date stay together). ``stable`` = frequency >=
    ``threshold``. ``mb_bound`` = ``q^2 / ((2 threshold - 1) p)`` with ``q`` the mean number selected: the expected number of false stable features under Meinshausen and Buhlmann's assumptions."""
    rng = np.random.default_rng(seed)
    cols = list(panel.X.columns)
    n_d = len(panel.dates)
    di = pd.Series(np.arange(n_d), index=panel.dates).reindex(panel.X.index.get_level_values(0)).to_numpy()
    Xv, yv = panel.X.to_numpy(float), panel.y.to_numpy(float)
    ok = np.isfinite(yv)
    sel = np.zeros(len(cols))
    qs = []
    for _ in range(int(n_subsamples)):
        keep = rng.choice(n_d, int(frac * n_d), replace=False)
        m = np.isin(di, keep) & ok
        sc = StandardScaler().fit(Xv[m])
        las = Lasso(alpha=alpha, max_iter=5000).fit(sc.transform(Xv[m]), yv[m])
        nz = np.abs(las.coef_) > 1e-10
        sel += nz
        qs.append(nz.sum())
    freq = sel / n_subsamples
    q = float(np.mean(qs))
    bound = q ** 2 / ((2 * threshold - 1) * len(cols)) if threshold > 0.5 else float("nan")
    return {"frequency": pd.Series(freq, index=cols), "stable": [c for c, f in zip(cols, freq) if f >= threshold], "mean_selected_q": q, "mb_bound": float(bound), "threshold": threshold, "alpha": alpha}


# ------------------------------------------------------------------------------------------------------------------ sensitivity
def input_sensitivity(predict, X: np.ndarray, h: float = 0.25, n_bins: int = 20, max_rows: int = 4000, seed: int = 0) -> pd.DataFrame:
    """Per feature: ``mean_abs_derivative`` (central finite difference of ``predict`` with step ``h`` standard deviations, divided by ``2h``, in output units per standard deviation) and ``first_order_share``
    (``Var`` of the within-bin means of ``predict`` over ``n_bins`` equal-count bins of the feature, over ``Var`` of ``predict``)."""
    X = np.asarray(X, float)
    rng = np.random.default_rng(seed)
    if len(X) > max_rows:
        X = X[rng.choice(len(X), max_rows, replace=False)]
    sd = X.std(axis=0)
    f0 = np.asarray(predict(X), float)
    rows = {}
    for j in range(X.shape[1]):
        Xp, Xm = X.copy(), X.copy()
        Xp[:, j] += h * sd[j]
        Xm[:, j] -= h * sd[j]
        der = (np.asarray(predict(Xp)) - np.asarray(predict(Xm))) / (2 * h)
        q = pd.qcut(X[:, j], n_bins, labels=False, duplicates="drop")
        cm_ = pd.Series(f0).groupby(q).transform("mean").to_numpy()
        rows[j] = {"mean_abs_derivative": float(np.mean(np.abs(der))), "first_order_share": float(np.var(cm_) / np.var(f0)) if np.var(f0) > 0 else float("nan")}
    return pd.DataFrame(rows).T


# ------------------------------------------------------------------------------------------------------------------ adversarial robustness
def linear_worst_case(w, b, x, y, eps: float, norm: str = "linf") -> dict:
    """Closed forms for ``f(x) = w'x + b`` against perturbations of size ``eps`` in the ``linf`` (dual norm l1) or ``l2`` (dual l2) ball: the largest change of the forecast, the worst-case squared error
    ``(|y - f(x)| + eps |w|_*)^2`` and the radius ``|f(x)| / |w|_*`` that flips its sign."""
    w = np.asarray(w, float)
    dual = np.abs(w).sum() if norm == "linf" else float(np.linalg.norm(w))
    fx = float(w @ np.asarray(x, float) + b)
    return {"max_forecast_change": float(eps * dual), "worst_case_sq_error": float((abs(y - fx) + eps * dual) ** 2), "sign_flip_radius": float(abs(fx) / dual) if dual > 0 else float("inf"), "forecast": fx, "dual_norm_of_w": float(dual)}


@checked_counts(positive=('steps',), whole=('steps',))
def attack_model(predict, X: np.ndarray, eps: float, steps: int = 5, h: float = 0.05, seed: int = 0) -> np.ndarray:
    """l_inf projected-gradient attack on the FORECAST of a fitted model (rows of ``X`` are standardised features): each step moves every row by ``eps/steps * sign(gradient)`` (gradient by central finite
    differences of ``predict`` with step ``h``), keeps the total within ``eps`` per feature, and ascends the forecast when it is positive and descends it when it is negative (to push it through zero). Returns the
    perturbed rows."""
    X = np.asarray(X, float)
    Xa = X.copy()
    direction = np.sign(np.asarray(predict(X), float))
    direction[direction == 0] = 1.0
    for _ in range(int(steps)):
        g = np.zeros_like(Xa)
        for j in range(X.shape[1]):
            Xp, Xm = Xa.copy(), Xa.copy()
            Xp[:, j] += h
            Xm[:, j] -= h
            g[:, j] = (np.asarray(predict(Xp)) - np.asarray(predict(Xm))) / (2 * h)
        Xa = Xa - direction[:, None] * (eps / steps) * np.sign(g)
        Xa = np.clip(Xa, X - eps, X + eps)
    return Xa


def robustness_curve(panel: cm.Panel, model: str = "ridge", complexity: float | None = None, eps_grid=(0.0, 0.1, 0.25, 0.5, 1.0), first_test: int | None = None, seed: int = 0) -> dict:
    """Fit once on the first training window, then on the next ``step`` test dates measure the rank IC of the forecasts under (a) an l_inf attack of size eps and (b) random sign noise of the same size, per eps."""
    splits = cm.block_plan(len(panel.dates), panel.horizon, first_test, 126)
    sp = splits[0]
    pos = pd.Series(np.arange(len(panel.dates)), index=panel.dates).reindex(panel.X.index.get_level_values(0)).to_numpy()
    tr = np.isin(pos, sp.train) & panel.y.notna().to_numpy()
    te = np.isin(pos, sp.test)
    est = cm.make_model(model, complexity, seed).fit(panel.X.to_numpy(float)[tr], panel.y.to_numpy(float)[tr])
    scaler, last = est[0], est[-1]
    Z = scaler.transform(panel.X.to_numpy(float)[te])
    idx, yte = panel.X.index[te], panel.y[te]
    predict = lambda A: last.predict(A)                                                          # noqa: E731
    rng = np.random.default_rng(seed)
    rows = {}
    for e in eps_grid:
        adv = attack_model(predict, Z, e) if e > 0 else Z
        rnd = Z + e * rng.choice([-1.0, 1.0], size=Z.shape)
        rows[e] = {"ic_clean": float(cm.daily_ic(pd.Series(predict(Z), index=idx), yte).mean()), "ic_attacked": float(cm.daily_ic(pd.Series(predict(adv), index=idx), yte).mean()),
                   "ic_random": float(cm.daily_ic(pd.Series(predict(rnd), index=idx), yte).mean()), "mean_abs_forecast_change_attacked": float(np.mean(np.abs(predict(adv) - predict(Z))))}
    return {"table": pd.DataFrame(rows).T.rename_axis("eps"), "coef_l1": float(np.abs(last.coef_).sum()) if hasattr(last, "coef_") else None}
