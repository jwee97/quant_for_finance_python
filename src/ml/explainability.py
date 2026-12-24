"""Explaining a model: which features it uses, whether the use is stable, and why it scored one asset one way on one day.

* ``importance_table``     the model's own importance (coefficients or tree gains) across the walk-forward refits: the mean, the spread, how often the sign agrees and how stable the ranking is
* ``permutation_importance``  how much the out-of-sample rank IC falls when one feature's values are shuffled across the rows of a refit's test block (the fitted models are reused; nothing is refit)
* ``feature_ic``           each feature's own cross-sectional rank IC with the target, the univariate view that needs no model
* ``shapley_sampling``     a SHAP-style explanation of ONE prediction: Monte Carlo estimates of the Shapley value of each feature, replacing features by those of random background rows. The contributions add up
  exactly to the prediction minus the background's average prediction, whatever the model, and equal the textbook SHAP values for an additive model

Importance is a description of a model, not a causal statement: two correlated features split the credit, and a feature the model leans on in a period when it does not help is still "important".
"""

from __future__ import annotations

from src.utils.numeric import checked_counts

import numpy as np
import pandas as pd

from .datasets import Dataset
from .models import Model
from .training import TrainResult
from src.utils.timeparse import as_timestamp


def importance_table(imp: pd.DataFrame) -> pd.DataFrame:
    """Summary over refits of the importance values (``fold x feature``): mean, standard deviation, mean absolute value, share of refits agreeing with the mean's sign, and the average rank. Sorted by
    mean absolute importance."""
    if imp.empty:
        return pd.DataFrame()
    mean, sd = imp.mean(), imp.std(ddof=1)
    sign_agree = imp.apply(lambda col: float((np.sign(col.dropna()) == np.sign(mean[col.name])).mean()) if np.sign(mean[col.name]) != 0 else float("nan"))
    ranks = imp.abs().rank(axis=1, ascending=False)
    out = pd.DataFrame({"mean": mean, "std": sd, "mean_abs": imp.abs().mean(), "sign_agreement": sign_agree, "mean_rank": ranks.mean(), "rank_std": ranks.std(ddof=1)})
    total = out["mean_abs"].sum()
    out["share"] = out["mean_abs"] / total if total > 0 else 0.0
    return out.sort_values("mean_abs", ascending=False)


def rank_stability(imp: pd.DataFrame) -> float:
    """Average Spearman correlation between the importance rankings of consecutive refits: near 1 means the model keeps relying on the same features, near 0 that it reshuffles each time."""
    if len(imp) < 3:
        return float("nan")
    ranks = imp.abs().rank(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):                         # a refit whose importances are all equal has no rank correlation
        corrs = [ranks.iloc[i].corr(ranks.iloc[i + 1]) for i in range(len(ranks) - 1)]
    finite = [c for c in corrs if np.isfinite(c)]
    return float(np.mean(finite)) if finite else float("nan")


def _fast_ic(pred: np.ndarray, y: np.ndarray, codes: np.ndarray) -> float:
    """Mean over dates of the cross-sectional rank correlation, for rows grouped by integer ``codes`` (vectorised through group transforms)."""
    df = pd.DataFrame({"p": pred, "y": y, "d": codes}).dropna()
    if df.empty:
        return float("nan")
    g = df.groupby("d")
    pr, yr = g["p"].rank(), g["y"].rank()
    pc, yc = pr - pr.groupby(df["d"]).transform("mean"), yr - yr.groupby(df["d"]).transform("mean")
    num = (pc * yc).groupby(df["d"]).sum()
    den = np.sqrt((pc ** 2).groupby(df["d"]).sum() * (yc ** 2).groupby(df["d"]).sum())
    ic = (num / den.replace(0.0, np.nan))[g.size() >= 3]
    return float(ic.mean()) if len(ic) else float("nan")


def permutation_importance(train: TrainResult, ds: Dataset, max_folds: int = 8, n_repeats: int = 2, seed: int = 0, top: int | None = 30) -> pd.DataFrame:
    """Drop in out-of-sample rank IC when a feature is shuffled, averaged over up to ``max_folds`` evenly spaced refits and ``n_repeats`` shuffles. Positive means the model needs the feature. Only the ``top``
    features by the model's own importance are tested (all if ``None``)."""
    rng = np.random.default_rng(seed)
    ok = [i for i, m in enumerate(train.models) if m is not None and len(train.fold_rows[i]) > 0]
    if not ok:
        return pd.DataFrame()
    picks = [ok[j] for j in np.unique(np.linspace(0, len(ok) - 1, min(max_folds, len(ok))).round().astype(int))]
    feats = list(train.features)
    if top is not None and len(feats) > top:
        order = train.importance.abs().mean().sort_values(ascending=False).index
        feats = [f for f in order if f in feats][:top]
    y_all = ds.Y[train.target].to_numpy(dtype=float)
    pos = ds.positions()
    drops = {f: [] for f in feats}
    for i in picks:
        model, rows = train.models[i], train.fold_rows[i]
        X, y, codes = ds.X.iloc[rows], y_all[rows], pos[rows]
        base = _fast_ic(model.predict(X), y, codes)
        for f in feats:
            if f not in X.columns:
                continue
            for _ in range(n_repeats):
                Xp = X.copy()
                Xp[f] = rng.permutation(Xp[f].to_numpy())
                drops[f].append(base - _fast_ic(model.predict(Xp), y, codes))
    def one(v):
        finite = np.array([x for x in v if np.isfinite(x)], dtype=float)
        n = len(finite)
        mean = float(finite.mean()) if n else float("nan")
        sd = float(finite.std(ddof=1)) if n > 1 else float("nan")
        half = 1.96 * sd / np.sqrt(n) if n > 2 and np.isfinite(sd) else float("nan")                   # approximate: the shuffles of one refit are not independent of each other, and neither are neighbouring refits
        return {"mean_drop": mean, "std_drop": sd, "n": n, "ci_low": mean - half if np.isfinite(half) else float("nan"), "ci_high": mean + half if np.isfinite(half) else float("nan")}
    out = pd.DataFrame({f: one(v) for f, v in drops.items()}).T
    return out.sort_values("mean_drop", ascending=False)


MIN_ASSETS_FOR_RANK_IC = 3


@checked_counts(finite=('n_assets',))
def permutation_status(perm: pd.DataFrame, n_assets: int) -> dict:
    """Whether the permutation importance exists and, when it does not, why. A rank IC needs at least three assets on a date (with two, the rank correlation is always +1, -1 or undefined), so a universe of two
    assets has NO permutation importance: every drop is undefined, and the page must say so instead of drawing an empty axis. Counts only finite drops."""
    n_feat = int(len(perm))
    n_valid = int(np.isfinite(perm["mean_drop"].to_numpy(dtype=float)).sum()) if n_feat and "mean_drop" in perm else 0
    reason = None
    if n_feat == 0:
        reason = "the importance was not computed for this model (no fitted refit could be explained, or the explanation was switched off)"
    elif n_valid == 0 and n_assets < MIN_ASSETS_FOR_RANK_IC:
        reason = f"the universe has {n_assets} asset(s) and a cross-sectional rank IC needs at least {MIN_ASSETS_FOR_RANK_IC} on a date: the drop in rank IC is undefined for every feature"
    elif n_valid == 0:
        reason = "the out-of-sample rank IC could not be computed on the explained refits (too few dates with enough assets and non-missing outcomes)"
    elif n_valid < n_feat:
        reason = f"{n_feat - n_valid} of {n_feat} features have no defined drop (left out of the chart and the table)"
    return {"computable": n_valid > 0, "n_features": n_feat, "n_valid": n_valid, "n_assets": int(n_assets), "min_assets": MIN_ASSETS_FOR_RANK_IC, "reason": reason, "metric": "out-of-sample rank IC",
            "sign": "positive: the predictions need the feature; negative: shuffling it improved the metric; zero: no reliance", "interval": "mean ± 1.96 · spread / √n over finite shuffles and refits (approximate: they are not independent)",
            "sample": "the walk-forward test blocks of the refits, computed once when the experiment ran; it is not recomputed for exploration, so it does not re-read the protected outcomes"}


def feature_ic(ds: Dataset, target: str | None = None, features: list[str] | None = None, until=None, evaluation=None) -> pd.DataFrame:
    """Each feature's mean cross-sectional rank IC with the target over the labelled dates up to ``until``, its IC information ratio and the share of positive dates. A look at the features is a look at the
    data: ``until`` is required (the end of the development period, the warm-up segment when the result will guide which features to keep). Reading every date, the reserved test and forward outcomes among
    them, needs the context of an authorised evaluation (``evaluation``), or it raises ``HoldoutAccessError``."""
    from . import research_controls as rc
    from .evaluation import ic_summary, rank_ic_wide

    if until is None and evaluation is None:
        raise rc.HoldoutAccessError("a feature diagnostic that reads every date reads the test and forward outcomes: give `until` (the end of the development period) or the context of an authorised evaluation")

    cut = None
    if until is not None:                                                         # a missing cut (NaT, '', NaN) would be the WHOLE series: the same refusal as no cut at all
        try:
            cut = as_timestamp(until, name="until", naive=True, required=True)
        except ValueError as error:
            if evaluation is None:
                raise rc.HoldoutAccessError(f"`until` is not a usable date ({error}): a missing cut would read every date, the reserved test and forward outcomes among them") from None
            raise
    t = target or ds.target
    wide_y = ds.Y[t].unstack("asset").reindex(columns=ds.assets)
    if cut is not None:
        if evaluation is None:
            dev = ds.meta.get("development_end")
            if dev is None:
                raise rc.HoldoutAccessError("the dataset does not state its development end (it has not been cut into segments: `declare_development_end` / a segment plan sets it): without it a cut cannot be shown to avoid the reserved test and forward "
                                            "outcomes. Cut a plan first or give the context of an authorised evaluation")
            if cut > as_timestamp(dev, name="development_end", naive=True, required=True):
                raise rc.HoldoutAccessError(f"`until` {cut.date()} is after the development end of the dataset ({dev}): dates after it are the reserved test and forward segments")
        if evaluation is None and len(wide_y.index) and cut >= wide_y.index.max():
            raise rc.HoldoutAccessError(f"`until` {cut.date()} is not before the last labelled date of the dataset ({wide_y.index.max().date()}): a cut at or beyond the end reads every outcome, the reserved test and forward ones among them; "
                                        "give the end of the development period or the context of an authorised evaluation")
        wide_y = wide_y.loc[:cut]
    rows = {}
    for f in features or ds.features:
        wide_x = ds.X[f].unstack("asset").reindex(index=wide_y.index, columns=ds.assets)
        if f in ds.meta.get("broadcast", []):
            continue                                                              # constant across assets: no cross-sectional rank to speak of
        s = ic_summary(rank_ic_wide(wide_x, wide_y), ds.horizon)
        rows[f] = {"mean_ic": s["mean"], "ic_ir": s["ir"], "t": s["t"], "hit_rate": s["hit_rate"]}
    return pd.DataFrame(rows).T.sort_values("mean_ic", key=lambda s: -s.abs()) if rows else pd.DataFrame()


def shapley_sampling(model: Model, x_row: pd.DataFrame, background: pd.DataFrame, n_perm: int = 40, seed: int = 0) -> dict:
    """Monte Carlo Shapley values of one prediction. ``x_row`` is a one-row frame, ``background`` a sample of rows representing "what the model sees on an ordinary day". For each of ``n_perm`` random
    orderings of the features, a random background row is turned into ``x_row`` one feature at a time and the change in the prediction is credited to the feature just switched. Returns the value of
    each feature, the base (the average prediction on the background rows used) and the prediction; ``sum(values) == prediction - base`` exactly."""
    feats = [f for f in model.features_ if f in x_row.columns]
    if not feats:
        raise ValueError("none of the model's features is in the row")
    rng = np.random.default_rng(seed)
    x = x_row[feats].iloc[0].to_numpy(dtype=float)
    bg = background[feats].to_numpy(dtype=float)
    d = len(feats)
    blocks, orders, bases = [], [], []
    for _ in range(n_perm):
        order = rng.permutation(d)
        b = bg[rng.integers(len(bg))]
        mat = np.tile(b, (d + 1, 1))
        for k in range(d):
            mat[k + 1:, order[k]] = x[order[k]]                                    # row k+1 has the first k+1 features of the ordering set to x
        blocks.append(mat)
        orders.append(order)
        bases.append(b)
    frame = pd.DataFrame(np.vstack(blocks), columns=feats)
    for c in model.features_:                                                      # a model fitted on more columns than the row names (none expected) keeps the background there
        if c not in frame.columns:
            frame[c] = float(background[c].median()) if c in background.columns else 0.0
    pred = np.asarray(model.predict(frame[model.features_]), dtype=float).reshape(n_perm, d + 1)
    phi = np.zeros(d)
    for p, order in zip(pred, orders):
        delta = np.diff(p)
        phi[order] += delta
    phi /= n_perm
    base = float(pred[:, 0].mean())
    full = float(pred[:, -1].mean())
    return {"values": pd.Series(phi, index=feats), "base": base, "prediction": full}


def explain_prediction(model: Model, ds: Dataset, date, asset: str, n_background: int = 200, n_perm: int = 40, seed: int = 0, top: int = 12) -> dict:
    """Why did ``model`` score ``asset`` as it did on ``date``? The top contributing features with their (normalised) values, the base and the score. The background is a random sample of rows from the
    ``200`` days before ``date`` so that nothing after the day is used."""
    d = as_timestamp(date)
    try:
        row = ds.X.loc[[(d, asset)]]
    except KeyError:
        raise ValueError(f"no features for {asset} on {d.date()}: the asset was not investable then or the date is outside the data") from None
    prior = ds.X[ds.X.index.get_level_values(0) < d]
    if prior.empty:
        raise ValueError("there are no earlier rows to use as a background")
    recent = prior.iloc[-min(len(prior), 200 * len(ds.assets)):]
    bg = recent.sample(min(n_background, len(recent)), random_state=seed)
    res = shapley_sampling(model, row, bg, n_perm, seed)
    vals = res["values"].sort_values(key=lambda s: -s.abs()).head(top)
    return {"date": str(d.date()), "asset": asset, "prediction": res["prediction"], "base": res["base"], "other": float(res["values"].drop(vals.index).sum()),
            "contributions": [{"feature": f, "value": float(row[f].iloc[0]) if np.isfinite(row[f].iloc[0]) else None, "contribution": float(v)} for f, v in vals.items()]}
