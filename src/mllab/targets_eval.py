"""Target-aware evaluation of the forward-return-derived target families the owner approved under ``enforce`` (decision 2, Dec 22): ``rank``, ``riskadj``, ``resid_ret`` and ``sector_ret``.

The existing definitions live in :mod:`ml.targets` (read them first; nothing is re-defined here). A benchmark ladder on one of these targets builds the label from :func:`ml.targets.make_target` with ``lag = 0`` (the ladder's
convention: the label window starts at the close of the decision date, as the ``excess_ret`` ladder always did) and measures every rung with the metrics of its family:

``rank``       the label is the cross-sectional percentile rank of the forward return, centred on each date. Metrics: Spearman IC, rank ICIR (mean over standard deviation of the daily IC), the top-minus-bottom QUANTILE SPREAD of the
               REALISED forward return by predicted score, and RANKING STABILITY (mean Spearman correlation of consecutive days' scores). A rank is not a return: nothing here reads a score as one.
``riskadj``    the forward return over the asset's trailing 63-day volatility (known at the decision date) scaled to the horizon, demeaned on each date. Metrics: predictive ASSOCIATION (Spearman and Pearson), VOL-ADJUSTED
               PERFORMANCE (the spread of the label by predicted score and its annualised information ratio) and RISK CONSISTENCY (the correlation of the score with trailing volatility: a score that is only a volatility ranking
               is not a risk-adjusted-return forecast; and the IC against the RAW forward return, so the reader sees whether the skill is in the return or in the scaling).
``resid_ret``  the forward return minus ``beta`` times the benchmark's, ``beta`` from the trailing 252 daily returns ending at the decision date (a single-factor loading; no size, value or momentum factors: the platform has
               no point-in-time factor data), demeaned on each date. Metrics: residual IC, FACTOR NEUTRALITY (the correlation of the score with the loading, and the loading of the long-short portfolio the scores define) and the
               residual spread's performance.
``sector_ret`` the forward return minus the mean of the asset's group on the date. The platform's group map is STATIC: it is not point in time (``targets.describe`` says so), so a ladder on it carries ``classification_pit: false``
               and a sector-relative network is promotion-ineligible while that holds. Metrics: WITHIN-SECTOR ranking IC (Spearman inside each group with at least three members, averaged), sector-relative association (the pooled IC against the
               sector-relative label) and SECTOR-NEUTRAL performance (the spread inside each group, averaged over groups) with the score's sector tilt.

Every spread uses the REALISED values and the day's own scores only; ``n_dates`` is reported with each metric; the ``t`` statistics are HAC with ``horizon - 1`` lags because the labels of consecutive dates overlap.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..alphalab.signal_eval import hac_mean
from . import core as cm

FAMILIES = ("rank", "riskadj", "resid_ret", "sector_ret")
QUANTILE = 0.2
MIN_ASSETS = 5
MIN_GROUP = 3


def _wide(s: pd.Series) -> pd.DataFrame:
    return s.unstack()


def spread_series(pred: pd.Series, value: pd.Series, q: float = QUANTILE, min_assets: int = MIN_ASSETS) -> pd.Series:
    """Per date: the mean of ``value`` over the top ``k = max(1, floor(q n))`` assets by ``pred`` minus its mean over the bottom ``k`` (ties broken by position, as ``rank(method='first')``). Dates with fewer than ``min_assets`` are dropped."""
    df = pd.concat([pred.rename("p"), value.rename("v")], axis=1).dropna()
    out = {}
    for d, g in df.groupby(level=0):
        n = len(g)
        if n < min_assets:
            continue
        k = max(1, int(np.floor(q * n)))
        order = np.argsort(g["p"].to_numpy(), kind="stable")
        v = g["v"].to_numpy()
        out[d] = float(v[order[-k:]].mean() - v[order[:k]].mean())
    return pd.Series(out, dtype=float)


def stability_series(pred: pd.Series, min_assets: int = MIN_ASSETS) -> pd.Series:
    """Spearman correlation between a day's scores and the previous day's over the assets scored on both days."""
    w = _wide(pred.dropna())
    out = {}
    prev = None
    for d, row in w.iterrows():
        if prev is not None:
            both = row.notna() & prev.notna()
            if both.sum() >= min_assets:
                a, b = row[both].rank().to_numpy(), prev[both].rank().to_numpy()
                if a.std() > 0 and b.std() > 0:
                    out[d] = float(np.corrcoef(a, b)[0, 1])
        prev = row
    return pd.Series(out, dtype=float)


def corr_series(pred: pd.Series, other: pd.Series, method: str = "spearman", min_assets: int = MIN_ASSETS) -> pd.Series:
    """Per date cross-sectional correlation of ``pred`` and ``other`` (``spearman`` ranks both within the date first)."""
    df = pd.concat([pred.rename("p"), other.rename("o")], axis=1).dropna()
    out = {}
    for d, g in df.groupby(level=0):
        if len(g) < min_assets:
            continue
        a, b = g["p"].to_numpy(), g["o"].to_numpy()
        if method == "spearman":
            a, b = pd.Series(a).rank().to_numpy(), pd.Series(b).rank().to_numpy()
        if a.std() > 0 and b.std() > 0:
            out[d] = float(np.corrcoef(a, b)[0, 1])
    return pd.Series(out, dtype=float)


def _hac(x: pd.Series, horizon: int) -> dict:
    x = x.dropna()
    if len(x) < 3:
        return {"mean": float("nan"), "t": float("nan"), "n": int(len(x))}
    h = hac_mean(x.to_numpy(dtype=float), max(int(horizon) - 1, 0))
    return {"mean": float(h["mean"]), "t": float(h["t"]), "n": int(h["n"])}


def _ir(x: pd.Series, horizon: int) -> float:
    x = x.dropna()
    sd = float(x.std(ddof=1)) if len(x) > 2 else float("nan")
    return float(x.mean() / sd * np.sqrt(252.0 / max(int(horizon), 1))) if sd and sd > 0 else float("nan")


def rank_metrics(pred: pd.Series, panel: cm.Panel, q: float = QUANTILE) -> dict:
    ic = cm.daily_ic(pred, panel.y)
    h = _hac(ic, panel.horizon)
    sp = _hac(spread_series(pred, panel.aux["fwd"], q), panel.horizon)
    st = stability_series(pred)
    sd = float(ic.std(ddof=1)) if len(ic) > 2 else float("nan")
    return {"ic": h["mean"], "ic_t": h["t"], "rank_icir": float(ic.mean() / sd) if sd and sd > 0 else float("nan"), "quantile_spread": sp["mean"], "quantile_spread_t": sp["t"], "ranking_stability": float(st.mean()) if len(st) else float("nan"),
            "n_dates": h["n"], "quantile": q}


def riskadj_metrics(pred: pd.Series, panel: cm.Panel, q: float = QUANTILE) -> dict:
    ic = cm.daily_ic(pred, panel.y)
    h = _hac(ic, panel.horizon)
    pe = corr_series(pred, panel.y, "pearson")
    sp_series = spread_series(pred, panel.y, q)
    sp = _hac(sp_series, panel.horizon)
    vol_corr = corr_series(pred, panel.aux["vol"])
    raw_ic = cm.daily_ic(pred, panel.aux["fwd"])
    return {"ic": h["mean"], "ic_t": h["t"], "pearson": float(pe.mean()) if len(pe) else float("nan"), "vol_adjusted_spread": sp["mean"], "vol_adjusted_spread_t": sp["t"], "vol_adjusted_ir": _ir(sp_series, panel.horizon),
            "corr_with_trailing_vol": float(vol_corr.mean()) if len(vol_corr) else float("nan"), "ic_vs_raw_forward_return": float(raw_ic.mean()) if len(raw_ic) else float("nan"), "n_dates": h["n"], "quantile": q}


def portfolio_beta_series(pred: pd.Series, beta: pd.Series, min_assets: int = MIN_ASSETS) -> pd.Series:
    """Per date the loading of the long-short portfolio the scores define: weights are the centred ranks scaled so that the gross exposure is 1, the loading is ``sum w_i beta_i``."""
    df = pd.concat([pred.rename("p"), beta.rename("b")], axis=1).dropna()
    out = {}
    for d, g in df.groupby(level=0):
        if len(g) < min_assets:
            continue
        r = g["p"].rank().to_numpy()
        w = r - r.mean()
        gross = np.abs(w).sum()
        if gross > 0:
            out[d] = float((w / gross) @ g["b"].to_numpy())
    return pd.Series(out, dtype=float)


def resid_metrics(pred: pd.Series, panel: cm.Panel, q: float = QUANTILE) -> dict:
    ic = cm.daily_ic(pred, panel.y)
    h = _hac(ic, panel.horizon)
    sp_series = spread_series(pred, panel.y, q)
    sp = _hac(sp_series, panel.horizon)
    bc = corr_series(pred, panel.aux["beta"])
    pb = portfolio_beta_series(pred, panel.aux["beta"])
    return {"residual_ic": h["mean"], "residual_ic_t": h["t"], "residual_spread": sp["mean"], "residual_spread_t": sp["t"], "residual_spread_ir": _ir(sp_series, panel.horizon),
            "corr_with_beta": float(bc.mean()) if len(bc) else float("nan"), "mean_abs_corr_with_beta": float(bc.abs().mean()) if len(bc) else float("nan"),
            "portfolio_beta": float(pb.mean()) if len(pb) else float("nan"), "n_dates": h["n"], "quantile": q, "ic": h["mean"]}


def within_group_ic_series(pred: pd.Series, y: pd.Series, groups: dict, min_group: int = MIN_GROUP) -> pd.Series:
    """Per date the mean over groups (at least ``min_group`` scored members) of the Spearman correlation inside the group."""
    df = pd.concat([pred.rename("p"), y.rename("y")], axis=1).dropna()
    df["g"] = [groups.get(a) for a in df.index.get_level_values(1)]
    df = df[df["g"].notna()]
    out = {}
    for d, day in df.groupby(level=0):
        cs = []
        for _, g in day.groupby("g"):
            if len(g) >= min_group:
                a, b = g["p"].rank().to_numpy(), g["y"].rank().to_numpy()
                if a.std() > 0 and b.std() > 0:
                    cs.append(float(np.corrcoef(a, b)[0, 1]))
        if cs:
            out[d] = float(np.mean(cs))
    return pd.Series(out, dtype=float)


def sector_neutral_spread_series(pred: pd.Series, y: pd.Series, groups: dict, q: float = QUANTILE, min_group: int = MIN_GROUP) -> pd.Series:
    """Per date the mean over groups (at least ``min_group`` members) of the within-group top-minus-bottom spread of ``y`` by score: a sector-neutral long-short return."""
    df = pd.concat([pred.rename("p"), y.rename("y")], axis=1).dropna()
    df["g"] = [groups.get(a) for a in df.index.get_level_values(1)]
    df = df[df["g"].notna()]
    out = {}
    for d, day in df.groupby(level=0):
        vals = []
        for _, g in day.groupby("g"):
            n = len(g)
            if n >= min_group:
                k = max(1, int(np.floor(q * n)))
                order = np.argsort(g["p"].to_numpy(), kind="stable")
                v = g["y"].to_numpy()
                vals.append(float(v[order[-k:]].mean() - v[order[:k]].mean()))
        if vals:
            out[d] = float(np.mean(vals))
    return pd.Series(out, dtype=float)


def sector_tilt_series(pred: pd.Series, groups: dict) -> pd.Series:
    """Per date the largest absolute group mean of the centred rank scores, relative to the largest possible tilt (0 = the scores carry no sector bet)."""
    df = pred.dropna().rename("p").to_frame()
    df["g"] = [groups.get(a) for a in df.index.get_level_values(1)]
    df = df[df["g"].notna()]
    out = {}
    for d, day in df.groupby(level=0):
        r = day["p"].rank()
        c = (r - r.mean()) / max(r.max() - r.min(), 1e-12)
        out[d] = float(c.groupby(day["g"]).mean().abs().max())
    return pd.Series(out, dtype=float)


def sector_metrics(pred: pd.Series, panel: cm.Panel, q: float = QUANTILE) -> dict:
    groups = panel.aux["groups"]
    wic = within_group_ic_series(pred, panel.y, groups)
    ic = cm.daily_ic(pred, panel.y)
    ns = sector_neutral_spread_series(pred, panel.y, groups, q)
    tilt = sector_tilt_series(pred, groups)
    hw, hi, hs = _hac(wic, panel.horizon), _hac(ic, panel.horizon), _hac(ns, panel.horizon)
    return {"within_sector_ic": hw["mean"], "within_sector_ic_t": hw["t"], "sector_relative_ic": hi["mean"], "sector_relative_ic_t": hi["t"], "sector_neutral_spread": hs["mean"], "sector_neutral_spread_t": hs["t"],
            "sector_neutral_ir": _ir(ns, panel.horizon), "sector_tilt": float(tilt.mean()) if len(tilt) else float("nan"), "n_dates": hw["n"], "quantile": q, "ic": hi["mean"], "classification_point_in_time": False}


METRICS = {"rank": rank_metrics, "riskadj": riskadj_metrics, "resid_ret": resid_metrics, "sector_ret": sector_metrics}


def target_metrics(kind: str, pred: pd.Series, panel: cm.Panel, q: float = QUANTILE) -> dict:
    """The family's metrics for one model's out-of-sample predictions (``kind`` one of :data:`FAMILIES`); ``panel`` must have been built by ``core.platform_panel`` with that target."""
    if kind not in METRICS:
        raise ValueError(f"target family must be one of {list(FAMILIES)}")
    if panel.target != kind:
        raise ValueError(f"the panel's target is {panel.target!r}, not {kind!r}")
    return METRICS[kind](pred, panel, q)
