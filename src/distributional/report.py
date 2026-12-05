"""Family-agnostic evaluation of a ``Predictive`` against outcomes, and the cross-sectional evaluation of models on a simulated world (used by the API and the studies)."""

from __future__ import annotations

import numpy as np

from . import scoring as sc
from .predictive import MixtureNormal, Normal, Predictive, QuantileSet, StudentT

LEVELS = (0.05, 0.25, 0.5, 0.75, 0.95)


def predictive_scoreboard(pred: Predictive, y, stride: int = 1, lag: int = 0, bins: int = 10) -> dict:
    """CRPS, log score (where a density exists), pinball at the five standard levels, coverage of the central 50% and 90% intervals with the Kupiec / Christoffersen tests, the PIT diagnostics, the
    Mincer-Zarnowitz regression of the outcome on the forecast mean (not for quantile-only forecasts, whose mean is not identified), sharpness and the per-forecast scores."""
    y = sc.as_vector(y, "y", min_len=20)
    if len(pred) != len(y):
        raise ValueError("one outcome per forecast row")
    crps = pred.crps(y)
    out: dict = {"family": pred.family, "n": len(y), "crps": float(crps.mean())}
    log = None
    try:
        log = -pred.logpdf(y)
        out["log_score"] = float(log.mean())
    except NotImplementedError:
        out["log_score"] = None
    q = pred.quantile(list(LEVELS))
    out["pinball"] = {f"{t:g}": float(v) for t, v in zip(LEVELS, sc.pinball(LEVELS, q, y).mean(axis=0))}
    pit = pred.pit(y)
    out["pit"] = sc.pit_diagnostics(pit, bins=bins, stride=stride)
    cov = {}
    for c in (0.5, 0.9):
        lo, hi = pred.interval(c)
        cov[f"{c:g}"] = sc.coverage_report(y, lo, hi, c, stride=stride)
    out["coverage"] = cov
    lo, hi = pred.interval(0.9)
    out["sharpness"] = {"mean_width_90": float((hi - lo).mean()), "mean_std": float(np.mean(pred.std()))}
    if not isinstance(pred, QuantileSet):
        m = pred.mean()
        out["mincer_zarnowitz_mean"] = sc.mincer_zarnowitz(y, m, lag) if not sc._is_constant(m) else {"note": "constant forecast mean: the slope is not identified"}
    out["per_forecast"] = {"crps": crps, "pit": pit, **({"log_score": log} if log is not None else {})}
    return out


def distort(pred: Predictive, kind: str, k: float = 0.6, bias_sd: float = 0.5) -> Predictive:
    """A deliberately wrong version of a forecast, for demonstrations with a known truth: ``too_narrow`` (spread times ``k``), ``too_wide`` (spread divided by ``k``), ``biased`` (shifted by ``bias_sd`` standard
    deviations), ``oracle`` (unchanged)."""
    if kind == "oracle":
        return pred
    if kind not in ("too_narrow", "too_wide", "biased"):
        raise ValueError("kind must be oracle, too_narrow, too_wide or biased")
    if not 0.05 < k < 1.0:
        raise ValueError("k must be between 0.05 and 1")
    f = {"too_narrow": k, "too_wide": 1.0 / k, "biased": 1.0}[kind]
    shift = bias_sd * pred.std() if kind == "biased" else 0.0
    if isinstance(pred, Normal):
        return Normal(pred.mu + shift, pred.sigma * f)
    if isinstance(pred, StudentT):
        return StudentT(pred.mu + shift, pred.scale * f, pred.nu)
    if isinstance(pred, MixtureNormal):
        m0 = pred.mean()[:, None]
        return MixtureNormal(pred.w, m0 + f * (pred.mu - m0) + (shift[:, None] if kind == "biased" else 0.0), pred.s * f)
    raise ValueError("only normal, Student t and mixture forecasts can be distorted")
