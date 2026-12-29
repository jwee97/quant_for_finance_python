"""Programme-result inference labels, panel intervals and the report builder (PHASE II P26.00.04).

Programme protocol 26.00: every programme result names HOW its uncertainty was computed, and a result without that is refused by the report builder.

* :func:`inference_stamp` builds the label: ``method`` (one of :data:`METHODS`), the dependence parameter that goes with it (``lag`` for HAC / Diebold-Mariano, ``block`` for the dependent bootstraps, ``cluster``
  for panels), the level and the assumptions. An ``iid`` stamp is refused for a series that fails the serial-correlation guard (the caller passes the series) and is never accepted without a stated reason.
* :func:`panel_interval`: cluster- or time-aware interval for the mean of a panel of observations ``x[entity, time]`` supplied as flat arrays. ``cluster='entity'`` (serial dependence within an entity),
  ``'time'`` (cross-sectional dependence within a period) or ``'two_way'`` (Cameron-Gelbach-Miller: V_entity + V_time - V_white); one-way variances use the CR1 small-sample factor G/(G-1) and a Student
  t(G-1) reference (G = number of clusters; two-way: the smaller G). The i.i.d. (White) interval is available only as ``cluster='none'`` and is stamped as such. A panel with fewer than 5 clusters is refused:
  cluster-robust inference is not reliable with a handful of clusters.
* :func:`build_report`: takes a list of programme results ``{"name", "estimate", "inference": stamp, ...}`` and refuses (``InferenceError``) any result with a missing or incomplete stamp; returns the report with
  one inference line per result.

Evidence class: the intervals are asymptotic (theorem) statements; their finite-sample coverage is measured only under assumed generators (study ``panel_interval_coverage`` and ``mean_interval_ar1`` in
``reports/phase2_inference_simulations.json``).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import stats

from . import dependent_resampling as dr
from .dm_tests import InferenceError

METHODS = ("hac", "stationary_bootstrap", "moving_block_bootstrap", "circular_block_bootstrap", "subsampling", "diebold_mariano", "giacomini_white", "cluster", "iid")
NEEDS = {"hac": "lag", "diebold_mariano": "lag", "giacomini_white": "lag", "stationary_bootstrap": "block", "moving_block_bootstrap": "block", "circular_block_bootstrap": "block", "subsampling": "block",
         "cluster": "cluster"}
MIN_CLUSTERS = 5


def inference_stamp(method: str, *, lag: int | None = None, block: float | None = None, cluster: str | None = None, level: float = 0.95, assumptions: str = "", series: Any = None, reason: str | None = None) -> dict:
    """The label a programme result carries. ``method`` must be in :data:`METHODS` and the parameter it needs (``lag``, ``block`` or ``cluster``) must be given. ``iid`` needs a ``reason`` and, if ``series`` is
    given, is refused when the Ljung-Box guard finds serial correlation."""
    if method not in METHODS:
        raise InferenceError(f"method must be one of {METHODS}")
    need = NEEDS.get(method)
    given = {"lag": lag, "block": block, "cluster": cluster}
    if need and given[need] is None:
        raise InferenceError(f"inference method {method!r} must state its {need}")
    for k, v in given.items():
        if k != need and v is not None:
            raise InferenceError(f"{k} does not apply to {method!r}")
    if lag is not None and (isinstance(lag, bool) or not isinstance(lag, (int, np.integer)) or lag < 0):
        raise InferenceError("lag must be a non-negative whole number")
    if block is not None and (isinstance(block, bool) or not isinstance(block, (int, float, np.integer, np.floating)) or not math.isfinite(float(block)) or block < 1):
        raise InferenceError("block must be a finite number of at least 1")
    if cluster is not None and cluster not in ("entity", "time", "two_way", "none"):
        raise InferenceError("cluster must be 'entity', 'time', 'two_way' or 'none'")
    if isinstance(level, bool) or not isinstance(level, (int, float)) or not 0.5 <= level < 1.0:
        raise InferenceError("level must be in [0.5, 1)")
    if method == "iid":
        if not reason:
            raise InferenceError("an i.i.d. interval needs a stated reason (why the series is not serially dependent)")
        if series is not None:
            dr.require_dependence_aware(series, "iid")
    return {"method": method, "lag": None if lag is None else int(lag), "block": None if block is None else float(block), "cluster": cluster, "level": float(level), "assumptions": str(assumptions), "reason": reason}


def _codes(a, name: str, n: int) -> np.ndarray:
    arr = np.asarray(a)
    if arr.ndim != 1 or len(arr) != n:
        raise InferenceError(f"{name} must be one label per observation")
    return np.unique(arr, return_inverse=True)[1]


def _cluster_var_of_mean(resid: np.ndarray, codes: np.ndarray) -> tuple[float, int]:
    g = int(codes.max()) + 1
    sums = np.bincount(codes, weights=resid, minlength=g)
    return float((sums ** 2).sum()), g


def panel_interval(values, entity, period, cluster: str = "two_way", level: float = 0.95) -> dict:
    """Interval for the mean of a panel (flat arrays ``values``, ``entity``, ``period``) with cluster-robust standard errors; see the module docstring. ``cluster='none'`` is the i.i.d. (White) interval."""
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or len(x) < 10 or not np.isfinite(x).all():
        raise InferenceError("values must be a finite 1-d array of at least 10 observations")
    if cluster not in ("entity", "time", "two_way", "none"):
        raise InferenceError("cluster must be 'entity', 'time', 'two_way' or 'none'")
    if isinstance(level, bool) or not isinstance(level, (int, float)) or not 0.5 <= level < 1.0:
        raise InferenceError("level must be in [0.5, 1)")
    n = len(x)
    e, t = _codes(entity, "entity", n), _codes(period, "period", n)
    if len({(a, b) for a, b in zip(e.tolist(), t.tolist())}) != n:
        raise InferenceError("an (entity, time) pair appears twice")
    m = float(x.mean())
    r = x - m
    white = float((r ** 2).sum())
    ge, gt = int(e.max()) + 1, int(t.max()) + 1
    if cluster == "none":
        v, g, df = white * n / (n - 1), n, n - 1
    else:
        parts, gs = [], []
        if cluster in ("entity", "two_way"):
            if ge < MIN_CLUSTERS:
                raise InferenceError(f"only {ge} entity clusters: cluster-robust inference needs at least {MIN_CLUSTERS}")
            v_e, g_e = _cluster_var_of_mean(r, e)
            parts.append(v_e * g_e / (g_e - 1))
            gs.append(g_e)
        if cluster in ("time", "two_way"):
            if gt < MIN_CLUSTERS:
                raise InferenceError(f"only {gt} time clusters: cluster-robust inference needs at least {MIN_CLUSTERS}")
            v_t, g_t = _cluster_var_of_mean(r, t)
            parts.append(v_t * g_t / (g_t - 1))
            gs.append(g_t)
        v = parts[0] if len(parts) == 1 else parts[0] + parts[1] - white * n / (n - 1)
        g = min(gs)
        df = g - 1
        v = max(v, 0.0)
    se = math.sqrt(v) / n
    crit = float(stats.t.ppf(0.5 + level / 2.0, df))
    return {"estimate": m, "lower": m - crit * se, "upper": m + crit * se, "se": se, "level": float(level), "n": n, "n_entities": ge, "n_times": gt, "clusters": g, "df": df,
            "inference": inference_stamp("cluster" if cluster != "none" else "iid", cluster=cluster if cluster != "none" else None, level=level, reason="deliberate White interval for comparison" if cluster == "none" else None,
                                         assumptions={"entity": "independence across entities, any serial dependence within an entity", "time": "independence across periods, any cross-sectional dependence within a period",
                                                      "two_way": "independence across entities and across periods jointly (Cameron-Gelbach-Miller), many clusters in both dimensions", "none": "independent observations"}[cluster]),
            "delegated_to": "validation.inference_report.panel_interval (CR1 cluster-robust variance of the mean)"}


def build_report(programme: str, results: list) -> dict:
    """The programme report: one entry per result, each with its inference line. A result without a complete ``inference`` stamp (method and the parameter that method needs) is REFUSED."""
    if not isinstance(programme, str) or not programme:
        raise InferenceError("programme must be a non-empty name")
    if not isinstance(results, list) or not results:
        raise InferenceError("results must be a non-empty list")
    out = []
    for i, r in enumerate(results):
        name = r.get("name") if isinstance(r, dict) else None
        if not isinstance(r, dict) or not name or "estimate" not in r:
            raise InferenceError(f"result {i} needs a name and an estimate")
        s = r.get("inference")
        if not isinstance(s, dict) or s.get("method") not in METHODS:
            raise InferenceError(f"result {name!r} names no inference method: refused")
        need = NEEDS.get(s["method"])
        if need and s.get(need) is None:
            raise InferenceError(f"result {name!r} uses {s['method']} but states no {need}: refused")
        if s["method"] == "iid" and not s.get("reason"):
            raise InferenceError(f"result {name!r} uses an i.i.d. interval without a stated reason: refused")
        line = f"{s['method']}" + (f", {need} {s[need]}" if need else ", reason: " + str(s.get("reason"))) + f", level {s.get('level')}"
        out.append({"name": name, "estimate": r["estimate"], "interval": [r.get("lower"), r.get("upper")], "inference": s, "inference_line": line})
    return {"programme": programme, "n_results": len(out), "results": out, "evidence_class": "theorem (asymptotic); finite-sample coverage: simulation only"}
