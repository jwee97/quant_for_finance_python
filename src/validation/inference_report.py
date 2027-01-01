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

import hashlib
import math
from typing import Any

import numpy as np
from scipy import stats

from . import dependent_resampling as dr
from .dm_tests import InferenceError

METHODS = ("hac", "stationary_bootstrap", "moving_block_bootstrap", "circular_block_bootstrap", "subsampling", "diebold_mariano", "giacomini_white", "cluster", "e_process", "iid")
NEEDS = {"hac": "lag", "diebold_mariano": "lag", "giacomini_white": "lag", "stationary_bootstrap": "block", "moving_block_bootstrap": "block", "circular_block_bootstrap": "block", "subsampling": "block",
         "cluster": "cluster"}
MIN_CLUSTERS = 5


IID_P_MIN = 0.01          # an i.i.d. stamp needs a Ljung-Box p-value at or above this (the guard of dependent_resampling.require_dependence_aware)
CLUSTER_KINDS = ("entity", "time", "two_way", "none")


def _whole(v, name: str, lo: int = 0) -> int:
    if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < lo:
        raise InferenceError(f"{name} must be a whole number of at least {lo}")
    return int(v)


def _real(v, name: str) -> float:
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating)):
        raise InferenceError(f"{name} must be a finite number")
    try:
        f = float(v)
    except OverflowError:
        raise InferenceError(f"{name} is too large to be a finite number") from None
    if not math.isfinite(f):
        raise InferenceError(f"{name} must be a finite number")
    return f


def series_digest(series) -> str:
    """SHA-256 of the series as float64 bytes: what an i.i.d. stamp commits to, so the builder can re-run the autocorrelation check on the same numbers."""
    a = np.ascontiguousarray(np.asarray(series, dtype=float))
    return hashlib.sha256(a.tobytes()).hexdigest()


def validate_stamp(stamp: Any, name: str = "result") -> dict:
    """Strict check of a (possibly hand-written) inference stamp: a known method; the parameter that method needs present AND valid (lag: whole number >= 0, never a bool; block: finite number > 0 and at least 1;
    cluster: one of the closed set); level strictly between 0 and 1; no parameter that does not apply; an i.i.d. stamp carries a reason AND the autocorrelation check it rests on (a Ljung-Box p-value at or above
    :data:`IID_P_MIN`). Returns a normalised copy. Raises ``InferenceError``."""
    if not isinstance(stamp, dict) or stamp.get("method") not in METHODS:
        raise InferenceError(f"result {name!r} names no inference method: refused")
    method = stamp["method"]
    need = NEEDS.get(method)
    for k in ("lag", "block", "cluster"):
        if k != need and stamp.get(k) is not None:
            raise InferenceError(f"result {name!r}: {k} does not apply to {method!r}")
    out = {"method": method, "lag": None, "block": None, "cluster": None}
    if need == "lag":
        out["lag"] = _whole(stamp.get("lag"), f"{name}: lag")
    elif need == "block":
        b = _real(stamp.get("block"), f"{name}: block")
        if b < 1.0:
            raise InferenceError(f"{name}: block must be at least 1 (a block length of 0 or less is not a resampling scheme)")
        out["block"] = b
    elif need == "cluster":
        c = stamp.get("cluster")
        if c not in CLUSTER_KINDS or c == "none" or not isinstance(c, str):
            raise InferenceError(f"{name}: cluster must be one of 'entity', 'time', 'two_way'")
        out["cluster"] = c
    lv = _real(stamp.get("level", 0.95), f"{name}: level")
    if not 0.0 < lv < 1.0:
        raise InferenceError(f"{name}: level must be strictly between 0 and 1")
    out["level"] = lv
    out["assumptions"] = str(stamp.get("assumptions", ""))
    out["reason"] = stamp.get("reason")
    if method == "iid":
        if not stamp.get("reason"):
            raise InferenceError(f"result {name!r} uses an i.i.d. interval without a stated reason: refused")
        ac = stamp.get("autocorrelation_check")
        if not isinstance(ac, dict) or "p_value" not in ac:
            raise InferenceError(f"result {name!r} uses an i.i.d. interval without the autocorrelation check it rests on (give the series to inference_stamp): refused")
        p = _real(ac["p_value"], f"{name}: autocorrelation_check.p_value")
        if not 0.0 <= p <= 1.0 or p < IID_P_MIN:
            raise InferenceError(f"result {name!r}: the recorded Ljung-Box p-value {p:g} refuses an i.i.d. interval")
        out["autocorrelation_check"] = {"p_value": p, "test": "ljung_box", "max_lag": ac.get("max_lag")}
        if stamp.get("purpose") != "comparison_only":
            dg = stamp.get("series_digest")
            if not isinstance(dg, str) or len(dg) != 64 or any(c not in "0123456789abcdef" for c in dg):
                raise InferenceError(f"result {name!r}: an i.i.d. stamp must commit to its series (series_digest): a bare p-value is an attestation the builder cannot check")
            out["series_digest"] = dg
    if stamp.get("purpose") == "comparison_only":
        out["purpose"] = "comparison_only"
    lab = dr.coverage_label(method)
    if lab is not None:
        out["coverage_label"] = lab
    return out


def inference_stamp(method: str, *, lag: int | None = None, block: float | None = None, cluster: str | None = None, level: float = 0.95, assumptions: str = "", series: Any = None, reason: str | None = None,
                    purpose: str | None = None) -> dict:
    """The label a programme result carries (validated by :func:`validate_stamp`). ``iid`` needs a ``reason`` and a ``series``: the Ljung-Box guard runs on it, an i.i.d. stamp on a serially correlated series is
    refused, and the p-value is stored so :func:`build_report` can re-check it. The only i.i.d. stamp without a series is ``purpose='comparison_only'`` (the White interval printed beside a cluster interval to
    show the difference); :func:`build_report` refuses a comparison-only stamp as a programme result."""
    if method not in METHODS:
        raise InferenceError(f"method must be one of {METHODS}")
    need = NEEDS.get(method)
    given = {"lag": lag, "block": block, "cluster": cluster}
    if need and given[need] is None:
        raise InferenceError(f"inference method {method!r} must state its {need}")
    st = {"method": method, "lag": lag, "block": block, "cluster": cluster, "level": level, "assumptions": assumptions, "reason": reason}
    if method == "iid":
        if series is not None:
            lb = dr.require_dependence_aware(series, "iid", IID_P_MIN)
            st["autocorrelation_check"] = {"p_value": float(lb["p_value"]), "test": "ljung_box", "max_lag": lb.get("max_lag")}
            st["series_digest"] = series_digest(dr.as_vector(series, "series", 30))
        elif purpose == "comparison_only":
            st["purpose"] = "comparison_only"
            st["autocorrelation_check"] = {"p_value": 1.0, "test": "not_applicable_comparison_only", "max_lag": None}
        else:
            raise InferenceError("an i.i.d. stamp needs the series (the serial-correlation guard is not optional); the only exception is purpose='comparison_only'")
    elif purpose is not None:
        raise InferenceError("purpose applies only to an i.i.d. stamp")
    out = validate_stamp(st, "stamp")
    if st.get("purpose"):
        out["purpose"] = st["purpose"]
    return out


SYMMETRIC_METHODS = ("hac", "diebold_mariano", "giacomini_white", "cluster", "iid")      # estimate +- critical value * se: must bracket the estimate; percentile bootstrap and subsampling intervals may legitimately not (bias), so only finite and positive width are required of them


def _recheck_iid(name: str, series, stamp: dict) -> None:
    """Re-run the Ljung-Box guard on the series the result carries and compare its digest with the stamp's: a stamp that merely claims a p-value is refused."""
    if not isinstance(series, (list, tuple, np.ndarray)) or not 30 <= len(series) <= 20_000:
        raise InferenceError(f"result {name!r} uses an i.i.d. interval but carries no 'series' (30 to 20000 numbers) to re-check: refused")
    x = np.array([_real(v, f"{name}: series") for v in series], dtype=float)
    if series_digest(x) != stamp["series_digest"]:
        raise InferenceError(f"result {name!r}: the series carried does not match the series the i.i.d. stamp committed to")
    lb = dr.ljung_box(x)
    if float(lb["p_value"]) < IID_P_MIN:
        raise InferenceError(f"result {name!r}: recomputed Ljung-Box p-value {float(lb['p_value']):.3g} refuses an i.i.d. interval")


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
    adjustment = None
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
        adjustment = None
        if len(parts) == 1:
            v = parts[0]
        else:
            v = parts[0] + parts[1] - white * n / (n - 1)
            if not v > 0.0:                                  # V_e + V_t - V_white can be negative in small panels (Cameron-Gelbach-Miller 2011, section 2.3): fall back to the larger one-way variance, flagged
                v = max(parts)
                adjustment = "two-way variance estimate was not positive; the larger of the entity and period one-way variances is reported instead (Cameron-Gelbach-Miller fallback)"
        g = min(gs)
        df = g - 1
    if not v > 0.0:
        raise InferenceError("the cluster-robust variance is zero (a constant series or perfectly clustered data): no interval is reported")
    se = math.sqrt(v) / n
    crit = float(stats.t.ppf(0.5 + level / 2.0, df))
    return {"estimate": m, "lower": m - crit * se, "upper": m + crit * se, "se": se, "level": float(level), "n": n, "n_entities": ge, "n_times": gt, "clusters": g, "df": df,
            "variance_adjustment": adjustment,
            "inference": inference_stamp("cluster" if cluster != "none" else "iid", cluster=cluster if cluster != "none" else None, level=level, reason="deliberate White interval for comparison" if cluster == "none" else None,
                                         purpose="comparison_only" if cluster == "none" else None,
                                         assumptions={"entity": "independence across entities, any serial dependence within an entity", "time": "independence across periods, any cross-sectional dependence within a period",
                                                      "two_way": "independence across entities and across periods jointly (Cameron-Gelbach-Miller), many clusters in both dimensions", "none": "independent observations"}[cluster]),
            "delegated_to": "validation.inference_report.panel_interval (CR1 cluster-robust variance of the mean)"}


def build_report(programme: str, results: list) -> dict:
    """The programme report: one entry per result, each with its inference line. Every field is validated strictly (:func:`validate_stamp`; the estimate must be a finite number; an interval, if given, finite
    with lower <= upper). A result without a valid stamp, a comparison-only stamp, or an i.i.d. stamp without a passing autocorrelation check is REFUSED."""
    if not isinstance(programme, str) or not programme:
        raise InferenceError("programme must be a non-empty name")
    if not isinstance(results, list) or not results:
        raise InferenceError("results must be a non-empty list")
    out = []
    for i, r in enumerate(results):
        name = r.get("name") if isinstance(r, dict) else None
        if not isinstance(r, dict) or not isinstance(name, str) or not name or "estimate" not in r:
            raise InferenceError(f"result {i} needs a name and an estimate")
        est = _real(r["estimate"], f"{name}: estimate")
        lo, hi = r.get("lower"), r.get("upper")
        if (lo is None) != (hi is None):
            raise InferenceError(f"{name}: give both lower and upper or neither")
        if lo is not None:
            lo, hi = _real(lo, f"{name}: lower"), _real(hi, f"{name}: upper")
            if not lo < hi:
                raise InferenceError(f"{name}: the interval has zero width or lower above upper: a degenerate interval is not a result")
        s = validate_stamp(r.get("inference"), name)
        if lo is not None and s["method"] in SYMMETRIC_METHODS and not lo <= est <= hi:
            raise InferenceError(f"{name}: the {s['method']} interval does not contain its own estimate (these intervals are centred on it)")
        if s["method"] == "iid" and s.get("purpose") != "comparison_only":
            _recheck_iid(name, r.get("series"), s)
        if s.get("purpose") == "comparison_only":
            raise InferenceError(f"result {name!r} carries a comparison-only i.i.d. stamp: not a programme inference method, refused")
        need = NEEDS.get(s["method"])
        line = f"{s['method']}" + (f", {need} {s[need]}" if need else ", reason: " + str(s.get("reason")) if s["method"] == "iid" else "") + f", level {s['level']}"
        if s.get("coverage_label"):
            line += " [nominal coverage not demonstrated: block-bootstrap intervals under-cover in simulation]"
        out.append({"name": name, "estimate": est, "interval": [lo, hi], "inference": s, "inference_line": line})
    return {"programme": programme, "n_results": len(out), "results": out, "evidence_class": "theorem (asymptotic); finite-sample coverage: simulation only"}
