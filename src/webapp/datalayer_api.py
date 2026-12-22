"""The research data layer's endpoints (``src/research/datalayer.py``; MASTER_SPEC section 5.1). Every route works on data the caller posts and keeps nothing: it is a calculator for the layer's point-in-time rules.

``GET  /api/data/layer/catalog``     the conventions (adjustment, delisting policies, quality formula) and what each route takes
``POST /api/data/layer/bitemporal``  ``records`` of (entity, valid_time, known_time, value) and a ``query``: ``as_of`` (the values known at ``known_at``), ``history`` (every revision of one value), ``snapshot`` (the hash of what was known)
``POST /api/data/layer/adjust``      an unadjusted ``close`` with split/dividend ``actions``; ``known_at`` gives the adjustment a researcher had on that date
``POST /api/data/layer/delisting``   a return series ended at a delisting date under an explicit policy (``supplied``, ``zero_optimistic``, ``performance_loss``)
``POST /api/data/layer/align``       several markets' values joined to decision times by availability, with their ages
``POST /api/data/layer/quality``     the data-quality score of one series with the checks behind it
``POST /api/data/layer/pipeline``    a posted chain of stage records (data -> ... -> retraining) validated for order, look-ahead, outcome timing and, for a prospective run, recording before the first outcome
``POST /api/data/layer/stream``      sequential evidence on bounded outcomes taken one at a time (``values``, ``lower``, ``upper``): the evidence after each outcome

Replies carry the provenance envelope with source ``user_file`` (the data are the caller's) and the assumptions the result rests on.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from ..utils.timeparse import time_index
from ..assets import common
from ..research import datalayer as dl
from ..research import pipeline as pl
from ..research.contracts import is_numeric_time
from ..validation import sequential as sq
from .api import ApiError
from .typed import only as _only
from .payload import clean

MAX_ROWS = 20000
NOTE = "A calculator over the data you post: nothing is stored. The adjustment, delisting and quality conventions are stated in the catalogue; none is a statement about a particular security."


def _list(body: dict, key: str, minimum: int = 1, maximum: int = MAX_ROWS) -> list:
    v = body.get(key)
    if not isinstance(v, list) or not (minimum <= len(v) <= maximum):
        raise ApiError(f"{key} must be a list of {minimum}..{maximum} items")
    return v


def _floats(values: list, key: str) -> list[float]:
    out = []
    for x in values:
        if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(float(x)):
            raise ApiError(f"{key} must contain finite numbers")
        out.append(float(x))
    return out


def _dates(values: list, key: str) -> pd.DatetimeIndex:
    try:
        for v in values:
            if is_numeric_time(v) or not isinstance(v, str):
                raise ApiError(f"{key} must be date strings such as '2024-01-31', not {type(v).__name__}: a number would be read as nanoseconds since 1970")
        return time_index(values, key, ApiError)
    except (ValueError, TypeError, OverflowError):
        raise ApiError(f"{key} must be dates") from None


def _env(name: str, data: dict, notes: list[str]) -> dict:
    return clean(common.envelope(name, data, {"datalayer": "user_file"}, [], None, notes + [NOTE]))


class DataLayerApi:
    def __init__(self, app=None, ml=None):
        self.app = app

    def get_routes(self) -> dict:
        return {"/api/data/layer/catalog": self.catalog}

    def post_routes(self) -> dict:
        return {"/api/data/layer/bitemporal": self.bitemporal, "/api/data/layer/adjust": self.adjust, "/api/data/layer/delisting": self.delisting,
                "/api/data/layer/align": self.align, "/api/data/layer/quality": self.quality, "/api/data/layer/pipeline": self.pipeline, "/api/data/layer/stream": self.stream}

    def catalog(self, q: dict) -> dict:
        if q:
            raise ApiError("/api/data/layer/catalog takes no settings")
        return clean({"routes": ["bitemporal", "adjust", "delisting", "align", "quality", "pipeline", "stream"], "stages": list(pl.STAGES), "delisting_policies": ["supplied", "zero_optimistic", "performance_loss"], "action_kinds": ["split", "dividend"],
                      "adjustment_convention": dl.__doc__.split("Corporate-action adjustment convention")[1].split("\n\n")[0].split("):", 1)[1].strip().replace("\n", " "), "quality_definition": dl.QUALITY_DEFINITION, "notes": [NOTE]})

    def bitemporal(self, body: dict) -> dict:
        _only(body, {"series", "records", "query"}, "/api/data/layer/bitemporal")
        recs = _list(body, "records")
        q = body.get("query")
        if not isinstance(q, dict):
            raise ApiError("query must be an object with kind: as_of | history | snapshot")
        store = dl.BitemporalStore()
        name = str(body.get("series") or "series")
        try:
            for r in recs:
                if not isinstance(r, dict) or not {"entity", "valid_time", "known_time"} <= set(r):
                    raise ApiError("each record needs entity, valid_time, known_time and value")
                v = r.get("value")
                if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float))):
                    raise ApiError("value must be a number or null")
                store.append(name, r["entity"], r["valid_time"], r["known_time"], v)
            kind = q.get("kind")
            if kind == "as_of":
                df = store.as_of(name, q.get("entity"), q["known_at"])
                data = {"query": kind, "known_at": str(q["known_at"]), "rows": df.assign(valid_time=df["valid_time"].astype(str), known_time=df["known_time"].astype(str)).to_dict("records")}
            elif kind == "history":
                h = store.history(name, q["entity"], q["valid_time"])
                data = {"query": kind, "revisions": h.assign(known_time=h["known_time"].astype(str)).to_dict("records")}
            elif kind == "snapshot":
                s = store.snapshot(name, q["known_at"])
                data = {"query": kind, "known_at": s["known_at"], "rows": s["rows"], "sha256": s["sha256"]}
            else:
                raise ApiError("query.kind must be as_of, history or snapshot")
        except KeyError as error:
            raise ApiError(f"query lacks {error.args[0]!r}") from None
        except (dl.DataLayerError, ValueError, TypeError) as error:
            raise ApiError(str(error)) from None
        return _env("data_bitemporal", data, ["valid_time is what a value describes; known_time is when it could first be used. A row known after known_at is invisible."])

    def adjust(self, body: dict) -> dict:
        _only(body, {"dates", "close", "actions", "known_at"}, "/api/data/layer/adjust")
        close = pd.Series(_floats(_list(body, "close", 2), "close"), index=_dates(_list(body, "dates", 2), "dates"))
        if len(close) != len(body["dates"]) or close.index.has_duplicates:
            raise ApiError("dates must be unique and as many as close")
        acts = body.get("actions") or []
        if not isinstance(acts, list) or not all(isinstance(a, dict) for a in acts):
            raise ApiError("actions must be a list of {ex_date, kind, value}")
        try:
            frame = pd.DataFrame(acts) if acts else None
            out = dl.adjust_prices(close, frame, body.get("known_at"))
        except (dl.DataLayerError, ValueError, TypeError, KeyError) as error:
            raise ApiError(str(error)) from None
        rows = [{"date": str(i.date()), **{c: (None if pd.isna(v) else float(v)) for c, v in r.items()}} for i, r in out.iterrows()]
        return _env("data_adjust", {"rows": rows, "known_at": body.get("known_at")}, ["Adjusted returns equal total returns with dividends reinvested at the ex-date close; with known_at only actions up to that date are used."])

    def delisting(self, body: dict) -> dict:
        _only(body, {"dates", "returns", "delist_date", "policy", "delist_return"}, "/api/data/layer/delisting")
        r = pd.Series(_floats(_list(body, "returns"), "returns"), index=_dates(_list(body, "dates"), "dates"))
        if len(r) != len(body["dates"]):
            raise ApiError("dates and returns must have the same length")
        if "delist_date" not in body or "policy" not in body:
            raise ApiError("delist_date and policy are required: there is no default treatment of a delisting")
        dr = body.get("delist_return")
        if dr is not None and (isinstance(dr, bool) or not isinstance(dr, (int, float))):
            raise ApiError("delist_return must be a number")
        try:
            out = dl.apply_delisting(r, body["delist_date"], str(body["policy"]), dr)
        except (dl.DataLayerError, ValueError, TypeError) as error:
            raise ApiError(str(error)) from None
        data = {"returns": [{"date": str(i.date()), "return": float(v)} for i, v in out["returns"].items()], "terminal_return": out["terminal_return"], "policy": out["policy"], "assumption": out["assumption"]}
        return _env("data_delisting", data, [out["assumption"]])

    def align(self, body: dict) -> dict:
        _only(body, {"series", "decision_times", "max_age_hours"}, "/api/data/layer/align")
        s = body.get("series")
        if not isinstance(s, dict) or not (1 <= len(s) <= 20):
            raise ApiError("series must be an object of 1..20 named lists of {available_at, value}")
        frames = {}
        for name, rows in s.items():
            if not isinstance(rows, list) or not rows or len(rows) > MAX_ROWS or not all(isinstance(r, dict) and {"available_at", "value"} <= set(r) for r in rows):
                raise ApiError(f"series {name!r} must be a non-empty list of {{available_at, value}}")
            _floats([r["value"] for r in rows], f"series {name!r} values")
            frames[str(name)] = pd.DataFrame(rows)[["available_at", "value"]]
        times = _list(body, "decision_times", 1, 2000)
        ma = body.get("max_age_hours")
        if ma is not None and (isinstance(ma, bool) or not isinstance(ma, (int, float)) or not (0 < ma < 1e6)):
            raise ApiError("max_age_hours must be a positive number")
        try:
            out = dl.align_asof(frames, times, None if ma is None else pd.Timedelta(hours=float(ma)))
        except (dl.DataLayerError, ValueError, TypeError) as error:
            raise ApiError(str(error)) from None
        rows = [{"decision": str(i), **{c: (None if pd.isna(v) else float(v)) for c, v in r.items()}} for i, r in out.iterrows()]
        return _env("data_align", {"rows": rows}, ["Each value is the latest one whose availability time is not after the decision time; age is in hours; values older than max_age_hours are missing, not carried."])

    def quality(self, body: dict) -> dict:
        _only(body, {"dates", "close", "asset_class"}, "/api/data/layer/quality")
        close = pd.Series(_floats(_list(body, "close", 2), "close"), index=_dates(_list(body, "dates", 2), "dates"))
        if len(close) != len(body["dates"]):
            raise ApiError("dates and close must have the same length")
        ac = body.get("asset_class", "equity")
        if ac not in ("equity", "crypto", "fx", "futures", "index"):
            raise ApiError("asset_class must be one of equity, crypto, fx, futures, index")
        try:
            sc = dl.quality_score(close.to_frame("close"), "series", asset_class=ac)
        except (dl.DataLayerError, ValueError, TypeError) as error:
            raise ApiError(str(error)) from None
        return _env("data_quality", sc.as_dict(), ["The score is a stated heuristic (see the definition), not a calibrated measure of forecast error."])

    def pipeline(self, body: dict) -> dict:
        _only(body, {"run_id", "decision_time", "mode", "records"}, "/api/data/layer/pipeline")
        recs = _list(body, "records", 1, 500)
        try:
            run = pl.PipelineRun(str(body.get("run_id") or "run"), body["decision_time"], str(body.get("mode") or "batch"))
            for r in recs:
                if not isinstance(r, dict) or not {"stage", "artifact_id", "as_of"} <= set(r):
                    raise ApiError("each record needs stage, artifact_id and as_of")
                parents = r.get("parents") or []
                if not isinstance(parents, list):
                    raise ApiError("parents must be a list of artifact ids")
                run.add(str(r["stage"]), str(r["artifact_id"]), r["as_of"], parents=[str(p) for p in parents], recorded_at=r.get("recorded_at"))
        except KeyError as error:
            raise ApiError(f"missing {error.args[0]!r}") from None
        except (pl.PipelineError, ValueError, TypeError) as error:
            raise ApiError(str(error)) from None
        return _env("data_pipeline", run.summary() | {"stages": list(pl.STAGES)}, ["The chain is checked, not executed: it says whether the records can belong to a leak-free run, not whether the models behind them are any good."])

    def stream(self, body: dict) -> dict:
        _only(body, {"values", "lower", "upper", "null_mean", "alpha"}, "/api/data/layer/stream")
        vals = _floats(_list(body, "values", 2, 5000), "values")

        def num(key, default=None):
            v = body.get(key, default)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                raise ApiError(f"{key} must be a finite number")
            return float(v)
        lo, hi, alpha = num("lower"), num("upper"), num("alpha", 0.05)
        if not 0 < alpha < 1:
            raise ApiError("alpha must be inside (0, 1)")
        try:
            pl.StreamEvaluator(lo, hi, num("null_mean", 0.0), alpha)                    # validates the bounds and the null
            for v in vals:
                if not lo <= v <= hi:
                    raise ApiError(f"outcome {v} is outside [{lo}, {hi}]: the bounds are part of the guarantee")
            r = sq.sequential_mean_test(np.asarray(vals), num("null_mean", 0.0), lo, hi, alpha=alpha, side="greater", grid=101, every=1)
        except (pl.PipelineError, ValueError) as error:
            raise ApiError(str(error)) from None
        e = np.exp(np.asarray(r["log_e_mixture"], float))                                # the path of one pass equals the evidence after each outcome (predictable betting, tested)
        path = [{"step": i + 1, "final_e": float(e[i]), "rejected": bool(e[i] >= 1.0 / alpha)} for i in range(len(vals))]
        keep = path if len(path) <= 400 else path[::max(1, len(path) // 400)] + [path[-1]]
        return _env("data_stream", {"path": keep, "final": path[-1], "bounds": [lo, hi]}, ["Anytime-valid: the evidence after each outcome holds however often it is looked at; the bounds are part of the guarantee and outcomes outside them are refused."])
