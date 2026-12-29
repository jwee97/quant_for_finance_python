"""The research-data-infrastructure endpoints (PHASE_II section 24, first wave: P24.01.01-03, P24.02.01, P24.06.01).

``GET  /api/dataplatform/registry``   the provider registry: one row per (provider, dataset) with licence record, rights registry (access / storage / research / redistribution / derived outputs / retention /
                                      attribution; ``unknown`` is denied), origin class, quarantine flag and capability evidence (``as_of`` optional: the clock of the 30-day staleness rule). No network request is made.
``GET  /api/dataplatform/gate``       the licence-gate report (P24.14.01): mode (shadow by default; enforce only by explicit configuration), every export and writer path with the operation it performs and what the gate
                                      would refuse (evaluated, not observed), the row x operation matrix with reviewer and clause, the shadow log (observed calls to ``guard``), the scan for unrouted paths. Read-only.
``GET  /api/dataplatform/rawstore``   the integrity audit of the raw store under ``data/user/rawstore`` (read-only; an absent store is an empty one)
``GET  /api/dataplatform/quality``    ``dataset=platform|market`` (+ ``series``): the data-quality dimension x check matrix of a dataset, or the full report of one series. No composite score.
``POST /api/dataplatform/quality``    ``{dates, close, [high, low, open, volume], asset_class, as_of, max_age_days, jump, stale_run}``: the dimension report of posted data, plus the legacy quality_score labelled
                                      'uncalibrated heuristic'. Strictly typed: booleans are not numbers, NaN is a missing value only as JSON null, unknown keys are refused by name, sizes are capped.

Nothing is stored, fetched, deleted or repaired by these routes.
"""

from __future__ import annotations

import math

import pandas as pd

from ..dataplatform import gate
from ..dataplatform import quality as q
from ..dataplatform import registry
from ..dataplatform.rawstore import RawStore
from ..utils.timeparse import is_numeric_time, parse_time, time_index
from .api import ApiError
from .payload import clean
from .typed import choice, items, num, only
from .viz import registry as viz_registry

MAX_ROWS = 20000
MAX_SERIES = 400
ASSET_CLASSES = ("equity", "etf", "crypto", "fx", "futures", "index")
COLUMNS = ("close", "open", "high", "low", "volume")


def _date_arg(v, key: str):
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, str) or not v or len(v) > 40 or is_numeric_time(v):
        raise ApiError(f"{key} must be a date string such as '2026-12-23'")
    return parse_time(v, key, ApiError)


def _series(body: dict, key: str, n: int, required: bool = False):
    v = body.get(key)
    if v is None:
        if required:
            raise ApiError(f"{key} is required")
        return None
    if not isinstance(v, list) or len(v) != n:
        raise ApiError(f"{key} must be a list with the same length as dates ({n})")
    out = []
    for x in v:
        if x is None:
            out.append(float("nan"))
        elif isinstance(x, bool) or not isinstance(x, (int, float)) or (isinstance(x, float) and math.isinf(x)):
            raise ApiError(f"{key} holds numbers or null only (no booleans, strings or infinities)")
        elif isinstance(x, float) and math.isnan(x):
            raise ApiError(f"{key}: use null for a missing value")
        else:
            out.append(float(x))
    return out


class DataPlatformApi:
    def __init__(self, app=None, ml=None):
        self.app = app

    def get_routes(self) -> dict:
        return {"/api/dataplatform/registry": self.registry, "/api/dataplatform/gate": self.gate_report, "/api/dataplatform/rawstore": self.rawstore, "/api/dataplatform/quality": self.quality_get}

    def post_routes(self) -> dict:
        return {"/api/dataplatform/quality": self.quality_post}

    def registry(self, q_: dict | None = None) -> dict:
        as_of = _date_arg((q_ or {}).get("as_of") or None, "as_of")
        try:
            return clean(registry.build(self.app.root if self.app else None, as_of))
        except registry.RegistryError as error:
            raise ApiError(str(error)) from None

    def gate_report(self, q_: dict | None = None) -> dict:
        only(q_ or {}, set(), "/api/dataplatform/gate")
        try:
            merged = gate.ShadowLog()                                                          # entries of the process default log (direct gate calls) followed by the web requests recorded for THIS app
            for entry in (*gate.LOG.entries(), *(getattr(self.app, "shadow_log", None) or gate.ShadowLog()).entries()):
                merged._d.append(entry)
            return clean(gate.report(log=merged))          # scans the repository this code runs from, not the user data root
        except gate.GateError as error:
            raise ApiError(str(error)) from None

    def rawstore(self, q_: dict | None = None) -> dict:
        root = self.app.root / "data" / "user" / "rawstore"
        rep = RawStore(root).audit()
        rep["root"] = "data/user/rawstore"
        return clean({"audit": rep, "note": "Read-only integrity audit: every object is re-hashed. Responses are stored byte for byte; nothing is updated or deleted."})

    def quality_get(self, q_: dict | None = None) -> dict:
        from .health_api import DATASETS, HealthApi

        q_ = q_ or {}
        name = str(q_.get("dataset") or "platform")
        if name not in DATASETS:
            raise ApiError("dataset must be one of: " + ", ".join(DATASETS))
        frames, classes, expected, as_of, note = HealthApi(self.app)._dataset(name)
        series = str(q_.get("series") or "")
        if not frames and not series:
            return clean({"dataset": name, "note": note, "matrix": {d: {} for d in q.DIMENSIONS}, "dimensions": list(q.DIMENSIONS), "n_series": 0, "flagged": {}, "composite_score": None, "score_note": q.NO_SCORE_NOTE,
                          "legacy_quality_score_label": q.UNCALIBRATED_LABEL, "empty": True})
        try:
            if series:
                if series not in frames:
                    raise ApiError("unknown series")
                rep = q.assess(frames[series], series, asset_class=classes.get(series, "equity") if classes else "equity", as_of=as_of, expected_index=expected)
                return clean({"dataset": name, "note": note, "report": rep.as_dict()})
            panel = q.assess_panel(frames, asset_class=classes if classes else "equity", as_of=as_of, expected_index=expected)
        except (q.QualityError, ValueError) as error:
            raise ApiError(str(error)) from None
        flagged = {k: [{"check": c["check"], "dimension": c["dimension"], "n_flagged": c["n_flagged"], "severity": c["severity"]} for c in v["checks"] if c["applicable"] and c["n_flagged"]] for k, v in panel["series"].items()}
        return clean({"dataset": name, "note": note, "matrix": panel["matrix"], "dimensions": panel["dimensions"], "n_series": panel["n_series"], "flagged": {k: v for k, v in flagged.items() if v},
                      "composite_score": None, "score_note": panel["score_note"], "legacy_quality_score_label": q.UNCALIBRATED_LABEL})

    def quality_post(self, body: dict) -> dict:
        only(body, {"dates", "close", "open", "high", "low", "volume", "asset_class", "as_of", "max_age_days", "jump", "stale_run", "calendar"}, "/api/dataplatform/quality")
        dates = items(body, "dates", MAX_ROWS, minimum=1)
        if any(isinstance(d, bool) or not isinstance(d, str) or is_numeric_time(d) for d in dates):
            raise ApiError("dates must be date strings such as '2024-01-31', not numbers: a number would be read as nanoseconds since 1970")
        try:
            idx = time_index(dates, "dates", ApiError)
        except (ValueError, TypeError, OverflowError):
            raise ApiError("dates must be dates") from None
        cols = {k: _series(body, k, len(dates), required=(k == "close")) for k in COLUMNS}
        frame = pd.DataFrame({k: v for k, v in cols.items() if v is not None}, index=idx)
        ac = choice(body, "asset_class", ASSET_CLASSES, "equity")
        as_of = _date_arg(body.get("as_of"), "as_of")
        max_age = num(body, "max_age_days", None, 0, 36500, nullable=True)
        jump = num(body, "jump", 0.4, 1e-6, 100.0)
        stale = num(body, "stale_run", 5, 2, 1000, integer=True)
        cal = body.get("calendar")
        if cal is not None and cal not in ("US", "TARGET", "GBLO"):
            raise ApiError("calendar must be one of US, TARGET, GBLO or null")
        try:
            rep = q.assess(frame, "posted", asset_class=ac, as_of=as_of, max_age_days=max_age, jump=jump, stale_run=stale, calendar=cal)
        except q.QualityError as error:
            raise ApiError(str(error)) from None
        out = rep.as_dict()
        legacy = None
        try:
            from ..research import datalayer as dl

            if len(frame) >= 2:
                legacy = dl.quality_score(frame[["close"]], "posted", asset_class=ac).as_dict()
        except (ValueError, TypeError):
            legacy = None
        out["legacy_quality_score"] = legacy
        out["source_class"] = "user_provided"
        return clean(out)


# Gate stage round 6: a SERVER-SIDE dataset resolver for the visualisation export. The datasets behind the exported figure are decided from the builder's registered ORIGIN, never from a client claim: a builder whose origin
# is a closed form, a numerical or a simulation of in-process synthetic data carries no provider rows ("simulated/fundamentals" is the registry row for simulated data, the only simulated row); any other origin
# (a dataset-driven builder), an unknown builder or an undeterminable request has no datasets, and unknown is denied.
SYNTHETIC_ORIGINS = ("synthetic_simulation", "analytical", "numerical", "simulation_recovery")


def viz_export_datasets(request) -> tuple | None:
    key = request.get("builder") if isinstance(request, dict) else None
    entry = viz_registry.REGISTRY.get(key) if isinstance(key, str) else None
    if entry is None or entry.get("origin") not in SYNTHETIC_ORIGINS:
        return None
    return ("simulated/fundamentals",)


gate.register_route_datasets("/api/viz/export", viz_export_datasets)
