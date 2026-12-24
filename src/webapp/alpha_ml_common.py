"""Shared plumbing of the Alpha Lab and ML Lab expansion endpoints (MASTER_SPEC sections 13 and 14): a declarative request schema that is validated strictly, result blocks the page draws generically, job handling
for slow requests and the data sources.

Every analysis ("kind") declares its fields once (:class:`Fld`); the same declaration drives the catalogue the page builds its form from and the validation of the request, so the two cannot drift apart.
Validation is strict: JSON booleans are not numbers, strings are not numbers, ``null`` is refused for a number, unknown keys are refused, every number is finite and inside its declared range, every list has
a declared length, and caps are checked BEFORE anything is allocated. A request that the estimate says would take longer than ``SYNC_SECONDS`` runs as a background job (``app.submit_task``); one over
``JOB_SECONDS`` is refused with the estimate.

Sources (echoed in the payload and drawn by the page): ``simulated`` (a seeded synthetic world whose truth is stated: it shows whether a method recovers what was put in, and says nothing about any market),
``platform`` (the platform's bundled daily prices, HISTORICAL, restricted to the TRAIN and VALIDATION part of the default segment plan: the test and forward segments are protected and never read here) and
``user_file`` (numbers typed into the request).
"""

from __future__ import annotations

from src.utils.numeric import checked_counts

import math
import re
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from ..assets import common
from ..ml.splitters import segment_plan
from .api import ApiError
from .handoff import enforce as handoff_enforce
from .handoff import split as handoff_split
from .payload import clean

SYNC_SECONDS, JOB_SECONDS = 6.0, 300.0
SOURCE_TEXT = {"simulated": "SIMULATED: a seeded synthetic world with a known truth (assumptions stated); not a market",
               "platform": "HISTORICAL: the platform's bundled daily prices, train and validation segments only (the protected test and forward segments are not read)",
               "user_file": "Numbers typed into the request"}
TEXT_RE = re.compile(r"[A-Za-z0-9_ ,.;:+\-/@|]*\Z")


@dataclass
class Fld:
    """One request field. ``type``: ``number``, ``int``, ``select`` (``options``: list of values), ``check``, ``text`` (restricted charset, ``hi`` = max length), ``nums`` (list of numbers: ``n_min``..``n_max`` of
    them, each in ``lo``..``hi``). ``show``: ``(key, [values])`` (the page shows the field only then; validation still applies)."""

    key: str
    label: str
    type: str
    default: object
    lo: float | None = None
    hi: float | None = None
    options: list | None = None
    help: str = ""
    show: tuple | None = None
    n_min: int = 1
    n_max: int = 20

    def spec(self) -> dict:
        d = {"key": self.key, "label": self.label, "type": self.type, "default": self.default, "help": self.help}
        for k in ("lo", "hi", "options", "show", "n_min", "n_max"):
            v = getattr(self, k)
            if v is not None and not (k in ("n_min", "n_max") and self.type != "nums"):
                d[k] = list(v) if k == "show" else v
        return d


@dataclass
class Result:
    blocks: list
    source: str = "simulated"
    description: str = ""
    reading: str = ""
    warnings: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    data: dict = field(default_factory=dict)


@dataclass
class Kind:
    id: str
    label: str
    rows: tuple
    fields: list
    run: Callable
    est: Callable | None = None
    summary: str = ""


# ------------------------------------------------------------------------------------------------------------------ validation
def check_value(f: Fld, raw):
    k = f.key
    if f.type in ("number", "int"):
        if raw is None:
            raise ApiError(f"{k} must be a number, not null")
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise ApiError(f"{k} must be a number")
        try:
            v = float(raw)
        except OverflowError:                                                                  # an integer of 400 digits is not a float: a 400, never a 500
            raise ApiError(f"{k} is too large to be a number") from None
        if not math.isfinite(v):
            raise ApiError(f"{k} must be finite")
        if (f.lo is not None and v < f.lo) or (f.hi is not None and v > f.hi):
            raise ApiError(f"{k} must be between {f.lo:g} and {f.hi:g}")
        if f.type == "int":
            if v != int(v):
                raise ApiError(f"{k} must be a whole number")
            return int(v)
        return v
    if f.type == "select":
        if isinstance(raw, bool) or not isinstance(raw, str) or raw not in f.options:
            raise ApiError(f"{k} must be one of {list(f.options)}")
        return raw
    if f.type == "check":
        if not isinstance(raw, bool):
            raise ApiError(f"{k} must be true or false")
        return raw
    if f.type == "text":
        if not isinstance(raw, str):
            raise ApiError(f"{k} must be text")
        if len(raw) > (f.hi or 200) or not TEXT_RE.match(raw):
            raise ApiError(f"{k} must be at most {int(f.hi or 200)} characters of letters, digits and , . ; : + - / _ @ |")
        return raw
    if f.type == "nums":
        if not isinstance(raw, list) or not f.n_min <= len(raw) <= f.n_max:
            raise ApiError(f"{k} must be a list of {f.n_min} to {f.n_max} numbers")
        out = []
        for x in raw:
            if isinstance(x, bool) or not isinstance(x, (int, float)):
                raise ApiError(f"{k} must hold finite numbers")
            try:
                finite = math.isfinite(float(x))                                  # an integer of 400 digits raises OverflowError here, not an ApiError (an HTTP 500 on a route without a wrapper)
            except OverflowError:
                finite = False
            if not finite:
                raise ApiError(f"{k} must hold finite numbers")
            if (f.lo is not None and x < f.lo) or (f.hi is not None and x > f.hi):
                raise ApiError(f"{k} entries must be between {f.lo:g} and {f.hi:g}")
            out.append(float(x))
        return out
    raise ApiError(f"unknown field type {f.type}")


def validate(kind: Kind, body: dict) -> dict:
    keys = {f.key for f in kind.fields} | {"kind"}
    extra = set(body) - keys
    if extra:
        raise ApiError(f"'{kind.id}' has no setting {sorted(extra)[0]!r}; it takes {sorted(keys - {'kind'})}")
    out = {}
    for f in kind.fields:
        out[f.key] = check_value(f, body[f.key]) if f.key in body else f.default
    return out


def nums_to_list(v) -> list[float]:
    return list(v)


def split_names(text: str, limit: int) -> list[str]:
    names = [t for t in re.split(r"[\s,;]+", text.strip()) if t]
    if len(names) > limit:
        raise ApiError(f"at most {limit} names")
    return names


# ------------------------------------------------------------------------------------------------------------------ result blocks
def _cell(v, digits=5):
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "no"
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return float(v) if math.isfinite(float(v)) else None
    if isinstance(v, (pd.Timestamp,)):
        return str(v.date())
    if v is None:
        return None
    if isinstance(v, (tuple, list)) and len(v) <= 6 and all(isinstance(x, (int, float, np.floating, np.integer)) for x in v):
        return ", ".join("n/a" if not math.isfinite(float(x)) else f"{float(x):.4g}" for x in v)
    return str(v)


def kv(title: str, d: dict, note: str | None = None) -> dict:
    """A two-column table of a (nested, flattened) dict."""
    items: list = []

    def walk(o, prefix, depth):
        if isinstance(o, dict):
            for k, v in o.items():
                if depth < 3:
                    walk(v, f"{prefix} / {k}".strip(" /") if prefix else str(k), depth + 1)
        elif isinstance(o, (pd.Series, pd.DataFrame, np.ndarray)):
            return
        else:
            items.append([prefix.replace("_", " "), _cell(o)])

    walk(d, "", 0)
    return {"type": "kv", "title": title, "items": items[:120], "note": note}


def table(title: str, columns: list[str], rows: list, note: str | None = None, max_rows: int = 200) -> dict:
    return {"type": "table", "title": title, "columns": list(columns), "rows": [[_cell(c) for c in r] for r in rows[:max_rows]], "note": note, "truncated": len(rows) > max_rows}


def df_table(title: str, df: pd.DataFrame, index_label: str = "", note: str | None = None, max_rows: int = 200) -> dict:
    cols = [index_label or (df.index.name or "")] + [str(c) for c in df.columns]
    rows = [[str(i) if not isinstance(i, (int, float, np.integer, np.floating)) else i] + list(r) for i, r in zip(df.index, df.to_numpy(dtype=object))]
    return table(title, cols, rows, note, max_rows)


def thin(n: int, cap: int = 400) -> np.ndarray:
    return np.arange(n) if n <= cap else np.unique(np.linspace(0, n - 1, cap).astype(int))


def line(title: str, x, series: dict, xlabel: str = "", note: str | None = None, cap: int = 400) -> dict:
    x = list(x)
    ix = thin(len(x), cap)
    xs = [_cell(x[i]) for i in ix]
    return {"type": "line", "title": title, "x": xs, "xlabel": xlabel, "series": [{"name": n, "values": [_cell(np.asarray(v, dtype=float)[i]) if len(v) > i else None for i in ix]} for n, v in series.items()], "note": note}


def bars(title: str, labels, values, note: str | None = None) -> dict:
    return {"type": "bars", "title": title, "labels": [str(x) for x in labels][:60], "values": [_cell(float(v)) for v in list(values)[:60]], "note": note}


def df_heatmap(title: str, df: pd.DataFrame, note: str | None = None, diverging: bool = True, mid: float = 0.0, max_side: int = 40) -> dict:
    """A labelled matrix drawn as a heat map (a correlation matrix: diverging around 0, so a positive and a negative cell differ in colour, not only in shade). The numbers stay one click away: the card's
    Table view lists them. At most ``max_side`` rows and columns are kept (a longer matrix is cut, and ``truncated`` says so)."""
    d = df.iloc[:max_side, :max_side]
    return {"type": "heatmap", "title": title, "rows": [str(i) for i in d.index], "cols": [str(c) for c in d.columns], "values": [[_cell(float(v)) for v in r] for r in d.to_numpy(dtype=float)], "diverging": bool(diverging), "mid": float(mid),
            "origin": None, "note": note, "truncated": bool(df.shape[0] > max_side or df.shape[1] > max_side)}


def scatter(title: str, x, y, xlabel: str = "", ylabel: str = "", note: str | None = None, diagonal: bool = False, labels=None, cap: int = 600) -> dict:
    """Points (x, y), at most ``cap`` of them (a thinner, evenly spaced subset beyond that); ``diagonal`` adds the 45-degree line (calibration: nominal against realised)."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    idx = np.nonzero(ok)[0]
    idx = idx[thin(len(idx), cap)] if len(idx) else idx
    return {"type": "scatter", "title": title, "points": [{"x": float(x[i]), "y": float(y[i]), "label": (str(labels[i]) if labels is not None else "")} for i in idx], "xlabel": xlabel, "ylabel": ylabel, "diagonal": bool(diagonal), "origin": None, "note": note}


def histogram(title: str, values, bins: int = 30, xlabel: str = "", note: str | None = None, markers: dict | None = None) -> dict:
    """The empirical density of ``values`` (finite ones only; ``bins`` equal-width bins, at most 80) with optional vertical markers (``{"label": x}``, e.g. the observed statistic against its null)."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return text("Too few finite values to draw a distribution.", "warn")
    counts, edges = np.histogram(v, bins=int(min(max(bins, 2), 80)))
    return {"type": "histogram", "title": title, "counts": [int(c) for c in counts], "edges": [float(e) for e in edges], "xlabel": xlabel, "n": int(len(v)), "origin": None,
            "markers": [{"label": str(k), "x": float(x)} for k, x in (markers or {}).items() if np.isfinite(x)], "note": note}


def ranges(title: str, labels, low, high, point=None, ref: float | None = None, ref_label: str = "", note: str | None = None) -> dict:
    """A football-field chart: one horizontal range [low, high] per label with an optional point inside it and an optional reference line (e.g. the current price)."""
    rows = []
    for i, lab in enumerate(list(labels)[:40]):
        lo, hi = float(low[i]), float(high[i])
        rows.append({"label": str(lab), "low": lo if math.isfinite(lo) else None, "high": hi if math.isfinite(hi) else None, "point": (float(point[i]) if point is not None and math.isfinite(float(point[i])) else None)})
    return {"type": "ranges", "title": title, "rows": rows, "ref": (None if ref is None or not math.isfinite(ref) else {"value": float(ref), "label": ref_label}), "origin": None, "note": note}


ORIGIN_BLOCKS = ("heatmap", "scatter", "histogram", "ranges")
LAB_ORIGIN = {"simulated": ("synthetic_simulation", "simulator"), "platform": ("historical_descriptive", "dataset"), "user_file": ("user_supplied", "user_input")}
PLATFORM_DATASET = "platform bundled daily prices (train and validation segments)"


def stamp_origin(blocks: list, source: str, params: dict) -> list:
    """Declare the origin of each heatmap / scatter / histogram / ranges block (P31.1.01-02) from what the lab result itself says about its data (``Result.source``): a simulated world is
    ``synthetic_simulation`` and needs the request's integer seed; the platform's stored prices are ``historical_descriptive`` (the weaker of the two historical classes) naming the dataset; typed numbers are
    ``user_supplied``. A block is left with ``origin`` None (served and badged "unlabelled") when the facts needed for a truthful label (a simulation's seed) are not in the request; nothing is guessed."""
    cls_src = LAB_ORIGIN.get(source)
    seed = params.get("seed") if isinstance(params, dict) else None
    for b in blocks:
        if not isinstance(b, dict) or b.get("type") not in ORIGIN_BLOCKS or b.get("origin") is not None or cls_src is None:
            continue
        cls, data_source = cls_src
        o = {"class": cls, "data_source": data_source}
        if cls == "synthetic_simulation":
            if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
                continue
            o["seed"] = seed
        elif cls == "historical_descriptive":
            o["dataset_id"] = PLATFORM_DATASET
        b["origin"] = o
    return blocks


def text(msg: str, level: str = "note") -> dict:
    return {"type": "text", "text": msg, "level": level}


# ------------------------------------------------------------------------------------------------------------------ data
def platform_prices(app, min_assets: int = 5, min_days: int = 400) -> tuple[pd.DataFrame, dict]:
    """The bundled prices up to the END of the validation segment of the default segment plan (20% validation, 15% test, 15% forward counted from the end): nothing from the protected test and forward segments."""
    try:
        px = app.builder.default_bundle().prices.astype(float)
    except Exception as error:                                                                    # noqa: BLE001
        raise ApiError(f"the platform's bundled prices could not be loaded: {error}") from None
    px = px.dropna(axis=1, thresh=int(0.8 * len(px))).ffill().dropna(how="any")
    try:
        plan = segment_plan(px.index, min_train=252)
    except ValueError as error:
        raise ApiError(f"the platform's price history is too short to leave the protected test and forward segments untouched ({error}); use a simulated world") from None
    end = plan.bounds["validation"][1]
    out = px.iloc[:end]
    if out.shape[1] < min_assets or len(out) < min_days:
        raise ApiError(f"the platform's train and validation segments hold {out.shape[1]} assets and {len(out)} days; this analysis needs at least {min_assets} assets and {min_days} days; use a simulated world")
    info = {"first": str(out.index[0].date()), "last": str(out.index[-1].date()), "n_assets": int(out.shape[1]), "n_days": int(len(out)), "protected_segments_start": str(plan.dates[plan.bounds["test"][0]].date())}
    return out, info


@checked_counts(positive=('horizon',), whole=('horizon',))
def compound_forward(returns: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """The return over the ``horizon`` periods AFTER each date (NaN at the end)."""
    if int(horizon) <= 1:
        return returns.shift(-1)
    logr = np.log1p(returns)
    return np.expm1(logr.rolling(int(horizon)).sum().shift(-int(horizon)))


# ------------------------------------------------------------------------------------------------------------------ routes
class LabRoutes:
    """Routes ``GET /api/<lab>/catalog`` and ``POST /api/<lab>/<tab>`` for a registry ``tabs: {tab: [Kind, ...]}``."""

    def __init__(self, app, lab: str, title: str, tabs: dict, rows: list, references: dict, limitations: list, limits: dict):
        self.app, self.lab, self.title, self.tabs, self.rows, self.references, self.limitations, self.limits = app, lab, title, tabs, rows, references, limitations, limits
        self.index = {t: {k.id: k for k in kinds} for t, kinds in tabs.items()}

    def get_routes(self) -> dict:
        return {f"/api/{self.lab}/catalog": self.catalog}

    def post_routes(self) -> dict:
        return {f"/api/{self.lab}/{t}": self._route(t) for t in self.tabs}

    def catalog(self, query=None) -> dict:
        tabs = {t: [{"id": k.id, "label": k.label, "rows": list(k.rows), "summary": k.summary, "fields": [f.spec() for f in k.fields]} for k in kinds] for t, kinds in self.tabs.items()}
        data = {"title": self.title, "tabs": tabs, "rows": [{"id": i, "label": label, "status": s, "where": w} for i, label, s, w in self.rows], "references": self.references, "limitations": self.limitations,
                "limits": {**self.limits, "sync_seconds": SYNC_SECONDS, "job_seconds": JOB_SECONDS}, "source_texts": SOURCE_TEXT}
        return clean(common.envelope(f"{self.lab}_catalog", data, {"result": "platform"}, None, None, ["Every result names its source: simulated worlds have a known truth; the platform's prices are historical and restricted to the train and validation segments."]))

    def _route(self, tab: str):
        def route(body):
            try:
                if not isinstance(body, dict):
                    raise ApiError(f"/api/{self.lab}/{tab} takes a JSON object")
                kid = body.get("kind")
                if isinstance(kid, bool) or not isinstance(kid, str) or kid not in self.index[tab]:
                    raise ApiError(f"kind must be one of {list(self.index[tab])}")
                kind = self.index[tab][kid]
                body, handoff = handoff_split(body)                                         # an optional hand-off record is checked against the table by the receiving API itself
                params = validate(kind, body)
                record = self._check_handoff(handoff, tab, kid, params, body)
                seconds = float(kind.est(params)) if kind.est else 0.5
                if seconds > JOB_SECONDS:
                    raise ApiError(f"that request would take about {seconds:.0f} s (limit {JOB_SECONDS:.0f} s): reduce the sizes, replications or bootstraps")
                if seconds <= SYNC_SECONDS:
                    return self._reply(tab, kind, params, record)
                return self.app.submit_task(f"{self.lab}: {kid} (~{seconds:.0f} s)", lambda progress: self._reply(tab, kind, params, record))
            except ApiError:
                raise
            except (ValueError, KeyError, TypeError, OverflowError, ZeroDivisionError, np.linalg.LinAlgError, MemoryError, FloatingPointError, ImportError, IndexError) as error:
                raise ApiError(str(error)) from None
        return route

    def _check_handoff(self, handoff, tab: str, kid: str, params: dict, posted: dict) -> dict | None:
        """The enforced hand-off record of a request that carries one (``None`` without). Receivers that can verify asset order, currency or a model version override :meth:`_handoff_context`."""
        if handoff is None:
            return None
        return handoff_enforce(handoff, self.lab, tab, kid, params, posted, **self._handoff_context(handoff, tab, kid, params))

    def _handoff_context(self, handoff: dict, tab: str, kid: str, params: dict) -> dict:
        return {}

    def _reply(self, tab: str, kind: Kind, params: dict, handoff: dict | None = None) -> dict:
        try:
            res = kind.run(self.app, params)
        except ApiError:
            raise
        except (ValueError, KeyError, TypeError, OverflowError, ZeroDivisionError, np.linalg.LinAlgError, MemoryError, FloatingPointError, ImportError, IndexError) as error:
            raise ApiError(str(error)) from None
        data = {"tab": tab, "view": kind.id, "label": kind.label, "rows": list(kind.rows), "description": res.description, "reading": res.reading, "blocks": stamp_origin(res.blocks, res.source, params), "params": params, "source_text": SOURCE_TEXT.get(res.source, res.source), **res.data}
        if handoff is not None:
            data["handoff_check"] = handoff
        if self.lab == "mllab" and not (data.get("manifest") or {}).get("request_hash"):
            from .ml_kinds_data import manifest                                  # every ML lab result carries a manifest: request hash, seed and library versions (data hash when a panel was used)

            data["manifest"] = {**manifest(kind.id, params, None), "data_hash": None, "data_source": "generated deterministically from the request (seed and sizes) or typed into it: the request hash identifies the data"}
        return clean(common.envelope(f"{self.lab}_{tab}", data, {"result": res.source}, res.warnings, None, res.notes))
