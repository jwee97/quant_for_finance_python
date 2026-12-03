"""Registry of the library's demonstrable methods: one entry per method with its parameters (types and caps), assumptions, references and the function that runs it.

The web API (``src/webapp/mathlib_api.py``) and the page (``static/mathlib.js``) are generated from this registry, so a method that is listed here is runnable from the page with the same validated
parameters the tests use, and a parameter has exactly one definition. A method function takes a dict of validated parameters and returns a *result*: ``summary`` rows, ``tables``, ``charts`` and
``checks`` (analytical comparisons) and ``notes``; ``source`` says whether the data were generated here (``simulated``) or supplied by the user (``user_file``).
"""

from __future__ import annotations

import math
from typing import Callable

AREAS: dict[str, dict] = {}
METHODS: dict[str, dict] = {}
SERIES_MAX = 5000


# ------------------------------------------------------------------------------------------------------------------------------------------ parameter specs
def num(key: str, label: str, default: float, lo: float, hi: float, help: str = "") -> dict:
    return {"key": key, "label": label, "type": "number", "default": default, "min": lo, "max": hi, "help": help}


def integer(key: str, label: str, default: int, lo: int, hi: int, help: str = "") -> dict:
    return {"key": key, "label": label, "type": "int", "default": default, "min": lo, "max": hi, "help": help}


def select(key: str, label: str, options: list[tuple[str, str]], default: str | None = None, help: str = "") -> dict:
    return {"key": key, "label": label, "type": "select", "options": [{"value": v, "label": t} for v, t in options], "default": default or options[0][0], "help": help}


def series(key: str, label: str, help: str = "", max_len: int = SERIES_MAX) -> dict:
    return {"key": key, "label": label, "type": "series", "default": [], "max_len": max_len, "help": help or "Optional: your own numbers (one per observation); leave empty to use the generated data."}


def area(id_: str, title: str, section: str, blurb: str) -> None:
    AREAS[id_] = {"id": id_, "title": title, "section": section, "blurb": blurb}


def method(area_id: str, id_: str, title: str, summary: str, params: list[dict], assumptions: list[str], references: list[str], requirement: str = "") -> Callable:
    def deco(fn: Callable) -> Callable:
        key = f"{area_id}.{id_}"
        METHODS[key] = {"id": id_, "area": area_id, "key": key, "title": title, "summary": summary, "params": params, "assumptions": assumptions, "references": references, "requirement": requirement, "fn": fn}
        return fn
    return deco


class ParamError(ValueError):
    pass


def validate(spec: dict, raw: dict | None) -> dict:
    """Validated parameter values: unknown keys refused, numbers range-checked, selects restricted to their options, series checked for finiteness and length."""
    raw = dict(raw or {})
    allowed = {p["key"] for p in spec["params"]}
    extra = set(raw) - allowed
    if extra:
        raise ParamError(f"{spec['key']} has no setting {sorted(extra)[0]!r}; it takes {sorted(allowed)}")
    out: dict = {}
    for p in spec["params"]:
        k, v = p["key"], raw.get(p["key"], p["default"])
        if p["type"] in ("number", "int"):
            if isinstance(v, (bool, list, dict)):
                raise ParamError(f"{p['label']} must be a number")
            try:
                f = float(v)
            except (TypeError, ValueError):
                raise ParamError(f"{p['label']} must be a number") from None
            if not math.isfinite(f) or not p["min"] <= f <= p["max"]:
                raise ParamError(f"{p['label']} must be between {p['min']:g} and {p['max']:g}")
            if p["type"] == "int":
                if f != int(f):
                    raise ParamError(f"{p['label']} must be a whole number")
                f = int(f)
            out[k] = f
        elif p["type"] == "select":
            if not isinstance(v, str) or v not in {o["value"] for o in p["options"]}:
                raise ParamError(f"{p['label']} must be one of {[o['value'] for o in p['options']]}")
            out[k] = v
        else:
            if v in (None, ""):
                v = []
            if not isinstance(v, list) or len(v) > p["max_len"]:
                raise ParamError(f"{p['label']} must be a list of at most {p['max_len']} numbers")
            try:
                arr = [float(t) for t in v]
            except (TypeError, ValueError):
                raise ParamError(f"{p['label']} must contain only numbers") from None
            if not all(math.isfinite(t) for t in arr):
                raise ParamError(f"{p['label']} contains a missing or infinite value; remove or fill it first")
            out[k] = arr
    return out


def run(key: str, raw: dict | None) -> dict:
    spec = METHODS.get(key)
    if spec is None:
        raise ParamError(f"unknown method {key!r}")
    params = validate(spec, raw)
    try:
        res = spec["fn"](params)
    except ValueError as error:
        raise ParamError(str(error)) from None
    res.setdefault("source", "simulated")
    res.setdefault("notes", [])
    res["method"] = key
    res["params"] = {k: v for k, v in params.items() if not isinstance(v, list)}
    return res


def describe() -> dict:
    """The catalogue: areas, and for every method its parameters, assumptions and references (without the function)."""
    from . import refs
    areas = []
    for a in AREAS.values():
        ms = [{k: v for k, v in m.items() if k != "fn"} | {"references": [refs.REFERENCES[r] | {"id": r} for r in m["references"]]} for m in METHODS.values() if m["area"] == a["id"]]
        areas.append({**a, "methods": ms})
    return {"areas": areas}


# ------------------------------------------------------------------------------------------------------------------------------------------ result building blocks
def table(title: str, columns: list[str], rows: list[list]) -> dict:
    return {"title": title, "columns": columns, "rows": rows}


def line(title: str, x, ys: dict, xlabel: str = "", ylabel: str = "", note: str = "") -> dict:
    return {"kind": "line", "title": title, "x": [float(v) for v in x], "series": [{"name": n, "values": [None if v is None else float(v) for v in vs]} for n, vs in ys.items()], "xlabel": xlabel, "ylabel": ylabel, "note": note}


def scatter(title: str, x, y, xlabel: str = "", ylabel: str = "", max_points: int = 400, note: str = "") -> dict:
    step = max(1, len(x) // max_points)
    return {"kind": "scatter", "title": title, "points": [{"x": float(a), "y": float(b)} for a, b in list(zip(x, y))[::step]], "xlabel": xlabel, "ylabel": ylabel, "note": note}


def check(name: str, expected: float, got: float, tol: float) -> dict:
    return {"name": name, "expected": float(expected), "got": float(got), "tolerance": float(tol), "ok": bool(abs(expected - got) <= tol)}


def iid_permutation_warnings(values, block: int) -> list[str]:
    """A prominent warning for permutation tests run with block length 1 (an i.i.d. permutation test): valid only for exchangeable observations. An independent verification measured rejection rates of 86% (sliced
    Wasserstein) and 82% (MMD) at a nominal 10% on AR(1) data with phi = 0.9; the lag-1 autocorrelation of the supplied data is reported."""
    if block != 1:
        return []
    import numpy as np
    v = np.asarray(values, float)
    v = v[:, 0] if v.ndim == 2 else v
    rho = float(np.corrcoef(v[:-1], v[1:])[0, 1]) if len(v) > 3 and np.std(v) > 0 else 0.0
    text = ("Block length 1 is an i.i.d. permutation test: it is valid only if the observations are exchangeable. On serially dependent data it rejects far too often (measured on AR(1) series with phi = 0.9: about 85% rejection "
            f"at a nominal 10%). The lag-1 autocorrelation of this data is {rho:.2f}; for a time series raise the block length to the order of the dependence range (the p-value below is then conservative-to-valid under stationarity).")
    return [("WARNING (autocorrelation detected): " if abs(rho) > 0.2 else "WARNING: ") + text]


def zscore(diff: float, se: float, scale: float = 1.0) -> float:
    """|diff|/se for a check expressed in standard errors; when the standard error is zero (a degenerate Monte Carlo such as every payoff being zero) the result is 0 if the difference is zero up to rounding
    (relative to ``scale``) and infinite otherwise, instead of a division by zero."""
    d = abs(float(diff))
    if se > 0:
        return d / float(se)
    return 0.0 if d <= 1e-9 * max(1.0, abs(scale)) else float("inf")
